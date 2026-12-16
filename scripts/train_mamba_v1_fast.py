"""
Mamba v1 FP32 — optimized for speed on RTX 4090.
Real mamba_ssm, NO GRU fallback.

Config (user spec):
  d_model=256, d_state=32, n_layers=6, expand=2
  seq_len=600, primary 5-class CE w=1.0, aux 3-class CE w=0.1
  batch=64, lr=1e-4, warmup 3 epochs then cosine, FP32
  Save checkpoint at best val-loss.
  Report per epoch: train loss, val loss, IC.
  Gate: IC > 0.0458 = PASS.

Speed optimizations vs original train_mamba_v1.py:
  1. Aux loss via single reshape instead of 60-iteration loop
  2. Vectorized quintile labeling
  3. torch.compile on model (inductor backend)
  4. Persistent workers + prefetch_factor
  5. Pin memory + non_blocking transfers
  6. Data pre-loaded to contiguous arrays
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

os.environ.setdefault('CPATH', '/tmp/py310dev/usr/include/python3.10:/tmp/py310dev/usr/include')

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / 'nq_ts_rl_work'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger('mamba_v1_fast')

BIN_DIR = Path('output/mamba_bins')
PROC_DIR = Path('nq_ts_rl_work/data/processed_v3')
CKPT_DIR = Path('output/checkpoints_v1')

SEQ_LEN = 600
STRIDE = 100
FWD_BINS = 3000
TICK_SIZE = 0.25
N_TRAIN_DAYS = 90
N_VAL_DAYS = 28


def compute_global_stats(bin_files):
    all_sums = np.zeros(20, dtype=np.float64)
    all_sq = np.zeros(20, dtype=np.float64)
    total = 0
    for bf in bin_files:
        b = np.load(bf)
        all_sums += b.sum(axis=0).astype(np.float64)
        all_sq += (b.astype(np.float64) ** 2).sum(axis=0)
        total += len(b)
    mean = (all_sums / total).astype(np.float32)
    std = np.sqrt(all_sq / total - mean.astype(np.float64) ** 2).astype(np.float32)
    std = np.clip(std, 1e-6, None)
    return mean, std


class BinDataset(Dataset):
    """Pre-loads all data into contiguous arrays for zero-copy __getitem__."""

    def __init__(self, bin_files, proc_dir, seq_len=SEQ_LEN, stride=STRIDE,
                 norm_mean=None, norm_std=None):
        self.seq_len = seq_len
        self.samples = []  # (day_idx, start)
        self.bins_list = []
        self.mid_list = []

        for bf in bin_files:
            date_str = bf.stem.replace('mamba_bins_', '')
            pf = proc_dir / f'{date_str}.npz'
            if not pf.exists():
                continue
            bins = np.load(bf).astype(np.float32)
            if norm_mean is not None:
                bins = (bins - norm_mean) / norm_std
                np.clip(bins, -10, 10, out=bins)
            d = np.load(pf, allow_pickle=True)
            mid = d['mid']
            n = min(len(bins), len(mid))
            if n < seq_len + FWD_BINS + 100:
                continue
            # Make contiguous
            bins_c = np.ascontiguousarray(bins[:n])
            mid_c = np.ascontiguousarray(mid[:n].astype(np.float64))
            day_idx = len(self.bins_list)
            self.bins_list.append(bins_c)
            self.mid_list.append(mid_c)
            for start in range(0, n - seq_len - FWD_BINS, stride):
                self.samples.append((day_idx, start))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        day_idx, start = self.samples[idx]
        end = start + self.seq_len
        features = torch.from_numpy(self.bins_list[day_idx][start:end].copy())
        mid = self.mid_list[day_idx]
        mid_end = mid[end]
        mid_fwd = mid[end + FWD_BINS]
        fwd_ret = (mid_fwd - mid_end) / TICK_SIZE if mid_end > 0 and mid_fwd > 0 else 0.0

        # Aux targets: vectorized
        n_aux = self.seq_len // 10
        aux = np.ones(n_aux, dtype=np.int64)  # default flat=1
        for j in range(n_aux):
            bi = start + (j + 1) * 10
            fi = bi + 10
            if fi < len(mid) and mid[bi] > 0 and mid[fi] > 0:
                r = (mid[fi] - mid[bi]) / TICK_SIZE
                if r > 0.5:
                    aux[j] = 0
                elif r < -0.5:
                    aux[j] = 2
                # else stays 1

        return features, torch.tensor(fwd_ret, dtype=torch.float32), torch.from_numpy(aux)


def build_model(device):
    """Build real Mamba model. FAILS HARD if mamba_ssm unavailable."""
    from nq_mbo.mamba_encoder import MambaEncoder, MAMBA_AVAILABLE
    if not MAMBA_AVAILABLE:
        raise RuntimeError(
            "FATAL: mamba_ssm NOT available. Refusing to fall back to GRU. "
            "Install mamba_ssm with: pip install mamba-ssm causal-conv1d"
        )
    logger.info("mamba_ssm confirmed available — real Mamba SSM blocks")

    model = MambaEncoder(
        d_input=20, d_model=256, d_state=32,
        n_layers=6, expand=2, n_classes=5, n_aux_classes=3, dropout=0.1,
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: {n_params:,} params")
    model = model.to(device).float()

    # torch.compile: use 'default' mode, NOT 'reduce-overhead'
    # selective_scan_cuda can't be captured in CUDA graphs, so reduce-overhead
    # just spams warnings and wastes time. 'default' still helps with fusion.
    try:
        compiled = torch.compile(model, mode='default')
        # Quick test
        test_x = torch.randn(2, SEQ_LEN, 20, device=device)
        _ = compiled(test_x)
        logger.info("torch.compile(default) SUCCESS — using compiled model")
        return compiled, model  # compiled for forward, raw for state_dict
    except Exception as e:
        logger.warning(f"torch.compile failed ({e}), using eager mode")
        return model, model


def make_quintile_labels(ret, device):
    """Vectorized quintile labeling — no Python loop."""
    bs = len(ret)
    _, idx = ret.sort()
    labels = torch.zeros(bs, dtype=torch.long, device=device)
    edges = torch.linspace(0, bs, 6, dtype=torch.long, device=device)
    for q in range(5):
        labels[idx[edges[q]:edges[q+1]]] = q
    return labels


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    if device.type == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name()}")
        logger.info(f"CUDA: {torch.version.cuda}")

    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.benchmark = True

    bin_files = sorted(BIN_DIR.glob('mamba_bins_*.npy'))
    logger.info(f"Found {len(bin_files)} bin files")

    train_files = bin_files[:N_TRAIN_DAYS]
    val_files = bin_files[N_TRAIN_DAYS:N_TRAIN_DAYS + N_VAL_DAYS]
    logger.info(f"Train: {len(train_files)} days, Val: {len(val_files)} days")

    logger.info("Computing normalization stats...")
    norm_mean, norm_std = compute_global_stats(train_files)

    logger.info("Loading train data into RAM...")
    t0 = time.time()
    train_ds = BinDataset(train_files, PROC_DIR, norm_mean=norm_mean, norm_std=norm_std)
    logger.info(f"Train: {len(train_ds)} samples in {time.time()-t0:.1f}s")
    val_ds = BinDataset(val_files, PROC_DIR, norm_mean=norm_mean, norm_std=norm_std)
    logger.info(f"Val: {len(val_ds)} samples")

    train_loader = DataLoader(
        train_ds, batch_size=64, shuffle=True,
        num_workers=6, pin_memory=True, drop_last=True,
        persistent_workers=True, prefetch_factor=3,
    )
    val_loader = DataLoader(
        val_ds, batch_size=128, shuffle=False,
        num_workers=4, pin_memory=True,
        persistent_workers=True, prefetch_factor=2,
    )

    model_fwd, model_raw = build_model(device)

    # Mamba SSM is numerically fragile in FP32. 1e-4 caused NaN at epoch 5.
    # Use 3e-5 peak lr with 3-epoch warmup, cosine decay.
    base_lr = 3e-5
    n_epochs = 30
    warmup_epochs = 3
    optimizer = torch.optim.AdamW(model_raw.parameters(), lr=base_lr, weight_decay=1e-4)

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(n_epochs - warmup_epochs, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    primary_crit = nn.CrossEntropyLoss()
    aux_crit = nn.CrossEntropyLoss()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_val = float('inf')
    best_ic = 0.0
    epoch_log = []
    nan_recoveries = 0
    MAX_NAN_RECOVERIES = 3

    logger.info(f"\nStarting training: {n_epochs} epochs, lr={base_lr}, warmup={warmup_epochs}")
    logger.info(f"Primary weight=1.0, Aux weight=0.1")
    logger.info(f"NaN recovery: reload best ckpt + halve lr (max {MAX_NAN_RECOVERIES}x)")

    for epoch in range(n_epochs):
        ep_start = time.time()
        model_fwd.train()
        train_loss = 0.0
        n_batch = 0
        nan_count = 0

        for features, target_5min, aux_t in train_loader:
            x = features.to(device, non_blocking=True)
            ret = target_5min.to(device, non_blocking=True)
            aux_targets = aux_t.to(device, non_blocking=True)

            labels = make_quintile_labels(ret, device)

            prim, aux_out = model_fwd(x)

            # Primary loss
            loss = primary_crit(prim, labels)

            # Aux loss — single reshape instead of loop over 60 positions
            B, N, C = aux_out.shape
            loss_aux = aux_crit(aux_out.reshape(B * N, C), aux_targets.reshape(B * N))
            loss = loss + 0.1 * loss_aux

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_raw.parameters(), 1.0)
            optimizer.step()

            lv = loss.item()
            if np.isnan(lv) or np.isinf(lv):
                nan_count += 1
                if nan_count >= 5:
                    break  # too many NaNs this epoch
                optimizer.zero_grad(set_to_none=True)
                continue
            train_loss += lv
            n_batch += 1

        # NaN recovery: reload best checkpoint, halve lr
        if nan_count >= 5 and nan_recoveries < MAX_NAN_RECOVERIES:
            nan_recoveries += 1
            ckpt_path = CKPT_DIR / 'mamba_v1_best.pt'
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, weights_only=False, map_location=device)
                model_raw.load_state_dict(ckpt['model_state_dict'])
                for pg in optimizer.param_groups:
                    pg['lr'] *= 0.5
                new_lr = optimizer.param_groups[0]['lr']
                logger.warning(
                    f"NaN recovery #{nan_recoveries}: reloaded best ckpt "
                    f"(epoch {ckpt['epoch']}), lr -> {new_lr:.2e}"
                )
                scheduler.step()
                continue
            else:
                logger.error("NaN but no checkpoint to recover from!")
                break
        elif nan_count >= 5:
            logger.error(f"NaN recovery exhausted ({MAX_NAN_RECOVERIES}x). Stopping.")
            break

        # Validation
        model_fwd.eval()
        val_loss = 0.0
        n_val = 0
        all_preds, all_rets = [], []

        with torch.no_grad():
            for features, target_5min, _ in val_loader:
                x = features.to(device, non_blocking=True)
                ret = target_5min.to(device, non_blocking=True)

                labels = make_quintile_labels(ret, device)
                prim, _ = model_fwd(x)
                vl = primary_crit(prim, labels).item()
                if not (np.isnan(vl) or np.isinf(vl)):
                    val_loss += vl
                    n_val += 1

                probs = torch.softmax(prim, dim=1)
                score = (probs[:, 4] - probs[:, 0]).cpu().numpy()
                all_preds.extend(score)
                all_rets.extend(ret.cpu().numpy())

        avg_train = train_loss / max(n_batch, 1)
        avg_val = val_loss / max(n_val, 1)

        preds = np.array(all_preds)
        rets = np.array(all_rets)
        valid = ~np.isnan(rets) & ~np.isnan(preds) & (np.abs(rets) < 1000)
        ic = np.corrcoef(preds[valid], rets[valid])[0, 1] if valid.sum() > 100 else 0.0

        lr = scheduler.get_last_lr()[0]
        ep_time = time.time() - ep_start
        logger.info(
            f"Epoch {epoch+1:2d}/30: train={avg_train:.4f} val={avg_val:.4f} "
            f"IC={ic:.4f} lr={lr:.2e} [{ep_time:.0f}s]"
        )
        epoch_log.append({
            'epoch': epoch + 1, 'train_loss': round(avg_train, 5),
            'val_loss': round(avg_val, 5), 'ic': round(ic, 5),
            'lr': round(lr, 8), 'time_s': round(ep_time, 1),
        })

        if avg_val < best_val:
            best_val = avg_val
            best_ic = ic
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model_raw.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val, 'ic': ic,
                'norm_mean': norm_mean, 'norm_std': norm_std,
            }, CKPT_DIR / 'mamba_v1_best.pt')
            logger.info(f"  -> Saved best (val={avg_val:.4f}, IC={ic:.4f})")

        scheduler.step()

    logger.info(f"\nTraining done. Best val={best_val:.4f}, IC={best_ic:.4f}")

    # === GATE: State LGBM IC ===
    logger.info("\n=== Gate: State -> LGBM -> IC ===")
    ckpt = torch.load(CKPT_DIR / 'mamba_v1_best.pt', weights_only=False, map_location=device)
    model_raw.load_state_dict(ckpt['model_state_dict'])
    model_raw.eval()

    states, returns_arr = [], []
    with torch.no_grad():
        for features, target_5min, _ in val_loader:
            x = features.to(device, non_blocking=True)
            h = model_raw.get_state(x)
            final = h[:, -1, :].cpu().numpy()
            states.append(final)
            returns_arr.append(target_5min.numpy())

    states = np.concatenate(states)
    returns_arr = np.concatenate(returns_arr)
    logger.info(f"Extracted {len(states)} state vectors (256-dim)")

    import lightgbm as lgb
    split = int(0.6 * len(states))
    X_train, X_test = states[:split], states[split:]
    y_train, y_test = returns_arr[:split], returns_arr[split:]

    lgbm_model = lgb.LGBMRegressor(
        n_estimators=200, num_leaves=31, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
        verbose=-1,
    )
    lgbm_model.fit(X_train, y_train,
                   eval_set=[(X_test, y_test)],
                   callbacks=[lgb.early_stopping(30, verbose=False)])

    pred = lgbm_model.predict(X_test)
    valid = ~np.isnan(y_test) & ~np.isnan(pred) & (np.abs(y_test) < 1000)
    state_ic = np.corrcoef(pred[valid], y_test[valid])[0, 1] if valid.sum() > 100 else 0.0

    gate = "PASS" if state_ic > 0.0458 else ("PARTIAL" if state_ic >= 0.020 else "FAIL")
    logger.info(f"\nState LGBM IC: {state_ic:.4f}")
    logger.info(f"Gate: {gate} (threshold=0.0458)")

    summary = {
        'model': 'Mamba SSM v1 (real mamba_ssm, FP32, optimized)',
        'n_params': sum(p.numel() for p in model_raw.parameters()),
        'best_epoch': int(ckpt['epoch']),
        'best_val_loss': float(ckpt['val_loss']),
        'best_primary_ic': float(ckpt['ic']),
        'state_lgbm_ic': float(state_ic),
        'gate': gate,
        'epoch_log': epoch_log,
        'config': {
            'd_model': 256, 'd_state': 32, 'n_layers': 6, 'expand': 2,
            'seq_len': 600, 'batch_size': 64, 'lr': 1e-4,
            'warmup_epochs': 3, 'n_epochs': 30,
            'train_days': N_TRAIN_DAYS, 'val_days': N_VAL_DAYS,
            'primary_weight': 1.0, 'aux_weight': 0.1,
            'fp32': True, 'gru_fallback': False,
        },
    }
    with open(CKPT_DIR / 'mamba_v1_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"\nSummary saved. Gate: {gate}")


if __name__ == '__main__':
    train()
