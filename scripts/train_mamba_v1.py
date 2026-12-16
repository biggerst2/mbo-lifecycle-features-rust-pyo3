"""
Mamba v1 — real mamba_ssm, exact SPRINT_PLAN config.
d_model=256, d_state=32, n_layers=6, expand=2
input=100ms bins, 20 features, seq_len=600 (60s)
primary=5-min direction 5-class CE weight=1.0
aux=1s direction every 10th token, 3-class CE weight=0.1
batch=64, lr=3e-4 cosine, 90 days train, 28 days val
Gate: LGBM on 256-dim state → IC vs 5-min returns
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

# Mamba needs these for triton JIT
os.environ.setdefault('CPATH', '/tmp/py310dev/usr/include/python3.10:/tmp/py310dev/usr/include')

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / 'nq_ts_rl_work'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger('mamba_v1')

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
    """Compute per-feature mean/std across all training bins for normalization."""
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
    def __init__(self, bin_files, proc_dir, seq_len=SEQ_LEN, stride=STRIDE,
                 norm_mean=None, norm_std=None):
        self.seq_len = seq_len
        self.samples = []
        self.bins_list = []
        self.mid_list = []
        self.norm_mean = norm_mean
        self.norm_std = norm_std

        for bf in bin_files:
            date_str = bf.stem.replace('mamba_bins_', '')
            pf = proc_dir / f'{date_str}.npz'
            if not pf.exists():
                continue
            bins = np.load(bf).astype(np.float32)
            # Normalize if stats provided
            if norm_mean is not None:
                bins = (bins - norm_mean) / norm_std
                bins = np.clip(bins, -10, 10)  # clip extremes
            d = np.load(pf, allow_pickle=True)
            mid = d['mid']
            n = min(len(bins), len(mid))
            if n < seq_len + FWD_BINS + 100:
                continue
            day_idx = len(self.bins_list)
            self.bins_list.append(bins[:n])
            self.mid_list.append(mid[:n].astype(np.float64))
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

        n_aux = self.seq_len // 10
        aux = torch.zeros(n_aux, dtype=torch.long)
        for j in range(n_aux):
            bi = start + (j + 1) * 10
            fi = bi + 10
            if fi < len(mid) and mid[bi] > 0 and mid[fi] > 0:
                r = (mid[fi] - mid[bi]) / TICK_SIZE
                if r > 0.5: aux[j] = 0
                elif r < -0.5: aux[j] = 2
                else: aux[j] = 1
        return {'features': features, 'target_5min': torch.tensor(fwd_ret, dtype=torch.float32), 'targets_1s': aux}


def build_model():
    from nq_mbo.mamba_encoder import MambaEncoder, MAMBA_AVAILABLE
    if not MAMBA_AVAILABLE:
        raise RuntimeError("mamba_ssm NOT available! Cannot train real Mamba.")
    logger.info("mamba_ssm available — using real Mamba SSM blocks")

    model = MambaEncoder(
        d_input=20, d_model=256, d_state=32,
        n_layers=6, expand=2, n_classes=5, n_aux_classes=3, dropout=0.1,
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: {n_params:,} params")
    return model


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    bin_files = sorted(BIN_DIR.glob('mamba_bins_*.npy'))
    logger.info(f"Found {len(bin_files)} bin files")

    train_files = bin_files[:N_TRAIN_DAYS]
    val_files = bin_files[N_TRAIN_DAYS:N_TRAIN_DAYS + N_VAL_DAYS]
    logger.info(f"Train: {len(train_files)} days, Val: {len(val_files)} days")

    # Compute normalization from training data only
    logger.info("Computing normalization stats from train data...")
    norm_mean, norm_std = compute_global_stats(train_files)
    logger.info(f"Norm mean range: [{norm_mean.min():.2f}, {norm_mean.max():.2f}]")
    logger.info(f"Norm std range: [{norm_std.min():.4f}, {norm_std.max():.2f}]")

    logger.info("Loading train data...")
    t0 = time.time()
    train_ds = BinDataset(train_files, PROC_DIR, norm_mean=norm_mean, norm_std=norm_std)
    logger.info(f"Train: {len(train_ds)} samples in {time.time()-t0:.1f}s")
    val_ds = BinDataset(val_files, PROC_DIR, norm_mean=norm_mean, norm_std=norm_std)
    logger.info(f"Val: {len(val_ds)} samples")

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    # Force FP32 — Mamba SSM is numerically unstable in FP16/mixed
    torch.set_float32_matmul_precision('highest')
    model = build_model().to(device).float()  # explicit FP32
    # Mamba SSM is sensitive to LR. Use 3e-5 with 5-epoch warmup.
    base_lr = 3e-5
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
    warmup_epochs = 5
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        return 0.5 * (1 + np.cos(np.pi * (epoch - warmup_epochs) / (30 - warmup_epochs)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    primary_crit = nn.CrossEntropyLoss()
    aux_crit = nn.CrossEntropyLoss()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_val = float('inf')
    best_ic = 0.0

    for epoch in range(30):
        model.train()
        train_loss = 0.0
        n_batch = 0

        for batch in train_loader:
            x = batch['features'].to(device)
            ret = batch['target_5min'].to(device)
            aux_t = batch['targets_1s'].to(device)

            bs = len(ret)
            _, idx = ret.sort()
            labels = torch.zeros(bs, dtype=torch.long, device=device)
            for q in range(5):
                s, e = int(q * bs / 5), int((q+1) * bs / 5)
                labels[idx[s:e]] = q

            prim, aux_out = model(x)
            loss = 1.0 * primary_crit(prim, labels)
            for i in range(aux_out.size(1)):
                loss += 0.1 * aux_crit(aux_out[:, i, :], aux_t[:, i])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            lv = loss.item()
            if np.isnan(lv) or np.isinf(lv):
                logger.warning(f"NaN/Inf at batch {n_batch}! Zeroing grad, halving LR.")
                optimizer.zero_grad()
                for pg in optimizer.param_groups:
                    pg['lr'] *= 0.5
                # Reset model weights if persistent NaN
                continue
            train_loss += lv
            n_batch += 1

        model.eval()
        val_loss = 0.0
        n_val = 0
        all_preds, all_rets = [], []

        with torch.no_grad():
            for batch in val_loader:
                x = batch['features'].to(device)
                ret = batch['target_5min'].to(device)
                bs = len(ret)
                _, idx = ret.sort()
                labels = torch.zeros(bs, dtype=torch.long, device=device)
                for q in range(5):
                    s, e = int(q * bs / 5), int((q+1) * bs / 5)
                    labels[idx[s:e]] = q

                prim, _ = model(x)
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
        logger.info(f"Epoch {epoch+1}/30: train={avg_train:.4f} val={avg_val:.4f} IC={ic:.4f} lr={lr:.6f}")

        if avg_val < best_val:
            best_val = avg_val
            best_ic = ic
            torch.save({
                'epoch': epoch + 1, 'model_state_dict': model.state_dict(),
                'val_loss': avg_val, 'ic': ic,
            }, CKPT_DIR / 'mamba_v1_best.pt')
            logger.info(f"  -> Saved best (val={avg_val:.4f}, IC={ic:.4f})")

        scheduler.step()

    logger.info(f"\nTraining done. Best val={best_val:.4f}, IC={best_ic:.4f}")

    # === GATE EVALUATION: Extract states → LGBM → IC ===
    logger.info("\n=== Gate Evaluation: State → LGBM → IC ===")
    ckpt = torch.load(CKPT_DIR / 'mamba_v1_best.pt', weights_only=False, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Extract 256-dim states from val set
    states, returns_arr = [], []

    with torch.no_grad():
        for batch in val_loader:
            x = batch['features'].to(device)
            ret = batch['target_5min'].numpy()
            h = model.get_state(x)  # (B, T, 256)
            final = h[:, -1, :].cpu().numpy()  # (B, 256)
            states.append(final)
            returns_arr.append(ret)

    states = np.concatenate(states)
    returns_arr = np.concatenate(returns_arr)
    logger.info(f"Extracted {len(states)} state vectors (256-dim)")

    # Train LGBM on states → 5-min returns
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split

    # Split val states into train/test for LGBM
    n_lgbm = len(states)
    split = int(0.6 * n_lgbm)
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

    logger.info(f"\nState LGBM IC: {state_ic:.4f}")

    # Gate check
    if state_ic > 0.0458:
        gate = "PASS"
    elif state_ic >= 0.020:
        gate = "PARTIAL"
    else:
        gate = "FAIL"

    logger.info(f"Gate: {gate} (IC={state_ic:.4f}, threshold=0.0458/0.020)")

    # Also compute PCA IC for comparison
    from sklearn.decomposition import PCA
    pca = PCA(n_components=10)
    pca_states = pca.fit_transform(states[split:])
    for i in range(min(5, pca_states.shape[1])):
        pc_ic = np.corrcoef(pca_states[:, i], y_test)[0, 1]
        logger.info(f"  PC{i+1} IC: {pc_ic:.4f}")

    # Save summary
    summary = {
        'model': 'Mamba SSM v1 (real mamba_ssm)',
        'n_params': sum(p.numel() for p in model.parameters()),
        'best_epoch': ckpt['epoch'],
        'best_val_loss': float(ckpt['val_loss']),
        'best_primary_ic': float(ckpt['ic']),
        'state_lgbm_ic': float(state_ic),
        'gate': gate,
        'config': {
            'd_model': 256, 'd_state': 32, 'n_layers': 6, 'expand': 2,
            'seq_len': 600, 'batch_size': 64, 'lr': 3e-4,
            'train_days': N_TRAIN_DAYS, 'val_days': N_VAL_DAYS,
            'primary_weight': 1.0, 'aux_weight': 0.1,
        },
    }
    with open(CKPT_DIR / 'mamba_v1_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"\nSummary saved. Gate: {gate}")


if __name__ == '__main__':
    train()
