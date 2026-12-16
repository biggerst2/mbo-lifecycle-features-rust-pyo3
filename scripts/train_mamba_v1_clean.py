#!/usr/bin/env python3
"""
Mamba v1 retrain on CLEAN labels (fwd_ret_clean = mid-to-mid returns).

Config (from user spec):
  d_model=256, d_state=32, n_layers=6, expand=2
  seq_len=600 (60s), batch=64, FP32
  lr=1e-4, warmup 3 epochs, cosine decay
  primary = 5-min direction CE (quintiles of fwd_ret_clean), weight=1.0
  aux = 1s direction (3-class) every 10th token, weight=0.1
  Target = fwd_ret_clean quintiles (within-batch)
  Save checkpoint at best val-loss
  Report per epoch: train loss, val loss, IC vs fwd_ret_clean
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
from scipy import stats

os.environ.setdefault('CPATH', '/tmp/py310dev/usr/include/python3.10:/tmp/py310dev/usr/include')

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / 'nq_ts_rl_work'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger('mamba_v1_clean')

BIN_DIR = Path('output/mamba_bins')
PROC_DIR = Path('nq_ts_rl_work/data/processed_v3')
CKPT_DIR = Path('output/checkpoints_v1_clean')

# Architecture
D_MODEL = 256
D_STATE = 32
N_LAYERS = 6
EXPAND = 2
SEQ_LEN = 600
STRIDE = 100
FWD_BINS = 3000  # 5 min at 100ms
TICK_SIZE = 0.25

# Training
BATCH_SIZE = 64
BASE_LR = 1e-4
WARMUP_EPOCHS = 3
N_EPOCHS = 30
N_TRAIN_DAYS = 90
N_VAL_DAYS = 28
PRIMARY_WEIGHT = 1.0
AUX_WEIGHT = 0.1
WEIGHT_DECAY = 1e-4


def compute_global_stats(bin_files):
    """Per-feature mean/std from training bins only."""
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


class CleanBinDataset(Dataset):
    """Dataset using CLEAN mid-to-mid fwd returns as labels."""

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
            if norm_mean is not None:
                bins = (bins - norm_mean) / norm_std
                bins = np.clip(bins, -10, 10)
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

        # CLEAN label: mid[end + 3000] - mid[end], in ticks
        mid_end = mid[end]
        mid_fwd = mid[end + FWD_BINS]
        fwd_ret = (mid_fwd - mid_end) / TICK_SIZE if mid_end > 0 and mid_fwd > 0 else 0.0

        # Aux: 1s direction every 10th token
        n_aux = self.seq_len // 10
        aux = torch.zeros(n_aux, dtype=torch.long)
        for j in range(n_aux):
            bi = start + (j + 1) * 10
            fi = bi + 10
            if fi < len(mid) and mid[bi] > 0 and mid[fi] > 0:
                r = (mid[fi] - mid[bi]) / TICK_SIZE
                if r > 0.5:
                    aux[j] = 0  # up
                elif r < -0.5:
                    aux[j] = 2  # down
                else:
                    aux[j] = 1  # flat

        return {
            'features': features,
            'fwd_ret_clean': torch.tensor(fwd_ret, dtype=torch.float32),
            'targets_1s': aux,
        }


def build_model():
    from nq_mbo.mamba_encoder import MambaEncoder, MAMBA_AVAILABLE
    if not MAMBA_AVAILABLE:
        raise RuntimeError("mamba_ssm NOT available!")
    logger.info("Using real mamba_ssm CUDA blocks")

    model = MambaEncoder(
        d_input=20, d_model=D_MODEL, d_state=D_STATE,
        n_layers=N_LAYERS, expand=EXPAND,
        n_classes=5, n_aux_classes=3, dropout=0.1,
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: {n_params:,} params")
    return model


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    # Set seeds
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.backends.cudnn.deterministic = True

    bin_files = sorted(BIN_DIR.glob('mamba_bins_*.npy'))
    logger.info(f"Found {len(bin_files)} bin files")

    train_files = bin_files[:N_TRAIN_DAYS]
    val_files = bin_files[N_TRAIN_DAYS:N_TRAIN_DAYS + N_VAL_DAYS]
    logger.info(f"Train: {len(train_files)} days ({train_files[0].stem} - {train_files[-1].stem})")
    logger.info(f"Val: {len(val_files)} days ({val_files[0].stem} - {val_files[-1].stem})")

    # Normalization from train only
    logger.info("Computing normalization stats...")
    norm_mean, norm_std = compute_global_stats(train_files)

    logger.info("Loading train dataset...")
    t0 = time.time()
    train_ds = CleanBinDataset(train_files, PROC_DIR, norm_mean=norm_mean, norm_std=norm_std)
    logger.info(f"Train: {len(train_ds):,} samples ({time.time()-t0:.1f}s)")

    val_ds = CleanBinDataset(val_files, PROC_DIR, norm_mean=norm_mean, norm_std=norm_std)
    logger.info(f"Val: {len(val_ds):,} samples")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True)

    # FP32
    torch.set_float32_matmul_precision('highest')
    model = build_model().to(device).float()

    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)

    # Warmup 3 epochs then cosine
    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS
        progress = (epoch - WARMUP_EPOCHS) / max(N_EPOCHS - WARMUP_EPOCHS, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    primary_crit = nn.CrossEntropyLoss()
    aux_crit = nn.CrossEntropyLoss()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_val_loss = float('inf')
    epoch_log = []

    logger.info(f"\nConfig: d_model={D_MODEL} d_state={D_STATE} n_layers={N_LAYERS} "
                f"expand={EXPAND} seq_len={SEQ_LEN} batch={BATCH_SIZE} "
                f"lr={BASE_LR} warmup={WARMUP_EPOCHS} FP32")
    logger.info(f"Target: fwd_ret_clean quintiles (mid-to-mid, {FWD_BINS} bins = 5min)")
    logger.info(f"Primary weight={PRIMARY_WEIGHT}, Aux weight={AUX_WEIGHT}")
    logger.info("=" * 80)

    for epoch in range(N_EPOCHS):
        t_epoch = time.time()

        # --- Train ---
        model.train()
        train_loss_sum = 0.0
        n_batch = 0
        nan_count = 0

        for batch in train_loader:
            x = batch['features'].to(device)
            ret = batch['fwd_ret_clean'].to(device)
            aux_t = batch['targets_1s'].to(device)

            # Within-batch quintile labels from clean returns
            bs = len(ret)
            _, idx = ret.sort()
            labels = torch.zeros(bs, dtype=torch.long, device=device)
            for q in range(5):
                s, e = int(q * bs / 5), int((q + 1) * bs / 5)
                labels[idx[s:e]] = q

            prim, aux_out = model(x)
            loss = PRIMARY_WEIGHT * primary_crit(prim, labels)

            for i in range(aux_out.size(1)):
                loss += AUX_WEIGHT * aux_crit(aux_out[:, i, :], aux_t[:, i])

            optimizer.zero_grad()
            loss.backward()

            # Check for NaN gradients before stepping
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                optimizer.zero_grad()
                nan_count += 1
                if nan_count > 50:
                    logger.error(f"50+ NaN batches at batch {n_batch}, stopping epoch.")
                    break
                continue

            optimizer.step()

            lv = loss.item()
            if np.isnan(lv) or np.isinf(lv):
                logger.warning(f"NaN loss at batch {n_batch}! Skipping.")
                nan_count += 1
                if nan_count > 50:
                    logger.error(f"50+ NaN loss batches, stopping epoch.")
                    break
                continue
            train_loss_sum += lv
            n_batch += 1

        # --- Validate ---
        model.eval()
        val_loss_sum = 0.0
        n_val = 0
        all_preds, all_rets = [], []

        with torch.no_grad():
            for batch in val_loader:
                x = batch['features'].to(device)
                ret = batch['fwd_ret_clean'].to(device)

                bs = len(ret)
                _, idx = ret.sort()
                labels = torch.zeros(bs, dtype=torch.long, device=device)
                for q in range(5):
                    s, e = int(q * bs / 5), int((q + 1) * bs / 5)
                    labels[idx[s:e]] = q

                prim, _ = model(x)
                vl = primary_crit(prim, labels).item()
                if not (np.isnan(vl) or np.isinf(vl)):
                    val_loss_sum += vl
                    n_val += 1

                # Score = P(Q5) - P(Q1) for IC computation
                probs = torch.softmax(prim, dim=1)
                score = (probs[:, 4] - probs[:, 0]).cpu().numpy()
                all_preds.extend(score)
                all_rets.extend(ret.cpu().numpy())

        avg_train = train_loss_sum / max(n_batch, 1)
        avg_val = val_loss_sum / max(n_val, 1)

        # IC vs fwd_ret_clean
        preds = np.array(all_preds)
        rets = np.array(all_rets)
        valid = ~np.isnan(rets) & ~np.isnan(preds) & (np.abs(rets) < 1000)
        if valid.sum() > 100:
            ic = float(stats.spearmanr(preds[valid], rets[valid]).correlation)
        else:
            ic = 0.0

        lr_now = scheduler.get_last_lr()[0]
        elapsed = time.time() - t_epoch

        # Save best (only if val_loss is valid)
        improved = ""
        if avg_val > 0 and not np.isnan(avg_val) and avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val,
                'ic': ic,
                'norm_mean': norm_mean,
                'norm_std': norm_std,
                'config': {
                    'd_model': D_MODEL, 'd_state': D_STATE, 'n_layers': N_LAYERS,
                    'expand': EXPAND, 'seq_len': SEQ_LEN, 'batch_size': BATCH_SIZE,
                    'lr': BASE_LR, 'label': 'fwd_ret_clean',
                },
            }, CKPT_DIR / 'mamba_v1_clean_best.pt')
            improved = " *BEST*"

        entry = {
            'epoch': epoch + 1,
            'train_loss': round(avg_train, 5),
            'val_loss': round(avg_val, 5),
            'ic_vs_fwd_ret_clean': round(ic, 5),
            'lr': round(lr_now, 7),
            'time_s': round(elapsed, 1),
        }
        epoch_log.append(entry)

        logger.info(f"Epoch {epoch+1:2d}/{N_EPOCHS}: "
                    f"train={avg_train:.5f} val={avg_val:.5f} "
                    f"IC={ic:+.4f} lr={lr_now:.2e} ({elapsed:.0f}s){improved}")

        scheduler.step()

        # If model went NaN, reload best checkpoint and halve lr
        if avg_val == 0 or np.isnan(avg_val) or nan_count > 10:
            ckpt_path = CKPT_DIR / 'mamba_v1_clean_best.pt'
            if ckpt_path.exists():
                logger.warning(f"Epoch {epoch+1} NaN detected. Reloading best checkpoint, halving lr.")
                ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                model.load_state_dict(ckpt['model_state_dict'])
                for pg in optimizer.param_groups:
                    pg['lr'] *= 0.5
                logger.info(f"  New lr: {optimizer.param_groups[0]['lr']:.2e}")
            else:
                logger.error("No checkpoint to reload from. Stopping.")
                break
            continue

        # Early stop if val loss diverging heavily
        if epoch > 10 and avg_val > best_val_loss * 1.15:
            logger.info(f"Early stopping: val_loss {avg_val:.4f} > 1.15 * best {best_val_loss:.4f}")
            break

    # Summary
    best_entry = min(epoch_log, key=lambda e: e['val_loss'])
    logger.info("\n" + "=" * 80)
    logger.info(f"DONE. Best epoch: {best_entry['epoch']}, "
                f"val_loss={best_entry['val_loss']:.5f}, "
                f"IC={best_entry['ic_vs_fwd_ret_clean']:+.4f}")

    summary = {
        'model': 'Mamba v1 clean-label retrain',
        'n_params': sum(p.numel() for p in model.parameters()),
        'best_epoch': best_entry['epoch'],
        'best_val_loss': best_entry['val_loss'],
        'best_ic': best_entry['ic_vs_fwd_ret_clean'],
        'label': 'fwd_ret_clean (mid-to-mid, 5min)',
        'config': {
            'd_model': D_MODEL, 'd_state': D_STATE, 'n_layers': N_LAYERS,
            'expand': EXPAND, 'seq_len': SEQ_LEN, 'batch_size': BATCH_SIZE,
            'lr': BASE_LR, 'warmup_epochs': WARMUP_EPOCHS,
            'n_epochs': N_EPOCHS, 'train_days': N_TRAIN_DAYS,
            'val_days': N_VAL_DAYS, 'primary_weight': PRIMARY_WEIGHT,
            'aux_weight': AUX_WEIGHT, 'fp32': True,
        },
        'epoch_log': epoch_log,
    }
    with open(CKPT_DIR / 'mamba_v1_clean_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Summary saved to {CKPT_DIR / 'mamba_v1_clean_summary.json'}")


if __name__ == '__main__':
    train()
