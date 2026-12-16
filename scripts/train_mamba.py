"""
Train Mamba v0 encoder on 100ms bins.

Pre-loads all bins into memory for fast training.
Splits: first 80% days = train, last 20% = val.
"""

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / 'nq_ts_rl_work'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger('train')

BIN_DIR = Path('output/mamba_bins')
PROC_DIR = Path('nq_ts_rl_work/data/processed_v3')
CKPT_DIR = Path('output/checkpoints')

SEQ_LEN = 600       # 60 seconds
STRIDE = 100         # 10 second stride
FWD_BINS = 3000      # 5 minutes forward for target
TICK_SIZE = 0.25


class PreloadedDataset(Dataset):
    """Pre-loads all bins + mid prices into memory for fast training."""

    def __init__(self, bin_files, proc_dir, seq_len=SEQ_LEN, stride=STRIDE):
        self.seq_len = seq_len
        self.samples = []  # (day_idx, start)
        self.bins_list = []
        self.mid_list = []

        for bf in bin_files:
            date_str = bf.stem.replace('mamba_bins_', '')
            pf = proc_dir / f'{date_str}.npz'
            if not pf.exists():
                continue

            bins = np.load(bf)  # (N, 20)
            d = np.load(pf, allow_pickle=True)
            mid = d['mid']  # (N,) at 100ms cadence

            # Ensure same length
            n = min(len(bins), len(mid))
            if n < seq_len + FWD_BINS + 100:
                continue

            day_idx = len(self.bins_list)
            self.bins_list.append(bins[:n].astype(np.float32))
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

        if mid_end > 0 and mid_fwd > 0:
            fwd_ret = (mid_fwd - mid_end) / TICK_SIZE
        else:
            fwd_ret = 0.0

        # 1s auxiliary targets (every 10 bins)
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
            'target_5min': torch.tensor(fwd_ret, dtype=torch.float32),
            'targets_1s': aux,
        }


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    # Load all bin files
    bin_files = sorted(BIN_DIR.glob('mamba_bins_*.npy'))
    logger.info(f"Found {len(bin_files)} bin files")

    # Split: 80% train, 20% val (temporal)
    n_train = int(0.8 * len(bin_files))
    train_files = bin_files[:n_train]
    val_files = bin_files[n_train:]
    logger.info(f"Train: {len(train_files)} days, Val: {len(val_files)} days")

    # Build datasets
    logger.info("Loading train data...")
    t0 = time.time()
    train_ds = PreloadedDataset(train_files, PROC_DIR)
    logger.info(f"Train: {len(train_ds)} samples in {time.time()-t0:.1f}s")

    logger.info("Loading val data...")
    val_ds = PreloadedDataset(val_files, PROC_DIR)
    logger.info(f"Val: {len(val_ds)} samples")

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True,
                               num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False,
                             num_workers=4, pin_memory=True)

    # Model
    from nq_mbo.mamba_encoder import MambaEncoder
    model = MambaEncoder(
        d_input=20, d_model=256, d_state=32,
        n_layers=6, expand=2, n_classes=5, n_aux_classes=3, dropout=0.1,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model params: {n_params:,}")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    primary_crit = nn.CrossEntropyLoss()
    aux_crit = nn.CrossEntropyLoss()
    PRIMARY_W = 0.4
    AUX_W = 0.1

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_val = float('inf')

    for epoch in range(30):
        # Train
        model.train()
        train_loss = 0.0
        n_batch = 0

        for batch in train_loader:
            x = batch['features'].to(device)
            ret = batch['target_5min'].to(device)
            aux_t = batch['targets_1s'].to(device)

            # Quintile labels within batch
            _, idx = ret.sort()
            bs = len(ret)
            labels = torch.zeros(bs, dtype=torch.long, device=device)
            for q in range(5):
                s = int(q * bs / 5)
                e = int((q + 1) * bs / 5)
                labels[idx[s:e]] = q

            prim_logits, aux_logits = model(x)

            loss = PRIMARY_W * primary_crit(prim_logits, labels)
            for i in range(aux_logits.size(1)):
                loss += AUX_W * aux_crit(aux_logits[:, i, :], aux_t[:, i])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()
            n_batch += 1

        # Val
        model.eval()
        val_loss = 0.0
        n_val = 0
        all_preds = []
        all_rets = []

        with torch.no_grad():
            for batch in val_loader:
                x = batch['features'].to(device)
                ret = batch['target_5min'].to(device)

                bs = len(ret)
                _, idx = ret.sort()
                labels = torch.zeros(bs, dtype=torch.long, device=device)
                for q in range(5):
                    s = int(q * bs / 5)
                    e = int((q + 1) * bs / 5)
                    labels[idx[s:e]] = q

                prim_logits, _ = model(x)
                val_loss += primary_crit(prim_logits, labels).item()
                n_val += 1

                # Direction score for IC
                probs = torch.softmax(prim_logits, dim=1)
                score = (probs[:, 4] - probs[:, 0]).cpu().numpy()
                all_preds.extend(score)
                all_rets.extend(ret.cpu().numpy())

        avg_train = train_loss / max(n_batch, 1)
        avg_val = val_loss / max(n_val, 1)

        # IC
        preds = np.array(all_preds)
        rets = np.array(all_rets)
        valid = ~np.isnan(rets) & ~np.isnan(preds) & (np.abs(rets) < 1000)
        if valid.sum() > 100:
            ic = np.corrcoef(preds[valid], rets[valid])[0, 1]
        else:
            ic = 0.0

        lr = scheduler.get_last_lr()[0]
        logger.info(f"Epoch {epoch+1}/30: train={avg_train:.4f} val={avg_val:.4f} "
                     f"IC={ic:.4f} lr={lr:.6f}")

        if avg_val < best_val:
            best_val = avg_val
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_loss': avg_val,
                'ic': ic,
            }, CKPT_DIR / 'mamba_v0_best.pt')
            logger.info(f"  -> Saved best (val={avg_val:.4f}, IC={ic:.4f})")

        scheduler.step()

    # Final evaluation
    logger.info("\n=== Final Evaluation ===")
    ckpt = torch.load(CKPT_DIR / 'mamba_v0_best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    logger.info(f"Best model from epoch {ckpt['epoch']}: val_loss={ckpt['val_loss']:.4f}, IC={ckpt['ic']:.4f}")

    # Save training summary
    summary = {
        'n_params': n_params,
        'n_train_samples': len(train_ds),
        'n_val_samples': len(val_ds),
        'best_epoch': ckpt['epoch'],
        'best_val_loss': float(ckpt['val_loss']),
        'best_ic': float(ckpt['ic']),
        'device': str(device),
    }
    with open(CKPT_DIR / 'training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Training complete. Summary saved to {CKPT_DIR / 'training_summary.json'}")


if __name__ == '__main__':
    train()
