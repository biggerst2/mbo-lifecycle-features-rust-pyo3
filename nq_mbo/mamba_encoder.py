"""
Mamba Encoder — Step 6 of Vecka 1-3 spec.

6-layer Mamba encoder processing 100ms OFI bins.
Primary head: 5-min direction (5 classes)
Auxiliary head: 1s direction (3 classes) at every 10th token.

Architecture:
  Input (B, T, 20) -> Linear -> d_model=256
  6x Mamba blocks with residual connections
  LayerNorm
  Primary: Linear(256, 5) on last token
  Auxiliary: Linear(256, 3) every 10th token
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

try:
    from mamba_ssm import Mamba
    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False
    print("WARNING: mamba_ssm not available. Using stub.")


class MambaEncoder(nn.Module):
    """
    Mamba SSM encoder for 100ms OFI bins.

    Args:
        d_input: Input feature dimension (20)
        d_model: Hidden dimension (256)
        d_state: SSM state dimension (32)
        n_layers: Number of Mamba blocks (6)
        expand: Expansion factor (2)
        n_classes: Primary classification classes (5)
        n_aux_classes: Auxiliary classification classes (3)
        dropout: Dropout rate
    """

    def __init__(
        self,
        d_input: int = 20,
        d_model: int = 256,
        d_state: int = 32,
        n_layers: int = 6,
        expand: int = 2,
        n_classes: int = 5,
        n_aux_classes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model
        self.n_layers = n_layers

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(d_input, d_model),
            nn.LayerNorm(d_model),
        )

        # Mamba blocks with residual
        if MAMBA_AVAILABLE:
            self.layers = nn.ModuleList([
                Mamba(d_model=d_model, d_state=d_state, expand=expand)
                for _ in range(n_layers)
            ])
        else:
            # Stub: use simple GRU blocks
            self.layers = nn.ModuleList([
                nn.GRU(d_model, d_model, batch_first=True)
                for _ in range(n_layers)
            ])

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Primary head: 5-min direction (5 quintile classes)
        self.primary_head = nn.Linear(d_model, n_classes)

        # Auxiliary head: 1s direction (3 classes: up/flat/down)
        self.aux_head = nn.Linear(d_model, n_aux_classes)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, d_input)

        Returns:
            primary_logits: (batch, n_classes) at last token
            aux_logits: (batch, seq_len//10, n_aux_classes) every 10th token
        """
        h = self.input_proj(x)  # (B, T, d_model)

        for layer in self.layers:
            if MAMBA_AVAILABLE:
                h = h + self.dropout(layer(h))  # residual + dropout
            else:
                out, _ = layer(h)
                h = h + self.dropout(out)

        h = self.norm(h)

        # Primary: last token
        primary_logits = self.primary_head(h[:, -1, :])

        # Auxiliary: every 10th token (= 1 second at 100ms bins)
        aux_indices = torch.arange(9, h.size(1), 10, device=h.device)
        aux_hidden = h[:, aux_indices, :]
        aux_logits = self.aux_head(aux_hidden)

        return primary_logits, aux_logits

    def get_state(self, x: torch.Tensor) -> torch.Tensor:
        """Extract d_model-dim state at every timestep."""
        h = self.input_proj(x)
        for layer in self.layers:
            if MAMBA_AVAILABLE:
                h = h + layer(h)
            else:
                out, _ = layer(h)
                h = h + out
        return self.norm(h)


class MambaBinDataset(torch.utils.data.Dataset):
    """
    Dataset for Mamba training from 100ms bin files.

    Each sample:
        features: (seq_len, 20) sequence of bins
        target_5min: int, 5-min forward return quintile at last bin
        targets_1s: (seq_len//10,) 1s direction at every 10th bin
    """

    def __init__(
        self,
        bin_dir: str,
        processed_dir: str,
        seq_len: int = 600,  # 60 seconds
        stride: int = 100,   # 10 seconds
    ):
        self.seq_len = seq_len
        self.samples = []

        bin_dir = Path(bin_dir)
        processed_dir = Path(processed_dir)

        bin_files = sorted(bin_dir.glob('mamba_bins_*.npy'))

        for bf in bin_files:
            date_str = bf.stem.replace('mamba_bins_', '')
            proc_file = processed_dir / f'{date_str}.npz'

            if not proc_file.exists():
                continue

            bins = np.load(bf, mmap_mode='r')  # (n_bins, 20)
            d = np.load(proc_file, allow_pickle=True)
            mid = d['mid']  # mid prices at 100ms cadence

            n_bins = len(bins)
            fwd_bins = 3000  # 5 minutes = 3000 bins at 100ms

            for start in range(0, n_bins - seq_len - fwd_bins, stride):
                end = start + seq_len
                self.samples.append((str(bf), str(proc_file), start, end))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        bf, pf, start, end = self.samples[idx]
        bins = np.load(bf, mmap_mode='r')
        proc = np.load(pf, allow_pickle=True)
        mid = proc['mid']

        features = torch.tensor(bins[start:end].copy(), dtype=torch.float32)

        # 5-min target: return quintile at end
        fwd_end = end + 3000
        if fwd_end < len(mid) and mid[end] > 0 and mid[fwd_end] > 0:
            fwd_ret = (mid[fwd_end] - mid[end]) / 0.25  # in ticks
        else:
            fwd_ret = 0.0

        # Convert to quintile (0-4) — will be normalized across batch
        target_5min = torch.tensor(fwd_ret, dtype=torch.float32)

        # 1s auxiliary targets: direction every 10 bins
        n_aux = self.seq_len // 10
        aux_targets = torch.zeros(n_aux, dtype=torch.long)
        for j in range(n_aux):
            bin_idx = start + (j + 1) * 10
            fwd_10_idx = bin_idx + 10  # 1 second ahead
            if fwd_10_idx < len(mid) and mid[bin_idx] > 0 and mid[fwd_10_idx] > 0:
                ret_1s = (mid[fwd_10_idx] - mid[bin_idx]) / 0.25
                if ret_1s > 0.5:
                    aux_targets[j] = 0  # up
                elif ret_1s < -0.5:
                    aux_targets[j] = 2  # down
                else:
                    aux_targets[j] = 1  # flat

        return {
            'features': features,
            'target_5min': target_5min,
            'targets_1s': aux_targets,
        }


def train_mamba(
    model: MambaEncoder,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    n_epochs: int = 30,
    lr: float = 3e-4,
    save_dir: str = 'output/checkpoints',
):
    """Training loop with cosine schedule and early stopping."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs)

    primary_criterion = nn.CrossEntropyLoss()
    aux_criterion = nn.CrossEntropyLoss()

    PRIMARY_WEIGHT = 0.4
    AUX_WEIGHT = 0.1

    best_val_loss = float('inf')
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(n_epochs):
        # Train
        model.train()
        train_loss = 0
        n_batches = 0

        for batch in train_loader:
            x = batch['features'].to(device)
            target_5min_raw = batch['target_5min'].to(device)
            aux_targets = batch['targets_1s'].to(device)

            # Quantize 5min target into quintiles within batch
            sorted_vals, sorted_idx = target_5min_raw.sort()
            n = len(sorted_vals)
            quintile_labels = torch.zeros(n, dtype=torch.long, device=device)
            for q in range(5):
                start_idx = int(q * n / 5)
                end_idx = int((q + 1) * n / 5)
                quintile_labels[sorted_idx[start_idx:end_idx]] = q

            primary_logits, aux_logits = model(x)

            loss_primary = PRIMARY_WEIGHT * primary_criterion(primary_logits, quintile_labels)

            loss_aux = 0.0
            for i in range(aux_logits.size(1)):
                loss_aux += AUX_WEIGHT * aux_criterion(aux_logits[:, i, :], aux_targets[:, i])

            loss = loss_primary + loss_aux

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        # Validation
        model.eval()
        val_loss = 0
        n_val = 0

        with torch.no_grad():
            for batch in val_loader:
                x = batch['features'].to(device)
                target_5min_raw = batch['target_5min'].to(device)

                sorted_vals, sorted_idx = target_5min_raw.sort()
                n = len(sorted_vals)
                quintile_labels = torch.zeros(n, dtype=torch.long, device=device)
                for q in range(5):
                    start_idx = int(q * n / 5)
                    end_idx = int((q + 1) * n / 5)
                    quintile_labels[sorted_idx[start_idx:end_idx]] = q

                primary_logits, _ = model(x)
                val_loss += primary_criterion(primary_logits, quintile_labels).item()
                n_val += 1

        avg_val = val_loss / max(n_val, 1)
        avg_train = train_loss / max(n_batches, 1)

        print(f"Epoch {epoch+1}/{n_epochs}: "
              f"train_loss={avg_train:.4f}, val_loss={avg_val:.4f}, "
              f"lr={scheduler.get_last_lr()[0]:.6f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), save_dir / 'mamba_v0_best.pt')
            print(f"  Saved best model (val_loss={avg_val:.4f})")

        scheduler.step()

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.4f}")
    return model


def evaluate_mamba_ic(
    model: MambaEncoder,
    bin_dir: str,
    processed_dir: str,
    seq_len: int = 600,
):
    """Extract Mamba states and compute IC against 5min returns."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device).eval()

    bin_dir = Path(bin_dir)
    processed_dir = Path(processed_dir)

    all_states = []
    all_returns = []

    bin_files = sorted(bin_dir.glob('mamba_bins_*.npy'))

    # Use last 20% of days as test
    n_test = max(1, len(bin_files) // 5)
    test_files = bin_files[-n_test:]

    with torch.no_grad():
        for bf in test_files:
            date_str = bf.stem.replace('mamba_bins_', '')
            proc_file = processed_dir / f'{date_str}.npz'
            if not proc_file.exists():
                continue

            bins = np.load(bf)
            proc = np.load(proc_file, allow_pickle=True)
            mid = proc['mid']

            # Extract state every 10 bins (1 second)
            for start in range(0, len(bins) - seq_len - 3000, 10):
                end = start + seq_len
                fwd_end = end + 3000

                if fwd_end >= len(mid):
                    break

                if mid[end] <= 0 or mid[fwd_end] <= 0:
                    continue

                x = torch.tensor(bins[start:end], dtype=torch.float32)
                x = x.unsqueeze(0).to(device)

                state = model.get_state(x)
                final_state = state[0, -1, :].cpu().numpy()

                fwd_ret = (mid[fwd_end] - mid[end]) / 0.25
                all_states.append(final_state)
                all_returns.append(fwd_ret)

    if len(all_states) < 100:
        print(f"Only {len(all_states)} samples — insufficient for IC evaluation")
        return 0.0

    states = np.array(all_states)
    returns = np.array(all_returns)

    # PCA
    from sklearn.decomposition import PCA
    pca = PCA(n_components=min(10, states.shape[1]))
    state_pca = pca.fit_transform(states)

    print(f"\n  Mamba IC Evaluation ({len(states)} samples)")
    print(f"  PCA explained variance: {pca.explained_variance_ratio_[:5]}")

    for i in range(min(10, state_pca.shape[1])):
        ic = np.corrcoef(state_pca[:, i], returns)[0, 1]
        print(f"  PC{i+1} IC: {ic:.4f}")

    best_ic = max(abs(np.corrcoef(state_pca[:, i], returns)[0, 1])
                  for i in range(state_pca.shape[1]))
    print(f"  Best single-PC IC: {best_ic:.4f}")

    # Combined IC via Ridge
    from sklearn.linear_model import Ridge
    n_train = len(states) // 2
    ridge = Ridge(alpha=1.0)
    ridge.fit(state_pca[:n_train], returns[:n_train])
    pred = ridge.predict(state_pca[n_train:])
    combined_ic = np.corrcoef(pred, returns[n_train:])[0, 1]
    print(f"  Combined 10-PC IC (Ridge): {combined_ic:.4f}")

    return combined_ic


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train', 'eval'], default='train')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seq_len', type=int, default=600)
    args = parser.parse_args()

    bin_dir = 'output/mamba_bins'
    processed_dir = 'nq_ts_rl_work/data/processed_v3'

    if args.mode == 'train':
        # Create dataset
        dataset = MambaBinDataset(bin_dir, processed_dir,
                                   seq_len=args.seq_len, stride=100)
        print(f"Dataset: {len(dataset)} samples")

        # Train/val split (80/20 temporal)
        n_train = int(0.8 * len(dataset))
        train_set = torch.utils.data.Subset(dataset, range(n_train))
        val_set = torch.utils.data.Subset(dataset, range(n_train, len(dataset)))

        train_loader = torch.utils.data.DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True,
            num_workers=4, pin_memory=True)
        val_loader = torch.utils.data.DataLoader(
            val_set, batch_size=args.batch_size, shuffle=False,
            num_workers=4, pin_memory=True)

        model = MambaEncoder()
        print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

        train_mamba(model, train_loader, val_loader,
                    n_epochs=args.epochs, lr=args.lr)

    elif args.mode == 'eval':
        model = MambaEncoder()
        ckpt = Path('output/checkpoints/mamba_v0_best.pt')
        if ckpt.exists():
            model.load_state_dict(torch.load(ckpt, map_location='cpu'))
        evaluate_mamba_ic(model, bin_dir, processed_dir)
