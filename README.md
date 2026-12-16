# mbo-lifecycle-features-rust-pyo3

## What it is

A feature engine and model lab for order-by-order (MBO) data of CME Nasdaq-100 futures (NQ). It tracks every order from add to cancel or fill, turns that into per-order lifecycle features, aggregates events into 100 ms bins for a sequence model, and tests whether any of it predicts short-horizon direction. The hot path is written in Rust and exposed to Python with PyO3. On top sit a Mamba encoder, PPO reinforcement-learning agents and combinatorial purged cross-validation (CPCV).

Outcome in one line: the engineering works, the prediction did not. The Mamba encoder failed its pre-set gate, the RL agents lost money out of sample, and the lifecycle features did not pass CPCV.

## Architecture

**Rust engine** (`rust_engine/src/lib.rs`, 924 lines, PyO3 0.23 and `numpy`, built with maturin). An order book keyed by price (`BTreeMap`) plus an order map, time-indexed deques for rolling windows, and three functions exported to Python:

- `process_day`: replays one day of MBO events (timestamp, action, side, price, size, order id) and returns 30 lifecycle features per second as a NumPy array.
- `compute_mamba_bins`: the 100 ms, 20-feature bins used by the sequence model.
- `process_actor_day`: assigns completed orders to pre-fitted "actor" clusters (k-means centroids on five order traits) and returns per-cluster flow and intensity features.

**Python reference implementation** (`nq_mbo/`): `order_state_tracker.py` (per-order state, completed orders, iceberg events), `mbo_lifecycle_features.py` (the 30 features in five groups: lifecycle 11, iceberg detection 5, spoofing signatures 4, flow and aggression 5, market-maker activity 5; all backward-looking), `actor_features.py`, `mamba_bins.py` (the 20 bin features: level-1 order-flow imbalance, queue imbalance, microprice, spread, cancel-to-trade ratio, depth on three levels and so on), `process_day.py`.

**Mamba encoder** (`nq_mbo/mamba_encoder.py`, trained by `scripts/train_mamba_v1*.py`):

- Input: sequences of 600 bins of 100 ms (60 seconds), 20 features per bin, normalised with train-set statistics.
- `Linear(20, 256)`, then 6 Mamba blocks (`mamba_ssm`, d_state 32, expand 2) with residual connections, then LayerNorm.
- Primary head `Linear(256, 5)` on the last token: 5-minute forward return quintile. Auxiliary head `Linear(256, 3)` on every 10th token: 1-second direction.
- Loss: cross-entropy, primary weight 1.0, auxiliary 0.1. 2,782,472 parameters. Batch 64, warm-up of 3 epochs then cosine decay (configured peak 1e-4), configured for 30 epochs (the v1 run logged 16, the clean-label run 30), 90 training days and 28 validation days.
- Gate: the encoder's hidden states are fed to a LightGBM model; the information coefficient (IC) of that model against the forward return must reach 0.0458 to pass (0.020 for partial).

An earlier run (`train_mamba.py`, v0) fell back to a 6-layer GRU stub because `mamba_ssm` was not installed; the summary file says so.

**PPO agents** (`scripts/rl_vol_gated_v2.py`, `rl_vol_gated_v3.py`, `rl_vol_gated_mfe.py`, `rl_push_top.py`): a shared MLP actor-critic (`Linear(obs, 256)`, `Linear(256, 128)`, separate policy and value heads), clipped PPO objective (clip 0.2, GAE lambda 0.95, gamma 0.99, learning rate 3e-4, gradient clipping 0.5). The agents trade only when a LightGBM volatility gate (forecast of maximum favourable excursion) is open, with a hard stop and a round-trip cost in the reward. `rl_push_top.py` is a variant that learns when to fade a fast push.

**CPCV** (`scripts/run_cpcv.py`, `run_cpcv_de*.py`, `cpcv_full_and_backtest.py`): purged combinatorial cross-validation with an embargo between train and test blocks, IC per split, probability of backtest overfitting (PBO), LightGBM as the learner. `run_cpcv_de*.py` also tests 64 principal components of a world model's hidden state as features (the world model is a separate project and is not included).

## What I ran and what happened

All numbers come from the files in `results/`.

- **Mamba v0 (GRU stub)**: best IC 0.031 at epoch 3, then over-fitting (`training_summary.json`). Not a Mamba result.
- **Mamba v1**: best validation IC 0.0139 at epoch 1, after which validation loss rose while training loss fell. The LightGBM model on the encoder states scored IC -0.013. Gate: **FAIL** (`mamba_v1_summary.json`, `mamba_v1_train.log`).
- **Mamba v1 on a corrected label**: I later found that the forward-return label differed from a clean mid-to-mid return, so I retrained on the corrected label. Best IC 0.006 at epoch 1 (`mamba_v1_clean_summary.json`). Still no signal.
- **Lifecycle and actor features under CPCV** (147 days, 10 splits): the 15 best actor features reached mean IC 0.005 (t 0.95, PBO 0.3); the 94-feature baseline -0.005; both combined -0.0035. `gate_passed: false` (`cpcv_full_validation.json`).
- **PPO, volatility-gated (v3)**: validation 6,719 trades with win rate 25 % and a loss; on the test days the policy degenerated to thousands of very short trades per day and lost on every day (`rl_results_v3.json`).
- **PPO push-fade**: the agent learned to enter at once on every event, which is the same as the rule-based baseline; both had negative average result per trade after cost on the test set (`rl_push_top_results.json`).

My project-level conclusion from these and related runs was that MBO data, as I used it, carries no usable direction signal at these horizons and belongs on the execution side, not the signal side.

## Repository layout

```
rust_engine/   Cargo.toml, pyproject.toml (maturin), src/lib.rs, CI workflow
nq_mbo/        Python reference implementation, Mamba encoder
scripts/       training, CPCV, RL and processing scripts
results/       training summaries and validation results (metrics only)
```

## How to run

```
pip install -r requirements.txt
cd rust_engine && maturin develop --release     # builds the rust_engine module
```

`mamba_ssm` needs a CUDA build that matches the installed PyTorch.

Data needed and not included: monthly NQ MBO files from Databento (`NQ_MBO_YYYY-MM.dbn.zst`). This is licensed market data and must be obtained from the vendor. Several scripts also read preprocessed bars and labels from a sibling project (`nq_ts_rl_work/data/processed_v3`, with its `src` package) and a frozen world-model checkpoint (`mwm/...`), neither of which is part of this repository. Paths are relative to the repository root and its parent folder, as they were in my working tree; expect to adjust them. No checkpoints are included.

## Limitations

- No result here shows predictive skill; the repository documents the attempt and the failure.
- The scripts are research scripts with hard-coded constants and paths, not a packaged library.
- The training and processing scripts depend on code from other projects of mine that is not included, so they do not run out of the box.
- The Rust engine and the Python tracker were written to agree, but I am not including the parity check data that compared them.
