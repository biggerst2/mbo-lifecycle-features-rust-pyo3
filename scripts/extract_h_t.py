#!/usr/bin/env python3
"""Extract h_t from frozen world model and save to disk.

This runs in a separate process to avoid CUDA graph memory corruption
affecting subsequent LGBM runs.
"""
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from mwm.models.world_model import MambaRSSM, WorldModelConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("extract_h_t")


def _setup_cuda_graph(model, B, device):
    cfg = model.config
    r_t_buf = torch.zeros(B, cfg.r_dim, device=device)
    h_buf = torch.zeros(B, cfg.h_dim, device=device)
    z_flat_buf = torch.ones(B, cfg.z_dim, device=device) / cfg.z_classes

    for _ in range(3):
        inp = torch.cat([z_flat_buf, r_t_buf], dim=-1)
        inp_proc = model.obs_preprocess(inp)
        h_buf = model.gru(inp_proc, h_buf)
        post_input = torch.cat([h_buf, r_t_buf], dim=-1)
        logits_raw = model.posterior_net(post_input)
        logits = logits_raw.view(B, cfg.z_categories, cfg.z_classes)
        probs = torch.softmax(logits, dim=-1)
        probs = (1 - cfg.unimix_ratio) * probs + cfg.unimix_ratio / cfg.z_classes
        z = torch.zeros_like(probs)
        z.scatter_(-1, probs.argmax(dim=-1, keepdim=True), 1.0)
        z_flat_buf = z.reshape(B, -1)
    torch.cuda.synchronize()

    h_buf = torch.zeros(B, cfg.h_dim, device=device)
    z_flat_buf = torch.ones(B, cfg.z_dim, device=device) / cfg.z_classes
    r_t_buf = torch.zeros(B, cfg.r_dim, device=device)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        inp = torch.cat([z_flat_buf, r_t_buf], dim=-1)
        inp_proc = model.obs_preprocess(inp)
        h_new = model.gru(inp_proc, h_buf)
        post_input = torch.cat([h_new, r_t_buf], dim=-1)
        logits_raw = model.posterior_net(post_input)
        logits = logits_raw.view(B, cfg.z_categories, cfg.z_classes)
        probs = torch.softmax(logits, dim=-1)
        probs = (1 - cfg.unimix_ratio) * probs + cfg.unimix_ratio / cfg.z_classes
        z = torch.zeros_like(probs)
        z.scatter_(-1, probs.argmax(dim=-1, keepdim=True), 1.0)
        z_flat_new = z.reshape(B, -1)

    return g, r_t_buf, h_buf, z_flat_buf, h_new, z_flat_new


@torch.no_grad()
def _extract_h_batch_cudagraph(graph_state, r_data, lengths, h_dim):
    g, r_t_buf, h_buf, z_flat_buf, h_new, z_flat_new = graph_state
    B, T_max, _ = r_data.shape

    h_buf.zero_()
    z_flat_buf.fill_(1.0 / 32)

    h_out = np.empty((B, T_max, h_dim), dtype=np.float32)
    STORE_INTERVAL = 64
    h_gpu_buf = torch.empty(B, STORE_INTERVAL, h_dim, device=r_data.device)

    for chunk_start in range(0, T_max, STORE_INTERVAL):
        chunk_end = min(chunk_start + STORE_INTERVAL, T_max)
        for j, t in enumerate(range(chunk_start, chunk_end)):
            r_t_buf.copy_(r_data[:, t])
            g.replay()
            h_buf.copy_(h_new)
            z_flat_buf.copy_(z_flat_new)
            h_gpu_buf[:, j] = h_new
        actual_len = chunk_end - chunk_start
        h_out[:, chunk_start:chunk_end] = h_gpu_buf[:, :actual_len].cpu().numpy()

    results = []
    for i, L in enumerate(lengths):
        if L > 0:
            results.append(h_out[i, :L])
        else:
            results.append(np.empty((0, h_dim), dtype=np.float32))
    return results


def main():
    from sklearn.decomposition import PCA

    rt_dir = Path("mwm/data/r_t_sequences/500ms")
    output_path = Path("output/h_t_pca64_cache.npz")

    if output_path.exists():
        logger.info(f"h_t cache already exists at {output_path}, skipping extraction")
        return

    batch_size = 4
    device = "cuda"

    cfg = WorldModelConfig()
    model = MambaRSSM(cfg)
    state_dict = torch.load(
        "mwm/artifacts/world_model/frozen_world_model.pt",
        map_location="cpu", weights_only=False,
    )
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    logger.info(f"Loaded frozen world model (h_dim={cfg.h_dim})")

    rt_files = sorted(rt_dir.glob("*_rt.npz"))
    logger.info(f"Found {len(rt_files)} r_t sequence files")

    graph_state = _setup_cuda_graph(model, batch_size, device)
    logger.info("CUDA graph captured")

    all_h_t = []
    all_ts = []

    t0 = time.time()
    for batch_start in range(0, len(rt_files), batch_size):
        batch_end = min(batch_start + batch_size, len(rt_files))
        batch_files = rt_files[batch_start:batch_end]

        actual_B = len(batch_files)
        if actual_B < batch_size:
            del graph_state
            torch.cuda.empty_cache()
            graph_state = _setup_cuda_graph(model, actual_B, device)

        batch_r_t = []
        batch_ts = []
        batch_lens = []
        for fpath in batch_files:
            d = np.load(fpath)
            r_t = d["r_t"]
            ts = d["timestamps"]
            if len(r_t) < 2:
                batch_r_t.append(np.zeros((2, 128), dtype=np.float32))
                batch_ts.append(np.zeros(2, dtype=np.int64))
                batch_lens.append(0)
            else:
                batch_r_t.append(r_t)
                batch_ts.append(ts)
                batch_lens.append(len(r_t))

        if all(L == 0 for L in batch_lens):
            continue

        max_len = max(batch_lens)
        B = len(batch_r_t)
        padded = np.zeros((B, max_len, 128), dtype=np.float32)
        for i, r in enumerate(batch_r_t):
            padded[i, :len(r)] = r

        r_batch = torch.from_numpy(padded).to(device)
        t0_batch = time.time()
        day_results = _extract_h_batch_cudagraph(graph_state, r_batch, batch_lens, cfg.h_dim)

        for i, (h_day, ts_day, L) in enumerate(zip(day_results, batch_ts, batch_lens)):
            if L > 0:
                all_h_t.append(h_day)
                all_ts.append(ts_day)

        elapsed = time.time() - t0_batch
        logger.info(f"  Batch {batch_start//batch_size + 1}/"
                    f"{(len(rt_files) + batch_size - 1)//batch_size}: "
                    f"{B} days, max_len={max_len}, {elapsed:.1f}s")

        del r_batch
        torch.cuda.empty_cache()

    del graph_state, model
    torch.cuda.empty_cache()

    h_t_all = np.concatenate(all_h_t)
    ts_all = np.concatenate(all_ts)
    logger.info(f"Extracted h_t: {h_t_all.shape}")

    # PCA to 64
    pca = PCA(n_components=64)
    h_t_pca = pca.fit_transform(h_t_all).astype(np.float32)
    explained = pca.explained_variance_ratio_.sum()
    logger.info(f"PCA 256 -> 64, explained variance: {explained:.3f}")

    # Save using np.save (not savez_compressed) to avoid corruption on segfault
    # Save arrays separately
    output_h = output_path.parent / "h_t_pca64.npy"
    output_ts = output_path.parent / "h_t_timestamps.npy"
    np.save(output_h, h_t_pca)
    np.save(output_ts, ts_all)

    # Write a marker file
    marker = output_path.parent / "h_t_extraction_done.txt"
    with open(marker, "w") as f:
        f.write(f"shape={h_t_pca.shape}\n")
        f.write(f"explained_variance={explained:.4f}\n")
        f.write(f"time={time.time()-t0:.0f}s\n")
    logger.info(f"Saved h_t to {output_h} and {output_ts}")
    logger.info(f"Total time: {time.time()-t0:.0f}s")

    # Exit immediately to avoid CUDA graph cleanup segfault
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
