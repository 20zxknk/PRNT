"""Throughput benchmark for `FastBalatroVecEnv` (with and without score previews) and bf16 matmul.

Defaults to small thread/env counts (`--threads 4 --envs 32`); raise them to match your CPU.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from prnt.env import FastBalatroVecEnv


def bench_env(
    num_envs: int,
    num_threads: int,
    num_steps: int,
    *,
    zero_previews: bool,
) -> float:
    rng = np.random.default_rng(0)
    env = FastBalatroVecEnv(
        num_envs=num_envs,
        num_threads=num_threads,
        seed=0,
        max_free_moves=4,
        zero_previews=zero_previews,
    )
    batch = env.reset()
    t0 = time.perf_counter()
    for _ in range(num_steps):
        masks = batch.action_mask
        scores = rng.random(masks.shape, dtype=np.float32)
        scores[~masks] = -1.0
        actions = np.argmax(scores, axis=1)
        batch = env.step(actions)
    dt = time.perf_counter() - t0
    total_steps = num_envs * num_steps
    sps = total_steps / dt
    mode = "no-previews" if zero_previews else "exact-previews"
    print(
        f"FastBalatroVecEnv [{mode}] ({num_envs} envs, {num_threads} threads): "
        f"{sps:,.0f} steps/sec ({total_steps:,} steps in {dt:.2f}s)"
    )
    return sps


def bench_gpu_bf16() -> None:
    if not torch.cuda.is_available():
        print("CUDA not available; skipping GPU check.")
        return
    device = torch.device("cuda")
    x = torch.randn(512, 54, 256, device=device, dtype=torch.bfloat16)
    encoder = torch.nn.TransformerEncoder(
        torch.nn.TransformerEncoderLayer(
            d_model=256,
            nhead=8,
            dim_feedforward=1024,
            batch_first=True,
            norm_first=True,
            dtype=torch.bfloat16,
            device=device,
        ),
        num_layers=6,
    )
    with torch.inference_mode():
        for _ in range(5):
            _ = encoder(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            _ = encoder(x)
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ms = 1000.0 * dt / iters
    name = torch.cuda.get_device_name(0)
    throughput = 512 / (dt / iters)
    print(
        f"GPU ({name}): 6-layer bf16 Transformer [512, 54, 256] = "
        f"{ms:.2f} ms/fwd ({throughput:,.0f} states/sec)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="FastBalatroVecEnv throughput benchmark.")
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    bench_env(args.envs, args.threads, args.steps, zero_previews=False)
    bench_env(args.envs, args.threads, args.steps, zero_previews=True)
    bench_gpu_bf16()


if __name__ == "__main__":
    main()
