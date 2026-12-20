"""Train WaveUnroll-ECG, the plain-CNN baseline and the ablation variants.

Protocol (identical for every learned model): clean segments from the
MIT-BIH training records, corrupted on the fly with NSTDB bw/em/ma noise
or AWGN at a uniformly sampled SNR in {-6,-3,0,3,6,9,12} dB, Adam
(lr 1e-3, cosine decay), MSE loss, seed 42, single CPU thread.
Checkpoints and per-epoch histories are written to runs/.
"""
import json
import os
import time

import numpy as np
import torch

torch.set_num_threads(1)

from common import add_noise_at_snr  # noqa: E402
from model import WaveUnrollECG, count_params  # noqa: E402
from baselines import PlainCNN  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42
SNR_CHOICES = [-6, -3, 0, 3, 6, 9, 12]
NOISE_KEYS = ["noise_bw", "noise_em", "noise_ma"]


def make_batch(clean, data, rng, device):
    idx = rng.integers(0, len(clean), size=len(clean) if False else 32)
    xb = clean[idx]
    noisy = np.empty_like(xb)
    for i in range(len(xb)):
        kind = rng.integers(0, 4)
        snr = float(rng.choice(SNR_CHOICES))
        if kind == 3:
            scale = np.sqrt(np.mean(xb[i] ** 2) / (10 ** (snr / 10.0)))
            nz = rng.standard_normal(len(xb[i])) * scale
            noisy[i] = xb[i] + nz
        else:
            noisy[i], _ = add_noise_at_snr(
                xb[i].astype(np.float64), data[NOISE_KEYS[kind]], snr, rng)
    return (torch.tensor(noisy, dtype=torch.float32, device=device),
            torch.tensor(xb, dtype=torch.float32, device=device))


def train_one(name, model, data, epochs, device="cpu"):
    rng = np.random.default_rng(SEED)
    clean = data["train_mit"]
    val = data["test_mit"][:64]
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    steps = len(clean) // 32
    hist = {"train_mse": [], "val_snr_imp": []}
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for _ in range(steps):
            x, y = make_batch(clean, data, rng, device)
            opt.zero_grad()
            pred = model(x)
            loss = torch.mean((pred - y) ** 2)
            loss.backward()
            opt.step()
            tot += float(loss)
        sched.step()
        model.eval()
        with torch.no_grad():
            vrng = np.random.default_rng(123)
            imp = []
            for i in range(0, len(val), 32):
                xb = val[i:i + 32]
                noisy = np.stack([
                    add_noise_at_snr(s.astype(np.float64), data["noise_bw"],
                                     0.0, vrng)[0] for s in xb]).astype(np.float32)
                pred = model(torch.tensor(noisy)).numpy()
                mse_n = np.mean((noisy - xb) ** 2, axis=1)
                mse_p = np.mean((pred - xb) ** 2, axis=1)
                imp += list(10 * np.log10(mse_n / np.maximum(mse_p, 1e-12)))
        hist["train_mse"].append(tot / steps)
        hist["val_snr_imp"].append(float(np.mean(imp)))
        print(f"[{name}] epoch {ep + 1}/{epochs} mse={tot / steps:.5f} "
              f"val SNRimp(bw,0dB)={np.mean(imp):.2f} dB", flush=True)
    dt = time.time() - t0
    os.makedirs(f"{HERE}/runs", exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "params": count_params(model), "train_seconds": dt,
                "epochs": epochs},
               f"{HERE}/runs/{name}.pt")
    with open(f"{HERE}/runs/{name}_history.json", "w") as f:
        json.dump(hist, f, indent=1)
    print(f"[{name}] done in {dt:.1f}s, params={count_params(model)}")
    return hist


def main():
    data = np.load(f"{HERE}/data/segments.npz", allow_pickle=True)
    data = {k: data[k] for k in data.files}
    jobs = [
        ("waveunroll_main", WaveUnrollECG(stages=3, use_residual=True,
                                          learnable_thresh=True), 25),
        ("plain_cnn", PlainCNN(), 25),
        ("abl_no_residual", WaveUnrollECG(stages=3, use_residual=False,
                                          learnable_thresh=True), 12),
        ("abl_fixed_thresh", WaveUnrollECG(stages=3, use_residual=True,
                                           learnable_thresh=False), 12),
        ("abl_stage1", WaveUnrollECG(stages=1, use_residual=True,
                                     learnable_thresh=True), 12),
        ("abl_haar", WaveUnrollECG(stages=3, use_residual=True,
                                   learnable_thresh=True, wavelet="haar"), 12),
    ]
    summary = {}
    for name, model, epochs in jobs:
        hist = train_one(name, model, data, epochs)
        summary[name] = {"final_val_snr_imp": hist["val_snr_imp"][-1],
                         "params": count_params(model)}
    with open(f"{HERE}/runs/train_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
