"""Evaluate all methods on the MIT-BIH test records and the QT Database
(cross-dataset), over NSTDB noise types and input SNRs.

Outputs runs/results.json (all aggregates used in the paper tables) and
runs/examples.npz (segments used by make_figs.py).
"""
import json
import os
import time

import numpy as np
import torch

torch.set_num_threads(1)

from common import add_noise_at_snr, build_dwt_matrix, metrics, snr_in  # noqa: E402
from model import WaveUnrollECG  # noqa: E402
from baselines import PlainCNN, BASELINE_FUNCS, wavelet_soft, wavelet_hard  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 2026
W, BANDS = build_dwt_matrix()
NOISE_KEYS = {"bw": "noise_bw", "em": "noise_em", "ma": "noise_ma"}


def load_model(name, **kw):
    ck = torch.load(f"{HERE}/runs/{name}.pt", weights_only=False)
    m = WaveUnrollECG(**kw) if name != "plain_cnn" else PlainCNN()
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def torch_run(model, noisy):
    single = noisy.ndim == 1
    arr = noisy[None] if single else noisy
    with torch.no_grad():
        out = model(torch.tensor(arr, dtype=torch.float32)).numpy()
    return out[0] if single else out


def eval_segments(model_fn, clean, data, noise_kind, snr_db, rng, limit=None):
    """Return per-segment metric dicts averaged, plus raw lists."""
    idx = np.arange(len(clean))
    if limit:
        idx = idx[:limit]
    rows = []
    for i in idx:
        c = clean[i].astype(np.float64)
        if noise_kind == "awgn":
            scale = np.sqrt(np.mean(c ** 2) / (10 ** (snr_db / 10.0)))
            noisy = c + rng.standard_normal(len(c)) * scale
        else:
            noisy, _ = add_noise_at_snr(c, data[NOISE_KEYS[noise_kind]], snr_db, rng)
        est = model_fn(noisy.astype(np.float32))
        m = metrics(c, est)
        m["snr_in"] = snr_in(c, noisy)
        m["snr_imp"] = m["snr_out"] - m["snr_in"]
        rows.append(m)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    agg_std = {k + "_std": float(np.std([r[k] for r in rows])) for k in rows[0]}
    return {**agg, **agg_std}, rows


def main():
    data = np.load(f"{HERE}/data/segments.npz", allow_pickle=True)
    data = {k: data[k] for k in data.files}
    rng = np.random.default_rng(SEED)
    results = {}

    models = {
        "WaveUnroll-ECG": load_model("waveunroll_main", stages=3,
                                      use_residual=True, learnable_thresh=True),
        "PlainCNN": load_model("plain_cnn"),
        "Abl-NoResidual": load_model("abl_no_residual", stages=3,
                                     use_residual=False, learnable_thresh=True),
        "Abl-FixedThresh": load_model("abl_fixed_thresh", stages=3,
                                      use_residual=True, learnable_thresh=False),
        "Abl-Stage1": load_model("abl_stage1", stages=1,
                                 use_residual=True, learnable_thresh=True),
        "Abl-Haar": load_model("abl_haar", stages=3, use_residual=True,
                               learnable_thresh=True, wavelet="haar"),
    }
    learned = {k: (lambda m: (lambda x: torch_run(m, x)))(m)
               for k, m in models.items()}
    classical = {
        "Median": BASELINE_FUNCS["Median"],
        "SavGol": BASELINE_FUNCS["SavGol"],
        "Wiener": BASELINE_FUNCS["Wiener"],
        "WaveletSoft": lambda x: wavelet_soft(x.astype(np.float64), W, BANDS),
        "WaveletHard": lambda x: wavelet_hard(x.astype(np.float64), W, BANDS),
        "Kalman": BASELINE_FUNCS["Kalman"],
        "HighPass": BASELINE_FUNCS["HighPass"],
    }
    all_methods = {**classical, **learned}

    # ---- Main table: MIT test, mixed NSTDB noise, SNR in {-6,0,6}, 120 segs
    main_rows = {}
    for name, fn in all_methods.items():
        per = []
        for nk in ["bw", "em", "ma"]:
            for snr in [-6, 0, 6]:
                agg, _ = eval_segments(fn, data["test_mit"], data, nk, snr,
                                       rng, limit=40)
                per.append(agg)
        main_rows[name] = {k: float(np.mean([p[k] for p in per]))
                           for k in ["snr_imp", "rmse", "prd", "snr_out"]}
        print("MIT main", name, main_rows[name], flush=True)
    results["main_mit"] = main_rows

    # ---- Cross-dataset: QT test, same protocol, learned + key classical
    qt_rows = {}
    for name in ["WaveUnroll-ECG", "PlainCNN", "WaveletSoft", "Wiener", "Kalman",
                 "HighPass"]:
        fn = all_methods[name]
        per = []
        for nk in ["bw", "em", "ma"]:
            for snr in [-6, 0, 6]:
                agg, _ = eval_segments(fn, data["test_qt"], data, nk, snr,
                                       rng, limit=40)
                per.append(agg)
        qt_rows[name] = {k: float(np.mean([p[k] for p in per]))
                         for k in ["snr_imp", "rmse", "prd", "snr_out"]}
        print("QT main", name, qt_rows[name], flush=True)
    results["main_qt"] = qt_rows

    # ---- SNR sweep on MIT (bw noise), key methods
    sweep = {}
    for name in ["WaveUnroll-ECG", "PlainCNN", "WaveletSoft", "WaveletHard",
                 "Wiener", "Kalman", "Median"]:
        vals = []
        for snr in [-6, -3, 0, 3, 6, 9, 12]:
            agg, _ = eval_segments(all_methods[name], data["test_mit"], data,
                                   "bw", snr, rng, limit=40)
            vals.append(agg["snr_imp"])
        sweep[name] = vals
        print("sweep bw", name, [round(v, 2) for v in vals], flush=True)
    results["sweep_bw_mit"] = sweep
    results["sweep_snrs"] = [-6, -3, 0, 3, 6, 9, 12]

    # ---- Noise-type breakdown at 0 dB on MIT
    by_noise = {}
    for name in ["WaveUnroll-ECG", "PlainCNN", "WaveletSoft", "Kalman", "HighPass"]:
        by_noise[name] = {}
        for nk in ["bw", "em", "ma", "awgn"]:
            agg, _ = eval_segments(all_methods[name], data["test_mit"], data,
                                   nk, 0, rng, limit=60)
            by_noise[name][nk] = agg["snr_imp"]
    results["by_noise_0db"] = by_noise

    # ---- Per-record breakdown (MIT test records, bw, 0 dB)
    recs = data["test_mit_recs"]
    per_rec = {}
    for name in ["WaveUnroll-ECG", "WaveletSoft"]:
        per_rec[name] = {}
        for r in sorted(set(recs.tolist())):
            sub = data["test_mit"][recs == r]
            agg, _ = eval_segments(all_methods[name], sub, data, "bw", 0,
                                   rng, limit=50)
            per_rec[name][r] = agg["snr_imp"]
    results["per_record_mit"] = per_rec
    qrecs = data["test_qt_recs"]
    per_rec_qt = {}
    for r in sorted(set(qrecs.tolist())):
        sub = data["test_qt"][qrecs == r]
        agg, _ = eval_segments(learned["WaveUnroll-ECG"], sub, data, "bw", 0,
                               rng, limit=50)
        per_rec_qt[r] = agg["snr_imp"]
    results["per_record_qt"] = per_rec_qt

    # ---- Ablation table (MIT, bw+em+ma, 0 dB)
    abl = {}
    for name in ["WaveUnroll-ECG", "Abl-NoResidual", "Abl-FixedThresh",
                 "Abl-Stage1", "Abl-Haar", "PlainCNN"]:
        per = []
        for nk in ["bw", "em", "ma"]:
            agg, _ = eval_segments(learned[name], data["test_mit"], data, nk,
                                   0, rng, limit=40)
            per.append(agg)
        abl[name] = {k: float(np.mean([p[k] for p in per]))
                     for k in ["snr_imp", "rmse", "prd"]}
    results["ablation"] = abl

    # ---- Runtime (per 1024-sample segment, ms)
    rng2 = np.random.default_rng(7)
    clean0 = data["test_mit"][0].astype(np.float64)
    noisy0, _ = add_noise_at_snr(clean0, data["noise_bw"], 0.0, rng2)
    runtime = {}
    for name, fn in all_methods.items():
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            fn(noisy0.astype(np.float32))
            ts.append((time.perf_counter() - t0) * 1000)
        runtime[name] = float(np.median(ts))
    results["runtime_ms"] = runtime

    # ---- Per-segment scatter data for ours (MIT, bw, 0 dB, 120 segs)
    _, rows = eval_segments(learned["WaveUnroll-ECG"], data["test_mit"], data,
                            "bw", 0, rng, limit=120)
    results["scatter_prd"] = [r["prd"] for r in rows]
    results["scatter_imp"] = [r["snr_imp"] for r in rows]

    # ---- Learned thresholds
    results["learned_thresholds"] = models["WaveUnroll-ECG"].learned_thresholds().tolist()
    results["learned_gammas"] = models["WaveUnroll-ECG"].learned_gammas().tolist()
    results["learned_gammas_nores"] = models["Abl-NoResidual"].learned_gammas().tolist()
    results["learned_thresholds_haar"] = models["Abl-Haar"].learned_thresholds().tolist()

    with open(f"{HERE}/runs/results.json", "w") as f:
        json.dump(results, f, indent=1)

    # ---- Example segments for figures
    ex = {}
    rng3 = np.random.default_rng(99)
    cases = [("mit", 3, "bw", 0.0), ("mit", 200, "em", 0.0),
             ("mit", 450, "ma", -3.0), ("qt", 10, "bw", 0.0),
             ("qt", 500, "em", 3.0)]
    for tag, idx, nk, snr in cases:
        clean = (data["test_mit"] if tag == "mit" else data["test_qt"])[idx].astype(np.float64)
        noisy, nz = add_noise_at_snr(clean, data[NOISE_KEYS[nk]], snr, rng3)
        ours, stages = None, None
        with torch.no_grad():
            out, st = models["WaveUnroll-ECG"](
                torch.tensor(noisy[None].astype(np.float32)), return_stages=True)
            ours = out.numpy()[0]
            stages = [s.numpy()[0, 0] for s in st]
        key = f"{tag}{idx}_{nk}"
        ex[key + "_clean"] = clean
        ex[key + "_noisy"] = noisy
        ex[key + "_noise"] = nz
        ex[key + "_ours"] = ours
        ex[key + "_wav"] = wavelet_soft(noisy, W, BANDS)
        for si, sarr in enumerate(stages):
            ex[f"{key}_stage{si}"] = sarr
    # worst / best segment of ours (bw, 0 dB) among first 120 MIT test segs
    imps = np.array(results["scatter_imp"])
    worst_i, best_i = int(np.argmin(imps)), int(np.argmax(imps))
    for tag, i in [("worst", worst_i), ("best", best_i)]:
        clean = data["test_mit"][i].astype(np.float64)
        noisy, _ = add_noise_at_snr(clean, data["noise_bw"], 0.0, rng3)
        ex[f"{tag}_clean"] = clean
        ex[f"{tag}_noisy"] = noisy
        ex[f"{tag}_ours"] = torch_run(models["WaveUnroll-ECG"],
                                      noisy[None].astype(np.float32))[0]
        ex[f"{tag}_imp"] = np.array([imps[i]])
    np.savez_compressed(f"{HERE}/runs/examples.npz", **ex)
    print("saved results.json and examples.npz")


if __name__ == "__main__":
    main()
