"""Generate all paper figures (PDF) from runs/results.json + examples.npz.

Palette for this paper: deep teal + coral on slate grey (distinct from the
palettes of the previous TSP papers). All experimental figures come from
the actual evaluation outputs of eval.py.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = f"{HERE}/figs"
os.makedirs(FIGDIR, exist_ok=True)

TEAL = "#0F766E"; CORAL = "#E4572E"; SLATE = "#475569"; GOLD = "#D9A404"
BLUE = "#2563EB"; PINK = "#C026D3"; GREY = "#94A3B8"
plt.rcParams.update({"font.size": 8, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.edgecolor": SLATE})

R = json.load(open(f"{HERE}/runs/results.json"))
EX = np.load(f"{HERE}/runs/examples.npz")
DATA = np.load(f"{HERE}/data/segments.npz", allow_pickle=True)
HIST = json.load(open(f"{HERE}/runs/waveunroll_main_history.json"))
HIST_CNN = json.load(open(f"{HERE}/runs/plain_cnn_history.json"))


def save(name):
    plt.savefig(f"{FIGDIR}/{name}.pdf", bbox_inches="tight")
    plt.close()
    print(name)


# 1 training curves
fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
ax[0].plot(HIST["train_mse"], color=TEAL, lw=1.6, label="WaveUnroll-ECG")
ax[0].plot(HIST_CNN["train_mse"], color=CORAL, lw=1.6, label="PlainCNN")
ax[0].set_yscale("log"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Train MSE")
ax[0].legend(frameon=False)
ax[1].plot(HIST["val_snr_imp"], color=TEAL, lw=1.6, marker="o", ms=3,
           label="WaveUnroll-ECG")
ax[1].plot(HIST_CNN["val_snr_imp"], color=CORAL, lw=1.6, marker="s", ms=3,
           label="PlainCNN")
ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Val. SNR improvement (dB)")
ax[1].legend(frameon=False)
save("fig_train")

# 2 SNR sweep MIT (bw)
plt.figure(figsize=(3.5, 2.6))
styles = {"WaveUnroll-ECG": (TEAL, "o-"), "PlainCNN": (CORAL, "s-"),
          "WaveletSoft": (BLUE, "^-"), "WaveletHard": (GOLD, "v-"),
          "Wiener": (PINK, "d-"), "Kalman": (SLATE, "x-"),
          "Median": (GREY, "*-")}
for name, vals in R["sweep_bw_mit"].items():
    c, st = styles[name]
    plt.plot(R["sweep_snrs"], vals, st, color=c, ms=4, lw=1.4, label=name)
plt.xlabel("Input SNR (dB)"); plt.ylabel("SNR improvement (dB)")
plt.legend(frameon=False, fontsize=6.5, ncol=2)
save("fig_sweep_mit")

# 3 QT cross-dataset bars
plt.figure(figsize=(3.5, 2.6))
names = list(R["main_qt"].keys())
vals = [R["main_qt"][n]["snr_imp"] for n in names]
cols = [TEAL if n == "WaveUnroll-ECG" else CORAL if n == "PlainCNN" else GREY
        for n in names]
plt.bar(names, vals, color=cols)
plt.ylabel("SNR improvement (dB)")
plt.xticks(rotation=18, ha="right", fontsize=7)
save("fig_qt_bar")

# 4 noise-type breakdown
plt.figure(figsize=(3.5, 2.6))
noises = ["bw", "em", "ma", "awgn"]
x = np.arange(len(noises)); w = 0.2
_names = list(R["by_noise_0db"].keys())
for i, name in enumerate(_names):
    vals = [R["by_noise_0db"][name][n] for n in noises]
    plt.bar(x + (i - (len(_names) - 1) / 2) * w, vals, w,
            color=[TEAL, CORAL, BLUE, SLATE, GOLD][i], label=name)
plt.xticks(x, ["Baseline\nwander", "Electrode\nmotion", "Muscle\nartifact", "AWGN"])
plt.ylabel("SNR improvement (dB) @ 0 dB")
plt.legend(frameon=False, fontsize=6.5)
save("fig_noise_types")

# 5 per-record MIT
plt.figure(figsize=(3.5, 2.6))
recs = list(R["per_record_mit"]["WaveUnroll-ECG"].keys())
x = np.arange(len(recs))
plt.bar(x - 0.2, [R["per_record_mit"]["WaveUnroll-ECG"][r] for r in recs], 0.4,
        color=TEAL, label="WaveUnroll-ECG")
plt.bar(x + 0.2, [R["per_record_mit"]["WaveletSoft"][r] for r in recs], 0.4,
        color=CORAL, label="WaveletSoft")
plt.xticks(x, [f"Rec. {r}" for r in recs])
plt.ylabel("SNR improvement (dB)")
plt.legend(frameon=False, fontsize=7)
save("fig_perrecord_mit")

# 6 per-record QT
plt.figure(figsize=(3.5, 2.6))
recs = list(R["per_record_qt"].keys())
plt.bar([r.replace("sel", "") for r in recs],
        [R["per_record_qt"][r] for r in recs], color=TEAL)
plt.ylabel("SNR improvement (dB)")
plt.xlabel("QT record")
save("fig_perrecord_qt")

# 7 ablation
plt.figure(figsize=(3.5, 2.6))
names = list(R["ablation"].keys())
vals = [R["ablation"][n]["snr_imp"] for n in names]
plt.barh(names[::-1], vals[::-1],
         color=[TEAL] + [GREY] * (len(names) - 2) + [CORAL])
plt.xlabel("SNR improvement (dB) @ 0 dB, mixed NSTDB noise")
save("fig_ablation")

# 8 runtime
plt.figure(figsize=(3.5, 2.6))
names = list(R["runtime_ms"].keys())
vals = [R["runtime_ms"][n] for n in names]
cols = [TEAL if n == "WaveUnroll-ECG" else GREY for n in names]
plt.barh(names[::-1], vals[::-1], color=cols[::-1])
plt.xscale("log")
plt.xlabel("Median runtime per 1024-sample segment (ms, log scale)")
save("fig_runtime")

# 9 learned thresholds
th = np.array(R["learned_thresholds"])
fig, ax = plt.subplots(figsize=(3.5, 2.6))
im = ax.imshow(th, cmap="YlOrBr", aspect="auto")
ax.set_xticks(range(th.shape[1]),
              [r"$d_4$", r"$d_3$", r"$d_2$", r"$d_1$"])
ax.set_yticks(range(th.shape[0]), [f"Stage {i + 1}" for i in range(th.shape[0])])
for i in range(th.shape[0]):
    for j in range(th.shape[1]):
        ax.text(j, i, f"{th[i, j]:.3f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, shrink=0.85)
ax.set_title("Learned threshold multipliers $a_{k,\\ell}$")
save("fig_thresholds")

# 10 scatter PRD vs improvement
plt.figure(figsize=(3.5, 2.6))
plt.scatter(R["scatter_prd"], R["scatter_imp"], s=10, color=TEAL, alpha=0.6)
plt.xlabel("PRD (%)"); plt.ylabel("SNR improvement (dB)")
save("fig_scatter")

# 11 histogram of improvements
plt.figure(figsize=(3.5, 2.6))
plt.hist(R["scatter_imp"], bins=18, color=CORAL, alpha=0.85)
plt.xlabel("SNR improvement (dB)"); plt.ylabel("Segments")
save("fig_err_hist")


def example_panel(key, title):
    fig, ax = plt.subplots(4, 1, figsize=(7, 3.4), sharex=True)
    t = np.arange(1024) / 360.0
    ax[0].plot(t, EX[key + "_clean"], color=TEAL, lw=0.9)
    ax[0].set_ylabel("Clean")
    ax[1].plot(t, EX[key + "_noisy"], color=GREY, lw=0.9)
    ax[1].set_ylabel("Noisy")
    ax[2].plot(t, EX[key + "_wav"], color=BLUE, lw=0.9)
    ax[2].set_ylabel("WaveletSoft")
    ax[3].plot(t, EX[key + "_ours"], color=CORAL, lw=0.9)
    ax[3].set_ylabel("Ours")
    ax[3].set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=9)
    save(f"fig_ex_{key}")


example_panel("mit3_bw", "MIT-BIH rec. 105 segment, bw noise, 0 dB")
example_panel("mit200_em", "MIT-BIH rec. 205 segment, em noise, 0 dB")
example_panel("mit450_ma", "MIT-BIH rec. 208 segment, ma noise, -3 dB")
example_panel("qt10_bw", "QT sel100 segment, bw noise, 0 dB")
example_panel("qt500_em", "QT sel104 segment, em noise, 3 dB")

# 17 stage progression
key = "mit3_bw"
fig, ax = plt.subplots(4, 1, figsize=(7, 3.2), sharex=True)
t = np.arange(1024) / 360.0
ax[0].plot(t, EX[key + "_noisy"], color=GREY, lw=0.9); ax[0].set_ylabel("Input")
for i in range(3):
    ax[i + 1].plot(t, EX[f"{key}_stage{i}"], color=TEAL, lw=0.9)
    ax[i + 1].set_ylabel(f"Stage {i + 1}")
ax[3].set_xlabel("Time (s)")
save("fig_stages")

# 18 QRS zoom
key = "mit200_em"
fig, ax = plt.subplots(figsize=(3.5, 2.6))
t = np.arange(1024) / 360.0
sl = slice(330, 630)
ax.plot(t[sl], EX[key + "_clean"][sl], color=TEAL, lw=1.4, label="Clean")
ax.plot(t[sl], EX[key + "_noisy"][sl], color=GREY, lw=0.9, label="Noisy")
ax.plot(t[sl], EX[key + "_ours"][sl], color=CORAL, lw=1.2, label="Ours")
ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (mV)")
ax.legend(frameon=False, fontsize=7)
save("fig_zoom_qrs")

# 19/20 worst & best
for tag in ["worst", "best"]:
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    t = np.arange(1024) / 360.0
    ax.plot(t, EX[f"{tag}_clean"], color=TEAL, lw=1.1, label="Clean")
    ax.plot(t, EX[f"{tag}_noisy"], color=GREY, lw=0.8, label="Noisy")
    ax.plot(t, EX[f"{tag}_ours"], color=CORAL, lw=1.1, label="Ours")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (mV)")
    ax.legend(frameon=False, fontsize=7)
    save(f"fig_{tag}")

# 21 noise PSDs
plt.figure(figsize=(3.5, 2.6))
for key, c, lab in [("noise_bw", GOLD, "bw"), ("noise_em", CORAL, "em"),
                    ("noise_ma", BLUE, "ma")]:
    f, p = welch(DATA[key][:200_000], fs=360, nperseg=2048)
    plt.semilogy(f, p, color=c, lw=1.1, label=lab)
f, p = welch(DATA["test_mit"][0], fs=360, nperseg=1024)
plt.semilogy(f, p, color=TEAL, lw=1.1, label="Clean ECG (rec. 105)")
plt.xlim(0, 60); plt.xlabel("Frequency (Hz)"); plt.ylabel("PSD")
plt.legend(frameon=False, fontsize=7)
save("fig_noise_psd")

# 22 wavelet coefficients before/after shrinkage
from common import build_dwt_matrix
Wm, bands = build_dwt_matrix()
key = "mit3_bw"
c_noisy = Wm @ EX[key + "_noisy"]
c_ours = Wm @ EX[key + "_ours"]
fig, ax = plt.subplots(2, 1, figsize=(7, 2.8), sharex=True)
ax[0].plot(c_noisy, color=GREY, lw=0.7); ax[0].set_ylabel("Noisy coeffs.")
ax[1].plot(c_ours, color=TEAL, lw=0.7); ax[1].set_ylabel("Denoised coeffs.")
for a in ax:
    for s, e, k in bands:
        a.axvline(s, color=CORAL, lw=0.5, ls="--")
ax[1].set_xlabel("Coefficient index (band boundaries dashed)")
save("fig_coeffs")

# 23 PSD clean/noisy/ours
plt.figure(figsize=(3.5, 2.6))
for sig, c, lab in [(EX[key + "_clean"], TEAL, "Clean"),
                    (EX[key + "_noisy"], GREY, "Noisy"),
                    (EX[key + "_ours"], CORAL, "Ours")]:
    f, p = welch(sig, fs=360, nperseg=512)
    plt.semilogy(f, p, color=c, lw=1.1, label=lab)
plt.xlim(0, 60); plt.xlabel("Frequency (Hz)"); plt.ylabel("PSD")
plt.legend(frameon=False, fontsize=7)
save("fig_spectrum")

# 24 residual vs true noise
plt.figure(figsize=(3.5, 2.6))
t = np.arange(1024) / 360.0
plt.plot(t, EX[key + "_noise"], color=SLATE, lw=0.9, label="True noise")
plt.plot(t, EX[key + "_noisy"] - EX[key + "_ours"], color=CORAL, lw=0.9,
         label="Removed (noisy $-$ ours)")
plt.xlabel("Time (s)"); plt.ylabel("Amplitude (mV)")
plt.legend(frameon=False, fontsize=7)
save("fig_residual")

print("figures done:", len(os.listdir(FIGDIR)))
