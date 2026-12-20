"""Standalone high-resolution PNG of the WaveUnroll-ECG architecture,
drawn in the sub-panel style: horizontal flow, (a)-(d) panels with icons,
formulas and parameters, feedback arrow. Palette: deep teal / coral / gold.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

TEAL = "#0F766E"; CORAL = "#E4572E"; GOLD = "#D9A404"; SLATE = "#475569"
LIGHT = "#ECFDF5"; LIGHT2 = "#FFF7ED"; LIGHT3 = "#FEFCE8"; LIGHT4 = "#F0F9FF"

fig, ax = plt.subplots(figsize=(13.5, 4.6), dpi=300)
ax.set_xlim(0, 135); ax.set_ylim(0, 46); ax.axis("off")
rng = np.random.default_rng(3)
t = np.linspace(0, 10, 400)


def ecg_wave(amp=1.0, wander=0.0, noise=0.0):
    y = np.zeros_like(t)
    for c in [1.5, 4.0, 6.5, 9.0]:
        y += amp * np.exp(-((t - c) ** 2) / 0.004) * 1.6
        y += amp * 0.25 * np.exp(-((t - c + 0.35) ** 2) / 0.02)
        y += amp * 0.35 * np.exp(-((t - c - 0.45) ** 2) / 0.03)
    y += wander * np.sin(t * 1.4)
    if noise:
        y += noise * rng.standard_normal(len(t))
    return y


def panel(x, y, w, h, face, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4",
                                fc=face, ec=SLATE, lw=1.1, linestyle="--"))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", fontsize=10.5,
            fontweight="bold", color=SLATE)


def mini(x, y, w, h, ysig, color, lw=1.2):
    axx = fig.add_axes([x / 135, y / 46, w / 135, h / 46])
    axx.plot(t, ysig, color=color, lw=lw)
    axx.axis("off")
    return axx


def arrow(x1, y1, x2, y2, color=SLATE, style="-|>", lw=1.4, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=13, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}"))


# input
mini(1.5, 26, 15, 9, ecg_wave(wander=0.55, noise=0.16), GREY if False else "#64748B")
ax.text(9, 22.6, "Noisy ECG $\\mathbf{y}$\n1024 samples @ 360 Hz", ha="center", fontsize=9.5)
arrow(17.5, 30.5, 21.5, 30.5)

panel(22, 12, 30, 32, LIGHT, "(a) Analysis + calibrated shrinkage")
mini(24.5, 33, 11, 6, ecg_wave(wander=0.5, noise=0.15), TEAL)
ax.text(42.5, 36.5, "$\\mathbf{c}=\\mathbf{W}\\mathbf{y}$\ndb2 DWT, $J{=}4$\n$\\mathbf{W}^\\top\\mathbf{W}=\\mathbf{I}$",
        fontsize=9, ha="center")
ax.text(37, 30.6, "$\\hat\\sigma=\\mathrm{MAD}(d_1)/0.6745$,   "
        "$\\theta_{k,\\ell}=a_{k,\\ell}\\,\\hat\\sigma\\sqrt{2\\ln L}$", ha="center", fontsize=9.5)
ax.text(37, 25.4, "$\\hat c=\\mathrm{sign}(c)\\,(|c|-\\theta)_+$  (soft shrinkage)",
        ha="center", fontsize=9.5, color=CORAL)
ax.text(37, 20.2, "learnable multipliers $a_{k,\\ell}\\in[0.45,0.94]$", ha="center", fontsize=9)
ax.text(37, 15.8, "bands: $a_4\\,|\\,d_4\\,|\\,d_3\\,|\\,d_2\\,|\\,d_1$  (64|64|128|256|512)",
        ha="center", fontsize=8.5)
arrow(52.5, 30.5, 56.5, 30.5)

panel(57, 12, 24, 32, LIGHT2, "(b) Approx.-band gain")
mini(60, 32, 18, 7, ecg_wave(wander=0.5), GOLD)
ax.text(69, 28.2, "$\\hat{\\mathbf{a}}_4=\\gamma_k\\,\\mathbf{a}_4$", ha="center",
        fontsize=11, color=CORAL)
ax.text(69, 23.2, "$\\gamma_k=\\sigma(g_k)\\approx0.86$\nlearned per stage", ha="center", fontsize=9)
ax.text(69, 16.6, "bw / em energy lives here:\nshrinkage alone is blind to it",
        ha="center", fontsize=8.5)
arrow(81.5, 30.5, 85.5, 30.5)

panel(86, 12, 26, 32, LIGHT3, "(c) Synthesis + residual fix")
mini(89, 33, 11, 6, ecg_wave(wander=0.12, noise=0.05), TEAL)
ax.text(105.5, 36.5, "$\\mathbf{x}_1=\\mathbf{W}^\\top\\hat{\\mathbf{c}}$\nexact inverse\n(orthogonal)",
        fontsize=9, ha="center")
ax.text(99, 29.6, "$\\mathbf{x}'=\\mathbf{x}_1+\\alpha_k\\,\\mathcal{R}_k(\\mathbf{x}_1)$",
        ha="center", fontsize=10, color=CORAL)
ax.text(99, 24.4, "$\\mathcal{R}_k$: 3 conv layers, 24 ch, $k{=}13$\n$\\alpha_k\\approx0.15$",
        ha="center", fontsize=9)
ax.text(99, 17.5, "removes in-band residue\nshrinkage cannot reach", ha="center", fontsize=8.5)
arrow(112.5, 30.5, 116.5, 30.5)

# output
mini(117, 26, 15, 9, ecg_wave(), TEAL)
ax.text(124.5, 22.6, "Denoised $\\hat{\\mathbf{x}}$\nafter stage $K{=}3$", ha="center", fontsize=9.5)

# feedback arrow: stage loop
arrow(124.5, 25.5, 124.5, 6.5, color=CORAL)
arrow(124.5, 6.5, 37, 6.5, color=CORAL)
arrow(37, 6.5, 37, 11.4, color=CORAL)
ax.text(80, 8.3, "repeat for stages $k=1,2,3$ (unrolled, end-to-end MSE training)",
        ha="center", fontsize=9.5, color=CORAL)

ax.set_title("WaveUnroll-ECG — one unrolled stage (a)–(c), repeated K = 3 times",
             fontsize=12.5, fontweight="bold", color=SLATE, pad=2)
plt.savefig("/home/hatch/workspace/github-code/2026-12-21-tsp-paper1/arch_waveunroll_ecg.png",
            bbox_inches="tight", facecolor="white")
print("arch png saved")
