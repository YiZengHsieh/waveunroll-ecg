"""Classical and learned baselines for ECG denoising (all implemented here).

Methods: median filter, Savitzky-Golay, Wiener filter, wavelet soft/hard
shrinkage (universal threshold), random-walk Kalman smoother, and a plain
1-D CNN denoiser trained with the same protocol as WaveUnroll-ECG.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import medfilt, savgol_filter, wiener, butter, sosfiltfilt

from common import wavelet_denoise


def median_denoise(x):
    return medfilt(x, kernel_size=5)


def savgol_denoise(x):
    return savgol_filter(x, window_length=11, polyorder=3)


def wiener_denoise(x):
    return wiener(x, mysize=15)


def wavelet_soft(x, W, bands):
    return wavelet_denoise(x, W, bands, mode="soft")


def wavelet_hard(x, W, bands):
    return wavelet_denoise(x, W, bands, mode="hard")


_HP_SOS = butter(4, 0.5, btype="highpass", fs=360.0, output="sos")


def highpass_denoise(x):
    """Standard ECG preprocessing: zero-phase Butterworth high-pass, 0.5 Hz."""
    return sosfiltfilt(_HP_SOS, x)


def kalman_denoise(x, q=1e-4, r=0.05):
    """Random-walk Kalman filter (causal) + Rauch-Tung-Striebel smoother."""
    n = len(x)
    xf = np.zeros(n); pf = np.zeros(n)
    xp, pp = x[0], 1.0
    for i in range(n):
        k = pp / (pp + r)
        xp = xp + k * (x[i] - xp)
        pp = (1 - k) * pp
        xf[i] = xp
        pp = pp + q
        pf[i] = pp
    xs = xf.copy()
    for i in range(n - 2, -1, -1):
        g = pf[i] / (pf[i] + q)
        xs[i] = xf[i] + g * (xs[i + 1] - xf[i])
    return xs


class PlainCNN(nn.Module):
    """Plain 1-D CNN denoiser baseline (no wavelet structure)."""

    def __init__(self, ch=32, depth=5, kernel=9):
        super().__init__()
        pad = kernel // 2
        layers = [nn.Conv1d(1, ch, kernel, padding=pad), nn.ReLU()]
        for _ in range(depth - 2):
            layers += [nn.Conv1d(ch, ch, kernel, padding=pad), nn.ReLU()]
        layers += [nn.Conv1d(ch, 1, kernel, padding=pad)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
            return (x + self.net(x)).squeeze(1)
        return x + self.net(x)


BASELINE_FUNCS = {
    "Median": median_denoise,
    "SavGol": savgol_denoise,
    "Wiener": wiener_denoise,
    "Kalman": kalman_denoise,
    "HighPass": highpass_denoise,
}
