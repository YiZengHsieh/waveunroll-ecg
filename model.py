"""WaveUnroll-ECG: unrolled learnable wavelet shrinkage for ECG denoising.

Each unrolled stage (Algorithm 1 in the paper) performs
  1) analysis   : c = W x            (fixed periodized db2 DWT matrix)
  2) shrinkage  : per-band soft thresholding with learnable thresholds
  3) synthesis  : x1 = W^T c_hat     (orthogonal transpose)
  4) correction : x' = x1 + alpha * R(x1), a small residual CNN in the
                  signal domain with learnable step size alpha.
Ablations are controlled by flags: use_residual, learnable_thresh, stages.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import build_dwt_matrix, SEG_LEN, LEVELS


class ResidualBlock(nn.Module):
    def __init__(self, ch=24, kernel=13):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(1, ch, kernel, padding=pad)
        self.conv2 = nn.Conv1d(ch, ch, kernel, padding=pad)
        self.conv3 = nn.Conv1d(ch, 1, kernel, padding=pad)

    def forward(self, x):
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        return self.conv3(h)


class WaveUnrollECG(nn.Module):
    def __init__(self, stages=3, use_residual=True, learnable_thresh=True,
                 wavelet="db2", seg_len=SEG_LEN, levels=LEVELS):
        super().__init__()
        W, bands = build_dwt_matrix(seg_len, levels, wavelet)
        self.register_buffer("W", torch.tensor(W, dtype=torch.float32))
        self.bands = bands
        self.stages = stages
        self.use_residual = use_residual
        self.learnable_thresh = learnable_thresh
        n_detail = sum(1 for _, _, k in bands if k == "detail")
        # Thresholds are *multipliers* of the noise-calibrated universal
        # threshold sigma_hat * sqrt(2 ln L); init multiplier 0.6.
        init = torch.full((stages, n_detail), float(np.log(0.6)))
        if learnable_thresh:
            self.log_theta = nn.Parameter(init.clone())
        else:
            self.register_buffer("log_theta", init.clone())
        self.register_buffer("univ", torch.tensor(
            float(np.sqrt(2.0 * np.log(seg_len)))))
        self.blocks = nn.ModuleList([ResidualBlock() for _ in range(stages)])
        self.log_alpha = nn.Parameter(torch.full((stages,), -2.0))
        # Learnable approximation-band gain per stage (sigmoid(1.73)~0.85):
        # baseline wander and electrode-motion energy concentrate in the
        # approximation subband, which plain shrinkage never touches.
        self.logit_gamma = nn.Parameter(torch.full((stages,), 1.73))

    def _shrink(self, c, stage):
        out = c.clone()
        di = 0
        # Per-segment noise estimate from the finest detail band (MAD).
        fs, fe, _ = self.bands[-1]
        sigma = (c[:, fs:fe].abs().median(dim=1).values / 0.6745).clamp_min(1e-6)
        base = sigma * self.univ  # (B,) universal threshold
        mult = torch.exp(self.log_theta[stage])
        gamma = torch.sigmoid(self.logit_gamma[stage])
        for s, e, kind in self.bands:
            if kind == "approx":
                out[:, s:e] = gamma * c[:, s:e]
            if kind == "detail":
                theta = mult[di] * base  # (B,)
                seg = c[:, s:e]
                out[:, s:e] = torch.sign(seg) * F.relu(
                    seg.abs() - theta.unsqueeze(1))
                di += 1
        return out

    def forward(self, x, return_stages=False):
        # x: (B, L) or (B, 1, L)
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(1)
        cur = x
        stage_outs = []
        for st in range(self.stages):
            flat = cur.squeeze(1)
            c = flat @ self.W.t()
            c_hat = self._shrink(c, st)
            x1 = (c_hat @ self.W).unsqueeze(1)
            if self.use_residual:
                alpha = torch.exp(self.log_alpha[st])
                cur = x1 + alpha * self.blocks[st](x1)
            else:
                cur = x1
            stage_outs.append(cur)
        if squeeze:
            cur = cur.squeeze(1)
        if return_stages:
            return cur, stage_outs
        return cur

    def learned_thresholds(self):
        return np.exp(self.log_theta.detach().cpu().numpy())

    def learned_gammas(self):
        return torch.sigmoid(self.logit_gamma).detach().cpu().numpy()


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
