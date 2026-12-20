"""Shared utilities: PhysioNet format-212 reader, periodized DWT matrix,
noise mixing and ECG denoising metrics.

Used by model.py, train.py and eval.py of the WaveUnroll-ECG project.
"""
import numpy as np

SEG_LEN = 1024
LEVELS = 4

# Daubechies-4 (db2) decomposition low-pass filter (PyWavelets convention).
DB2_LO = np.array([-0.12940952255126037, 0.2241438680420134,
                   0.8365163037378079, 0.48296291314469025], dtype=np.float64)
DB2_HI = np.array([-0.48296291314469025, 0.8365163037378079,
                   -0.2241438680420134, -0.12940952255126037], dtype=np.float64)
HAAR_LO = np.array([1.0, 1.0], dtype=np.float64) / np.sqrt(2.0)
HAAR_HI = np.array([1.0, -1.0], dtype=np.float64) / np.sqrt(2.0)


def read_dat_212(path, channel=0, n_channels=2):
    """Read a PhysioNet format-212 .dat file, return one channel in mV-ish units.

    Format 212 packs two 12-bit samples into every 3 bytes; channels are
    interleaved in the sample stream.
    """
    raw = np.fromfile(path, dtype=np.uint8)
    n_groups = len(raw) // 3
    raw = raw[: n_groups * 3].reshape(-1, 3).astype(np.int32)
    s0 = raw[:, 0] + ((raw[:, 1] & 0x0F) << 8)
    s1 = raw[:, 2] + ((raw[:, 1] & 0xF0) << 4)
    s0 = np.where(s0 >= 2048, s0 - 4096, s0)
    s1 = np.where(s1 >= 2048, s1 - 4096, s1)
    stream = np.empty(2 * n_groups, dtype=np.float64)
    stream[0::2] = s0
    stream[1::2] = s1
    sig = stream[channel::n_channels]
    return (sig - np.median(sig)) / 200.0  # ADC gain 200 counts/mV for MIT-BIH/QT


def _circ_conv_matrix(filt, n_in, n_out):
    """Matrix of circular convolution with `filt` followed by 2:1 downsampling."""
    L = len(filt)
    M = np.zeros((n_out, n_in))
    for i in range(n_out):
        base = 2 * i
        for k in range(L):
            M[i, (base + k) % n_in] += filt[k]
    return M


def build_dwt_matrix(n=SEG_LEN, levels=LEVELS, wavelet="db2"):
    """Orthogonal periodized DWT matrix W (n x n); coeffs = W @ x.

    Coefficient layout: [approx_L | detail_L | detail_{L-1} | ... | detail_1].
    Returns (W, bands) where bands is a list of (start, end, kind).
    """
    lo, hi = (DB2_LO, DB2_HI) if wavelet == "db2" else (HAAR_LO, HAAR_HI)
    # Build recursively: transform current approximation block only.
    W = np.eye(n)
    cur = n
    blocks = []
    for _ in range(levels):
        T = np.zeros((cur, cur))
        T[: cur // 2] = _circ_conv_matrix(lo, cur, cur // 2)
        T[cur // 2:] = _circ_conv_matrix(hi, cur, cur // 2)
        full = np.eye(n)
        full[:cur, :cur] = T
        W = full @ W
        blocks.append(cur // 2)
        cur //= 2
    bands = [(0, cur, "approx")]
    sizes = list(reversed(blocks))  # detail sizes from coarsest to finest
    pos = cur
    for s in sizes:
        bands.append((pos, pos + s, "detail"))
        pos += s
    return W.astype(np.float64), bands


def soft_threshold(c, theta):
    return np.sign(c) * np.maximum(np.abs(c) - theta, 0.0)


def wavelet_denoise(x, W, bands, mode="soft", sigma=None):
    """Classical wavelet shrinkage with the universal threshold."""
    c = W @ x
    det = np.concatenate([c[s:e] for s, e, k in bands if k == "detail"])
    if sigma is None:
        finest = c[bands[-1][0]:bands[-1][1]]
        sigma = np.median(np.abs(finest)) / 0.6745 + 1e-12
    theta = sigma * np.sqrt(2.0 * np.log(len(x)))
    out = c.copy()
    for s, e, k in bands:
        if k == "detail":
            if mode == "soft":
                out[s:e] = soft_threshold(c[s:e], theta)
            else:
                out[s:e] = c[s:e] * (np.abs(c[s:e]) > theta)
    return W.T @ out


def add_noise_at_snr(clean, noise, snr_db, rng):
    """Scale a noise segment so that SNR(clean, noise) = snr_db."""
    if len(noise) < len(clean):
        reps = int(np.ceil(len(clean) / len(noise)))
        noise = np.tile(noise, reps)
    start = rng.integers(0, len(noise) - len(clean) + 1)
    nz = noise[start:start + len(clean)].astype(np.float64)
    nz = nz - nz.mean()
    pc = np.mean(clean ** 2)
    pn = np.mean(nz ** 2) + 1e-12
    scale = np.sqrt(pc / (pn * 10 ** (snr_db / 10.0)))
    return clean + scale * nz, scale * nz


def metrics(clean, est):
    err = clean - est
    rmse = float(np.sqrt(np.mean(err ** 2)))
    sig_pow = float(np.mean(clean ** 2))
    snr_out = float(10 * np.log10(sig_pow / (np.mean(err ** 2) + 1e-12)))
    prd = float(100.0 * np.sqrt(np.sum(err ** 2) / (np.sum(clean ** 2) + 1e-12)))
    return {"rmse": rmse, "snr_out": snr_out, "prd": prd}


def snr_in(clean, noisy):
    return float(10 * np.log10(np.mean(clean ** 2) / (np.mean((noisy - clean) ** 2) + 1e-12)))
