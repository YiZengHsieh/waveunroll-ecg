"""Download-free data preparation: parse the PhysioNet records already in
data/ (see README for download commands), slice them into 1024-sample
segments and store data/segments.npz.

Suites:
  train_mit : MIT-BIH Arrhythmia records 100,101,103,200,203,210 (360 Hz)
  test_mit  : MIT-BIH Arrhythmia records 105,205,208,212        (360 Hz)
  test_qt   : QT Database records sel100,sel102,sel103,sel104,sel116,
              sel16265,sel16272,sel16273 (250 Hz -> 360 Hz resampled)
  noise_*   : MIT-BIH Noise Stress Test bw / em / ma records (360 Hz)
"""
import os
import numpy as np
from scipy.signal import resample_poly

from common import read_dat_212, SEG_LEN

HERE = os.path.dirname(os.path.abspath(__file__))
MAXLEN = 180_000


def segment(sig, maxlen=MAXLEN):
    sig = sig[:maxlen]
    n = len(sig) // SEG_LEN
    return sig[: n * SEG_LEN].reshape(n, SEG_LEN).astype(np.float32)


def main():
    out = {}
    train_recs = ["100", "101", "103", "200", "203", "210"]
    test_recs = ["105", "205", "208", "212"]
    out["train_mit"] = np.concatenate(
        [segment(read_dat_212(f"{HERE}/data/mitdb/{r}.dat")) for r in train_recs])
    out["train_mit_recs"] = np.array(train_recs)
    parts, names = [], []
    for r in test_recs:
        s = segment(read_dat_212(f"{HERE}/data/mitdb/{r}.dat"))
        parts.append(s); names += [r] * len(s)
    out["test_mit"] = np.concatenate(parts)
    out["test_mit_recs"] = np.array(names)
    qt_recs = ["sel100", "sel102", "sel103", "sel104", "sel116",
               "sel16265", "sel16272", "sel16273"]
    parts, names = [], []
    for r in qt_recs:
        sig = read_dat_212(f"{HERE}/data/qtdb/{r}.dat")
        sig = resample_poly(sig, 36, 25)  # 250 Hz -> 360 Hz
        s = segment(sig)
        parts.append(s); names += [r] * len(s)
    out["test_qt"] = np.concatenate(parts)
    out["test_qt_recs"] = np.array(names)
    for nz in ["bw", "em", "ma"]:
        sig = read_dat_212(f"{HERE}/data/nstdb/{nz}.dat")
        out[f"noise_{nz}"] = sig[:400_000].astype(np.float32)
    np.savez_compressed(f"{HERE}/data/segments.npz", **out)
    for k, v in out.items():
        print(k, v.shape, v.dtype)


if __name__ == "__main__":
    main()
