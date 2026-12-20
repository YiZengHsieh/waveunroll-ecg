# WaveUnroll-ECG

Noise-calibrated unrolled wavelet shrinkage with approximation-band gain
and residual correction for robust ECG denoising across noise regimes.

Companion code for the IEEE Transactions on Signal Processing manuscript
draft "WaveUnroll-ECG: Noise-Calibrated Unrolled Wavelet Shrinkage With
Approximation-Band Gain and Residual Correction for Robust ECG Denoising
Across Noise Regimes" (small-scale CPU validation; see the paper's draft
note).

## Method in one paragraph

Each of the K=3 unrolled stages (i) analyses the signal with a fixed
orthogonal periodized db2 DWT matrix W, (ii) soft-thresholds the detail
coefficients with per-stage, per-band thresholds calibrated by a robust
MAD noise estimate, theta = a * sigma_hat * sqrt(2 ln L), with learnable
multipliers a, (iii) attenuates the approximation band by a learnable gain
gamma (baseline wander and electrode-motion energy live in that band,
where plain shrinkage is blind), (iv) synthesises with W^T, and
(v) applies a small residual CNN correction with a learnable step size.
Total: 24,501 trainable parameters.

## Data

All data are public PhysioNet databases. Download the raw format-212
records into `data/`:

```bash
mkdir -p data/mitdb data/nstdb data/qtdb
for r in 100 101 103 105 200 203 205 208 210 212; do
  curl -L -o data/mitdb/$r.dat https://physionet.org/files/mitdb/1.0.0/$r.dat; done
for r in bw em ma; do
  curl -L -o data/nstdb/$r.dat https://physionet.org/files/nstdb/1.0.0/$r.dat; done
for r in sel100 sel102 sel103 sel104 sel116 sel16265 sel16272 sel16273; do
  curl -L -o data/qtdb/$r.dat https://physionet.org/files/qtdb/1.0.0/$r.dat; done
```

- MIT-BIH Arrhythmia Database (train records 100/101/103/200/203/210,
  test records 105/205/208/212), 360 Hz.
- MIT-BIH Noise Stress Test Database (bw/em/ma noise records), 360 Hz.
- QT Database (8 records, 250 Hz, resampled to 360 Hz), test only.

The downloaded `.dat` files are not redistributed in this repository.

## Usage

```bash
python data_prep.py   # parse records -> data/segments.npz
python train.py       # train main model, PlainCNN baseline, 4 ablations
python eval.py        # full evaluation -> runs/results.json, runs/examples.npz
python make_figs.py   # all paper figures -> figs/*.pdf
```

Experiments in the paper: seed 42 (training) / 2026 (evaluation),
single CPU thread (`torch.set_num_threads(1)`, `OMP_NUM_THREADS=1`),
PyTorch 2.15.0+cpu.

## Layout

- `common.py` — format-212 reader, periodized DWT matrix, noise mixing, metrics
- `model.py` — WaveUnrollECG (Algorithm 1 of the paper)
- `baselines.py` — Median, SavGol, Wiener, wavelet soft/hard, Kalman, HighPass, PlainCNN
- `train.py`, `eval.py`, `make_figs.py`, `data_prep.py`

## License

MIT (see LICENSE).
