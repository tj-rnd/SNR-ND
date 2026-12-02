# SNR-ND processing architecture

The implemented runner is `snr_nd.standalone.run`:

```mermaid
flowchart TD
  S[MRD1 group / MRD2 signature decoder or explicit NPZ] --> A[Acquisition and measured support]
  A --> B[Original FFT or POCS image]
  N[Embedded MRD or supplied MRD/NPZ noise measurements] --> C[Profile fit and noise scale]
  A --> D[Calibrated FFT or POCS image]
  C --> D
  D --> E[Exact complex64 input]
  E --> F[Public SNRAware small / medium / large on CUDA]
  E --> G[Whole-slice paired residual QC]
  F --> G
  R[User-defined background ROI] --> H[Background moments and histograms]
  B --> H
  E --> H
  F --> H
  B --> O[NumPy and JSON results]
  C --> O
  E --> O
  F --> O
  G --> O
  H --> O
```

`load_acquisition` validates NPZ arrays or uses `io.mrd_source` to decode MRD1
HDF5/MRD2 records before the same `io.read_mrd` Cartesian assembly. Ambiguous
MRD1 groups require `--dataset`. Embedded noise inherits that resolved group;
`--noise-dataset` handles a separate file. Calibration identity includes the
imaging file hash and group, preventing cross-group reuse. The native MRD1 dwell
comparison occurs before ns rounding. Unknown clock ticks stay uninterpreted;
explicit optional exact-clock provenance is validated when declared.

`load_noise` checks
automatic dwell/channel/readout compatibility and optional hash audits. No user
confirmation is required. `calibrate_noise` fits the
readout profile and scale. `reconstruct_fft`/`reconstruct_pocs` retain an original
brightness image; `reconstruct_snr_fft`/`reconstruct_snr_pocs` form a separate
calibrated image. For PF, profile correction precedes a second POCS computation,
with measured-support scaling afterward. Original support is retained.

`load_background_roi` checks QC coordinates before GPU execution. `infer` invokes
`denoising/public_worker.py` with the same interpreter and pinned upstream source
on its import path. The worker checks source/model/input identities and CUDA,
then calls `running_inference` directly. Settings: real/imaginary/unity g-factor
channels, cutout64x64x16, overlap16x16x8, batch1, scaling1. Exceptions propagate.

The parent checks exact returned input, finite complex64 output and settings
before `residual_qc`. `background_histograms` measures the same ROI in original,
exact normalized and denoised images. ROI values never feed calibration/inference.
Unit-noise references are conditional and supplied only for calibrated full-FFT
input. PF and denoised results retain descriptive statistics without an assumed
unit-noise distribution. Successful output writes precede final complete status.
