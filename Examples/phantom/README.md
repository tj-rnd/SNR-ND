# Fully sampled phantom example

A real, single-coil Cartesian phantom acquisition with matching noise calibration
measurements. The arrays retain the original resolution and values: no cropping,
resampling, filtering or amplitude scaling was applied. Scanner-identifying
headers are not included.

| File | Contents |
|---|---|
| `acquisition.npz` | Complex64 `kspace` with shape `(50,500,500)` in `(z,y,x)` order; all-true Boolean `measured_mask` with shape `(50,500)` |
| `noise.npz` | The 16 embedded noise calibration readouts, as complex64 `readouts` with shape `(16,500)` |
| `roi.json` | Background rectangle `[438,0,500,62]`, pooled over all 50 slices |
| `dataset.json` | Dimensions, file sizes and SHA-256 checksums for reference |

Both NPZ files include `sample_time_ns=24007` and `receiver_channel=[0]`, so the
runner checks readout length, dwell time and receiver channel automatically.
The compressed acquisition is 92,711,956 bytes (about 93 MB); noise is about 60 kB.
`dataset.json` is descriptive metadata; it is not a required verification input.

## Run

Complete the installation and model setup in the [landing README](../../README.md),
then run this from the repository root with its Python environment active:

```bash
snr-nd \
  --input Examples/phantom/acquisition.npz \
  --noise Examples/phantom/noise.npz \
  --background-roi Examples/phantom/roi.json \
  --method fft --source external/SNRAware \
  --model-size large --model Models/large/snraware_large_model.pts \
  --output Results/phantom-001
```

Use a new output folder on each run. The same dataset works with the small or
medium model by changing both the size option and checkpoint path.

Open `Results/phantom-001/status.json` and check for `complete`. Inspect
`reconstruction.npy`, `input.npy` and `denoised.npy` together with `profile_qc.npz`,
`noise_qc.json` and `denoising_qc.json`. The [usage guide](../../Documentation/STANDALONE.md#5-check-the-results)
explains the outputs and shows how to load them in Python; substitute
`Results/phantom-001` for its example results path.

## Preparation checks

The exported k-space, sampling mask and noise arrays were compared with the
original acquisition and were exactly equal. The source file was unchanged.
The background rectangle was inspected on reconstructed slices, and the actual
example files completed calibration, FFT, SNR-unit normalization and all QC
writers using an explicit inference double. File checksums were verified.
This packaging check did not run a trained SNRAware model or establish denoising
quality for this phantom.
