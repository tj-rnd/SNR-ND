# SNR-ND usage and troubleshooting

**First installation and setup are in the [landing README](../README.md).**
It includes environment creation, dependencies, the SNRAware source, model
download, input preparation and a first command. This page expands on data,
ROI selection, results and troubleshooting.

Run all commands from the **local repository root** (the folder containing
`README.md` and `Code/`). All working files belong inside that folder.
After setup, reactivate the environment in a new terminal:

```bash
source .venv/bin/activate
export PIP_CACHE_DIR="$PWD/.cache/pip"
export TMPDIR="$PWD/.tmp"
```

## Bundled phantom example

The [landing README](../README.md#4-run-and-check-the-results) has a complete
command using the included acquisition, noise measurements and background ROI.
No data preparation is needed for that example. See
[dataset contents and validation](../Examples/phantom/README.md).

The remaining instructions describe using your own data.

## 3. Prepare the data and background ROI

The setup creates `Data/`. If needed, create it from the repository root:

```bash
mkdir -p Data
```

Copy your acquisition and noise calibration measurements there. Choose the row
that matches how your data is stored:

| Your data | Files to place in the folder | Run arguments |
|---|---|---|
| MRD with embedded noise measurements | `acquisition.mrd` | `--input Data/acquisition.mrd` |
| MRD with noise in a separate file | `acquisition.mrd`, `noise.mrd` | Add `--noise Data/noise.mrd` |
| NumPy files | `acquisition.npz`, `noise.npz` | `--input Data/acquisition.npz --noise Data/noise.npz` |

MRD1 HDF5 files may also end in `.h5` or `.hdf5`; use the actual filename.
SNR-ND expects one single-coil Cartesian volume. For NPZ, the acquisition contains
`kspace` and `measured_mask`; calibration contains `readouts`. See
[exact file contents](INPUT_FORMATS.md) if preparing your own export.

Use noise-only calibration readouts acquired under conditions similar to the
image acquisition, especially receiver bandwidth, ideally **more than 10**.
The program checks available dwell/channel/readout metadata automatically.
You do not need to create a verification JSON.

**Define a background rectangle for QC.** Use an existing reconstruction in a
viewer, or known array coordinates, to find a region without anatomy, leakage or
aliases. Coordinates must refer to the same `(z,y,x)` grid as the reconstruction.
Copy the template, then edit it for your image:

```bash
cp Documentation/background-roi.example.json Data/roi.json
```

The file contains:

```json
{
  "slice_index": 0,
  "xyxy": [0, 0, 12, 12],
  "pool_volume": true
}
```

- `slice_index`: zero-based z slice number; `0` is the first slice.
- `xyxy`: `[x_start, y_start, x_stop, y_stop]`. Starts are included, stops excluded;
  the example selects x and y indices 0 through 11.
- `pool_volume`: `true` measures the same rectangle on every slice; choose a
  rectangle that is signal-free throughout the volume. Use `false` to measure
  only `slice_index`.

**The template coordinates are illustrative: change them to a suitable background
region.** At least two voxels are required. The same ROI is used on the original,
normalized and denoised images. It measures QC only and does not change normalization
or denoising strength.

## 4. Run SNR-ND

For an MRD acquisition with embedded noise and the large model:

```bash
source .venv/bin/activate
snr-nd \
  --input Data/acquisition.mrd \
  --background-roi Data/roi.json \
  --method fft \
  --source external/SNRAware \
  --model-size large \
  --model Models/large/snraware_large_model.pts \
  --output Results/run-001
```

`--source` is the SNRAware **source folder**; `--model` is the **checkpoint file**.
`--output` must name a folder that does not exist yet. Use a new name for each run.

Adjust that command for your data:

| Situation | What to change |
|---|---|
| Separate noise file | Add `--noise Data/noise.mrd` (or `.npz`) |
| NPZ acquisition | Change `--input` to the `.npz` file and add `--noise` |
| Fully sampled or zero-filled undersampled FFT | Keep `--method fft` |
| z partial Fourier with POCS | Change to `--method pocs` |
| Small or medium model | Change both `--model-size` and the `--model` filepath |
| MRD1 file with several acquisition groups | Add `--dataset NAME`; the error lists available names |

FFT leaves missing data zero-filled, so undersampling aliases remain. POCS is
for partial Fourier along z with symmetric central phase overlap, not arbitrary
undersampling. POCS prints and saves this warning:

> Partial Fourier: normalization uses a measured-support noise scale after POCS.
> Nonlinear noise propagation and Rayleigh magnitude statistics remain unvalidated;
> unit-noise statistics and denoising strength are not established for this route.

The warning concerns the noise scale and resulting denoising strength after POCS;
it does not mean that POCS failed to run.

For embedded MRD noise, all noise-flagged records in the selected imaging group
are used by default. To use only the first 16 noise records, add
`--noise-indices 0:16`. For a separate multi-group MRD1 noise file, add
`--noise-dataset NAME`. More selection options are in the [reference](INPUT_FORMATS.md).

On servers where you choose a GPU explicitly, prefix the command with
`CUDA_VISIBLE_DEVICES=0` (or the allocated device). On a managed cluster, follow
your server's allocation procedure.

## 5. Check the results

A successful command ends with `Saved complete run: ...`. Open `status.json` in
the result folder and check that `status` is `complete`. A failed run records
`failed` when possible; an interrupted run may still say `running`.

The three main images share the same `(z,y,x)` grid:

| File | Meaning |
|---|---|
| `reconstruction.npy` | Original complex FFT/POCS image, before normalization |
| `input.npy` | Exact SNR-normalized complex image sent to the model |
| `denoised.npy` | Complex model output, in the same units as `input.npy` |

For example, load them in Python using the active environment:

```python
import json
from pathlib import Path
import numpy as np

results = Path("Results/run-001")
original = np.load(results / "reconstruction.npy")
model_input = np.load(results / "input.npy")
denoised = np.load(results / "denoised.npy")
print("Image shape (z, y, x):", denoised.shape)
magnitude = np.abs(denoised)  # Magnitude image for your preferred viewer.

report = json.loads((results / "report.json").read_text())
print("Warnings:", report["warnings"])
```

Review the images and QC together:

| File | What it contains |
|---|---|
| `profile_qc.npz` | Calibration readouts, measured noise power, fitted power and relative profile |
| `noise_qc.json` | Background real/imaginary/magnitude statistics and histograms for all three images |
| `denoising_qc.json` | Input-minus-output residual metrics, over full and acquired support |
| `background_roi.json` | The rectangle and slice/volume choice actually used |
| `measured_mask.npy` | Which readouts were acquired |
| `report.json` | Calibration fit, reconstruction/inference settings, measurement count and warnings |
| `status.json` | Execution status |

MRD runs also save header JSON and `recorded_mask.npy`; MRD1 adds `mrd1_header.xml`.
The report preserves format/group information and input/output checksums.

QC files contain numbers and histogram arrays. Background measurements describe
the selected ROI; signal or aliases there affect their interpretation. Denoising
QC compares the **normalized model input** with its output. Successful execution
does not by itself establish scientific denoising quality. See
[validation evidence and known limits](REVIEW.md).

## If something goes wrong

| Message or symptom | What to check |
|---|---|
| `snr-nd: command not found` | Run `source .venv/bin/activate` from the repository root |
| `CUDA unavailable` or CUDA reports `False` | GPU allocation, driver and CUDA-enabled PyTorch installation |
| `Public source revision mismatch` | Use the exact SNRAware revision in the README |
| `Public source worktree is modified` | Use an unchanged copy of that SNRAware checkout |
| `Input/model hash mismatch` | Check that `--model-size` matches the downloaded checkpoint |
| `Select an MRD1 dataset: ...` | Add `--dataset` with one of the listed group names |
| Noise/imaging dwell, channel or length mismatch | Supply calibration measurements compatible with this acquisition |
| ROI validation fails | Check array dimensions, rectangle bounds and slice number |
| `Output already exists` | Choose a new `--output` folder |
| CUDA out of memory | Check other GPU jobs and available memory; consider a smaller supported model |

## Optional software checks

From the SNR-ND checkout, with the environment active:

```bash
python -m pytest Code/tests -q
```

These tests use synthetic data and inference doubles. The optional real-large
CUDA test is a separate check:

```bash
SNR_ND_TEST_SOURCE=external/SNRAware \
SNR_ND_TEST_MODEL=Models/large/snraware_large_model.pts \
python -m pytest Code/tests/test_standalone.py -k gpu_public_large_opt_in -v
```

See the [validation record](REVIEW.md) for checks already executed, and the
[input reference](INPUT_FORMATS.md) for detailed format and metadata rules.
