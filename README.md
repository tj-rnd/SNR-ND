# SNR-ND

**SNR-unit normalization and denoising for Cartesian MRI.** SNR-ND forms an
FFT or partial-Fourier POCS image, normalizes it using noise calibration
measurements, and denoises it with public
[SNRAware](https://github.com/microsoft/SNRAware) small, medium or large models.
It saves the images and calibration, background noise and denoising QC.

Related paper: [High-resolution ultra-low-field MRI with SNRAware denoising](https://arxiv.org/abs/2604.01710)
(Guallart-Naval et al., 2026).

## Requirements

Use a Linux server with an allocated NVIDIA GPU, a compatible driver, **Python
3.12, Git and curl**. Check `nvidia-smi` and `python3.12 --version` before starting.
The commands below install the Python dependencies.

## 1. Install SNR-ND

From the directory where you want to keep the project, clone the repository:

```bash
git clone https://github.com/tj-rnd/SNR-ND.git SNR-ND
cd SNR-ND
python3.12 -m venv .venv
source .venv/bin/activate
mkdir -p .cache/pip .tmp external Models/large Data Results
export PIP_CACHE_DIR="$PWD/.cache/pip"
export TMPDIR="$PWD/.tmp"
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install scikit-image==0.25.2 PyYAML==6.0.2
python -m pip install './Code[test,mrd]'
python -m pip check
python -c 'import torch; print("CUDA available:", torch.cuda.is_available())'
snr-nd --help
```

Continue when CUDA reports **`True`**. The install includes NumPy/SciPy, tests
and the Python readers for MRD1 HDF5 and MRD2 binary. **Run all remaining commands
from this repository's root folder.** Environment, cache, temporary files, source,
models, data and results stay inside it; local working folders are Git-ignored.

## 2. Download SNRAware and the model

Download the supported source revision and the large checkpoint:

```bash
git clone https://github.com/microsoft/SNRAware.git external/SNRAware
git -C external/SNRAware checkout 0cd04986fb3bdeb137c2f059a1b5e1c29a35e150
curl --fail --location \
  'https://huggingface.co/microsoft/SNRAware/resolve/2e42c3d3581fabb9b7472f65b04417ae9112a368/large/snraware_large_model.pts' \
  --output Models/large/snraware_large_model.pts
```

`external/SNRAware/` is a separate Git checkout, ignored by SNR-ND's Git rules.
It stays local to this installation. Keep it unchanged; the runner checks its
revision and the model checksum. Read the [upstream usage notices](https://github.com/microsoft/SNRAware/blob/main/docs/index.md).
For small or medium, download that size's `.pts` from the
[same model release](https://huggingface.co/microsoft/SNRAware/tree/2e42c3d3581fabb9b7472f65b04417ae9112a368)
into `Models/small/` or `Models/medium/`, and change both `--model-size` and
`--model` below. The companion YAML is a configuration reference, not a required input.

## 3. Choose example or own data

**Ready-to-run example:** this repo includes a fully sampled phantom,
16 matching noise calibration readouts and a background ROI in
[`Examples/phantom/`](Examples/phantom/README.md). The acquisition is about 93 MB
compressed; it is downloaded with the repo. Use the command in step 4 unchanged.

**Associated study dataset:** additional MRD acquisitions, reference outputs and
processing provenance are available in
[`tj-rnd/snraware-ulf-mri_paper`](https://huggingface.co/datasets/tj-rnd/snraware-ulf-mri_paper).
See the dataset card for contents and version-specific reproduction instructions.

**For your own data**, place these in `Data/`:

- **Acquisition:** one single-coil Cartesian volume in MRD or NPZ format.
- **Noise calibration measurements:** embedded in that MRD, or in a separate
  MRD/NPZ file. Ideally use **more than 10 noise-only readouts**, acquired under
  conditions similar to the image, especially **receiver bandwidth**. Available
  dwell time, channel and readout metadata are checked automatically.
- **Background ROI:** copy the template and edit its coordinates for your image:

```bash
cp Documentation/background-roi.example.json Data/roi.json
```

In `Data/roi.json`, `xyxy` means `[x_start,y_start,x_stop,y_stop]` (zero-based,
stops excluded). Choose a signal-free rectangle. `pool_volume: true` applies it
to every z slice; `false` uses only `slice_index`. The template is illustrative:
**edit it before running**. The ROI measures QC only; no verification JSON is required.
For NPZ, use `kspace` and `measured_mask` in the acquisition and `readouts` in the
noise file. See [exact input layouts](Documentation/INPUT_FORMATS.md) when exporting data.

## 4. Run and check the results

Run the bundled fully sampled phantom after completing steps 1–2:

```bash
snr-nd \
  --input Examples/phantom/acquisition.npz \
  --noise Examples/phantom/noise.npz --background-roi Examples/phantom/roi.json \
  --method fft --source external/SNRAware \
  --model-size large --model Models/large/snraware_large_model.pts \
  --output Results/phantom-001
```

- **Your own inputs:** change `--input` and `--background-roi` to your files in
  `Data/`. Set `--noise` to your noise MRD/NPZ, or omit it when your input MRD
  contains the calibration measurements.
- **Image formation:** `fft` accepts full or undersampled data, leaving missing
  readouts zero-filled. Use `pocs` for supported z partial Fourier. POCS prints
  and saves a warning: noise statistics and denoising strength after nonlinear
  POCS remain unvalidated.
- **MRD1 groups:** if asked to select a group, add `--dataset NAME`; embedded
  noise uses that same group. A separate noise file can use `--noise-dataset NAME`.

Use a new output folder for each run. Check `Results/phantom-001/status.json` for
`"status": "complete"`, then inspect the complex `(z,y,x)` arrays
`reconstruction.npy`, `input.npy` (normalized model input) and `denoised.npy`.
Calibration QC is in `profile_qc.npz`, background QC in `noise_qc.json`, residual
QC in `denoising_qc.json`, and settings/warnings in `report.json`.

For a new terminal, return to the repository root and run:

```bash
source .venv/bin/activate
export PIP_CACHE_DIR="$PWD/.cache/pip"
export TMPDIR="$PWD/.tmp"
```

Optional software check: `python -m pytest Code/tests -q`.
[More usage, results and troubleshooting](Documentation/STANDALONE.md) ·
[Input reference](Documentation/INPUT_FORMATS.md) · [Validation](Documentation/REVIEW.md).
