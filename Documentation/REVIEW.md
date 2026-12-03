# SNR-ND validation status

This is distributable software-validation documentation. Internal development
notes and source-transfer records are maintained separately.

## Independent-review fixes - 2026-12-03

Version `0.1.0.dev5` preserves the source of embedded imaging proxies instead of
reclassifying them as measured noise. The standalone loader/runner require
`--allow-imaging-proxy-calibration` (Python: `allow_imaging_proxy=True`) for an
identified proxy. Genuine supplied noise remains the default and needs no
new confirmation. The option never estimates missing calibration data.

The POCS core also requires that explicit keyword for a proxy. Acquisition,
dataset, complete imaging-array and measured-mask checks still run; neither
repackaging nor opt-in can bypass them. Converter tests cover optional absent,
present and mixed scan counters, with exact imaging/header/support preservation.
The converter verifies its copied records through the reader, without opting
the standard inference pipeline into using them.

Windows Python 3.12.7 full-repository tests passed **235 tests, 1 skipped**. The skip is the
optional CUDA test. New full/PF tests invoke the actual converter and check
default rejection before inference, explicit acceptance, direct/repackaged
agreement and failure on mismatched source bindings. Learned-model calls in
these regression tests are explicit doubles; no fresh GPU inference is claimed.

MIT license text and metadata are included in both package formats. Distribution
verification builds the wheel from the source distribution and checks the
license payload, metadata and wheel RECORD.
Converter integration tests require the repository's `Documentation/tools`
utility; they are explicitly skipped in the Code-only source distribution,
where that optional repository utility is not included.

These software checks do not establish that imaging proxies are signal-free,
or validate nonlinear POCS noise propagation, uniform noise or Rayleigh statistics.
The opt-in policy and implementation require independent review before merging.

## Profile constraints and proxy provenance - 2026-12-02

The Linux Python 3.12.16 suite passed **181 tests, 1 skipped** for the profile-width,
fit-exclusion and embedded-proxy changes. The default width bound remains 0.01;
existing calibration reference tests pass unchanged. New tests exercise an
independent minimum resonance width, invalid bounds, CLI setting propagation,
proxy labeling and proxy-payload tamper detection. The optional CUDA unit test
remains skipped; real GPU checks are separate.

Two real MRD2 brain files were repackaged with exactly the historical 1,048 and
326 peripheral calibration lines. Every imaging record/header and complex sample,
encoding geometry and measured mask remained identical; all calibration payloads
were re-read and verified. Both derived files completed standard-CLI public-large
GPU inference. They explicitly describe the lines as imaging proxies, not RF-off
measurements. These checks do not prove proxy purity or nonlinear POCS noise statistics.

Those GPU checks used the earlier dev4 route. The dev5 proxy opt-in and
provenance corrections above supersede its acceptance behavior; the historical
181-test result did not cover invoking the converter with absent scan counters.

## Reproduce checks

```bash
python -m pip install './Code[test,mrd]'
python -m pytest Code/tests -q
python -m snr_nd.standalone --help
```

Tests cover complex arrays/masks, centered unitary FFT, sample-preserving z-PF
POCS, profile fitting/scaling, residual definitions, background ROI/histograms,
input-change detection, output protection and worker-boundary validation.
Ordinary inference tests use explicit doubles; they do not execute a trained model.

ROI tests verify that changing coordinates affects only QC, preserves the exact
model input/output, respects slice versus volume scope and rejects invalid
coordinates before inference. PF/denoised histograms do not assert unit noise.

## Bundled phantom data checks — 2026-12-02

The bundled `Examples/phantom` NPZ acquisition preserves the original fully
sampled `(50,500,500)` complex64 k-space, all-true sampling mask and all 16
embedded noise calibration readouts exactly. No cropping, resampling, filtering
or amplitude scaling was applied. Only numerical input arrays and dwell/channel
metadata were exported; scanner/subject headers were omitted.

The exported files passed the actual runner's loading, calibration, FFT,
SNR-unit normalization and every QC writer, with an explicit inference double.
Readout length, dwell and channel checks matched. The supplied background ROI
was inspected on reconstructed slices; its pooled QC contains 192,200 voxels.
Checksums and unchanged original source were checked. No new GPU inference was
performed, and these checks do not establish scientific denoising quality.

## Undersampled FFT runner check — 2026-12-01

The standalone FFT route accepts undersampled data, using the existing
zero-filled FFT and measured-support SNR normalization. The source suite passed
**165 tests, 1 skipped** on Windows Python 3.12.7. Runner regression cases cover
PF, alternating missing lines and missing corners: reconstruction, saved mask,
normalization scaling, background/profile QC and denoising QC. Inference uses
an explicit double; no new GPU inference was run.

## MRD1 update checks — 2026-11-21

Version `0.1.0.dev3` adds standard ISMRMRD HDF5 imaging and noise input.
The Windows Python 3.12.7 source suite passed **163 tests, 1 skipped**, using
NumPy 1.26.4, SciPy 1.13.1, mrd-python 2.2.1, ismrmrd 1.15.0 and h5py 3.16.0.
The skip remains the optional synthetic CUDA test. The independently installed
wheel passed the same **163 tests, 1 skipped**. Wheel and source distribution
built successfully (the wheel was built from the source distribution); all 18
packaged Python files match the selected source. Archive privacy/binary checks,
public documentation links and installed CLI help passed.

New tests cover independently SDK-written full/PF fixtures, acquired zeros,
format detection independent of extension, ambiguous/explicit HDF5 groups,
embedded and separate noise groups, file-and-group calibration binding, native
dwell precision, channel compatibility and timestamp provenance. Full/PF runner
checks include background and residual QC with an explicit inference double;
they do not execute a trained model. No confirmation or verification JSON is
required.

Two real paired MRD1/MRD2 datasets were checked with this standalone code:

| Case | Shape (z,y,x) | Support | CPU comparisons |
|---|---|---|---|
| Fully sampled | 60×500×500 | 100%, record-based | exact |
| Retrospective z-PF | 60×500×500 | 60%, record-based | exact |

Both pairs had exactly equal complex samples, acquired masks, 16 selected noise
readouts, fitted/relative calibration profiles, sigma, FFT and SNR-unit FFT.
The PF pair also had exactly equal POCS and SNR-unit POCS outputs. Input hashes
were checked before and after; the original files were unchanged. These paired
inputs are separate from the six GPU cases below.

No new MRD1 GPU inference was run. The historical GPU evidence below applies
to MRD2 inputs and the stated earlier processing source. Native MRD1 clock ticks
are not assigned physical units without an explicit declaration; an optional
converter timestamp extension is validated when present. Standard MRD1 inputs
do not require that extension.

## Earlier standalone checks — 2026-11-18

Version `0.1.0.dev2`, executed processing source commit `fbb740b4dd7a815ab4d2fbba516b375c94a50682`.
NumPy 1.26.4, SciPy 1.13.1, pytest 7.4.4 and MRD SDK 2.2.1:

- Windows Python 3.12.7 source suite: **147 passed, 1 skipped**.
- Linux Python 3.12.16 installed-package suite: **147 passed, 1 skipped**.
  The skip is the optional synthetic public-large CUDA test; actual GPU execution
  was tested separately in the six real-data runs below.
- CLI help includes embedded MRD calibration, optional hash JSON, automatic
  dwell/channel checks, the background ROI and all three model sizes.
- Wheel and source distribution built successfully, including a wheel rebuilt
  from the source distribution. The separately installed wheel passed the same
  software suite. All 17 packaged Python files match the selected source; the
  `snr-nd` console entry point and CLI help were checked.
- The distributable source tree and built archives were checked for internal
  project branding, developer identities and machine-specific source paths.

The profile-fit reference regression permits a relative tolerance of 10 ppm
between separate finite-difference optimizer runs. An initial full-suite run
observed a 3.6 ppm difference and failed its former 1e-10 tolerance; the isolated
check passed. The fitting algorithm was not changed. A separate comparison with
known synthetic truth remains in place. This is a software-regression tolerance,
not an experimental uncertainty estimate.

## Real-data GPU validation — 2026-11-18

Six sequential runs completed in an isolated Linux environment: Python 3.12.16,
PyTorch 2.8.0+cu126, scikit-image 0.25.2, PyYAML 6.0.2, NVIDIA H200 NVL. Source and
checkpoint pins were verified. Each acquisition supplied 16 embedded MRD noise
records; dwell/channel checks matched. No confirmation or verification JSON was
used. One fixed user-defined background rectangle was pooled across each volume.

| Acquisition | Shape (z,y,x) | Support | Small | Medium | Large |
|---|---|---|---|---|---|
| Fully sampled | 60×500×500 | 100%, record-based | passed | passed | passed |
| z partial Fourier | 50×500×500 | 60%, explicit legacy zero-line inference | passed | passed | passed |

All six produced original/normalized/denoised complex images, calibration
profile data, background ROI, real/imaginary/magnitude histograms and moments,
full/acquired-support residual QC, native MRD metadata and complete status.
Independent checks verified payload/source hashes, exact calibration selection,
histogram counts/moments and recomputed whole-slice residual metrics. Model-input
and original-reconstruction bytes matched across sizes within each acquisition.

An independent reconstruction audit found acquired-data relative errors below
6e-16 for original images and below 3.3e-8 after the intended complex64 cast of
calibrated inputs. Measured-support scaling matched the saved calibration.
All downloaded run payload hashes matched the server reports. Executed source
hashes matched all 17 recorded Git source blobs.

Input background component SDs were 1.0031/1.0026 (full) and 1.0544/1.0539 (PF),
descriptive observations for these fixed ROIs. All PF runs retained the nonlinear
noise-propagation warning. Selected-slice image/ROI and QC panels were rendered
and inspected for completeness, labels and display consistency. These observations
are not universal noise guarantees or model-quality rankings.

Software checks do not establish scientific denoising quality. Nonlinear POCS
noise propagation, unit-noise statistics and resulting denoising strength remain
unvalidated. Dataset-specific acceptance requires researcher review.
