# Input format reference

For installation and a first run, start with the [landing README](../README.md).
Run the examples below from the local repository root.
This page describes the acquisition and noise files accepted by SNR-ND.

## Acquisition data

Input is **single-coil, single-encoding, single-volume Cartesian complex data**,
centered on its grid. Arrays use `(z,y,x)`: `x` is readout, `y` first phase encoding,
`z` second phase encoding. Transforms are centered and unitary.

For NPZ, supply:

| Array | Content |
|---|---|
| `kspace` | Finite complex `(nz,ny,nx)` array |
| `measured_mask` | Boolean `(nz,ny)` mask of acquired whole readouts |
| `affine_xyz_to_world_mm`, `world_frame` | Optional pair: 4x4 affine and scalar world-frame string, e.g. `LPS` |
| `sample_time_ns`, `receiver_channel` | Optional metadata: scalar dwell time in ns, 1D channel IDs; enables automatic calibration matching |

Unacquired readouts must be zero-filled. Explicit acquired zero readouts remain
acquired. Physical geometry is not guessed when absent.

```python
import numpy as np
# Use your acquisition arrays:
np.savez('acquisition.npz', kspace=kspace, measured_mask=measured_mask)
```

**MRD1** is standard ISMRMRD HDF5; **MRD2** is the newer Yardl binary stream.
Both may use `.mrd`; MRD1 also commonly uses `.h5`/`.hdf5`. File signatures choose
the decoder. Ordinary arbitrary HDF5 is not accepted as MRD. Supply acquisition
records, not reconstructed image records. Both formats use the same Cartesian
assembly and expect:

- One Cartesian header encoding, matching encoded/reconstruction matrix sizes
  and centered encoding limits.
- Complex acquisition data shaped `(1,nx)` with a centered `center_sample`.
- `kspace_encode_step_1=y`, `kspace_encode_step_2=z`, valid zero-based indices,
  and one record per acquired `(z,y)` line.
- Consistent dwell time, receiver channel, position/orientation and volume IDs.
  Readout ordering, dimensions and preprocessing must already match these conventions.

Noise-flagged records are excluded from image formation and can be used directly
as calibration measurements. Native MRD headers
are retained. Unsupported channels/encodings/volumes, repeated lines, cropping
or reversal are rejected explicitly.

**MRD input requires the Python reader package.** Install it with:

```bash
python -m pip install './Code[mrd]'
# Installs mrd-python==2.2.1, ismrmrd==1.15.0, h5py==3.16.0.
```

For MRD1, standard individual acquisitions live in a group's `data` dataset,
with its standard XML header in `xml` (commonly `/dataset/data` and `/dataset/xml`).
A single acquisition-bearing group is selected automatically. Multiple groups
require `--dataset NAME`; groups are never merged. Embedded noise uses the exact
selected imaging group. A different group in the same file is rejected for
calibration even though the overall file hash matches.

Example with embedded MRD1 calibration:

```bash
snr-nd --input Data/scan.h5 --dataset dataset --noise-indices 0:16 \
  --background-roi Data/roi.json --method fft --model-size large \
  --source external/SNRAware --model Models/large/snraware_large_model.pts \
  --output Results/new-run
```

For a separate MRD1 noise file, use `--noise Data/noise.h5` and, if ambiguous,
`--noise-dataset NAME`. It may have its own group name; the resulting calibration
is bound to the selected imaging file and group. Dataset options apply only to
MRD1, not MRD2 or NPZ. The optional hash audit can also record
`acquisition_dataset` and `noise_dataset`; it remains optional.

NPZ input needs no MRD package. Default MRD policy `records` trusts acquisition
records, including acquired zeros. If a verified legacy export uses zero
placeholders, explicitly choose `--support-policy nonzero_lines`. Only whole
exactly-zero readouts are inferred missing; original record support is retained.
Near-zero samples are not thresholded. An NPZ's explicit mask is authoritative.

Select `--method fft` for fully sampled or undersampled data. Missing readouts
remain zero-filled; the measured mask and acquired fraction are recorded, and
SNR normalization accounts for the measured fraction. Aliasing from undersampling
remains in the FFT image. Select `--method pocs` for known z partial Fourier
with symmetric central phase overlap. Missing corners alone do not
establish PF. POCS uses up to 20 iterations and relative-change tolerance 0.001,
retaining acquired values and original support.

## Noise calibration measurements

Supply noise-only measurements in the acquisition MRD, in a separate MRD noise
stream, or as complex `readouts` of shape `(n_measurements,nx)` in NPZ. The
readout length must match the acquisition. Use enough measurements for a
representative estimate, **ideally more than 10**. Measurements means readouts,
not samples within one readout. Ten or fewer are accepted with a saved advisory.

Acquire calibration under conditions similar to the image acquisition, mainly
**receiver bandwidth**, and also dwell/readout sampling, receiver gain and
preprocessing. Otherwise image noise spectrum/profile and amplitude may differ
from those measured in calibration. Noise-only measurements are expected, with
RF excitation disabled. These are supplied as calibration measurements; the
program does not require a confirmation prompt or an evidence statement.

For an acquisition MRD containing noise records, omit `--noise`. By default all
records flagged `IS_NOISE_MEASUREMENT` are selected. Use `--noise-indices 0:16`
for the first 16, or `--noise-indices 0,2,4` for explicit zero-based noise-record
indices. A separate MRD is selected with `--noise calibration.mrd`; a noise-only
stream is supported when its records/header encode the required readout metadata.

MRD1 noise measurements are ordinary records in the selected group's `data`,
flagged `IS_NOISE_MEASUREMENT`, with their individual complex samples and headers.
They are not a custom noise blob or an averaged substitute. The same zero-based
noise-record selection applies to MRD1 and MRD2.

Dwell time, channel-mask-derived receiver IDs, readout length, center and
preprocessing flags are checked automatically for MRD. Native MRD1 dwell is
float32 microseconds: comparisons occur before rounding to integer nanoseconds,
so sub-ns discrepancies are not hidden by rounding. Compatible cross-format
MRD1/MRD2 dwell is compared in the float32-us representation as well as ns.
A dwell/channel mismatch is rejected.
For NPZ, add scalar `sample_time_ns` and 1D `receiver_channel` arrays to both
acquisition and calibration files to enable equivalent checks. Missing fields
are reported as unavailable, not assumed matched. Receiver gain and actual
noise-only acquisition state cannot be established from missing metadata.

```python
np.savez('noise.npz', readouts=noise_readouts, sample_time_ns=dwell_ns, receiver_channel=[0])
```

An **optional** hash audit JSON may be supplied using `--verification`. It is not
needed to run. Compute file hashes with `sha256sum` if using it. The optional
[example](calibration.example.json) contains:

```json
{
  "acquisition_sha256": "SHA256_OF_ACQUISITION_FILE",
  "noise_sha256": "SHA256_OF_NOISE_FILE"
}
```

For embedded noise the acquisition and noise file hashes are the same. Optional
`indices_zero_based` and `noise_array_sha256` fields can audit an exact MRD subset.
Hashes do not replace the automatic metadata checks. Run reports always save
file/array identities and compatibility-check outcomes, even without this JSON.

## MRD metadata in the results

MRD runs save mapped header JSON and `recorded_mask.npy`; MRD1 also saves
`mrd1_header.xml`. The report records the selected group and input format.
Native MRD1 clock ticks have exporter-dependent units: physical timestamps are
left unset unless a tick unit is explicitly declared. An optional converter
extension can supply exact timestamps alongside standard clock fields; the
reader validates it when present. Ordinary MRD1 inputs need no such extension.

## Experimental imaging proxy calibration

An MRD2 may contain copies of peripheral imaging lines flagged for calibration.
These are **imaging proxies**, not independently acquired RF-off noise. A
`snr_nd_calibration_provenance` user string records that distinction, selection
and raw-proxy checksum. The reader verifies the checksum, and reports retain
the provenance and an explicit proxy warning. Signal contamination remains
possible even when proxy and background statistics appear reasonable.

For MRD2 preparation, the optional utility
[`tools/embed_peripheral_calibration.py`](tools/embed_peripheral_calibration.py)
creates a **new** file containing those calibration records:

```bash
python Documentation/tools/embed_peripheral_calibration.py \
  --input Data/original-brain.mrd --output Data/brain-with-proxy.mrd \
  --support-policy nonzero_lines
```

It uses alternating lines in the outer 10% of acquired phase-encoding radius,
matching `peripheral_noise`. A `--selection FILE.npz` argument can require exact
agreement with stored calibration coordinates. Original noise-flagged records
are replaced, while every imaging record, complex sample and measured mask is
verified unchanged. The source is never overwritten. The new header and a JSON
sidecar explicitly identify the records as imaging proxies. Missing optional
scan counters are preserved in original records; generated calibration records
receive counters above the largest supplied counter.

The standard CLI requires supplied noise measurements by default. To use an
identified imaging proxy for either FFT or POCS, explicitly add
`--allow-imaging-proxy-calibration`. This option never estimates missing noise,
silently substitutes imaging lines, or changes the classification of a proxy
into a measured-noise acquisition. No new confirmation is required for supplied
noise measurements. The flag is recorded separately from whether a proxy was used.

The reader retains `origin=peripheral_proxy`, verifies the copied readout checksum,
and retains the original acquisition provenance. Reconstruction also checks the
complete imaging-array and measured-mask hashes against the proxy selection.
The current derived MRD checksum binds the calibration to the file being read;
the original MRD checksum remains historical provenance. A missing or mismatched
array/mask binding cannot be bypassed with the opt-in flag.

For Python use, the standalone loader/runner accept `allow_imaging_proxy=True`.
The POCS core also requires that explicit keyword. Existing plain FFT proxy APIs
retain their source-binding checks. Reports and warnings identify this experimental
route. The option and preservation checks do not prove absence of signal in the
proxy, spatially uniform noise, or valid Gaussian/Rayleigh statistics after POCS.

## Optional profile-fit constraints

When independently known coil bandwidth makes a narrow fitted resonance implausible,
use `--minimum-profile-hwhm VALUE`. This constrains the Lorentzian **power**
half-width on the normalized readout coordinate `[-1,1]`; it does not force a
flat profile. For center frequency `f0`, full receive bandwidth `BW`, and a
maximum plausible quality factor `Qmax`, the corresponding lower bound is
`f0 / (Qmax * BW)`, using consistent frequency units. This interpretation
assumes a single resonant power contribution. Record the independent basis
for a width constraint; do not choose it to optimize image-background statistics.
The default `0.01` preserves the previous fitting range. Bounds and resulting
parameters are retained in `report.json`.

Use `--exclude-profile-bins 75:84` to omit known narrow contaminants from the
broad fit. These are zero-based readout-image bins after the one-dimensional
inverse FFT, not acquisition time samples. Exclusion affects only fitting:
no narrowband signal is subtracted or selectively attenuated. The equivalent
Python arguments are `calibrate_noise(..., minimum_hwhm=VALUE, excluded_bins=(...))`.

## Checkpoint identities

The supported source revision is
`0cd04986fb3bdeb137c2f059a1b5e1c29a35e150` of the public
[SNRAware repository](https://github.com/microsoft/SNRAware).
Keep that checkout unchanged. SNR-ND checks the source revision and checkpoint
checksum before inference. Supported checkpoint SHA-256 values are:

| Size | SHA-256 |
|---|---|
| small | `08a78f0e61e7657356edfa6f37f1e3e97b6fa380fe41a357584e05123d7caed5` |
| medium | `cd504782790b55b4e15422e18c34cac548182ee6aecf0aec4c4fb770de1c3b39` |
| large | `505e0614b4a86de9c6546c22eed3c546b99fc07966e1fed0401a3364cbeffdee` |

Inference uses real and imaginary image channels plus a unity g-factor channel,
scaling factor 1, cutout `(64,64,16)`, overlap `(16,16,8)` and batch size 1.
Set `TMPDIR="$PWD/.tmp"` from the repository root, as shown in the README,
to keep temporary worker files inside the repository.
