"""Small server-local runner around the SNR-ND processing blocks."""

import argparse
import ctypes
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import warnings
from datetime import datetime, timezone
from enum import Enum

import numpy as np
import scipy

from . import (
    CartesianKSpace, DenoisingPair, ImageGeometry, ImageVolume, NoiseMeasurements,
    calibrate_noise, reconstruct_fft, reconstruct_pocs, reconstruct_snr_fft,
    reconstruct_snr_pocs, residual_qc,
)
from .analysis.background import BackgroundROI, background_histograms
from .io.mrd_source import mrd_format, dwell_times_match

SOURCE_COMMIT = "0cd04986fb3bdeb137c2f059a1b5e1c29a35e150"
MODEL_HASHES = {
    "small": "08a78f0e61e7657356edfa6f37f1e3e97b6fa380fe41a357584e05123d7caed5",
    "medium": "cd504782790b55b4e15422e18c34cac548182ee6aecf0aec4c4fb770de1c3b39",
    "large": "505e0614b4a86de9c6546c22eed3c546b99fc07966e1fed0401a3364cbeffdee",
}


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    """Write portable strict JSON, including read-only mappings/NumPy scalars."""
    def convert(item):
        if isinstance(item, Mapping):
            return dict(item)
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, Enum):
            return item.value
        if isinstance(item, ctypes.Structure):
            return {field[0]: getattr(item, field[0]) for field in item._fields_}
        if isinstance(item, ctypes.Array):
            return list(item)
        if type(item).__module__ == "mrd.types":
            return vars(item)
        raise TypeError(f"Cannot serialize {type(item).__name__}")

    Path(path).write_text(json.dumps(value, default=convert, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def load_acquisition(path, support_policy, *, dataset=None):
    """Identify MRD1/MRD2 by contents or load an explicit-mask NPZ."""
    if mrd_format(path) is not None:
        from .io import read_mrd
        return read_mrd(path, support_policy=support_policy, dataset=dataset)
    if dataset is not None:
        raise ValueError("--dataset applies only to MRD1 HDF5")
    if path.suffix.lower() != ".npz":
        raise ValueError("Input must be MRD1 HDF5, MRD2 binary or NPZ (kspace, measured_mask)")
    with np.load(path, allow_pickle=False) as bundle:
        geometry = None
        if "affine_xyz_to_world_mm" in bundle or "world_frame" in bundle:
            geometry = ImageGeometry(affine_xyz_to_world_mm=bundle["affine_xyz_to_world_mm"],
                                     world_frame=str(bundle["world_frame"].item()))
        metadata = {"source_sha256": file_hash(path), "support_source": "explicit_npz_mask"}
        if "sample_time_ns" in bundle:
            metadata["sample_time_ns"] = bundle["sample_time_ns"].item()
        if "receiver_channel" in bundle:
            metadata["receiver_channel"] = bundle["receiver_channel"].tolist()
        return CartesianKSpace(data=bundle["kspace"], measured_mask=bundle["measured_mask"],
                              geometry=geometry, metadata=metadata)


def load_noise(path, verification, acquisition, *, indices=None, dataset=None,
               allow_imaging_proxy=False):
    """Read supplied NPZ/MRD measurements and automatically compare available metadata."""
    if type(allow_imaging_proxy) is not bool:
        raise TypeError('allow_imaging_proxy must be a bool')
    digest = file_hash(path)
    acquisition_hash = acquisition.metadata["source_sha256"]
    if "acquisition_sha256" in verification and verification["acquisition_sha256"] != acquisition_hash:
        raise ValueError("Noise calibration verification belongs to a different acquisition")
    if "noise_sha256" in verification and verification["noise_sha256"] != digest:
        raise ValueError("Noise file differs from the calibration verification")
    header = acquisition.metadata.get("mrd_first_imaging_header")
    target = dict(acquisition.metadata)
    if header is not None:
        target.update(sample_time_ns=header.sample_time_ns, receiver_channel=list(header.channel_order),
                      native_sample_time_us=getattr(header, '_mrd1_sample_time_us', None))
    if "acquisition_dataset" in verification and verification["acquisition_dataset"] != target.get("source_dataset"):
        raise ValueError("Optional verification belongs to a different acquisition dataset")
    if mrd_format(path) is not None:
        from .io.noise import read_noise_mrd
        if indices is None and "indices_zero_based" in verification:
            indices = tuple(verification["indices_zero_based"])
        # Same-file measurements must stay in the selected imaging group.
        if digest == acquisition_hash:
            if dataset is not None and dataset.strip('/') != target.get("source_dataset"):
                raise ValueError("Noise calibration belongs to a different acquisition dataset")
            dataset = target.get("source_dataset")
        measured = read_noise_mrd(path, indices=indices, imaging_header=header, dataset=dataset)
        readouts, metadata = measured.readouts, dict(measured.metadata)
        if "noise_dataset" in verification and verification["noise_dataset"] != metadata.get("source_dataset"):
            raise ValueError("Optional verification belongs to a different noise dataset")
    elif path.suffix.lower() == ".npz":
        if dataset is not None:
            raise ValueError("--noise-dataset applies only to MRD1 HDF5")
        if indices is not None:
            raise ValueError("--noise-indices applies to MRD noise records; NPZ uses all supplied readouts")
        with np.load(path, allow_pickle=False) as bundle:
            readouts = bundle["readouts"].copy()
            metadata = {}
            if "sample_time_ns" in bundle:
                metadata["sample_time_ns"] = bundle["sample_time_ns"].item()
            if "receiver_channel" in bundle:
                metadata["receiver_channel"] = bundle["receiver_channel"].tolist()
    else:
        raise ValueError("Noise measurements must be NPZ, MRD1 HDF5 or MRD2 binary")
    is_proxy = (metadata.get('origin') == 'peripheral_proxy' or
                metadata.get('source_kind') == 'peripheral_imaging_proxy')
    if is_proxy and not allow_imaging_proxy:
        raise ValueError('Imaging proxy calibration requires explicit --allow-imaging-proxy-calibration opt-in')
    if readouts.ndim != 2 or readouts.shape[-1] != acquisition.data.shape[-1]:
        raise ValueError("Noise and imaging readout lengths differ")
    checks = {"readout_length": "matched"}
    for field in ("sample_time_ns", "receiver_channel"):
        actual, expected = metadata.get(field), target.get(field)
        if actual is None or expected is None or (field == "receiver_channel" and (len(actual) == 0 or len(expected) == 0)):
            checks[field] = "unavailable"
        else:
            if field == "sample_time_ns" and (not np.isfinite(actual) or actual <= 0 or not np.isfinite(expected) or expected <= 0):
                raise ValueError("Dwell time must be finite and positive")
            matches = (dwell_times_match(actual, expected, metadata.get("native_sample_time_us"),
                       target.get("native_sample_time_us")) if field == "sample_time_ns"
                       else np.array_equal(actual, expected))
            if not matches:
                raise ValueError(f"Noise/imaging {field} mismatch")
            checks[field] = "matched"
    if "noise_array_sha256" in verification and hashlib.sha256(readouts.tobytes()).hexdigest() != verification["noise_array_sha256"]:
        raise ValueError("Selected noise readouts differ from the optional verification")
    return NoiseMeasurements(readouts=readouts, source_id=digest,
        metadata={**metadata, "origin": "peripheral_proxy" if is_proxy else metadata.get('origin', 'noise_calibration_measurements'),
                  "imaging_proxy_opt_in": allow_imaging_proxy, "imaging_proxy_used": is_proxy,
                  "matched_acquisition_sha256": acquisition_hash,
                  "matched_acquisition_dataset": target.get("source_dataset"), "noise_file_sha256": digest,
                  "compatibility_checks": checks,
                  "measurement_role": metadata.get("measurement_role",
                      "supplied noise-only calibration; not independently certified")})


def infer(image, *, source, model, model_size="large"):
    """Run the existing pinned public worker on this server and validate its exact pair."""
    if model_size not in MODEL_HASHES:
        raise ValueError("Choose small, medium or large")
    model_hash = MODEL_HASHES[model_size]
    submitted = np.ascontiguousarray(image.data, dtype=np.complex64)
    if not np.isfinite(submitted).all():
        raise ValueError("Calibrated input exceeds complex64 range")
    worker = Path(__file__).with_name("denoising") / "public_worker.py"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source.resolve() / "src")
    with tempfile.TemporaryDirectory(prefix="snr-nd-") as temporary:
        directory = Path(temporary)
        payload, output = directory / "input.npy", directory / "output.npz"
        np.save(payload, submitted, allow_pickle=False)
        payload_hash = file_hash(payload)
        subprocess.run([
            sys.executable, "-B", str(worker), "--input", str(payload), "--output", str(output),
            "--source", str(source.resolve()), "--commit", SOURCE_COMMIT,
            "--model", str(model.resolve()), "--model-sha256", model_hash,
            "--input-sha256", payload_hash,
        ], env=environment, check=True)
        with np.load(output, allow_pickle=False) as bundle:
            returned, denoised = bundle["returned_original"], bundle["denoised"]
            record = json.loads(bundle["metadata_json"].item())
        if returned.dtype != np.complex64 or returned.shape != submitted.shape or not np.array_equal(returned, submitted):
            raise ValueError("Worker returned a different inference input")
        if denoised.dtype != np.complex64 or denoised.shape != submitted.shape or not np.isfinite(denoised).all():
            raise ValueError("Invalid SNRAware output")
        expected = {"model_sha256": model_hash, "source_commit": SOURCE_COMMIT,
                    "input_payload_sha256": payload_hash, "cutout": [64, 64, 16],
                    "overlap": [16, 16, 8], "batch_size": 1, "g_factor": "unity", "scaling_factor": 1.0}
        if any(record.get(key) != value for key, value in expected.items()):
            raise ValueError("Worker model/settings identity mismatch")
    record["worker_sha256"] = file_hash(worker)
    record["model_size"] = model_size
    return DenoisingPair(
        input_image=ImageVolume(data=submitted, units=image.units, geometry=image.geometry),
        output_image=ImageVolume(data=denoised, units=image.units, geometry=image.geometry)), record


def load_background_roi(path, image):
    """Read a user-defined rectangle for one slice or all slices; validate before inference."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or set(record) != {"slice_index", "xyxy", "pool_volume"}:
        raise ValueError("Background ROI JSON requires slice_index, xyxy and pool_volume")
    roi = BackgroundROI(slice_index=record["slice_index"], xyxy=tuple(record["xyxy"]))
    result = background_histograms(image, roi, pool_volume=record["pool_volume"])
    if result.status != "available":
        raise ValueError(result.reason)
    return roi, record["pool_volume"]


def background_qc(image, roi, pool_volume, *, unit_noise_reference=False):
    """Describe measured ROI noise without imposing a post-denoising or PF reference."""
    result = background_histograms(image, roi, pool_volume=pool_volume)
    values = dict(result.values)
    values["reference_applicable_units"] = unit_noise_reference
    values["warning"] = "Signal-free background must be confirmed; ROI statistics are descriptive and do not establish model suitability."
    values["reference_note"] = (
        "Unit component Gaussian/Rayleigh references assume signal-free calibrated full-FFT input."
        if unit_noise_reference else
        "No unit-noise reference is asserted for this image; moments and histograms are descriptive.")
    if not unit_noise_reference:
        values["magnitude_reference_mean"] = None
        values["magnitude_reference_sd"] = None
        for histogram in values["histograms"].values():
            histogram["expected_unit_noise_counts"] = None
    return values


def run(*, input_path, noise_path=None, verification_path=None, background_roi_path,
        source, model, output, method, support_policy="records", noise_indices=None, model_size="large",
        dataset=None, noise_dataset=None, minimum_profile_hwhm=.01, excluded_profile_bins=(),
        allow_imaging_proxy=False):
    """Save one FFT or z-PF/POCS run. Existing output directories are never reused."""
    if method not in ("fft", "pocs"):
        raise ValueError("Method must be fft or pocs")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if model_size not in MODEL_HASHES:
        raise ValueError("Choose small, medium or large")
    if noise_path is None:
        if mrd_format(input_path) is None:
            raise ValueError("NPZ acquisitions require --noise; MRD can contain calibration measurements")
        noise_path = input_path
    inputs = {"acquisition": input_path, "noise": noise_path, "background_roi": background_roi_path}
    if verification_path is not None:
        inputs["verification"] = verification_path
    hashes = {name: file_hash(path) for name, path in inputs.items()}
    acquisition = load_acquisition(input_path, support_policy, dataset=dataset)
    if acquisition.metadata["source_sha256"] != hashes["acquisition"]:
        raise ValueError("Acquisition changed while loading")
    verification = json.loads(verification_path.read_text(encoding="utf-8")) if verification_path else {}
    noise = load_noise(noise_path, verification, acquisition, indices=noise_indices, dataset=noise_dataset,
                       allow_imaging_proxy=allow_imaging_proxy)
    calibration = calibrate_noise(noise, minimum_hwhm=minimum_profile_hwhm,
                                  excluded_bins=excluded_profile_bins)
    reconstruct = reconstruct_fft if method == "fft" else reconstruct_pocs
    normalize = reconstruct_snr_fft if method == "fft" else reconstruct_snr_pocs
    original = reconstruct(acquisition)
    normalized = (normalize(acquisition, calibration, allow_imaging_proxy=allow_imaging_proxy)
                  if method == 'pocs' else normalize(acquisition, calibration))
    roi, pool_volume = load_background_roi(background_roi_path, normalized.non_denoised)
    normalization = dict(normalized.non_denoised.metadata["normalization"])
    warning = normalization.get("warning")
    run_warnings = [warning] if warning else []
    if noise.metadata.get("source_kind") == "peripheral_imaging_proxy":
        run_warnings.append("Embedded calibration records are copies of peripheral imaging lines, not dedicated RF-off measurements; signal contamination remains possible.")
    measurement_count = int(noise.readouts.shape[0])
    if measurement_count <= 10:
        run_warnings.append("Only " + str(measurement_count) + " noise calibration measurements supplied; "
                            "ideally use more than 10 under acquisition conditions similar to the image, especially bandwidth.")
    for message in run_warnings:
        warnings.warn(message, UserWarning, stacklevel=2)
    # Reserve the output before inference; interrupted/failed runs remain visibly incomplete.
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"status": "running", "method": method, "warnings": run_warnings})
    try:
        pair, inference = infer(normalized.non_denoised, source=source, model=model, model_size=model_size)
        qc = residual_qc(pair, measured_mask=acquisition.measured_mask)
        if any(file_hash(path) != hashes[name] for name, path in inputs.items()):
            raise ValueError("An input file changed during processing")
        np.save(output / "reconstruction.npy", original.non_denoised.data, allow_pickle=False)
        np.save(output / "input.npy", pair.input_image.data, allow_pickle=False)
        np.save(output / "denoised.npy", pair.output_image.data, allow_pickle=False)
        np.save(output / "measured_mask.npy", acquisition.measured_mask, allow_pickle=False)
        if "mrd_header" in acquisition.metadata:
            # Retain native fields; a regular affine is not invented from MRD headers.
            for key in ("mrd_header", "mrd_first_imaging_header"):
                write_json(output / (key + ".json"), acquisition.metadata[key])
            np.save(output / "recorded_mask.npy", acquisition.metadata["recorded_mask"], allow_pickle=False)
            if "mrd1_header_xml" in acquisition.metadata:
                (output / "mrd1_header.xml").write_text(acquisition.metadata["mrd1_header_xml"], encoding="utf-8")
        np.savez_compressed(output / "profile_qc.npz", raw_readouts=calibration.raw_readouts,
            readout_images=calibration.readout_images, mean_magnitude=calibration.mean_magnitude,
            observed_power=calibration.observed_power, fitted_power=calibration.fitted_power,
            relative_profile=calibration.relative_profile)
        write_json(output / "denoising_qc.json", dict(qc.values))
        write_json(output / "background_roi.json", {**roi.record(), "pool_volume": pool_volume})
        write_json(output / "noise_qc.json", {
            "reconstruction": background_qc(original.non_denoised, roi, pool_volume),
            "input": background_qc(pair.input_image, roi, pool_volume, unit_noise_reference=method == "fft"),
            "denoised": background_qc(pair.output_image, roi, pool_volume),
        })
        geometry = acquisition.geometry
        from . import __version__
        source_hashes = {str(p.relative_to(Path(__file__).parent)): file_hash(p)
                         for p in sorted(Path(__file__).parent.rglob("*.py"))}
        products = {p.name: file_hash(p) for p in sorted(output.iterdir()) if p.name != "status.json"}
        write_json(output / "report.json", {
            "version": __version__, "completed_utc": datetime.now(timezone.utc).isoformat(),
            "package_source_sha256": source_hashes, "input_sha256": hashes,
            "method": method, "axis_order": "zyx", "shape": list(acquisition.data.shape),
            "reconstruction_units": original.non_denoised.units, "pair_units": pair.input_image.units,
            "geometry": None if geometry is None else {
                "affine_xyz_to_world_mm": geometry.affine_xyz_to_world_mm, "world_frame": geometry.world_frame},
            "acquisition_metadata": {k: v for k, v in acquisition.metadata.items()
                                     if k not in ("mrd_header", "mrd_first_imaging_header", "recorded_mask")},
            "verification": verification,
            "reconstruction": dict(original.provenance), "normalization": normalization,
            "profile_fit": dict(calibration.fit), "inference": inference, "warnings": run_warnings,
            "noise_measurement_count": measurement_count,
            "noise_provenance": dict(noise.metadata),
            "imaging_proxy_opt_in": allow_imaging_proxy,
            "imaging_proxy_used": noise.metadata['imaging_proxy_used'],
            "noise_compatibility": dict(noise.metadata.get("compatibility_checks", {})),
            "output_sha256": products, "scientific_acceptance": "not assessed",
            "numpy": np.__version__, "scipy": scipy.__version__, "python": sys.version,
        })
        write_json(output / "status.json", {"status": "complete", "warnings": run_warnings})
    except Exception as error:
        write_json(output / "status.json", {"status": "failed", "error": str(error)})
        raise
    return output


def parse_noise_indices(value):
    """Parse an exclusive range 0:16 or comma-separated zero-based MRD noise indices."""
    try:
        if ":" in value:
            start, stop = (int(x) for x in value.split(":"))
            indices = tuple(range(start, stop))
        else:
            indices = tuple(int(x) for x in value.split(","))
        if not indices or min(indices) < 0 or len(set(indices)) != len(indices):
            raise ValueError
        return indices
    except ValueError:
        raise argparse.ArgumentTypeError("Use a nonnegative range 0:16 or comma-separated indices 0,1,2") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "background-roi", "source", "model", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--noise", type=Path, help="Noise NPZ/MRD; defaults to noise records in --input MRD")
    parser.add_argument("--dataset", help="MRD1 acquisition group; required when ambiguous")
    parser.add_argument("--noise-dataset", help="Group in a separate MRD1 noise file; embedded noise inherits --dataset")
    parser.add_argument("--noise-indices", type=parse_noise_indices, help="Optional MRD noise-record subset, e.g. 0:16; default all")
    parser.add_argument("--allow-imaging-proxy-calibration", action="store_true",
                        help="Explicitly allow identified imaging-line proxies; signal contamination and noise statistics remain unvalidated")
    parser.add_argument("--minimum-profile-hwhm", type=float, default=.01,
                        help="Lower bound on Lorentzian power HWHM on normalized [-1,1] readout coordinate (default 0.01)")
    parser.add_argument("--exclude-profile-bins", type=parse_noise_indices, default=(),
                        help="Zero-based readout-image bins omitted from broad profile fit only; EMI is not subtracted")
    parser.add_argument("--verification", type=Path, help="Optional hash/selection audit JSON; no confirmation is required")
    parser.add_argument("--model-size", choices=tuple(MODEL_HASHES), default="large")
    parser.add_argument("--method", required=True, choices=("fft", "pocs"))
    parser.add_argument("--support-policy", choices=("records", "nonzero_lines"), default="records",
                        help="MRD only: records preserves acquired zeros; nonzero_lines is explicit legacy inference")
    args = parser.parse_args()
    run(input_path=args.input, noise_path=args.noise, verification_path=args.verification,
        background_roi_path=args.background_roi,
        noise_indices=args.noise_indices, model_size=args.model_size,
        dataset=args.dataset, noise_dataset=args.noise_dataset,
        source=args.source, model=args.model, output=args.output, method=args.method,
        support_policy=args.support_policy, minimum_profile_hwhm=args.minimum_profile_hwhm,
        excluded_profile_bins=args.exclude_profile_bins,
        allow_imaging_proxy=args.allow_imaging_proxy_calibration)
    print(f"Saved complete run: {args.output}")


if __name__ == "__main__":
    main()
