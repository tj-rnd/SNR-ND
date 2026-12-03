"""Imaging proxies require deliberate use and retain acquisition identity.

Use the real SDK fixture and converter, with deterministic inference doubles;
these tests make no claim about proxy purity or learned-model performance.
"""
from dataclasses import replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

mrd = pytest.importorskip("mrd")
pytest.importorskip("ismrmrd")
pytest.importorskip("h5py")

from snr_nd import (
    CartesianKSpace, DenoisingPair, ImageVolume, calibrate_noise,
    reconstruct_snr_fft, reconstruct_snr_pocs,
)
from snr_nd import standalone as runner
from snr_nd.io.noise import read_noise_mrd
from snr_nd.normalization.core import peripheral_noise


REPO = Path(__file__).resolve().parents[2]
CONVERTER = REPO / 'Documentation/tools/embed_peripheral_calibration.py'
pytestmark = pytest.mark.skipif(
    not CONVERTER.is_file(), reason='Converter integration tests require the full repository Documentation/tools utility')
_spec = importlib.util.spec_from_file_location("proxy_standard_sdk_fixture",
                                            Path(__file__).with_name("test_mrd1.py"))
_sdk_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sdk_fixture)


def _read_stream(path):
    with path.open("rb") as stream:
        reader = mrd.BinaryMrdReader(stream)
        header = reader.read_header()
        records = list(reader.read_data())
    return header, records


def _write_stream(path, header, records):
    with path.open("wb") as stream:
        writer = mrd.BinaryMrdWriter(stream)
        writer.write_header(header)
        writer.write_data(iter(records))
        writer.close()


@pytest.fixture(scope="module", params=[False, True], ids=["full", "partial-fourier"])
def proxy_case(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("proxy-pf" if request.param else "proxy-full")
    _, sdk_stream, records = _sdk_fixture.write_pair(root, partial=request.param)
    header, _ = _read_stream(sdk_stream)
    # Keep this policy regression independent of the optional-counter fix.
    for counter, acquisition in enumerate(records):
        acquisition.head.scan_counter = counter
    source = root / "source.mrd"
    _write_stream(source, header, [mrd.StreamItem.Acquisition(a) for a in records])
    derived = root / "with-proxy.mrd"
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                       PYTHONPATH=str(REPO / "Code" / "src"))
    completed = subprocess.run(
        [sys.executable, str(CONVERTER),
         "--input", str(source), "--output", str(derived), "--support-policy", "records"],
        capture_output=True, text=True, env=environment, timeout=90,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    source_acquisition = runner.load_acquisition(source, "records")
    derived_acquisition = runner.load_acquisition(derived, "records")
    np.testing.assert_array_equal(source_acquisition.data, derived_acquisition.data)
    np.testing.assert_array_equal(source_acquisition.measured_mask, derived_acquisition.measured_mask)
    return {
        "root": root, "source": source, "proxy": derived, "partial": request.param,
        "source_acquisition": source_acquisition, "derived_acquisition": derived_acquisition,
    }


@pytest.fixture
def inference_double(monkeypatch):
    calls = []

    def infer(image, **kwargs):
        calls.append(image)
        submitted = ImageVolume(data=image.data.astype(np.complex64), units=image.units)
        output = ImageVolume(data=submitted.data * np.float32(.8), units=image.units)
        return DenoisingPair(input_image=submitted, output_image=output), {"test_double": True}

    monkeypatch.setattr(runner, "infer", infer)
    return calls


def _arguments(case, tmp_path, *, separate=False, method=None):
    roi = tmp_path / "background.json"
    runner.write_json(roi, {"slice_index": 0, "xyxy": [0, 0, 4, 4], "pool_volume": True})
    arguments = dict(
        input_path=case["source"] if separate else case["proxy"],
        background_roi_path=roi, source=tmp_path, model=tmp_path,
        output=tmp_path / "result", method=method or ("pocs" if case["partial"] else "fft"),
    )
    if separate:
        arguments["noise_path"] = case["proxy"]
    return arguments


def test_reader_preserves_proxy_origin_and_derived_source_binding(proxy_case):
    noise = read_noise_mrd(proxy_case["proxy"])
    metadata = noise.metadata
    acquisition = proxy_case["derived_acquisition"]
    assert metadata["origin"] == "peripheral_proxy"
    assert metadata["source_kind"] == "peripheral_imaging_proxy"
    assert metadata["compatibility_checked"] is True
    assert metadata["matched_acquisition_sha256"] == runner.file_hash(proxy_case["proxy"])
    assert metadata["matched_acquisition_sha256"] != runner.file_hash(proxy_case["source"])
    assert metadata["source_array_sha256"] == hashlib.sha256(acquisition.data.tobytes()).hexdigest()
    assert metadata["source_mask_sha256"] == hashlib.sha256(acquisition.measured_mask.tobytes()).hexdigest()
    assert metadata["calibration_provenance"]["source_mrd_sha256"] == runner.file_hash(proxy_case["source"])
    assert "not dedicated RF-off" in metadata["measurement_role"]


@pytest.mark.parametrize("separate", [False, True], ids=["embedded", "separate"])
def test_loader_requires_opt_in_and_keeps_proxy_identity(proxy_case, separate):
    acquisition = proxy_case["source_acquisition" if separate else "derived_acquisition"]
    with pytest.raises(ValueError, match="[Pp]roxy|imaging"):
        runner.load_noise(proxy_case["proxy"], {}, acquisition)
    accepted = runner.load_noise(proxy_case["proxy"], {}, acquisition, allow_imaging_proxy=True)
    assert accepted.metadata["origin"] == "peripheral_proxy"
    assert accepted.metadata["source_kind"] == "peripheral_imaging_proxy"
    assert accepted.metadata["matched_acquisition_sha256"] == acquisition.metadata["source_sha256"]
    reconstruct_snr_fft(acquisition, calibrate_noise(accepted))


@pytest.mark.parametrize("separate", [False, True], ids=["embedded", "separate"])
@pytest.mark.parametrize("method", ["fft", "pocs"])
def test_runner_rejects_proxy_before_inference_without_opt_in(
        proxy_case, tmp_path, inference_double, separate, method):
    with pytest.raises(ValueError, match="[Pp]roxy|imaging"):
        runner.run(**_arguments(proxy_case, tmp_path, separate=separate, method=method))
    assert inference_double == []


@pytest.mark.parametrize("separate", [False, True], ids=["embedded", "separate"])
def test_runner_opt_in_is_recorded_and_does_not_claim_validated_noise(
        proxy_case, tmp_path, inference_double, separate):
    arguments = _arguments(proxy_case, tmp_path, separate=separate)
    runner.run(**arguments, allow_imaging_proxy=True)
    assert len(inference_double) == 1
    report = json.loads((arguments["output"] / "report.json").read_text())
    assert report["imaging_proxy_opt_in"] is True
    assert report["imaging_proxy_used"] is True
    assert report["noise_provenance"]["origin"] == "peripheral_proxy"
    assert report["noise_provenance"]["source_kind"] == "peripheral_imaging_proxy"
    assert any("proxy" in warning.lower() or "peripheral" in warning.lower()
               for warning in report["warnings"])
    if proxy_case["partial"]:
        assert report["normalization"]["noise_propagation_validated"] is False
        assert report["normalization"]["imaging_proxy_opt_in"] is True
        assert report["normalization"]["imaging_proxy_used"] is True


def test_direct_and_repackaged_core_fft_agree(proxy_case):
    source = proxy_case["source_acquisition"]
    derived = proxy_case["derived_acquisition"]
    direct_noise = peripheral_noise(source)
    repackaged_noise = read_noise_mrd(proxy_case["proxy"])
    np.testing.assert_array_equal(direct_noise.readouts, repackaged_noise.readouts)
    direct = reconstruct_snr_fft(source, calibrate_noise(direct_noise))
    repackaged = reconstruct_snr_fft(derived, calibrate_noise(repackaged_noise))
    np.testing.assert_array_equal(direct.non_denoised.data, repackaged.non_denoised.data)
    assert repackaged.non_denoised.metadata["normalization"]["origin"] == "peripheral_proxy"


def test_direct_and_repackaged_core_pocs_require_the_same_opt_in(proxy_case):
    pairs = [
        (proxy_case["source_acquisition"], peripheral_noise(proxy_case["source_acquisition"])),
        (proxy_case["derived_acquisition"], read_noise_mrd(proxy_case["proxy"])),
    ]
    outputs = []
    for acquisition, noise in pairs:
        calibration = calibrate_noise(noise)
        with pytest.raises(ValueError, match="[Pp]roxy|measurements|imaging"):
            reconstruct_snr_pocs(acquisition, calibration)
        if not proxy_case["partial"]:
            with pytest.raises(ValueError, match="asymmetric partial-Fourier support"):
                reconstruct_snr_pocs(acquisition, calibration, allow_imaging_proxy=True)
            continue
        result = reconstruct_snr_pocs(acquisition, calibration, allow_imaging_proxy=True)
        outputs.append(result.non_denoised.data)
        record = result.non_denoised.metadata["normalization"]
        assert record["origin"] == "peripheral_proxy"
        assert record["imaging_proxy_opt_in"] is True
        assert record["imaging_proxy_used"] is True
        assert record["noise_propagation_validated"] is False
    if proxy_case["partial"]:
        np.testing.assert_array_equal(*outputs)


@pytest.mark.parametrize("field", ["source_array_sha256", "source_mask_sha256"])
@pytest.mark.parametrize("value", [None, "0" * 64], ids=["missing", "wrong"])
def test_opt_in_cannot_bypass_proxy_hash_bindings(proxy_case, field, value):
    calibration = calibrate_noise(read_noise_mrd(proxy_case["proxy"]))
    metadata = dict(calibration.provenance)
    if value is None:
        metadata.pop(field)
    else:
        metadata[field] = value
    tampered = replace(calibration, provenance=metadata)
    acquisition = proxy_case["derived_acquisition"]
    with pytest.raises(ValueError, match="[Pp]roxy|k-space|mask"):
        reconstruct_snr_fft(acquisition, tampered)
    if proxy_case["partial"]:
        with pytest.raises(ValueError, match="[Pp]roxy|k-space|mask"):
            reconstruct_snr_pocs(acquisition, tampered, allow_imaging_proxy=True)


@pytest.mark.parametrize("change", ["data", "mask", "dataset"])
def test_opt_in_does_not_accept_a_changed_acquisition(proxy_case, change):
    acquisition = proxy_case["derived_acquisition"]
    calibration = calibrate_noise(read_noise_mrd(proxy_case["proxy"]))
    data, mask, metadata = acquisition.data.copy(), acquisition.measured_mask.copy(), dict(acquisition.metadata)
    if change == "data":
        data[1, 3, 7] += 1
    elif change == "mask":
        # This is an explicitly acquired zero, so changing only the mask is legal.
        mask[0, 0] = False
    else:
        metadata["source_dataset"] = "different-dataset"
    changed = CartesianKSpace(data=data, measured_mask=mask, geometry=acquisition.geometry, metadata=metadata)
    with pytest.raises(ValueError, match="different|[Pp]roxy"):
        reconstruct_snr_fft(changed, calibration)
    if proxy_case["partial"]:
        with pytest.raises(ValueError, match="different|[Pp]roxy"):
            reconstruct_snr_pocs(changed, calibration, allow_imaging_proxy=True)


@pytest.mark.parametrize("value", [1, "yes", None, np.bool_(True)])
def test_non_boolean_opt_in_is_rejected(proxy_case, tmp_path, inference_double, value):
    acquisition = proxy_case["derived_acquisition"]
    with pytest.raises((TypeError, ValueError), match="bool|[Pp]roxy|imaging"):
        runner.load_noise(proxy_case["proxy"], {}, acquisition, allow_imaging_proxy=value)
    with pytest.raises((TypeError, ValueError), match="bool|[Pp]roxy|imaging"):
        runner.run(**_arguments(proxy_case, tmp_path), allow_imaging_proxy=value)
    assert inference_double == []
    if proxy_case["partial"]:
        calibration = calibrate_noise(read_noise_mrd(proxy_case["proxy"]))
        with pytest.raises((TypeError, ValueError), match="bool|[Pp]roxy|imaging"):
            reconstruct_snr_pocs(acquisition, calibration, allow_imaging_proxy=value)


def test_opt_in_is_not_a_missing_calibration_fallback(proxy_case, tmp_path, inference_double):
    header, records = _read_stream(proxy_case["source"])
    noise_free = tmp_path / "no-calibration.mrd"
    records = [item for item in records if not (
        isinstance(item, mrd.StreamItem.Acquisition)
        and mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT in item.value.head.flags)]
    _write_stream(noise_free, header, records)
    arguments = _arguments(proxy_case, tmp_path)
    arguments["input_path"] = noise_free
    with pytest.raises(ValueError, match="[Nn]oise|calibration"):
        runner.run(**arguments, allow_imaging_proxy=True)
    assert inference_double == []


def test_cli_exposes_deliberate_proxy_opt_in(proxy_case, tmp_path, monkeypatch, inference_double):
    arguments = _arguments(proxy_case, tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "snr-nd", "--input", str(arguments["input_path"]),
        "--background-roi", str(arguments["background_roi_path"]),
        "--source", str(tmp_path), "--model", str(tmp_path),
        "--output", str(arguments["output"]), "--method", arguments["method"],
        "--allow-imaging-proxy-calibration",
    ])
    runner.main()
    assert len(inference_double) == 1
    report = json.loads((arguments["output"] / "report.json").read_text())
    assert report["imaging_proxy_opt_in"] is True
    assert report["imaging_proxy_used"] is True
