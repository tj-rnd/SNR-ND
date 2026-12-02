"""New tests cover orchestration; inference doubles do not validate the model."""
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from snr_nd import DenoisingPair, ImageGeometry, ImageVolume, centered_transform
from snr_nd import standalone as runner


@pytest.fixture
def case(tmp_path):
    rng = np.random.default_rng(31)
    data = rng.normal(size=(24, 12, 32)) + 1j * rng.normal(size=(24, 12, 32))
    noise = rng.normal(size=(128, 32)) + 1j * rng.normal(size=(128, 32))
    acquisition = tmp_path / "acquisition.npz"
    noise_path = tmp_path / "noise.npz"
    np.savez(acquisition, kspace=data, measured_mask=np.ones(data.shape[:2], bool))
    np.savez(noise_path, readouts=noise)
    verification = tmp_path / "verification.json"
    values = {"acquisition_sha256": runner.file_hash(acquisition),
              "noise_sha256": runner.file_hash(noise_path), "compatibility_checked": True,
              "calibration_evidence": "Synthetic independent complex noise; identical receiver simulation"}
    runner.write_json(verification, values)
    roi_path = tmp_path / "roi.json"
    runner.write_json(roi_path, {"slice_index": 0, "xyxy": [0, 0, 4, 4], "pool_volume": True})
    return dict(input_path=acquisition, noise_path=noise_path, verification_path=verification,
                background_roi_path=roi_path,
                source=tmp_path / "source", model=tmp_path / "large.pts",
                output=tmp_path / "result", method="fft")


def fake_infer(image, **kwargs):
    submitted = ImageVolume(data=image.data.astype(np.complex64), units=image.units, geometry=image.geometry)
    output = ImageVolume(data=submitted.data * np.float32(.8), units=image.units, geometry=image.geometry)
    return DenoisingPair(input_image=submitted, output_image=output), {"test_double": True}


def test_runner_records_explicit_profile_constraints(case, monkeypatch):
    monkeypatch.setattr(runner, "infer", fake_infer)
    runner.run(**case, minimum_profile_hwhm=.8, excluded_profile_bins=(3,4))
    report = json.loads((case['output']/'report.json').read_text())
    assert report['profile_fit']['minimum_hwhm_normalized'] == .8
    assert report['profile_fit']['power_hwhm_normalized'] >= .8
    assert report['profile_fit']['excluded_from_fit_bins_zero_based'] == [3,4]


@pytest.mark.parametrize("method", ["fft", "pocs"])
def test_pipeline_outputs_exact_pair_and_preserves_inputs(case, monkeypatch, method):
    case["method"] = method
    if method == "pocs":
        with np.load(case["input_path"]) as bundle:
            data = bundle["kspace"].copy()
        mask = np.ones(data.shape[:2], bool)
        mask[15:] = False
        data[~mask] = 0
        np.savez(case["input_path"], kspace=data, measured_mask=mask)
        values = json.loads(case["verification_path"].read_text())
        values["acquisition_sha256"] = runner.file_hash(case["input_path"])
        runner.write_json(case["verification_path"], values)
    before = {key: runner.file_hash(case[key]) for key in ("input_path", "noise_path", "verification_path")}
    monkeypatch.setattr(runner, "infer", fake_infer)
    if method == "pocs":
        with pytest.warns(UserWarning, match="unvalidated"):
            runner.run(**case)
    else:
        runner.run(**case)
    directory = case["output"]
    original = np.load(directory / "input.npy")
    denoised = np.load(directory / "denoised.npy")
    assert original.dtype == denoised.dtype == np.complex64
    np.testing.assert_array_equal(denoised, original * np.float32(.8))
    report = json.loads((directory / "report.json").read_text())
    assert report["normalization"]["origin"] == "noise_calibration_measurements"
    assert bool(report["warnings"]) == (method == "pocs")
    assert json.loads((directory / "status.json").read_text())["status"] == "complete"
    assert json.loads((directory / "denoising_qc.json").read_text())["acquired_support"]
    noise_qc = json.loads((directory / "noise_qc.json").read_text())
    assert noise_qc["input"]["n_voxels"] == 24 * 4 * 4
    assert noise_qc["input"]["reference_applicable_units"] == (method == "fft")
    assert noise_qc["denoised"]["reference_applicable_units"] is False
    assert noise_qc["denoised"]["histograms"]["magnitude"]["expected_unit_noise_counts"] is None
    assert json.loads((directory / "background_roi.json").read_text())["xyxy"] == [0, 0, 4, 4]
    assert {key: runner.file_hash(case[key]) for key in before} == before
    with pytest.raises(FileExistsError):
        runner.run(**case)


@pytest.mark.parametrize("field,value", [("noise_sha256", "wrong"), ("acquisition_sha256", "wrong")])
def test_reject_unmatched_or_unverified_noise_before_inference(case, monkeypatch, field, value):
    values = json.loads(case["verification_path"].read_text())
    values[field] = value
    runner.write_json(case["verification_path"], values)
    monkeypatch.setattr(runner, "infer", lambda *a, **k: pytest.fail("Must reject before inference"))
    with pytest.raises(ValueError):
        runner.run(**case)
    assert not case["output"].exists()


def test_inference_failure_is_recorded(case, monkeypatch):
    def failure(*a, **k):
        raise RuntimeError("CUDA unavailable")
    monkeypatch.setattr(runner, "infer", failure)
    with pytest.raises(RuntimeError, match="CUDA"):
        runner.run(**case)
    assert json.loads((case["output"] / "status.json").read_text())["status"] == "failed"
    assert not (case["output"] / "denoised.npy").exists()


def test_no_verification_or_confirmation_required(case, monkeypatch):
    case["verification_path"] = None
    monkeypatch.setattr(runner, "infer", fake_infer)
    runner.run(**case)
    report = json.loads((case["output"] / "report.json").read_text())
    assert report["noise_compatibility"] == {
        "readout_length": "matched", "sample_time_ns": "unavailable", "receiver_channel": "unavailable"}


@pytest.mark.parametrize("dwell,channels,valid", [(1000, [0], True), (2000, [0], False), (1000, [1], False)])
def test_npz_metadata_automatically_checks_compatibility(case, monkeypatch, dwell, channels, valid):
    with np.load(case["input_path"]) as bundle:
        kspace, mask = bundle["kspace"].copy(), bundle["measured_mask"].copy()
    np.savez(case["input_path"], kspace=kspace, measured_mask=mask, sample_time_ns=1000, receiver_channel=[0])
    with np.load(case["noise_path"]) as bundle:
        readouts = bundle["readouts"].copy()
    np.savez(case["noise_path"], readouts=readouts, sample_time_ns=dwell, receiver_channel=channels)
    case["verification_path"] = None
    monkeypatch.setattr(runner, "infer", fake_infer)
    if valid:
        runner.run(**case)
        report = json.loads((case["output"] / "report.json").read_text())
        assert report["noise_compatibility"]["sample_time_ns"] == "matched"
        assert report["noise_compatibility"]["receiver_channel"] == "matched"
    else:
        with pytest.raises(ValueError, match="mismatch"):
            runner.run(**case)


@pytest.mark.parametrize("size", ["small", "medium", "large"])
def test_each_model_size_uses_its_own_checkpoint_hash(case, monkeypatch, size):
    def worker(command, **kwargs):
        def argument(name):
            return command[command.index("--" + name) + 1]
        assert argument("model-sha256") == runner.MODEL_HASHES[size]
        data = np.load(argument("input"))
        np.savez(argument("output"), returned_original=data, denoised=data * .8,
            metadata_json=json.dumps({"model_sha256": runner.MODEL_HASHES[size], "source_commit": runner.SOURCE_COMMIT,
                "input_payload_sha256": runner.file_hash(argument("input")), "cutout": [64,64,16],
                "overlap": [16,16,8], "batch_size": 1, "g_factor": "unity", "scaling_factor": 1.0}))
    monkeypatch.setattr(subprocess, "run", worker)
    _, record = runner.infer(ImageVolume(data=np.ones((2,8,16), complex), units="SNR"),
                            source=case["source"], model=case["model"], model_size=size)
    assert record["model_size"] == size


@pytest.mark.parametrize("value,expected", [("0:16", tuple(range(16))), ("0,2,4", (0,2,4))])
def test_noise_index_selection(value, expected):
    assert runner.parse_noise_indices(value) == expected


def test_changed_source_during_inference_is_rejected(case, monkeypatch):
    def changed(image, **kwargs):
        pair, record = fake_infer(image)
        case["noise_path"].write_bytes(b"changed")
        return pair, record
    monkeypatch.setattr(runner, "infer", changed)
    with pytest.raises(ValueError, match="changed during processing"):
        runner.run(**case)
    assert json.loads((case["output"] / "status.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("pattern", ["partial_fourier", "alternating_lines", "missing_corners"])
def test_fft_accepts_undersampling_and_saves_qc(case, monkeypatch, pattern):
    with np.load(case["input_path"]) as bundle:
        data, mask = bundle["kspace"].copy(), bundle["measured_mask"].copy()
    if pattern == "partial_fourier":
        mask[15:] = False
    elif pattern == "alternating_lines":
        mask[:, 1::2] = False
    else:
        mask[0, 0] = mask[-1, -1] = False
    data[~mask] = 0
    np.savez(case["input_path"], kspace=data, measured_mask=mask)
    case["verification_path"] = None
    monkeypatch.setattr(runner, "infer", fake_infer)
    runner.run(**case)
    directory = case["output"]
    expected = centered_transform(data, inverse=True)
    np.testing.assert_allclose(np.load(directory / "reconstruction.npy"), expected, atol=1e-14)
    np.testing.assert_array_equal(np.load(directory / "measured_mask.npy"), mask)
    report = json.loads((directory / "report.json").read_text())
    assert report["method"] == "fft"
    assert report["reconstruction"]["reconstruction"]["sampling_treatment"] == "zero_filled"
    assert report["normalization"]["fully_sampled"] is False
    assert report["normalization"]["support_gain"] == pytest.approx(np.sqrt(mask.mean()))
    assert report["normalization"]["sigma_image"] == pytest.approx(
        report["normalization"]["sigma_readout"] * np.sqrt(mask.mean()))
    assert json.loads((directory / "status.json").read_text())["status"] == "complete"
    qc = json.loads((directory / "denoising_qc.json").read_text())
    assert qc["acquired_support"]
    noise_qc = json.loads((directory / "noise_qc.json").read_text())
    assert noise_qc["input"]["n_voxels"] == 24 * 4 * 4
    assert noise_qc["input"]["reference_applicable_units"] is True
    with np.load(directory / "profile_qc.npz") as profile:
        assert profile["relative_profile"].shape == (data.shape[-1],)
    model_input = np.load(directory / "input.npy")
    np.testing.assert_array_equal(np.load(directory / "denoised.npy"), model_input * np.float32(.8))


def test_import_keeps_gpu_and_gui_dependencies_optional():
    command = [__import__("sys").executable, "-B", "-c",
               "import snr_nd, sys; assert not any(x in sys.modules for x in ('torch','mrd','tkinter','PIL'))"]
    subprocess.run(command, check=True)


@pytest.mark.parametrize("corruption", [None, "input", "output", "model", "settings", "failure"])
def test_worker_boundary(case, monkeypatch, corruption):
    def worker(command, **kwargs):
        if corruption == "failure":
            raise subprocess.CalledProcessError(1, command)
        argument = lambda name: Path(command[command.index("--" + name) + 1])
        submitted = np.load(argument("input"))
        metadata = {"model_sha256": runner.MODEL_HASHES["large"], "source_commit": runner.SOURCE_COMMIT,
            "input_payload_sha256": runner.file_hash(argument("input")), "cutout": [64, 64, 16],
            "overlap": [16, 16, 8], "batch_size": 1, "g_factor": "unity", "scaling_factor": 1.0}
        if corruption == "model":
            metadata["model_sha256"] = "wrong"
        if corruption == "settings":
            metadata["batch_size"] = 2
        np.savez(argument("output"), returned_original=submitted + 1 if corruption == "input" else submitted,
                 denoised=submitted.real if corruption == "output" else submitted * .8,
                 metadata_json=json.dumps(metadata))
        assert kwargs["check"] is True
        assert kwargs["env"]["PYTHONPATH"] == str(case["source"].resolve() / "src")
    monkeypatch.setattr(subprocess, "run", worker)
    image = ImageVolume(data=np.ones((2, 8, 16), complex), units="SNR")
    if corruption:
        with pytest.raises((ValueError, subprocess.CalledProcessError)):
            runner.infer(image, source=case["source"], model=case["model"])
    else:
        pair, record = runner.infer(image, source=case["source"], model=case["model"])
        np.testing.assert_array_equal(pair.input_image.data, image.data.astype(np.complex64))
        assert record["worker_sha256"]


def test_npz_geometry_and_mask_are_explicit(tmp_path):
    path = tmp_path / "source.npz"
    data = np.zeros((2, 3, 16), complex)
    mask = np.ones((2, 3), bool)
    np.savez(path, kspace=data, measured_mask=mask, affine_xyz_to_world_mm=np.eye(4), world_frame="LPS")
    acquisition = runner.load_acquisition(path, "records")
    assert acquisition.measured_mask.all()  # Acquired zero-valued data stay acquired.
    assert acquisition.geometry.world_frame == "LPS"
    np.savez(path, kspace=data)
    with pytest.raises(KeyError):
        runner.load_acquisition(path, "records")


@pytest.mark.parametrize("roi", [
    {"slice_index": 24, "xyxy": [0, 0, 4, 4], "pool_volume": False},
    {"slice_index": 0, "xyxy": [0, 0, 400, 4], "pool_volume": True},
    {"slice_index": 0, "xyxy": [0, 0, 1, 1], "pool_volume": False},
    {"slice_index": 0, "xyxy": [0, 0, 4, 4], "pool_volume": "yes"},
])
def test_invalid_background_roi_rejected_before_model(case, monkeypatch, roi):
    runner.write_json(case["background_roi_path"], roi)
    monkeypatch.setattr(runner, "infer", lambda *a, **k: pytest.fail("Invalid ROI must precede model"))
    with pytest.raises((ValueError, TypeError)):
        runner.run(**case)
    assert not case["output"].exists()


def test_roi_only_changes_qc_not_normalization_or_denoising(case, monkeypatch):
    monkeypatch.setattr(runner, "infer", fake_infer)
    runner.run(**case)
    first_input = np.load(case["output"] / "input.npy")
    first_denoised = np.load(case["output"] / "denoised.npy")
    case["output"] = case["output"].with_name("second-result")
    runner.write_json(case["background_roi_path"], {"slice_index": 2, "xyxy": [4, 4, 8, 8], "pool_volume": False})
    runner.run(**case)
    np.testing.assert_array_equal(np.load(case["output"] / "input.npy"), first_input)
    np.testing.assert_array_equal(np.load(case["output"] / "denoised.npy"), first_denoised)
    qc = json.loads((case["output"] / "noise_qc.json").read_text())["input"]
    assert qc["n_voxels"] == 16
    expected = first_input[2, 4:8, 4:8]
    assert qc["real_sd"] == pytest.approx(expected.real.std(ddof=1))
    for name in ("real", "imaginary", "magnitude"):
        assert sum(qc["histograms"][name]["counts"]) == 16


def test_few_calibration_measurements_warn_but_are_allowed(case, monkeypatch):
    with np.load(case["noise_path"]) as noise:
        readouts = noise["readouts"][:10]
    np.savez(case["noise_path"], readouts=readouts)
    verification = json.loads(case["verification_path"].read_text())
    verification["noise_sha256"] = runner.file_hash(case["noise_path"])
    runner.write_json(case["verification_path"], verification)
    monkeypatch.setattr(runner, "infer", fake_infer)
    with pytest.warns(UserWarning, match="ideally use more than 10"):
        runner.run(**case)
    report = json.loads((case["output"] / "report.json").read_text())
    assert report["noise_measurement_count"] == 10
    assert any("more than 10" in message for message in report["warnings"])


def test_gpu_public_large_opt_in():
    """Run only with explicit server paths; synthetic smoke check, not scientific validation."""
    import os
    source, model = os.environ.get("SNR_ND_TEST_SOURCE"), os.environ.get("SNR_ND_TEST_MODEL")
    if not source or not model:
        pytest.skip("Set SNR_ND_TEST_SOURCE and SNR_ND_TEST_MODEL on a GPU server")
    rng = np.random.default_rng(44)
    data = (rng.normal(size=(16, 64, 64)) + 1j * rng.normal(size=(16, 64, 64))).astype(np.complex64)
    pair, record = runner.infer(ImageVolume(data=data, units="SNR"), source=Path(source), model=Path(model))
    np.testing.assert_array_equal(pair.input_image.data, data)
    assert np.isfinite(pair.output_image.data).all()
    assert not np.array_equal(pair.output_image.data, data)
    assert record["model_sha256"] == runner.MODEL_HASHES["large"]
