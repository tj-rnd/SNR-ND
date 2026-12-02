"""Synthetic SDK streams exercise MRD support and native metadata serialization."""
import json

import numpy as np
import pytest

mrd = pytest.importorskip("mrd")
from snr_nd import standalone as runner


def write_stream(path, *, duplicate=False, noise_dwell=None):
    header = mrd.Header()
    encoding = mrd.EncodingType()
    encoding.trajectory = mrd.Trajectory.CARTESIAN
    encoding.encoded_space.matrix_size = mrd.MatrixSizeType(x=32, y=4, z=3)
    encoding.recon_space.matrix_size = mrd.MatrixSizeType(x=32, y=4, z=3)
    header.encoding = [encoding]
    records = []
    if noise_dwell is not None:
        rng = np.random.default_rng(7)
        for _ in range(16):
            noise = mrd.Acquisition()
            noise.head.flags = mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT
            noise.head.center_sample = 16
            noise.head.sample_time_ns = noise_dwell
            noise.data = (rng.normal(size=(1,32)) + 1j*rng.normal(size=(1,32))).astype(np.complex64)
            records.append(noise)
    for z in range(3):
        for y in range(4):
            acquisition = mrd.Acquisition()
            acquisition.head.idx.kspace_encode_step_2 = z
            acquisition.head.idx.kspace_encode_step_1 = y
            acquisition.head.center_sample = 16
            acquisition.head.sample_time_ns = 1000
            acquisition.data = np.full((1, 32), 0 if (z, y) == (0, 0) else 1 + 2j, np.complex64)
            records.append(acquisition)
    if duplicate:
        records.append(records[-1])
    with mrd.BinaryMrdWriter(str(path)) as writer:
        writer.write_header(header)
        writer.write_data(mrd.StreamItem.Acquisition(a) for a in records)


def test_record_support_and_explicit_legacy_policy(tmp_path):
    path = tmp_path / "scan.mrd"
    write_stream(path)
    before = path.read_bytes()
    records = runner.load_acquisition(path, "records")
    inferred = runner.load_acquisition(path, "nonzero_lines")
    assert records.measured_mask.all()
    assert not inferred.measured_mask[0, 0]
    assert inferred.metadata["recorded_mask"].all()
    assert "inferred" in inferred.metadata["support_source"]
    runner.write_json(tmp_path / "header.json", records.metadata["mrd_header"])
    runner.write_json(tmp_path / "first.json", records.metadata["mrd_first_imaging_header"])
    assert json.loads((tmp_path / "header.json").read_text())["encoding"][0]["encoded_space"]["matrix_size"]["x"] == 32
    assert path.read_bytes() == before


def test_repeated_readouts_rejected(tmp_path):
    path = tmp_path / "scan.mrd"
    write_stream(path, duplicate=True)
    with pytest.raises(ValueError, match="Repeated"):
        runner.load_acquisition(path, "records")


@pytest.mark.parametrize("dwell", [1000, 2000])
def test_embedded_noise_checks_dwell_without_confirmation(tmp_path, monkeypatch, dwell):
    from snr_nd import ImageVolume, DenoisingPair
    path = tmp_path / "embedded.mrd"
    write_stream(path, noise_dwell=dwell)
    roi_path = tmp_path / "roi.json"
    runner.write_json(roi_path, {"slice_index":0,"xyxy":[0,0,4,4],"pool_volume":True})
    def infer(image, **kwargs):
        submitted = ImageVolume(data=image.data.astype(np.complex64), units=image.units)
        return DenoisingPair(input_image=submitted, output_image=submitted), {"test_double": True}
    monkeypatch.setattr(runner, "infer", infer)
    arguments = dict(input_path=path, background_roi_path=roi_path, source=tmp_path,
                     model=tmp_path, output=tmp_path/"result", method="fft", noise_indices=tuple(range(16)))
    if dwell != 1000:
        with pytest.raises(ValueError, match="mismatch"):
            runner.run(**arguments)
    else:
        runner.run(**arguments)
        report=json.loads((tmp_path/"result/report.json").read_text())
        assert report["noise_measurement_count"] == 16
        assert report["noise_compatibility"]["sample_time_ns"] == "matched"


def test_complete_mrd_runner_retains_native_headers(tmp_path, monkeypatch):
    from snr_nd import ImageVolume, DenoisingPair
    path, noise_path = tmp_path / "scan.mrd", tmp_path / "noise.npz"
    write_stream(path)
    rng = np.random.default_rng(21)
    np.savez(noise_path, readouts=rng.normal(size=(128, 32)) + 1j * rng.normal(size=(128, 32)))
    verification = tmp_path / "verified.json"
    runner.write_json(verification, {"acquisition_sha256": runner.file_hash(path),
        "noise_sha256": runner.file_hash(noise_path), "compatibility_checked": True,
        "calibration_evidence": "Synthetic matched receiver simulation"})
    def infer(image, **kwargs):
        submitted = ImageVolume(data=image.data.astype(np.complex64), units=image.units)
        return DenoisingPair(input_image=submitted, output_image=submitted), {"test_double": True}
    monkeypatch.setattr(runner, "infer", infer)
    output = tmp_path / "result"
    roi_path = tmp_path / "roi.json"
    runner.write_json(roi_path, {"slice_index": 0, "xyxy": [0, 0, 4, 4], "pool_volume": True})
    runner.run(input_path=path, noise_path=noise_path, verification_path=verification,
               background_roi_path=roi_path,
               source=tmp_path, model=tmp_path, output=output, method="fft")
    report = json.loads((output / "report.json").read_text())
    assert report["geometry"] is None
    assert "mrd_header.json" in report["output_sha256"]
    assert np.load(output / "recorded_mask.npy").all()
    assert json.loads((output / "status.json").read_text())["status"] == "complete"
