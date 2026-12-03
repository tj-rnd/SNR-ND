"""Invoke the actual MRD2 converter; imaging data and headers are immutable."""
import copy
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

mrd = pytest.importorskip('mrd')
from snr_nd.io.mrd import read_mrd
from snr_nd.io.noise import read_noise_mrd

REPO = Path(__file__).resolve().parents[2]
CONVERTER = REPO / 'Documentation/tools/embed_peripheral_calibration.py'
pytestmark = pytest.mark.skipif(
    not CONVERTER.is_file(), reason='Converter integration tests require the full repository Documentation/tools utility')
SHAPE = (12, 8, 64)


def semantic(value):
    """Independent exact comparison, including optional fields and array bytes."""
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Enum):
        return (type(value).__name__, value.value)
    if isinstance(value, dict):
        return {key: semantic(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [semantic(item) for item in value]
    if hasattr(value, '__dict__'):
        return semantic(vars(value))
    return value


def decode(path):
    with mrd.BinaryMrdReader(str(path)) as reader:
        header = reader.read_header()
        records = [item.value for item in reader.read_data()
                   if isinstance(item, mrd.StreamItem.Acquisition)]
    return header, records


def write_standard_stream(path, *, partial, counters):
    """Write native optional counters using the standard SDK, not private files."""
    rng = np.random.default_rng(128)
    encoding = mrd.EncodingType(trajectory=mrd.Trajectory.CARTESIAN)
    for space in (encoding.encoded_space, encoding.recon_space):
        space.matrix_size = mrd.MatrixSizeType(x=64, y=8, z=12)
        space.field_of_view_mm = mrd.FieldOfViewMm(x=128, y=80, z=60)
    header = mrd.Header(
        experimental_conditions=mrd.ExperimentalConditionsType(h1resonance_frequency_hz=2000000),
        encoding=[encoding],
        user_parameters=mrd.UserParametersType(user_parameter_string=[
            mrd.UserParameterStringType(name='fixture_original_metadata', value='unchanged')]))
    rows = [(0, 0, True) for _ in range(16)]
    rows += [(z, y, False) for z in range(8 if partial else 12) for y in range(8)]
    records = []
    for index, (z, y, noise) in enumerate(rows):
        acquisition = mrd.Acquisition()
        acquisition.head.center_sample = 32
        acquisition.head.sample_time_ns = 24007
        acquisition.head.channel_order = [7]
        acquisition.head.idx.kspace_encode_step_2 = z
        acquisition.head.idx.kspace_encode_step_1 = y
        acquisition.head.idx.user = [3] + [0] * 7
        acquisition.head.user_int = [index] + [0] * 7
        acquisition.head.user_float = [1.25] + [0] * 7
        acquisition.head.position = np.array([1, 2, 3], np.float32)
        acquisition.head.read_dir = np.array([1, 0, 0], np.float32)
        acquisition.head.phase_dir = np.array([0, 1, 0], np.float32)
        acquisition.head.slice_dir = np.array([0, 0, 1], np.float32)
        acquisition.head.acquisition_time_stamp_ns = 100000 + index
        if counters == 'present' or (counters == 'mixed' and index % 2):
            # Include noise counters in the maximum, even though those rows are replaced.
            acquisition.head.scan_counter = 5000 + index if noise else 1000 + index
        else:
            assert acquisition.head.scan_counter is None
        if noise:
            acquisition.head.flags = mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT
        acquisition.data = (rng.normal(size=(1, 64)) + 1j * rng.normal(size=(1, 64))).astype(np.complex64)
        if not noise and (z, y) == (0, 0):
            acquisition.data[:] = 0  # Acquired zero must remain in the measured mask.
        acquisition.trajectory = np.vstack([np.arange(64), np.full(64, index)]).astype(np.float32)
        records.append(acquisition)
    with mrd.BinaryMrdWriter(str(path)) as writer:
        writer.write_header(header)
        writer.write_data(mrd.StreamItem.Acquisition(a) for a in records)


@pytest.mark.parametrize('partial', [False, True], ids=['full', 'pf'])
@pytest.mark.parametrize('counters', ['absent', 'present', 'mixed'])
def test_real_converter_preserves_standard_sdk_imaging(tmp_path, partial, counters):
    original = tmp_path / 'original.mrd'
    derived = tmp_path / 'derived.mrd'
    write_standard_stream(original, partial=partial, counters=counters)
    original_bytes = original.read_bytes()
    original_header, original_records = decode(original)
    original_grid = read_mrd(original, support_policy='records')
    assert original_grid.measured_mask[0, 0]
    assert original_grid.measured_mask.sum() == (64 if partial else 96)
    environment = dict(os.environ, PYTHONPATH=str(REPO / 'Code/src'))
    result = subprocess.run([sys.executable, str(CONVERTER), '--input', str(original),
        '--output', str(derived), '--support-policy', 'records'],
        env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert original.read_bytes() == original_bytes
    derived_header, derived_records = decode(derived)
    is_noise = lambda a: bool(a.head.flags & mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT)
    original_images = [a for a in original_records if not is_noise(a)]
    derived_images = [a for a in derived_records if not is_noise(a)]
    proxies = [a for a in derived_records if is_noise(a)]
    assert len(derived_images) == len(original_images)
    for before, after in zip(original_images, derived_images, strict=True):
        assert semantic(after) == semantic(before)
    metadata = [p for p in derived_header.user_parameters.user_parameter_string
                if p.name == 'snr_nd_calibration_provenance']
    assert len(metadata) == 1
    provenance = json.loads(metadata[0].value)
    derived_header.user_parameters.user_parameter_string = [
        p for p in derived_header.user_parameters.user_parameter_string
        if p.name != 'snr_nd_calibration_provenance']
    assert semantic(derived_header) == semantic(original_header)
    assert provenance['calibration_source'] == 'peripheral_imaging_proxy'
    assert provenance['dedicated_rf_off'] is False
    assert provenance['imaging_records_modified'] is False
    assert provenance['removed_legacy_noise_records'] == 16
    assert provenance['source_mrd_sha256'] == hashlib.sha256(original_bytes).hexdigest()
    coords = provenance['selection']['calibration_coordinates_zy']
    assert len(proxies) == len(coords) >= 2
    by_coordinate = {(a.head.idx.kspace_encode_step_2, a.head.idx.kspace_encode_step_1): a
                     for a in original_images}
    maximum = max((a.head.scan_counter for a in original_records
                   if a.head.scan_counter is not None), default=0)
    for index, (coordinate, proxy) in enumerate(zip(coords, proxies, strict=True)):
        template = copy.deepcopy(by_coordinate[tuple(coordinate)])
        assert proxy.head.scan_counter == maximum + index + 1
        template.head.scan_counter = proxy.head.scan_counter
        template.head.flags = mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT
        assert semantic(proxy) == semantic(template)
    derived_grid = read_mrd(derived, support_policy='records')
    np.testing.assert_array_equal(derived_grid.data, original_grid.data)
    np.testing.assert_array_equal(derived_grid.measured_mask, original_grid.measured_mask)
    noise = read_noise_mrd(derived)
    assert noise.metadata['source_kind'] == 'peripheral_imaging_proxy'
    assert 'not dedicated RF-off' in noise.metadata['measurement_role']
    expected = np.stack([by_coordinate[tuple(c)].data[0] for c in coords])
    np.testing.assert_array_equal(noise.readouts, expected)
    assert provenance['proxy_readouts_sha256'] == hashlib.sha256(expected.tobytes()).hexdigest()
    report = json.loads(derived.with_suffix('.provenance.json').read_text())
    assert all(report[key] for key in ['source_unchanged', 'imaging_data_exact',
                                     'sampling_mask_exact', 'noise_readouts_exact'])
