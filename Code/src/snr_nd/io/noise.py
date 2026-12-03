"""Read noise calibration records and check encoded acquisition compatibility."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..contracts import NoiseMeasurements
from .mrd_source import open_mrd_source, dwell_times_match


def read_noise_mrd(path: Path, *, indices: tuple[int, ...] | None = None,
                   imaging_header=None, dataset: str | None = None) -> NoiseMeasurements:
    """Read selected noise-flagged records, checking dwell/channel/preprocessing.

    Indices are zero-based among noise records; None selects all. A supplied
    imaging_header enables checking a separate noise stream against the target.
    Noise-only streams can otherwise be read with internal-consistency checks.
    """
    import mrd

    path = Path(path)
    before = path.stat()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    rows, heads, imaging = [], [], imaging_header
    with open_mrd_source(path, dataset=dataset) as (reader, format_metadata):
        header = reader.read_header()
        if header is None or len(header.encoding) != 1:
            raise ValueError('Noise reader requires one MRD encoding')
        for item in reader.read_data():
            if not isinstance(item, mrd.StreamItem.Acquisition):
                continue
            a = item.value
            if a.head.flags & mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT:
                rows.append(a.data.copy())
                heads.append(a.head)
            elif imaging is None:
                imaging = a.head
    if not rows:
        raise ValueError('Expected noise calibration records in the MRD')
    selected = tuple(range(len(rows))) if indices is None else indices
    if (not isinstance(selected, tuple) or not selected or
            any(type(i) is not int or not 0 <= i < len(rows) for i in selected) or
            len(set(selected)) != len(selected)):
        raise ValueError('Noise indices must be unique zero-based record indices')
    nx = int(header.encoding[0].encoded_space.matrix_size.x)
    reference = imaging if imaging is not None else heads[selected[0]]
    for i in selected:
        head = heads[i]
        if rows[i].shape != (1, nx) or not np.isfinite(rows[i]).all():
            raise ValueError('Noise must be finite single-channel compatible readouts')
        if (not dwell_times_match(head.sample_time_ns, reference.sample_time_ns,
                getattr(head, '_mrd1_sample_time_us', None), getattr(reference, '_mrd1_sample_time_us', None)) or
                head.sample_time_ns is None or head.sample_time_ns <= 0 or
                tuple(head.channel_order) != tuple(reference.channel_order) or
                head.center_sample != nx // 2 or
                (head.discard_pre or 0) or (head.discard_post or 0) or
                (head.encoding_space_ref or 0)):
            raise ValueError('Noise/imaging dwell, channel, centre or preprocessing mismatch')
        unsupported = (mrd.AcquisitionFlags.IS_REVERSE | mrd.AcquisitionFlags.IS_NAVIGATION_DATA |
                       mrd.AcquisitionFlags.IS_PHASECORR_DATA)
        if head.flags & unsupported:
            raise ValueError('Noise readout has unsupported reversal/navigation/phase-correction flags')
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Noise source changed during reading')
    proxy_metadata = {}
    user = header.user_parameters
    markers = [p.value for p in (user.user_parameter_string or [])
               if p.name == 'snr_nd_calibration_provenance'] if user is not None else []
    if markers:
        if len(markers) != 1:
            raise ValueError('Ambiguous embedded calibration provenance')
        try:
            provenance = json.loads(markers[0])
        except (TypeError, ValueError):
            raise ValueError('Invalid embedded calibration provenance') from None
        if (not isinstance(provenance, dict) or
                provenance.get('calibration_source') != 'peripheral_imaging_proxy' or
                provenance.get('dedicated_rf_off') is not False):
            raise ValueError('Invalid peripheral calibration provenance')
        all_rows = np.stack([r[0] for r in rows])
        if hashlib.sha256(all_rows.tobytes()).hexdigest() != provenance.get('proxy_readouts_sha256'):
            raise ValueError('Embedded proxy readouts differ from their provenance checksum')
        selection = provenance.get('selection', {})
        if not isinstance(selection, dict):
            raise ValueError('Invalid peripheral calibration selection provenance')
        bindings = {}
        for key in ('source_array_sha256', 'source_mask_sha256'):
            if key in selection:
                value = selection[key]
                if (not isinstance(value, str) or len(value) != 64 or
                        any(c not in '0123456789abcdef' for c in value)):
                    raise ValueError('Invalid peripheral calibration source binding')
                bindings[key] = value
        proxy_metadata = {**bindings, 'origin':'peripheral_proxy',
            'source_kind':'peripheral_imaging_proxy', 'compatibility_checked':True,
            'measurement_role':'Copies of peripheral imaging lines; not dedicated RF-off measurements',
            'warning':'Peripheral imaging proxy: signal or artifacts may bias calibration; these are not dedicated RF-off measurements.',
            'calibration_provenance':provenance}
    return NoiseMeasurements(readouts=np.stack([rows[i][0] for i in selected]), source_id=digest,
        metadata={**proxy_metadata,
                  **{k:v for k,v in format_metadata.items() if k in ('source_format','source_dataset')},
                  'origin': proxy_metadata.get('origin', 'noise_calibration_measurements'), 'source_sha256': digest,
                  'matched_acquisition_sha256': digest,
                  'matched_acquisition_dataset': format_metadata.get('source_dataset'),
                  'native_sample_time_us': getattr(heads[selected[0]], '_mrd1_sample_time_us', None),
                  'selected_noise_indices_zero_based': selected,
                  'excluded_noise_indices_zero_based': tuple(i for i in range(len(rows)) if i not in selected),
                  'total_noise_records': len(rows), 'sample_time_ns': heads[selected[0]].sample_time_ns,
                  'receiver_channel': tuple(heads[selected[0]].channel_order),
                  'record_checks': 'finite, length, dwell, channel, center, flags and cropping',
                  'receiver_gain_check': 'not encoded'})
