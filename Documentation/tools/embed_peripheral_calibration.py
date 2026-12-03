"""Make an MRD2 self-contained with explicitly identified imaging noise proxies.

Imaging records are preserved; old noise-flagged records are replaced, not mixed.
Calibration flags identify processing role, not an RF-off acquisition state.
"""
import argparse
import copy
from enum import Enum
import hashlib
import json
from pathlib import Path
import mrd
import numpy as np
from snr_nd.standalone import load_acquisition, file_hash, write_json
from snr_nd.io.noise import read_noise_mrd
from snr_nd.normalization.core import peripheral_noise


def canonical(value):
    def convert(item):
        if isinstance(item, np.ndarray): return item.tolist()
        if isinstance(item, np.generic): return item.item()
        if isinstance(item, Enum): return item.value
        return vars(item)
    return json.dumps(value, default=convert, sort_keys=True, separators=(',', ':')).encode()


def imaging_audit(path):
    digest = hashlib.sha256()
    count = noise_count = 0
    with path.open('rb') as stream:
        reader = mrd.BinaryMrdReader(stream)
        header = reader.read_header()
        for item in reader.read_data():
            if not isinstance(item, mrd.StreamItem.Acquisition):
                continue
            a = item.value
            if mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT in a.head.flags:
                noise_count += 1
                continue
            digest.update(canonical(vars(a.head)))
            for value in (a.data, a.phase, a.trajectory):
                if value is not None:
                    array = np.asarray(value)
                    digest.update(str((array.dtype.str, array.shape)).encode())
                    digest.update(array.tobytes())
                else:
                    digest.update(b'None')
            count += 1
    return {'imaging_records':count, 'noise_records':noise_count,
            'imaging_record_semantic_sha256':digest.hexdigest(),
            'encoding_sha256':hashlib.sha256(canonical(header.encoding)).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--selection', type=Path,
                        help='Optional exact historical selection NPZ (calibration_zy or calibration)')
    parser.add_argument('--support-policy', choices=['records','nonzero_lines'], required=True)
    args = parser.parse_args()
    if args.output.exists() or args.input.resolve() == args.output.resolve():
        raise FileExistsError('Use a new derived MRD output; originals are immutable')
    source_hash = file_hash(args.input)
    acquired = load_acquisition(args.input, args.support_policy)
    proxy = peripheral_noise(acquired)
    coords = np.asarray(proxy.metadata['calibration_coordinates_zy'], dtype=np.int64)
    if args.selection:
        with np.load(args.selection, allow_pickle=False) as selection:
            expected = selection['calibration_zy'] if 'calibration_zy' in selection else selection['calibration']
        if not np.array_equal(coords, expected):
            raise ValueError('Selected lines differ from the historical calibration coordinates')
    before = imaging_audit(args.input)
    wanted = {tuple(x):i for i,x in enumerate(coords.tolist())}
    templates = {}
    maximum_counter = 0
    with args.input.open('rb') as stream:
        reader = mrd.BinaryMrdReader(stream)
        header = reader.read_header()
        for item in reader.read_data():
            if isinstance(item, mrd.StreamItem.Acquisition):
                a = item.value
                # MRD2 permits a missing counter. Only new proxy records need
                # assigned counters; original headers, including None, stay exact.
                if a.head.scan_counter is not None:
                    maximum_counter = max(maximum_counter, a.head.scan_counter)
                if mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT not in a.head.flags:
                    key = (a.head.idx.kspace_encode_step_2, a.head.idx.kspace_encode_step_1)
                    if key in wanted:
                        templates[key] = copy.deepcopy(a)
    if len(templates) != len(wanted):
        raise ValueError('A selected proxy line has no acquired imaging record')
    provenance = {'schema_version':1, 'source_mrd_sha256':source_hash,
        'calibration_source':'peripheral_imaging_proxy', 'dedicated_rf_off':False,
        'interpretation':'Calibration records are exact copies of acquired peripheral imaging lines; signal contamination remains possible.',
        'selection':dict(proxy.metadata), 'removed_legacy_noise_records':before['noise_records'],
        'proxy_readouts_sha256':hashlib.sha256(proxy.readouts.tobytes()).hexdigest(),
        'imaging_records_modified':False, 'preprocessing':'none',
        'converter_sha256':file_hash(Path(__file__))}
    header.user_parameters = header.user_parameters or mrd.UserParametersType()
    strings = list(header.user_parameters.user_parameter_string or [])
    if any(p.name == 'snr_nd_calibration_provenance' for p in strings):
        raise ValueError('Input already contains derived calibration provenance')
    strings.append(mrd.UserParameterStringType(name='snr_nd_calibration_provenance',
                                              value=json.dumps(provenance, separators=(',', ':'))))
    header.user_parameters.user_parameter_string = strings
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def records():
        with args.input.open('rb') as stream:
            reader = mrd.BinaryMrdReader(stream)
            reader.read_header()
            for item in reader.read_data():
                if (isinstance(item, mrd.StreamItem.Acquisition) and
                    mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT in item.value.head.flags):
                    continue
                yield item
        for index, key in enumerate(coords.tolist()):
            a = templates[tuple(key)]
            assert np.array_equal(a.data[0], proxy.readouts[index])
            a.head.flags = mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT
            a.head.scan_counter = maximum_counter+1+index
            yield mrd.StreamItem.Acquisition(a)
    with args.output.open('wb') as stream:
        writer = mrd.BinaryMrdWriter(stream)
        writer.write_header(header)
        writer.write_data(records())
        writer.close()
    after = imaging_audit(args.output)
    if (before['imaging_record_semantic_sha256'] != after['imaging_record_semantic_sha256'] or
        before['encoding_sha256'] != after['encoding_sha256'] or
        before['imaging_records'] != after['imaging_records'] or
        after['noise_records'] != len(coords)):
        raise AssertionError('Imaging/geometry preservation check failed')
    decoded = load_acquisition(args.output, args.support_policy)
    # Verify the derived payload without opting the standard runner into proxies.
    extracted = read_noise_mrd(args.output)
    assert np.array_equal(extracted.readouts, proxy.readouts)
    assert np.array_equal(decoded.data, acquired.data)
    assert np.array_equal(decoded.measured_mask, acquired.measured_mask)
    assert file_hash(args.input) == source_hash
    write_json(args.output.with_suffix('.provenance.json'), {**provenance,
        'derived_mrd_sha256':file_hash(args.output), 'before':before, 'after':after,
        'imaging_data_exact':True, 'sampling_mask_exact':True, 'noise_readouts_exact':True,
        'source_unchanged':True})
    print(json.dumps({'output':str(args.output), 'calibration_count':len(coords),
                      'source_unchanged':True,'imaging_data_exact':True}))


if __name__ == '__main__':
    main()
