"""Decode MRD2 streams or one MRD1/ISMRMRD HDF5 group into SDK records."""
from contextlib import contextmanager
from pathlib import Path
import numpy as np


def dwell_times_match(first_ns, second_ns, first_us=None, second_us=None):
    """Compare native MRD1 dwell before ns rounding, also across MRD1/MRD2."""
    if first_ns != second_ns:
        return False
    if first_us is None and second_us is None:
        return True
    if first_ns is None or second_ns is None:
        return False
    # Compare MRD2 ns in the native float32-us representation when only one
    # source is MRD1. Neighboring native values must not collapse after rounding.
    first_us = float(np.float32(first_ns / 1000)) if first_us is None else first_us
    second_us = float(np.float32(second_ns / 1000)) if second_us is None else second_us
    return first_us == second_us


HDF5_SIGNATURE = b'\x89HDF\r\n\x1a\n'


def mrd_format(path: Path) -> str | None:
    """Identify MRD2 binary or an HDF5 container; schema is validated on opening."""
    path = Path(path)
    with path.open('rb') as stream:
        head = stream.read(8)
        if head[:5] == b'yardl':
            return 'MRD2'
        offset = 0
        while offset + 8 <= path.stat().st_size:
            stream.seek(offset)
            if stream.read(8) == HDF5_SIGNATURE:
                return 'MRD1'
            offset = 512 if offset == 0 else offset * 2
    return None


def mrd1_datasets(path: Path) -> list[str]:
    """List acquisition-bearing ISMRMRD groups, read-only; never merge them."""
    import ismrmrd
    with ismrmrd.File(str(path), mode='r') as source:
        names = sorted([str(p).strip('/') for p in source.find_data()
                 if source[p].has_acquisitions() and source[p].has_header()])
    if not names:
        raise ValueError('HDF5 input contains no ISMRMRD acquisition group with an XML header')
    return names


def _acquisition(record, tick_ns=None):
    """Reuse upstream field mapping, correcting channel IDs, user counters and dwell."""
    from mrd.tools.ismrmrd_to_mrd import convert_acquisition
    head = record.getHead()
    mapped = convert_acquisition(record)
    channels = [i for i in range(1024) if int(head.channel_mask[i // 64]) & (1 << (i % 64))]
    if channels and len(channels) != head.active_channels:
        raise ValueError('MRD1 channel mask disagrees with active channel count')
    mapped.head.channel_order = channels or list(range(head.active_channels))
    mapped.head.idx.user = list(head.idx.user)
    dwell = float(head.sample_time_us) * 1000
    if not np.isfinite(dwell) or dwell <= 0:
        raise ValueError('MRD1 dwell time must be finite and positive')
    # MRD1 stores float32 microseconds; preserve its value, rounded to MRD2 ns.
    mapped.head.sample_time_ns = round(dwell)
    mapped.head._mrd1_sample_time_us = float(head.sample_time_us)
    mapped.trajectory = record.traj.T.copy() if record.traj.size else None
    # Native clock ticks are vendor dependent. Do not invent physical timestamps.
    mapped.head.acquisition_time_stamp_ns = int(head.acquisition_time_stamp)*tick_ns if tick_ns else None
    mapped.head.physiology_time_stamp_ns = [int(t)*tick_ns for t in head.physiology_time_stamp] if tick_ns else []
    return mapped


class _Mrd1Reader:
    def __init__(self, group, metadata):
        self.group, self.metadata = group, metadata
        params=group.header.userParameters
        ticks=[p.value for p in params.userParameterLong if p.name=='REDEEM_MRD1_timestamp_tick_ns'] if params else []
        if len(ticks)>1 or ticks and (not isinstance(ticks[0],int) or ticks[0]<=0):
            raise ValueError('Invalid MRD1 timestamp-unit declaration')
        self.tick_ns=ticks[0] if ticks else None
        if self.tick_ns:metadata['timestamp_policy']='Nanosecond tick multiplier explicitly declared in XML: '+str(self.tick_ns)
        exact=[p.value for p in params.userParameterString if p.name=='REDEEM_MRD2_exact_timestamps'] if params else []
        self.exact=None
        if exact:
            if exact!=['redeem_provenance/timestamps_ns'] or not self.tick_ns:
                raise ValueError('Invalid exact MRD2 timestamp declaration')
            self.exact=group._contents[exact[0]]
            if self.exact.shape!=(len(group.acquisitions),4) or self.exact.dtype!=np.uint64:
                raise ValueError('Exact MRD2 timestamp array does not match acquisition records')
            metadata['timestamp_policy']='Standard clock rounded; exact MRD2 ns restored from auxiliary provenance array'

    def read_header(self):
        from mrd.tools.ismrmrd_to_mrd import convert_header
        return convert_header(self.group.header)

    def read_data(self):
        import mrd
        for index,record in enumerate(self.group.acquisitions):
            if 'mrd1_first_acquisition_header' not in self.metadata:
                self.metadata['mrd1_first_acquisition_header'] = record.getHead()
            mapped=_acquisition(record,self.tick_ns)
            if self.exact is not None:
                times=[int(t) for t in self.exact[index]]
                native=[record.acquisition_time_stamp,*record.physiology_time_stamp]
                if native!=[(t+self.tick_ns//2)//self.tick_ns for t in times]:
                    raise ValueError('MRD1 standard clock fields disagree with exact timestamp provenance')
                mapped.head.acquisition_time_stamp_ns=times[0]
                mapped.head.physiology_time_stamp_ns=times[1:]
            yield mrd.StreamItem.Acquisition(mapped)


@contextmanager
def open_mrd_source(path: Path, *, dataset: str | None = None):
    """Yield (reader, provenance) without rewriting input or guessing dataset choice."""
    kind = mrd_format(path)
    if kind == 'MRD2':
        if dataset is not None:
            raise ValueError('Dataset selection applies only to MRD1 HDF5')
        import mrd
        with mrd.BinaryMrdReader(str(path), skip_completed_check=True) as reader:
            yield reader, {'source_format': 'MRD2'}
    elif kind == 'MRD1':
        import ismrmrd
        names = mrd1_datasets(path)
        if dataset is None:
            if len(names) != 1:
                raise ValueError('Select an MRD1 dataset: ' + ', '.join(names))
            dataset = names[0]
        dataset = dataset.strip('/')
        if dataset not in names:
            raise ValueError('Unknown MRD1 acquisition dataset: ' + dataset)
        with ismrmrd.File(str(path), mode='r') as source:
            group = source[dataset]
            xml = group._contents['xml'][0]
            metadata = {'source_format': 'MRD1', 'source_dataset': dataset,
                        'source_array': dataset,
                        'mrd1_header_xml': xml.decode('utf-8') if isinstance(xml, bytes) else str(xml),
                        'timestamp_policy': 'Native MRD1 clock ticks retained in source; physical units not inferred',
                        'dwell_conversion': 'float32 microseconds rounded to nearest integer nanosecond'}
            yield _Mrd1Reader(group, metadata), metadata
    else:
        raise ValueError('Expected MRD2 binary or MRD1 ISMRMRD HDF5 input')
