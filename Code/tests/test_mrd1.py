"""Standard SDK-written MRD1 fixtures; no dataset or model binaries are shipped."""
import hashlib
import json
import numpy as np
import pytest

mrd = pytest.importorskip('mrd')
ismrmrd = pytest.importorskip('ismrmrd')
h5py = pytest.importorskip('h5py')

from snr_nd import DenoisingPair, ImageVolume, calibrate_noise, reconstruct_fft, reconstruct_pocs, reconstruct_snr_fft, reconstruct_snr_pocs
from snr_nd import standalone as runner
from snr_nd.io.mrd import read_mrd
from snr_nd.io.noise import read_noise_mrd
from snr_nd.io.mrd_source import open_mrd_source

SHAPE = (12, 8, 64)
XML = '''<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">
<experimentalConditions><H1resonanceFrequency_Hz>0</H1resonanceFrequency_Hz></experimentalConditions>
<encoding><encodedSpace><matrixSize><x>64</x><y>8</y><z>12</z></matrixSize>
<fieldOfView_mm><x>64</x><y>8</y><z>12</z></fieldOfView_mm></encodedSpace>
<reconSpace><matrixSize><x>64</x><y>8</y><z>12</z></matrixSize>
<fieldOfView_mm><x>64</x><y>8</y><z>12</z></fieldOfView_mm></reconSpace>
<encodingLimits/><trajectory>cartesian</trajectory></encoding></ismrmrdHeader>'''


def write_pair(root, *, partial=False, noise_only=False):
    """Independently write identical complex samples through the two standard SDKs."""
    rng = np.random.default_rng(128)
    rows = [(0, 0, True) for _ in range(16)]
    if not noise_only:
        rows += [(z, y, False) for z in range(8 if partial else 12) for y in range(8)]
    path1, path2 = root / 'native.h5', root / 'stream.bin'
    header = mrd.Header(experimental_conditions=mrd.ExperimentalConditionsType(h1resonance_frequency_hz=0))
    encoding = mrd.EncodingType()
    encoding.encoded_space.matrix_size = mrd.MatrixSizeType(x=64,y=8,z=12)
    encoding.recon_space.matrix_size = mrd.MatrixSizeType(x=64,y=8,z=12)
    encoding.encoded_space.field_of_view_mm = mrd.FieldOfViewMm(x=64,y=8,z=12)
    encoding.recon_space.field_of_view_mm = mrd.FieldOfViewMm(x=64,y=8,z=12)
    header.encoding = [encoding]
    binary_records = []
    with ismrmrd.Dataset(str(path1), 'dataset', create_if_needed=True) as writer:
        writer.write_xml_header(XML)
        for z,y,noise in rows:
            data = (rng.normal(size=(1,64)) + 1j*rng.normal(size=(1,64))).astype(np.complex64)
            if not noise and (z,y)==(0,0):
                data[:] = 0  # Explicit acquired zero, distinct from absent PF records.
            trajectory = np.vstack([np.arange(64),np.zeros(64)]).astype(np.float32)
            a = ismrmrd.Acquisition()
            a.resize(64,1,2)
            head = a.getHead()
            head.center_sample=32;head.sample_time_us=np.float32(24.007)
            head.channel_mask[0]=1<<7;head.available_channels=8
            head.idx.kspace_encode_step_2=z;head.idx.kspace_encode_step_1=y;head.idx.user[0]=3
            head.user_int[0]=17;head.user_float[0]=1.25
            head.position[:]=(1,2,3);head.read_dir[:]=(1,0,0);head.phase_dir[:]=(0,1,0);head.slice_dir[:]=(0,0,1)
            head.acquisition_time_stamp=100;head.physiology_time_stamp[:]=(11,12,13)
            a.setHead(head)
            if noise:a.setFlag(ismrmrd.ACQ_IS_NOISE_MEASUREMENT)
            a.data[:]=data;a.traj[:]=trajectory.T
            writer.append_acquisition(a)
            b=mrd.Acquisition();b.data=data.copy();b.trajectory=trajectory.copy()
            b.head.center_sample=32;b.head.sample_time_ns=24007;b.head.channel_order=[7]
            b.head.idx.kspace_encode_step_2=z;b.head.idx.kspace_encode_step_1=y;b.head.idx.user=[3]+[0]*7
            b.head.user_int=[17]+[0]*7;b.head.user_float=[1.25]+[0]*7
            b.head.position=np.array([1,2,3],np.float32);b.head.read_dir=np.array([1,0,0],np.float32)
            b.head.phase_dir=np.array([0,1,0],np.float32);b.head.slice_dir=np.array([0,0,1],np.float32)
            if noise:b.head.flags=mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT
            binary_records.append(b)
    with mrd.BinaryMrdWriter(str(path2)) as writer:
        writer.write_header(header)
        writer.write_data(mrd.StreamItem.Acquisition(a) for a in binary_records)
    return path1,path2,binary_records


@pytest.mark.parametrize('partial',[False,True])
def test_native_mrd1_mrd2_full_pf_equivalence(tmp_path,partial):
    one,two,records=write_pair(tmp_path,partial=partial)
    if partial:
        one=one.rename(one.with_suffix('.mrd'))  # The extension does not choose the decoder.
    before={p:runner.file_hash(p) for p in (one,two)}
    a,b=runner.load_acquisition(one,'records'),runner.load_acquisition(two,'records')
    np.testing.assert_array_equal(a.data,b.data)
    np.testing.assert_array_equal(a.measured_mask,b.measured_mask)
    assert a.measured_mask[0,0] and a.measured_mask.sum()==(64 if partial else 96)
    assert a.metadata['source_dataset']=='dataset' and a.metadata['source_format']=='MRD1'
    assert b.metadata['source_format']=='MRD2'
    with open_mrd_source(one) as (reader,_):
        reader.read_header();mapped=next(reader.read_data()).value
        np.testing.assert_array_equal(mapped.trajectory,records[0].trajectory)
        assert mapped.head.idx.user==[3]+[0]*7 and mapped.head.channel_order==[7]
    na=runner.load_noise(one,{},a);nb=runner.load_noise(two,{},b)
    np.testing.assert_array_equal(na.readouts,nb.readouts)
    assert na.readouts.shape==(16,64)
    assert na.metadata['compatibility_checks']['sample_time_ns']=='matched'
    ca,cb=calibrate_noise(na),calibrate_noise(nb)
    np.testing.assert_array_equal(ca.fitted_power,cb.fitted_power)
    np.testing.assert_array_equal(reconstruct_fft(a).non_denoised.data,reconstruct_fft(b).non_denoised.data)
    np.testing.assert_array_equal(reconstruct_snr_fft(a,ca).non_denoised.data,reconstruct_snr_fft(b,cb).non_denoised.data)
    if partial:
        np.testing.assert_array_equal(reconstruct_pocs(a).non_denoised.data,reconstruct_pocs(b).non_denoised.data)
        np.testing.assert_array_equal(reconstruct_snr_pocs(a,ca).non_denoised.data,reconstruct_snr_pocs(b,cb).non_denoised.data)
    assert {p:runner.file_hash(p) for p in before}==before


def multi_group(path):
    with h5py.File(path,'r+') as source:source.copy('dataset','second')


def test_group_selection_binds_imaging_and_embedded_noise(tmp_path):
    one,_,_=write_pair(tmp_path);multi_group(one)
    with pytest.raises(ValueError,match='Select.*dataset'):runner.load_acquisition(one,'records')
    with pytest.raises(ValueError,match='Unknown'):runner.load_acquisition(one,'records',dataset='absent')
    acquisition=runner.load_acquisition(one,'records',dataset='/second/')
    noise=runner.load_noise(one,{},acquisition)
    assert noise.metadata['source_dataset']=='second'
    assert noise.metadata['matched_acquisition_dataset']=='second'
    with pytest.raises(ValueError,match='different acquisition dataset'):
        runner.load_noise(one,{},acquisition,dataset='dataset')
    wrong=read_noise_mrd(one,dataset='dataset')
    with pytest.raises(ValueError,match='different acquisition dataset'):
        reconstruct_snr_fft(acquisition,calibrate_noise(wrong))
    with pytest.raises(ValueError,match='different acquisition dataset'):
        runner.load_noise(one,{'acquisition_dataset':'dataset'},acquisition)


def test_separate_noise_stream_requires_its_own_unambiguous_group(tmp_path):
    one,_,_=write_pair(tmp_path);acquisition=runner.load_acquisition(one,'records')
    separate=tmp_path/'separate';separate.mkdir()
    noise_file,_,_=write_pair(separate,noise_only=True);multi_group(noise_file)
    with pytest.raises(ValueError,match='Select.*dataset'):runner.load_noise(noise_file,{},acquisition)
    noise=runner.load_noise(noise_file,{},acquisition,dataset='second')
    assert noise.metadata['source_dataset']=='second' and noise.metadata['matched_acquisition_dataset']=='dataset'
    reconstruct_snr_fft(acquisition,calibrate_noise(noise))


@pytest.mark.parametrize('change',['noise_dwell','imaging_dwell','channel','channel_mask','navigator','counter'])
def test_native_headers_are_checked_before_rounding(tmp_path,change):
    one,_,_=write_pair(tmp_path)
    with h5py.File(one,'r+') as source:
        data=source['dataset/data'];index=17 if change in ('imaging_dwell','navigator','counter') else 0
        row=data[index]
        if 'dwell' in change:
            old=row['head']['sample_time_us'];new=np.nextafter(old,np.float32(np.inf))
            assert round(float(old)*1000)==round(float(new)*1000)
            row['head']['sample_time_us']=new
        elif change=='channel':row['head']['channel_mask'][0]=1<<9
        elif change=='channel_mask':row['head']['channel_mask'][0]=(1<<7)|(1<<9)
        elif change=='navigator':row['head']['flags']=int(mrd.AcquisitionFlags.IS_NAVIGATION_DATA)
        else:row['head']['idx']['user'][0]=4
        data[index]=row
    with pytest.raises(ValueError):
        acquisition=runner.load_acquisition(one,'records')
        runner.load_noise(one,{},acquisition)


def test_cross_format_dwell_checks_use_native_precision(tmp_path):
    one,two,_=write_pair(tmp_path);target=runner.load_acquisition(two,'records')
    runner.load_noise(one,{},target)  # Same physical dwell, different header encodings.
    with h5py.File(one,'r+') as source:
        data=source['dataset/data'];row=data[0]
        row['head']['sample_time_us']=np.nextafter(row['head']['sample_time_us'],np.float32(np.inf));data[0]=row
    with pytest.raises(ValueError,match='mismatch'):runner.load_noise(one,{},target)


def test_generic_clocks_and_native_header_serialization(tmp_path):
    one,_,_=write_pair(tmp_path);k=read_mrd(one)
    assert k.metadata['mrd_first_imaging_header'].acquisition_time_stamp_ns is None
    assert k.metadata['mrd_first_imaging_header'].physiology_time_stamp_ns==[]
    assert k.metadata['mrd1_first_acquisition_header'].acquisition_time_stamp==100
    runner.write_json(tmp_path/'native.json',k.metadata['mrd1_first_acquisition_header'])
    assert json.loads((tmp_path/'native.json').read_text())['physiology_time_stamp']==[11,12,13]


def test_optional_exact_timestamp_extension_is_validated(tmp_path):
    one,_,records=write_pair(tmp_path)
    params='''<userParameters><userParameterLong><name>REDEEM_MRD1_timestamp_tick_ns</name><value>1000000</value></userParameterLong>
<userParameterString><name>REDEEM_MRD2_exact_timestamps</name><value>redeem_provenance/timestamps_ns</value></userParameterString></userParameters>'''
    with ismrmrd.Dataset(str(one),'dataset',create_if_needed=False,mode='r+') as writer:
        writer.write_xml_header(XML.replace('</ismrmrdHeader>',params+'</ismrmrdHeader>'))
    times=np.array([100000123,11000321,12000111,13000222],dtype=np.uint64)
    with h5py.File(one,'r+') as source:
        source['dataset'].create_dataset('redeem_provenance/timestamps_ns',data=np.tile(times,(len(records),1)))
    with open_mrd_source(one) as (reader,_):
        reader.read_header();first=next(reader.read_data()).value
        assert first.head.acquisition_time_stamp_ns==int(times[0])
        assert first.head.physiology_time_stamp_ns==[int(t) for t in times[1:]]
    with h5py.File(one,'r+') as source:
        data=source['dataset/data'];row=data[0];row['head']['acquisition_time_stamp']+=1;data[0]=row
    with pytest.raises(ValueError,match='disagree'):read_mrd(one)


@pytest.mark.parametrize('partial',[False,True])
def test_mrd1_standalone_outputs_without_registry_or_gpu(tmp_path,monkeypatch,partial):
    one,_,_=write_pair(tmp_path,partial=partial);multi_group(one)
    roi=tmp_path/'roi.json';runner.write_json(roi,{'slice_index':0,'xyxy':[0,0,4,4],'pool_volume':True})
    def inference(image,**kwargs):
        submitted=ImageVolume(data=image.data.astype(np.complex64),units=image.units)
        output=ImageVolume(data=submitted.data*np.float32(.8),units=image.units)
        return DenoisingPair(input_image=submitted,output_image=output),{'test_double':True}
    monkeypatch.setattr(runner,'infer',inference)
    args=dict(input_path=one,dataset='second',background_roi_path=roi,source=tmp_path,model=tmp_path,
              output=tmp_path/'result',method='pocs' if partial else 'fft')
    if partial:
        with pytest.warns(UserWarning,match='unvalidated'):runner.run(**args)
    else:
        import sys
        monkeypatch.setattr(sys,'argv',['snr-nd','--input',str(one),'--dataset','second',
            '--noise-dataset','second','--background-roi',str(roi),'--source',str(tmp_path),
            '--model',str(tmp_path),'--output',str(args['output']),'--method','fft'])
        runner.main()
    report=json.loads((args['output']/'report.json').read_text())
    assert report['acquisition_metadata']['source_dataset']=='second'
    assert report['normalization']['matched_acquisition_dataset']=='second'
    assert report['noise_measurement_count']==16 and report['verification']=={}
    assert 'verification' not in report['input_sha256']
    assert (args['output']/'mrd1_header.xml').read_text()==report['acquisition_metadata']['mrd1_header_xml']
    for name,digest in report['output_sha256'].items():
        assert runner.file_hash(args['output']/name)==digest
    assert json.loads((args['output']/'noise_qc.json').read_text())['input']['n_voxels']==12*16


def test_only_standard_mrd_schema_is_accepted(tmp_path):
    path=tmp_path/'random.h5'
    with h5py.File(path,'w') as source:source.create_dataset('data',data=np.ones((2,3)))
    with pytest.raises(ValueError,match='ISMRMRD'):runner.load_acquisition(path,'records')
    one,two,_=write_pair(tmp_path)
    with pytest.raises(ValueError,match='only to MRD1'):runner.load_acquisition(two,'records',dataset='dataset')