"""Noise flags identify calibration role; a copied image line is not RF-off noise."""
import hashlib
import json
import numpy as np
import pytest
mrd = pytest.importorskip('mrd')
from snr_nd.io.noise import read_noise_mrd


def write_proxy(path, *, corrupt_hash=False, false_rf_off=False):
    rng=np.random.default_rng(16)
    data=(rng.normal(size=(1,32))+1j*rng.normal(size=(1,32))).astype(np.complex64)
    provenance={'calibration_source':'peripheral_imaging_proxy','dedicated_rf_off':false_rf_off,
        'proxy_readouts_sha256':'0'*64 if corrupt_hash else hashlib.sha256(data.tobytes()).hexdigest()}
    encoding=mrd.EncodingType()
    encoding.encoded_space.matrix_size=mrd.MatrixSizeType(x=32,y=2,z=2)
    encoding.recon_space.matrix_size=mrd.MatrixSizeType(x=32,y=2,z=2)
    h=mrd.Header(experimental_conditions=mrd.ExperimentalConditionsType(h1resonance_frequency_hz=0),
        encoding=[encoding],user_parameters=mrd.UserParametersType(user_parameter_string=[
        mrd.UserParameterStringType(name='snr_nd_calibration_provenance',value=json.dumps(provenance))]))
    def records():
        for flag in [mrd.AcquisitionFlags(0),mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT]:
            a=mrd.Acquisition()
            a.head.flags=flag;a.head.center_sample=16;a.head.sample_time_ns=50000
            a.head.channel_order=[0];a.data=data.copy()
            yield mrd.StreamItem.Acquisition(a)
    with path.open('wb') as stream:
        writer=mrd.BinaryMrdWriter(stream);writer.write_header(h);writer.write_data(records());writer.close()
    return data


def test_embedded_proxy_is_explicitly_identified(tmp_path):
    p=tmp_path/'proxy.mrd';expected=write_proxy(p)
    noise=read_noise_mrd(p)
    np.testing.assert_array_equal(noise.readouts,expected)
    assert noise.metadata['source_kind']=='peripheral_imaging_proxy'
    assert 'not dedicated RF-off' in noise.metadata['measurement_role']


def test_embedded_proxy_checksum_is_verified(tmp_path):
    p=tmp_path/'corrupt.mrd';write_proxy(p,corrupt_hash=True)
    with pytest.raises(ValueError,match='provenance checksum'):read_noise_mrd(p)


def test_proxy_cannot_claim_dedicated_rf_off(tmp_path):
    p=tmp_path/'false.mrd';write_proxy(p,false_rf_off=True)
    with pytest.raises(ValueError,match='peripheral calibration provenance'):read_noise_mrd(p)
