import importlib.util
from pathlib import Path
import numpy as np
import pytest
from snr_nd import ImageVolume,DenoisingPair,residual_qc,centered_transform


def pair(a,b):return DenoisingPair(input_image=ImageVolume(data=a,units='SNR'),output_image=ImageVolume(data=b,units='SNR'))


def test_matches_independent_slice_reference():
    path=Path(__file__).parent/'reference/residual_qc.py'
    # Load reference without its external pocs dependency; slice function is independent.
    import types,sys
    old=sys.modules.get('pocs');sys.modules['pocs']=types.SimpleNamespace(acquired_residual=lambda *a:None)
    try:
        spec=importlib.util.spec_from_file_location('reference_qc',path);reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
    finally:
        if old is None:sys.modules.pop('pocs',None)
        else:sys.modules['pocs']=old
    rng=np.random.default_rng(4);a=rng.normal(size=(3,8,9))+1j*rng.normal(size=(3,8,9));b=.7*a+.1
    actual=residual_qc(pair(a,b)).values['full']
    for i in range(3):
        expected=reference.slice_metrics(a[i],b[i])
        assert actual['correlation']['per_slice'][i]==pytest.approx(expected['correlation'])
        assert actual['moran_i']['per_slice'][i]==pytest.approx(expected['moran'])


def test_projection_and_undefined_components():
    rng=np.random.default_rng(2);a=rng.normal(size=(2,8,8))+1j*rng.normal(size=(2,8,8));b=a*.6
    mask=np.ones((2,8),bool);mask[:,::2]=False
    result=residual_qc(pair(a,b),measured_mask=mask)
    projected=centered_transform(centered_transform(a-b,(0,1,2))*mask[:,:,None],(0,1,2),inverse=True)
    manual=residual_qc(pair(b+projected,b)).values['full']
    for key in manual:
        np.testing.assert_allclose(result.values['acquired_support'][key]['per_slice'],manual[key]['per_slice'],atol=1e-14)
    constant=np.ones((1,8,8),complex)
    assert residual_qc(pair(constant,constant)).values['full']['correlation']['mean'] is None
    assert residual_qc(pair(a.real,b.real)).values['full']['imaginary_correlation']['mean'] is None
    with pytest.raises(ValueError):residual_qc(pair(a,b),measured_mask=mask.astype(int))


def test_moran_keeps_sign_and_full_mask_is_identical():
    checker=np.indices((8,8)).sum(axis=0)%2
    original=checker[None].astype(complex)
    output=np.zeros_like(original)
    qc=residual_qc(pair(original,output),measured_mask=np.ones((1,8),bool))
    assert qc.values['full']['moran_i']['mean']==pytest.approx(-1.)
    assert qc.values['full']['moran_i']['sd'] is None
    assert qc.values['full']==qc.values['acquired_support']
