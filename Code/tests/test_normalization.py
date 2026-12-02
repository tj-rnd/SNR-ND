"""Selected calibration invariants and reference regressions; no proxy workflow."""

from pathlib import Path
import runpy

import numpy as np
import pytest

from snr_nd import (CartesianKSpace, NoiseMeasurements, calibrate_noise,
                  centered_transform, reconstruct_snr_fft)
from snr_nd.normalization.profile import fit_profile


def noise_bundle(readouts):
    return NoiseMeasurements(readouts=readouts, source_id='synthetic',
        metadata={'origin': 'dedicated_rf_off', 'compatibility_checked': True,
                  'rf_off_evidence': 'synthetic zero-mean independent noise'})


@pytest.fixture(scope='module')
def calibrated():
    rng = np.random.default_rng(512)
    u = np.linspace(-1, 1, 65)
    power = 2*(.2 + 1.8/(1+((u-.1)/.45)**2)) / (1+np.exp(-(u+1.15)/.04)) / (1+np.exp(-(1.15-u)/.04))
    ro = (rng.normal(size=(256,65))+1j*rng.normal(size=(256,65)))*np.sqrt(power/2)
    noise = noise_bundle(centered_transform(ro, (-1,)))
    return noise, calibrate_noise(noise), power


def test_fit_matches_reference(calibrated):
    noise, calibration, power = calibrated
    reference = runpy.run_path(str(Path(__file__).parent /
        'reference/noise_fit.py'))
    expected = reference['fit'](abs(calibration.readout_images), [])
    # Separate finite-difference optimizer runs can stop at slightly different
    # solutions; compare profiles to 10 ppm, while checking known synthetic truth below.
    np.testing.assert_allclose(calibration.fitted_power, expected['power'], rtol=1e-5)
    assert np.linalg.norm(calibration.fitted_power-power)/np.linalg.norm(power) < .06
    assert calibration.fit['optimizer_success']
    assert calibration.sigma == pytest.approx(np.sqrt(np.mean(abs(calibration.readout_images/calibration.relative_profile)**2)/2))
    assert calibration.relative_profile.mean() == pytest.approx(1)
    assert not calibration.raw_readouts.flags.writeable
    reference_normalization = runpy.run_path(str(Path(__file__).parent /
        'reference/normalization.py'))
    q, sigma_ro, gain, sigma_image = reference_normalization['noise_calibration'](
        noise.readouts, calibration.fitted_power, np.ones((3,4),bool),
        (np.ones(3),np.ones(4),np.ones(65)))
    np.testing.assert_allclose(calibration.relative_profile,q,rtol=1e-12)
    assert gain == 1
    assert calibration.sigma == pytest.approx(sigma_image,rel=1e-12)


def test_full_fft_noise_propagation_and_equivalent_path(calibrated):
    noise, calibration, power = calibrated
    rng = np.random.default_rng(827)
    ro = (rng.normal(size=(32,32,65))+1j*rng.normal(size=(32,32,65)))*np.sqrt(power/2)
    k = CartesianKSpace(data=centered_transform(ro,(-1,)), measured_mask=np.ones((32,32),bool))
    before = k.data.copy()
    result = reconstruct_snr_fft(k, calibration)
    corrected = centered_transform(centered_transform(k.data,(-1,),inverse=True)/calibration.relative_profile,(-1,))
    expected = centered_transform(corrected,(0,1,2),inverse=True)/calibration.sigma
    np.testing.assert_allclose(result.non_denoised.data, expected, rtol=1e-12,atol=1e-12)
    assert abs(result.non_denoised.data.real.std()-1) < .03
    assert abs(result.non_denoised.data.imag.std()-1) < .03
    assert result.non_denoised.units == 'SNR'
    assert result.provenance['reconstruction']['filtering'] is None
    np.testing.assert_array_equal(before, k.data)
    np.testing.assert_array_equal(result.measured_mask,k.measured_mask)


def test_scale_invariance(calibrated):
    noise, calibration, _ = calibrated
    scaled = calibrate_noise(noise_bundle(noise.readouts*7))
    np.testing.assert_allclose(scaled.relative_profile,calibration.relative_profile,rtol=1e-3)
    assert scaled.sigma == pytest.approx(7*calibration.sigma,rel=1e-3)




def test_zero_filled_fft_uses_actual_measured_fraction(calibrated):
    _,c,_=calibrated
    data=np.ones((3,4,65),complex);mask=np.ones((3,4),bool);mask[0,0]=False;data[~mask]=0
    result=reconstruct_snr_fft(CartesianKSpace(data=data,measured_mask=mask),c)
    record=result.provenance['reconstruction']['normalization']
    assert record['support_gain']==pytest.approx(np.sqrt(11/12))
    assert record['sigma_image']==pytest.approx(c.sigma*np.sqrt(11/12))
    assert record['sampling_treatment']=='zero_filled'
    np.testing.assert_array_equal(result.measured_mask,mask)
    with pytest.raises(ValueError,match='lengths'):
        reconstruct_snr_fft(CartesianKSpace(data=np.ones((3,4,64),complex),measured_mask=np.ones((3,4),bool)),c)


def test_independent_noise_propagates_through_irregular_mask(calibrated):
    _,calibration,power=calibrated
    rng=np.random.default_rng(5114)
    ro=(rng.normal(size=(48,48,65))+1j*rng.normal(size=(48,48,65)))*np.sqrt(power/2)
    mask=rng.random((48,48))<.23
    data=centered_transform(ro,(-1,));data[~mask]=0
    source=CartesianKSpace(data=data,measured_mask=mask)
    result=reconstruct_snr_fft(source,calibration)
    np.testing.assert_array_equal(source.data[~mask],0)
    assert abs(result.non_denoised.data.real.std()-1)<.035
    assert abs(result.non_denoised.data.imag.std()-1)<.035
    reference=runpy.run_path(str(Path(__file__).parent/
        'reference/normalization.py'))
    _,_,gain,sigma=reference['noise_calibration'](calibration.raw_readouts,calibration.fitted_power,mask,
                                              (np.ones(48),np.ones(48),np.ones(65)))
    record=result.provenance['reconstruction']['normalization']
    assert record['support_gain']==pytest.approx(gain)
    assert record['sigma_image']==pytest.approx(sigma,rel=1e-12)


@pytest.mark.parametrize('values,exclusions',[(np.zeros((2,32)),()),(np.ones((2,32)),(33,)),
    (np.ones((2,32)),tuple(range(20))),(np.ones((2,8)),()),(np.full((2,32),np.nan),())])
def test_invalid_fit(values,exclusions):
    with pytest.raises(ValueError):fit_profile(values,excluded_bins=exclusions)


def test_unverified_noise_rejected():
    noise=NoiseMeasurements(readouts=np.ones((16,32),complex),source_id='flags-only')
    with pytest.raises(ValueError,match='provenance'):calibrate_noise(noise)


