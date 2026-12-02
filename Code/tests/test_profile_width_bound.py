"""An independently known resonance width can constrain a noisy calibration fit."""
import numpy as np
import pytest
from snr_nd import NoiseMeasurements, calibrate_noise, centered_transform
from snr_nd.normalization.profile import fit_profile


def test_width_prior_prevents_fitting_a_narrow_spike_as_the_coil_resonance():
    x = np.linspace(-1, 1, 97)
    # A narrow contaminant in otherwise broadband power; known coil response is broader.
    power = .5+2/(1+((x-.1)/.055)**2)
    magnitudes = np.tile(np.sqrt(power), (4,1))
    unconstrained = fit_profile(magnitudes)
    constrained = fit_profile(magnitudes, minimum_hwhm=.6)
    assert unconstrained['power_hwhm_normalized'] < .15
    assert constrained['power_hwhm_normalized'] >= .6
    assert constrained['minimum_hwhm_normalized'] == .6
    assert np.isfinite(constrained['power']).all()
    assert np.min(constrained['power']) > 0


def test_calibration_records_the_width_bound_and_preserves_input():
    rng = np.random.default_rng(20261202)
    ro = rng.normal(size=(8,49))+1j*rng.normal(size=(8,49))
    raw = centered_transform(ro, (-1,))
    before = raw.copy()
    noise = NoiseMeasurements(readouts=raw, source_id='synthetic',
                             metadata={'origin':'noise_calibration_measurements'})
    result = calibrate_noise(noise, minimum_hwhm=2.)
    assert result.fit['power_hwhm_normalized'] >= 2.
    assert result.fit['minimum_hwhm_normalized'] == 2.
    np.testing.assert_array_equal(raw,before)


@pytest.mark.parametrize('bound',[0,-1,.001,20,21,float('nan'),float('inf'),True,None,'1'])
def test_invalid_width_bounds_fail_before_fitting(bound):
    with pytest.raises(ValueError,match='Minimum profile HWHM'):
        fit_profile(np.ones((4,33)), minimum_hwhm=bound)
