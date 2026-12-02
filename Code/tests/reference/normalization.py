"""Numerical reference for centered transforms and SNR-unit calibration."""

import numpy as np
from scipy.fft import fftn, fftshift, ifftn, ifftshift


def centered_transform(array, axes, *, inverse=False):
    transform = ifftn if inverse else fftn
    shifted = ifftshift(array, axes=axes)
    return fftshift(transform(shifted, axes=axes, norm='ortho'), axes=axes)


def gaussian_filter(length, sigma=1.0):
    """Replicate the paper's Gaussian grid and unit RMS normalization."""
    if length == 1:
        return np.ones(1, dtype=np.float32)
    if length < 3:
        raise ValueError('The reference Gaussian grid requires length 1 or at least 3')
    if length % 2 == 0:
        step = 2 / (length - 2)
        grid = np.arange(length) * step - 1 - step
    else:
        grid = np.linspace(-1, 1, length)
    weights = np.exp(-0.5 * (sigma * grid) ** 2).astype(np.float32)
    return weights / np.sqrt(np.mean(weights ** 2))


def profile_correct_readouts(kspace, relative_profile):
    readout_image = centered_transform(kspace, (-1,), inverse=True)
    return centered_transform(readout_image / relative_profile, (-1,))


def noise_calibration(noise_readouts, fitted_power, measured_mask, filters):
    """Return the relative amplitude profile and measured-support scalar."""
    g_z, g_y, g_x = filters
    if noise_readouts.ndim != 2 or noise_readouts.shape[-1] != len(g_x):
        raise ValueError('Expected compatible noise readouts with shape (n, x)')
    if len(noise_readouts) == 0 or not np.isfinite(noise_readouts).all():
        raise ValueError('Noise measurements must be nonempty and finite')
    if measured_mask.dtype != np.bool_ or measured_mask.shape != (len(g_z), len(g_y)):
        raise ValueError('Expected a boolean measured mask with shape (z, y)')
    power = np.asarray(fitted_power, dtype=np.float64)
    if power.shape != g_x.shape or not np.isfinite(power).all() or np.any(power <= 0):
        raise ValueError('Expected finite positive fitted power for every readout bin')
    amplitude = np.sqrt(power / 2)
    q = amplitude / amplitude.mean()
    filtered_noise = profile_correct_readouts(noise_readouts, q) * g_x
    processed_noise = centered_transform(filtered_noise, (-1,), inverse=True)
    sigma_ro = float(np.sqrt(np.mean(np.abs(processed_noise) ** 2) / 2))
    support_gain = float(np.sqrt(np.mean(measured_mask * g_z[:, None] ** 2 * g_y[None, :] ** 2)))
    sigma_image = sigma_ro * support_gain
    if not np.isfinite(sigma_image) or sigma_image <= 0:
        raise ValueError('Noise and measured support must yield a positive finite scale')
    return q, sigma_ro, support_gain, sigma_image


def reconstruct_normalized(kspace, filters, sigma_image):
    g_z, g_y, g_x = filters
    weighted = kspace * g_z[:, None, None] * g_y[None, :, None] * g_x[None, None, :]
    return (centered_transform(weighted, (0, 1, 2), inverse=True) / sigma_image).astype(np.complex64)
