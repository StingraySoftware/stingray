import numpy as np
import pytest

from stingray.pulse.fftfit import _looks_like_counts, fftfit, normalize_phase_0d5
from stingray.pulse.pulsar import fftfit as pulsar_fftfit

NBIN = 32
PHASES = (np.arange(NBIN) + 0.5) / NBIN


def _pulse(phases, sharpness=None):
    """A pulse with mean 1 and peak at phase 0: a sinusoid, or a sharper peak."""
    if sharpness is None:
        return 1 + np.cos(2 * np.pi * phases)
    pulse = np.exp(sharpness * (np.cos(2 * np.pi * phases) - 1))
    return pulse / np.mean(pulse)


def _fit_simulations(add_noise, sharpness=None, mean=100, func=fftfit, nsim=300, **kwargs):
    """Fit many noisy profiles; return the standardized amplitudes and phases.

    If the errors are right, both have standard deviation 1.
    """
    rng = np.random.default_rng(76)
    template = _pulse(PHASES, sharpness)
    amplitude = 0.5 * mean
    results = []
    for shift in rng.uniform(-0.5, 0.5, nsim):
        expected = 0.5 * mean + amplitude * _pulse(PHASES - shift, sharpness)
        amp, amp_err, phase, phase_err = func(add_noise(rng, expected), template, **kwargs)
        phase_diff = normalize_phase_0d5(phase - shift)
        results.append([(amp - amplitude) / amp_err, phase_diff / phase_err])
    return np.array(results).T


@pytest.mark.parametrize("func", [fftfit, pulsar_fftfit])
@pytest.mark.parametrize("sharpness", [None, 16])
def test_errors_match_scatter_with_counts(func, sharpness):
    """With photon counts, the errors are the real scatter, also for a sharp and noisier peak."""
    amp, phase = _fit_simulations(lambda rng, x: rng.poisson(x), sharpness, func=func)
    assert np.isclose(np.std(amp), 1, atol=0.15)
    assert np.isclose(np.std(phase), 1, atol=0.15)


@pytest.mark.parametrize("scale", [1e-3, 1])
def test_errors_match_scatter_without_counts(scale):
    """If the profile is not made of counts, the noise is measured from the profile itself."""
    amp, phase = _fit_simulations(lambda rng, x: rng.normal(x, 2 * scale), 16, mean=30 * scale)
    assert np.isclose(np.std(amp), 1, atol=0.15)
    assert np.isclose(np.std(phase), 1, atol=0.15)


def test_looks_like_counts():
    """Only non-negative integer values, in any format, are considered photon counts."""
    counts = np.array([0, 3, 250000])
    assert _looks_like_counts(counts)
    assert _looks_like_counts(counts.astype(float))
    # Large values, not integer
    assert not _looks_like_counts(counts + 0.1)
    # The mean was subtracted
    assert not _looks_like_counts(counts - 100)
    # So small that they are all close to zero
    assert not _looks_like_counts(counts * 1e-15)
