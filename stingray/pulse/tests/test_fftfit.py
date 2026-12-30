import warnings

import numpy as np
import pytest

from stingray.pulse.fftfit import _looks_like_counts, fftfit, normalize_phase_0d5
from stingray.pulse.pulsar import fftfit as pulsar_fftfit
from stingray.pulse.pulsar import get_TOA

NBIN = 32
PHASES = (np.arange(NBIN) + 0.5) / NBIN


def _pulse(phases, sharpness=None):
    """A pulse with mean 1 and peak at phase 0: a sinusoid, or a sharper peak."""
    if sharpness is None:
        return 1 + np.cos(2 * np.pi * phases)
    pulse = np.exp(sharpness * (np.cos(2 * np.pi * phases) - 1))
    return pulse / np.mean(pulse)


def _fit_simulations(add_noise, sharpness=None, mean=100, func=fftfit, nsim=300, nbin=NBIN):
    """Fit many noisy profiles; return the standardized amplitudes and phases.

    If the errors are right, both have standard deviation 1.
    """
    rng = np.random.default_rng(76)
    phases = (np.arange(nbin) + 0.5) / nbin
    template = _pulse(phases, sharpness)
    amplitude = 0.5 * mean
    results = []
    for shift in rng.uniform(-0.5, 0.5, nsim):
        expected = 0.5 * mean + amplitude * _pulse(phases - shift, sharpness)
        amp, amp_err, phase, phase_err = func(add_noise(rng, expected), template)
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


@pytest.mark.parametrize("nbin,sharpness", [(4, None), (8, None), (15, 3), (16, 3), (31, 3)])
def test_few_bins(nbin, sharpness):
    """Profiles with fewer than 32 bins used to crash; now phase, amplitude and errors are right."""
    results = _fit_simulations(lambda rng, x: rng.poisson(x), sharpness, mean=400, nbin=nbin)
    assert np.allclose(np.mean(results, axis=1), 0, atol=0.25)
    assert np.allclose(np.std(results, axis=1), 1, atol=0.15)


def test_too_few_bins():
    """A pulse cannot be measured with less than three bins."""
    with pytest.raises(ValueError, match="at least 3 bins"):
        fftfit(np.array([1, 2]), np.array([1, 2]))


@pytest.mark.parametrize("scale", [1e-3, 1])
def test_errors_match_scatter_without_counts(scale):
    """If the profile is not made of counts, the noise is measured from the profile itself."""
    amp, phase = _fit_simulations(lambda rng, x: rng.normal(x, 2 * scale), 16, mean=30 * scale)
    assert np.isclose(np.std(amp), 1, atol=0.15)
    assert np.isclose(np.std(phase), 1, atol=0.15)


@pytest.mark.parametrize("func", [fftfit, pulsar_fftfit])
def test_sigma_gives_the_right_errors_to_normalized_profiles(func):
    """A normalized profile with a sharp peak needs the errors on the bins, passed with sigma."""
    norm, results, rng = 0.01, [], np.random.default_rng(76)
    template = _pulse(PHASES, 16)
    for shift in rng.uniform(-0.5, 0.5, 300):
        counts = rng.poisson(50 + 50 * _pulse(PHASES - shift, 16))
        amp, amp_err, phase, phase_err = func(counts * norm, template, sigma=np.sqrt(counts) * norm)
        results.append(
            [(amp - 50 * norm) / amp_err, normalize_phase_0d5(phase - shift) / phase_err]
        )
    assert np.allclose(np.std(results, axis=0), 1, atol=0.15)


def test_sigma_can_be_a_single_number():
    """A number is the same as an array with equal values, and is used also with counts."""
    prof = np.random.default_rng(1).poisson(50 * _pulse(PHASES))
    number = fftfit(prof, _pulse(PHASES), sigma=20.0)
    assert np.allclose(number, fftfit(prof, _pulse(PHASES), sigma=np.full(NBIN, 20.0)))
    # Twice the noise, twice the errors, same amplitude and phase
    assert np.allclose(fftfit(prof, _pulse(PHASES), sigma=40.0), np.array(number) * [1, 2, 1, 2])


@pytest.mark.parametrize("sigma", [np.ones(NBIN - 1), -1.0, np.nan])
def test_invalid_sigma(sigma):
    """Errors with the wrong size, negative, or not finite are refused."""
    with pytest.raises(ValueError, match="sigma"):
        fftfit(_pulse(PHASES), _pulse(PHASES), sigma=sigma)


def test_get_toa_uses_sigma():
    """The errors on the profile bins reach fftfit from get_TOA."""
    prof = np.random.default_rng(1).poisson(50 * _pulse(PHASES))
    _, err = get_TOA(prof, 2.0, 0.0, template=_pulse(PHASES), sigma=20.0)
    assert np.isclose(err, 2 * fftfit(prof, _pulse(PHASES), sigma=20.0)[3])


def test_no_pulse_gives_no_phase():
    """Without a clear pulse, the phase and its error are NaN: it does not fail, and it does
    not give a random phase with a small error. The amplitude is still there."""
    template = np.exp(-0.5 * (np.minimum(PHASES, 1 - PHASES) / 0.04) ** 2)
    rng = np.random.default_rng(1)
    n_phases = 0
    for _ in range(100):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No clear pulse")
            amp, amp_err, phase, phase_err = fftfit(rng.poisson(94, NBIN), template)
        assert np.isfinite([amp, amp_err]).all()
        assert np.isfinite(phase) == np.isfinite(phase_err)
        if np.isfinite(phase):
            assert amp > 3 * amp_err
            n_phases += 1
    # A few profiles can be above 3 sigma by chance
    assert n_phases < 10


def test_flat_profile_gives_no_phase():
    """A profile with the same value in all bins has no pulse, and gives a warning."""
    with pytest.warns(UserWarning, match="No clear pulse"):
        toa, toa_err = get_TOA(np.full(NBIN, 10), 2.0, 0.0, template=_pulse(PHASES))
    assert np.isnan([toa, toa_err]).all()


def test_use_bootstrap_is_deprecated():
    """The option never had any effect."""
    with pytest.warns(DeprecationWarning, match="use_bootstrap"):
        pulsar_fftfit(_pulse(PHASES), _pulse(PHASES), use_bootstrap=True)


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
