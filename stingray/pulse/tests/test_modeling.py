import numpy as np
import pytest
import warnings
from stingray.pulse.modeling import (
    fit_sinc,
    fit_gaussian,
    SincSquareModel,
    sinc_square_model,
    sinc_square_deriv,
)

np.random.seed(0)


@pytest.mark.parametrize("mean, width", [(0.0, 1.0), (14.8, 0.5), (-3.0, 2.5)])
def test_sinc_square_deriv_matches_numerical(mean, width):
    """The analytic partial derivatives of sinc-squared agree with central finite differences.

    Points are taken on both sides of the peak and at its centre (x = mean), for several
    values of mean and width. The centre is where the 0/0 warning shows up; that is
    silenced here on purpose, because it is tracked in a separate issue.
    """
    amplitude = 3.0
    h = 1e-6
    x = np.concatenate([mean + np.array([-2.7, -0.9, 0.4, 1.3, 3.1]) * width, [mean]])
    params = {"amplitude": amplitude, "mean": mean, "width": width}

    numerical = []
    for name in ["amplitude", "mean", "width"]:
        plus = dict(params, **{name: params[name] + h})
        minus = dict(params, **{name: params[name] - h})
        numerical.append((sinc_square_model(x, **plus) - sinc_square_model(x, **minus)) / (2 * h))

    with np.errstate(invalid="ignore", divide="ignore"):
        analytic = sinc_square_deriv(x, **params)

    for a, n in zip(analytic, numerical):
        assert np.allclose(a, n, rtol=1e-6, atol=1e-6)


def test_fit_sinc_recovers_noiseless_peak():
    """fit_sinc moves from a start 0.2 away from the peak and recovers the true parameters.

    The data are noiseless, so the fit should find amplitude 100, mean 14.8 and width 0.5
    almost exactly. Before the derivative fix, the mean stayed at the starting value 15.
    """
    x = np.linspace(10, 20, 500)
    y = sinc_square_model(x, amplitude=100, mean=14.8, width=0.5)

    s = fit_sinc(x, y, amp=100, mean=15.0, width=0.5)

    assert np.isclose(s.amplitude.value, 100, rtol=1e-4)
    assert np.isclose(s.mean.value, 14.8, rtol=1e-4)
    assert np.isclose(s.width.value, 0.5, rtol=1e-4)


def test_fit_sinc_at_peak_gives_no_runtime_warning():
    """Fitting a sinc-squared with a data point exactly at the mean (x = 0) gives no numpy
    RuntimeWarning, and still recovers amplitude 2, mean 0 and width 1 from the noiseless data."""
    x = np.linspace(-5, 5, 101)
    y = 2 * np.sinc(x / np.pi) ** 2

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        s = fit_sinc(x, y, amp=1.5, mean=0, width=1)

    assert not [w for w in record if issubclass(w.category, RuntimeWarning)]
    assert np.isclose(s.amplitude.value, 2, rtol=1e-4)
    assert np.isclose(s.mean.value, 0, atol=1e-4)
    assert np.isclose(s.width.value, 1, rtol=1e-4)


def test_sinc_function():
    x = np.linspace(-5.0, 5.0, 200)
    y = 2 * (np.sin(x) / x) ** 2
    y += np.random.normal(0.0, 0.1, x.shape)

    s = fit_sinc(x, y)

    assert np.abs(s.mean) < 0.1
    assert np.abs(s.amplitude - 2) < 0.1
    assert np.abs(s.width - 1) < 0.1


def test_sinc_fixed():
    x = np.linspace(-5.0, 5.0, 200)
    y = 2 * (np.sin(x) / x) ** 2
    y += np.random.normal(0.0, 0.1, x.shape)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sf = fit_sinc(x, y, mean=1.0, fixed={"mean": True, "amplitude": False})
    assert sf.mean.fixed
    assert not sf.amplitude.fixed


def test_sinc_obs():
    obs_length = 0.32
    x = np.linspace(-5.0, 5.0, 200)
    w = 1 / (np.pi * obs_length)
    y = 2 * (np.sin(x / w) / (x / w)) ** 2
    y += np.random.normal(0.0, 0.1, x.shape)

    s = fit_sinc(x, y, obs_length=obs_length)

    assert np.abs(1 / (np.pi * obs_length) - s.width) < 0.1
    assert s.width.fixed


def test_gaussian_function():
    x = np.linspace(-5.0, 5.0, 200)
    y = 2 * np.exp(-0.5 * (x - 1.3) ** 2 / 0.7**2)
    y += np.random.normal(0.0, 0.1, x.shape)

    gs = fit_gaussian(x, y)

    assert np.abs(gs.mean - 1.3) < 0.1
    assert np.abs(gs.amplitude - 2) < 0.1
    assert np.abs(gs.stddev - 0.7) < 0.1


def test_gaussian_bounds():
    x = np.linspace(-5.0, 5.0, 200)
    y = 2 * np.exp(-0.5 * (x - 1.3) ** 2 / 0.7**2)
    y += np.random.normal(0.0, 0.1, x.shape)

    gs = fit_gaussian(x, y, bounds={"mean": [1.0, 1.6], "amplitude": [1.7, 2.3]})


def test_gaussian_fixed():
    x = np.linspace(-5.0, 5.0, 200)
    y = 2 * np.exp(-0.5 * (x - 1.3) ** 2 / 0.7**2)
    y += np.random.normal(0.0, 0.1, x.shape)

    gs = fit_gaussian(x, y, mean=1.3, fixed={"mean": True, "amplitude": False})
    assert gs.mean.fixed
    assert not gs.amplitude.fixed


def test_gaussian_tied():
    x = np.linspace(-5.0, 5.0, 200)
    y = 2 * np.exp(-0.5 * (x - 1.3) ** 2 / 0.7**2)
    y += np.random.normal(0.0, 0.1, x.shape)

    def tiedgaussian(model):
        mean = model.amplitude / 2
        return mean

    gs = fit_gaussian(x, y, tied={"mean": tiedgaussian})

    assert np.abs(gs.mean / gs.amplitude - 0.5) < 0.1


def test_pickle_SincSquared():
    import pickle

    a = SincSquareModel(amplitude=13.0, mean=3, width=12.0)
    with open("bubufile.p", "wb") as f:
        pickle.dump(a, f)
    with open("bubufile.p", "rb") as f:
        b = pickle.load(f)
    assert a.amplitude == b.amplitude
    assert a.mean == b.mean
    assert a.width == b.width


def test_fit_sinc_obs_length_does_not_affect_later_fits():
    """Using obs_length fixes the width in that fit only: a later fit without it still fits the
    width, and the ``fixed`` dictionary passed by the user does not change."""
    x = np.linspace(-3, 3, 300)
    y = SincSquareModel(amplitude=2, mean=0, width=0.5)(x)

    user_fixed = {"mean": True}
    for kwargs in [{}, {"fixed": user_fixed}]:
        s = fit_sinc(x, y, obs_length=1, **kwargs)
        assert s.width.fixed
        assert np.isclose(s.width.value, 1 / np.pi)
    assert user_fixed == {"mean": True}

    s = fit_sinc(x, y, amp=1.5, width=0.6)
    assert not s.width.fixed
    assert np.isclose(s.width.value, 0.5, rtol=1e-4)
