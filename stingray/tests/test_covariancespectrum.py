import numpy as np

import pytest
import warnings

from stingray import AveragedCovariancespectrum, Covariancespectrum, Lightcurve
from stingray.events import EventList

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*ovariancespectrum is deprecated:DeprecationWarning"
)


@pytest.mark.parametrize(
    "func, args", [(Covariancespectrum, ()), (AveragedCovariancespectrum, (16,))]
)
def test_deprecation_warning(func, args):
    """Both classes say, once and pointing to the user's line, what to use instead."""
    rng = np.random.default_rng(1)
    lcs = [Lightcurve(np.arange(64), rng.poisson(100, 64), dt=1) for _ in range(2)]
    with pytest.warns(DeprecationWarning, match=f"^{func.__name__} is deprecated") as record:
        func(lcs, *args, std=1.0)
    record = [r for r in record if r.category is DeprecationWarning]
    assert len(record) == 1
    assert record[0].filename == __file__


class TestCovariancespectrumwithEvents(object):
    def setup_class(self):
        event_list = np.array(
            [
                [1, 2],
                [1, 4],
                [1, 8],
                [3, 6],
                [3, 1],
                [4, 2],
                [4, 4],
                [4, 6],
                [4, 7],
                [4, 5],
                [4, 9],
                [5, 1],
                [5, 6],
                [5, 7],
                [5, 9],
                [5, 3],
                [5, 8],
                [6, 1],
                [6, 3],
                [7, 3],
                [7, 4],
                [7, 5],
                [7, 7],
                [8, 8],
                [9, 2],
                [9, 5],
                [9, 9],
            ]
        )
        self.event_list = event_list

    def test_class_fails_if_events_is_set_but_dt_is_not(self):
        with pytest.raises(ValueError):
            c = Covariancespectrum(self.event_list)

    def test_set_lc_flag_correctly(self):
        c = Covariancespectrum(self.event_list, dt=1)
        assert c.use_lc is False

    def test_covar_without_any_band_interest(self):
        c = Covariancespectrum(self.event_list, dt=1)
        assert len(c.covar) == 9

    def test_creates_band_interest_correctly(self):
        c = Covariancespectrum(self.event_list, dt=1)
        energies = np.arange(1, 10, 1)
        band_low = np.zeros_like(energies)
        band_high = np.zeros_like(energies)
        ediff = np.diff(energies)

        band_low[:-1] = energies[:-1] - 0.5 * ediff
        band_high[:-1] = energies[:-1] + 0.5 * ediff
        band_low[-1] = energies[-1] - 0.5 * ediff[-1]
        band_high[-1] = energies[-1] + 0.5 * ediff[-1]

        band_interest = np.vstack([band_low, band_high]).T

        assert np.allclose(band_interest, c.band_interest)

    def test_init_with_invalid_band_interest(self):
        with pytest.raises(ValueError):
            c = Covariancespectrum(self.event_list, dt=1, band_interest=(1))

    def test_init_with_invalid_ref_band_interest(self):
        with pytest.raises(ValueError):
            c = Covariancespectrum(self.event_list, dt=1, ref_band_interest=(0))

    def test_covar_with_both_bands(self):
        c = Covariancespectrum(
            self.event_list, dt=1, band_interest=[(2, 6), (8, 9)], ref_band_interest=(1, 10)
        )
        assert len(c.covar) == 2

    def test_with_separate_reference_band(self):
        c = Covariancespectrum(
            self.event_list, dt=1, band_interest=[(2, 6)], ref_band_interest=((7, 10))
        )

    def test_with_unsorted_event_list(self):
        event_list = np.array([[2, 1], [2, 3], [1, 2], [5, 2], [4, 1]])
        with pytest.warns(UserWarning) as record:
            _ = Covariancespectrum(event_list, dt=1)
        assert np.any(["must be sorted" in str(r.message) for r in record])

    def test_with_std_as_iterable(self):
        c = Covariancespectrum(self.event_list, dt=1, std=[1, 2])

    def test_with_std_as_a_single_float(self):
        with pytest.warns(UserWarning, match="excess variance"):
            c = Covariancespectrum(self.event_list, dt=1, std=2.55)

    def test_with_eventlist_object(self):
        e = EventList(time=self.event_list[:, 0], energy=self.event_list[:, 1])
        c = Covariancespectrum(e, dt=1)


class TestCovariancewithLightcurves(object):
    def setup_class(self):
        time = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])
        counts1 = np.array([0, 0, 1, 0, 1, 1, 0, 0, 0])
        counts2 = np.array([1, 0, 0, 1, 0, 0, 0, 0, 1])
        counts3 = np.array([0, 0, 0, 0, 1, 1, 1, 0, 0])
        counts4 = np.array([1, 0, 0, 1, 0, 0, 1, 0, 0])
        counts5 = np.array([0, 0, 0, 1, 0, 0, 1, 0, 1])
        counts6 = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0])
        counts7 = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0])
        counts8 = np.array([1, 0, 0, 0, 1, 0, 0, 1, 0])
        counts9 = np.array([0, 0, 0, 1, 1, 0, 0, 0, 1])

        lc1 = Lightcurve(time, counts1)
        lc2 = Lightcurve(time, counts2)
        lc3 = Lightcurve(time, counts3)
        lc4 = Lightcurve(time, counts4)
        lc5 = Lightcurve(time, counts5)
        lc6 = Lightcurve(time, counts6)
        lc7 = Lightcurve(time, counts7)
        lc8 = Lightcurve(time, counts8)
        lc9 = Lightcurve(time, counts9)

        self.lcs = [lc1, lc2, lc3, lc4, lc5, lc6, lc7, lc8, lc9]

        self.ref_band_interest = Lightcurve(time, np.array([2, 3, 1, 4, 4, 0, 1, 3, 2]))

    def test_class_initializes_with_lightcurves(self):
        c = Covariancespectrum(self.lcs)

    def test_set_lc_flag_correctly(self):
        c = Covariancespectrum(self.lcs)
        assert c.use_lc is True
        assert c.lcs == self.lcs

    def test_single_lc_as_ref_band_interest(self):
        with pytest.warns(UserWarning, match="excess variance"):
            c = Covariancespectrum(self.lcs, ref_band_interest=self.ref_band_interest)

    def test_lc_with_no_band_interest(self):
        c = Covariancespectrum(self.lcs, ref_band_interest=None)

        band_interest = np.vstack([np.arange(len(self.lcs)), np.arange(1, len(self.lcs) + 1, 1)]).T

        assert np.allclose(c.band_interest, band_interest)

    def test_failure_without_valid_band_interest(self):
        with pytest.raises(ValueError):
            c = Covariancespectrum(self.lcs, band_interest=1.0)

    def test_ref_band_interest_created_correctly(self):
        c = Covariancespectrum(self.lcs, ref_band_interest=None)
        assert len(c.ref_band_lcs) == len(self.lcs)

    def test_class_fails_with_wrong_number_of_ref_band_interest_lcs(self):
        with pytest.warns(UserWarning, match="excess variance"):
            c = Covariancespectrum(self.lcs, ref_band_interest=self.lcs[::-1])
        assert len(c.lcs) == len(c.ref_band_lcs)

    def test_ref_band_interest_get_saved_correctly(self):
        with pytest.raises(AssertionError):
            c = Covariancespectrum(self.lcs, ref_band_interest=self.lcs[:-1])


class TestAveragedCovariancespectrum(object):
    def setup_class(self):
        event_list = np.array(
            [
                [1, 2],
                [1, 4],
                [1, 8],
                [3, 6],
                [3, 1],
                [4, 2],
                [4, 4],
                [4, 6],
                [4, 7],
                [4, 5],
                [4, 9],
                [5, 1],
                [5, 6],
                [5, 7],
                [5, 9],
                [5, 3],
                [5, 8],
                [6, 1],
                [6, 3],
                [7, 3],
                [7, 4],
                [7, 5],
                [7, 7],
                [8, 8],
                [9, 2],
                [9, 5],
                [9, 9],
                [10, 1],
                [10, 2],
            ]
        )
        self.event_list = event_list

    def test_with_full_segment(self):
        c = Covariancespectrum(self.event_list, 1)
        avg_c = AveragedCovariancespectrum(self.event_list, segment_size=10, dt=1)
        assert np.allclose(avg_c.unnorm_covar, c.unnorm_covar)

    def test_with_two_segments(self):
        avg_c = AveragedCovariancespectrum(self.event_list, segment_size=5, dt=1)


def test_covariance_normalised_by_unbiased_excess_variance():
    """The reference-band excess variance used to normalise the covariance uses
    the 1/(N-1) sample variance, like the covariance itself."""
    time = np.arange(8)
    counts = np.array([1, 3, 0, 2, 1, 4, 0, 2])
    ref_counts = np.array([10, 14, 9, 13, 11, 15, 8, 12])
    lc = Lightcurve(time, counts)
    ref = Lightcurve(time, ref_counts)

    c = Covariancespectrum([lc], ref_band_interest=ref, std=1.0)

    n = counts.size
    cov = np.sum((counts - counts.mean()) * (ref_counts - ref_counts.mean())) / (n - 1)
    # Squared deviations of the reference band from its mean sum to 42; std**2 is 1
    ref_xs = 42 / (n - 1) - 1.0
    assert np.allclose(c.covar, cov / np.sqrt(ref_xs))


@pytest.mark.parametrize(
    "ref_band, ref_counts",
    [(None, [1, 3, 1]), ((3, 5), [1, 3, 0])],
)
def test_event_light_curves_contain_the_selected_photons(ref_band, ref_counts):
    """The light curves from an event list count the photons in each energy band. The
    reference band respects the requested range and shares no photons with the band."""
    # The last photon only sets the end of the light curve
    time = [0, 0.1, 0.2, 1.1, 1.2, 1.3, 1.4, 2.1, 2.2, 2.3, 2.4, 3]
    energy = [1, 2, 3, 2, 3, 3, 3, 1, 2, 2, 5, 9]
    events = np.array([time, energy], dtype=float).T

    c = Covariancespectrum(
        events, dt=1, band_interest=[(1, 3)], ref_band_interest=ref_band, std=0.1
    )

    assert np.array_equal(c.lcs[0].counts, [2, 1, 3])
    assert np.array_equal(c.ref_band_lcs[0].counts, ref_counts)


@pytest.mark.parametrize("rate", [20, 200])
def test_covariance_error_matches_simulated_scatter(rate):
    """The error bar of the covariance is the scatter of its values over many simulations,
    for a band of interest much fainter than, or as bright as, the reference band."""
    rng = np.random.default_rng(1)
    time = np.arange(256) + 0.5
    signal = 1 + 0.3 * np.sin(2 * np.pi * time / 64)

    covar, covar_error = [], []
    for _ in range(200):
        lc = Lightcurve(time, rng.poisson(rate * signal), dt=1, skip_checks=True)
        ref = Lightcurve(time, rng.poisson(200 * signal), dt=1, skip_checks=True)
        c = Covariancespectrum([lc], ref_band_interest=ref)
        covar.append(c.covar[0])
        covar_error.append(c.covar_error[0])

    # The scatter of 200 values is uncertain by 5%, so this is about 3 sigma
    assert np.isclose(np.mean(covar_error), np.std(covar, ddof=1), rtol=0.15)


@pytest.mark.parametrize("single_ref", [True, False])
def test_averaged_covariance_uses_all_segments(single_ref):
    """The averaged covariance is the mean over all complete segments, whether the reference
    is a single light curve or a list. The incomplete segment at the end is ignored."""
    rng = np.random.default_rng(1)
    time = np.arange(110) * 0.1 + 1e8
    signal = 1 + 0.5 * np.sin(2 * np.pi * np.arange(110) / 16)
    counts, ref_counts = rng.poisson(20 * signal), rng.poisson(100 * signal)
    lc = Lightcurve(time, counts, dt=0.1, skip_checks=True)
    ref = Lightcurve(time, ref_counts, dt=0.1, skip_checks=True)

    c = AveragedCovariancespectrum(
        [lc], segment_size=3.2, ref_band_interest=ref if single_ref else [ref]
    )

    x, y = counts[:96].reshape(3, 32), ref_counts[:96].reshape(3, 32)
    cov = np.mean([np.cov(x[i], y[i])[0, 1] for i in range(3)])
    ref_xs = np.mean(np.var(y, axis=1, ddof=1) - np.mean(y, axis=1))
    assert c.nbins == 3
    assert np.allclose(c.unnorm_covar, cov)
    assert np.allclose(c.covar, cov / np.sqrt(ref_xs))


def test_averaged_covariance_error_decreases_with_number_of_segments():
    """With four identical segments, the error bar is half the one of a single segment."""
    rng = np.random.default_rng(1)
    signal = 1 + 0.5 * np.sin(2 * np.pi * np.arange(32) / 16)
    counts, ref_counts = rng.poisson(20 * signal), rng.poisson(100 * signal)

    def covariance_error(n_segments):
        time = np.arange(32 * n_segments) + 0.5
        lc = Lightcurve(time, np.tile(counts, n_segments), dt=1)
        ref = Lightcurve(time, np.tile(ref_counts, n_segments), dt=1)
        return AveragedCovariancespectrum([lc], 32, ref_band_interest=[ref]).covar_error

    assert np.allclose(covariance_error(4), covariance_error(1) / 2)


def test_averaged_covariance_with_negative_excess_variance():
    """A segment where the reference band has a negative excess variance does not spoil the
    average. If the average itself is negative, a warning is raised."""
    time = np.arange(64) + 0.5
    variable = np.tile([10, 30], 16)
    constant = np.full(32, 20)
    lc = Lightcurve(time, np.tile(variable, 2), dt=1)

    ref = Lightcurve(time, np.concatenate([variable, constant]), dt=1)
    c = AveragedCovariancespectrum([lc], 32, ref_band_interest=ref)
    assert np.all(np.isfinite([c.covar, c.covar_error]))

    ref = Lightcurve(time, np.tile(constant, 2), dt=1)
    with pytest.warns(UserWarning, match="excess variance"):
        AveragedCovariancespectrum([lc], 32, ref_band_interest=ref)
