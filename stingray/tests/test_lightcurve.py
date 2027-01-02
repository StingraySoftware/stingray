import contextlib
import os
import importlib
import copy
import operator
import numpy as np
import pytest
import warnings
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from numpy.testing import assert_allclose
import astropy.units as u
from astropy.time import Time
from astropy.timeseries import TimeSeries
from astropy.table import Table
import scipy.stats

from stingray import Lightcurve
from stingray.exceptions import StingrayError, StingrayWarning
from stingray.gti import create_gti_mask

np.random.seed(20150907)

_H5PY_INSTALLED = importlib.util.find_spec("h5py") is not None
_HAS_LIGHTKURVE = importlib.util.find_spec("lightkurve") is not None
_HAS_YAML = importlib.util.find_spec("yaml") is not None
_HAS_ULTRANEST = importlib.util.find_spec("ultranest") is not None

_IS_WINDOWS = os.name == "nt"

curdir = os.path.abspath(os.path.dirname(__file__))
datadir = os.path.join(curdir, "data")

plt.close("all")


def fvar_fun(lc):
    from stingray.utils import excess_variance

    return excess_variance(lc, normalization="fvar")


def nvar_fun(lc):
    from stingray.utils import excess_variance

    return excess_variance(lc, normalization="norm_xs")


def evar_fun(lc):
    from stingray.utils import excess_variance

    return excess_variance(lc, normalization="none")


class TestProperties(object):
    @classmethod
    def setup_class(cls):
        dt = 0.1
        tstart = 0
        tstop = 1
        times = np.arange(tstart, tstop, dt)
        cls.gti = np.array([[tstart - dt / 2, tstop - dt / 2]])
        # Simulate something *clearly* non-constant
        counts = np.zeros_like(times) + 100

        cls.lc = Lightcurve(times, counts, gti=cls.gti)
        cls.lc_lowmem = Lightcurve(times, counts, gti=cls.gti, low_memory=True)

    def test_empty_lightcurve(self):
        lc0 = Lightcurve()
        lc1 = Lightcurve([], [])
        assert lc0.time is None
        assert lc1.time is None

    def test_add_data_to_empty_lightcurve(self):
        lc0 = Lightcurve()
        lc0.time = [1, 2, 3]
        lc0.counts = [1, 2, 3]

    def test_bad_counts_lightcurve(self):
        with pytest.raises(StingrayError, match="Empty or invalid counts array. "):
            Lightcurve([1])

        with pytest.raises(StingrayError, match="Empty or invalid counts array. "):
            Lightcurve([1], [3, 4])

    def test_single_time_no_dt_lightcurve(self):
        with pytest.warns(UserWarning, match="Only one time bin and no dt specified. "):
            lc = Lightcurve([1], [2])
        assert lc.dt == 1

    def test_single_time_with_dt_lightcurve(self):
        lc = Lightcurve([1], [2], dt=5)
        assert lc.dt == 5

    @pytest.mark.skipif("not _IS_WINDOWS")
    def test_warn_on_windows(self):
        with pytest.warns(UserWarning) as record:
            _ = Lightcurve(self.lc.time, self.lc.counts, gti=self.lc.gti)
        assert np.any(["On Windows, the size of an integer" in r.message.args[0] for r in record])

    @pytest.mark.skipif("_IS_WINDOWS")
    def test_warn_on_windows_monkeypatching_elsewhere(self, monkeypatch):
        monkeypatch.setattr(os, "name", "nt")
        with pytest.warns(UserWarning) as record:
            _ = Lightcurve(self.lc.time, self.lc.counts, gti=self.lc.gti)

        assert np.any(["On Windows, the size of an integer" in r.message.args[0] for r in record])

    def test_warn_wrong_keywords(self):
        lc = copy.deepcopy(self.lc)
        with pytest.warns(UserWarning) as record:
            _ = Lightcurve(lc.time, lc.counts, gti=lc.gti, bubu="settete")
        assert np.any(["Unrecognized keywords:" in r.message.args[0] for r in record])

    def test_time(self):
        lc = copy.deepcopy(self.lc)
        assert lc._bin_lo is None
        # When I call bin_lo, _bin_lo gets set
        _ = lc.bin_lo
        assert lc._bin_lo is not None

        # When I set time, _bin_lo gets deleted.
        lc.time = lc.time / 10
        assert lc._bin_lo is None
        _ = lc.bin_lo
        assert lc._bin_lo is not None

    def test_make_all_none(self):
        lc = copy.deepcopy(self.lc)
        lc.time = None
        assert lc.counts is None
        assert lc._counts is None

    def test_lightcurve_from_astropy_time(self):
        time = Time([57483, 57484], format="mjd")
        counts = np.array([2, 2])
        lc = Lightcurve(time, counts)
        assert lc.dt == 86400
        assert np.allclose(lc.counts, counts)

    def test_time_is_quantity_or_astropy_time(self):
        counts = [34, 21.425]
        times = np.array([57000, 58000])

        times_q = (times - times[0]) * u.d
        times_t = Time(times, format="mjd")

        lc_q = Lightcurve(time=times_q, counts=counts, mjdref=times[0])
        lc_t = Lightcurve(time=times_t, counts=counts)
        assert_allclose(lc_q.time, lc_t.time)

    def test_gti(self):
        lc = copy.deepcopy(self.lc)
        assert lc._mask is None
        _ = lc.mask
        assert lc._mask is not None
        lc.gti = [[0, 1]]
        assert lc._mask is None

    def test_counts_and_countrate(self):
        lc = copy.deepcopy(self.lc)
        # At initialization, _countrate is None and _counts is not.
        assert lc._countrate is None
        assert lc._counts is not None
        assert lc._meancounts is None
        # Now we retrieve meancounts; it gets calculated.
        _ = lc.meancounts
        assert lc._meancounts is not None
        # Now we retrieve countrate, and it gets calculated
        _ = lc.countrate
        assert lc._countrate is not None
        # Now I set counts; countrate gets deleted together with the other
        # statistics.
        lc.counts = np.zeros_like(lc.counts) + 3
        assert lc._countrate is None
        assert lc._meancounts is None
        assert lc._meanrate is None
        # Now I retrieve meanrate. It gets calculated
        _ = lc.meanrate
        assert lc._meanrate is not None
        # Finally, we set count rate and test that the rest has been deleted.
        lc.countrate = np.zeros_like(lc.countrate) + 3
        lc.countrate_err = np.zeros_like(lc.countrate) + 3
        assert lc._counts is None
        assert lc._counts_err is None
        assert lc._meancounts is None
        _ = lc.counts_err
        assert lc._counts_err is not None

    def test_counts_and_countrate_lowmem(self):
        lc = copy.deepcopy(self.lc_lowmem)
        # At initialization, _countrate is None and _counts is not.
        assert lc._countrate is None
        assert lc._counts is not None
        assert lc._meancounts is None
        # Now we retrieve meancounts; it gets calculated.
        _ = lc.meancounts
        assert lc._meancounts is not None
        # Now we retrieve countrate, and it gets calculated but not saved
        # (because low_memory)
        _ = lc.countrate
        assert lc._countrate is None
        _ = lc.countrate_err
        assert lc._countrate_err is None
        # Now I set counts; countrate gets deleted together with the other
        # statistics.
        lc.counts = np.zeros_like(lc.counts) + 3
        assert lc.input_counts
        assert lc._countrate is None
        assert lc._meancounts is None
        assert lc._meanrate is None
        # Now I retrieve meanrate. It gets calculated
        _ = lc.meanrate
        assert lc._meanrate is not None
        # Finally, we set count rate and test that the rest has been deleted,
        # AND input_counts is changed to False.
        lc.countrate = np.zeros_like(lc.countrate) + 3
        assert lc._counts is None
        assert lc._meancounts is None
        assert not lc.input_counts
        _ = lc.counts
        # Now we retrieve counts, and it gets calculated but not saved
        # (because low_memory, and input_counts is now False)
        assert lc._counts is None
        _ = lc.counts_err
        # Now we retrieve counts, and it gets calculated but not saved
        # (because low_memory, and input_counts is now False)
        assert lc._counts_err is None

    def test_counts_err_after_init_poisson(self):
        dt = 0.2
        # Set to 10000 counts per bin. The error bar will be sqrt(10000) = 100 counts per bin
        # Note that poisson_symmetrical_errors returns something different from sqrt(counts)
        lc = Lightcurve(np.arange(10) * dt, np.ones(10) * 10000, dt=dt, err_dist="poisson")
        assert np.allclose(lc.counts_err, 100, rtol=0.1)

    def test_countrate_err_after_init_poisson(self):
        dt = 0.2
        # Set to 10000 counts per bin. The error bar will be sqrt(10000) = 100 counts per bin,
        # which translates to 100 / dt in count rate error.
        # Note that poisson_symmetrical_errors returns something different from sqrt(counts)
        lc = Lightcurve(np.arange(10) * dt, np.ones(10) * 10000, dt=dt, err_dist="poisson")
        assert np.allclose(lc.countrate_err, 100 / dt, rtol=0.1)

    def test_counts_err_after_init_gauss(self):
        dt = 0.2
        # If errors are Gaussian, we set them to 0 by default, so the count rate error should also be 0.
        with pytest.warns(StingrayWarning, match="no error bars"):
            lc = Lightcurve(np.arange(10) * dt, np.ones(10) * 10000, dt=dt, err_dist="gauss")
        assert np.allclose(lc.counts_err, 0)

    def test_countrate_err_after_init_gauss(self):
        dt = 0.2
        # If errors are Gaussian, we set them to 0 by default, so the count rate error should also be 0.
        with pytest.warns(StingrayWarning, match="no error bars"):
            lc = Lightcurve(np.arange(10) * dt, np.ones(10) * 10000, dt=dt, err_dist="gauss")
        assert np.allclose(lc.countrate_err, 0, rtol=0.1)

    @pytest.mark.parametrize("attr", "time,counts,countrate".split(","))
    def test_add_data_to_empty_lightcurve_wrong(self, attr):
        lc0 = Lightcurve()
        lc0.time = [1, 2, 3]
        with pytest.raises(ValueError, match=".*the same shape as the time array"):
            setattr(lc0, attr, [1, 2, 3, 4])

    @pytest.mark.parametrize("attr", "counts,countrate".split(","))
    def test_add_err_data_to_empty_lightcurve_wrong_order(self, attr):
        lc0 = Lightcurve()
        lc0.time = [1, 2, 3]
        with pytest.raises(ValueError, match=f"if the {attr} array is not None"):
            setattr(lc0, attr + "_err", [1, 2, 3])

    @pytest.mark.parametrize("attr", "counts,countrate".split(","))
    def test_add_err_data_to_empty_lightcurve_wrong_size(self, attr):
        lc0 = Lightcurve()
        lc0.time = [1, 2, 3]
        setattr(lc0, attr, [1, 2, 1])
        with pytest.raises(ValueError, match=f"the same shape as the {attr} array"):
            setattr(lc0, attr + "_err", [1, 2, 3, 4])

    @pytest.mark.parametrize("attr", "time,counts,counts_err,countrate,countrate_err".split(","))
    def test_assign_scalar_data(self, attr):
        lc = copy.deepcopy(self.lc)
        # Same shape passes
        setattr(lc, attr, np.zeros_like(lc.time))
        # Different shape doesn't
        with pytest.raises(ValueError, match="at least 1D"):
            setattr(lc, attr, 3)


class TestChunks(object):
    @classmethod
    def setup_class(cls):
        dt = 0.1
        tstart = 0
        tstop = 100
        times = np.arange(tstart, tstop, dt)
        cls.gti = np.array([[tstart - dt / 2, tstop - dt / 2]])
        # Simulate something *clearly* non-constant
        counts = np.random.poisson(10000 + 2000 * np.sin(2 * np.pi * times))

        cls.lc = Lightcurve(times, counts, gti=cls.gti)

    def test_analyze_segments_fvar_fracstep(self):
        start, stop, res = self.lc.analyze_segments(fvar_fun, 20, fraction_step=0.5)
        # excess_variance returns fvar and fvar_err
        fvar, fvar_err = res

        assert np.allclose(start[0], self.gti[0, 0])
        assert np.all(fvar > 0)
        # This must be a clear measurement of fvar
        assert np.all(fvar > fvar_err)

    def test_analyze_segments_nvar_fracstep(self):
        start, stop, res = self.lc.analyze_segments(fvar_fun, 20, fraction_step=0.5)
        # excess_variance returns fvar and fvar_err
        fvar, fvar_err = res
        start, stop, res = self.lc.analyze_segments(nvar_fun, 20, fraction_step=0.5)
        # excess_variance returns fvar and fvar_err
        nevar, nevar_err = res
        assert np.allclose(nevar, fvar**2, rtol=0.01)

    def test_analyze_segments_nvar_fracstep_mean(self):
        start, stop, mean = self.lc.analyze_segments(np.mean, 20, fraction_step=0.5)
        start, stop, res = self.lc.analyze_segments(evar_fun, 20, fraction_step=0.5)
        # excess_variance returns fvar and fvar_err
        evar, evar_err = res
        start, stop, res = self.lc.analyze_segments(nvar_fun, 20, fraction_step=0.5)
        # excess_variance returns fvar and fvar_err
        nevar, nevar_err = res
        assert np.allclose(nevar * mean**2, evar, rtol=0.01)
        assert np.allclose(nevar_err * mean**2, evar_err, rtol=0.01)

    def test_analyze_segments_overlap_stays_in_gtis(self):
        """Ensure overlapping segments do not read into gaps or past the light curve end."""
        time = np.arange(0.5, 512)
        counts = np.full(time.size, 100.0)
        counts[(time > 220) & (time < 280)] = 0.0
        lc = Lightcurve(time, counts, gti=[[0, 220], [280, 500]], dt=1, skip_checks=True)

        _, _, mins = lc.analyze_segments(lambda x: np.min(x.counts), 64, fraction_step=0.5)
        assert mins.size > 0
        assert np.all(mins == 100.0)

        lc.gti = np.array([[0, 220], [280, 512]])
        _, _, mins_end = lc.analyze_segments(lambda x: np.min(x.counts), 64, fraction_step=0.5)
        assert mins_end.size > 0
        assert np.all(mins_end == 100.0)


class TestLightcurve(object):
    @classmethod
    def setup_class(cls):
        cls.times = np.array([1, 2, 3, 4])
        cls.counts = np.array([2, 4, 6, 8])
        cls.counts_err = np.array([0.2, 0.4, 0.6, 0.8])
        cls.bg_counts = np.array([1, 0, 0, 1])
        cls.bg_ratio = np.array([1, 1, 0.5, 1])
        cls.frac_exp = np.array([1, 1, 1, 1])
        cls.dt = 1.0
        cls.gti = np.array([[0.5, 4.5]])

    def test_create(self):
        """
        Demonstrate that we can create a trivial Lightcurve object.
        """
        lc = Lightcurve(self.times, self.counts)

    def test_print(self, capsys):
        lc = Lightcurve(self.times, self.counts, header="TEST")

        print(lc)
        captured = capsys.readouterr()
        assert "header" not in captured.out
        assert "time" in captured.out
        assert "counts" in captured.out

    def test_irregular_time_warning(self):
        """
        Check if inputting an irregularly spaced time iterable throws out
        a warning.
        """
        times = [1, 2, 3, 5, 6]
        counts = [2, 2, 2, 2, 2]
        warn_str = (
            "SIMON says: Bin sizes in input time array aren't equal "
            "throughout! This could cause problems with Fourier "
            "transforms. Please make the input time evenly sampled."
        )

        with pytest.warns(UserWarning, match=warn_str):
            _ = Lightcurve(times, counts)

    def test_gaussian_without_error_bars_warns(self):
        """With ``err_dist="gauss"``, missing error bars give a warning, because the noise is
        assumed to be zero. There is no warning if they are explicitly zero."""
        times, counts = np.arange(5), np.full(5, 2)
        with pytest.warns(StingrayWarning, match="assuming that the data have no noise"):
            Lightcurve(times, counts, dt=1, err_dist="gauss")
        with warnings.catch_warnings():
            warnings.simplefilter("error", StingrayWarning)
            lc = Lightcurve(times, counts, err=np.zeros(5), dt=1, err_dist="gauss")
            lc[1:3]

    def test_slice_keeps_count_rate_errors(self):
        """The error bars of a light curve created from count rates are not lost by slicing."""
        rate, err = np.full(6, 5.0), np.arange(1, 7) / 10
        lc = Lightcurve(np.arange(6) * 2, rate, err=err, dt=2, input_counts=False, err_dist="gauss")
        assert np.allclose(lc[1:4].counts_err, err[1:4] * 2)

    def test_dummy_err_dist_fail(self):
        """
        Check if inputting an irregularly spaced time iterable throws out
        a warning.
        """
        times = [1, 2, 3, 4, 5]
        counts = [2, 2, 2, 2, 2]

        with pytest.raises(StingrayError):
            lc = Lightcurve(times, counts, err_dist="joke")

    def test_invalid_data(self):
        times = [1, 2, 3, 4, 5]
        counts = [2, 2, np.nan, 2, 2]
        counts_err = [1, 2, 3, np.nan, 2]

        with pytest.raises(ValueError, match="Nonfinite values inside GTIs in counts"):
            lc = Lightcurve(times, counts)

        with pytest.raises(ValueError, match="Nonfinite values inside GTIs in err"):
            lc = Lightcurve(times, [2] * 5, err=counts_err)

        with pytest.warns(
            UserWarning, match="There are non-finite points in the data, but they are outside GTIs."
        ):
            lc = Lightcurve(times, counts, gti=[[0.5, 2.5]])

        times[2] = np.inf

        with pytest.raises(ValueError, match="Nonfinite values inside GTIs in time, counts"):
            lc = Lightcurve(times, counts)

    def test_n(self):
        lc = Lightcurve(self.times, self.counts)
        assert lc.n == 4

    def test_analyze_segments(self):
        lc = Lightcurve(self.times, self.counts, gti=self.gti)

        def func(lc):
            return lc.time[0]

        start, stop, res = lc.analyze_segments(func, 2)
        assert start[0] == 0.5
        assert np.allclose(start + lc.dt / 2, res)
        assert np.allclose(stop - start, 2)

    def test_bin_edges(self):
        bin_lo = [0.5, 1.5, 2.5, 3.5]
        bin_hi = [1.5, 2.5, 3.5, 4.5]
        lc = Lightcurve(self.times, self.counts)
        assert np.allclose(lc.bin_lo, bin_lo)
        assert np.allclose(lc.bin_hi, bin_hi)

    def test_lightcurve_from_toa(self):
        lc = Lightcurve.make_lightcurve(self.times, self.dt, use_hist=True, tstart=0.5)
        lc2 = Lightcurve.make_lightcurve(self.times, self.dt, use_hist=False, tstart=0.5)
        assert np.allclose(lc.time, lc2.time)
        assert np.allclose(lc.counts, lc2.counts)

    def test_lightcurve_from_toa_gti(self):
        lc = Lightcurve.make_lightcurve(self.times, self.dt, gti=self.gti)
        lc2 = Lightcurve.make_lightcurve(self.times, self.dt, tstart=0.5, tseg=4.0)
        assert np.allclose(lc.time, lc2.time)
        assert np.allclose(lc.counts, lc2.counts)

    def test_lightcurve_from_toa_quantity(self):
        lc = Lightcurve.make_lightcurve(self.times * u.s, self.dt, use_hist=True, tstart=0.5)
        lc2 = Lightcurve.make_lightcurve(self.times, self.dt, use_hist=False, tstart=0.5)
        assert np.allclose(lc.time, lc2.time)
        assert np.allclose(lc.counts, lc2.counts)

    def test_lightcurve_from_toa_Time(self):
        mjdref = 56789
        mjds = Time(self.times / 86400 + mjdref, format="mjd")

        lc = Lightcurve.make_lightcurve(mjds, self.dt, mjdref=mjdref, use_hist=True, tstart=0.5)
        lc2 = Lightcurve.make_lightcurve(
            self.times, self.dt, use_hist=False, tstart=0.5, mjdref=mjdref
        )
        assert np.allclose(lc.time, lc2.time)
        assert np.allclose(lc.counts, lc2.counts)

    def test_lightcurve_from_toa_halfbin(self):
        lc = Lightcurve.make_lightcurve(self.times + 0.5, self.dt, use_hist=True, tstart=0.5)
        lc2 = Lightcurve.make_lightcurve(self.times + 0.5, self.dt, use_hist=False, tstart=0.5)
        assert np.allclose(lc.time, lc2.time)
        assert np.allclose(lc.counts, lc2.counts)

    def test_lightcurve_from_toa_random_nums(self):
        times = np.random.uniform(0, 10, 1000)
        lc = Lightcurve.make_lightcurve(times, self.dt, use_hist=True, tstart=0.5)
        lc2 = Lightcurve.make_lightcurve(times, self.dt, use_hist=False, tstart=0.5)
        assert np.allclose(lc.time, lc2.time)
        assert np.allclose(lc.counts, lc2.counts)

    def test_tstart(self):
        tstart = 0.0
        lc = Lightcurve.make_lightcurve(self.times, self.dt, tstart=0.0)
        assert lc.tstart == tstart
        assert lc.time[0] == tstart + 0.5 * self.dt

    def test_tseg(self):
        tstart = 0.0
        tseg = 5.0
        lc = Lightcurve.make_lightcurve(self.times, self.dt, tseg=tseg, tstart=tstart)

        assert lc.tseg == tseg
        assert lc.time[-1] - lc.time[0] == tseg - self.dt

    def test_nondivisble_tseg(self):
        """
        If the light curve length input is not divisible by the time
        resolution, the last (fractional) time bin will be dropped.
        """
        tstart = 0.0
        tseg = 5.5
        lc = Lightcurve.make_lightcurve(self.times, self.dt, tseg=tseg, tstart=tstart)
        assert lc.tseg == int(tseg / self.dt)

    def test_correct_timeresolution(self):
        lc = Lightcurve.make_lightcurve(self.times, self.dt)
        assert np.isclose(lc.dt, self.dt)

    def test_bin_correctly(self):
        ncounts = np.array([2, 1, 0, 3])
        tstart = 0.0
        tseg = 4.0

        toa = np.hstack([np.random.uniform(i, i + 1, size=n) for i, n in enumerate(ncounts)])

        dt = 1.0
        lc = Lightcurve.make_lightcurve(toa, dt, tseg=tseg, tstart=tstart)

        assert np.allclose(lc.counts, ncounts)

    def test_countrate(self):
        dt = 0.5
        mean_counts = 2.0
        times = np.arange(0 + dt / 2, 5 - dt / 2, dt)
        counts = np.zeros_like(times) + mean_counts
        lc = Lightcurve(times, counts)
        assert np.allclose(lc.countrate, np.zeros_like(counts) + mean_counts / dt)

    def test_input_countrate(self):
        dt = 0.5
        mean_counts = 2.0
        times = np.arange(0 + dt / 2, 5 - dt / 2, dt)
        countrate = np.zeros_like(times) + mean_counts
        lc = Lightcurve(times, countrate, input_counts=False, err_dist="poisson")
        assert np.allclose(lc.counts, np.zeros_like(countrate) + mean_counts * dt)

    def test_meanrate(self):
        times = [0.5, 1.0, 1.5, 2.0]
        counts = [2, 3, 3, 4]
        lc = Lightcurve(times, counts)
        assert lc.meanrate == 6

    @pytest.mark.parametrize("reset", [False, True])
    def test_mean_cache_after_gti_change(self, reset):
        """Changing or clearing GTIs must refresh both cached averages."""
        times = np.arange(4) * 0.5 + 0.25
        first_half = np.array([[0.0, 1.0]])

        lc = Lightcurve(times, [10, 10, 100, 100], dt=0.5, gti=first_half if reset else None)

        before = (10, 20) if reset else (55, 110)
        after = (55, 110) if reset else (10, 20)

        assert (lc.meancounts, lc.meanrate) == before

        lc.gti = None if reset else first_half

        assert (lc.meancounts, lc.meanrate) == after

    def test_meanrate_cache_invalidation_on_update(self):
        times = [0.5, 1.0, 1.5, 2.0]
        lc = Lightcurve(times, [2, 3, 3, 4])
        assert lc.meanrate == 6

        lc.counts = [20, 30, 30, 40]
        assert lc.meanrate == 60

        lc.countrate = [10, 10, 10, 10]
        assert lc.meanrate == 10
        assert lc.to_astropy_table().meta["meanrate"] == 10

    def test_meancounts(self):
        counts = [2, 3, 3, 4]
        lc = Lightcurve(self.times, counts)
        assert lc.meancounts == 3

    def test_lc_gtis(self):
        t = [0.5, 1.5, 2.5, 3.5, 4.5]
        lc = [5, 5, 0, 5, 5]
        gtis = [[0, 2], [3, 5]]
        lc = Lightcurve(t, lc, gti=gtis, dt=1)

        assert lc.meanrate == 5
        assert lc.meancounts == 5

    def test_apply_gtis_tstart_remains_scalar(self):
        # tstart should stay a scalar after apply_gtis, not become a
        # per-bin array (see #1014).
        t = np.arange(0.5, 100.5)
        lc = Lightcurve(t, np.ones(t.size), dt=1, gti=[[0, 40], [60, 100]])
        newlc = lc.apply_gtis(inplace=False)

        assert np.ndim(newlc.tstart) == 0
        assert "tstart" not in newlc.array_attrs()
        assert newlc.tstart == newlc.time[0] - 0.5 * newlc.dt

    def test_creating_lightcurve_raises_type_error_when_input_is_none(self):
        dt = 0.5
        mean_counts = 2.0
        times = np.arange(0 + dt / 2, 5 - dt / 2, dt)
        counts = np.array([None] * times.shape[0])
        with pytest.raises(TypeError):
            lc = Lightcurve(times, counts)

    def test_creating_lightcurve_raises_type_error_when_input_is_inf(self):
        dt = 0.5
        mean_counts = 2.0
        times = np.arange(0 + dt / 2, 5 - dt / 2, dt)
        counts = np.array([np.inf] * times.shape[0])
        with pytest.raises(ValueError):
            lc = Lightcurve(times, counts)

    def test_creating_lightcurve_raises_type_error_when_input_is_nan(self):
        dt = 0.5
        mean_counts = 2.0
        times = np.arange(0 + dt / 2, 5 - dt / 2, dt)
        counts = np.array([np.nan] * times.shape[0])
        with pytest.raises(ValueError):
            lc = Lightcurve(times, counts)

    def test_init_with_diff_array_lengths(self):
        time = [1, 2, 3]
        counts = [2, 2, 2, 2]

        with pytest.raises(StingrayError):
            lc = Lightcurve(time, counts)

    def test_add_with_different_time_arrays(self):
        _times = [1.1, 2.1, 3.1, 4.1, 5.1]
        _counts = [2, 2, 2, 2, 2]
        lc1 = Lightcurve(self.times, self.counts)
        lc2 = Lightcurve(_times, _counts)

        with pytest.warns(UserWarning, match="The good time intervals in the two time series"):
            with pytest.raises(ValueError):
                lc = lc1 + lc2

    @pytest.mark.parametrize(
        "err_dists, operation",
        [
            (("poisson", "poisson"), operator.sub),
            (("poisson", "gauss"), operator.sub),
            (("gauss", "poisson"), operator.sub),
            (("poisson", "gauss"), operator.add),
            (("none", "poisson"), operator.add),
        ],
    )
    def test_operation_gives_gaussian_errors(self, err_dists, operation):
        """The difference of Poisson light curves, and any combination of Poisson and Gaussian
        ones, are Gaussian. The variances sum up, and the Poisson variance is the counts."""
        lcs, variances = [], []
        for err_dist in err_dists:
            err = None if err_dist == "poisson" else self.counts / 5
            variances.append(self.counts if err_dist == "poisson" else err**2)
            lcs.append(Lightcurve(self.times, self.counts, err=err, err_dist=err_dist))
        lc = operation(*lcs)
        assert lc.err_dist == "gauss"
        assert np.allclose(lc.counts, operation(self.counts, self.counts))
        assert np.allclose(lc.counts_err**2, np.sum(variances, axis=0))

    def test_operation_with_invalid_err_dist(self):
        """Light curves whose ``err_dist`` is not a known one cannot be combined."""
        lc = Lightcurve(self.times, self.counts)
        lc.err_dist = "joke"
        with pytest.raises(StingrayError, match="Statistics not recognized"):
            lc + lc

    def test_operation_with_unknown_errors(self):
        """If the error bars of one light curve are unknown, so are those of the result."""
        lc1 = Lightcurve(self.times, self.counts)
        lc2 = Lightcurve(self.times, self.counts, err_dist="none")
        with pytest.warns(UserWarning, match="ightcurves have different statistics"):
            lc = lc1 - lc2
        assert lc.err_dist == "none"
        assert np.all(lc.counts_err == 0)

    def test_add_with_same_gtis(self):
        lc1 = Lightcurve(self.times, self.counts, gti=self.gti)
        lc2 = Lightcurve(self.times, self.counts, gti=self.gti)
        lc = lc1 + lc2
        np.testing.assert_almost_equal(lc.gti, self.gti)

    def test_add_with_different_gtis(self):
        gti = [[0.0, 3.5]]
        lc1 = Lightcurve(self.times, self.counts, gti=self.gti)
        lc2 = Lightcurve(self.times, self.counts, gti=gti)
        with pytest.warns(UserWarning, match="The good time intervals in the two time series"):
            lc = lc1 + lc2
        np.testing.assert_almost_equal(lc.gti, [[0.5, 3.5]])

    def test_add_with_unequal_time_arrays(self):
        _times = [1, 3, 5, 7]

        lc1 = Lightcurve(self.times, self.counts)
        lc2 = Lightcurve(_times, self.counts)

        with pytest.raises(ValueError):
            lc = lc1 + lc2

    def test_add_with_equal_time_arrays(self):
        _counts = [1, 1, 1, 1]

        lc1 = Lightcurve(self.times, self.counts)
        lc2 = Lightcurve(self.times, _counts)

        lc = lc1 + lc2

        assert np.allclose(lc.counts, lc1.counts + lc2.counts)
        assert np.allclose(lc.countrate, lc1.countrate + lc2.countrate)
        assert lc1.mjdref == lc.mjdref

    @pytest.mark.parametrize("inplace", [False, True])
    def test_add_poisson_errors(self, inplace):
        """Adding Poisson light curves gives the same errors as binning the combined photons."""
        rng = np.random.default_rng(1)
        photons1 = np.sort(rng.uniform(0, 100, 150))
        photons2 = np.sort(rng.uniform(0, 100, 150))
        lc1 = Lightcurve.make_lightcurve(photons1, dt=1, tstart=0, tseg=100)
        lc2 = Lightcurve.make_lightcurve(photons2, dt=1, tstart=0, tseg=100)
        expected = Lightcurve.make_lightcurve(
            np.sort(np.concatenate([photons1, photons2])), dt=1, tstart=0, tseg=100
        )

        total = lc1.add(lc2, inplace=inplace) if inplace else lc1 + lc2
        assert total.err_dist == "poisson"
        assert np.allclose(total.counts, expected.counts)
        assert np.allclose(total.counts_err, expected.counts_err)
        assert np.allclose(total.countrate_err, expected.countrate_err)

        # Chaining rebin() on the summed light curve must keep Poisson errors too
        expected_rebinned = expected.rebin(10)
        total_rebinned = total.rebin(10)
        assert np.allclose(total_rebinned.counts_err, expected_rebinned.counts_err)

    def test_add_keeps_input_errors(self):
        """Error bars given by the user are still added in quadrature."""
        lc1 = Lightcurve(self.times, [1, 0, 2, 3], err=[2.0] * 4, dt=1)
        lc2 = Lightcurve(self.times, [0, 1, 1, 0], err=[3.0] * 4, dt=1)
        total = lc1 + lc2
        assert np.allclose(total.counts_err, np.sqrt(13))

    def test_sub_with_diff_time_arrays(self):
        _times = [1.1, 2.1, 3.1, 4.1, 5.1]
        _counts = [2, 2, 2, 2, 2]

        lc1 = Lightcurve(self.times, self.counts)
        lc2 = Lightcurve(_times, _counts)

        with pytest.warns(UserWarning, match="The good time intervals in the two time series"):
            with pytest.raises(ValueError):
                _ = lc1 - lc2

    def test_subtraction(self):
        _counts = [3, 4, 5, 6]

        lc1 = Lightcurve(self.times, self.counts)
        lc2 = Lightcurve(self.times, _counts)

        lc = lc2 - lc1

        expected_counts = np.array([1, 0, -1, -2])
        assert np.allclose(lc.counts, expected_counts)
        assert lc1.mjdref == lc.mjdref

    @pytest.mark.filterwarnings("ignore:The good time intervals:UserWarning")
    @pytest.mark.parametrize(
        "operation, inplace_operation, method",
        [(operator.add, operator.iadd, "add"), (operator.sub, operator.isub, "sub")],
    )
    @pytest.mark.parametrize("err_dist", ["poisson", "gauss"])
    def test_inplace_operations(self, operation, inplace_operation, method, err_dist):
        """``lc1 += lc2`` and ``lc1.add(lc2)`` give the same data, errors and statistics as
        ``lc1 + lc2``, also if the GTIs differ. The in-place version modifies ``lc1`` itself."""
        err = None if err_dist == "poisson" else self.counts / 5
        lc1 = Lightcurve(self.times, self.counts, bg_counts=self.bg_counts, mission="nustar")
        lc2 = Lightcurve(self.times, self.counts + 1, err=err, err_dist=err_dist, gti=[[0.5, 3.5]])

        expected = operation(lc1, lc2)
        from_method = getattr(lc1, method)(lc2)
        assert from_method is not lc1

        in_place = inplace_operation(lc1, lc2)
        assert in_place is lc1
        assert lc1.mission == "nustar"

        for lc in (from_method, in_place):
            assert lc.err_dist == expected.err_dist
            assert lc.bg_counts is None
            for attr in ["time", "counts", "counts_err", "countrate", "countrate_err", "gti"]:
                assert np.allclose(getattr(lc, attr), getattr(expected, attr))

    def test_add_with_unsupported_options(self):
        """The options of ``add`` that make no sense for light curves are not silently ignored."""
        lc = Lightcurve(self.times, self.counts)
        with pytest.raises(ValueError, match="not supported by Lightcurve"):
            lc.add(lc, operated_attrs=["counts"])
        with pytest.raises(ValueError, match="not supported by Lightcurve"):
            lc.add(lc, error_operation=np.add)

    def test_negation(self):
        """Adding the negative of a light curve is the same as subtracting it."""
        lc = Lightcurve(self.times, self.counts)

        _lc = lc + (-lc)

        assert not np.any(_lc.counts)
        assert _lc.err_dist == (-lc).err_dist == "gauss"
        assert np.allclose(_lc.counts_err, (lc - lc).counts_err)
        assert _lc.mjdref == lc.mjdref

    def test_len_function(self):
        lc = Lightcurve(self.times, self.counts)

        assert len(lc) == 4

    def test_indexing_with_unexpected_type(self):
        lc = Lightcurve(self.times, self.counts)

        with pytest.raises(IndexError):
            count = lc["first"]

    def test_indexing(self):
        lc = Lightcurve(self.times, self.counts)

        assert lc[0] == 2
        assert lc[1] == 4
        assert lc[3] == 8

    def test_slicing(self):
        lc = Lightcurve(
            self.times,
            self.counts,
            dt=self.dt,
            gti=self.gti,
            err=self.counts / 10,
            err_dist="poisson",
        )
        assert np.allclose(lc[1:3].counts, np.array([4, 6]))
        assert np.allclose(lc[:2].counts, np.array([2, 4]))
        assert np.allclose(lc[:2].gti, [[0.5, 2.5]])
        assert np.allclose(lc[2:].counts, np.array([6, 8]))
        assert np.allclose(lc[2:].gti, [[2.5, 4.5]])
        assert np.allclose(lc[:].counts, np.array([2, 4, 6, 8]))
        assert np.allclose(lc[::2].gti, [[0.5, 1.5], [2.5, 3.5]])
        assert np.allclose(lc[:].gti, lc.gti)
        assert lc[:].mjdref == lc.mjdref
        assert lc[::2].n == 2
        assert np.allclose(lc[1:3].counts_err, np.array([0.4, 0.6]))
        assert np.allclose(lc[:2].counts_err, np.array([0.2, 0.4]))
        assert np.allclose(lc[2:].counts_err, np.array([0.6, 0.8]))
        assert np.allclose(lc[:].counts_err, np.array([0.2, 0.4, 0.6, 0.8]))
        assert lc[:].err_dist == lc.err_dist

    @pytest.mark.parametrize(
        "operation",
        [
            lambda lc: lc.rebin(2),
            lambda lc: lc + lc,
            lambda lc: lc - lc,
            lambda lc: -lc,
            lambda lc: lc[:2].join(lc[2:]),
        ],
    )
    def test_operations_keep_gauss_err_dist(self, operation):
        """Light curves built by rebin, join and arithmetic keep Gaussian statistics,
        so power spectra of the result are not normalized as if the data were Poisson."""
        lc = Lightcurve(self.times, self.counts, err=self.counts / 10, dt=self.dt, err_dist="gauss")
        assert operation(lc).err_dist == "gauss"

    def test_slicing_out_of_range(self):
        """Slice bounds beyond the light curve are clipped, as in numpy."""
        lc = Lightcurve(self.times, self.counts, dt=self.dt, gti=self.gti)
        assert np.allclose(lc[2:100].counts, [6, 8])
        assert np.allclose(lc[2:100].gti, [[2.5, 4.5]])
        assert np.allclose(lc[-100:2].counts, [2, 4])

    def test_index(self):
        lc = Lightcurve(self.times, self.counts)

        index = 1
        index_np32, index_np64 = np.int32(index), np.int64(index)
        assert lc[index] == lc[index_np32] == lc[index_np64]

    def test_join_with_different_dt(self):
        _times = [5, 5.5, 6]
        _counts = [2, 2, 2]

        lc1 = Lightcurve(self.times, self.counts)
        lc2 = Lightcurve(_times, _counts)

        with pytest.warns(UserWarning) as record:
            lc1.join(lc2)
        assert np.any(["different bin widths" in str(r.message) for r in record])

    def test_join_with_different_mjdref(self):
        shift = 86400.0  # day
        lc1 = Lightcurve(self.times + shift, self.counts, gti=self.gti + shift, mjdref=57000)
        lc2 = Lightcurve(self.times, self.counts, gti=self.gti, mjdref=57001)

        with pytest.warns(UserWarning) as record:
            newlc = lc1.join(lc2)
        assert np.any(
            ["MJDref is different in the two light curves" in r.message.args[0] for r in record]
        )
        assert np.any(
            [
                "The two light curves have overlapping time ranges" in r.message.args[0]
                for r in record
            ]
        )
        # The join operation *averages* the overlapping arrays
        assert np.allclose(newlc.counts, lc1.counts)

    def test_sum_with_different_mjdref(self):
        shift = 86400.0  # day
        lc1 = Lightcurve(self.times + shift, self.counts, gti=self.gti + shift, mjdref=57000)
        lc2 = Lightcurve(self.times, self.counts, gti=self.gti, mjdref=57001)
        with pytest.warns(UserWarning) as record:
            newlc = lc1 + lc2
        assert np.any(["MJDref" in r.message.args[0] for r in record])

        assert np.allclose(newlc.counts, lc1.counts * 2)

    def test_subtract_with_different_mjdref(self):
        shift = 86400.0  # day
        lc1 = Lightcurve(self.times + shift, self.counts, gti=self.gti + shift, mjdref=57000)
        lc2 = Lightcurve(self.times, self.counts, gti=self.gti, mjdref=57001)
        with pytest.warns(UserWarning) as record:
            newlc = lc1 - lc2
        assert np.any(["MJDref" in r.message.args[0] for r in record])

        assert np.allclose(newlc.counts, 0)

    def test_concatenate(self):
        time0 = [1, 2, 3, 4]
        time1 = [5, 6, 7, 8, 9]
        count0 = [10, 20, 30, 40]
        count1 = [50, 60, 70, 80, 90]
        gti0 = [[0.5, 4.5]]
        gti1 = [[4.5, 9.5]]
        lc0 = Lightcurve(time0, counts=count0, err=np.asanyarray(count0) / 2, dt=1, gti=gti0)
        lc1 = Lightcurve(time1, counts=count1, dt=1, gti=gti1)
        lc = lc0.concatenate(lc1)
        assert np.allclose(lc.counts, count0 + count1)
        assert np.allclose(lc.counts_err, np.append(lc0.counts_err, lc1.counts_err))
        assert np.allclose(lc.time, time0 + time1)
        assert np.allclose(lc.gti, [[0.5, 9.5]])

    def test_concatenate_different_err_dist(self):
        """Concatenating Poisson and Gaussian light curves gives a Gaussian one. The variance is
        the number of counts in the Poisson bins, and the squared error bar in the others."""
        kwargs = dict(dt=1, err_dist="gauss")
        lcs = [
            Lightcurve([1, 2], [100, 36], gti=[[0.5, 2.5]], dt=1),
            Lightcurve([4, 5], [100, 36], err=[3, 2], gti=[[3.5, 5.5]], **kwargs),
            Lightcurve([7, 8], [100, 36], err=[5, 4], gti=[[6.5, 8.5]], **kwargs),
        ]
        lc = lcs[0].concatenate(lcs[1:])
        assert lc.err_dist == "gauss"
        assert np.allclose(lc.counts, [100, 36] * 3)
        assert np.allclose(lc.counts_err**2, [100, 36, 9, 4, 25, 16])

    @pytest.mark.parametrize(
        "attr", ["counts_err", "countrate", "countrate_err", "bin_lo", "mask", "meancounts"]
    )
    def test_concatenate_after_reading_attribute(self, attr):
        """Attributes that are calculated when they are read for the first time do not change
        the result, if they were read in only one of the light curves."""
        lc0 = Lightcurve([1, 2], [100, 36], gti=[[0.5, 2.5]], dt=1)
        lc1 = Lightcurve([4, 5], [100, 36], gti=[[3.5, 5.5]], dt=1)
        expected = getattr(copy.deepcopy(lc0).concatenate(copy.deepcopy(lc1)), attr)

        getattr(lc0, attr)
        assert np.allclose(getattr(lc0.concatenate(lc1), attr), expected)

    def test_concatenate_touching_in_any_order(self):
        """Light curves that touch each other can be concatenated in any order."""
        lcs = [Lightcurve([t, t + 1], [t, t], gti=[[t - 0.5, t + 1.5]], dt=1) for t in (1, 3, 5)]
        lc = lcs[0].concatenate([lcs[2], lcs[1]])
        assert np.array_equal(lc.time, [1, 2, 3, 4, 5, 6])
        assert np.array_equal(lc.counts, [1, 1, 3, 3, 5, 5])
        assert np.array_equal(lc.gti, [[0.5, 6.5]])

    def test_concatenate_counts_and_rates(self):
        """Light curves created from counts and from count rates can be concatenated."""
        lc0 = Lightcurve([1, 3], [100, 36], gti=[[0, 4]], dt=2)
        lc1 = Lightcurve(
            [7, 9], [50, 18], err=[2, 1], input_counts=False, gti=[[6, 10]], dt=2, err_dist="gauss"
        )
        lc = lc0.concatenate(lc1)
        assert np.allclose(lc.counts, [100, 36, 100, 36])
        assert np.allclose(lc.countrate, [50, 18, 50, 18])
        assert np.allclose(lc.counts_err**2, [100, 36, 16, 4])

    def test_join_disjoint_time_arrays(self):
        _times = [5, 6, 7, 8]
        _counts = [2, 2, 2, 2]

        lc1 = Lightcurve(self.times, self.counts)
        lc2 = Lightcurve(_times, _counts)

        lc = lc1.join(lc2)

        assert len(lc.counts) == len(lc.time) == 8
        assert np.allclose(lc.counts[4:], 2)
        assert np.allclose(lc.counts[:4], self.counts)
        assert lc.mjdref == lc1.mjdref

    @pytest.mark.filterwarnings("ignore:.*overlapping time ranges:UserWarning")
    @pytest.mark.parametrize("times2", [[4, 5], [2, 4]])
    def test_join_in_gap_is_sorted(self, times2):
        """If a light curve falls in a gap of the other, with or without overlap, the times of the
        joined light curve are in order, and counts and errors follow them."""
        lcs = []
        for times in np.array([1, 2, 7, 8]), np.array(times2):
            gti = np.transpose([times - 0.5, times + 0.5])
            lcs.append(Lightcurve(times, 10 * times, err=times, gti=gti, dt=1, err_dist="gauss"))
        lc = lcs[0].join(lcs[1])

        times = np.union1d(lcs[0].time, lcs[1].time)
        overlap = np.isin(times, np.intersect1d(lcs[0].time, lcs[1].time))
        assert np.array_equal(lc.time, times)
        assert np.allclose(lc.counts, 10 * times)
        assert np.allclose(lc.counts_err, np.where(overlap, times / np.sqrt(2), times))

    def test_join_overlapping_time_arrays(self):
        _times = [3, 4, 5, 6]
        _counts = [4, 4, 4, 4]

        lc1 = Lightcurve(self.times, self.counts)
        lc2 = Lightcurve(_times, _counts)

        with pytest.warns(UserWarning, match="overlapping time ranges"):
            lc = lc1.join(lc2)

        assert len(lc.counts) == len(lc.time) == 6
        assert np.allclose(lc.counts, np.array([2, 4, 5, 6, 4, 4]))

    @pytest.mark.parametrize(
        "err_dists", [("poisson", "poisson"), ("gauss", "gauss"), ("poisson", "gauss")]
    )
    def test_join_overlapping_errors(self, err_dists):
        """Where light curves overlap, the average of the counts is not Poisson, and its variance
        is a quarter of the summed variances. Elsewhere, each bin keeps its own variance."""
        lcs, variances = [], []
        for times, counts, err_dist in zip([[1, 2, 3], [2, 3, 4]], [100.0, 36.0], err_dists):
            err = None if err_dist == "poisson" else np.full(3, 5.0)
            variances.append(counts if err_dist == "poisson" else 25.0)
            lcs.append(Lightcurve(times, np.full(3, counts), err=err, err_dist=err_dist, dt=1))

        with pytest.warns(UserWarning, match="overlapping time ranges"):
            lc = lcs[0].join(lcs[1])

        average = sum(variances) / 4
        assert lc.err_dist == "gauss"
        assert np.allclose(lc.counts, [100, 68, 68, 36])
        assert np.allclose(lc.counts_err**2, [variances[0], average, average, variances[1]])

    def test_join_different_err_dist_disjoint_times(self):
        """A Poisson and a Gaussian light curve join into a Gaussian one. The variance is the
        number of counts in the Poisson bins, and the squared error bar in the others."""
        lc1 = Lightcurve(self.times, self.counts, dt=1)
        lc2 = Lightcurve(self.times + 4, self.counts, err=self.counts / 5, dt=1, err_dist="gauss")

        lc = lc1.join(lc2)

        assert lc.err_dist == "gauss"
        assert np.allclose(lc.counts_err**2, np.append(self.counts, (self.counts / 5) ** 2))

    def test_join_different_err_dist_overlapping_times(self):
        """The errors are set to zero if those of one of the light curves are unknown."""
        _times = [3, 4, 5, 6]
        _counts = [4, 4, 4, 4]

        lc1 = Lightcurve(self.times, self.counts, err_dist="poisson")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc2 = Lightcurve(_times, _counts, err_dist="none")

        with pytest.warns(UserWarning) as record:
            lc3 = lc1.join(lc2)
            assert np.any(["We are setting the errors to zero" in str(r.message) for r in record])
        assert np.allclose(lc3.counts_err, np.zeros_like(lc3.time))
        assert lc3.err_dist == "none"

    def test_truncate_by_index(self):
        lc = Lightcurve(
            self.times,
            self.counts,
            err=self.counts_err,
            gti=self.gti,
            dt=self.dt,
            bg_counts=self.bg_counts,
            frac_exp=self.frac_exp,
            bg_ratio=self.bg_ratio,
        )

        lc1 = lc.truncate(start=1)
        assert np.allclose(lc1.time, np.array([2, 3, 4]))
        assert np.allclose(lc1.counts, np.array([4, 6, 8]))
        assert np.allclose(lc1.countrate, np.array([4, 6, 8]))
        assert np.allclose(lc1.bg_counts, np.array([0, 0, 1]))
        assert np.allclose(lc1.bg_ratio, np.array([1, 0.5, 1]))
        assert np.allclose(lc1.frac_exp, np.array([1, 1, 1]))
        np.testing.assert_almost_equal(lc1.gti[0][0], 1.5)
        assert lc1.mjdref == lc.mjdref
        assert lc1.tstart == 1.5
        assert lc1.tseg == 3
        assert lc1.n == 3

        lc2 = lc.truncate(stop=2)
        assert np.allclose(lc2.time, np.array([1, 2]))
        assert np.allclose(lc2.counts, np.array([2, 4]))
        assert np.allclose(lc2.countrate, np.array([2, 4]))
        assert np.allclose(lc2.bg_counts, np.array([1, 0]))
        assert np.allclose(lc2.bg_ratio, np.array([1, 1]))
        assert np.allclose(lc2.frac_exp, np.array([1, 1]))
        np.testing.assert_almost_equal(lc2.gti[-1][-1], 2.5)
        assert lc2.mjdref == lc.mjdref
        assert lc2.n == 2

        assert lc2.tstart == lc.tstart
        assert lc2.tseg == 2

    def test_truncate_by_time_stop_less_than_start(self):
        lc = Lightcurve(self.times, self.counts)

        with pytest.raises(ValueError):
            lc1 = lc.truncate(start=2, stop=1, method="time")

    def test_truncate_fails_with_incorrect_method(self):
        lc = Lightcurve(self.times, self.counts)
        with pytest.raises(ValueError):
            lc1 = lc.truncate(start=1, method="wrong")

    def test_truncate_by_time(self):
        lc = Lightcurve(self.times, self.counts, err=self.counts_err, gti=self.gti)
        # make sure they are initialized
        lc.meancounts, lc.meanrate, lc.n

        lc1 = lc.truncate(start=1, method="time")
        assert np.allclose(lc1.time, np.array([1, 2, 3, 4]))
        assert np.allclose(lc1.counts, np.array([2, 4, 6, 8]))
        assert np.allclose(lc1.counts_err, np.array([0.2, 0.4, 0.6, 0.8]))
        assert np.allclose(lc1.countrate, np.array([2, 4, 6, 8]))
        np.testing.assert_almost_equal(lc1.gti[0][0], 0.5)
        assert lc1.mjdref == lc.mjdref
        assert lc1.tstart == 0.5
        assert lc1.tseg == 4.0
        assert lc1.meancounts == 5
        assert lc1.meanrate == 5
        assert lc1.n == 4

        lc2 = lc.truncate(stop=3, method="time")
        assert np.allclose(lc2.time, np.array([1, 2]))
        assert np.allclose(lc2.counts, np.array([2, 4]))
        assert np.allclose(lc2.counts_err, np.array([0.2, 0.4]))
        assert np.allclose(lc2.countrate, np.array([2, 4]))
        np.testing.assert_almost_equal(lc2.gti[-1][-1], 2.5)
        assert lc2.mjdref == lc.mjdref
        assert lc2.tstart == 0.5
        assert lc2.tseg == 2
        assert lc2.meancounts == 3
        assert lc2.meanrate == 3
        assert lc2.n == 2

    def test_split_with_two_segments(self):
        test_time = np.array([1, 2, 3, 6, 7, 8])
        test_counts = np.random.rand(len(test_time))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc_test = Lightcurve(test_time, test_counts)
        slc = lc_test.split(1.5)

        assert len(slc) == 2

    def test_split_has_correct_data_points(self):
        test_time = np.array([1, 2, 3, 6, 7, 8])
        test_counts = np.random.rand(len(test_time))
        test_bg_counts = np.random.rand(len(test_time))
        test_bg_ratio = np.random.rand(len(test_time))
        test_frac_exp = np.random.rand(len(test_time))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc_test = Lightcurve(
                test_time,
                test_counts,
                bg_counts=test_bg_counts,
                bg_ratio=test_bg_ratio,
                frac_exp=test_frac_exp,
            )
        slc = lc_test.split(1.5)

        assert np.allclose(slc[0].time, [1, 2, 3])
        assert np.allclose(slc[1].time, [6, 7, 8])
        assert np.allclose(slc[0].counts, test_counts[:3])
        assert np.allclose(slc[1].counts, test_counts[3:])
        assert np.allclose(slc[0].bg_counts, test_bg_counts[:3])
        assert np.allclose(slc[1].bg_counts, test_bg_counts[3:])
        assert np.allclose(slc[0].bg_ratio, test_bg_ratio[:3])
        assert np.allclose(slc[1].bg_ratio, test_bg_ratio[3:])
        assert np.allclose(slc[0].frac_exp, test_frac_exp[:3])
        assert np.allclose(slc[1].frac_exp, test_frac_exp[3:])

    def test_split_with_three_segments(self):
        test_time = np.array([1, 2, 3, 6, 7, 8, 10, 11, 12])
        test_counts = np.random.rand(len(test_time))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc_test = Lightcurve(test_time, test_counts)
        slc = lc_test.split(1.5)

        assert len(slc) == 3

    def test_threeway_split_has_correct_data_points(self):
        test_time = np.array([1, 2, 3, 6, 7, 8, 10, 11, 12])
        test_counts = np.random.rand(len(test_time))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc_test = Lightcurve(test_time, test_counts)
        slc = lc_test.split(1.5)

        assert np.allclose(slc[0].time, [1, 2, 3])
        assert np.allclose(slc[1].time, [6, 7, 8])
        assert np.allclose(slc[2].time, [10, 11, 12])
        assert np.allclose(slc[0].counts, test_counts[:3])
        assert np.allclose(slc[1].counts, test_counts[3:6])
        assert np.allclose(slc[2].counts, test_counts[6:])

    def test_split_with_gtis(self):
        test_time = np.array([1, 2, 3, 6, 7, 8, 10, 11, 12])
        test_counts = np.random.rand(len(test_time))
        gti = [[0, 4], [9, 13]]
        lc_test = Lightcurve(test_time, test_counts, gti=gti)
        slc = lc_test.split(1.5)

        assert np.allclose(slc[0].time, [1, 2, 3])
        assert np.allclose(slc[1].time, [10, 11, 12])
        assert np.allclose(slc[0].counts, test_counts[:3])
        assert np.allclose(slc[1].counts, test_counts[6:])

    def test_consecutive_gaps(self):
        test_time = np.array([1, 2, 3, 6, 9, 10, 11])
        test_counts = np.random.rand(len(test_time))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc_test = Lightcurve(test_time, test_counts)
        slc = lc_test.split(1.5, min_points=2)

        assert np.allclose(slc[0].time, [1, 2, 3])
        assert np.allclose(slc[1].time, [9, 10, 11])
        assert np.allclose(slc[0].counts, test_counts[:3])
        assert np.allclose(slc[1].counts, test_counts[4:])

    def test_sort(self):
        _times = [2, 1, 3, 4]
        _counts = [40, 10, 20, 5]
        _counts_err = [4, 1, 2, 0.5]
        _frac_exp = [1, 0.8, 0.6, 0.9]
        _bg_counts = [1, 3, 2, 1]
        _bg_ratio = [0.5, 1, 1, 0.4]

        lc = Lightcurve(
            _times,
            _counts,
            err=_counts_err,
            frac_exp=_frac_exp,
            mjdref=57000,
            bg_counts=_bg_counts,
            bg_ratio=_bg_ratio,
        )
        mjdref = lc.mjdref

        lc_new = lc.sort()

        assert np.allclose(lc_new.counts_err, np.array([1, 4, 2, 0.5]))
        assert np.allclose(lc_new.counts, np.array([10, 40, 20, 5]))
        assert np.allclose(lc_new.time, np.array([1, 2, 3, 4]))
        assert np.allclose(lc_new.frac_exp, np.array([0.8, 1, 0.6, 0.9]))
        assert np.allclose(lc_new.bg_counts, np.array([3, 1, 2, 1]))
        assert np.allclose(lc_new.bg_ratio, np.array([1, 0.5, 1, 0.4]))
        assert lc_new.mjdref == mjdref

        lc_new = lc.sort(reverse=True)

        assert np.allclose(lc_new.counts, np.array([5, 20, 40, 10]))
        assert np.allclose(lc_new.time, np.array([4, 3, 2, 1]))
        assert np.allclose(lc_new.frac_exp, np.array([0.9, 0.6, 1, 0.8]))
        assert np.allclose(lc_new.bg_counts, np.array([1, 2, 1, 3]))
        assert np.allclose(lc_new.bg_ratio, np.array([0.4, 1, 0.5, 1]))
        assert lc_new.mjdref == mjdref

    def test_sort_counts(self):
        _times = [1, 2, 3, 4]
        _counts = [40, 10, 20, 5]
        _frac_exp = [1, 0.8, 0.6, 0.9]
        _bg_counts = [1, 3, 2, 1]
        _bg_ratio = [0.5, 1, 1, 0.4]

        lc = Lightcurve(
            _times,
            _counts,
            mjdref=57000,
            frac_exp=_frac_exp,
            bg_counts=_bg_counts,
            bg_ratio=_bg_ratio,
        )
        mjdref = lc.mjdref

        lc_new = lc.sort_counts()

        assert np.allclose(lc_new.counts, np.array([5, 10, 20, 40]))
        assert np.allclose(lc_new.time, np.array([4, 2, 3, 1]))
        assert np.allclose(lc_new.frac_exp, np.array([0.9, 0.8, 0.6, 1]))
        assert np.allclose(lc_new.bg_counts, np.array([1, 3, 2, 1]))
        assert np.allclose(lc_new.bg_ratio, np.array([0.4, 1, 1, 0.5]))
        assert lc_new.mjdref == mjdref

        lc_new = lc.sort_counts(reverse=True)

        assert np.allclose(lc_new.counts, np.array([40, 20, 10, 5]))
        assert np.allclose(lc_new.time, np.array([1, 3, 2, 4]))
        assert np.allclose(lc_new.frac_exp, np.array([1, 0.6, 0.8, 0.9]))
        assert np.allclose(lc_new.bg_counts, np.array([1, 2, 3, 1]))
        assert np.allclose(lc_new.bg_ratio, np.array([0.5, 1, 1, 0.4]))
        assert lc_new.mjdref == mjdref

    def test_sort_reverse(self):
        times = np.arange(1000)
        counts = np.random.rand(1000) * 100
        lc = Lightcurve(times, counts)
        lc_1 = lc
        lc_2 = Lightcurve(np.arange(1000, 2000), np.random.rand(1000) * 1000)
        lc_long = lc_1.join(lc_2)  # Or vice-versa
        new_lc_long = lc_long[:]  # Copying into a new object
        assert new_lc_long.n == lc_long.n

    @pytest.mark.skipif("not _HAS_LIGHTKURVE")
    def test_to_lightkurve(self):
        time, counts, counts_err = np.arange(3), np.ones(3), np.zeros(3)
        lc = Lightcurve(time, counts, counts_err)
        lk = lc.to_lightkurve()
        out_time = Time(lc.time / 86400 + lc.mjdref, format="mjd", scale="utc")
        assert_allclose(lk.time.value, out_time.value)
        assert_allclose(lk.flux, counts)
        assert_allclose(lk.flux_err, counts_err)

    @pytest.mark.skipif("not _HAS_LIGHTKURVE", reason="Lightkurve not installed")
    def test_from_lightkurve(self):
        from lightkurve import LightCurve

        time, flux, flux_err = np.arange(3), np.ones(3), np.zeros(3)
        mjdref = 56000
        time = Time(time / 86400 + mjdref, format="mjd", scale="utc")

        # LightCurve wants a time object
        lc = LightCurve(time=time, flux=flux, flux_err=flux_err)
        sr = Lightcurve.from_lightkurve(lc)

        out_time = Time(sr.time / 86400 + sr.mjdref, format="mjd", scale="utc")

        assert_allclose(out_time.value, lc.time.value)
        assert_allclose(sr.counts, lc.flux)
        assert_allclose(sr.counts_err, lc.flux_err)

    @pytest.mark.parametrize(
        ("marker", "expected_color"),
        [
            ("-", "k"),  # No color in the format string: black is the default
            ("--", "k"),  # A line style alone does not change the color
            ("r", "r"),  # A color alone
            ("r--", "r"),  # A color and a line style
            ("C1", "C1"),  # The color-cycle form
        ],
    )
    def test_plot_marker_color(self, marker, expected_color):
        """The color in ``marker`` sets the color of the curve and of its error bars.

        Without a color in ``marker``, both stay black. Matplotlib must not warn
        about a redundant color.
        """
        plt.close("all")
        lc = Lightcurve(np.arange(10.0), np.arange(10) + 5, dt=1, err=np.ones(10))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ax = lc.plot(marker=marker, witherrors=True)
        expected = to_rgba(expected_color)
        assert to_rgba(ax.lines[0].get_color()) == expected
        errorbar = ax.containers[0]
        assert to_rgba(errorbar.lines[2][0].get_edgecolor()[0]) == expected
        plt.close("all")

    @pytest.mark.skipif("not _HAS_LIGHTKURVE", reason="Lightkurve not installed")
    def test_lightkurve_round_trip_with_bin_time_10s(self):
        """Counts and errors survive a to_lightkurve/from_lightkurve round trip with a 10 s bin time.

        The bin time must not be 1 s, because at 1 s multiplying by dt does nothing.
        """
        time = np.arange(5.0, 105.0, 10.0)
        lc = Lightcurve(
            time,
            np.full(time.size, 100.0),
            err=np.full(time.size, 10.0),
            err_dist="gauss",
            dt=10,
            mjdref=55000,
            skip_checks=True,
        )
        back = Lightcurve.from_lightkurve(lc.to_lightkurve())
        assert_allclose(np.asarray(back.counts), lc.counts, rtol=1e-6)
        assert_allclose(np.asarray(back.counts_err), lc.counts_err, rtol=1e-6)

    def test_plot_simple(self):
        plt.close("all")
        lc = Lightcurve(self.times, self.counts)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc.plot()
        assert plt.fignum_exists(1)
        plt.close("all")

    def test_plot_countrate(self):
        plt.close("all")
        lc = Lightcurve(self.times, self.counts, input_counts=False)
        lc.plot(witherrors=True)
        assert plt.fignum_exists("countrate")
        plt.close("all")

    def test_plot_counts(self):
        plt.close("all")
        lc = Lightcurve(self.times, self.counts, input_counts=True)
        lc.plot(witherrors=True)

        assert plt.fignum_exists("counts")
        plt.close("all")

    def test_plot_force_ctrate(self):
        plt.close("all")
        lc = Lightcurve(self.times, self.counts)
        lc.plot(witherrors=True, attr="countrate")

        assert plt.fignum_exists("countrate")
        plt.close("all")

    def test_plot_wrong_label_type(self):
        lc = Lightcurve(self.times, self.counts)

        with pytest.warns(
            UserWarning, match="``labels`` must be an iterable with two labels "
        ) as w:
            lc.plot(labels=123)
        plt.close("all")

    def test_plot_labels_index_error(self):
        lc = Lightcurve(self.times, self.counts)
        with pytest.warns(UserWarning) as w:
            lc.plot(labels=("x"))

            assert np.any(
                ["``labels`` must be an iterable with two labels " in str(wi.message) for wi in w]
            )
        plt.close("all")

    def test_plot_default_filename(self):
        lc = Lightcurve(self.times, self.counts)
        lc.plot(save=True)
        assert os.path.isfile("out.png")
        os.unlink("out.png")
        plt.close("all")

    def test_plot_custom_filename(self):
        lc = Lightcurve(self.times, self.counts)
        lc.plot(save=True, filename="lc.png")
        assert os.path.isfile("lc.png")
        os.unlink("lc.png")
        plt.close("all")

    def test_plot_axis_limits_arg(self):
        lc = Lightcurve(self.times, self.counts)
        lc.plot(axis_limits=[0, 1, 0, 100])
        assert plt.fignum_exists(1)
        plt.close("all")

    def test_plot_title(self):
        lc = Lightcurve(self.times, self.counts)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc.plot(title="Test Lightcurve")
        assert plt.fignum_exists(1)
        plt.close("all")

    def test_read_from_lcurve_1(self):
        fname = "lcurveA.fits"
        with pytest.warns(UserWarning):
            lc = Lightcurve.read(os.path.join(datadir, fname), fmt="hea", skip_checks=True)
        ctrate = 1
        assert np.isclose(lc.countrate[0], ctrate)

    def test_read_from_lcurve_2(self):
        fname = "lcurve_new.fits"
        with pytest.warns(UserWarning):
            lc = Lightcurve.read(os.path.join(datadir, fname), fmt="hea", skip_checks=True)
        ctrate = 0.91

        assert np.isclose(lc.countrate[0], ctrate)
        assert np.isclose(lc.mjdref, 55197.00076601852)

    @pytest.mark.filterwarnings("ignore:WARNING! FITS light curve handling")
    @pytest.mark.filterwarnings("ignore:Assuming that TIMEDEL")
    def test_read_hea_without_error_bars_warns(self):
        """HEASARC files with no error bars are not treated as noiseless, and give a warning."""
        fname = os.path.join(datadir, "lcurve_new.fits")
        with pytest.warns(UserWarning, match="no error bars in the file"):
            lc = Lightcurve.read(fname, fmt="hea", skip_checks=True)
        assert lc.err_dist == "none"
        with pytest.warns(UserWarning, match="assuming Poisson noise"):
            assert lc._gaussian_counts_err() is None

    @pytest.mark.filterwarnings("ignore:WARNING! FITS light curve handling")
    def test_read_hea_err_dist(self):
        """With error bars, or if the user sets ``err_dist``, there is no additional warning."""
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            lc = Lightcurve.read(os.path.join(datadir, "lcurveA.fits"), fmt="hea")
            assert lc.err_dist == "gauss"
            assert np.any(lc.counts_err > 0)
            fname = os.path.join(datadir, "lcurve_new.fits")
            assert Lightcurve.read(fname, fmt="hea", err_dist="poisson").err_dist == "poisson"
        assert not any("error bars" in str(r.message) for r in record)

    @pytest.mark.skipif("not _HAS_YAML")
    def test_io_with_ascii(self):
        lc = Lightcurve(self.times, self.counts)
        with pytest.warns(UserWarning, match=".* output does not serialize the metadata"):
            lc.write("ascii_lc.ecsv", fmt="ascii")
        lc = lc.read("ascii_lc.ecsv", fmt="ascii")
        assert np.allclose(lc.time, self.times)
        assert np.allclose(lc.counts, self.counts)
        os.remove("ascii_lc.ecsv")

    @pytest.mark.parametrize(
        "columns, kwargs, expected",
        [
            (["counts", "counts_err"], {}, "gauss"),
            (["countrate", "countrate_err"], {}, "gauss"),
            (["counts"], {}, "poisson"),
            (["countrate"], {}, "none"),
            (["counts", "counts_err"], {"err_dist": "poisson"}, "poisson"),
            (["counts", "counts_err"], {"err_dist": "none"}, "none"),
        ],
    )
    def test_read_err_dist(self, tmp_path, columns, kwargs, expected):
        """If the file does not specify ``err_dist``, ``read`` uses the value given by the user.
        By default, it is "gauss" if there are error bars."""
        table = Table({"time": np.arange(5.0)})
        for col in columns:
            table[col] = np.full(5, 0.5 if "err" in col else 3.0)
        table.write(tmp_path / "lc.csv", format="ascii.csv")
        lc = Lightcurve.read(tmp_path / "lc.csv", fmt="ascii.csv", **kwargs)
        assert lc.err_dist == expected
        if len(columns) == 2:
            assert np.allclose(getattr(lc, columns[1]), 0.5)

    @pytest.mark.skipif("not _HAS_YAML")
    def test_read_err_dist_from_file(self, tmp_path):
        """The value of ``err_dist`` saved in the file is used, whatever the user says."""
        table = Table({"time": self.times, "counts": self.counts}, meta={"err_dist": "poisson"})
        table.write(tmp_path / "lc.ecsv", format="ascii.ecsv")
        new = Lightcurve.read(tmp_path / "lc.ecsv", fmt="ascii.ecsv", err_dist="gauss")
        assert new.err_dist == "poisson"

    def test_io_with_fits(self):
        lc = Lightcurve(self.times, self.counts)
        with pytest.warns(UserWarning, match=".* output does not serialize the metadata"):
            lc.write("ascii_lc.fits", fmt="fits")
        lc = lc.read("ascii_lc.fits", fmt="fits")
        assert np.allclose(lc.time, self.times)
        assert np.allclose(lc.counts, self.counts)
        os.remove("ascii_lc.fits")

    def test_io_with_pickle(self):
        lc = Lightcurve(self.times, self.counts)
        lc.write("lc.pickle", fmt="pickle")
        with pytest.warns(UserWarning, match="Only read pickle files"):
            lc.read("lc.pickle", fmt="pickle")
        assert np.allclose(lc.time, self.times)
        assert np.allclose(lc.counts, self.counts)
        assert np.allclose(lc.gti, self.gti)
        os.remove("lc.pickle")

    @pytest.mark.skipif("not _H5PY_INSTALLED")
    def test_io_with_hdf5(self):
        lc = Lightcurve(self.times, self.counts)
        lc.write("lc.hdf5", fmt="hdf5")

        data = lc.read("lc.hdf5", fmt="hdf5")
        assert np.allclose(data.time, self.times)
        assert np.allclose(data.counts, self.counts)
        assert np.allclose(data.gti, self.gti)
        os.remove("lc.hdf5")

    def test_split_lc_by_gtis(self):
        times = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        counts = [1, 1, 1, 1, 2, 3, 3, 2, 3, 3]
        bg_counts = [0, 0, 0, 1, 0, 1, 2, 0, 0, 1]
        bg_ratio = [0.1, 0.1, 0.1, 0.2, 0.1, 0.2, 0.2, 0.1, 0.1, 0.2]
        frac_exp = [1, 0.5, 1, 1, 1, 0.5, 0.5, 1, 1, 1]
        gti = [[0.5, 4.5], [5.5, 7.5], [8.5, 9.5]]

        lc = Lightcurve(
            times, counts, gti=gti, bg_counts=bg_counts, bg_ratio=bg_ratio, frac_exp=frac_exp
        )
        list_of_lcs = lc.split_by_gti(min_points=0)
        assert len(list_of_lcs) == 3

        lc0 = list_of_lcs[0]
        lc1 = list_of_lcs[1]
        lc2 = list_of_lcs[2]
        assert np.allclose(lc0.time, [1, 2, 3, 4])
        assert np.allclose(lc1.time, [6, 7])
        assert np.allclose(lc2.time, [9])
        assert np.allclose(lc0.counts, [1, 1, 1, 1])
        assert np.allclose(lc1.counts, [3, 3])
        assert np.allclose(lc1.counts, [3])
        assert np.allclose(lc0.gti, [[0.5, 4.5]])
        assert np.allclose(lc1.gti, [[5.5, 7.5]])
        assert np.allclose(lc2.gti, [[8.5, 9.5]])
        # Check if new attributes are also split accordingly
        assert np.allclose(lc0.bg_counts, [0, 0, 0, 1])
        assert np.allclose(lc1.bg_counts, [1, 2])
        assert np.allclose(lc0.bg_ratio, [0.1, 0.1, 0.1, 0.2])
        assert np.allclose(lc1.bg_ratio, [0.2, 0.2])
        assert np.allclose(lc0.frac_exp, [1, 0.5, 1, 1])
        assert np.allclose(lc1.frac_exp, [0.5, 0.5])

    def test_split_lc_by_gtis_minpoints(self):
        times = [1, 2, 3, 4, 5, 6, 7, 8]
        counts = [1, 1, 1, 1, 2, 3, 3, 2]
        gti = [[0.5, 3.5], [3.5, 5.5], [5.5, 8.5]]
        min_points = 3

        lc = Lightcurve(times, counts, gti=gti)
        list_of_lcs = lc.split_by_gti(min_points=min_points)
        assert len(list_of_lcs) == 2
        lc0 = list_of_lcs[0]
        lc1 = list_of_lcs[1]
        assert np.allclose(lc0.time, [1, 2, 3])
        assert np.allclose(lc1.time, [6, 7, 8])
        assert np.allclose(lc0.counts, [1, 1, 1])
        assert np.allclose(lc1.counts, [3, 3, 2])
        assert lc0.tstart == 0.5
        assert lc0.tseg == 3.0
        assert lc1.tstart == 5.5
        assert lc1.tseg == 3.0

    def test_split_by_gti_gappy_data_preservation_and_metadata(self):
        time = np.array([0.5, 100.5])
        counts = np.array([10.0, 10.0])
        gti = np.array([[0.0, 1.0], [100.0, 101.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc = Lightcurve(time, counts, gti=gti, dt=1.0)
        splits = lc.split_by_gti(min_points=1)

        assert len(splits) == 2
        assert np.allclose(splits[0].time, [0.5])
        assert np.allclose(splits[1].time, [100.5])
        assert np.allclose(splits[0].counts, [10.0])
        assert np.allclose(splits[1].counts, [10.0])
        assert splits[0].tstart == 0.0
        assert splits[0].tseg == 1.0
        assert splits[1].tstart == 100.0
        assert splits[1].tseg == 1.0

    def test_split_single_point_and_empty(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc_single = Lightcurve(time=[10.0], counts=[5.0], dt=1.0)
        splits = lc_single.split(min_gap=1.0, min_points=1)
        assert len(splits) == 1
        assert np.allclose(splits[0].time, [10.0])
        assert np.allclose(splits[0].counts, [5.0])
        assert splits[0].tstart == 9.5
        assert splits[0].tseg == 1.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc_empty = Lightcurve(time=[], counts=[], dt=1.0)
        assert lc_empty.split(min_gap=1.0) == []

    @pytest.mark.parametrize(
        "operation",
        [
            lambda lc: lc,
            lambda lc: lc[20:48],
            lambda lc: lc.truncate(10),
            lambda lc: lc.apply_mask(lc.time >= 20),
            lambda lc: lc.apply_gtis(inplace=False),
            lambda lc: lc.shift(100),
            lambda lc: lc.sort(reverse=True),
            lambda lc: lc.concatenate(lc.shift(100)).shift(1),
        ],
        ids=["create", "slice", "truncate", "mask", "gtis", "shift", "reverse", "concatenate"],
    )
    @pytest.mark.filterwarnings("ignore:Attribute .* is different in the time series")
    def test_tstart_tseg_follow_time_bins(self, operation):
        """``tstart`` and ``tseg`` always describe the current time bins, not the GTIs (#910)."""
        gti = [[24.5, 29.5], [39.5, 44.5]]
        lc = operation(Lightcurve(np.arange(50.0), np.ones(50), gti=gti, dt=1, skip_checks=True))
        assert lc.tstart == lc.time.min() - 0.5
        assert lc.tseg == lc.time.max() - lc.time.min() + 1

    def test_tstart_tseg_follow_new_time_array(self):
        """Assigning a new time array updates ``tstart``, which cannot be set by hand."""
        lc = Lightcurve(self.times, self.counts, dt=1)
        lc.time = lc.time + 100
        assert lc.tstart == 100.5
        with pytest.raises(AttributeError):
            lc.tstart = 0

    def test_tstart_tseg_empty_lightcurve(self):
        """An empty light curve has no start time and no duration."""
        lc = Lightcurve()
        assert lc.tstart is None
        assert lc.tseg is None

    def test_tstart_tseg_are_printed(self):
        """``print(lc)`` still shows ``tstart`` and ``tseg``."""
        text = str(Lightcurve(self.times, self.counts, dt=1))
        assert "tstart " in text
        assert "tseg " in text

    @pytest.mark.parametrize("package", ["pandas", "xarray"])
    def test_tstart_tseg_from_old_objects_are_ignored(self, package):
        """Objects exported by Stingray < 3 contain ``tstart`` and ``tseg``; they are still read."""
        pytest.importorskip(package)
        lc = Lightcurve(self.times, self.counts, dt=1)
        exported = getattr(lc, f"to_{package}")()
        exported.attrs.update({"tstart": -1000.0, "tseg": 1.0})
        back = getattr(Lightcurve, f"from_{package}")(exported)
        assert back.tstart == lc.tstart
        assert back.tseg == lc.tseg

    def test_shift(self):
        times = [1, 2, 3, 4, 5, 6, 7, 8]
        counts = [1, 1, 1, 1, 2, 3, 3, 2]
        lc = Lightcurve(times, counts, input_counts=True, err_dist="poisson")
        lc2 = lc.shift(1)
        assert np.allclose(lc2.time - 1, times)
        assert lc2.tstart == lc.tstart + 1
        lc2 = lc.shift(-1)
        assert np.allclose(lc2.time + 1, times)
        assert lc2.tstart == lc.tstart - 1
        assert np.allclose(lc2.counts, lc.counts)
        assert np.allclose(lc2.countrate, lc.countrate)
        lc = Lightcurve(times, counts, input_counts=False, err_dist="poisson")
        lc2 = lc.shift(1)
        assert np.allclose(lc2.counts, lc.counts)
        assert np.allclose(lc2.countrate, lc.countrate)

    def test_table_roundtrip(self):
        """Test that io methods raise Key Error when
        wrong format is provided.
        """
        N = len(self.times)
        lc = Lightcurve(
            self.times,
            self.counts,
            err=self.counts_err,
            mission="BUBU",
            instr="BABA",
            mjdref=53467.0,
            err_dist="poisson",
        )

        ts = lc.to_astropy_table()
        new_lc = lc.from_astropy_table(ts)
        for attr in ["time", "gti", "counts"]:
            assert np.allclose(getattr(lc, attr), getattr(new_lc, attr))
        for attr in ["mission", "instr", "mjdref"]:
            assert getattr(lc, attr) == getattr(new_lc, attr)

    def test_table_roundtrip_ctrate(self):
        """Test that io methods raise Key Error when
        wrong format is provided.
        """
        N = len(self.times)
        dt = 0.5
        mean_counts = 2.0
        times = np.arange(0 + dt / 2, 5 - dt / 2, dt)
        countrate = np.zeros_like(times) + mean_counts
        err = np.zeros_like(times) + mean_counts / 2

        lc = Lightcurve(
            times,
            countrate,
            err=err,
            mission="BUBU",
            instr="BABA",
            mjdref=53467.0,
            input_counts=False,
            err_dist="poisson",
        )

        ts = lc.to_astropy_table()
        new_lc = Lightcurve.from_astropy_table(ts)
        for attr in ["time", "gti", "countrate"]:
            assert np.allclose(getattr(lc, attr), getattr(new_lc, attr))
        assert np.allclose(new_lc.counts, lc.countrate * lc.dt)
        for attr in ["mission", "instr", "mjdref"]:
            assert getattr(lc, attr) == getattr(new_lc, attr)

    def test_timeseries_roundtrip(self):
        """Test that io methods raise Key Error when
        wrong format is provided.
        """
        N = len(self.times)
        lc = Lightcurve(
            self.times,
            self.counts,
            mission="BUBU",
            instr="BABA",
            mjdref=53467.0,
            err_dist="poisson",
        )

        ts = lc.to_astropy_timeseries()
        new_lc = lc.from_astropy_timeseries(ts)
        for attr in ["time", "gti", "counts"]:
            assert np.allclose(getattr(lc, attr), getattr(new_lc, attr))
        for attr in ["mission", "instr", "mjdref"]:
            assert getattr(lc, attr) == getattr(new_lc, attr)

    def test_timeseries_roundtrip_ctrate(self):
        """Test that io methods raise Key Error when
        wrong format is provided.
        """
        N = len(self.times)
        dt = 0.5
        mean_counts = 2.0
        times = np.arange(0 + dt / 2, 5 - dt / 2, dt)
        countrate = np.zeros_like(times) + mean_counts

        lc = Lightcurve(
            times,
            countrate,
            mission="BUBU",
            instr="BABA",
            mjdref=53467.0,
            input_counts=False,
            err_dist="poisson",
        )

        ts = lc.to_astropy_timeseries()
        new_lc = lc.from_astropy_timeseries(ts)
        for attr in ["time", "gti", "countrate"]:
            assert np.allclose(getattr(lc, attr), getattr(new_lc, attr))
        assert np.allclose(new_lc.counts, lc.countrate * lc.dt)
        for attr in ["mission", "instr", "mjdref"]:
            assert getattr(lc, attr) == getattr(new_lc, attr)

    def test_from_timeseries_bad(self):
        from astropy.time import TimeDelta

        times = TimeDelta(np.arange(10) * u.s)
        ts = TimeSeries(time=times)
        with pytest.raises(ValueError) as excinfo:
            Lightcurve.from_astropy_timeseries(ts)
        assert "Input timeseries must contain at least" in str(excinfo.value)


class TestLightcurveRebin(object):
    @classmethod
    def setup_class(cls):
        dt = 0.0001220703125
        n = 1384132
        mean_counts = 2.0
        times = np.arange(dt / 2, dt / 2 + n * dt, dt)
        counts = np.zeros_like(times) + mean_counts
        cls.lc = Lightcurve(times, counts)

    def test_rebin_even(self):
        dt_new = 2.0
        lc_binned = self.lc.rebin(dt_new)
        assert np.isclose(lc_binned.dt, dt_new)
        counts_test = np.zeros_like(lc_binned.time) + self.lc.counts[0] * dt_new / self.lc.dt
        assert np.allclose(lc_binned.counts, counts_test)

    def test_rebin_even_factor(self):
        f = 200
        dt_new = f * self.lc.dt
        lc_binned = self.lc.rebin(f=f)
        assert np.isclose(dt_new, f * self.lc.dt)
        counts_test = np.zeros_like(lc_binned.time) + self.lc.counts[0] * dt_new / self.lc.dt
        assert np.allclose(lc_binned.counts, counts_test)

    def test_rebin_odd(self):
        dt_new = 1.5
        lc_binned = self.lc.rebin(dt_new)
        assert np.isclose(lc_binned.dt, dt_new)

        counts_test = np.zeros_like(lc_binned.time) + self.lc.counts[0] * dt_new / self.lc.dt
        assert np.allclose(lc_binned.counts, counts_test)

    def test_rebin_odd_factor(self):
        f = 100.5
        dt_new = f * self.lc.dt
        lc_binned = self.lc.rebin(f=f)
        assert np.isclose(dt_new, f * self.lc.dt)
        counts_test = np.zeros_like(lc_binned.time) + self.lc.counts[0] * dt_new / self.lc.dt
        assert np.allclose(lc_binned.counts, counts_test)

    def rebin_several(self, dt):
        lc_binned = self.lc.rebin(dt)
        assert len(lc_binned.time) == len(lc_binned.counts)

    def test_rebin_equal_numbers(self):
        dt_all = [2, 3, np.pi, 5]
        for dt in dt_all:
            self.rebin_several(dt)

    @pytest.mark.parametrize("fracexp_limit", [1, 0.5])
    @pytest.mark.parametrize("method, n_samples", [("sum", 1), ("mean", 20)])
    def test_rebin_poisson_errors(self, method, n_samples, fracexp_limit):
        """Rebinning gives the same Poisson errors as binning the photons directly."""
        photons = np.sort(np.random.default_rng(1).uniform(0, 1000, 500))
        lc = Lightcurve.make_lightcurve(photons, dt=1, tstart=0, tseg=1000)
        expected = Lightcurve.make_lightcurve(photons, dt=20, tstart=0, tseg=1000)

        rebinned = lc.rebin(20, method=method, fracexp_limit=fracexp_limit)
        assert np.allclose(rebinned.counts, expected.counts / n_samples)
        assert np.allclose(rebinned.counts_err, expected.counts_err / n_samples)

    def test_rebin_keeps_input_errors(self):
        """Error bars given by the user are still added in quadrature."""
        lc = Lightcurve(np.arange(6) + 0.5, [1, 0, 2, 3, 1, 0], err=[2.0] * 6, dt=1)
        assert np.allclose(lc.rebin(3).counts_err, np.sqrt(12))

    def test_rebin_with_gtis(self):
        times = np.arange(0, 100, 0.1)

        counts = np.random.normal(100, 0.1, size=times.shape[0])
        gti = [[0, 40], [60, 100]]

        good = create_gti_mask(times, gti)

        counts[np.logical_not(good)] = 0
        lc = Lightcurve(times, counts, gti=gti, skip_checks=True, dt=0.1)
        lc.apply_gtis()

        lc_rebin = lc.rebin(1.0)

        assert (lc_rebin.time[39] - lc_rebin.time[38]) > 1.0

    @pytest.mark.parametrize("method, expected", [("sum", [12, 8]), ("mean", [4, 8])])
    def test_rebin_with_partial_gti_exposure(self, method, expected):
        """Keep bins meeting the exposure threshold across fragmented GTIs."""
        lc = Lightcurve(
            np.arange(0.5, 6),
            [2, 99, 4, 6, 99, 8],
            gti=[[0, 1], [2, 4], [5, 6]],
            dt=1,
        )

        with pytest.raises(ValueError, match="No valid GTIs"):
            lc.rebin(4)

        rebinned = lc.rebin(4, method=method, fracexp_limit=0.25)
        np.testing.assert_allclose(rebinned.time, [2, 6])
        np.testing.assert_allclose(rebinned.counts, expected)
        np.testing.assert_allclose(rebinned.gti, lc.gti)
        np.testing.assert_allclose(rebinned.frac_exp, [0.75, 0.25])
        assert rebinned.err_dist == "gauss"

        filtered = lc.rebin(4, method=method, fracexp_limit=0.5)
        np.testing.assert_allclose(filtered.time, [2])
        np.testing.assert_allclose(filtered.counts, expected[:1])
        np.testing.assert_allclose(filtered.gti, [[0, 1], [2, 4]])

    def test_rebin_splits_native_bin_at_output_boundary(self):
        """Split counts and propagate errors at a non-integer output boundary."""
        lc = Lightcurve([0.5, 1.5, 2.5], [2, 4, 6], err=[1, 2, 3], gti=[[0, 3]], dt=1)

        rebinned = lc.rebin(f=2.5, fracexp_limit=0.19)
        np.testing.assert_allclose(rebinned.time, [1.25, 3.75])
        np.testing.assert_allclose(rebinned.counts, [9, 3])
        np.testing.assert_allclose(rebinned.counts_err, [np.sqrt(7.25), 1.5])

    def test_rebin_partial_exposure_across_missing_input_bins(self):
        """Prorate full-bin counts without allocating bins across a large gap."""
        lc = Lightcurve(
            [0.5, 1000000000.5],
            [8, 4],
            gti=[[0.25, 0.75], [1000000000, 1000000001]],
            dt=1,
            skip_checks=True,
        )

        rebinned = lc.rebin(2, fracexp_limit=0)
        np.testing.assert_array_equal(rebinned.time, [1, 1000000001])
        np.testing.assert_allclose(rebinned.counts, [4, 4])

    def test_rebin_partial_exposure_preserves_exposed_counts(self):
        """Preserve counts already collected during a partial input exposure."""
        lc = Lightcurve(
            [0.5], [8], err=[2], gti=[[0.25, 0.75]], dt=1, frac_exp=[0.5], skip_checks=True
        )

        rebinned = lc.rebin(2, fracexp_limit=0)
        np.testing.assert_allclose(rebinned.counts, [8])
        np.testing.assert_allclose(rebinned.counts_err, [2])
        np.testing.assert_allclose(rebinned.frac_exp, [0.25])

    @pytest.mark.parametrize("frac_exp", [None, [1, 0, 1, 1]])
    def test_rebin_partial_exposure_preserves_rate(self, frac_exp):
        """Retain the exposure needed to recover a constant source rate."""
        lc = Lightcurve(
            [0.5, 1.5, 2.5, 3.5],
            [10, 0, 10, 10],
            gti=[[0, 1], [2, 4]],
            dt=1,
            frac_exp=frac_exp,
        )

        rebinned = lc.rebin(4, fracexp_limit=0.5)
        np.testing.assert_allclose(rebinned.counts, [30])
        np.testing.assert_allclose(rebinned.frac_exp, [0.75])
        np.testing.assert_allclose(rebinned.counts / (rebinned.frac_exp * rebinned.dt), [10])

        rebinned_again = rebinned.rebin(8, fracexp_limit=0.25)
        np.testing.assert_allclose(rebinned_again.counts, [30])
        np.testing.assert_allclose(rebinned_again.frac_exp, [0.375])

    def test_rebin_splits_fractional_input_exposure(self):
        """Distribute exposed counts and errors by good-time overlap at a split."""
        lc = Lightcurve(
            [0.5, 1.5, 2.5],
            [8, 12, 0],
            err=[2, 4, 0],
            gti=[[0.25, 1], [1.25, 3]],
            dt=1,
            frac_exp=[0.5, 0.75, 0],
        )

        rebinned = lc.rebin(1.5, fracexp_limit=0.3)
        np.testing.assert_allclose(rebinned.counts, [12, 8])
        np.testing.assert_allclose(rebinned.counts_err, [np.sqrt(4 + 16 / 9), 8 / 3])
        np.testing.assert_allclose(rebinned.frac_exp, [0.5, 1 / 3])
        np.testing.assert_allclose(rebinned.counts / (rebinned.frac_exp * rebinned.dt), [16, 16])

        filtered = lc.rebin(1.5, fracexp_limit=0.4)
        np.testing.assert_allclose(filtered.time, [0.75])
        np.testing.assert_allclose(filtered.counts, [12])

    def test_lc_baseline(self):
        times = np.arange(0, 100, 0.01)
        counts = np.random.normal(100, 0.1, len(times)) + 0.001 * times
        gti = [[-0.005, 50.005], [59.005, 100.005]]
        good = create_gti_mask(times, gti)
        counts[np.logical_not(good)] = 0
        lc = Lightcurve(times, counts, gti=gti)
        baseline = lc.baseline(10000, 0.01)
        assert np.all(lc.counts - baseline < 1)

    def test_lc_baseline_offset(self):
        times = np.arange(0, 100, 0.01)
        input_stdev = 0.1
        counts = np.random.normal(100, input_stdev, len(times)) + 0.001 * times
        gti = [[-0.005, 50.005], [59.005, 100.005]]
        good = create_gti_mask(times, gti)
        counts[np.logical_not(good)] = 0
        lc = Lightcurve(times, counts, gti=gti)
        baseline = lc.baseline(10000, 0.01, offset_correction=True)
        assert np.isclose(np.std(lc.counts - baseline), input_stdev, rtol=0.1)

    def test_lc_baseline_offset_fewbins(self):
        times = np.arange(0, 4, 1)
        input_stdev = 0.1
        counts = np.random.normal(100, input_stdev, len(times)) + 0.001 * times
        gti = [[-0.005, 4.005]]
        lc = Lightcurve(times, counts, gti=gti)
        with pytest.warns(UserWarning, match="Too few bins to perform baseline offset correction"):
            lc.baseline(10000, 0.01, offset_correction=True)

    def test_change_mjdref(self):
        lc_new = self.lc.change_mjdref(57000)
        assert lc_new.mjdref == 57000

    @pytest.mark.parametrize("inplace", [True, False])
    def test_apply_gtis(self, inplace):
        time = np.arange(150)
        count = np.zeros_like(time) + 3
        lc = Lightcurve(time, count, gti=[[-0.5, 150.5]])
        lc.gti = [[-0.5, 2.5], [12.5, 14.5]]
        lc_new = lc.apply_gtis(inplace=inplace)
        if inplace:
            assert lc_new is lc
        assert lc_new.n == 5
        for attr in lc_new.array_attrs():
            assert len(getattr(lc_new, attr)) == 5
        assert np.allclose(lc_new.time, np.array([0, 1, 2, 13, 14]))

        lc_new.gti = [[-0.5, 10.5]]
        lc_new2 = lc_new.apply_gtis(inplace=inplace)
        assert np.allclose(lc_new2.time, np.array([0, 1, 2]))

    @pytest.mark.parametrize("inplace", [True, False])
    def test_apply_gtis_lc_rate(self, inplace):
        dt = 1
        time = np.arange(1, 10, dt)
        countrate = np.zeros_like(time) + 5
        # create the lightcurve from countrare
        lc_rate = Lightcurve(
            time, counts=countrate, input_counts=False, gti=[[-0.5, 10.5]], err_dist="poisson"
        )
        lc_rate.gti = [[-0.5, 2.5]]
        lc_rate_new = lc_rate.apply_gtis(inplace=inplace)
        if inplace:
            assert lc_rate_new is lc_rate
        assert lc_rate_new.n == 2
        for attr in lc_rate_new.array_attrs():
            assert len(getattr(lc_rate_new, attr)) == 2
        assert np.allclose(lc_rate_new.time, np.array([1, 2]))

    def test_eq_operator(self):
        time = [1, 2, 3]
        count1 = [100, 200, 300]
        count2 = [100, 200, 300]
        lc1 = Lightcurve(time, count1)
        lc2 = Lightcurve(time, count2)
        assert lc1 == lc2

    def test_eq_bad_lc(self):
        time = [1, 2, 3]
        count1 = [100, 200, 300]
        count2 = [100, 200, 300]
        lc1 = Lightcurve(time, count1)
        with pytest.raises(ValueError):
            lc1 == count2

    def test_eq_different_times(self):
        time1 = [1, 2, 3]
        time2 = [2, 3, 4]
        count1 = [100, 200, 300]
        count2 = [100, 200, 300]
        lc1 = Lightcurve(time1, count1)
        lc2 = Lightcurve(time2, count2)
        assert not lc1 == lc2

    def test_eq_different_counts(self):
        time = [1, 2, 3, 4]
        count1 = [5, 10, 15, 20]
        count2 = [2, 4, 5, 8]
        lc1 = Lightcurve(time, count1)
        lc2 = Lightcurve(time, count2)
        assert not lc1 == lc2


@pytest.mark.slow
class TestBexvar(object):
    @classmethod
    def setup_class(cls):
        fname_data = os.path.join(datadir, "LightCurve_bexvar.fits")
        lightcurve = Table.read(fname_data, hdu="RATE", format="fits")
        band = 0

        cls.time = lightcurve["TIME"] - lightcurve["TIME"][0]
        cls.time_delta = lightcurve["TIMEDEL"]
        cls.bg_counts = lightcurve["BACK_COUNTS"][:, band]
        cls.src_counts = lightcurve["COUNTS"][:, band]
        cls.bg_ratio = lightcurve["BACKRATIO"]
        cls.frac_exp = lightcurve["FRACEXP"][:, band]

        cls.fname_result = os.path.join(datadir, "bexvar_results_band_0.npy")
        cls.quantile = scipy.stats.norm().cdf([-1])

    @pytest.mark.skipif("not _HAS_ULTRANEST")
    def test_bexvar(self):
        # create lightcurve
        lc = Lightcurve(
            time=self.time,
            counts=self.src_counts,
            bg_counts=self.bg_counts,
            bg_ratio=self.bg_ratio,
            frac_exp=self.frac_exp,
        )

        log_cr_sigma_from_method = lc.bexvar()
        log_cr_sigma_result = np.load(self.fname_result, allow_pickle=True)[1]

        scatt_lo_function = scipy.stats.mstats.mquantiles(log_cr_sigma_from_method, self.quantile)
        scatt_lo_result = scipy.stats.mstats.mquantiles(log_cr_sigma_result, self.quantile)

        # Compares lower 1 sigma quantile of the estimated scatter of the log(count rate) in dex
        assert np.isclose(scatt_lo_function, scatt_lo_result, rtol=0.1)

    def test_bexvar_warns_if_not_poisson(self):
        """``bexvar`` always assumes Poisson counts, and warns if the light curve says otherwise.
        The warning comes before ultranest is needed."""
        counts = np.array([10, 14, 9, 13, 11, 15, 8, 12])
        lc = Lightcurve(np.arange(8), counts, err=np.sqrt(counts), dt=1, err_dist="gauss")
        with pytest.warns(StingrayWarning, match="bexvar assumes Poisson"):
            with contextlib.suppress(ImportError):
                lc.bexvar()

    @pytest.mark.skipif("not _HAS_ULTRANEST")
    def test_bexvar_with_dt_as_array(self):
        # create lightcurve with ``dt`` as an array
        with pytest.warns(UserWarning) as record:
            lc = Lightcurve(
                time=self.time,
                counts=self.src_counts,
                dt=self.time_delta,
                gti=[[self.time[0], self.time[-1]]],
                bg_counts=self.bg_counts,
                bg_ratio=self.bg_ratio,
                frac_exp=self.frac_exp,
                skip_checks=True,
            )
        assert np.any(
            [
                "Some functionalities of Stingray Lightcurve will not work when `dt` is Iterable"
                in str(r.message)
                for r in record
            ]
        )
        # provide time intervals externally to find bexvar
        log_cr_sigma_from_method = lc.bexvar()
        log_cr_sigma_result = np.load(self.fname_result, allow_pickle=True)[1]

        scatt_lo_function = scipy.stats.mstats.mquantiles(log_cr_sigma_from_method, self.quantile)
        scatt_lo_result = scipy.stats.mstats.mquantiles(log_cr_sigma_result, self.quantile)

        # Compares lower 1 sigma quantile of the estimated scatter of the log(count rate) in dex
        assert np.isclose(scatt_lo_function, scatt_lo_result, rtol=0.1)


class TestArraydt(object):
    @classmethod
    def setup_class(cls):
        cls.times = np.array([1, 3, 4, 7])
        # setup dt as an array
        cls.dt = np.array([1, 2, 1, 3])
        cls.counts = np.array([2, 2, 2, 2])
        cls.counts_err = np.array([0.2, 0.2, 0.2, 0.2])
        cls.bg_counts = np.array([1, 0, 0, 1])
        cls.bg_ratio = np.array([1, 1, 0.5, 1])
        cls.frac_exp = np.array([1, 1, 1, 1])
        cls.gti = np.array([[0.5, 7.5]])

    def test_create_with_dt_as_array(self):
        """
        Demonstrate that we can create a Lightcurve object with dt being an array of floats.
        """
        times = np.array([1, 2, 3, 4])
        counts = np.array([2, 2, 2, 2])
        counts_err = np.array([0.2, 0.2, 0.2, 0.2])
        dt = np.array([1.0, 1.0, 1.0, 1.0])
        bg_counts = np.array([1, 0, 0, 1])
        bg_ratio = np.array([1, 1, 0.5, 1])
        frac_exp = np.array([1, 1, 1, 1])
        gti = np.array([[0.5, 4.5]])
        with pytest.warns(UserWarning) as record:
            Lightcurve(
                time=times,
                counts=counts,
                dt=dt,
                err=counts_err,
                gti=gti,
                bg_counts=bg_counts,
                bg_ratio=bg_ratio,
                frac_exp=frac_exp,
            )
            assert np.any(
                [
                    "Some functionalities of Stingray Lightcurve will not work when `dt` is Iterable"
                    in str(r.message)
                    for r in record
                ]
            )

        # demonstrate that we can create a Lightcurve object with dt being an array of floats
        # and without explicitly providing gtis.

        with pytest.warns(UserWarning) as record:
            Lightcurve(
                time=times,
                counts=counts,
                dt=dt,
                err=counts_err,
                bg_counts=bg_counts,
                bg_ratio=bg_ratio,
                frac_exp=frac_exp,
            )
            assert np.any(
                [
                    "Some functionalities of Stingray Lightcurve will not work when `dt` is Iterable"
                    in str(r.message)
                    for r in record
                ]
            )

    def test_warning_when_dt_is_array(self):
        with pytest.warns(UserWarning) as record:
            _ = Lightcurve(time=self.times, counts=self.counts, dt=self.dt)
        assert np.any(
            [
                "Some functionalities of Stingray Lightcurve will not work when `dt` is Iterable"
                in str(r.message)
                for r in record
            ]
        )

    def test_tstart_tseg_when_dt_is_array(self):
        """After truncation, ``tstart`` and ``tseg`` use the widths of the remaining bins."""
        with pytest.warns(UserWarning, match="Some functionalities of Stingray Lightcurve"):
            lc = Lightcurve(
                [1, 3, 6, 10], [1, 1, 1, 1], dt=np.array([1, 2, 4, 4]), skip_checks=True
            )
        lc = lc.truncate(1)
        assert lc.tstart == 2
        assert lc.tseg == 10

    def test_truncate_by_index_when_dt_is_array(self):
        """
        Checks if `truncate_by_index()` works if `dt` is an array.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc = Lightcurve(
                self.times,
                self.counts,
                err=self.counts_err,
                gti=self.gti,
                dt=self.dt,
                bg_counts=self.bg_counts,
                frac_exp=self.frac_exp,
                bg_ratio=self.bg_ratio,
            )

        lc1 = lc.truncate(start=1)
        assert np.allclose(lc1.time, np.array([3, 4, 7]))
        assert np.allclose(lc1.counts, np.array([2, 2, 2]))
        assert np.allclose(lc1.dt, np.array([2, 1, 3]))
        assert np.allclose(lc1.bg_counts, np.array([0, 0, 1]))
        assert np.allclose(lc1.bg_ratio, np.array([1, 0.5, 1]))
        assert np.allclose(lc1.frac_exp, np.array([1, 1, 1]))
        # The first bin left is centered on 3 and is 2 s wide
        np.testing.assert_almost_equal(lc1.gti[0][0], 2)
        assert lc1.mjdref == lc.mjdref

        lc2 = lc.truncate(stop=2)
        assert np.allclose(lc2.time, np.array([1, 3]))
        assert np.allclose(lc2.counts, np.array([2, 2]))
        assert np.allclose(lc2.dt, np.array([1, 2]))
        assert np.allclose(lc2.bg_counts, np.array([1, 0]))
        assert np.allclose(lc2.bg_ratio, np.array([1, 1]))
        assert np.allclose(lc2.frac_exp, np.array([1, 1]))
        # The last bin left is centered on 3 and is 2 s wide
        np.testing.assert_almost_equal(lc2.gti[-1][-1], 4)
        assert lc2.mjdref == lc.mjdref

    def _uneven_lc(self, gti=None):
        """Light curve with contiguous bins of different widths."""
        edges = np.array([0, 1, 4, 7, 12, 13, 16.0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            return Lightcurve(
                (edges[1:] + edges[:-1]) / 2,
                np.arange(6) + 1,
                dt=np.diff(edges),
                gti=gti,
                skip_checks=True,
            )

    @pytest.mark.filterwarnings("ignore:Some functionalities of Stingray Lightcurve")
    @pytest.mark.parametrize(
        "operation, expected",
        [
            (lambda lc: lc.truncate(1, 4), [[1, 12]]),
            (lambda lc: lc[1:4], [[1, 12]]),
            (lambda lc: lc[1:6:2], [[1, 4], [7, 12], [13, 16]]),
        ],
        ids=["truncate", "slice", "slice with step"],
    )
    def test_gtis_are_at_bin_edges_when_dt_is_array(self, operation, expected):
        """GTIs start and stop half a bin from the outer bin centers, using those bins' widths."""
        lc = operation(self._uneven_lc())
        assert np.array_equal(lc.gti, expected)
        assert np.size(lc.dt) == lc.n
        assert np.all(lc.mask)

    @pytest.mark.filterwarnings("ignore:Some functionalities of Stingray Lightcurve")
    def test_split_when_dt_is_array_keeps_all_bins(self):
        """Splitting by GTI or at gaps loses no bins when the bins have different widths."""
        lc0, lc1 = self._uneven_lc(gti=[[0, 4], [12, 16]]).split_by_gti(min_points=1)
        assert np.array_equal(lc0.counts, [1, 2])
        assert np.array_equal(lc1.counts, [5, 6])

        lc = self._uneven_lc()
        lc = lc.apply_mask(np.arange(lc.n) != 2)
        lc0, lc1 = lc.split(3.5)
        assert np.array_equal(lc0.counts, [1, 2])
        assert np.array_equal(lc0.gti, [[0, 4]])
        assert np.array_equal(lc1.counts, [4, 5, 6])
        assert np.array_equal(lc1.gti, [[7, 16]])

    def test_split_has_correct_data_points_when_dt_is_array(self):
        """
        Checks if `split()` works when `dt` is an array.
        """

        test_time = np.array([1, 2, 3, 6, 7, 8])
        test_dt = np.array([1, 1, 1, 3, 1, 1])
        test_counts = np.random.rand(len(test_time))
        test_bg_counts = np.random.rand(len(test_time))
        test_bg_ratio = np.random.rand(len(test_time))
        test_frac_exp = np.random.rand(len(test_time))
        test_gti = np.array([[0.5, 8.5]])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc_test = Lightcurve(
                test_time,
                test_counts,
                bg_counts=test_bg_counts,
                dt=test_dt,
                bg_ratio=test_bg_ratio,
                frac_exp=test_frac_exp,
                gti=test_gti,
            )
        slc = lc_test.split(1.5)

        assert np.allclose(slc[0].time, [1, 2, 3])
        assert np.allclose(slc[1].time, [6, 7, 8])
        assert np.allclose(slc[0].dt, [1, 1, 1])
        assert np.allclose(slc[1].dt, [3, 1, 1])
        assert np.allclose(slc[0].counts, test_counts[:3])
        assert np.allclose(slc[1].counts, test_counts[3:])
        assert np.allclose(slc[0].bg_counts, test_bg_counts[:3])
        assert np.allclose(slc[1].bg_counts, test_bg_counts[3:])
        assert np.allclose(slc[0].bg_ratio, test_bg_ratio[:3])
        assert np.allclose(slc[1].bg_ratio, test_bg_ratio[3:])
        assert np.allclose(slc[0].frac_exp, test_frac_exp[:3])
        assert np.allclose(slc[1].frac_exp, test_frac_exp[3:])

    def test_split_lc_by_gtis_when_dt_is_array(self):
        """
        Checks if `split_by_gti()` works when `dt` is an array.
        """

        times = np.array([1, 2, 3, 5, 7, 8, 10, 11])
        dt = np.array([1, 1, 1, 2, 2, 1, 2, 1])
        counts = np.array([1, 1, 1, 1, 2, 3, 3, 2])
        bg_counts = np.array([0, 0, 0, 1, 0, 1, 2, 0])
        bg_ratio = np.array([0.1, 0.1, 0.1, 0.2, 0.1, 0.2, 0.2, 0.1])
        frac_exp = np.array([1, 0.5, 1, 1, 1, 0.5, 0.5, 1])
        gti = np.array([[0.5, 6], [7.5, 11]])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc = Lightcurve(
                times,
                counts,
                gti=gti,
                dt=dt,
                bg_counts=bg_counts,
                bg_ratio=bg_ratio,
                frac_exp=frac_exp,
            )

        list_of_lcs = lc.split_by_gti()
        lc0 = list_of_lcs[0]
        lc1 = list_of_lcs[1]
        assert np.allclose(lc0.time, [1, 2, 3, 5])
        assert np.allclose(lc1.time, [8, 10])
        assert np.allclose(lc0.counts, [1, 1, 1, 1])
        assert np.allclose(lc1.counts, [3, 3])
        assert np.allclose(lc0.gti, [[0.5, 6]])
        assert np.allclose(lc1.gti, [[7.5, 11]])
        assert np.allclose(lc0.bg_counts, [0, 0, 0, 1])
        assert np.allclose(lc1.bg_counts, [1, 2])
        assert np.allclose(lc0.bg_ratio, [0.1, 0.1, 0.1, 0.2])
        assert np.allclose(lc1.bg_ratio, [0.2, 0.2])
        assert np.allclose(lc0.frac_exp, [1, 0.5, 1, 1])
        assert np.allclose(lc1.frac_exp, [0.5, 0.5])
        # Check if `dt` is also split accordingly
        assert np.allclose(lc0.dt, [1, 1, 1, 2])
        assert np.allclose(lc1.dt, [1, 2])

    def test_sort_when_dt_is_array(self):
        """
        Checks if `sort()` works when `dt` is an array.
        """

        _times = np.array([4, 1, 3, 7])
        _dt = np.array([1, 1, 2, 3])
        _counts = np.array([40, 10, 20, 5])
        _counts_err = np.array([4, 1, 2, 0.5])
        _frac_exp = np.array([1, 0.8, 0.6, 0.9])
        _bg_counts = np.array([1, 3, 2, 1])
        _bg_ratio = np.array([0.5, 1, 1, 0.4])
        _gti = np.array([[0.5, 7.5]])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc = Lightcurve(
                _times,
                _counts,
                dt=_dt,
                err=_counts_err,
                frac_exp=_frac_exp,
                mjdref=57000,
                bg_counts=_bg_counts,
                bg_ratio=_bg_ratio,
                gti=_gti,
            )
        mjdref = lc.mjdref

        lc_new = lc.sort()

        assert np.allclose(lc_new.counts_err, np.array([1, 2, 4, 0.5]))
        assert np.allclose(lc_new.counts, np.array([10, 20, 40, 5]))
        assert np.allclose(lc_new.time, np.array([1, 3, 4, 7]))
        assert np.allclose(lc_new.dt, np.array([1, 2, 1, 3]))
        assert np.allclose(lc_new.frac_exp, np.array([0.8, 0.6, 1, 0.9]))
        assert np.allclose(lc_new.bg_counts, np.array([3, 2, 1, 1]))
        assert np.allclose(lc_new.bg_ratio, np.array([1, 1, 0.5, 0.4]))
        assert lc_new.mjdref == mjdref

        lc_new = lc.sort(reverse=True)

        assert np.allclose(lc_new.counts, np.array([5, 40, 20, 10]))
        assert np.allclose(lc_new.time, np.array([7, 4, 3, 1]))
        assert np.allclose(lc_new.dt, np.array([3, 1, 2, 1]))
        assert np.allclose(lc_new.frac_exp, np.array([0.9, 1, 0.6, 0.8]))
        assert np.allclose(lc_new.bg_counts, np.array([1, 1, 2, 3]))
        assert np.allclose(lc_new.bg_ratio, np.array([0.4, 0.5, 1, 1]))
        assert lc_new.mjdref == mjdref

    def test_sort_count_when_dt_is_array(self):
        """
        Checks if `sort_counts()` works when `dt` is an array.
        """
        _times = np.array([1, 2, 4, 7])
        _dt = np.array([1, 1, 2, 3])
        _counts = np.array([40, 10, 20, 5])
        _counts_err = np.array([4, 1, 2, 0.5])
        _frac_exp = np.array([1, 0.8, 0.6, 0.9])
        _bg_counts = np.array([1, 3, 2, 1])
        _bg_ratio = np.array([0.5, 1, 1, 0.4])
        _gti = np.array([[0.5, 7.5]])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc = Lightcurve(
                _times,
                _counts,
                dt=_dt,
                err=_counts_err,
                frac_exp=_frac_exp,
                mjdref=57000,
                bg_counts=_bg_counts,
                bg_ratio=_bg_ratio,
                gti=_gti,
            )
        mjdref = lc.mjdref

        lc_new = lc.sort_counts()

        assert np.allclose(lc_new.counts_err, np.array([0.5, 1, 2, 4]))
        assert np.allclose(lc_new.counts, np.array([5, 10, 20, 40]))
        assert np.allclose(lc_new.time, np.array([7, 2, 4, 1]))
        assert np.allclose(lc_new.dt, np.array([3, 1, 2, 1]))
        assert np.allclose(lc_new.frac_exp, np.array([0.9, 0.8, 0.6, 1]))
        assert np.allclose(lc_new.bg_counts, np.array([1, 3, 2, 1]))
        assert np.allclose(lc_new.bg_ratio, np.array([0.4, 1, 1, 0.5]))
        assert lc_new.mjdref == mjdref

        lc_new = lc.sort_counts(reverse=True)

        assert np.allclose(lc_new.counts, np.array([40, 20, 10, 5]))
        assert np.allclose(lc_new.time, np.array([1, 4, 2, 7]))
        assert np.allclose(lc_new.dt, np.array([1, 2, 1, 3]))
        assert np.allclose(lc_new.frac_exp, np.array([1, 0.6, 0.8, 0.9]))
        assert np.allclose(lc_new.bg_counts, np.array([1, 2, 3, 1]))
        assert np.allclose(lc_new.bg_ratio, np.array([0.5, 1, 1, 0.4]))
        assert lc_new.mjdref == mjdref
