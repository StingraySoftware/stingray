import contextlib
import os
import importlib
import shutil
import numpy as np
import pytest
import warnings
import matplotlib.pyplot as plt
import scipy.special
from astropy.io import fits
from stingray import Lightcurve
from stingray import Crossspectrum, AveragedCrossspectrum, DynamicalCrossspectrum
from stingray import AveragedPowerspectrum
from stingray.crossspectrum import cospectra_pvalue, crossspectrum_from_time_array
from stingray.crossspectrum import crossspectrum_from_events
from stingray.crossspectrum import cross_detector_spectral_matrix
from stingray import StingrayError
from stingray.utils import HAS_NUMBA, HAS_FINUFFT
from stingray.simulator import Simulator
from stingray.fourier import poisson_level, cross_detector_coherence
from stingray.filters import filter_for_deadtime

from stingray.events import EventList
import copy

_HAS_XARRAY = importlib.util.find_spec("xarray") is not None
_HAS_PANDAS = importlib.util.find_spec("pandas") is not None
_HAS_H5PY = importlib.util.find_spec("h5py") is not None
_HAS_FLX2XSP = (os.getenv("HEADAS") is not None) and (shutil.which("ftflx2xsp") is not None)

np.random.seed(20160528)
curdir = os.path.abspath(os.path.dirname(__file__))
datadir = os.path.join(curdir, "data")


def clear_all_figs():
    fign = plt.get_fignums()
    for fig in fign:
        plt.close(fig)


def avg_cdf_two_spectra(x):
    prefac = 0.25

    if x >= 0:
        fac1 = 2 * scipy.special.gamma(2) - scipy.special.gammaincc(2, 2 * x)
        fac2 = 2.0 * scipy.special.gamma(1) - scipy.special.gammaincc(1, 2 * x)
    else:
        fac1 = scipy.special.gammaincc(2, -2 * x)
        fac2 = scipy.special.gammaincc(1, -2 * x)

    return prefac * (fac1 + fac2)


class TestClassicalPvalue(object):
    def test_pval_returns_float_when_float_input(self):
        power = 1.0
        nspec = 1.0
        pval = cospectra_pvalue(power, nspec)
        assert isinstance(pval, float)

    def test_pval_returns_iterable_when_iterable_input(self):
        power = [0, 1, 2]
        nspec = 1.0
        pval = cospectra_pvalue(power, nspec)
        assert isinstance(pval, np.ndarray)
        assert len(pval) == len(power)

    def test_pval_returns_iterable_when_iterable_input_nspec2(self):
        power = [0, 1, 2]
        nspec = 2
        # It will use the formulation by Huppenkothen & Bachetti
        pval = cospectra_pvalue(power, nspec)
        assert isinstance(pval, np.ndarray)
        assert len(pval) == len(power)

    def test_pval_fails_if_single_power_infinite(self):
        power = np.inf
        nspec = 1
        with pytest.raises(ValueError):
            pval = cospectra_pvalue(power, nspec)

    def test_pval_fails_if_single_power_nan(self):
        power = np.nan
        nspec = 1
        with pytest.raises(ValueError):
            pval = cospectra_pvalue(power, nspec)

    def test_pval_fails_if_multiple_powers_nan(self):
        power = [1, np.nan, 2.0]
        nspec = 1
        with pytest.raises(ValueError):
            pval = cospectra_pvalue(power, nspec)

    def test_pval_fails_if_multiple_powers_inf(self):
        power = [1, 2.0, np.inf]
        nspec = 1
        with pytest.raises(ValueError):
            pval = cospectra_pvalue(power, nspec)

    def test_pval_fails_if_nspec_zero(self):
        power = 1.0
        nspec = 0
        with pytest.raises(ValueError):
            pval = cospectra_pvalue(power, nspec)

    def test_pval_fails_if_nspec_negative(self):
        power = 1.0
        nspec = -10
        with pytest.raises(ValueError):
            pval = cospectra_pvalue(power, nspec)

    def test_pval_fails_if_nspec_not_integer(self):
        power = 1.0
        nspec = 1.5
        with pytest.raises(ValueError):
            pval = cospectra_pvalue(power, nspec)

    def test_single_spectrum(self):
        # the Laplace distribution is symmetric around
        # 0, so a power of 0 should return p=0.5
        power = 0.0
        nspec = 1
        assert cospectra_pvalue(power, nspec) == 0.5

    def test_single_spectrum_with_positive_power(self):
        """
        Because the Laplace distribution is always symmetric
        around zero, let's do a second version where I look
        for a different number.
        """
        power = 0.69314718055
        nspec = 1
        assert np.isclose(cospectra_pvalue(power, nspec), 0.25)

    def test_two_averaged_spectra(self):
        """
        For nspec=2, I can derive this by hand:
        """
        power = 1.0
        nspec = 2
        manual_pval = 1.0 - avg_cdf_two_spectra(power)
        assert np.isclose(cospectra_pvalue(power, nspec), manual_pval)

    def test_sixty_spectra(self):
        power = 1.0
        nspec = 60
        gauss = scipy.stats.norm(0, np.sqrt(2 / (nspec + 1)))
        pval_theory = gauss.sf(power)
        assert np.isclose(cospectra_pvalue(power, nspec), pval_theory)


class TestAveragedCrossspectrumEvents(object):
    def setup_class(self):
        tstart = 0.0
        tend = 1.0
        self.dt = np.longdouble(0.0001)
        segment_size = 1
        self.segment_size = segment_size
        N = np.rint(segment_size / self.dt).astype(int)
        # adjust dt
        self.dt = segment_size / N

        times1 = np.sort(np.random.uniform(tstart, tend, 1000000))
        times2 = np.sort(np.random.uniform(tstart, tend, 1000000))
        gti = np.array([[tstart, tend]])

        self.events1 = EventList(times1, gti=gti)
        self.events2 = EventList(times2, gti=gti)
        self.events1.fake_weights = np.ones_like(self.events1.time)
        self.events2.fake_weights = np.ones_like(self.events2.time)

        self.cs = Crossspectrum(self.events1, self.events2, dt=self.dt, norm="none")

        self.acs = AveragedCrossspectrum(
            self.events1.to_lc(self.dt),
            self.events2.to_lc(self.dt),
            silent=True,
            segment_size=segment_size,
            dt=self.dt,
            norm="none",
            power_type="all",
        )
        self.lc1, self.lc2 = self.events1, self.events2

    def test_single_cs_of_lc_with_tight_gtis_does_not_crash(self):
        tstart = 1.0
        tend = 10.0
        gti = [[1.0, 9.0]]

        time = np.linspace(tstart, tend, 10001)

        counts1 = np.random.poisson(10, size=time.shape[0])
        counts2 = np.random.poisson(10, size=time.shape[0])
        lc1 = Lightcurve(time, counts1, gti=gti)
        lc2 = Lightcurve(time, counts2, gti=gti)
        Crossspectrum(lc1, lc2, norm="leahy")

    @pytest.mark.parametrize("norm", ["leahy", "frac", "abs", "none"])
    def test_common_mean_gives_comparable_scatter(self, norm):
        acs = AveragedCrossspectrum(
            self.events1,
            self.events2,
            dt=self.dt,
            silent=True,
            segment_size=self.segment_size,
            norm=norm,
            power_type="real",
            use_common_mean=False,
        )
        acs_comm = AveragedCrossspectrum(
            self.events1,
            self.events2,
            dt=self.dt,
            silent=True,
            segment_size=self.segment_size,
            norm=norm,
            power_type="real",
            use_common_mean=True,
        )

        assert np.isclose(acs_comm.power.std(), acs.power.std(), rtol=0.1)

    @pytest.mark.parametrize("use_common_mean", [True, False])
    def test_leahy_correct_for_multiple(self, use_common_mean):
        n = 30
        lc_all = []
        for i in range(n):
            time = np.arange(0.0, 10.0, 10.0 / 10000)
            counts = np.random.poisson(1000, size=time.size)
            lc = Lightcurve(time, counts)
            lc_all.append(lc)

        ps = AveragedCrossspectrum(
            lc_all, lc_all, 1.0, norm="leahy", use_common_mean=use_common_mean
        )

        assert ps.m == 300
        assert np.isclose(np.mean(ps.power), 2.0, atol=1e-2, rtol=1e-2)
        assert np.isclose(np.std(ps.power), 2.0 / np.sqrt(ps.m), atol=0.1, rtol=0.1)

    def test_from_events_works_cs(self):
        lccs = Crossspectrum.from_events(
            self.events1, self.events2, dt=self.dt, norm="none", silent=True
        )
        power1 = lccs.power.real
        power2 = self.cs.power.real
        assert np.allclose(power1, power2, rtol=0.01)
        lag1 = lccs.time_lag()
        lag2 = self.cs.time_lag()
        assert np.allclose(lag1, lag2)
        assert lccs.power_err is not None

    def test_internal_from_events_works_acs(self):
        lccs = AveragedCrossspectrum(
            self.events1,
            self.events2,
            segment_size=1,
            dt=self.dt,
            norm="none",
            silent=True,
        )
        power1 = lccs.power.real
        power2 = self.acs.power.real
        assert np.allclose(power1, power2, rtol=0.01)
        lag1, lag1_e = lccs.time_lag()
        lag2, lag2_e = self.acs.time_lag()
        assert np.allclose(lag1, lag2)
        good = ~np.isnan(lag2_e)
        assert np.allclose(lag1_e[good], lag2_e[good])
        assert lccs.power_err is not None

    def test_from_events_works_acs(self):
        lccs = AveragedCrossspectrum.from_events(
            self.events1, self.events2, segment_size=1, dt=self.dt, norm="none", silent=True
        )
        power1 = lccs.power.real
        power2 = self.acs.power.real
        assert np.allclose(power1, power2, rtol=0.01)
        lag1, lag1_e = lccs.time_lag()
        lag2, lag2_e = self.acs.time_lag()
        assert np.allclose(lag1, lag2)
        assert np.allclose(lag1_e, lag2_e, equal_nan=True)
        assert lccs.power_err is not None

    def test_from_lc_iter_works(self):
        lccs = AveragedCrossspectrum.from_lc_iterable(
            self.events1.to_lc_iter(self.dt, self.segment_size),
            self.events2.to_lc_iter(self.dt, self.segment_size),
            segment_size=self.segment_size,
            dt=self.dt,
            norm="none",
            silent=True,
        )
        power1 = lccs.power.real
        power2 = self.acs.power.real
        assert np.allclose(power1, power2, rtol=0.01)

    def test_from_lc_iter_with_err_works(self):
        def iter_lc_with_errs(iter_lc):
            for lc in iter_lc:
                lc._counts_err = np.zeros_like(lc.counts) + lc.counts.mean() ** 0.5
                yield lc

        lccs = AveragedCrossspectrum.from_lc_iterable(
            iter_lc_with_errs(self.events1.to_lc_iter(self.dt, self.segment_size)),
            iter_lc_with_errs(self.events2.to_lc_iter(self.dt, self.segment_size)),
            segment_size=self.segment_size,
            dt=self.dt,
            norm="none",
            silent=True,
        )
        power1 = lccs.power.real
        power2 = self.acs.power.real
        assert np.allclose(power1, power2, rtol=0.01)

    def test_from_lc_iter_counts_only_works(self):
        def iter_lc_counts_only(iter_lc):
            for lc in iter_lc:
                yield lc.counts

        lccs = AveragedCrossspectrum.from_lc_iterable(
            iter_lc_counts_only(self.events1.to_lc_iter(self.dt, self.segment_size)),
            iter_lc_counts_only(self.events2.to_lc_iter(self.dt, self.segment_size)),
            segment_size=self.segment_size,
            dt=self.dt,
            norm="none",
            silent=True,
        )
        power1 = lccs.power.real
        power2 = self.acs.power.real
        assert np.allclose(power1, power2, rtol=0.01)

    @pytest.mark.slow
    def test_from_time_array_works_with_memmap(self):
        with fits.open(os.path.join(datadir, "monol_testA.evt"), memmap=True) as hdul:
            times1 = hdul[1].data["TIME"]

            gti = np.array([[hdul[2].data["START"][0], hdul[2].data["STOP"][0]]])

            times2 = np.sort(np.random.uniform(gti[0, 0], gti[0, 1], 1000))

            _ = AveragedCrossspectrum.from_time_array(
                times1,
                times2,
                segment_size=128,
                dt=self.dt,
                gti=gti,
                norm="none",
                use_common_mean=False,
            )

    @pytest.mark.parametrize("norm", ["frac", "abs", "none", "leahy"])
    def test_from_lc_with_err_works(self, norm):
        lc1 = self.events1.to_lc(self.dt)
        lc2 = self.events2.to_lc(self.dt)
        lc1._counts_err = np.sqrt(lc1.counts.mean()) + np.zeros_like(lc1.counts)
        lc2._counts_err = np.sqrt(lc2.counts.mean()) + np.zeros_like(lc2.counts)
        pds = AveragedCrossspectrum.from_lightcurve(
            lc1, lc2, segment_size=self.segment_size, norm=norm
        )
        pds_ev = AveragedCrossspectrum.from_events(
            self.events1, self.events2, segment_size=self.segment_size, dt=self.dt, norm=norm
        )
        for attr in ["power", "freq", "m", "n", "nphots1", "nphots2", "segment_size"]:
            assert np.allclose(getattr(pds, attr), getattr(pds_ev, attr))

    @pytest.mark.parametrize("norm", ["frac", "abs", "none", "leahy"])
    def test_from_timeseries_with_err_works(self, norm):
        lc1 = self.events1.to_binned_timeseries(self.dt)
        lc2 = self.events2.to_binned_timeseries(self.dt)
        lc1.counts_err = np.sqrt(lc1.counts.mean()) + np.zeros_like(lc1.counts)
        lc2.counts_err = np.sqrt(lc2.counts.mean()) + np.zeros_like(lc2.counts)
        pds = AveragedCrossspectrum.from_stingray_timeseries(
            lc1, lc2, "counts", "counts_err", segment_size=self.segment_size, norm=norm, silent=True
        )
        pds = AveragedCrossspectrum.from_stingray_timeseries(
            lc1,
            lc2,
            "counts",
            "counts_err",
            segment_size=self.segment_size,
            norm=norm,
            silent=True,
        )
        pds_weight = AveragedCrossspectrum.from_stingray_timeseries(
            lc1,
            lc2,
            "fake_weights",
            "counts_err",
            segment_size=self.segment_size,
            norm=norm,
            silent=True,
        )
        pds_ev = AveragedCrossspectrum.from_events(
            self.events1,
            self.events2,
            segment_size=self.segment_size,
            dt=self.dt,
            norm=norm,
            silent=True,
        )
        for attr in ["power", "freq", "m", "n", "nphots1", "nphots2", "segment_size"]:
            assert np.allclose(getattr(pds, attr), getattr(pds_ev, attr))
            assert np.allclose(getattr(pds_weight, attr), getattr(pds_ev, attr))

    def test_it_works_with_events(self):
        lc1 = self.events1.to_lc(self.dt)
        lc2 = self.events2.to_lc(self.dt)
        lccs = Crossspectrum(lc1, lc2, norm="none")
        assert np.allclose(lccs.power, self.cs.power)

    def test_no_segment_size(self):
        with pytest.raises(ValueError):
            cs = AveragedCrossspectrum(self.lc1, self.lc2, dt=self.dt)

    def test_init_with_norm_not_str(self):
        with pytest.raises(TypeError):
            cs = AveragedCrossspectrum(self.lc1, self.lc2, segment_size=1, norm=1, dt=self.dt)

    def test_init_with_invalid_norm(self):
        with pytest.raises(ValueError):
            cs = AveragedCrossspectrum(self.lc1, self.lc2, segment_size=1, norm="frabs", dt=self.dt)

    def test_init_with_inifite_segment_size(self):
        with pytest.raises(ValueError):
            cs = AveragedCrossspectrum(self.lc1, self.lc2, segment_size=np.inf, dt=self.dt)

    def test_coherence(self):
        with pytest.warns(UserWarning) as w:
            coh = self.acs.raw_coherence()
        assert len(coh[0]) == 4999
        assert len(coh[1]) == 4999

    def test_failure_when_normalization_not_recognized(self):
        with pytest.raises(ValueError):
            cs = AveragedCrossspectrum(self.lc1, self.lc2, segment_size=1, norm="wrong", dt=self.dt)

    def test_failure_when_power_type_not_recognized(self):
        with pytest.raises(ValueError):
            cs = AveragedCrossspectrum(
                self.lc1, self.lc2, segment_size=1, power_type="wrong", dt=self.dt
            )

    def test_rebin(self):
        new_cs = self.acs.rebin(df=1.5)
        assert new_cs.df == 1.5
        new_cs.time_lag()

    def test_rebin_factor(self):
        new_cs = self.acs.rebin(f=1.5)
        assert new_cs.df == self.acs.df * 1.5
        new_cs.time_lag()

    def test_rebin_log(self):
        # For now, just verify that it doesn't crash
        new_cs = self.acs.rebin_log(f=0.1)
        assert isinstance(new_cs, type(self.acs))
        new_cs.time_lag()

    def test_rebin_log_returns_complex_values(self):
        # For now, just verify that it doesn't crash
        new_cs = self.acs.rebin_log(f=0.1)
        assert np.iscomplexobj(new_cs.power[0])

    def test_rebin_log_returns_complex_errors(self):
        # For now, just verify that it doesn't crash

        new_cs = self.acs.rebin_log(f=0.1)
        assert np.iscomplexobj(new_cs.power_err[0])


class TestCoherence(object):
    def setup_class(cls):
        # Create power and cross spectrum from Fourier amplitudes, like
        # in the Timmer & Koenig method. This way, we can have a high coherence.
        N = 128000
        dt = 1 / 64
        segment_size = 128
        n_per_seg = int(segment_size // dt)
        cross_power = np.zeros(n_per_seg, dtype=complex)
        power1 = np.zeros(n_per_seg)
        power2 = np.zeros(n_per_seg)
        nphot = 100

        nloops = int(N // n_per_seg)
        for i in range(nloops):
            f1 = np.random.normal(0, 1, n_per_seg) + 1j * np.random.normal(0, 1, n_per_seg)
            f2 = np.random.normal(0, 1, n_per_seg) + 1j * np.random.normal(0, 1, n_per_seg)
            signal = np.random.normal(0, 100, n_per_seg) + 1j * np.random.normal(0, 100, n_per_seg)
            f1 += signal
            f2 += signal
            cross_power += f1 * np.conj(f2)
            power1 += (f1 * np.conj(f1)).real
            power2 += (f2 * np.conj(f2)).real

        c = AveragedCrossspectrum()
        p1 = AveragedPowerspectrum()
        p2 = AveragedPowerspectrum()

        c.power = cross_power / nloops
        c.unnorm_power = cross_power / 2 * nphot

        p1.power = power1 / nloops
        p1.unnorm_power = power1 / 2 * nphot
        p2.power = power2 / nloops
        p2.unnorm_power = power2 / 2 * nphot

        for obj in [c, p1, p2]:
            setattr(obj, "dt", dt)
            setattr(obj, "segment_size", segment_size)
            setattr(obj, "nphots1", nphot)
            setattr(obj, "nphots2", nphot)
            setattr(obj, "nphots", nphot)
            setattr(obj, "norm", "leahy")
            setattr(obj, "m", nloops)
            setattr(obj, "n", n_per_seg)

        c.pds1 = p1
        c.pds2 = p2
        cls.cs = c

    def test_high_intr_coherence(self):
        """Identical light curves have intrinsic coherence 1, within an interval around it."""
        coh, lo, hi = self.cs.intrinsic_coherence(return_interval=True)
        assert np.isclose(np.nanmean(coh), 1.0, atol=0.01)
        assert np.all((lo <= coh) & (coh <= hi))

    def test_intr_coherence_adjust_bias_deprecated(self):
        """adjust_bias is ignored, with a deprecation warning."""
        with pytest.warns(DeprecationWarning, match="adjust_bias"):
            coh, _ = self.cs.intrinsic_coherence(adjust_bias=True)
        assert np.isclose(np.nanmean(coh), 1.0, atol=0.01)

    def test_coherence_is_one_on_single_interval(self):
        lc1 = Lightcurve([1, 2, 3, 4, 5], [2, 3, 2, 4, 1])
        lc2 = Lightcurve([1, 2, 3, 4, 5], [4, 8, 1, 9, 11])

        with pytest.warns(
            DeprecationWarning, match="The coherence method of Crossspectrum is now deprecated"
        ) as record:
            cs = Crossspectrum(lc1, lc2)
            coh = cs.coherence()

        assert np.isclose(len(coh), 2, rtol=0.001)
        # The raw coherence of a single interval is 1 by definition
        assert np.isclose(np.abs(np.mean(coh)), 1, rtol=0.001)

    def test_high_coherence(self):
        coh, _ = self.cs.raw_coherence()

        assert np.isclose(np.mean(coh).real, 1.0, atol=0.01)

    @pytest.mark.parametrize("method", ["raw_coherence", "intrinsic_coherence"])
    def test_noise_level_override_default_is_the_counting_statistics_level(self, method):
        """Passing the Poisson level explicitly must reproduce the default exactly.

        The default is the flat level of pure counting statistics, so handing the same
        numbers back in has to be a no-op.
        """
        level1 = poisson_level(
            norm="none", meanrate=self.cs.nphots1 / self.cs.n / self.cs.dt, n_ph=self.cs.nphots1
        )
        level2 = poisson_level(
            norm="none", meanrate=self.cs.nphots2 / self.cs.n / self.cs.dt, n_ph=self.cs.nphots2
        )

        default = getattr(self.cs, method)()[0]
        explicit = getattr(self.cs, method)(power1_noise=level1, power2_noise=level2)[0]

        assert np.allclose(default, explicit, equal_nan=True)

    def test_intrinsic_coherence_uses_a_per_frequency_noise_level(self):
        """A frequency-dependent level must reach the estimator, not be ignored.

        Dead time makes the noise level frequency dependent, and the intrinsic
        coherence subtracts it, so an override that silently did nothing would bias
        every corrected measurement.
        """
        default = self.cs.intrinsic_coherence()[0]
        level = np.linspace(0.5, 1.5, self.cs.unnorm_power.size) * poisson_level(
            norm="none", meanrate=self.cs.nphots1 / self.cs.n / self.cs.dt, n_ph=self.cs.nphots1
        )
        overridden = self.cs.intrinsic_coherence(power1_noise=level, power2_noise=level)[0]

        assert not np.allclose(default, overridden, equal_nan=True)
        assert overridden.shape == default.shape


class TestNormalization(object):
    def setup_class(self):
        tstart = 0.0
        self.tseg = 100000.0
        dt = 1

        time = np.arange(tstart + 0.5 * dt, self.tseg + 0.5 * dt, dt)

        np.random.seed(100)
        counts1 = np.random.poisson(10000, size=time.shape[0])
        counts1_norm = counts1 / 13.4
        counts1_norm_err = np.std(counts1) / 13.4
        self.lc1_norm = Lightcurve(
            time,
            counts1_norm,
            gti=[[tstart, self.tseg]],
            dt=dt,
            err_dist="gauss",
            err=np.zeros_like(counts1_norm) + counts1_norm_err,
        )
        self.lc1 = Lightcurve(time, counts1, gti=[[tstart, self.tseg]], dt=dt)
        self.rate1 = np.mean(counts1) / dt  # mean count rate (counts/sec) of light curve 1

        with pytest.warns(UserWarning) as record:
            self.cs = Crossspectrum(self.lc1, self.lc1, norm="none")

        with pytest.warns(UserWarning) as record:
            self.cs_norm = Crossspectrum(self.lc1_norm, self.lc1_norm, norm="none")

    @pytest.mark.parametrize("norm", ["leahy", "abs", "frac", "none"])
    def test_method_norm(self, norm):
        # Testing for a power spectrum of lc1
        cs1 = copy.deepcopy(self.cs)

        unnorm = copy.deepcopy(cs1.unnorm_power)
        new_cs = cs1.to_norm(norm)
        assert norm == new_cs.norm
        assert np.allclose(cs1.unnorm_power[1:], unnorm[1:], atol=0.5)
        power_norm = new_cs.power
        n_ph = np.sqrt(cs1.nphots1 * cs1.nphots2)
        mean1 = cs1.nphots1 / cs1.n
        mean2 = cs1.nphots2 / cs1.n
        mean = np.sqrt(mean1 * mean2)
        noise = poisson_level(norm=norm, meanrate=mean / cs1.dt, n_ph=n_ph)
        assert np.isclose(np.mean(power_norm[1:]), noise, rtol=0.01)

    def test_method_norm_gauss(self):
        norm = "leahy"
        # Testing for a power spectrum of lc1
        cs1 = copy.deepcopy(self.cs_norm)

        unnorm = copy.deepcopy(cs1.unnorm_power)
        new_cs = cs1.to_norm(norm)
        assert norm == new_cs.norm
        assert np.allclose(cs1.unnorm_power[1:], unnorm[1:], atol=0.5)
        power_norm = new_cs.power
        n_ph = np.sqrt(cs1.nphots1 * cs1.nphots2)
        mean1 = cs1.nphots1 / cs1.n
        mean2 = cs1.nphots2 / cs1.n
        mean = np.sqrt(mean1 * mean2)
        noise = poisson_level(norm=norm, meanrate=mean / cs1.dt, n_ph=n_ph)
        assert np.isclose(np.mean(power_norm[1:]), noise, rtol=0.01)

    @pytest.mark.parametrize("power_type", ["abs", "real", "all"])
    @pytest.mark.parametrize("norm", ["leahy", "abs", "frac", "none"])
    def test_method_norm_equivalent_old_method(self, norm, power_type):
        # Testing for a power spectrum of lc1
        cs1 = copy.deepcopy(self.cs)
        cs2 = copy.deepcopy(self.cs)
        cs1.norm = norm
        cs1.power = cs1._normalize_crossspectrum(cs1.unnorm_power)
        cs2 = cs2.to_norm(norm)
        assert np.allclose(cs1.power, cs2.power)

    @pytest.mark.parametrize("power_type", ["all", "real", "absolute"])
    def test_norm_abs(self, power_type):
        # Testing for a power spectrum of lc1
        self.cs.norm = "abs"
        # New lc with the same absolute variance, but mean-subtracted
        norm_lc_sub = copy.deepcopy(self.lc1)
        norm_lc_sub.counts = norm_lc_sub.counts - np.mean(norm_lc_sub.counts)
        norm_lc_sub.err_dist = "gauss"
        cs = Crossspectrum(norm_lc_sub, norm_lc_sub, norm="none")
        cs.norm = "abs"
        cs.power_type = power_type
        self.cs.power_type = power_type

        power = self.cs._normalize_crossspectrum(self.cs.unnorm_power)
        power_norm = cs._normalize_crossspectrum(cs.unnorm_power)
        abs_noise = 2.0 * self.rate1  # expected Poisson noise level
        assert np.isclose(np.mean(power[1:]), abs_noise, rtol=0.01)
        assert np.allclose(power[1:], power_norm[1:], atol=0.5)

    @pytest.mark.parametrize("power_type", ["all", "real", "absolute"])
    def test_norm_leahy(self, power_type):
        self.cs.norm = "leahy"
        self.cs_norm.norm = "leahy"
        self.cs.power_type = power_type
        self.cs_norm.power_type = power_type

        power = self.cs._normalize_crossspectrum(self.cs.unnorm_power)
        power_norm = self.cs_norm._normalize_crossspectrum(self.cs_norm.unnorm_power)

        assert np.allclose(power[1:], power_norm[1:], atol=0.5)
        leahy_noise = 2.0  # expected Poisson noise level
        assert np.isclose(np.mean(power[1:]), leahy_noise, rtol=0.02)

    @pytest.mark.parametrize("power_type", ["all", "real", "absolute"])
    def test_norm_frac(self, power_type):
        self.cs.norm = "frac"
        self.cs_norm.norm = "frac"
        self.cs.power_type = power_type
        self.cs_norm.power_type = power_type
        power = self.cs._normalize_crossspectrum(self.cs.unnorm_power)
        power_norm = self.cs_norm._normalize_crossspectrum(self.cs_norm.unnorm_power)

        assert np.allclose(power[1:], power_norm[1:])
        norm = 2.0 / self.rate1
        assert np.isclose(np.mean(power[1:]), norm, rtol=0.1)

    def test_failure_when_normalization_not_recognized(self):
        self.cs.norm = "asdgfasdfa"
        self.cs_norm.norm = "adfafaf"
        with pytest.raises(ValueError):
            power = self.cs._normalize_crossspectrum(self.cs.unnorm_power)
        with pytest.raises(ValueError):
            power = self.cs_norm._normalize_crossspectrum(self.cs.unnorm_power)

    def test_failure_wrong_power_type(self):
        self.cs.power_type = "asdgfasdfa"
        self.cs_norm.power_type = "adfafaf"
        self.cs.norm = "leahy"
        self.cs_norm.norm = "leahy"

        with pytest.raises(ValueError):
            power = self.cs._normalize_crossspectrum(self.cs.unnorm_power)
        with pytest.raises(ValueError):
            power = self.cs_norm._normalize_crossspectrum(self.cs.unnorm_power)


class TestCrossspectrum(object):
    def setup_class(self):
        tstart = 0.0
        tend = 1.0
        dt = 0.0001

        time = np.arange(tstart + 0.5 * dt, tend + 0.5 * dt, dt)

        counts1 = np.random.poisson(0.01, size=time.shape[0])
        counts2 = np.random.negative_binomial(1, 0.09, size=time.shape[0])
        self.lc1 = Lightcurve(time, counts1, gti=[[tstart, tend]], dt=dt)
        self.lc2 = Lightcurve(time, counts2, gti=[[tstart, tend]], dt=dt)
        self.rate1 = 100.0  # mean count rate (counts/sec) of light curve 1

        with pytest.warns(UserWarning) as record:
            self.cs = Crossspectrum(self.lc1, self.lc2)

    @pytest.mark.parametrize("skip_checks", [True, False])
    def test_initialize_empty(self, skip_checks):
        cs = Crossspectrum(skip_checks=skip_checks)
        assert cs.freq is None

    @pytest.mark.parametrize("segment_size", [None, 10])
    def test_zero_counts_fail_with_clear_message(self, segment_size):
        """If one of the light curves has no counts, the error should say so."""
        lc1 = Lightcurve(np.arange(100), np.zeros(100), dt=1, skip_checks=True)
        lc2 = Lightcurve(np.arange(100), np.ones(100), dt=1, skip_checks=True)
        with pytest.raises(ValueError, match="No usable segments .* zero counts"):
            Crossspectrum.from_lightcurve(lc1, lc2, segment_size=segment_size)

    @pytest.mark.parametrize("segment_size", [None, 10])
    @pytest.mark.parametrize("gti", [None, [[0, 100]]])
    def test_no_events_fail_with_clear_message(self, segment_size, gti):
        """If one of the event lists has no events, the error should say so."""
        empty = EventList(np.array([]), gti=gti)
        events = EventList(np.arange(0.5, 100), gti=[[0, 100]])
        with pytest.raises(ValueError, match="No usable segments .* zero counts"):
            Crossspectrum.from_events(events, empty, dt=1, segment_size=segment_size)
        with pytest.raises(ValueError, match="No usable segments .* zero counts"):
            Crossspectrum(empty, events, dt=1)

    def test_make_empty_crossspectrum(self):
        cs = Crossspectrum()
        assert cs.freq is None
        assert cs.power is None
        assert cs.df is None
        assert cs.nphots1 is None
        assert cs.nphots2 is None
        assert cs.m == 1
        assert cs.n is None
        assert cs.power_err is None

    def test_init_with_one_lc_none(self):
        with pytest.raises(ValueError):
            cs = Crossspectrum(self.lc1)

    def test_init_with_multiple_gti(self):
        gti = np.array([[0.0, 0.2], [0.6, 1.0]])
        with pytest.raises(TypeError):
            cs = Crossspectrum(self.lc1, self.lc2, gti=gti)

    def test_init_with_norm_not_str(self):
        with pytest.raises(TypeError):
            cs = Crossspectrum(norm=1)

    def test_init_with_invalid_norm(self):
        with pytest.raises(ValueError):
            cs = Crossspectrum(norm="frabs")

    def test_init_with_wrong_lc_instance(self):
        lc1_ = {"a": 1, "b": 2}
        lc2_ = {"a": 1, "b": 2}
        with pytest.raises(TypeError):
            cs = Crossspectrum(lc1_, lc2_)

    def test_init_with_wrong_lc1_instance(self):
        lc_ = {"a": 1, "b": 2}
        with pytest.raises(TypeError):
            cs = Crossspectrum(self.lc1, lc_)

    def test_init_with_wrong_lc2_instance(self):
        lc_ = {"a": 1, "b": 2}
        with pytest.raises(TypeError):
            cs = Crossspectrum(self.lc1, lc_)

    def test_make_crossspectrum_diff_lc_counts_shape(self):
        counts = np.array([1] * 10001)
        dt = 0.0001
        time = np.arange(0.0, 1.0001, dt)
        lc_ = Lightcurve(time, counts, gti=[[time[0] - dt / 2, time[-1] + dt / 2]])
        with pytest.warns(UserWarning, match="Lightcurves do not have same tseg"):
            with pytest.raises(AssertionError, match="Time arrays are not the same"):
                Crossspectrum(self.lc1, lc_)

    def test_make_crossspectrum_lc_and_evts(self):
        counts = np.array([1] * 10001)
        dt = 0.0001
        time = np.arange(0.0, 1.0001, dt)
        lc_ = Lightcurve(time, counts, gti=[[time[0] - dt / 2, time[-1] + dt / 2]])
        ev_ = EventList(time)
        with pytest.raises(ValueError, match="Please use input data of the same kind"):
            Crossspectrum(ev_, lc_, skip_checks=True)

    def test_make_crossspectrum_diff_dt(self):
        counts = np.array([1] * 10000)
        time = np.linspace(0.0, 2.0, 10000)
        lc_ = Lightcurve(time, counts)
        with pytest.raises(StingrayError):
            cs = Crossspectrum(self.lc1, lc_)

    def test_rebin_smaller_resolution(self):
        # Original df is between 0.9 and 1.0
        with pytest.raises(ValueError):
            new_cs = self.cs.rebin(df=0.1)

    def test_rebin(self):
        new_cs = self.cs.rebin(df=1.5)
        assert new_cs.df == 1.5
        new_cs.time_lag()

    def test_rebin_factor(self):
        new_cs = self.cs.rebin(f=1.5)
        assert new_cs.df == self.cs.df * 1.5
        new_cs.time_lag()

    def test_rebin_log(self):
        # For now, just verify that it doesn't crash
        new_cs = self.cs.rebin_log(f=0.1)
        assert isinstance(new_cs, type(self.cs))
        new_cs.time_lag()

    def test_norm_abs_same_lc(self):
        # Testing for a power spectrum of lc1
        cs = Crossspectrum(self.lc1, self.lc1, norm="abs")
        assert len(cs.power) == 4999
        assert cs.norm == "abs"
        abs_noise = 2.0 * self.rate1  # expected Poisson noise level
        assert np.isclose(np.mean(cs.power[1:]), abs_noise, rtol=0.2)

    def test_norm_leahy_same_lc(self):
        # with pytest.warns(UserWarning) as record:
        cs = Crossspectrum(self.lc1, self.lc1, norm="leahy")
        assert len(cs.power) == 4999
        assert cs.norm == "leahy"
        leahy_noise = 2.0  # expected Poisson noise level
        assert np.isclose(np.mean(cs.power[1:]), leahy_noise, rtol=0.02)

    def test_norm_frac_same_lc(self):
        with pytest.warns(UserWarning) as record:
            cs = Crossspectrum(self.lc1, self.lc1, norm="frac")
        assert len(cs.power) == 4999
        assert cs.norm == "frac"
        norm = 2.0 / self.rate1
        assert np.isclose(np.mean(cs.power[1:]), norm, rtol=0.2)

    def test_norm_abs(self):
        with pytest.warns(UserWarning) as record:
            cs = Crossspectrum(self.lc1, self.lc2, norm="abs")
        assert len(cs.power) == 4999
        assert cs.norm == "abs"

    def test_failure_when_normalization_not_recognized(self):
        with pytest.raises(ValueError):
            cs = Crossspectrum(self.lc1, self.lc2, norm="wrong")

    def test_coherence_one_on_single_interval(self):
        with pytest.warns(
            DeprecationWarning, match="The coherence method of Crossspectrum is now deprecated"
        ) as record:
            coh = self.cs.coherence()
        assert len(coh) == 4999
        assert np.isclose(coh[0], 1)

    def test_timelag(self):
        time_lag = self.cs.time_lag()
        assert np.max(time_lag) <= np.pi
        assert np.min(time_lag) >= -np.pi

    def test_nonzero_err(self):
        assert np.all(self.cs.power_err > 0)

    def test_timelag_error(self):
        class Child(Crossspectrum):
            def __init__(self):
                pass

        obj = Child()
        with pytest.raises(AttributeError):
            lag = obj.time_lag()

    def test_plot_simple(self):
        clear_all_figs()
        cs = Crossspectrum(self.lc1, self.lc1, power_type="all")
        cs.plot()
        assert plt.fignum_exists("crossspectrum")
        plt.close("crossspectrum")

    def test_plot_labels_and_fname(self):
        clear_all_figs()
        outfname = "blabla.png"
        if os.path.exists(outfname):
            os.unlink(outfname)

        self.cs.plot(labels=["x", "y"], axis=[0, 10, 0, 10], filename=outfname, save=True)
        assert os.path.exists(outfname)
        os.unlink(outfname)

    def test_plot_labels_and_fname_default(self):
        clear_all_figs()
        outfname = "spec.png"
        if os.path.exists(outfname):
            os.unlink(outfname)
        self.cs.plot(labels=["x", "y"], save=True)
        assert os.path.exists(outfname)
        os.unlink(outfname)

    def test_plot_single_label(self):
        clear_all_figs()
        with pytest.warns(UserWarning) as record:
            self.cs.plot(labels=["x"])
        assert np.any(["must have two labels" in r.message.args[0] for r in record])

    def test_plot_axes(self):
        clear_all_figs()
        plt.subplot(211)
        plot2 = self.cs.plot(
            ax=plt.subplot(212), labels=("frequency", "amplitude"), title="Crossspectrum_leahy"
        )
        assert plt.fignum_exists(1)
        plt.close(1)

    def test_plot_labels_and_fname_for_axes(self):
        clear_all_figs()
        outfname = "blabla.png"
        if os.path.exists(outfname):
            os.unlink(outfname)

        plt.subplot(211)
        plot2 = self.cs.plot(
            ax=plt.subplot(212),
            labels=("frequency", "amplitude"),
            title="Crossspectrum_leahy",
            filename=outfname,
            save=True,
        )
        assert os.path.exists(outfname)
        os.unlink(outfname)

    def test_plot_labels_and_fname_for_axes_default(self):
        clear_all_figs()
        outfname = "spec.png"
        if os.path.exists(outfname):
            os.unlink(outfname)

        plt.subplot(211)
        plot2 = self.cs.plot(
            ax=plt.subplot(212),
            labels=("frequency", "amplitude"),
            title="Crossspectrum_leahy",
            save=True,
        )
        assert os.path.exists(outfname)
        os.unlink(outfname)

    def test_rebin_error(self):
        cs = Crossspectrum()
        with pytest.raises(ValueError):
            cs.rebin()

    @pytest.mark.slow
    def test_classical_significances_runs(self):
        with pytest.warns(UserWarning) as record:
            cs = Crossspectrum(self.lc1, self.lc2, norm="leahy")
        cs.classical_significances()

    def test_classical_significances_fails_in_rms(self):
        with pytest.warns(UserWarning) as record:
            cs = Crossspectrum(self.lc1, self.lc2, norm="frac")
        with pytest.raises(ValueError):
            cs.classical_significances()

    @pytest.mark.slow
    def test_classical_significances_threshold(self):
        with pytest.warns(UserWarning) as record:
            cs = Crossspectrum(self.lc1, self.lc2, norm="leahy", power_type="real")

        # change the powers so that just one exceeds the threshold
        cs.power = np.zeros_like(cs.power) + 2.0

        index = 1
        cs.power[index] = 10.0

        threshold = 0.01

        pval = cs.classical_significances(threshold=threshold, trial_correction=False)
        assert pval[0, 0] < threshold
        assert pval[1, 0] == index

    @pytest.mark.slow
    def test_classical_significances_trial_correction(self):
        with pytest.warns(UserWarning) as record:
            cs = Crossspectrum(self.lc1, self.lc2, norm="leahy", power_type="real")
        # change the powers so that just one exceeds the threshold
        cs.power = np.zeros_like(cs.power) + 2.0
        index = 1
        cs.power[index] = 10.0
        threshold = 0.01
        pval = cs.classical_significances(threshold=threshold, trial_correction=True)
        assert np.size(pval) == 0

    def test_classical_significances_with_logbinned_psd(self):
        with pytest.warns(UserWarning) as record:
            cs = Crossspectrum(self.lc1, self.lc2, norm="leahy", power_type="real")
        cs_log = cs.rebin_log()
        pval = cs_log.classical_significances(threshold=1.1, trial_correction=False)

        assert len(pval[0]) == len(cs_log.power)

    @pytest.mark.slow
    def test_pvals_is_numpy_array(self):
        cs = Crossspectrum(self.lc1, self.lc2, norm="leahy", power_type="real")
        # change the powers so that just one exceeds the threshold
        cs.power = np.zeros_like(cs.power) + 2.0

        index = 1
        cs.power[index] = 10.0

        threshold = 1.0

        pval = cs.classical_significances(threshold=threshold, trial_correction=True)

        assert isinstance(pval, np.ndarray)
        assert pval.shape[0] == 2

    def test_fullspec(self):
        csT = Crossspectrum(self.lc1, self.lc2, fullspec=True)
        assert csT.fullspec is True
        assert self.cs.fullspec is False
        assert csT.n == self.cs.n
        assert csT.n == len(csT.power)
        assert self.cs.n != len(self.cs.power)
        assert len(csT.power) >= len(self.cs.power)
        assert len(csT.power) == len(self.lc1)
        assert csT.freq[csT.n // 2] <= 0.0


class TestAveragedCrossspectrum(object):
    def setup_class(self):
        tstart = 0.0
        tend = 1.0
        dt = np.longdouble(0.0001)

        time = np.arange(tstart + 0.5 * dt, tend + 0.5 * dt, dt)

        counts1 = np.random.poisson(0.01, size=time.shape[0])
        counts2 = np.random.negative_binomial(1, 0.09, size=time.shape[0])

        self.lc1 = Lightcurve(time, counts1, gti=[[tstart, tend]], dt=dt)
        self.lc2 = Lightcurve(time, counts2, gti=[[tstart, tend]], dt=dt)

        self.cs = AveragedCrossspectrum(self.lc1, self.lc2, segment_size=1, save_all=True)

    @pytest.mark.parametrize("skip_checks", [True, False])
    def test_initialize_empty(self, skip_checks):
        cs = AveragedCrossspectrum(skip_checks=skip_checks)
        assert cs.freq is None

    def test_save_all(self):
        cs = AveragedCrossspectrum(self.lc1, self.lc2, segment_size=1, save_all=True)
        assert hasattr(self.cs, "cs_all")

    def test_input_countrate_matches_pds_for_identical_lightcurves(self):
        """With count rates as input, the cross spectrum of a light curve with itself is its power
        spectrum, and not zero."""
        dt = 1 / 64
        time = np.arange(0.5 * dt, 64, dt)
        countrate = 100 + 3 * np.sin(2 * np.pi * 4 * time) + 2 * np.cos(2 * np.pi * 7 * time)
        err = np.zeros_like(countrate)
        lc = Lightcurve(time, countrate, input_counts=False, err=err, err_dist="gauss", dt=dt)

        cs = AveragedCrossspectrum(lc, lc, segment_size=1, norm="frac", silent=True)
        pds = AveragedPowerspectrum(lc, segment_size=1, norm="frac", silent=True)

        assert not np.allclose(cs.power, 0)
        assert np.allclose(cs.power.real, pds.power)

    def test_make_empty_crossspectrum(self):
        cs = AveragedCrossspectrum()
        assert cs.freq is None
        assert cs.power is None
        assert cs.df is None
        assert cs.nphots1 is None
        assert cs.nphots2 is None
        assert cs.m == 1
        assert cs.n is None
        assert cs.power_err is None

    def test_make_empty_crossspectrum_only_one_valid_data(self):
        with pytest.raises(
            ValueError, match="You can't do a cross spectrum with just one light curve!"
        ):
            cs = AveragedCrossspectrum(data1=self.lc1)

    def test_no_segment_size(self):
        with pytest.raises(ValueError):
            cs = AveragedCrossspectrum(self.lc1, self.lc2)

    def test_different_dt(self):
        time1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        counts1_test = np.random.poisson(0.01, size=len(time1))
        test_lc1 = Lightcurve(time1, counts1_test)

        time2 = [2, 4, 6, 8, 10]
        counts2_test = np.random.negative_binomial(1, 0.09, size=len(time2))
        test_lc2 = Lightcurve(time2, counts2_test)

        assert test_lc1.tseg == test_lc2.tseg

        assert test_lc1.dt != test_lc2.dt

        with pytest.raises(StingrayError):
            assert AveragedCrossspectrum(test_lc1, test_lc2, segment_size=1)

    def test_rebin_with_valid_type_attribute(self):
        new_df = 2
        aps = AveragedCrossspectrum(self.lc1, self.lc2, segment_size=1, norm="leahy")

        assert aps.rebin(df=new_df)

    def test_init_with_norm_not_str(self):
        with pytest.raises(TypeError):
            cs = AveragedCrossspectrum(self.lc1, self.lc2, segment_size=1, norm=1)

    def test_init_with_invalid_norm(self):
        with pytest.raises(ValueError):
            cs = AveragedCrossspectrum(self.lc1, self.lc2, segment_size=1, norm="frabs")

    def test_init_with_inifite_segment_size(self):
        with pytest.raises(ValueError):
            cs = AveragedCrossspectrum(self.lc1, self.lc2, segment_size=np.inf)

    @pytest.mark.parametrize("err_dist", ["poisson", "gauss"])
    def test_with_iterable_of_lightcurves(self, err_dist):
        def iter_lc(lc, n):
            "Generator of n parts of lc."
            t0 = int(len(lc) / n)
            t = t0
            i = 0
            while True:
                lc_seg = lc[i:t]
                yield lc_seg
                if t + t0 > len(lc):
                    break
                else:
                    i, t = t, t + t0

        lc1 = copy.deepcopy(self.lc1)
        lc2 = copy.deepcopy(self.lc2)
        lc1.err_dist = lc2.err_dist = err_dist
        with pytest.warns(UserWarning) as record:
            cs = AveragedCrossspectrum(iter_lc(self.lc1, 1), iter_lc(self.lc2, 1), segment_size=1)
        message = "The averaged Cross spectrum from a generator "

        assert np.any([message in r.message.args[0] for r in record])

    def test_with_multiple_lightcurves_variable_length(self):
        gti = [[0, 0.05], [0.05, 0.5], [0.555, 1.0]]
        lc1 = copy.deepcopy(self.lc1)
        lc1.gti = gti
        lc2 = copy.deepcopy(self.lc2)
        lc2.gti = gti

        lc1_split = lc1.split_by_gti()
        lc2_split = lc2.split_by_gti()

        cs = AveragedCrossspectrum(
            lc1_split, lc2_split, segment_size=0.05, norm="leahy", silent=True
        )

    def test_coherence(self):
        coh = self.cs.raw_coherence()

        assert len(coh[0]) == 4999
        assert len(coh[1]) == 4999

    def test_failure_when_normalization_not_recognized(self):
        with pytest.raises(ValueError):
            self.cs = AveragedCrossspectrum(self.lc1, self.lc2, segment_size=1, norm="wrong")

    def test_failure_when_power_type_not_recognized(self):
        with pytest.raises(ValueError):
            self.cs = AveragedCrossspectrum(self.lc1, self.lc2, segment_size=1, power_type="wrong")

    def test_normalize_crossspectrum(self):
        cs1 = Crossspectrum(self.lc1, self.lc2, norm="leahy")
        cs2 = Crossspectrum(self.lc1, self.lc2, norm="leahy", power_type="all")
        cs3 = Crossspectrum(self.lc1, self.lc2, norm="leahy", power_type="real")
        cs4 = Crossspectrum(self.lc1, self.lc2, norm="leahy", power_type="absolute")
        assert np.allclose(cs1.power.real, cs3.power)
        assert np.all(np.isclose(np.abs(cs2.power), cs4.power, atol=0.0001))

    def test_normalize_crossspectrum_with_method_inplace(self):
        cs1 = AveragedCrossspectrum.from_lightcurve(self.lc1, self.lc2, segment_size=1, norm="abs")
        cs2 = cs1.to_norm("leahy", inplace=True)
        cs3 = cs1.to_norm("leahy", inplace=False)
        assert cs3 is not cs1
        assert cs2 is cs1

    @pytest.mark.parametrize("norm1", ["leahy", "abs", "frac", "none"])
    @pytest.mark.parametrize("norm2", ["leahy", "abs", "frac", "none"])
    def test_normalize_crossspectrum_with_method(self, norm1, norm2):
        cs1 = AveragedCrossspectrum.from_lightcurve(self.lc1, self.lc2, segment_size=1, norm=norm1)
        cs2 = AveragedCrossspectrum.from_lightcurve(self.lc1, self.lc2, segment_size=1, norm=norm2)
        cs3 = cs2.to_norm(norm1)
        for attr in ["power", "power_err", "unnorm_power", "unnorm_power_err"]:
            assert np.allclose(getattr(cs1, attr), getattr(cs3, attr))
            assert np.allclose(getattr(cs1.pds1, attr), getattr(cs3.pds1, attr))
            assert np.allclose(getattr(cs1.pds2, attr), getattr(cs3.pds2, attr))

    @pytest.mark.parametrize("f", [None, 1.5])
    @pytest.mark.parametrize("norm", ["leahy", "abs", "frac", "none"])
    def test_rebin_factor_rebins_all_attrs(self, f, norm):
        cs1 = AveragedCrossspectrum.from_lightcurve(self.lc1, self.lc2, segment_size=1, norm=norm)
        # N.B.: if f is not None, df gets ignored.
        new_cs = cs1.rebin(df=1.5, f=f)
        N = new_cs.freq.size
        for attr in ["power", "power_err", "unnorm_power", "unnorm_power_err"]:
            assert hasattr(new_cs, attr) and getattr(new_cs, attr).size == N
            assert hasattr(new_cs.pds1, attr) and getattr(new_cs.pds1, attr).size == N
            assert hasattr(new_cs.pds2, attr) and getattr(new_cs.pds2, attr).size == N

        for attr in cs1.meta_attrs():
            if attr not in ["df", "gti", "m"]:
                assert getattr(cs1, attr) == getattr(new_cs, attr)

    @pytest.mark.parametrize("norm", ["leahy", "abs", "frac", "none"])
    def test_rebin_factor_log_rebins_all_attrs(self, norm):
        cs1 = AveragedCrossspectrum.from_lightcurve(self.lc1, self.lc2, segment_size=1, norm=norm)
        new_cs = cs1.rebin_log(0.03)
        N = new_cs.freq.size
        for attr in ["power", "power_err", "unnorm_power", "unnorm_power_err"]:
            assert hasattr(new_cs, attr) and getattr(new_cs, attr).size == N
            assert hasattr(new_cs.pds1, attr) and getattr(new_cs.pds1, attr).size == N
            assert hasattr(new_cs.pds2, attr) and getattr(new_cs.pds2, attr).size == N

        for attr in cs1.meta_attrs():
            if attr not in ["df", "gti", "m", "k"]:
                assert np.all(getattr(cs1, attr) == getattr(new_cs, attr))

    def test_rebin(self):
        new_cs = self.cs.rebin(df=1.5)
        assert hasattr(new_cs, "dt") and new_cs.dt is not None
        assert new_cs.df == 1.5
        new_cs.time_lag()

    def test_rebin_factor(self):
        new_cs = self.cs.rebin(f=1.5)
        assert hasattr(new_cs, "dt") and new_cs.dt is not None
        assert new_cs.df == self.cs.df * 1.5
        new_cs.time_lag()

    def test_rebin_log(self):
        # For now, just verify that it doesn't crash
        new_cs = self.cs.rebin_log(f=0.1)
        assert hasattr(new_cs, "dt") and new_cs.dt is not None
        assert isinstance(new_cs, type(self.cs))
        new_cs.time_lag()

    def test_rebin_log_returns_complex_values_and_errors(self):
        # For now, just verify that it doesn't crash
        new_cs = self.cs.rebin_log(f=0.1)
        assert np.iscomplexobj(new_cs.power[0])
        assert np.iscomplexobj(new_cs.power_err[0])

    def test_timelag(self):
        dt = 0.1
        simulator = Simulator(dt, 10000, rms=0.2, mean=1000)
        test_lc1 = simulator.simulate(2)
        test_lc1.counts -= np.min(test_lc1.counts)

        kwargs = dict(err=test_lc1.counts_err, err_dist=test_lc1.err_dist, dt=dt)
        test_lc1 = Lightcurve(test_lc1.time, test_lc1.counts, **kwargs)
        # The second light curve is delayed by two bins.
        # The time lag should be -2 * dt, because this will
        # become the reference band in AveragedCrossspectrum
        test_lc2 = Lightcurve(test_lc1.time, np.array(np.roll(test_lc1.counts, 2)), **kwargs)

        cs = AveragedCrossspectrum(test_lc1, test_lc2, segment_size=5, norm="none")
        time_lag, time_lag_err = cs.time_lag()

        # The actual measured time lag will be half that for AveragedCrosspectrum
        measured_lag = -dt
        assert np.all(np.abs(time_lag[:6] - measured_lag) < 3 * time_lag_err[:6])

    def test_classical_significances(self):
        time = np.arange(10000) * 0.1
        np.random.seed(62)
        test_lc1 = Lightcurve(time, np.random.poisson(200, 10000))
        test_lc2 = Lightcurve(time, np.random.poisson(200, 10000))
        cs = AveragedCrossspectrum(test_lc1, test_lc2, segment_size=10, norm="leahy")
        maxpower = np.max(cs.power)
        assert np.all(np.isfinite(cs.classical_significances(threshold=maxpower / 2.0)))

    @pytest.mark.skipif("not HAS_NUMBA")
    def test_deadtime_corr(self):
        tmax = 100.0
        segment_size = 1
        events1 = np.sort(np.random.uniform(0, tmax, 10000))
        events2 = np.sort(np.random.uniform(0, tmax, 10000))
        events1_dt = filter_for_deadtime(events1, deadtime=0.0025)
        events2_dt = filter_for_deadtime(events2, deadtime=0.0025)
        cs_dt = crossspectrum_from_time_array(
            events1_dt,
            events2_dt,
            gti=[[0, tmax]],
            dt=0.001,
            segment_size=segment_size,
            save_all=True,
            norm="leahy",
        )
        # Paralyzable is not implemented yet
        with pytest.raises(NotImplementedError):
            cs = cs_dt.deadtime_correct(
                dead_time=0.0025, rate=np.size(events1_dt) / tmax, paralyzable=True
            )

        cs = cs_dt.deadtime_correct(dead_time=0.0025, rate=np.size(events1_dt) / tmax)
        # Poisson noise has a scatter of sqrt(2/N) in the cospectrum
        assert np.isclose(np.std(cs.power.real), np.sqrt(2 / (tmax / segment_size)), rtol=0.1)


class TestRoundTrip:
    @classmethod
    def setup_class(cls):
        cls.cs = Crossspectrum()
        cls.cs.freq = np.arange(10)
        cls.cs.power = np.random.uniform(0, 10, 10) + 3j
        cls.cs.m = 1
        cls.cs.nphots1 = 34
        cls.cs.nphots2 = 25
        cls.cs.df = 1
        cls.cs.power_err = np.ones_like(cls.cs.power) * (0.5 + 1.0j)

    def _check_equal(self, so, new_so):
        for attr in ["freq", "power"]:
            assert np.allclose(getattr(so, attr), getattr(new_so, attr))

        for attr in ["m", "nphots1", "nphots2"]:
            assert getattr(so, attr) == getattr(new_so, attr)

    def test_astropy_roundtrip(self):
        so = self.cs
        ts = so.to_astropy_table()
        new_so = so.from_astropy_table(ts)
        self._check_equal(so, new_so)

    @pytest.mark.skipif("not _HAS_XARRAY")
    def test_xarray_roundtrip(self):
        so = self.cs
        ts = so.to_xarray()
        new_so = so.from_xarray(ts)

        self._check_equal(so, new_so)

    @pytest.mark.skipif("not _HAS_PANDAS")
    def test_pandas_roundtrip(self):
        so = self.cs
        ts = so.to_pandas()
        new_so = so.from_pandas(ts)

        self._check_equal(so, new_so)

    @pytest.mark.skipif("not _HAS_FLX2XSP")
    def test_save_as_xspec(self):
        so = self.cs
        try:
            so.save_as_xspec("dummy", header_keywords={"TEST": "blabla"})
            for part in ["real", "imag"]:
                for ext in ["pha", "rsp", "txt"]:
                    assert os.path.exists(f"dummy_{part}.{ext}")
                with fits.open(f"dummy_{part}.pha") as hdul:
                    assert hdul[1].header["TEST"] == "blabla"
        finally:
            for part in ["real", "imag"]:
                for ext in ["pha", "rsp", "txt"]:
                    if os.path.exists(f"dummy_{part}.{ext}"):
                        os.unlink(f"dummy_{part}.{ext}")

    @pytest.mark.skipif("_HAS_FLX2XSP")
    def test_save_as_xspec_mock(self):
        from unittest.mock import patch

        def function(blah, root):
            for fnames in [root + ".pha", root + ".rsp", root + ".txt"]:
                with open(fnames, "w") as f:
                    f.write("dummy")

        so = self.cs

        try:
            with patch("stingray.io.run_flx2xsp", side_effect=function) as mock_flx2xsp:
                so.save_as_xspec("dummy")

            for part in ["real", "imag"]:
                for ext in ["pha", "rsp", "txt"]:
                    assert os.path.exists(f"dummy_{part}.{ext}")
        finally:
            for part in ["real", "imag"]:
                for ext in ["pha", "rsp", "txt"]:
                    if os.path.exists(f"dummy_{part}.{ext}"):
                        os.unlink(f"dummy_{part}.{ext}")

    @pytest.mark.skipif("_HAS_FLX2XSP")
    def test_save_as_xspec_fails_noflx2xsp(self):
        so = self.cs
        try:
            with pytest.raises(RuntimeError, match="install and initialize HEASOFT to save"):
                so.save_as_xspec("dummy")
        finally:
            if os.path.exists("dummy_real.txt"):
                os.unlink("dummy_real.txt")

    def test_save_as_xspec_fails_no_df(self):
        so = copy.deepcopy(self.cs)
        so.df = None
        with pytest.raises(
            ValueError, match="crossspectrum object has no attribute 'df' or it is None."
        ):
            so.save_as_xspec("dummy")

    def test_save_as_xspec_fails_no_power_err(self):
        so = copy.deepcopy(self.cs)
        so.power_err = None
        with pytest.raises(
            ValueError, match="crossspectrum object has no attribute 'power_err' or it is None."
        ):
            so.save_as_xspec("dummy")

    @pytest.mark.parametrize("fmt", ["pickle", "hdf5"])
    def test_file_roundtrip(self, fmt):
        so = self.cs
        fname = f"dummy.{fmt}"
        if not _HAS_H5PY and fmt == "hdf5":
            with pytest.raises(Exception) as excinfo:
                so.write(fname, fmt=fmt)
                assert "h5py" in str(excinfo.value)
            return
        so.write(fname, fmt=fmt)
        if fmt == "pickle":
            with pytest.warns(UserWarning, match="Only read pickle files"):
                new_so = so.read(fname, fmt=fmt)
        else:
            new_so = so.read(fname, fmt=fmt)
        os.unlink(fname)

        self._check_equal(so, new_so)

    @pytest.mark.parametrize("fmt", ["ascii", "ascii.ecsv", "fits"])
    def test_file_roundtrip_lossy(self, fmt):
        so = self.cs
        fname = f"dummy.{fmt}"
        with pytest.warns(UserWarning, match=".* output does not serialize the metadata"):
            so.write(fname, fmt=fmt)
        new_so = so.read(fname, fmt=fmt)
        os.unlink(fname)

        self._check_equal(so, new_so)


def _drifting_qpo_dps(amplitude, seed=1, walk_step=None):
    """Dynamical spectrum with a noisy QPO that drifts, crosses a data gap and then jumps.

    The QPO drifts smoothly or, if ``walk_step`` (in bins per segment) is given, does a
    random walk, which goes on unseen during the gap. Returns the object and the true
    QPO position, in frequency bins, in each segment.
    """
    rng = np.random.default_rng(seed)
    nf, nt, m, fwhm = 200, 100, 4, 10
    freq = np.arange(nf) * 1.0 + 1
    time = np.arange(nt) * 1.0 + 0.5
    time[50:] += 30  # 30 missing segments
    if walk_step is None:
        true_idx = 70 + 25 * np.sin(time / 15)
        true_idx[70:] += 60  # the QPO jumps after the gap
    else:
        walk = 100 + np.cumsum(rng.normal(0, walk_step, nt + 30))
        walk[100:] += 60  # the QPO jumps after the gap (segment 70 is at time 100.5)
        # Fold the walk back into bins 20-180
        walk = 180 - np.abs((walk - 20) % 320 - 160)
        true_idx = walk[time.astype(int)]
    lorentz = amplitude / (1 + ((np.arange(nf)[:, None] - true_idx) / (fwhm / 2)) ** 2)
    dps = DynamicalCrossspectrum()
    dps.dyn_ps = rng.chisquare(2 * m, size=(nf, nt)) / (2 * m) * (2 + lorentz)
    dps.freq, dps.df, dps.time, dps.dt, dps.m = freq, 1.0, time, 1.0, m
    return dps, true_idx


def _red_noise_qpo_dps(kind, seed=1):
    """Dynamical spectrum with a drifting QPO on top of steep red noise.

    ``kind`` is "power" (power spectrum), "scaled" (each segment multiplied by a
    different factor, as fractional or absolute normalization do with a variable count
    rate) or "cospectrum" (real part of the cross spectrum of two detectors with
    independent Poisson noise, which scatters around zero). Returns the object, the
    true QPO position in bins and the continuum (red noise plus Poisson level, if any).
    """
    rng = np.random.default_rng(seed)
    nf, nt, m = 200, 100, 4
    freq = np.arange(nf) * 1.0 + 1
    time = np.arange(nt) * 1.0 + 0.5
    true_idx = 100 + 50 * np.sin(time / 15)
    red = 10 * (freq[:, None] / 10) ** -2 * np.ones(nt)
    qpo = 3 / (1 + ((np.arange(nf)[:, None] - true_idx) / 5) ** 2)
    if kind == "cospectrum":

        def amplitudes(var):
            shape = (m, nf, nt)
            return np.sqrt(var / 2) * (rng.normal(size=shape) + 1j * rng.normal(size=shape))

        shared = amplitudes(red + qpo)
        x1, x2 = shared + amplitudes(2.0), shared + amplitudes(2.0)
        dyn_ps, continuum = np.real(x1 * np.conj(x2)).mean(axis=0), red
    else:
        continuum = red + 2
        dyn_ps = rng.chisquare(2 * m, size=(nf, nt)) / (2 * m) * (continuum + qpo)
        if kind == "scaled":
            factors = np.exp(rng.normal(0, 0.5, nt))
            dyn_ps, continuum = dyn_ps * factors, continuum * factors
    dps = DynamicalCrossspectrum()
    dps.dyn_ps = dyn_ps
    dps.freq, dps.df, dps.time, dps.dt, dps.m = freq, 1.0, time, 1.0, m
    return dps, true_idx, continuum


class TestDynamicalCrossspectrum(object):
    def setup_class(cls):
        # generate timestamps
        timestamps = np.arange(0.005, 100.01, 0.01)
        dt = 0.01
        freq = 25 + 1.2 * np.sin(2 * np.pi * timestamps / 130)
        # variability signal with drifiting frequency
        vari = 25 * np.sin(2 * np.pi * freq * timestamps)
        signal = vari + 50
        # create a lightcurve
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)

            lc = Lightcurve(timestamps, signal, dt=dt, gti=[[0, 100]])

        cls.lc = lc

        # Simple lc to demonstrate rebinning of dyn ps
        # Simple lc to demonstrate rebinning of dyn ps
        test_times = np.arange(16)
        test_counts = [2, 3, 1, 3, 1, 5, 2, 1, 4, 2, 2, 2, 3, 4, 1, 7]
        cls.lc_test = Lightcurve(test_times, test_counts)

        # Two bands with the same 2 Hz sinusoid of constant fractional rms, on mean
        # count rates that double halfway through. The bands have different count
        # rates and independent Poisson noise. With norm="frac" and a per-segment
        # mean, the columns of the dynamical cross spectrum should not change
        # across the step.
        dt = 1 / 64
        tseg = 512.0
        times = (np.arange(int(tseg / dt)) + 0.5) * dt
        mean_rate = np.where(times < tseg / 2, 200.0, 400.0)
        rate = mean_rate * (1 + 0.1 * np.sqrt(2) * np.sin(2 * np.pi * 2.0 * times))
        counts1 = np.random.RandomState(12345).poisson(rate * dt).astype(float)
        counts2 = np.random.RandomState(54321).poisson(0.5 * rate * dt).astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            cls.lc_step1 = Lightcurve(times, counts1, dt=dt, skip_checks=True, gti=[[0, tseg]])
            cls.lc_step2 = Lightcurve(times, counts2, dt=dt, skip_checks=True, gti=[[0, tseg]])

    def test_bad_args(self):
        with pytest.raises(TypeError, match=".must all be specified"):
            _ = DynamicalCrossspectrum(1)

    def test_with_short_seg_size(self):
        with pytest.raises(ValueError):
            dps = DynamicalCrossspectrum(self.lc, self.lc, segment_size=0)

    def test_works_with_events(self):
        lc = copy.deepcopy(self.lc)
        lc.counts = np.floor(lc.counts)
        ev = EventList.from_lc(lc)
        dps = DynamicalCrossspectrum(lc, lc, segment_size=10)
        with pytest.raises(ValueError):
            # Without dt, it fails
            _ = DynamicalCrossspectrum(ev, ev, segment_size=10)

        dps_ev = DynamicalCrossspectrum(ev, ev, segment_size=10, sample_time=self.lc.dt)
        assert np.allclose(dps.dyn_ps, dps_ev.dyn_ps)
        with pytest.warns(UserWarning, match="When using power_colors, complex "):
            dps_ev.power_colors(freq_edges=[1 / 5, 1 / 2, 1, 2.0, 16.0])

    def test_rms_is_correct(self):
        lc = copy.deepcopy(self.lc)
        # Create a clear variable signal with an exponential decay
        lc.counts = np.random.poisson(100000 * np.exp(-(lc.time) / 100))

        dps = DynamicalCrossspectrum(lc, lc, segment_size=10, norm="leahy")
        with pytest.warns(UserWarning, match="All power spectral bins have M<30"):
            rms, rmse = dps.compute_rms(1 / 5, 16.0, poisson_noise_level=2)

        ps = AveragedPowerspectrum()
        ps.freq = dps.freq
        ps.power = dps.dyn_ps.T[0]
        ps.unnorm_power = ps.power / dps.unnorm_conversion
        ps.df = dps.df
        ps.m = dps.m
        ps.n = dps.freq.size
        ps.dt = lc.dt
        ps.norm = dps.norm
        ps.k = 1
        ps.nphots = (dps.nphots1 * dps.nphots2) ** 0.5
        with pytest.warns(UserWarning, match="All power spectral bins have M<30"):
            rms2, rmse2 = ps.compute_rms(1 / 5, 16.0, poisson_noise_level=2)
        assert np.isclose(rms[0], rms2)
        assert np.isclose(rmse[0], rmse2, rtol=0.01)

    @pytest.mark.parametrize("use_common_mean", [True, False])
    def test_use_common_mean_matches_averaged_crossspectrum(self, use_common_mean):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dcs = DynamicalCrossspectrum(
                self.lc, self.lc, segment_size=3, norm="frac", use_common_mean=use_common_mean
            )
            acs = AveragedCrossspectrum(
                self.lc,
                self.lc,
                segment_size=3,
                norm="frac",
                use_common_mean=use_common_mean,
                save_all=True,
                silent=True,
            )
        assert np.allclose(dcs.dyn_ps, np.array(acs.cs_all).T)

    def test_use_common_mean_defaults_to_true(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            default = DynamicalCrossspectrum(self.lc, self.lc, segment_size=3, norm="frac")
            common = DynamicalCrossspectrum(
                self.lc, self.lc, segment_size=3, norm="frac", use_common_mean=True
            )
        assert default.use_common_mean is True
        assert np.array_equal(default.dyn_ps, common.dyn_ps)
        assert np.ndim(default.unnorm_conversion) == 0

    def test_per_segment_conversion_is_an_array(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dcs = DynamicalCrossspectrum(
                self.lc, self.lc, segment_size=3, norm="frac", use_common_mean=False
            )
        assert np.size(dcs.unnorm_conversion) == dcs.dyn_ps.shape[1]

    def test_compute_rms_with_per_segment_mean(self):
        lc1, lc2 = self.lc_step1, self.lc_step2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            common = DynamicalCrossspectrum(lc1, lc2, segment_size=8.0, norm="frac")
            per_segment = DynamicalCrossspectrum(
                lc1, lc2, segment_size=8.0, norm="frac", use_common_mean=False
            )
            rms_common, _ = common.compute_rms(1.5, 2.5)
            rms_seg, _ = per_segment.compute_rms(1.5, 2.5)
        rms_common = np.asarray(rms_common).real
        rms_seg = np.asarray(rms_seg).real
        first = common.time < lc1.tseg / 2
        assert np.size(per_segment.nphots_all) == per_segment.dyn_ps.shape[1]
        # With a common mean, the rms is relative to the mean of the whole observation.
        assert rms_common[~first].mean() / rms_common[first].mean() > 1.5
        # With a per-segment mean, the injected 10% rms is recovered on both sides.
        assert np.isclose(rms_seg[first].mean(), 0.1, atol=0.01)
        assert np.isclose(rms_seg[~first].mean(), 0.1, atol=0.01)

    def test_works_with_events_and_its_complex(self):
        lc = copy.deepcopy(self.lc)
        lc.counts = np.random.poisson(10, size=lc.counts.size)
        ev1 = EventList()
        ev1.simulate_times(lc)
        ev2 = EventList()
        ev2.simulate_times(lc)

        dps_ev = DynamicalCrossspectrum(ev1, ev2, segment_size=10, sample_time=self.lc.dt)
        assert np.iscomplexobj(dps_ev.dyn_ps)
        assert np.any(dps_ev.dyn_ps.imag > dps_ev.dyn_ps.real)
        assert np.any(dps_ev.dyn_ps.imag < 0)
        assert np.any(dps_ev.dyn_ps.imag > 0)

    def test_with_long_seg_size(self):
        with pytest.raises(ValueError):
            dps = DynamicalCrossspectrum(self.lc, self.lc, segment_size=1000)

    def test_silent_suppresses_the_progress_bar(self, capsys):
        """``silent=True`` keeps the progress bar off stderr and leaves the matrix alone."""
        loud = DynamicalCrossspectrum(self.lc, self.lc, segment_size=3)
        bar = capsys.readouterr().err
        quiet = DynamicalCrossspectrum(self.lc, self.lc, segment_size=3, silent=True)
        assert capsys.readouterr().err == ""
        assert np.allclose(quiet.dyn_ps, loud.dyn_ps)
        if importlib.util.find_spec("tqdm") is not None:
            assert bar != ""

    def test_matrix(self):
        dps = DynamicalCrossspectrum(self.lc, self.lc, segment_size=3)
        nsegs = int(self.lc.tseg / dps.segment_size)
        nfreq = int((1 / self.lc.dt) / (2 * (dps.freq[1] - dps.freq[0])) - (1 / self.lc.tseg))
        assert dps.dyn_ps.shape == (nfreq, nsegs)

    def test_trace_maximum_without_boundaries(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dps = DynamicalCrossspectrum(self.lc, self.lc, segment_size=3)
        max_pos = dps.trace_maximum()

        assert np.max(dps.freq[max_pos]) <= 1 / self.lc.dt
        assert np.min(dps.freq[max_pos]) >= 1 / dps.segment_size

    def test_trace_maximum_with_boundaries(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dps = DynamicalCrossspectrum(self.lc, self.lc, segment_size=3)
        minfreq = 21
        maxfreq = 24
        # The signal (25 Hz) is just above the band, so the maximum is at its edge
        with pytest.warns(UserWarning, match="band edge"):
            max_pos = dps.trace_maximum(min_freq=minfreq, max_freq=maxfreq)

        assert np.max(dps.freq[max_pos]) <= maxfreq
        assert np.min(dps.freq[max_pos]) >= minfreq

    def test_size_of_trace_maximum(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dps = DynamicalCrossspectrum(self.lc, self.lc, segment_size=3)
        max_pos = dps.trace_maximum()
        nsegs = int(self.lc.tseg / dps.segment_size)
        assert len(max_pos) == nsegs

    def test_trace_maximum_stays_in_band_and_skips_nans(self):
        """A value equal to the in-band maximum outside the band, or a NaN inside it,
        must not change the result."""
        dps = DynamicalCrossspectrum()
        dps.freq = np.arange(6) * 1.0
        dps.dyn_ps = np.array([[5.0, 1, 2, 5, 1, np.nan]]).T
        assert np.array_equal(dps.trace_maximum(min_freq=1.5), [3])

    @pytest.mark.parametrize("smooth_bins", [None, 9, 10])
    def test_trace_maximum_interpolates_between_bins(self, smooth_bins):
        """On a noiseless Lorentzian centred between two bins, interpolation finds the
        centre to a small fraction of a bin, with or without smoothing."""
        dps = DynamicalCrossspectrum()
        dps.freq = np.arange(100) * 1.0
        dps.dyn_ps = 1 / (1 + ((dps.freq[:, None] - [40.3, 60.7]) / 5) ** 2)
        pos = dps.trace_maximum(smooth_bins=smooth_bins, interpolate=True)
        assert np.allclose(pos, [40.3, 60.7], atol=0.05)

    def test_trace_maximum_smoothing_rejects_noise_peaks(self):
        """Smoothing over about the QPO width cuts the number of segments where a
        single-bin noise spike beats a weak QPO."""
        dps, true_idx = _drifting_qpo_dps(amplitude=3)
        bad_plain = np.abs(dps.trace_maximum() - true_idx) > 10
        bad_smooth = np.abs(dps.trace_maximum(smooth_bins=10) - true_idx) > 10
        assert bad_plain.sum() > 5
        assert bad_smooth.sum() <= 4

    @pytest.mark.parametrize("amplitude, walk_step", [(1.5, None), (3, 10), (1.0, 2)])
    def test_trace_maximum_track_follows_qpo_across_gap_and_jump(self, amplitude, walk_step):
        """Fitting the whole track follows a QPO through a data gap and a sudden jump, when
        it is too weak to find segment by segment, when it wanders fast, and when it is so
        weak that most per-segment maxima are noise (which must not inflate the drift)."""
        dps, true_idx = _drifting_qpo_dps(amplitude=amplitude, walk_step=walk_step)
        smooth = dps.trace_maximum(smooth_bins=10, interpolate=True)
        track = dps.trace_maximum(smooth_bins=10, interpolate=True, track=True)
        n_bad_smooth = np.sum(np.abs(smooth - true_idx) > 10)
        n_bad_track = np.sum(np.abs(track - true_idx) > 10)
        assert n_bad_track <= max(n_bad_smooth // 5, 1)

    @pytest.mark.parametrize("track", [False, True])
    def test_trace_maximum_smoothing_does_not_favour_band_edges(self, track):
        """In pure noise, smoothing must not make the maxima land near the band edges
        more often than their share of the band (10% here)."""
        rng = np.random.default_rng(0)
        dps = DynamicalCrossspectrum()
        dps.dyn_ps = rng.chisquare(8, size=(200, 400)) / 8
        dps.freq, dps.time, dps.dt = np.arange(200) + 1.0, np.arange(400) + 0.5, 1.0
        # In pure noise, the track also warns that it may not follow a QPO
        with (
            pytest.warns(UserWarning, match="gain over chance")
            if track
            else contextlib.nullcontext()
        ):
            pos = dps.trace_maximum(smooth_bins=10, track=track)
        assert np.mean((pos < 10) | (pos >= 190)) < 0.15

    def test_trace_maximum_track_warns_when_no_better_than_noise(self):
        """In pure noise the track still returns a path: it must warn that this path
        collects no more power than paths through scrambled data (gain close to 0)."""
        rng = np.random.default_rng(0)
        dps = DynamicalCrossspectrum()
        dps.dyn_ps = rng.chisquare(8, size=(100, 60)) / 8
        dps.freq, dps.time, dps.dt = np.arange(100) + 1.0, np.arange(60) + 0.5, 1.0
        with pytest.warns(
            UserWarning, match=r"gain over chance is only -?0\.\d+, consistent with noise"
        ):
            dps.trace_maximum(smooth_bins=5, track=True)

    def test_trace_maximum_track_no_noise_warning_in_narrow_band(self):
        """A strong QPO that fills a good part of the band leaves too little noise to
        compare the track with: it must not be reported as noise."""
        dps, true_idx = _drifting_qpo_dps(amplitude=3)
        good = slice(0, 50)  # before the gap and the jump
        dps.dyn_ps, dps.time = dps.dyn_ps[:, good], dps.time[good]
        track = dps.trace_maximum(min_freq=64, max_freq=98, smooth_bins=10, track=True)
        assert np.all(np.abs(track - true_idx[good]) < 10)

    @pytest.mark.parametrize(
        "kind, continuum",
        [("power", "median"), ("scaled", "median"), ("cospectrum", "median"), ("power", "model")],
    )
    def test_trace_maximum_continuum(self, kind, continuum):
        """With red noise the track sticks to the lowest frequencies, with a warning;
        removing the continuum, estimated from the data or given as a model, lets it
        follow the QPO (and no warning is raised), for any normalization and for
        cospectra that scatter around zero."""
        dps, true_idx, model = _red_noise_qpo_dps(kind)
        kw = dict(smooth_bins=10, track=True)
        if kind == "power":
            with pytest.warns(UserWarning, match="band edge"):
                assert np.all(dps.trace_maximum(**kw) < 10)
        if continuum == "model":
            continuum = model
        track = dps.trace_maximum(continuum=continuum, **kw)
        assert np.sum(np.abs(track - true_idx) > 10) <= 2

    def test_trace_maximum_continuum_invalid(self):
        """An unknown continuum option, or a median over too few segments, is refused."""
        dps, _, _ = _red_noise_qpo_dps("power")
        with pytest.raises(ValueError, match="continuum"):
            dps.trace_maximum(continuum="mean")
        dps.dyn_ps = dps.dyn_ps[:, :2]
        with pytest.raises(ValueError, match="at least 3"):
            dps.trace_maximum(continuum="median")

    def test_rebin_small_dt(self):
        segment_size = 3
        dps = DynamicalCrossspectrum(self.lc_test, self.lc_test, segment_size=segment_size)
        with pytest.raises(ValueError):
            dps.rebin_time(dt_new=2.0)

    def test_rebin_small_df(self):
        segment_size = 3
        dps = DynamicalCrossspectrum(self.lc, self.lc, segment_size=segment_size)
        with pytest.raises(ValueError):
            dps.rebin_frequency(df_new=dps.df / 2.0)

    def test_rebin_time_sum_method(self):
        segment_size = 3
        dt_new = 6.0
        rebin_time = np.array([2.5, 8.5])
        rebin_dps = np.array([[1.73611111, 0.81018519]])
        dps = DynamicalCrossspectrum(self.lc_test, self.lc_test, segment_size=segment_size)
        new_dps = dps.rebin_time(dt_new=dt_new, method="sum")
        assert np.allclose(new_dps.time, rebin_time)
        assert np.allclose(new_dps.dyn_ps, rebin_dps)
        assert np.isclose(new_dps.dt, dt_new)

    def test_rebin_n(self):
        segment_size = 3
        dt_new = 6.0
        rebin_time = np.array([2.5, 8.5])
        rebin_dps = np.array([[1.73611111, 0.81018519]])
        dps = DynamicalCrossspectrum(self.lc_test, self.lc_test, segment_size=segment_size)
        new_dps = dps.rebin_by_n_intervals(n=2, method="sum")
        assert np.allclose(new_dps.time, rebin_time)
        assert np.allclose(new_dps.dyn_ps, rebin_dps)
        assert np.isclose(new_dps.dt, dt_new)

    def test_rebin_n_average(self):
        segment_size = 3
        dt_new = 6.0
        rebin_time = np.array([2.5, 8.5])
        rebin_dps = np.array([[1.73611111, 0.81018519]])
        dps = DynamicalCrossspectrum(self.lc_test, self.lc_test, segment_size=segment_size)
        new_dps = dps.rebin_by_n_intervals(n=2, method="average")
        assert np.allclose(new_dps.time, rebin_time)
        assert np.allclose(new_dps.dyn_ps, rebin_dps / 2)
        assert np.isclose(new_dps.dt, dt_new)

    def test_rebin_n_warns_for_non_integer(self):
        segment_size = 3
        dt_new = 6.0
        rebin_time = np.array([2.5, 8.5])
        rebin_dps = np.array([[1.73611111, 0.81018519]])
        dps = DynamicalCrossspectrum(self.lc_test, self.lc_test, segment_size=segment_size)
        with pytest.warns(UserWarning, match="n must be an integer. Casting to int"):
            new_dps = dps.rebin_by_n_intervals(n=2.1, method="sum")
        assert np.allclose(new_dps.time, rebin_time)
        assert np.allclose(new_dps.dyn_ps, rebin_dps)
        assert np.isclose(new_dps.dt, dt_new)

    def test_rebin_n_fails_for_n_lt_1(self):
        segment_size = 3

        dps = DynamicalCrossspectrum(self.lc_test, self.lc_test, segment_size=segment_size)
        with pytest.raises(ValueError, match="n must be >= 1"):
            _ = dps.rebin_by_n_intervals(n=0)
        dps2 = dps.rebin_by_n_intervals(n=1)
        assert np.allclose(dps2.dyn_ps, dps.dyn_ps)

    def test_rebin_n_copies_for_n_1(self):
        segment_size = 3

        dps = DynamicalCrossspectrum(self.lc_test, self.lc_test, segment_size=segment_size)
        dps2 = dps.rebin_by_n_intervals(n=1)
        assert np.allclose(dps2.dyn_ps, dps.dyn_ps)

    def test_rebin_frequency_sum_method(self):
        segment_size = 50
        df_new = 10.0
        rebin_freq = np.array([5.01, 15.01, 25.01, 35.01])
        rebin_dps = np.array(
            [
                [
                    [1.71989342e-04, 6.42756881e-05],
                    [7.54455204e-04, 2.14785049e-04],
                    [6.24831554e00, 6.24984615e00],
                    [6.71135792e-04, 7.42516599e-05],
                ]
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dps = DynamicalCrossspectrum(self.lc, self.lc, segment_size=segment_size)
        new_dps = dps.rebin_frequency(df_new=df_new, method="sum")
        assert np.allclose(new_dps.freq, rebin_freq)
        assert np.allclose(new_dps.dyn_ps, rebin_dps, atol=0.01)
        assert np.isclose(new_dps.df, df_new)

    @pytest.mark.parametrize("method", ["mean", "average"])
    def test_rebin_time_mean_method(self, method):
        segment_size = 3
        dt_new = 6.0
        rebin_time = np.array([2.5, 8.5])
        rebin_dps = np.array([[1.73611111, 0.81018519]]) / 2

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dps = DynamicalCrossspectrum(self.lc_test, self.lc_test, segment_size=segment_size)
        new_dps = dps.rebin_time(dt_new=dt_new, method=method)
        assert np.allclose(new_dps.time, rebin_time)
        assert np.allclose(new_dps.dyn_ps, rebin_dps)
        assert np.isclose(new_dps.dt, dt_new)

    @pytest.mark.parametrize("method", ["mean", "average"])
    def test_rebin_frequency_mean_method(self, method):
        segment_size = 50
        df_new = 10.0
        rebin_freq = np.array([5.01, 15.01, 25.01, 35.01])
        rebin_dps = (
            np.array(
                [
                    [
                        [1.71989342e-04, 6.42756881e-05],
                        [7.54455204e-04, 2.14785049e-04],
                        [6.24831554e00, 6.24984615e00],
                        [6.71135792e-04, 7.42516599e-05],
                    ]
                ]
            )
            / 500
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dps = DynamicalCrossspectrum(self.lc, self.lc, segment_size=segment_size)
        new_dps = dps.rebin_frequency(df_new=df_new, method=method)
        assert np.allclose(new_dps.freq, rebin_freq)
        assert np.allclose(new_dps.dyn_ps, rebin_dps, atol=0.00001)
        assert np.isclose(new_dps.df, df_new)

    def test_shift_and_add(self):
        power_list = [[2, 5, 2, 2, 2], [1, 1, 5, 1, 1], [3, 3, 3, 5, 3]]
        power_list = np.array(power_list).T
        freqs = np.arange(5) * 0.1
        f0_list = [0.1, 0.2, 0.3, 0.4]
        dps = DynamicalCrossspectrum()
        dps.dyn_ps = power_list
        dps.freq = freqs
        dps.df = 0.1
        dps.m = 1
        output = dps.shift_and_add(f0_list, nbins=5)
        assert np.array_equal(output.m, [2, 3, 3, 3, 2])
        assert np.array_equal(output.power, [2.0, 2.0, 5.0, 2.0, 1.5])
        assert np.allclose(output.freq, [0.05, 0.15, 0.25, 0.35, 0.45])

    def test_shift_and_add_recovers_phase_lag(self):
        """Shifting and adding the cross spectra of a signal with a drifting frequency gives the
        simulated phase lag between the two light curves, 0.6 radians."""
        dt = 1 / 64
        f0_list = np.array([8.0, 10.0, 12.0, 9.0])
        time = (np.arange(4 * 64) + 0.5) * dt
        phase = 2 * np.pi * np.repeat(f0_list, 64) * time
        lc1, lc2 = [
            Lightcurve(time, 100 + 10 * np.cos(phase + lag), dt=dt, gti=[[0, 4]])
            for lag in (0, 0.6)
        ]
        dps = DynamicalCrossspectrum(lc1, lc2, segment_size=1, norm="leahy")

        output = dps.shift_and_add(f0_list, nbins=5)

        peak = np.argmax(np.abs(output.power))
        assert np.isclose(np.angle(output.power[peak]), 0.6)


class TestAveragedCrossspectrumOverlap(object):
    def setup_class(self):
        tstart = 0.0
        tend = 1.0
        dt = np.longdouble(0.0001)

        time = np.arange(tstart + 0.5 * dt, tend + 0.5 * dt, dt)

        counts1 = np.random.poisson(1, size=time.shape[0])
        counts2 = np.random.poisson(1, size=time.shape[0]) + counts1

        self.lc1 = Lightcurve(time, counts1, gti=[[tstart, tend]], dt=dt)
        self.lc2 = Lightcurve(time, counts2, gti=[[tstart, tend]], dt=dt)

        self.cs = AveragedCrossspectrum(
            self.lc1, self.lc2, segment_size=1, save_all=True, channels_overlap=True
        )

    def test_save_all(self):
        cs = AveragedCrossspectrum(
            self.lc1, self.lc2, segment_size=1, save_all=True, channels_overlap=True
        )
        assert hasattr(self.cs, "cs_all")

    def test_rebin_with_valid_type_attribute(self):
        new_df = 2
        aps = AveragedCrossspectrum(
            self.lc1, self.lc2, segment_size=1, norm="leahy", channels_overlap=True
        )

        assert aps.rebin(df=new_df)

    @pytest.mark.parametrize("err_dist", ["poisson", "gauss"])
    def test_with_iterable_of_lightcurves(self, err_dist):
        def iter_lc(lc, n):
            "Generator of n parts of lc."
            t0 = int(len(lc) / n)
            t = t0
            i = 0
            while True:
                lc_seg = lc[i:t]
                yield lc_seg
                if t + t0 > len(lc):
                    break
                else:
                    i, t = t, t + t0

        lc1 = copy.deepcopy(self.lc1)
        lc2 = copy.deepcopy(self.lc2)
        lc1.err_dist = lc2.err_dist = err_dist
        with pytest.warns(UserWarning) as record:
            cs = AveragedCrossspectrum(
                iter_lc(self.lc1, 1), iter_lc(self.lc2, 1), segment_size=1, channels_overlap=True
            )
        message = "The averaged Cross spectrum from a generator "

        assert np.any([message in r.message.args[0] for r in record])

    def test_with_multiple_lightcurves_variable_length(self):
        gti = [[0, 0.05], [0.05, 0.5], [0.555, 1.0]]
        lc1 = copy.deepcopy(self.lc1)
        lc1.gti = gti
        lc2 = copy.deepcopy(self.lc2)
        lc2.gti = gti

        lc1_split = lc1.split_by_gti()
        lc2_split = lc2.split_by_gti()

        cs = AveragedCrossspectrum(
            lc1_split,
            lc2_split,
            segment_size=0.05,
            norm="leahy",
            silent=True,
            channels_overlap=True,
        )

    def test_coherence(self):
        coh = self.cs.raw_coherence()

        assert len(coh[0]) == 4999
        assert len(coh[1]) == 4999

    def test_old_coherence_warns(self):
        with pytest.warns(DeprecationWarning, match="The `coherence` method is deprecated."):
            coh = self.cs.coherence()

        assert len(coh[0]) == 4999
        assert len(coh[1]) == 4999

    def test_intrinsic_coherence(self):
        with pytest.warns(UserWarning) as w:
            coh = self.cs.intrinsic_coherence()

        assert len(coh[0]) == 4999
        assert len(coh[1]) == 4999

    def test_normalize_crossspectrum(self):
        cs1 = Crossspectrum(self.lc1, self.lc2, norm="leahy", channels_overlap=True)
        cs2 = Crossspectrum(
            self.lc1, self.lc2, norm="leahy", power_type="all", channels_overlap=True
        )
        cs3 = Crossspectrum(
            self.lc1, self.lc2, norm="leahy", power_type="real", channels_overlap=True
        )
        cs4 = Crossspectrum(
            self.lc1, self.lc2, norm="leahy", power_type="absolute", channels_overlap=True
        )
        assert np.allclose(cs1.power.real, cs3.power)
        assert np.all(np.isclose(np.abs(cs2.power), cs4.power, atol=0.0001))

    def test_normalize_crossspectrum_with_method_inplace(self):
        cs1 = AveragedCrossspectrum.from_lightcurve(
            self.lc1, self.lc2, segment_size=1, norm="abs", channels_overlap=True
        )
        cs2 = cs1.to_norm("leahy", inplace=True)
        cs3 = cs1.to_norm("leahy", inplace=False)
        assert cs3 is not cs1
        assert cs2 is cs1

    @pytest.mark.parametrize("norm1", ["leahy", "abs", "frac", "none"])
    @pytest.mark.parametrize("norm2", ["leahy", "abs", "frac", "none"])
    def test_normalize_crossspectrum_with_method(self, norm1, norm2):
        cs1 = AveragedCrossspectrum.from_lightcurve(
            self.lc1, self.lc2, segment_size=1, norm=norm1, channels_overlap=True
        )
        cs2 = AveragedCrossspectrum.from_lightcurve(
            self.lc1, self.lc2, segment_size=1, norm=norm2, channels_overlap=True
        )
        cs3 = cs2.to_norm(norm1)
        for attr in ["power", "power_err", "unnorm_power", "unnorm_power_err"]:
            assert np.allclose(getattr(cs1, attr), getattr(cs3, attr))
            assert np.allclose(getattr(cs1.pds1, attr), getattr(cs3.pds1, attr))
            assert np.allclose(getattr(cs1.pds2, attr), getattr(cs3.pds2, attr))

    @pytest.mark.parametrize("f", [None, 1.5])
    @pytest.mark.parametrize("norm", ["leahy", "abs", "frac", "none"])
    def test_rebin_factor_rebins_all_attrs(self, f, norm):
        cs1 = AveragedCrossspectrum.from_lightcurve(
            self.lc1, self.lc2, segment_size=1, norm=norm, channels_overlap=True
        )
        # N.B.: if f is not None, df gets ignored.
        new_cs = cs1.rebin(df=1.5, f=f)
        N = new_cs.freq.size
        for attr in ["power", "power_err", "unnorm_power", "unnorm_power_err"]:
            assert hasattr(new_cs, attr) and getattr(new_cs, attr).size == N
            assert hasattr(new_cs.pds1, attr) and getattr(new_cs.pds1, attr).size == N
            assert hasattr(new_cs.pds2, attr) and getattr(new_cs.pds2, attr).size == N

        for attr in cs1.meta_attrs():
            if attr not in ["df", "gti", "m"]:
                assert getattr(cs1, attr) == getattr(new_cs, attr)

    @pytest.mark.parametrize("norm", ["leahy", "abs", "frac", "none"])
    def test_rebin_factor_log_rebins_all_attrs(self, norm):
        cs1 = AveragedCrossspectrum.from_lightcurve(
            self.lc1, self.lc2, segment_size=1, norm=norm, channels_overlap=True
        )
        new_cs = cs1.rebin_log(0.03)
        N = new_cs.freq.size
        for attr in ["power", "power_err", "unnorm_power", "unnorm_power_err"]:
            assert hasattr(new_cs, attr) and getattr(new_cs, attr).size == N
            assert hasattr(new_cs.pds1, attr) and getattr(new_cs.pds1, attr).size == N
            assert hasattr(new_cs.pds2, attr) and getattr(new_cs.pds2, attr).size == N

        for attr in cs1.meta_attrs():
            if attr not in ["df", "gti", "m", "k"]:
                assert np.all(getattr(cs1, attr) == getattr(new_cs, attr))

    def test_rebin(self):
        new_cs = self.cs.rebin(df=1.5)
        assert hasattr(new_cs, "dt") and new_cs.dt is not None
        assert new_cs.df == 1.5
        new_cs.time_lag()

    def test_rebin_factor(self):
        new_cs = self.cs.rebin(f=1.5)
        assert hasattr(new_cs, "dt") and new_cs.dt is not None
        assert new_cs.df == self.cs.df * 1.5
        new_cs.time_lag()

    def test_rebin_log(self):
        # For now, just verify that it doesn't crash
        new_cs = self.cs.rebin_log(f=0.1)
        assert hasattr(new_cs, "dt") and new_cs.dt is not None
        assert isinstance(new_cs, type(self.cs))
        new_cs.time_lag()

    def test_rebin_log_returns_complex_values_and_errors(self):
        # For now, just verify that it doesn't crash
        new_cs = self.cs.rebin_log(f=0.1)
        assert np.iscomplexobj(new_cs.power[0])
        assert np.iscomplexobj(new_cs.power_err[0])


class TestCrossspectrumNufft(object):
    """Test ``ft_method`` in the cross spectrum classes, static methods and
    module functions.

    The NUFFT itself (segmentation, normalizations, Poisson level, sign
    convention) is tested in ``test_fourier.py``. Here we test that every entry
    point that accepts event data passes ``ft_method`` on, and that the classes
    refuse the NUFFT for light curves instead of ignoring it.
    """

    entry_points = [
        "Crossspectrum",
        "AveragedCrossspectrum",
        "Crossspectrum.from_events",
        "Crossspectrum.from_time_array",
        "crossspectrum_from_events",
        "crossspectrum_from_time_array",
    ]

    @classmethod
    def setup_class(cls):
        # A generator of its own, so as not to change the random numbers drawn
        # by the other tests in this module
        rng = np.random.default_rng(20261119)
        cls.dt = 0.01
        cls.segment_size = 5.0
        cls.gti = np.asanyarray([[0.0, 30.0], [40.0, 62.0]])
        # Events at the bin centres of a grid of step dt inside the GTIs, for
        # which the NUFFT and FFT cross spectra are equal: the extra phase of the
        # NUFFT amplitudes is the same in both channels and cancels
        grid = np.concatenate([np.arange(g0, g1, cls.dt) for g0, g1 in cls.gti]) + cls.dt / 2
        counts1 = rng.poisson(3, grid.size)
        counts2 = rng.poisson(2, grid.size)
        cls.grid_times = (np.repeat(grid, counts1), np.repeat(grid, counts2))
        # Events at random times. Binning moves each event to its bin centre,
        # so here the NUFFT and FFT cross spectra differ
        t0, t1 = cls.gti[0, 0], cls.gti[-1, 1]
        cls.random_times = tuple(np.sort(rng.uniform(t0, t1, t.size)) for t in cls.grid_times)
        # The binned counts of the first GTI, as light curves and as lists of
        # light curves
        first = grid < cls.gti[0, 1]
        cls.lc1, cls.lc2 = (
            Lightcurve(grid[first], c[first], dt=cls.dt, gti=cls.gti[:1], skip_checks=True)
            for c in (counts1, counts2)
        )
        cls.lc_list1 = [cls.lc1[:1000], cls.lc1[1000:2000]]
        cls.lc_list2 = [cls.lc2[:1000], cls.lc2[1000:2000]]

    def _spectrum(self, entry_point, ft_method, times):
        dt, size, gti = self.dt, self.segment_size, self.gti
        t1, t2 = times
        ev1, ev2 = EventList(t1, gti=gti), EventList(t2, gti=gti)
        # A single cross spectrum, from the first GTI only
        end = gti[0, 1]
        ev1_single = EventList(t1[t1 < end], gti=gti[:1])
        ev2_single = EventList(t2[t2 < end], gti=gti[:1])
        kw = dict(silent=True, ft_method=ft_method)
        make = {
            "Crossspectrum": lambda: Crossspectrum(
                ev1_single, ev2_single, dt=dt, ft_method=ft_method
            ),
            "AveragedCrossspectrum": lambda: AveragedCrossspectrum(ev1, ev2, size, dt=dt, **kw),
            "Crossspectrum.from_events": lambda: Crossspectrum.from_events(
                ev1, ev2, dt, size, **kw
            ),
            "Crossspectrum.from_time_array": lambda: Crossspectrum.from_time_array(
                t1, t2, dt, size, gti=gti, **kw
            ),
            "crossspectrum_from_events": lambda: crossspectrum_from_events(
                ev1, ev2, dt, size, **kw
            ),
            "crossspectrum_from_time_array": lambda: crossspectrum_from_time_array(
                t1, t2, dt, size, gti, **kw
            ),
        }
        return make[entry_point]()

    @pytest.mark.skipif("not HAS_FINUFFT")
    @pytest.mark.parametrize("entry_point", entry_points)
    def test_nufft_and_fft_are_equal_on_grid(self, entry_point):
        """The NUFFT gives the same cross spectrum as the FFT, of the same class
        (single or averaged), through every entry point."""
        spec_fft = self._spectrum(entry_point, "fft", self.grid_times)
        spec_nufft = self._spectrum(entry_point, "nufft", self.grid_times)
        assert type(spec_nufft) is type(spec_fft)
        assert spec_nufft.m == spec_fft.m
        assert spec_nufft.n == spec_fft.n
        assert np.allclose(spec_nufft.freq, spec_fft.freq)
        assert np.allclose(spec_nufft.power, spec_fft.power, rtol=1e-6)

    @pytest.mark.skipif("not HAS_FINUFFT")
    @pytest.mark.parametrize("entry_point", entry_points)
    def test_nufft_and_fft_differ_off_grid(self, entry_point):
        """The equality test above would also pass if ``ft_method`` were dropped
        on the way, because both spectra would then use the FFT. For events at
        random times the two methods give different cross spectra, so the
        spectrum only changes if ``ft_method`` reaches ``fourier.py``."""
        spec_fft = self._spectrum(entry_point, "fft", self.random_times)
        spec_nufft = self._spectrum(entry_point, "nufft", self.random_times)
        assert spec_nufft.m == spec_fft.m
        assert np.allclose(spec_nufft.freq, spec_fft.freq)
        assert not np.allclose(spec_nufft.power, spec_fft.power)

    @pytest.mark.skipif("not HAS_FINUFFT")
    @pytest.mark.parametrize("entry_point", entry_points)
    def test_spectrum_records_nufft(self, entry_point):
        """The spectrum records that it was calculated with the NUFFT, so that
        later steps (e.g. ``deadtime_correct``) know the events were not binned.
        Only "nufft" is tested here, since "fft" is the default (see below)."""
        spec = self._spectrum(entry_point, "nufft", self.random_times)
        assert spec.ft_method == "nufft"

    def test_light_curve_and_empty_spectra_record_fft(self):
        assert Crossspectrum(self.lc1, self.lc2).ft_method == "fft"
        assert Crossspectrum().ft_method == "fft"

    @pytest.mark.skipif("not HAS_FINUFFT")
    def test_deadtime_correct_nufft_is_unbinned(self):
        """A NUFFT cross spectrum is corrected with the unbinned Vikhlinin model, not
        the binned Zhang one, since its events were never binned. Whether that model
        flattens the noise is checked on power spectra, in test_powerspectrum.py."""
        from stingray.deadtime.model import vikhlinin_dead_time_model

        ev1, ev2 = (EventList(t, gti=self.gti) for t in self.random_times)
        spec = AveragedCrossspectrum(
            ev1, ev2, self.segment_size, dt=self.dt, silent=True, ft_method="nufft"
        )
        corrected = spec.deadtime_correct(dead_time=2.5e-3, rate=100)
        expected = 2 / vikhlinin_dead_time_model(spec.freq, 2.5e-3, 100)
        assert np.allclose(corrected.power / spec.power, expected)

    @pytest.mark.parametrize("entry_point", entry_points)
    def test_unknown_ft_method_fails(self, entry_point):
        """A misspelt ``ft_method`` raises, instead of falling back to the FFT."""
        with pytest.raises(ValueError, match="Unknown ft_method"):
            self._spectrum(entry_point, "nfft", self.grid_times)

    @pytest.mark.parametrize(
        "ft_method, match",
        [("nufft", "only available for event data"), ("nfft", "Unknown ft_method")],
    )
    @pytest.mark.parametrize(
        "kind", ["Crossspectrum", "AveragedCrossspectrum", "AveragedCrossspectrum, list"]
    )
    def test_light_curve_fails(self, kind, ft_method, match):
        """The light curve routes do not pass ``ft_method`` on, so the classes
        refuse the NUFFT (and a misspelt method) for light curves, instead of
        silently computing the FFT."""
        make = {
            "Crossspectrum": lambda: Crossspectrum(self.lc1, self.lc2, ft_method=ft_method),
            "AveragedCrossspectrum": lambda: AveragedCrossspectrum(
                self.lc1, self.lc2, self.segment_size, silent=True, ft_method=ft_method
            ),
            "AveragedCrossspectrum, list": lambda: AveragedCrossspectrum(
                self.lc_list1, self.lc_list2, self.segment_size, silent=True, ft_method=ft_method
            ),
        }
        with pytest.raises(ValueError, match=match):
            make[kind]()


def _two_bands_two_detectors(rng, length, dt, rate, coherence, phase, rms, hwhm):
    """Light curves of two bands seen by two detectors, with a known intrinsic coherence.

    The hard band is ``sqrt(coherence) x exp(-i phase) + sqrt(1 - coherence) y``, with x the
    soft signal and y an independent one of the same Lorentzian shape.
    """
    n = int(round(length / dt))
    freq = np.fft.rfftfreq(n, dt)[1:]
    shape = 1 / (1 + (freq / hwhm) ** 2)

    def amplitudes():
        return (rng.normal(size=freq.size) + 1j * rng.normal(size=freq.size)) * np.sqrt(shape / 2)

    soft, other = amplitudes(), amplitudes()
    hard = np.sqrt(coherence) * soft * np.exp(-1j * phase) + np.sqrt(1 - coherence) * other
    t = np.arange(n) * dt
    rates = []
    for amp in (soft, hard):
        lc = np.fft.irfft(np.r_[0, amp], n=n)
        rates.append(np.clip(1 + lc / lc.std() * rms, 0, None) * rate)
    return [
        [Lightcurve(t, rng.poisson(r * dt), dt=dt, skip_checks=True) for r in rates]
        for _ in range(2)
    ]


class TestCrossDetectorSpectralMatrix:
    @classmethod
    def setup_class(cls):
        rng = np.random.default_rng(0)
        (cls.s_a, cls.h_a), (cls.s_b, cls.h_b) = _two_bands_two_detectors(
            rng, 1024.0, 1 / 64, 30.0, coherence=0.5, phase=0.3, rms=0.6, hwhm=5.0
        )
        cls.matrix = cross_detector_spectral_matrix(
            cls.s_a, cls.h_a, cls.s_b, cls.h_b, segment_size=8.0
        )

    def test_recovers_injected_coherence(self):
        """Averaged over a band, the matrix gives the injected coherence of 0.5, within
        its 1-sigma interval."""
        m = self.matrix
        band = (m.freq > 0.5) & (m.freq < 10)
        res, lo, hi = cross_detector_coherence(
            m.power1[band].mean(),
            m.power2[band].mean(),
            m.cross_power[band].mean(),
            [a[band].mean() for a in m.auto_powers],
            m.m * band.sum(),
            return_interval=True,
        )
        assert res == pytest.approx(0.5, abs=0.05)
        assert lo < res < hi

    def test_diagonal_has_no_poisson_level(self):
        """Far above the signal, the cospectra average to zero while each detector's power
        spectrum sits at its Poisson level."""
        m = self.matrix
        high = m.freq > 25
        noise = poisson_level("frac", meanrate=self.s_a.meanrate)
        assert np.mean(m.auto_powers[0][high]) == pytest.approx(noise, rel=0.05)
        assert abs(np.mean(m.power1[high])) < 0.02 * noise

    def test_matches_averaged_crossspectrum(self):
        """Each entry is the average of the corresponding cross spectra between detectors."""
        m = self.matrix
        cs = AveragedCrossspectrum(self.s_a, self.h_b, segment_size=8.0, norm="frac", silent=True)
        cs2 = AveragedCrossspectrum(self.s_b, self.h_a, segment_size=8.0, norm="frac", silent=True)
        assert np.allclose(m.cross_power, (cs.power + cs2.power) / 2)
        assert m.m == cs.m and m.norm == "frac"

    def test_same_detector_cross_spectra(self):
        """The matrix also gives the cross spectra of the two bands within each detector,
        which the interval needs when dead time correlates the bands."""
        m = self.matrix
        opts = dict(segment_size=8.0, norm="frac", silent=True)
        ca = AveragedCrossspectrum(self.s_a, self.h_a, **opts)
        cb = AveragedCrossspectrum(self.s_b, self.h_b, **opts)
        assert np.allclose(m.same_detector_cross[0], ca.power)
        assert np.allclose(m.same_detector_cross[1], cb.power)


# At high frequencies there is only noise: some errors and coherences are not defined
@pytest.mark.filterwarnings("ignore:Some error bars in the Averaged:UserWarning")
@pytest.mark.filterwarnings("ignore:NaN values detected in intrinsic_coherence:UserWarning")
@pytest.mark.parametrize("use_common_mean", [True, False])
@pytest.mark.parametrize("is_gauss", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("from_list", [True, False])
def test_gaussian_noise_level(from_list, is_gauss, use_common_mean):
    """If we change the units of one or both of two Poisson light curves, and use the right
    Gaussian error bars, the powers, their errors, the lags and the coherence do not change."""
    rng = np.random.default_rng(76)
    dt, segment_size, n_bin = 1 / 16, 16, 256 * 64
    time = (np.arange(n_bin) + 0.5) * dt
    rate = 20 * (1 + 0.3 * np.sin(2 * np.pi * 0.2 * time) + 0.2 * np.sin(time))
    kwargs = {"dt": dt, "gti": [[0, n_bin * dt]], "skip_checks": True}
    poisson_lcs, gauss_lcs = [], []
    for units, change in zip((100, 0.1), is_gauss):
        counts = rng.poisson(rate).astype(float)
        # The mean variance is the mean of the counts in each segment
        segment_mean = counts.reshape(64, 256).mean(axis=1)
        err = np.sqrt(np.repeat(segment_mean, 256))
        poisson_lcs.append(Lightcurve(time, counts, err_dist="poisson", **kwargs))
        gauss_lcs.append(
            Lightcurve(time, counts / units, err=err / units, err_dist="gauss", **kwargs)
            if change
            else poisson_lcs[-1]
        )

    poisson, gauss = [
        AveragedCrossspectrum(
            *([[lc] for lc in lcs] if from_list else lcs),
            segment_size=segment_size,
            norm="leahy",
            use_common_mean=use_common_mean,
            silent=True,
        )
        for lcs in (poisson_lcs, gauss_lcs)
    ]
    assert np.allclose(gauss.power, poisson.power)
    assert np.allclose(gauss.pds1.power, poisson.pds1.power)
    assert np.allclose(gauss.pds2.power, poisson.pds2.power)
    assert np.allclose(gauss.power_err, poisson.power_err)
    for method in ("phase_lag", "raw_coherence", "intrinsic_coherence"):
        for value, expected in zip(getattr(gauss, method)(), getattr(poisson, method)()):
            assert np.allclose(value, expected, equal_nan=True)


@pytest.mark.filterwarnings("ignore:Some error bars in the Averaged:UserWarning")
@pytest.mark.parametrize("use_common_mean", [True, False])
@pytest.mark.parametrize("norm", ["leahy", "frac"])
def test_negative_mean_flux(norm, use_common_mean):
    """If we flip the sign of one light curve, so that its mean is negative, the cross spectrum
    changes sign and nothing else, also after a change of normalization."""
    rng = np.random.default_rng(76)
    time = np.arange(1024) + 0.5
    lc1, lc2 = [
        Lightcurve(time, rng.normal(10, 1, 1024), err=np.ones(1024), err_dist="gauss", dt=1)
        for _ in range(2)
    ]
    positive, negative = [
        AveragedCrossspectrum(
            lc, lc2, segment_size=64, norm=norm, use_common_mean=use_common_mean, silent=True
        )
        for lc in (lc1, -lc1)
    ]
    assert np.allclose(negative.power, -positive.power)
    assert np.allclose(negative.power_err, positive.power_err)
    assert np.allclose(negative.to_norm("abs").power, -positive.to_norm("abs").power)
    assert np.allclose(negative.to_norm("frac").power, -positive.to_norm("frac").power)


def test_dynamical_cross_of_constant_light_curves_has_zero_power_and_nan_conversion():
    """Two light curves with no variation have zero cross power in every bin, and the
    conversion factor is NaN. (The coherence step of the error bars still warns about the
    zero power: that is not covered here.)"""
    dt = 1 / 64
    times = np.arange(0, 20, dt)
    lc1 = Lightcurve(times, np.full(times.size, 3.0), dt=dt, skip_checks=True)
    lc2 = Lightcurve(times, np.full(times.size, 5.0), dt=dt, skip_checks=True)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        dcs = DynamicalCrossspectrum(lc1, lc2, segment_size=1, norm="leahy", sample_time=dt)
    assert np.all(dcs.dyn_ps == 0)
    assert np.isnan(dcs.unnorm_conversion)
    messages = [str(r.message) for r in record]
    # The warning from the coherence step names the function, or a scalar without numba
    coherence_step = ("_raw_coherence", "scalar divide")
    assert not [m for m in messages if "divide" in m and not any(c in m for c in coherence_step)]
    assert not [m for m in messages if "Mean of empty slice" in m]


def test_identical_light_curves_give_zero_imaginary_error_without_fallback():
    """Identical light curves have a real cross spectrum, so the imaginary error is 0 (not
    invalid), the fallback error bars are not used, and no numpy warning is raised."""
    dt = 0.01
    times = np.arange(0, 2000, dt)
    counts = np.random.default_rng(11).poisson(50 * dt, times.size).astype(float)
    lc = Lightcurve(times, counts, dt=dt, skip_checks=True)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        cs = AveragedCrossspectrum(lc, lc, segment_size=1, norm="leahy", silent=True)
    messages = [str(r.message) for r in record]
    assert not [m for m in messages if "error bars" in m]
    assert not [r for r in record if issubclass(r.category, RuntimeWarning)]
    assert np.all(np.isfinite(cs.power_err))


def test_noise_bins_above_one_have_nan_lag_error_not_zero():
    """With one segment of independent noise, some bins have a raw coherence above one, from
    the noise bias correction. Their lag error is NaN, never zero, and both the "n_ave is below
    30" warning and the numpy one for the NaNs are raised."""
    rng = np.random.default_rng(42)
    n = 100000
    times = np.arange(n, dtype=float)
    lc1 = Lightcurve(times, rng.poisson(20, n).astype(float), dt=1.0, skip_checks=True)
    lc2 = Lightcurve(times, rng.poisson(20, n).astype(float), dt=1.0, skip_checks=True)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        cs = AveragedCrossspectrum(lc1, lc2, segment_size=float(n), norm="leahy", silent=True)
    messages = [str(r.message) for r in record]
    assert any("n_ave is below 30" in m for m in messages)
    assert any("invalid value" in m for m in messages)
    above = cs.raw_coherence()[0] > 1
    assert np.sum(above) > 10
    assert np.all(np.isnan(cs.lag_err[above]))
    assert np.all(cs.lag_err != 0)


@pytest.mark.parametrize("data_kind", ["lc", "events"])
@pytest.mark.parametrize("segment_size", [None, 10])
def test_gti_argument_selects_data_for_cross_spectra(data_kind, segment_size):
    """
    A gti passed to a cross spectrum must select the data, as if they had been cut beforehand.

    Checks the number of bins (single spectrum) or segments (averaged spectrum),
    and that the cross powers equal those of the data cut to the same interval.
    """
    rng = np.random.default_rng(7)
    times = np.arange(0.5, 100, 1.0)
    counts1 = rng.poisson(50, size=times.size).astype(float)
    counts2 = rng.poisson(50, size=times.size).astype(float)
    events1 = np.sort(rng.uniform(0, 100, 5000))
    events2 = np.sort(rng.uniform(0, 100, 5000))
    gti = [[20.0, 60.0]]
    keep = (times > 20) & (times < 60)
    keep_ev1 = (events1 > 20) & (events1 < 60)
    keep_ev2 = (events2 > 20) & (events2 < 60)
    if data_kind == "lc":
        data1 = Lightcurve(times, counts1, dt=1)
        data2 = Lightcurve(times, counts2, dt=1)
        ref1 = Lightcurve(times[keep], counts1[keep], dt=1, gti=gti)
        ref2 = Lightcurve(times[keep], counts2[keep], dt=1, gti=gti)
    else:
        data1 = EventList(events1)
        data2 = EventList(events2)
        ref1 = EventList(events1[keep_ev1], gti=gti)
        ref2 = EventList(events2[keep_ev2], gti=gti)
    if segment_size is None:
        cs = Crossspectrum(data1, data2, dt=1, gti=gti, norm="leahy")
        ref = Crossspectrum(ref1, ref2, dt=1, norm="leahy")
        assert cs.n == 40
    else:
        cs = AveragedCrossspectrum(
            data1, data2, segment_size=segment_size, dt=1, gti=gti, norm="leahy", silent=True
        )
        ref = AveragedCrossspectrum(
            ref1, ref2, segment_size=segment_size, dt=1, norm="leahy", silent=True
        )
        assert cs.m == 4
    np.testing.assert_allclose(cs.power, ref.power)


@pytest.mark.parametrize("data_kind", ["lc", "events"])
def test_gti_argument_replaces_the_gti_of_the_data_in_single_cross_spectra(data_kind):
    """
    The gti argument must replace the GTIs of the data, as documented, not be crossed with them.

    The result must equal that of the same data having that gti from the start,
    and the GTIs of the input objects must not change.
    """
    rng = np.random.default_rng(8)
    times = np.arange(0.5, 100, 1.0)
    counts = [rng.poisson(50, size=times.size) for _ in range(2)]
    events = [np.sort(rng.uniform(0, 100, 5000)) for _ in range(2)]

    def data_with_gti(gti):
        if data_kind == "lc":
            return [Lightcurve(times, c, dt=1, gti=gti) for c in counts]
        return [EventList(ev, gti=gti) for ev in events]

    data = data_with_gti([[0, 50]])
    cs = Crossspectrum(*data, dt=1, gti=[[20, 80]], norm="leahy")
    ref = Crossspectrum(*data_with_gti([[20, 80]]), dt=1, norm="leahy")
    assert cs.n == 60
    np.testing.assert_allclose(cs.power, ref.power)
    for single_data in data:
        np.testing.assert_allclose(single_data.gti, [[0, 50]])


def test_rebin_and_rebin_log_with_array_m():
    """rebin and rebin_log sum per-bin array m (e.g. from shift_and_add)."""
    t = (np.arange(128) + 0.5) / 16
    c1 = 50.0 + 10.0 * np.sin(2 * np.pi * 4.0 * t)
    c2 = 50.0 + 10.0 * np.sin(2 * np.pi * 4.0 * t + 0.6)
    lc1 = Lightcurve(t, c1, dt=1 / 16, skip_checks=True)
    lc2 = Lightcurve(t, c2, dt=1 / 16, skip_checks=True)
    dcs = DynamicalCrossspectrum(lc1, lc2, segment_size=2)

    # Shifted near the low-frequency edge so per-bin m varies: [2, 3, 4, 4, 4, 4]
    out = dcs.shift_and_add([1.0, 1.5, 2.0, 2.5], nbins=6)
    assert np.array_equal(out.m, [2, 3, 4, 4, 4, 4])

    # Linear rebin matches shift_and_add(..., rebin=2) and keeps complex power
    reb = out.rebin(f=2)
    direct = dcs.shift_and_add([1.0, 1.5, 2.0, 2.5], nbins=6, rebin=2)
    assert reb.m.shape == reb.freq.shape
    assert np.array_equal(reb.m, direct.m)
    assert np.allclose(reb.power, direct.power)
    assert np.iscomplexobj(reb.power)

    # Fractional rebin factor also yields matching shape and rounded sums
    reb_frac = out.rebin(f=1.5)
    assert reb_frac.m.shape == reb_frac.freq.shape
    assert np.array_equal(reb_frac.m, [4, 6, 6, 6])

    # Logarithmic rebin sums m per bin without broadcasting error
    reb_log = out.rebin_log(0.2)
    assert reb_log.m.shape == reb_log.freq.shape
    assert np.iscomplexobj(reb_log.power)
    assert np.sum(reb_log.m) == np.sum(out.m)
    # Check exact bin-by-bin sum from k (nsamples)
    edges = np.cumsum(np.r_[0, reb_log.k])
    expected_m = [np.sum(out.m[a:b]) for a, b in zip(edges[:-1], edges[1:])]
    assert np.array_equal(reb_log.m, expected_m)


def test_rebin_and_rebin_log_weighted_by_array_m():
    """Averaging rebin/rebin_log weights power, unnorm_power, cs_all, and errors by m;
    method='sum' stays unweighted."""
    cs = AveragedCrossspectrum()
    cs.freq = np.arange(1, 5, dtype=float)
    cs.df = 1.0
    cs.dt = 0.1
    cs.m = np.array([1, 4, 2, 3])
    cs.power = np.array([10.0 + 2j, 2.0 + 6j, 6.0 - 1j, 4.0 + 4j])
    cs.power_err = np.array([1.0, 0.5, 2.0, 1.0])
    cs.unnorm_power = cs.power * 2.0
    cs.unnorm_power_err = cs.power_err * 2.0
    cs.cs_all = [np.array([10.0, 2.0, 6.0, 4.0]), np.array([1.0, 5.0, 3.0, 7.0])]

    # Linear rebin (mean): weighted by m
    reb = cs.rebin(f=2, method="mean")
    expected_m = np.array([5, 5])
    expected_p = np.array([(1 * (10 + 2j) + 4 * (2 + 6j)) / 5, (2 * (6 - 1j) + 3 * (4 + 4j)) / 5])
    expected_err = np.array([np.hypot(1 * 1.0, 4 * 0.5) / 5, np.hypot(2 * 2.0, 3 * 1.0) / 5])
    assert np.array_equal(reb.m, expected_m)
    assert np.allclose(reb.power, expected_p)
    assert np.allclose(reb.power_err, expected_err)
    assert np.allclose(reb.unnorm_power, expected_p * 2.0)
    assert np.allclose(reb.unnorm_power_err, expected_err * 2.0)
    assert np.allclose(reb.cs_all[0], [(1 * 10 + 4 * 2) / 5, (2 * 6 + 3 * 4) / 5])
    assert np.allclose(reb.cs_all[1], [(1 * 1 + 4 * 5) / 5, (2 * 3 + 3 * 7) / 5])

    # Linear rebin (sum): powers and errors are summed without m weights
    reb_sum = cs.rebin(f=2, method="sum")
    assert np.array_equal(reb_sum.m, expected_m)
    assert np.allclose(reb_sum.power, [cs.power[0] + cs.power[1], cs.power[2] + cs.power[3]])
    assert np.allclose(
        reb_sum.power_err,
        [np.hypot(cs.power_err[0], cs.power_err[1]), np.hypot(cs.power_err[2], cs.power_err[3])],
    )
    assert np.allclose(reb_sum.unnorm_power, reb_sum.power * 2.0)
    assert np.allclose(reb_sum.cs_all[0], [12.0, 10.0])

    # Log rebin: weighted by m for all attributes
    reb_log = cs.rebin_log(0.5)
    edges = np.cumsum(np.r_[0, reb_log.k])
    for j, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        mj = cs.m[a:b]
        wsum = np.sum(mj)
        assert reb_log.m[j] == wsum
        assert np.isclose(reb_log.power[j], np.sum(mj * cs.power[a:b]) / wsum)
        assert np.isclose(
            reb_log.power_err[j], np.sqrt(np.sum((mj * cs.power_err[a:b]) ** 2)) / wsum
        )
        assert np.isclose(reb_log.unnorm_power[j], np.sum(mj * cs.unnorm_power[a:b]) / wsum)
        assert np.isclose(
            reb_log.unnorm_power_err[j],
            np.sqrt(np.sum((mj * cs.unnorm_power_err[a:b]) ** 2)) / wsum,
        )
        for c_reb, c_orig in zip(reb_log.cs_all, cs.cs_all):
            assert np.isclose(c_reb[j], np.sum(mj * c_orig[a:b]) / wsum)


def test_double_rebin_log_matches_original_bin_averages():
    """Calling rebin_log twice yields the exact mean of the original bins in each output bin."""
    rng = np.random.default_rng(42)
    t = (np.arange(1024) + 0.5) / 32
    c1 = rng.poisson(20.0, size=t.size).astype(float)
    c2 = rng.poisson(20.0, size=t.size).astype(float)
    lc1 = Lightcurve(t, c1, dt=1 / 32, skip_checks=True)
    lc2 = Lightcurve(t, c2, dt=1 / 32, skip_checks=True)
    acs = AveragedCrossspectrum(lc1, lc2, segment_size=8, save_all=True)

    first = acs.rebin_log(0.05)
    second = first.rebin_log(0.25)
    assert np.any(second.k > 1)

    edges1 = np.cumsum(np.r_[0, first.k])
    edges2 = np.cumsum(np.r_[0, second.k])
    for j, (i0, i1) in enumerate(zip(edges2[:-1], edges2[1:])):
        if i0 == i1:
            continue
        orig_slice = slice(edges1[i0], edges1[i1])
        n_orig = edges1[i1] - edges1[i0]
        assert second.m[j] == acs.m * n_orig
        assert np.isclose(second.power[j], np.mean(acs.power[orig_slice]))
        assert np.isclose(second.unnorm_power[j], np.mean(acs.unnorm_power[orig_slice]))
        expected_err_re = np.sqrt(np.sum(acs.power_err[orig_slice].real ** 2)) / n_orig
        expected_err_im = np.sqrt(np.sum(acs.power_err[orig_slice].imag ** 2)) / n_orig
        assert np.isclose(second.power_err[j], expected_err_re + 1j * expected_err_im)
        for c2_seg, c0_seg in zip(second.cs_all, acs.cs_all):
            assert np.isclose(c2_seg[j], np.mean(c0_seg[orig_slice]))
