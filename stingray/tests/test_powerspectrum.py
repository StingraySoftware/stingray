import os
import numpy as np
import copy
import warnings
import importlib
from functools import partial
import shutil
import tempfile

import pytest
import matplotlib.pyplot as plt
from astropy.io import fits
from stingray import Lightcurve
from stingray.events import EventList
from stingray.exceptions import StingrayWarning
from stingray.utils import HAS_NUMBA, HAS_FINUFFT
from stingray import Powerspectrum, AveragedPowerspectrum, DynamicalPowerspectrum
from stingray import LombScarglePowerspectrum, Multitaper, AveragedCrossspectrum, Crossspectrum
from stingray.powerspectrum import GtiCorrPowerspectrum
from stingray.lombscargle import LombScargleCrossspectrum
from stingray.crossspectrum import get_flux_generator
from stingray.powerspectrum import powerspectrum_from_time_array, powerspectrum_from_events
from stingray.fourier import poisson_level
from stingray.gti import create_gti_mask
from astropy.modeling.models import Lorentz1D
from stingray.filters import filter_for_deadtime

_HAS_XARRAY = importlib.util.find_spec("xarray") is not None
_HAS_PANDAS = importlib.util.find_spec("pandas") is not None
_HAS_H5PY = importlib.util.find_spec("h5py") is not None
_HAS_FLX2XSP = (os.getenv("HEADAS") is not None) and (shutil.which("ftflx2xsp") is not None)


def clear_all_figs():
    fign = plt.get_fignums()
    for fig in fign:
        plt.close(fig)


rng = np.random.RandomState(20150907)

curdir = os.path.abspath(os.path.dirname(__file__))
datadir = os.path.join(curdir, "data")


class TestAveragedPowerspectrumEvents(object):
    @classmethod
    def setup_class(cls):
        tstart = 0.0
        tend = 10.0
        cls.dt = 0.0001
        cls.segment_size = tend - tstart

        times = np.sort(rng.uniform(tstart, tend, 1000))
        gti = np.array([[tstart, tend]])

        cls.events = EventList(times, gti=gti)
        cls.events.fake_weights = np.ones_like(cls.events.time)

        cls.lc = cls.events
        cls.leahy_pds = AveragedPowerspectrum(
            cls.lc, segment_size=cls.segment_size, dt=cls.dt, norm="leahy", silent=True
        )

        cls.leahy_pds_sng = Powerspectrum(cls.lc, dt=cls.dt, norm="leahy")

    def test_save_all(self):
        cs = AveragedPowerspectrum(self.lc, dt=self.dt, segment_size=1, save_all=True)
        assert hasattr(cs, "cs_all")

    def test_plot_simple(self):
        clear_all_figs()
        self.leahy_pds.plot()
        assert plt.fignum_exists("crossspectrum")
        plt.close("crossspectrum")

    @pytest.mark.parametrize("norm", ["leahy", "frac", "abs", "none"])
    def test_common_mean_gives_comparable_scatter(self, norm):
        acs = AveragedPowerspectrum(
            self.events,
            dt=self.dt,
            silent=True,
            segment_size=self.segment_size,
            norm=norm,
            use_common_mean=False,
        )
        acs_comm = AveragedPowerspectrum(
            self.events,
            dt=self.dt,
            silent=True,
            segment_size=self.segment_size,
            norm=norm,
            use_common_mean=True,
        )

        assert np.isclose(acs_comm.power.std(), acs.power.std(), rtol=0.1)

    @pytest.mark.parametrize("norm", ["frac", "leahy", "none", "abs"])
    def test_modulation_upper_limit(self, norm):
        val = 70
        unnorm_val = 70 * self.leahy_pds.nphots / 2
        pds = copy.deepcopy(self.leahy_pds)
        pds.power[25] = val
        pds.unnorm_power[25] = unnorm_val
        pds_norm = pds.to_norm(norm)
        assert np.isclose(pds_norm.modulation_upper_limit(2, 5, 0.99), 0.5412103, atol=1e-4)

    def test_type_change(self):
        pds = copy.deepcopy(self.leahy_pds)
        assert pds.type == "powerspectrum"
        pds.type = "astdfawerfsaf"
        assert pds.type == "astdfawerfsaf"

    def test_from_events_works_ps(self):
        pds_ev = Powerspectrum.from_events(self.events, dt=self.dt, norm="leahy")
        assert np.allclose(self.leahy_pds_sng.power, pds_ev.power)

    def test_from_events_works_aps(self):
        pds_ev = AveragedPowerspectrum.from_events(
            self.events, segment_size=self.segment_size, dt=self.dt, norm="leahy", silent=True
        )
        assert np.allclose(self.leahy_pds.power, pds_ev.power)

    def test_from_events_works_ps_dt(self):
        events = copy.deepcopy(self.events)
        # Use an incompatible dt
        events.dt = self.dt * np.pi / 3
        with pytest.warns(UserWarning, match="The input event list has a time resolution of"):
            pds_ev = Powerspectrum.from_events(events, dt=self.dt, norm="leahy", silent=True)
            assert np.isclose(pds_ev.dt, events.suggest_compatible_dt(self.dt))

    def test_from_events_works_aps_dt(self):
        events = copy.deepcopy(self.events)
        # Use an incompatible dt
        events.dt = self.dt * np.pi / 3
        with pytest.warns(UserWarning, match="The input event list has a time resolution of"):
            pds_ev = AveragedPowerspectrum.from_events(
                events, segment_size=self.segment_size, dt=self.dt, norm="leahy", silent=True
            )
            assert np.isclose(pds_ev.dt, events.suggest_compatible_dt(self.dt))

    def test_from_lc_iter_works(self):
        pds_ev = AveragedPowerspectrum.from_lc_iterable(
            self.events.to_lc_iter(self.dt, self.segment_size),
            segment_size=self.segment_size,
            dt=self.dt,
            norm="leahy",
            silent=True,
            gti=self.events.gti,
        )
        assert np.allclose(self.leahy_pds.power, pds_ev.power)

    @pytest.mark.parametrize("err_dist", ["poisson", "gauss"])
    @pytest.mark.parametrize("norm", ["leahy", "abs", "frac", "none"])
    def test_method_norm(self, norm, err_dist):
        lc = self.events.to_lc(dt=self.dt)
        if err_dist == "gauss":
            factor = 1 / lc.counts.max()
            lc.counts = lc.counts * factor
            lc.counts_err = lc.counts_err * factor
            lc.err_dist = "gauss"

        pds = AveragedPowerspectrum.from_lightcurve(
            lc, segment_size=self.segment_size, norm="leahy", silent=True
        )

        loc_pds = AveragedPowerspectrum.from_lightcurve(
            lc, segment_size=self.segment_size, norm=norm, silent=True
        )

        renorm_pds = pds.to_norm(norm)

        assert loc_pds.norm == renorm_pds.norm
        for attr in ["power", "unnorm_power", "power_err"]:
            loc = getattr(loc_pds, attr)
            renorm = getattr(renorm_pds, attr)
            assert np.allclose(loc, renorm, atol=0.5)
        for attr in ["norm", "nphots1", "df", "dt", "n", "m"]:
            loc = getattr(loc_pds, attr)
            renorm = getattr(renorm_pds, attr)
            assert loc == renorm

    @pytest.mark.parametrize("spectrum", [Powerspectrum, LombScarglePowerspectrum, Multitaper])
    def test_leahy_norm_with_unequal_error_bars(self, spectrum):
        """With error bars of different sizes, the Leahy normalization uses the mean of the
        squared errors (the variance of the noise), not the square of the mean error."""
        err = np.tile([1.0, 5.0], 128)
        counts = np.random.default_rng(1).normal(100, err)
        lc = Lightcurve(np.arange(err.size), counts, err=err, dt=1, err_dist="gauss")
        spec = spectrum(lc, norm="leahy")
        assert np.allclose(spec.power, spec.unnorm_power * 2 / np.sum(err**2))

    def test_from_lc_iter_with_err_works(self):
        def iter_lc_with_errs(iter_lc):
            for lc in iter_lc:
                # In order for error bars to be considered,
                # err_dist has to be gauss.
                lc.err_dist = "gauss"
                lc._counts_err = np.zeros_like(lc.counts) + lc.counts.mean() ** 0.5
                yield lc

        lccs = AveragedPowerspectrum.from_lc_iterable(
            iter_lc_with_errs(self.events.to_lc_iter(self.dt, self.segment_size)),
            segment_size=self.segment_size,
            dt=self.dt,
            norm="leahy",
            silent=True,
        )
        power1 = lccs.power.real
        power2 = self.leahy_pds.power.real
        assert np.allclose(power1, power2, rtol=0.01)

    def test_from_lc_iter_with_err_ignored_with_wrong_err_dist(self):
        def iter_lc_with_errs(iter_lc):
            for lc in iter_lc:
                # Not supposed to have error bars
                lc.err_dist = "poisson"
                # use a completely wrong error bar, for fun
                lc._counts_err = np.zeros_like(lc.counts) + 14.2345425252462
                yield lc

        lccs = AveragedPowerspectrum.from_lc_iterable(
            iter_lc_with_errs(self.events.to_lc_iter(self.dt, self.segment_size)),
            segment_size=self.segment_size,
            dt=self.dt,
            norm="leahy",
            silent=True,
        )
        power1 = lccs.power.real
        power2 = self.leahy_pds.power.real
        assert np.allclose(power1, power2, rtol=0.01)

    def test_from_lc_iter_counts_only_works(self):
        def iter_lc_counts_only(iter_lc):
            for lc in iter_lc:
                yield lc.counts

        lccs = AveragedPowerspectrum.from_lc_iterable(
            iter_lc_counts_only(self.events.to_lc_iter(self.dt, self.segment_size)),
            segment_size=self.segment_size,
            dt=self.dt,
            norm="leahy",
            silent=True,
        )
        power1 = lccs.power.real
        power2 = self.leahy_pds.power.real
        assert np.allclose(power1, power2, rtol=0.01)

    @pytest.mark.slow
    def test_from_time_array_works_with_memmap(self):
        with fits.open(os.path.join(datadir, "monol_testA.evt"), memmap=True) as hdul:
            times = hdul[1].data["TIME"]

            gti = np.array([[hdul[2].data["START"][0], hdul[2].data["STOP"][0]]])

            _ = AveragedPowerspectrum.from_time_array(
                times, segment_size=128, dt=self.dt, gti=gti, norm="none", use_common_mean=False
            )

    @pytest.mark.parametrize("norm", ["frac", "abs", "none", "leahy"])
    def test_from_lc_with_err_works(self, norm):
        lc = self.events.to_lc(self.dt)
        lc._counts_err = np.sqrt(lc.counts.mean()) + np.zeros_like(lc.counts)
        pds = AveragedPowerspectrum.from_lightcurve(
            lc, segment_size=self.segment_size, norm=norm, silent=True, gti=lc.gti
        )
        pds_ev = AveragedPowerspectrum.from_events(
            self.events,
            segment_size=self.segment_size,
            dt=self.dt,
            norm=norm,
            silent=True,
            gti=self.events.gti,
        )
        for attr in ["power", "freq", "m", "n", "nphots", "segment_size"]:
            assert np.allclose(getattr(pds, attr), getattr(pds_ev, attr))

    @pytest.mark.parametrize("norm", ["frac", "abs", "none", "leahy"])
    def test_from_timeseries_with_err_works(self, norm):
        lc = self.events.to_binned_timeseries(self.dt)
        lc._counts_err = np.sqrt(lc.counts.mean()) + np.zeros_like(lc.counts)
        pds = AveragedPowerspectrum.from_stingray_timeseries(
            lc,
            "counts",
            "_counts_err",
            segment_size=self.segment_size,
            norm=norm,
            silent=True,
            gti=lc.gti,
        )
        pds_weight = AveragedPowerspectrum.from_stingray_timeseries(
            lc,
            "fake_weights",
            "_counts_err",
            segment_size=self.segment_size,
            norm=norm,
            silent=True,
        )
        pds_ev = AveragedPowerspectrum.from_events(
            self.events,
            segment_size=self.segment_size,
            dt=self.dt,
            norm=norm,
            silent=True,
            gti=self.events.gti,
        )
        for attr in ["power", "freq", "m", "n", "nphots", "segment_size"]:
            assert np.allclose(getattr(pds, attr), getattr(pds_ev, attr))
            assert np.allclose(getattr(pds_weight, attr), getattr(pds_ev, attr))

    def test_init_without_segment(self):
        with pytest.raises(ValueError):
            assert AveragedPowerspectrum(self.lc, dt=self.dt)

    def test_init_with_nonsense_segment(self):
        segment_size = "foo"
        with pytest.raises(TypeError):
            assert AveragedPowerspectrum(self.lc, segment_size, dt=self.dt)

    def test_init_with_none_segment(self):
        segment_size = None
        with pytest.raises(ValueError):
            assert AveragedPowerspectrum(self.lc, segment_size, dt=self.dt)

    def test_init_with_inf_segment(self):
        segment_size = np.inf
        with pytest.raises(ValueError):
            assert AveragedPowerspectrum(self.lc, segment_size, dt=self.dt)

    def test_init_with_nan_segment(self):
        segment_size = np.nan
        with pytest.raises(ValueError):
            assert AveragedPowerspectrum(self.lc, segment_size, dt=self.dt)

    @pytest.mark.parametrize("df", [2, 3, 5, 1.5, 1, 85])
    def test_rebin(self, df):
        """
        TODO: Not sure how to write tests for the rebin method!
        """

        aps = AveragedPowerspectrum(
            self.lc, segment_size=self.segment_size, norm="Leahy", dt=self.dt
        )
        bin_aps = aps.rebin(df)
        assert np.isclose(bin_aps.freq[1] - bin_aps.freq[0], bin_aps.df, atol=1e-4, rtol=1e-4)
        assert np.isclose(
            bin_aps.freq[0], (aps.freq[0] - aps.df * 0.5 + bin_aps.df * 0.5), atol=1e-4, rtol=1e-4
        )

    @pytest.mark.parametrize("f", [20, 30, 50, 15, 1, 850])
    def test_rebin_factor(self, f):
        """
        TODO: Not sure how to write tests for the rebin method!
        """

        aps = AveragedPowerspectrum(self.lc, segment_size=1, norm="Leahy", dt=self.dt)
        bin_aps = aps.rebin(f=f)
        assert np.isclose(bin_aps.freq[1] - bin_aps.freq[0], bin_aps.df, atol=1e-4, rtol=1e-4)
        assert np.isclose(
            bin_aps.freq[0], (aps.freq[0] - aps.df * 0.5 + bin_aps.df * 0.5), atol=1e-4, rtol=1e-4
        )

    @pytest.mark.parametrize("df", [0.01, 0.1])
    def test_rebin_log(self, df):
        # For now, just verify that it doesn't crash
        aps = AveragedPowerspectrum(self.lc, segment_size=1, norm="Leahy", dt=self.dt)
        bin_aps = aps.rebin_log(df)

    @pytest.mark.parametrize("use_common_mean", [True, False])
    def test_leahy_correct_for_multiple(self, use_common_mean):
        n = 10
        lc_all = []
        for i in range(n):
            time = np.arange(0.0, 10.0, 10.0 / 10000)
            counts = rng.poisson(1000, size=time.shape[0])
            lc = Lightcurve(time, counts)
            lc_all.append(lc)

        ps = AveragedPowerspectrum(lc_all, 1.0, norm="leahy", use_common_mean=use_common_mean)

        assert ps.m == 100
        assert np.isclose(np.mean(ps.power), 2.0, atol=1e-2, rtol=1e-2)
        assert np.isclose(np.std(ps.power), 2.0 / np.sqrt(ps.m), atol=0.1, rtol=0.1)

    @pytest.mark.skipif("not HAS_NUMBA")
    def test_deadtime_corr(self):
        tmax = 100.0
        segment_size = 1
        events = np.sort(np.random.uniform(0, tmax, 10000))
        events_dt = filter_for_deadtime(events, deadtime=0.0025)
        pds_dt = powerspectrum_from_time_array(
            events_dt,
            gti=[[0, tmax]],
            dt=0.001,
            segment_size=segment_size,
            save_all=True,
            norm="leahy",
        )

        pds = pds_dt.deadtime_correct(dead_time=0.0025, rate=np.size(events_dt) / tmax)
        assert np.isclose(np.mean(pds.power), 2, rtol=0.1)
        assert np.isclose(np.std(pds.power), 2 / np.sqrt(tmax / segment_size), rtol=0.1)


class TestGtiCorrPowerspectrum(object):
    @classmethod
    def setup_class(cls):
        """Set up a light curve and an event list with GTIs for testing GtiCorrPowerspectrum."""
        tstart = 0.0
        tend = 100.0
        dt = 0.01

        time = np.arange(tstart + 0.5 * dt, tend + 0.5 * dt, dt)

        mean_count_rate = 1000.0
        mean_counts = mean_count_rate * dt

        poisson_counts = rng.poisson(mean_counts, size=time.shape[0])

        cls.lc = Lightcurve(time, counts=poisson_counts, gti=[[tstart, tend]], dt=dt)
        cls.events = EventList(
            np.sort(
                np.random.uniform(
                    tstart, tend, np.random.poisson(mean_count_rate * (tend - tstart))
                )
            ),
            gti=[[tstart, tend]],
        )

    @pytest.mark.parametrize("norm", ["leahy", "frac", "abs", "none"])
    def test_gti_corr_ps(self, norm):
        """GtiCorrPowerspectrum results match Powerspectrum when GTIs are unimportant."""
        gcps = GtiCorrPowerspectrum(self.lc, norm=norm)
        ps = Powerspectrum(self.lc, norm=norm)
        for attr in [
            "freq",
            "power",
            "power_err",
            "unnorm_power",
            "unnorm_power_err",
            "df",
            "m",
            "n",
            "nphots",
        ]:
            assert np.array_equal(getattr(gcps, attr), getattr(ps, attr))

    def test_gti_corr_does_not_modify_input_lightcurve(self):
        """GtiCorrPowerspectrum must not mutate the input Lightcurve (see #1013)."""
        time = np.arange(0.5, 1000.5)
        counts = np.ones(time.size) * 100.0
        counts[(time > 400) & (time < 500)] = 0
        lc = Lightcurve(time, counts, dt=1, gti=[[0, 400], [500, 1000]])
        before = lc.counts.copy()

        GtiCorrPowerspectrum(lc, norm="leahy")

        assert np.array_equal(lc.counts, before)

    @pytest.mark.parametrize("norm", ["leahy", "frac", "abs", "none"])
    def test_gti_corr_ps_events(self, norm):
        """GtiCorrPowerspectrum results match Powerspectrum for event lists."""
        gcps = GtiCorrPowerspectrum(self.events, dt=0.01, norm=norm)
        ps = Powerspectrum(self.events, dt=0.01, norm=norm)
        for attr in [
            "freq",
            "power",
            "power_err",
            "unnorm_power",
            "unnorm_power_err",
            "df",
            "m",
            "n",
            "nphots",
        ]:
            assert np.array_equal(getattr(gcps, attr), getattr(ps, attr))

    @pytest.mark.parametrize("norm", ["leahy", "frac", "abs", "none"])
    def test_gti_corr_ps_fill_different(self, norm):
        """Filling BTIs or not changes the power spectrum."""
        lc = copy.deepcopy(self.lc)
        lc.counts[(lc.time > 30) & (lc.time < 35)] = 0  # distinct counts in the gap
        lc.gti = [[0, 30], [35, 100]]  # Two GTIs, one gap
        gcps_fill = GtiCorrPowerspectrum(copy.deepcopy(lc), norm=norm, fill_lc=True)
        gcps_nofill = GtiCorrPowerspectrum(copy.deepcopy(lc), norm=norm, fill_lc=False)
        gcps_fill = gcps_fill.clean_gti_features()
        gcps_nofill = gcps_nofill.clean_gti_features()
        mean_gcps_fill = np.mean(gcps_fill.power)
        mean_gcps_nofill = np.mean(gcps_nofill.power)
        assert not np.allclose(mean_gcps_fill, mean_gcps_nofill, rtol=0.01)

    @pytest.mark.parametrize("norm", ["leahy", "frac", "abs", "none"])
    def test_gti_corr_ps_fill(self, norm):
        """Filling BTIs and correcting the normalization adjusts the power spectrum."""
        lc = copy.deepcopy(self.lc)
        lc.gti = [[0, 30], [35, 100]]  # Two GTIs, one gap
        gcps = GtiCorrPowerspectrum(lc, norm=norm, fill_lc=True)
        gcps = gcps.clean_gti_features()
        ps = Powerspectrum(self.lc, norm=norm)
        mean_ps = np.mean(ps.power)
        mean_gcps = np.mean(gcps.power)
        assert np.isclose(mean_gcps, mean_ps, rtol=0.01)

    @pytest.mark.parametrize("norm", ["leahy", "frac", "abs", "none"])
    def test_gti_corr_ps_fill_events(self, norm):
        """Filling BTIs and correcting the normalization adjusts the power spectrum."""
        lc = copy.deepcopy(self.events)
        lc.gti = [[0, 30], [35, 100]]  # Two GTIs, one gap
        gcps = GtiCorrPowerspectrum(lc, dt=0.01, norm=norm, fill_lc=True)
        gcps = gcps.clean_gti_features()
        ps = Powerspectrum(self.events, dt=0.01, norm=norm)
        mean_ps = np.mean(ps.power)
        mean_gcps = np.mean(gcps.power)
        assert np.isclose(mean_gcps, mean_ps, rtol=0.01)

    @pytest.mark.parametrize("norm", ["leahy", "frac", "abs", "none"])
    def test_gti_corr_ps_fill_rebin(self, norm):
        """Rebinning works on GtiCorrPowerspectrum."""
        lc = copy.deepcopy(self.lc)
        lc.gti = [[0, 30], [35, 100]]  # Two GTIs, one gap
        gcps = GtiCorrPowerspectrum(lc, norm=norm, fill_lc=True)
        gcps = gcps.clean_gti_features()
        ps = Powerspectrum(self.lc, norm=norm)
        ps = ps.rebin_log(0.01)
        gcps = gcps.rebin_log(0.01)

        mean_ps = np.mean(ps.power)
        mean_gcps = np.mean(gcps.power)
        assert np.isclose(mean_gcps, mean_ps, rtol=0.1)

    def test_gti_corr_apply_gti_lc_fails(self):
        """Applying GTIs to a light curve with gaps in the time array raises an error."""
        lc = copy.deepcopy(self.lc)
        lc.gti = [[0, 30], [35, 100]]  # Two GTIs, one gap
        lc.apply_gtis()
        with pytest.raises(ValueError, match="The time array in the light"):
            GtiCorrPowerspectrum(lc, norm="leahy", fill_lc=True)

    @staticmethod
    def _gappy_lc(rate=20.0, frac_rms=0.0, bti_value=0.0, slow_rms=0.0):
        """Light curve with orbit-like gaps: 775 s on, 675 s off, as NuSTAR (scaled by 1/4).

        ``frac_rms`` adds white variability; ``slow_rms`` a sinusoid with a period of 4 orbits.
        """
        n_bin = 2**14
        time = np.arange(n_bin) + 0.5
        gti = np.array([[s, min(s + 775.0, n_bin)] for s in np.arange(0, n_bin, 1450.0)])
        good = create_gti_mask(time, gti, dt=1)
        local_rng = np.random.default_rng(1105)
        slow = slow_rms * np.sqrt(2) * np.sin(2 * np.pi * time / 5800.0)
        flux = rate * np.clip(1 + frac_rms * local_rng.normal(size=n_bin) + slow, 0, None)
        counts = local_rng.poisson(flux).astype(float)
        counts[~good] = bti_value
        return Lightcurve(time, counts, dt=1, gti=gti, skip_checks=True), n_bin / good.sum()

    @pytest.mark.parametrize("fill_lc", [True, False])
    @pytest.mark.parametrize("norm", ["leahy", "frac", "abs"])
    def test_gti_corr_white_noise_level(self, norm, fill_lc):
        """The white noise level matches the count rate inside GTIs, with or without filling."""
        lc, _ = self._gappy_lc()
        gcps = GtiCorrPowerspectrum(lc, norm=norm, fill_lc=fill_lc)
        expected = poisson_level(norm, meanrate=20.0)
        high = gcps.freq > 0.1  # far from the window features
        # Nearby powers are correlated by the gaps, so the scatter is larger than usual
        assert np.isclose(np.mean(gcps.power[high]), expected, rtol=0.06)

    @pytest.mark.parametrize("norm", ["leahy", "frac", "abs", "none"])
    def test_gti_corr_all_powers_rescaled(self, norm):
        """``power_err`` and the unnormalized powers get the same correction as ``power``."""
        lc, _ = self._gappy_lc()
        gcps = GtiCorrPowerspectrum(lc, norm=norm)
        frac = GtiCorrPowerspectrum(lc, norm="frac")
        assert np.allclose(gcps.power_err, gcps.power)
        assert np.allclose(gcps.to_norm("frac").power, frac.power)

    def test_gti_corr_compute_rms(self):
        """``compute_rms`` recovers the rms of the variability inside GTIs."""
        lc, _ = self._gappy_lc(frac_rms=0.3)
        gcps = GtiCorrPowerspectrum(lc, norm="frac")
        with pytest.warns(UserWarning, match="M<30"):
            rms, _ = gcps.compute_rms(gcps.freq[0], gcps.freq[-1])
        assert np.isclose(rms, 0.3, rtol=0.05)

    def test_gti_corr_nofill_ignores_data_in_btis(self):
        """With ``fill_lc=False``, counts outside GTIs are replaced by zeros."""
        lc, _ = self._gappy_lc()
        bad = copy.deepcopy(lc)
        bad.counts[~create_gti_mask(lc.time, lc.gti, dt=1)] = 1000
        gcps = GtiCorrPowerspectrum(lc, norm="leahy", fill_lc=False)
        gcps_bad = GtiCorrPowerspectrum(bad, norm="leahy", fill_lc=False)
        assert np.allclose(gcps.power, gcps_bad.power)

    def test_gti_corr_notch_constant_source(self):
        """Filled gaps leave no jumps for a constant source, so nothing is removed;
        gaps filled with zeros do leave jumps, and the notch removes frequencies."""
        lc, _ = self._gappy_lc()
        filled = GtiCorrPowerspectrum(lc, norm="leahy")
        assert filled.clean_gti_features().freq.size == filled.freq.size
        zeros = GtiCorrPowerspectrum(lc, norm="leahy", fill_lc=False)
        assert zeros.clean_gti_features().freq.size < zeros.freq.size

    def test_gti_corr_notch_slow_variability(self):
        """With slow variability, the notch removes frequencies, scaled by the measured Fvar."""
        lc, _ = self._gappy_lc(slow_rms=0.2)
        gcps = GtiCorrPowerspectrum(lc, norm="leahy")
        clean = gcps.clean_gti_features()
        assert clean.freq.size < gcps.freq.size
        assert np.isclose(gcps.fvar, 0.2, rtol=0.1)

    def test_gti_corr_fvar_bin_time(self):
        """Fvar is measured on bins of ``fvar_bin_time``: longer bins average out fast variability."""
        lc, _ = self._gappy_lc(frac_rms=0.3)
        gcps = GtiCorrPowerspectrum(lc, norm="leahy")
        gcps.clean_gti_features()
        assert np.isclose(gcps.fvar, 0.3 / np.sqrt(10), rtol=0.15)
        gcps.clean_gti_features(fvar_bin_time=100)
        assert gcps.fvar < 0.3 / np.sqrt(10) / 2
        with pytest.raises(ValueError, match="fvar_bin_time"):
            gcps.clean_gti_features(fvar_bin_time=0.1)

    def test_gti_corr_clean_twice(self):
        """Cleaning an already cleaned spectrum works and removes nothing more."""
        lc, _ = self._gappy_lc(slow_rms=0.2)
        clean = GtiCorrPowerspectrum(lc, norm="leahy").clean_gti_features()
        assert clean.freq.size < lc.n // 2
        assert np.array_equal(clean.clean_gti_features().freq, clean.freq)

    def test_gti_corr_linear_rebin_after_notch(self):
        """Linear rebinning counts only the powers left after notch filtering."""
        lc, _ = self._gappy_lc()
        clean = GtiCorrPowerspectrum(lc, norm="leahy", fill_lc=False).clean_gti_features()
        new_df = 20 * clean.df
        rebinned = clean.rebin(df=new_df)
        edges = clean.df / 2 + np.arange(lc.n // 2 // 20 + 2) * new_df
        counts = np.histogram(clean.freq, bins=edges)[0]
        assert np.array_equal(rebinned.m, counts[counts > 0])

    def test_gti_corr_gti_keyword(self):
        """GTIs passed with ``gti=`` are used, as if they were the light curve's own."""
        lc, _ = self._gappy_lc()
        no_gti = copy.deepcopy(lc)
        no_gti.gti = np.array([[0, lc.n]])
        gcps = GtiCorrPowerspectrum(no_gti, norm="leahy", gti=lc.gti)
        assert np.allclose(gcps.power, GtiCorrPowerspectrum(lc, norm="leahy").power)

    @pytest.mark.parametrize(
        "data, kwargs, error",
        [
            ("events", {}, "dt"),
            ("list", {}, "single"),
        ],
    )
    def test_gti_corr_bad_inputs(self, data, kwargs, error):
        """Unsupported inputs raise a clear error."""
        inputs = {"events": self.events, "list": [self.lc, self.lc]}
        with pytest.raises((ValueError, TypeError), match=error):
            GtiCorrPowerspectrum(inputs[data], **kwargs)

    @pytest.mark.parametrize("slow_rms", [0.0, 0.2])
    def test_gti_corr_plot(self, slow_rms):
        """Plotting the cleaning works, also for a constant source, where all scaled window
        powers are zero."""
        lc, _ = self._gappy_lc(slow_rms=slow_rms)
        gcps = GtiCorrPowerspectrum(lc, norm="leahy")
        with tempfile.NamedTemporaryFile(delete=False) as tmpfile:
            figname = tmpfile.name
        try:
            gcps = gcps.clean_gti_features(plot=True, figname=figname)
            jpg_name = figname + ".jpg"
            assert os.path.exists(jpg_name)
            os.unlink(jpg_name)
        finally:
            if os.path.exists(figname):
                os.unlink(figname)


class TestPowerspectrum(object):
    @classmethod
    def setup_class(cls):
        tstart = 0.0
        tend = 1.0
        dt = 0.0001

        time = np.arange(tstart + 0.5 * dt, tend + 0.5 * dt, dt)

        mean_count_rate = 100.0
        mean_counts = mean_count_rate * dt

        poisson_counts = rng.poisson(mean_counts, size=time.shape[0])

        cls.lc = Lightcurve(time, counts=poisson_counts, dt=dt, gti=[[tstart, tend]])

    def test_single_ps_of_lc_with_tight_gtis_does_not_crash(self):
        tstart = 1.0
        tend = 10.0
        gti = [[1.0, 9.0]]

        time = np.linspace(tstart, tend, 10000)
        counts = np.random.poisson(10, size=time.shape[0])

        lc = Lightcurve(time, counts, gti=gti)
        Powerspectrum(lc, norm="leahy")

    @pytest.mark.parametrize("skip_checks", [True, False])
    def test_initialize_empty(self, skip_checks):
        cs = Powerspectrum(skip_checks=skip_checks)
        assert cs.freq is None

    @pytest.mark.parametrize("segment_size", [None, 10])
    def test_zero_counts_fail_with_clear_message(self, segment_size):
        """Light curves without any counts should raise an error that says so."""
        lc = Lightcurve(np.arange(100), np.zeros(100), dt=1, skip_checks=True)
        with pytest.raises(ValueError, match="No usable segments .* zero counts"):
            Powerspectrum.from_lightcurve(lc, segment_size=segment_size)

    @pytest.mark.parametrize("segment_size", [None, 10])
    @pytest.mark.parametrize("gti", [None, [[0, 100]]])
    def test_no_events_fail_with_clear_message(self, segment_size, gti):
        """Event lists without any events should raise an error that says so."""
        empty = EventList(np.array([]), gti=gti)
        with pytest.raises(ValueError, match="No usable segments .* zero counts"):
            Powerspectrum.from_events(empty, dt=1, segment_size=segment_size)

    def test_make_empty_periodogram(self):
        ps = Powerspectrum()
        assert ps.norm == "frac"
        assert ps.freq is None
        assert ps.power is None
        assert ps.power_err is None
        assert ps.df is None
        assert ps.m == 1
        assert ps.n is None

    def test_make_periodogram_from_lightcurve(self):
        ps = Powerspectrum(self.lc)
        assert ps.freq is not None
        assert ps.power is not None
        assert ps.power_err is not None
        assert np.isclose(ps.df, 1.0 / self.lc.tseg)
        assert ps.norm == "frac"
        assert ps.m == 1
        assert ps.n == self.lc.time.shape[0]
        assert ps.nphots == np.sum(self.lc.counts)

    def test_periodogram_types(self):
        ps = Powerspectrum(self.lc)
        assert isinstance(ps.freq, np.ndarray)
        assert isinstance(ps.power, np.ndarray)
        assert isinstance(ps.power_err, np.ndarray)

    def test_init_with_lightcurve(self):
        assert Powerspectrum(self.lc)

    def test_init_without_lightcurve(self):
        with pytest.raises(TypeError):
            assert Powerspectrum(self.lc.counts)

    def test_init_with_nonsense_list(self):
        nonsense_data = [None for i in range(100)]
        with pytest.raises(TypeError):
            assert Powerspectrum(nonsense_data)

    def test_init_with_nonsense_data(self):
        nonsense_data = 34
        with pytest.raises(TypeError):
            assert Powerspectrum(nonsense_data)

    def test_init_with_nonsense_norm(self):
        nonsense_norm = "bla"
        with pytest.raises(ValueError):
            assert Powerspectrum(self.lc, norm=nonsense_norm)

    def test_init_with_wrong_norm_type(self):
        nonsense_norm = 1.0
        with pytest.raises(TypeError):
            assert Powerspectrum(self.lc, norm=nonsense_norm)

    def test_total_variance(self):
        """
        the integral of powers (or Riemann sum) should be close
        to the variance divided by twice the length of the light curve.

        Note: make sure the factors of ncounts match!
        Also, make sure to *exclude* the zeroth power!
        """
        ps = Powerspectrum(self.lc)
        nn = ps.n
        pp = ps.unnorm_power / float(nn) ** 2
        p_int = np.sum(pp[:-1] * ps.df) + (pp[-1] * ps.df) / 2
        var_lc = np.var(self.lc.counts) / (2.0 * self.lc.tseg)
        assert np.isclose(p_int, var_lc, atol=0.01, rtol=0.01)

    def test_frac_normalization_is_standard(self):
        """
        Make sure the standard normalization of a periodogram is
        rms and it stays that way!
        """
        ps = Powerspectrum(self.lc)
        assert ps.norm == "frac"

    def test_frac_normalization_correct(self):
        """
        In fractional rms normalization, the integral of the powers should be
        equal to the variance of the light curve divided by the mean
        of the light curve squared.
        """
        ps = Powerspectrum(self.lc, norm="frac")
        ps_int = np.sum(ps.power[:-1] * ps.df) + ps.power[-1] * ps.df / 2
        std_lc = np.var(self.lc.counts) / np.mean(self.lc.counts) ** 2
        assert np.isclose(ps_int, std_lc, atol=0.01, rtol=0.01)

    def test_leahy_norm_Poisson_noise(self):
        """
        In Leahy normalization, the poisson noise level (so, in the absence of
        a signal, the average power) should be equal to 2.
        """
        time = np.linspace(0, 10.0, 10**5)
        counts = rng.poisson(1000, size=time.shape[0])

        lc = Lightcurve(time, counts)
        ps = Powerspectrum(lc, norm="leahy")

        assert np.isclose(np.mean(ps.power[1:]), 2.0, atol=0.01, rtol=0.01)

    def test_leahy_norm_total_variance(self):
        """
        In Leahy normalization, the total variance should be the sum of
        powers multiplied by the number of counts and divided by the
        square of the number of data points in the light curve
        """
        ps = Powerspectrum(self.lc, norm="Leahy")
        ps_var = (np.sum(self.lc.counts) / ps.n**2) * (np.sum(ps.power[:-1]) + ps.power[-1] / 2.0)

        assert np.isclose(ps_var, np.var(self.lc.counts), atol=0.01)

    def test_abs_norm_Poisson_noise(self):
        """
        Poisson noise level for a light curve with absolute rms-squared
        normalization should be approximately 2 * the mean count rate of the
        light curve.
        """

        time = np.linspace(0, 1.0, 10**4)
        counts = rng.poisson(0.01, size=time.shape[0])

        lc = Lightcurve(time, counts)
        ps = Powerspectrum(lc, norm="abs")
        abs_noise = 2.0 * 100  # expected Poisson noise level;
        # hardcoded value from above
        assert np.isclose(np.mean(ps.power[1:]), abs_noise, atol=50)

    def test_fractional_rms_error(self):
        """
        TODO: Need to write a test for the fractional rms error.
        But I don't know how!
        """
        pass

    def test_rebin_makes_right_attributes(self):
        ps = Powerspectrum(self.lc, norm="Leahy")
        # replace powers
        ps.power = np.ones_like(ps.power) * 2.0

        rebin_factor = 2
        bin_ps = ps.rebin(rebin_factor * ps.df)

        assert bin_ps.freq is not None
        assert bin_ps.power is not None
        assert bin_ps.power is not None
        assert np.isclose(bin_ps.df, rebin_factor * 1.0 / self.lc.tseg)
        assert bin_ps.norm.lower() == "leahy"
        assert bin_ps.m == 2
        assert bin_ps.n == self.lc.time.shape[0]
        assert bin_ps.nphots == np.sum(self.lc.counts)

    def test_rebin_uses_mean(self):
        """
        Make sure the rebin-method uses "mean" to average instead of summing
        powers by default, and that this is not changed in the future!
        Note: function defaults come as a tuple, so the first keyword argument
        had better be 'method'
        """
        ps = Powerspectrum(self.lc, norm="Leahy")
        assert ps.rebin.__defaults__[2] == "mean"

    @pytest.mark.parametrize("df", [2, 3, 5, 1.5, 1, 85])
    def test_rebin(self, df):
        """
        TODO: Not sure how to write tests for the rebin method!
        """
        ps = Powerspectrum(self.lc, norm="Leahy")
        bin_ps = ps.rebin(df)
        assert np.isclose(bin_ps.freq[1] - bin_ps.freq[0], bin_ps.df, atol=1e-4, rtol=1e-4)
        assert np.isclose(
            bin_ps.freq[0], (ps.freq[0] - ps.df * 0.5 + bin_ps.df * 0.5), atol=1e-4, rtol=1e-4
        )

    def test_classical_significances_runs(self):
        ps = Powerspectrum(self.lc, norm="Leahy")
        ps.classical_significances()

    def test_classical_significances_fails_in_rms(self):
        ps = Powerspectrum(self.lc, norm="frac")
        with pytest.raises(ValueError):
            ps.classical_significances()

    def test_classical_significances_threshold(self):
        ps = Powerspectrum(self.lc, norm="leahy")

        # change the powers so that just one exceeds the threshold
        ps.power = np.zeros_like(ps.power) + 2.0

        index = 1
        ps.power[index] = 10.0

        threshold = 0.01

        pval = ps.classical_significances(threshold=threshold, trial_correction=False)
        assert pval[0, 0] < threshold
        assert pval[1, 0] == index

    def test_classical_significances_trial_correction(self):
        ps = Powerspectrum(self.lc, norm="leahy")
        # change the powers so that just one exceeds the threshold
        ps.power = np.zeros_like(ps.power) + 2.0
        index = 1
        ps.power[index] = 10.0
        threshold = 0.01
        pval = ps.classical_significances(threshold=threshold, trial_correction=True)
        assert np.size(pval) == 0

    def test_classical_significances_with_logbinned_psd(self):
        ps = Powerspectrum(self.lc, norm="leahy")
        ps_log = ps.rebin_log()
        pval = ps_log.classical_significances(threshold=1.1, trial_correction=False)

        assert len(pval[0]) == len(ps_log.power)

    def test_pvals_is_numpy_array(self):
        ps = Powerspectrum(self.lc, norm="leahy")
        # change the powers so that just one exceeds the threshold
        ps.power = np.zeros_like(ps.power) + 2.0

        index = 1
        ps.power[index] = 10.0

        threshold = 1.0

        pval = ps.classical_significances(threshold=threshold, trial_correction=True)

        assert isinstance(pval, np.ndarray)
        assert pval.shape[0] == 2


class TestAveragedPowerspectrum(object):
    @classmethod
    def setup_class(cls):
        tstart = 0.0
        tend = 10.0
        dt = 0.0001

        time = np.arange(tstart + 0.5 * dt, tend + 0.5 * dt, dt)

        mean_count_rate = 1000.0
        mean_counts = mean_count_rate * dt

        poisson_counts = rng.poisson(mean_counts, size=time.shape[0])

        cls.lc = Lightcurve(time, counts=poisson_counts, gti=[[tstart, tend]], dt=dt)

    @pytest.mark.parametrize("skip_checks", [True, False])
    def test_initialize_empty(self, skip_checks):
        cs = AveragedPowerspectrum(skip_checks=skip_checks)
        assert cs.freq is None

    def test_one_segment(self):
        segment_size = self.lc.tseg

        ps = AveragedPowerspectrum(self.lc, segment_size)
        assert np.isclose(ps.segment_size, segment_size)

    def test_make_empty_periodogram(self):
        ps = AveragedPowerspectrum()
        assert ps.norm == "frac"
        assert ps.freq is None
        assert ps.power is None
        assert ps.power_err is None
        assert ps.df is None
        assert ps.m == 1
        assert ps.n is None

    @pytest.mark.parametrize("nseg", [1, 2, 3, 5, 10, 20, 100])
    def test_n_segments(self, nseg):
        segment_size = self.lc.tseg / nseg
        ps = AveragedPowerspectrum(self.lc, segment_size)
        assert ps.m == nseg

    def test_gti_after_the_end_of_the_light_curve(self):
        lc = copy.deepcopy(self.lc)
        lc.gti = np.array([[0, 10], [12, 20]])

        with pytest.warns(UserWarning, match="1 of 2 GTIs start after the last time stamp"):
            ps = AveragedPowerspectrum(lc, 1)
        ps_ref = AveragedPowerspectrum(self.lc, 1)
        assert ps.m == 10
        assert np.array_equal(ps.power, ps_ref.power)
        with pytest.warns(UserWarning, match="1 of 2 GTIs start after the last time stamp"):
            split = lc.split_by_gti()
        assert len(split) == 1

    def test_segments_with_leftover(self):
        segment_size = self.lc.tseg / 2.0 - 1.0
        ps = AveragedPowerspectrum(self.lc, segment_size)
        assert np.isclose(ps.segment_size, segment_size)
        assert ps.m == 2

    def test_init_without_segment(self):
        with pytest.raises(ValueError):
            assert AveragedPowerspectrum(self.lc)

    def test_init_with_nonsense_segment(self):
        segment_size = "foo"
        with pytest.raises(TypeError):
            assert AveragedPowerspectrum(self.lc, segment_size)

    def test_init_with_none_segment(self):
        segment_size = None
        with pytest.raises(ValueError):
            assert AveragedPowerspectrum(self.lc, segment_size)

    def test_init_with_inf_segment(self):
        segment_size = np.inf
        with pytest.raises(ValueError):
            assert AveragedPowerspectrum(self.lc, segment_size)

    def test_init_with_nan_segment(self):
        segment_size = np.nan
        with pytest.raises(ValueError):
            assert AveragedPowerspectrum(self.lc, segment_size)

    def test_list_of_light_curves(self):
        n_lcs = 10

        tstart = 0.0
        tend = 1.0
        dt = 0.0001

        time = np.arange(tstart + 0.5 * dt, tend + 0.5 * dt, dt)

        mean_count_rate = 1000.0
        mean_counts = mean_count_rate * dt

        lc_all = []
        for n in range(n_lcs):
            poisson_counts = rng.poisson(mean_counts, size=len(time))

            lc = Lightcurve(time, counts=poisson_counts, gti=[[tstart, tend]], dt=dt)
            lc_all.append(lc)

        segment_size = 0.5
        assert AveragedPowerspectrum(lc_all, segment_size)

    def test_with_zero_counts(self):
        nbins = 100
        x = np.linspace(0, 10, nbins)
        y0 = rng.normal(loc=10, scale=0.5, size=int(0.4 * nbins))
        y1 = np.zeros(int(0.6 * nbins))
        y = np.hstack([y0, y1])

        lc = Lightcurve(x, y)
        aps = AveragedPowerspectrum(lc, segment_size=5.0, norm="leahy")
        assert aps.m == 1

    def test_with_iterable_of_lightcurves(self):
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

        with pytest.warns(UserWarning) as record:
            cs = AveragedPowerspectrum(iter_lc(self.lc, 1), segment_size=1, gti=self.lc.gti)
        message = "The averaged power spectrum from a generator"

        assert np.any([message in r.message.args[0] for r in record])

    def test_with_iterable_of_variable_length_lightcurves(self):
        gti = [[0, 0.05], [0.05, 0.5], [0.555, 1.0]]
        lc = copy.deepcopy(self.lc)
        lc.gti = gti
        lc_split = lc.split_by_gti()

        cs = AveragedPowerspectrum(lc_split, segment_size=0.05, norm="leahy", gti=lc.gti)
        cs_lc = AveragedPowerspectrum(lc, segment_size=0.05, norm="leahy", gti=lc.gti)
        for attr in ("power", "unnorm_power", "power_err", "unnorm_power_err", "freq"):
            assert np.allclose(getattr(cs, attr), getattr(cs_lc, attr))

        for attr in ("m", "n", "norm"):
            assert getattr(cs, attr) == getattr(cs_lc, attr)

    @pytest.mark.parametrize("df", [2, 3, 5, 1.5, 1, 85])
    def test_rebin(self, df):
        """
        TODO: Not sure how to write tests for the rebin method!
        """

        aps = AveragedPowerspectrum(self.lc, segment_size=1, norm="Leahy")
        bin_aps = aps.rebin(df)
        assert np.isclose(bin_aps.freq[1] - bin_aps.freq[0], bin_aps.df, atol=1e-4, rtol=1e-4)
        assert np.isclose(
            bin_aps.freq[0], (aps.freq[0] - aps.df * 0.5 + bin_aps.df * 0.5), atol=1e-4, rtol=1e-4
        )

    @pytest.mark.parametrize("f", [20, 30, 50, 15, 1, 850])
    def test_rebin_factor(self, f):
        """
        TODO: Not sure how to write tests for the rebin method!
        """

        aps = AveragedPowerspectrum(self.lc, segment_size=1, norm="Leahy")
        bin_aps = aps.rebin(f=f)
        assert np.isclose(bin_aps.freq[1] - bin_aps.freq[0], bin_aps.df, atol=1e-4, rtol=1e-4)
        assert np.isclose(
            bin_aps.freq[0], (aps.freq[0] - aps.df * 0.5 + bin_aps.df * 0.5), atol=1e-4, rtol=1e-4
        )

    @pytest.mark.parametrize("df", [0.01, 0.1])
    def test_rebin_log(self, df):
        # For now, just verify that it doesn't crash
        aps = AveragedPowerspectrum(self.lc, segment_size=1, norm="Leahy")
        bin_aps = aps.rebin_log(df)

    def test_list_with_nonsense_component(self):
        n_lcs = 10

        tstart = 0.0
        tend = 1.0
        dt = 0.0001

        time = np.linspace(tstart, tend, int((tend - tstart) / dt))

        mean_count_rate = 1000.0
        mean_counts = mean_count_rate * dt

        lc_all = []
        for n in range(n_lcs):
            poisson_counts = rng.poisson(mean_counts, size=len(time))

            lc = Lightcurve(time, counts=poisson_counts)
            lc_all.append(lc)

        lc_all.append(1.0)
        segment_size = 0.5

        with pytest.raises(TypeError):
            assert AveragedPowerspectrum(lc_all, segment_size)

    @pytest.mark.parametrize("use_common_mean", [True, False])
    def test_leahy_correct_for_multiple(self, use_common_mean):
        n = 10
        lc_all = []
        for i in range(n):
            time = np.arange(0.0, 10.0, 10.0 / 10000)
            counts = rng.poisson(1000, size=time.shape[0])
            lc = Lightcurve(time, counts)
            lc_all.append(lc)

        ps = AveragedPowerspectrum(lc_all, 1.0, norm="leahy", use_common_mean=use_common_mean)

        assert np.isclose(np.mean(ps.power), 2.0, atol=1e-2, rtol=1e-2)
        assert np.isclose(np.std(ps.power), 2.0 / np.sqrt(n * 10), atol=0.1, rtol=0.1)


class TestDynamicalPowerspectrum(object):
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

            lc = Lightcurve(timestamps, signal, err_dist="poisson", dt=dt, gti=[[0, 100]])

        cls.lc = lc

        # Simple lc to demonstrate rebinning of dyn ps
        # Simple lc to demonstrate rebinning of dyn ps
        test_times = np.arange(16)
        test_counts = [2, 3, 1, 3, 1, 5, 2, 1, 4, 2, 2, 2, 3, 4, 1, 7]
        cls.lc_test = Lightcurve(test_times, test_counts)

        # A 2 Hz sinusoid of constant fractional rms on a mean count rate that
        # doubles halfway through. With norm="frac" and a per-segment mean, the
        # columns of the dynamical power spectrum should not change across the step.
        dt = 1 / 64
        tseg = 512.0
        times = (np.arange(int(tseg / dt)) + 0.5) * dt
        mean_rate = np.where(times < tseg / 2, 200.0, 400.0)
        rate = mean_rate * (1 + 0.1 * np.sqrt(2) * np.sin(2 * np.pi * 2.0 * times))
        counts = np.random.RandomState(12345).poisson(rate * dt).astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            cls.lc_step = Lightcurve(times, counts, dt=dt, skip_checks=True, gti=[[0, tseg]])

    def test_bad_args(self):
        with pytest.raises(TypeError, match=".must all be specified"):
            _ = DynamicalPowerspectrum(1)

    def test_with_short_seg_size(self):
        with pytest.raises(ValueError):
            dps = DynamicalPowerspectrum(self.lc, segment_size=0)

    def test_works_with_events(self):
        lc = copy.deepcopy(self.lc)
        lc.counts = np.floor(lc.counts)
        ev = EventList.from_lc(lc)
        dps = DynamicalPowerspectrum(lc, segment_size=10)
        with pytest.raises(ValueError):
            # Without dt, it fails
            _ = DynamicalPowerspectrum(ev, segment_size=10)

        dps_ev = DynamicalPowerspectrum(ev, segment_size=10, sample_time=self.lc.dt)
        assert np.allclose(dps.dyn_ps, dps_ev.dyn_ps)
        dps_ev.power_colors(freq_edges=[1 / 5, 1 / 2, 1, 2.0, 16.0])

    def test_with_long_seg_size(self):
        with pytest.raises(ValueError):
            dps = DynamicalPowerspectrum(self.lc, segment_size=1000)

    def test_silent_suppresses_the_progress_bar(self, capsys):
        """``silent=True`` keeps the progress bar off stderr and leaves the matrix alone."""
        loud = DynamicalPowerspectrum(self.lc, segment_size=3)
        bar = capsys.readouterr().err
        quiet = DynamicalPowerspectrum(self.lc, segment_size=3, silent=True)
        assert capsys.readouterr().err == ""
        assert np.allclose(quiet.dyn_ps, loud.dyn_ps)
        if importlib.util.find_spec("tqdm") is not None:
            assert bar != ""

    def test_matrix(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dps = DynamicalPowerspectrum(self.lc, segment_size=3)
        nsegs = int(self.lc.tseg / dps.segment_size)
        nfreq = int((1 / self.lc.dt) / (2 * (dps.freq[1] - dps.freq[0])) - (1 / self.lc.tseg))
        assert dps.dyn_ps.shape == (nfreq, nsegs)

    def test_trace_maximum_without_boundaries(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dps = DynamicalPowerspectrum(self.lc, segment_size=3)
        max_pos = dps.trace_maximum()

        assert np.max(dps.freq[max_pos]) <= 1 / self.lc.dt
        assert np.min(dps.freq[max_pos]) >= 1 / dps.segment_size

    def test_trace_maximum_with_boundaries(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dps = DynamicalPowerspectrum(self.lc, segment_size=3)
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
            dps = DynamicalPowerspectrum(self.lc, segment_size=3)
        max_pos = dps.trace_maximum()
        nsegs = int(self.lc.tseg / dps.segment_size)
        assert len(max_pos) == nsegs

    def test_rebin_small_dt(self):
        segment_size = 3
        dps = DynamicalPowerspectrum(self.lc_test, segment_size=segment_size)
        with pytest.raises(ValueError):
            dps.rebin_time(dt_new=2.0)

    def test_rebin_small_df(self):
        segment_size = 3
        dps = DynamicalPowerspectrum(self.lc, segment_size=segment_size)
        with pytest.raises(ValueError):
            dps.rebin_frequency(df_new=dps.df / 2.0)

    def test_rebin_time_sum_method(self):
        segment_size = 3
        dt_new = 6.0
        rebin_time = np.array([2.5, 8.5])
        rebin_dps = np.array([[1.73611111, 0.81018519]])
        dps = DynamicalPowerspectrum(self.lc_test, segment_size=segment_size)
        new_dps = dps.rebin_time(dt_new=dt_new, method="sum")
        assert np.allclose(new_dps.time, rebin_time)
        assert np.allclose(new_dps.dyn_ps, rebin_dps)
        assert np.isclose(new_dps.dt, dt_new)

    def test_rebin_frequency_default_method(self):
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
            dps = DynamicalPowerspectrum(self.lc, segment_size=segment_size)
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
            dps = DynamicalPowerspectrum(self.lc_test, segment_size=segment_size)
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
            dps = DynamicalPowerspectrum(self.lc, segment_size=segment_size)
        new_dps = dps.rebin_frequency(df_new=df_new, method=method)
        assert np.allclose(new_dps.freq, rebin_freq)
        assert np.allclose(new_dps.dyn_ps, rebin_dps, atol=0.00001)
        assert np.isclose(new_dps.df, df_new)

    @pytest.mark.parametrize("use_common_mean", [True, False])
    def test_use_common_mean_matches_averaged_powerspectrum(self, use_common_mean):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dps = DynamicalPowerspectrum(
                self.lc, segment_size=3, norm="frac", use_common_mean=use_common_mean
            )
            aps = AveragedPowerspectrum(
                self.lc,
                segment_size=3,
                norm="frac",
                use_common_mean=use_common_mean,
                save_all=True,
                silent=True,
            )
        assert np.allclose(dps.dyn_ps, np.array(aps.cs_all).T)

    def test_use_common_mean_defaults_to_true(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            default = DynamicalPowerspectrum(self.lc, segment_size=3, norm="frac")
            common = DynamicalPowerspectrum(
                self.lc, segment_size=3, norm="frac", use_common_mean=True
            )
        assert default.use_common_mean is True
        assert np.array_equal(default.dyn_ps, common.dyn_ps)
        # The conversion to unnormalized powers is a single number in this case.
        assert np.ndim(default.unnorm_conversion) == 0

    def test_per_segment_mean_removes_count_rate_dependence(self):
        lc = self.lc_step
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            common = DynamicalPowerspectrum(lc, segment_size=8.0, norm="frac")
            per_segment = DynamicalPowerspectrum(
                lc, segment_size=8.0, norm="frac", use_common_mean=False
            )
        jbin = np.argmin(np.abs(common.freq - 2.0))
        first = common.time < lc.tseg / 2
        ratio_common = common.dyn_ps[jbin, ~first].mean() / common.dyn_ps[jbin, first].mean()
        ratio_seg = per_segment.dyn_ps[jbin, ~first].mean() / per_segment.dyn_ps[jbin, first].mean()
        # With a common mean, the power follows the square of the rate ratio.
        assert ratio_common > 3
        # With a per-segment mean, the constant fractional rms is recovered.
        assert np.isclose(ratio_seg, 1.0, atol=0.15)

    def test_poisson_level_with_per_segment_mean(self):
        meanrate = 300.0
        dt = 1 / 64
        tseg = 512.0
        nbin = int(tseg / dt)
        times = (np.arange(nbin) + 0.5) * dt
        counts = np.random.RandomState(1234).poisson(meanrate * dt, size=nbin).astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            lc = Lightcurve(times, counts, dt=dt, skip_checks=True, gti=[[0, tseg]])
            dps = DynamicalPowerspectrum(lc, segment_size=8.0, norm="frac", use_common_mean=False)
        assert np.isclose(
            dps.dyn_ps.mean(), poisson_level(norm="frac", meanrate=meanrate), rtol=0.05
        )

    def test_compute_rms_with_per_segment_mean(self):
        lc = self.lc_step
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            common = DynamicalPowerspectrum(lc, segment_size=8.0, norm="frac")
            per_segment = DynamicalPowerspectrum(
                lc, segment_size=8.0, norm="frac", use_common_mean=False
            )
            rms_common, _ = common.compute_rms(1.5, 2.5)
            rms_seg, _ = per_segment.compute_rms(
                1.5, 2.5, poisson_noise_level=per_segment.poisson_power
            )
        rms_common = np.asarray(rms_common)
        rms_seg = np.asarray(rms_seg)
        first = common.time < lc.tseg / 2
        # With a common mean, the rms is relative to the mean of the whole observation.
        assert rms_common[~first].mean() / rms_common[first].mean() > 1.5
        # With a per-segment mean, the injected 10% rms is recovered on both sides.
        assert np.isclose(rms_seg[first].mean(), 0.1, atol=0.01)
        assert np.isclose(rms_seg[~first].mean(), 0.1, atol=0.01)

    def test_per_segment_conversion_follows_rebinning(self):
        lc = self.lc_step
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dps = DynamicalPowerspectrum(lc, segment_size=8.0, norm="frac", use_common_mean=False)
            rebinned = dps.rebin_time(dt_new=32.0)
            by_n = dps.rebin_by_n_intervals(4)
            in_freq = dps.rebin_frequency(df_new=4 * dps.df)
        assert np.size(dps.unnorm_conversion) == dps.dyn_ps.shape[1]
        assert np.size(rebinned.unnorm_conversion) == rebinned.dyn_ps.shape[1]
        assert np.size(by_n.unnorm_conversion) == by_n.dyn_ps.shape[1]
        assert np.size(in_freq.unnorm_conversion) == in_freq.dyn_ps.shape[1]
        assert np.size(rebinned.nphots_all) == rebinned.dyn_ps.shape[1]
        assert np.size(by_n.nphots_all) == by_n.dyn_ps.shape[1]

    @pytest.mark.parametrize("norm", ["frac", "abs", "leahy", "none"])
    def test_per_segment_poisson_power(self, norm):
        lc = self.lc_step
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            common = DynamicalPowerspectrum(lc, segment_size=8.0, norm=norm)
            dps = DynamicalPowerspectrum(lc, segment_size=8.0, norm=norm, use_common_mean=False)
        assert common.poisson_power is None
        assert np.size(dps.poisson_power) == dps.dyn_ps.shape[1]
        # Away from the 2 Hz signal, each column is at its own Poisson level,
        # on both sides of the count rate step.
        ratio = dps.dyn_ps[dps.freq > 8.0].mean(axis=0) / dps.poisson_power
        first = dps.time < lc.tseg / 2
        assert np.isclose(ratio[first].mean(), 1.0, atol=0.04)
        assert np.isclose(ratio[~first].mean(), 1.0, atol=0.04)

    def test_per_segment_nphots_from_averaged_powerspectrum(self):
        lc = self.lc_step
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            aps = AveragedPowerspectrum(lc, segment_size=8.0, save_all=True, silent=True)
        assert np.size(aps.nphots_all) == len(aps.cs_all)
        assert np.isclose(np.mean(aps.nphots_all), aps.nphots)

    def test_power_colors_use_per_segment_poisson_power(self):
        lc = self.lc_step
        freq_edges = [1 / 8, 1 / 2, 1, 4, 16]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dps = DynamicalPowerspectrum(lc, segment_size=8.0, norm="frac", use_common_mean=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            default = dps.power_colors(freq_edges=freq_edges)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            explicit = [
                dps.power_colors(freq_edges=freq_edges, poisson_power=level)
                for level in dps.poisson_power
            ]
        for i, level_result in enumerate(explicit):
            for default_values, values in zip(default, level_result):
                assert np.isclose(default_values[i], values[i])

    def test_power_colors_warns_with_single_poisson_power(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dps = DynamicalPowerspectrum(
                self.lc, segment_size=10, norm="frac", use_common_mean=False
            )
        with pytest.warns(UserWarning, match="a single level was given"):
            dps.power_colors(freq_edges=[1 / 5, 1 / 2, 1, 2.0, 16.0], poisson_power=0.01)

    @pytest.mark.parametrize("method", ["average", "sum"])
    def test_per_segment_poisson_power_follows_rebinning(self, method):
        lc = self.lc_step
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            dps = DynamicalPowerspectrum(lc, segment_size=8.0, norm="frac", use_common_mean=False)
            rebinned = dps.rebin_time(dt_new=32.0, method=method)
            by_n = dps.rebin_by_n_intervals(4, method=method)
        expected = dps.poisson_power.reshape(-1, 4).sum(axis=1)
        if method == "average":
            expected /= 4
        assert np.allclose(rebinned.poisson_power, expected)
        assert np.allclose(by_n.poisson_power, expected)

    @staticmethod
    def _dps_with_gap(scale=1.0, gti=((0, 50), (200, 247))):
        """White noise in two GTIs, with 50 and 47 segments, 150 segments apart.
        Segments last ``scale`` seconds, and ``gti`` is in units of segments."""
        times = np.arange(0.05, 247, 0.1) * scale
        counts = np.random.default_rng(1).poisson(100, times.size)
        gti = np.array(gti) * scale
        lc = Lightcurve(times, counts, dt=0.1 * scale, gti=gti, skip_checks=True)
        return DynamicalPowerspectrum(lc, segment_size=scale, norm="leahy", use_common_mean=False)

    @pytest.mark.parametrize("method", ["average", "sum"])
    def test_rebin_time_with_gap(self, method):
        """Each rebinned spectrum only combines segments from the same side of a
        gap, and no spectra are created inside the gap."""
        dps = self._dps_with_gap()
        new = dps.rebin_time(dt_new=8.0, method=method)

        # Six full bins before the gap, five after; the incomplete ones are dropped
        good = np.r_[0:48, 50:90]
        func = np.mean if method == "average" else np.sum
        assert np.allclose(new.time, np.r_[4:48:8, 204:240:8])
        assert np.allclose(new.dyn_ps, func(dps.dyn_ps[:, good].reshape(-1, 11, 8), axis=2))
        assert np.allclose(new.poisson_power, func(dps.poisson_power[good].reshape(11, 8), axis=1))
        for attr in ["nphots_all", "unnorm_conversion"]:
            expected = getattr(dps, attr)[good].reshape(11, 8).mean(axis=1)
            assert np.allclose(getattr(new, attr), expected)
        assert new.m == 8

    @pytest.mark.parametrize("gti", [[[0, 50], [200, 247]], [[0, 48]]])
    def test_rebin_time_rounding(self, gti):
        """Segment sizes that are not exact in binary do not add or lose bins
        at the end of each stretch of data, with or without gaps."""
        dps = self._dps_with_gap(scale=0.1, gti=gti)
        for n in range(2, 48):
            new = dps.rebin_time(dt_new=n * 0.1)
            assert new.time.size == new.dyn_ps.shape[1] == sum((b - a) // n for a, b in gti)
            assert new.m == n
            assert np.all(np.isfinite(new.dyn_ps))

    def test_rebin_time_longer_than_data(self):
        """If no stretch of data is long enough to fill a bin, the error says so."""
        with pytest.raises(ValueError, match="No stretch of data"):
            self._dps_with_gap().rebin_time(dt_new=51.0)

    def test_rebin_by_n_intervals_does_not_change_original(self):
        """Rebinning returns a new object, with an array of times, and leaves the
        powers of the original object as they were."""
        dps = self._dps_with_gap()
        original = dps.dyn_ps.copy()
        new = dps.rebin_by_n_intervals(8)
        assert isinstance(new.time, np.ndarray)
        assert np.array_equal(dps.dyn_ps, original)

    @pytest.mark.parametrize("n", [3, 7, 8, 47])
    def test_rebin_by_n_intervals_bins_do_not_overlap(self, n):
        """Bins that combine data across a gap do not overlap with the others, so
        that ``time - dt / 2`` and ``time + dt / 2`` can be used as edges in plots."""
        new = self._dps_with_gap().rebin_by_n_intervals(n)
        start, end = new.time - new.dt / 2, new.time + new.dt / 2
        assert new.time.size == new.dyn_ps.shape[1] == 97 // n
        assert np.all(start[1:] > end[:-1] - 1e-6)

    def test_shift_and_add(self):
        power_list = [[2, 5, 2, 2, 2], [1, 1, 5, 1, 1], [3, 3, 3, 5, 3]]
        power_list = np.array(power_list).T
        freqs = np.arange(5) * 0.1
        f0_list = [0.1, 0.2, 0.3, 0.4]
        dps = DynamicalPowerspectrum()
        dps.dyn_ps = power_list
        dps.freq = freqs
        dps.df = 0.1
        dps.m = 1
        output = dps.shift_and_add(f0_list, nbins=5)
        assert np.array_equal(output.m, [2, 3, 3, 3, 2])
        assert np.array_equal(output.power, [2.0, 2.0, 5.0, 2.0, 1.5])
        assert np.allclose(output.freq, [0.05, 0.15, 0.25, 0.35, 0.45])

    def test_shift_and_add_rebin(self):
        power_list = [[2, 5, 2, 2, 2], [1, 1, 5, 1, 1], [3, 3, 3, 5, 3]]
        power_list = np.array(power_list).T
        freqs = np.arange(5) * 0.1
        f0_list = [0.1, 0.2, 0.3, 0.4]
        dps = DynamicalPowerspectrum()
        dps.dyn_ps = power_list
        dps.freq = freqs
        dps.df = 0.1
        dps.m = 1
        output = dps.shift_and_add(f0_list, nbins=5, rebin=2)
        assert np.array_equal(output.m, [5, 6])
        assert np.array_equal(output.power, [2.0, 3.5])
        assert np.allclose(output.freq, [0.1, 0.3])
        assert np.isclose(output.df, 0.2)


class TestRoundTrip:
    @classmethod
    def setup_class(cls):
        cls.cs = AveragedPowerspectrum()
        cls.cs.freq = np.arange(10)
        cls.cs.power = rng.uniform(0, 10, 10)
        cls.cs.m = 2
        cls.cs.nphots1 = 34
        cls.cs.df = 1
        cls.cs.power_err = np.ones_like(cls.cs.power) * 0.5

    def _check_equal(self, so, new_so):
        for attr in ["freq", "power"]:
            assert np.allclose(getattr(so, attr), getattr(new_so, attr))

        for attr in ["m", "nphots1"]:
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

    @pytest.mark.skipif("not _HAS_H5PY")
    def test_hdf_roundtrip(self):
        so = self.cs
        so.write("dummy.hdf5")
        new_so = so.read("dummy.hdf5")
        os.unlink("dummy.hdf5")

        self._check_equal(so, new_so)

    @pytest.mark.skipif("not _HAS_FLX2XSP")
    def test_save_as_xspec(self):
        so = self.cs
        try:
            so.save_as_xspec("dummy_pow")
            assert os.path.exists("dummy_pow.pha")
            assert os.path.exists("dummy_pow.rsp")
            assert os.path.exists("dummy_pow.txt")
        finally:
            for ext in [".pha", ".rsp", ".txt"]:
                if os.path.exists(f"dummy_pow{ext}"):
                    os.unlink(f"dummy_pow{ext}")

    @pytest.mark.skipif("_HAS_FLX2XSP")
    def test_save_as_xspec_fails_no_flx2xsp(self):
        so = self.cs
        try:
            with pytest.raises(RuntimeError, match="install and initialize HEASOFT to save"):
                so.save_as_xspec("dummy")
        finally:
            if os.path.exists("dummy.txt"):
                os.unlink("dummy.txt")

    def test_save_as_xspec_fails_no_df(self):
        so = copy.deepcopy(self.cs)
        so.df = None
        with pytest.raises(
            ValueError, match="powerspectrum object has no attribute 'df' or it is None."
        ):
            so.save_as_xspec("dummy")

    def test_save_as_xspec_fails_no_power_err(self):
        so = copy.deepcopy(self.cs)
        so.power_err = None
        with pytest.raises(
            ValueError, match="powerspectrum object has no attribute 'power_err' or it is None."
        ):
            so.save_as_xspec("dummy")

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
                so.save_as_xspec("dummy_pow")

            for ext in [".pha", ".rsp", ".txt"]:
                assert os.path.exists(f"dummy_pow{ext}")
        finally:
            for ext in [".pha", ".rsp", ".txt"]:
                if os.path.exists(f"dummy_pow{ext}"):
                    os.unlink(f"dummy_pow{ext}")

    @pytest.mark.parametrize("fmt", ["pickle"])
    def test_file_roundtrip(self, fmt):
        so = self.cs
        fname = f"dummy.{fmt}"
        so.write(fname, fmt=fmt)
        with pytest.warns(UserWarning, match="Only read pickle files"):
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


class TestRMS(object):
    @classmethod
    def setup_class(cls):
        fwhm = 0.23456
        cls.segment_size = 256
        cls.df = 1 / cls.segment_size

        cls.freqs = np.arange(cls.df, 1, cls.df)
        dt = 0.5 / cls.freqs.max()

        pds_shape_func = Lorentz1D(x_0=0, fwhm=fwhm)
        cls.pds_shape_raw = pds_shape_func(cls.freqs)
        cls.M = 1000
        cls.nphots = 1_000_000
        cls.rms = 0.5
        meanrate = cls.nphots / cls.segment_size
        cls.poisson_noise_rms = 2 / meanrate
        pds_shape_rms = cls.pds_shape_raw / np.sum(cls.pds_shape_raw * cls.df) * cls.rms**2
        pds_shape_rms += cls.poisson_noise_rms

        random_part = rng.chisquare(2 * cls.M, size=cls.pds_shape_raw.size) / 2 / cls.M
        pds_rms_noisy = random_part * pds_shape_rms

        pds_unnorm = pds_rms_noisy * meanrate / 2 * cls.nphots
        cls.pds = AveragedPowerspectrum()
        cls.pds.freq = cls.freqs
        cls.pds.unnorm_power = pds_unnorm
        cls.pds.power = pds_rms_noisy
        cls.pds.df = cls.df
        cls.pds.m = cls.M
        cls.pds.nphots = cls.nphots
        cls.pds.norm = "frac"
        cls.pds.dt = dt
        cls.pds.n = cls.pds.freq.size

    @pytest.mark.parametrize("norm", ["none", "frac", "leahy", "abs"])
    def test_rms(self, norm):
        pds = self.pds.to_norm(norm)
        rms_from_ps, rmse_from_ps = pds.compute_rms(self.freqs.min(), self.freqs.max())
        assert np.isclose(rms_from_ps, self.rms, atol=3 * rmse_from_ps)

    def test_rms_M_low(self):
        """Test that the warning is raised when M is low."""

        pds = copy.deepcopy(self.pds)
        pds.m = 23

        with pytest.warns(UserWarning, match="All power spectral bins have M<30."):
            pds.compute_rms(
                self.freqs.min(), self.freqs.max(), poisson_noise_level=self.poisson_noise_rms
            )

    @pytest.mark.parametrize("norm", ["none", "frac", "leahy", "abs"])
    def test_rms_rebinning(self, norm):
        pds = self.pds.to_norm(norm)
        pds = pds.rebin_log(0.04)
        rms_from_ps, rmse_from_ps = pds.compute_rms(self.freqs.min(), self.freqs.max())

        assert np.isclose(rms_from_ps, self.rms, atol=3 * rmse_from_ps)


class TestPowerspectrumNufft(object):
    """Test ``ft_method`` in the power spectrum classes, static methods and
    module functions.

    The NUFFT itself (segmentation, normalizations, Poisson level, sign
    convention) is tested in ``test_fourier.py``. Here we test that every entry
    point that accepts event data passes ``ft_method`` on, and that the classes
    refuse the NUFFT for light curves instead of ignoring it.
    """

    entry_points = [
        "Powerspectrum",
        "AveragedPowerspectrum",
        "Powerspectrum.from_events",
        "Powerspectrum.from_time_array",
        "powerspectrum_from_events",
        "powerspectrum_from_time_array",
    ]

    @classmethod
    def setup_class(cls):
        # A generator of its own, so as not to change the random numbers drawn
        # by the other tests in this module from the shared rng
        rng = np.random.default_rng(20261118)
        cls.dt = 0.01
        cls.segment_size = 5.0
        cls.gti = np.asanyarray([[0.0, 30.0], [40.0, 62.0]])
        # Events at the bin centres of a grid of step dt inside the GTIs, for
        # which the NUFFT and FFT powers are equal (see TestAvgPdsNufft)
        grid = np.concatenate([np.arange(g0, g1, cls.dt) for g0, g1 in cls.gti]) + cls.dt / 2
        counts = rng.poisson(3, grid.size)
        cls.grid_times = np.repeat(grid, counts)
        # Events at random times. Binning moves each event to its bin centre,
        # so here the NUFFT and FFT powers differ
        cls.random_times = np.sort(rng.uniform(cls.gti[0, 0], cls.gti[-1, 1], cls.grid_times.size))
        # The binned counts of the first GTI, as a light curve and as a list of
        # light curves
        first = grid < cls.gti[0, 1]
        cls.lc = Lightcurve(
            grid[first], counts[first], dt=cls.dt, gti=cls.gti[:1], skip_checks=True
        )
        cls.lc_list = [cls.lc[:1000], cls.lc[1000:2000]]

    def _spectrum(self, entry_point, ft_method, times):
        dt, size, gti = self.dt, self.segment_size, self.gti
        events = EventList(times, gti=gti)
        # A single periodogram, from the first GTI only
        events_single = EventList(times[times < gti[0, 1]], gti=gti[:1])
        kw = dict(silent=True, ft_method=ft_method)
        make = {
            "Powerspectrum": lambda: Powerspectrum(events_single, dt=dt, ft_method=ft_method),
            "AveragedPowerspectrum": lambda: AveragedPowerspectrum(events, size, dt=dt, **kw),
            "Powerspectrum.from_events": lambda: Powerspectrum.from_events(events, dt, size, **kw),
            "Powerspectrum.from_time_array": lambda: Powerspectrum.from_time_array(
                times, dt, size, gti=gti, **kw
            ),
            "powerspectrum_from_events": lambda: powerspectrum_from_events(events, dt, size, **kw),
            "powerspectrum_from_time_array": lambda: powerspectrum_from_time_array(
                times, dt, size, gti, **kw
            ),
        }
        return make[entry_point]()

    @pytest.mark.skipif("not HAS_FINUFFT")
    @pytest.mark.parametrize("entry_point", entry_points)
    def test_nufft_and_fft_are_equal_on_grid(self, entry_point):
        """The NUFFT gives the same spectrum as the FFT, of the same class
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
        random times the two methods give different powers, so the spectrum
        only changes if ``ft_method`` reaches ``fourier.py``."""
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
        assert Powerspectrum(self.lc).ft_method == "fft"
        assert Powerspectrum().ft_method == "fft"

    @pytest.mark.skipif("not HAS_FINUFFT")
    def test_deadtime_correct_nufft(self):
        """The dead time correction of a NUFFT spectrum of dead-time-filtered events is
        flat at 2 up to Nyquist. With bins of 1/512 s, longer than a fifth of the dead
        time, the binned (Zhang) model would leave the upper half ~20% low."""
        rng = np.random.default_rng(1210)
        tmax, dead_time = 200.0, 2.5e-3
        times = np.sort(rng.uniform(0, tmax, rng.poisson(400 * tmax)))
        times = filter_for_deadtime(times, deadtime=dead_time)
        events = EventList(times, gti=[[0, tmax]])
        spec = AveragedPowerspectrum(
            events, 1.0, dt=1 / 512, norm="leahy", silent=True, ft_method="nufft"
        )
        corrected = spec.deadtime_correct(dead_time=dead_time, rate=times.size / tmax)
        half = spec.freq.size // 2
        assert np.isclose(np.mean(corrected.power[:half].real), 2, rtol=0.02)
        assert np.isclose(np.mean(corrected.power[half:].real), 2, rtol=0.02)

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
        "kind",
        ["Powerspectrum", "AveragedPowerspectrum", "AveragedPowerspectrum, list", "GtiCorr"],
    )
    def test_light_curve_fails(self, kind, ft_method, match):
        """The light curve routes do not pass ``ft_method`` on, so the classes
        refuse the NUFFT (and a misspelt method) for light curves, instead of
        silently computing the FFT."""
        make = {
            "Powerspectrum": lambda: Powerspectrum(self.lc, ft_method=ft_method),
            "AveragedPowerspectrum": lambda: AveragedPowerspectrum(
                self.lc, self.segment_size, silent=True, ft_method=ft_method
            ),
            "AveragedPowerspectrum, list": lambda: AveragedPowerspectrum(
                self.lc_list, self.segment_size, silent=True, ft_method=ft_method
            ),
            "GtiCorr": lambda: GtiCorrPowerspectrum(self.lc, ft_method=ft_method),
        }
        with pytest.raises(ValueError, match=match):
            make[kind]()


@pytest.mark.filterwarnings("ignore:All power spectral bins have M<30:UserWarning")
class TestGaussianNoiseLevel:
    """A Poisson light curve in different units, with the right Gaussian error bars, must give
    the same dimensionless results as the original."""

    @classmethod
    def setup_class(cls):
        rng = np.random.default_rng(76)
        cls.dt, cls.segment_size, cls.n_seg = 1 / 16, 16.0, 16
        n_bin = int(cls.segment_size / cls.dt)
        cls.time = (np.arange(n_bin * cls.n_seg) + 0.5) * cls.dt
        cls.gti = [[0, cls.segment_size * cls.n_seg]]
        # Red-noise-like variability, and a different mean count rate in each segment
        rate = 50 * (1 + 0.3 * np.sin(2 * np.pi * 0.2 * cls.time) + 0.2 * np.sin(cls.time))
        rate *= np.repeat(np.linspace(0.5, 1.5, cls.n_seg), n_bin)
        cls.counts = rng.poisson(rate).astype(float)
        cls.segment_mean = np.repeat(cls.counts.reshape(cls.n_seg, n_bin).mean(axis=1), n_bin)

    def light_curves(self, noise_variance=None):
        """The Poisson light curve, and a Gaussian one in units 100 times larger."""
        if noise_variance is None:
            noise_variance = self.counts.mean()
        err = np.sqrt(noise_variance) * np.ones_like(self.counts)
        kwargs = {"dt": self.dt, "gti": self.gti, "skip_checks": True}
        poisson = Lightcurve(self.time, self.counts, err_dist="poisson", **kwargs)
        gauss = Lightcurve(self.time, self.counts / 100, err=err / 100, err_dist="gauss", **kwargs)
        return poisson, gauss

    @pytest.mark.parametrize(
        "spectrum", [Powerspectrum, LombScarglePowerspectrum, Multitaper, GtiCorrPowerspectrum]
    )
    def test_rms_and_leahy_conversion(self, spectrum):
        """The rms, with the default noise level or a Leahy level of 2, and the conversion to
        the Leahy normalization do not depend on the units."""
        poisson, gauss = [spectrum(lc, norm="leahy") for lc in self.light_curves()]
        for kwargs in ({}, {"poisson_noise_level": 2}):
            assert np.allclose(
                gauss.compute_rms(0.02, 1, **kwargs), poisson.compute_rms(0.02, 1, **kwargs)
            )
        assert np.allclose(gauss.to_norm("frac").to_norm("leahy").power, poisson.power)

    def test_modulation_upper_limit(self):
        """The upper limit on the pulsed amplitude does not depend on the units."""
        poisson, gauss = [
            AveragedPowerspectrum(lc, segment_size=self.segment_size, silent=True)
            for lc in self.light_curves()
        ]
        assert np.isclose(gauss.modulation_upper_limit(4, 7), poisson.modulation_upper_limit(4, 7))

    @pytest.mark.parametrize("norm", ["leahy", "frac"])
    @pytest.mark.parametrize("use_common_mean", [True, False])
    def test_power_colors(self, use_common_mean, norm):
        """The power colors do not depend on the units, also if the noise level is different
        in each segment."""
        noise_variance = None if use_common_mean else self.segment_mean
        poisson, gauss = [
            DynamicalPowerspectrum(
                lc, segment_size=self.segment_size, norm=norm, use_common_mean=use_common_mean
            ).power_colors(freq_edges=[1 / 16, 0.25, 1, 2, 5])
            for lc in self.light_curves(noise_variance)
        ]
        assert np.allclose(gauss, poisson, equal_nan=True)

    def test_gaps_do_not_change_noise_variance(self):
        """In ``GtiCorrPowerspectrum``, error bars outside GTIs do not count for the noise."""
        _, lc = self.light_curves()
        lc.gti = [[0, 100], [150, 256]]
        good = create_gti_mask(lc.time, lc.gti, dt=lc.dt)
        lc.counts_err = np.where(good, lc.counts_err, 0)
        pds = GtiCorrPowerspectrum(lc, norm="leahy")
        assert np.isclose(pds.variance, np.mean(lc.counts_err[good] ** 2))

    @pytest.mark.parametrize(
        "spectrum",
        [
            Powerspectrum,
            LombScarglePowerspectrum,
            Multitaper,
            partial(AveragedPowerspectrum, segment_size=16.0, silent=True),
            lambda lc: AveragedCrossspectrum(lc, lc, segment_size=16.0, silent=True),
        ],
    )
    def test_unknown_noise_is_assumed_to_be_poisson(self, spectrum):
        """Without error bars, and with ``err_dist="none"``, spectra are the same as those of a
        Poisson light curve, and a warning says so."""
        poisson, _ = self.light_curves()
        unknown = Lightcurve(
            self.time, self.counts, err_dist="none", dt=self.dt, gti=self.gti, skip_checks=True
        )
        with pytest.warns(StingrayWarning, match="assuming Poisson noise"):
            spec = spectrum(unknown)
        assert np.allclose(spec.to_norm("leahy").power, spectrum(poisson).to_norm("leahy").power)

    def test_rms_of_noiseless_light_curve(self):
        """With null error bars there is no noise to subtract: a sinusoid of amplitude 10%
        has a fractional rms of 0.1 / sqrt(2)."""
        _, lc = self.light_curves()
        lc.counts = 5 * (1 + 0.1 * np.sin(2 * np.pi * 0.5 * lc.time))
        lc.counts_err = np.zeros_like(lc.counts)
        rms, _ = Powerspectrum(lc, norm="frac").compute_rms(0.4, 0.6)
        assert np.isclose(rms, 0.1 / np.sqrt(2), rtol=1e-3)

    @pytest.mark.parametrize("label", ["none", "Gauss"])
    @pytest.mark.parametrize(
        "spectrum",
        [
            Powerspectrum,
            Multitaper,
            LombScarglePowerspectrum,
            lambda lc, **kw: LombScargleCrossspectrum(lc, lc, **kw),
            lambda lc, **kw: AveragedPowerspectrum(lc, segment_size=16.0, silent=True, **kw),
            lambda lc, **kw: AveragedPowerspectrum([lc], segment_size=16.0, silent=True, **kw),
            lambda lc, **kw: AveragedPowerspectrum.from_lc_iterable(
                get_flux_generator(lc, 16.0), segment_size=16.0, dt=lc.dt, silent=True, **kw
            ),
            lambda lc, **kw: AveragedCrossspectrum(lc, lc, segment_size=16.0, silent=True, **kw),
            lambda lc, **kw: AveragedCrossspectrum(
                [lc], [lc], segment_size=16.0, silent=True, **kw
            ),
        ],
    )
    def test_error_bars_used_whatever_the_label(self, spectrum, label):
        """Error bars are used if ``err_dist`` is "gauss" in any case, or if it is "none"."""
        _, gauss = self.light_curves()
        other = copy.deepcopy(gauss)
        other.err_dist = label
        assert np.allclose(spectrum(other, norm="leahy").power, spectrum(gauss, norm="leahy").power)

    def test_background_subtraction(self):
        """If we subtract the background from a constant source, the noise level is still 2."""
        rng = np.random.default_rng(76)
        kwargs = {"dt": self.dt, "gti": self.gti, "skip_checks": True}
        total, bkg = [Lightcurve(self.time, rng.poisson(c, 4096), **kwargs) for c in (90, 40)]
        spec = AveragedPowerspectrum(
            total - bkg, segment_size=self.segment_size, norm="leahy", silent=True
        )
        # 5-sigma interval
        assert np.isclose(np.mean(spec.power), 2, atol=10 / np.sqrt(spec.m * spec.freq.size))


def test_dynamical_power_of_constant_light_curve_is_zero_without_warnings():
    """A light curve with no variation has zero power in every bin: the spectrum is zero,
    the conversion factor is NaN, and no numpy warning is raised."""
    dt = 1 / 64
    times = np.arange(0, 20, dt)
    lc = Lightcurve(times, np.full(times.size, 3.0), dt=dt, skip_checks=True)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        dps = DynamicalPowerspectrum(lc, sample_time=dt, segment_size=1, norm="leahy")
    assert np.all(dps.dyn_ps == 0)
    assert np.isnan(dps.unnorm_conversion)
    assert not [r for r in record if issubclass(r.category, RuntimeWarning)]


def _light_curve_or_events_for_gti_test(data_kind, interval=None):
    """
    Build the same 100 s of data as a light curve or as events, for gti tests.

    If ``interval`` is given, only the data inside it are kept, and the
    object gets that interval as its own GTI. Otherwise, the GTI is the
    default one covering all the data.
    """
    rng = np.random.default_rng(42)
    times = np.arange(0.5, 100, 1.0)
    counts = rng.poisson(50, size=times.size).astype(float)
    events = np.sort(rng.uniform(0, 100, 5000))
    if interval is None:
        if data_kind == "lc":
            return Lightcurve(times, counts, dt=1)
        return EventList(events)
    start, stop = interval
    if data_kind == "lc":
        keep = (times > start) & (times < stop)
        return Lightcurve(times[keep], counts[keep], dt=1, gti=[[start, stop]])
    keep = (events > start) & (events < stop)
    return EventList(events[keep], gti=[[start, stop]])


@pytest.mark.parametrize("data_kind", ["lc", "events"])
@pytest.mark.parametrize("gti_type", ["array", "list"])
@pytest.mark.parametrize("segment_size", [None, 10])
def test_gti_argument_selects_data_for_power_spectra(data_kind, gti_type, segment_size):
    """
    A gti passed to a power spectrum must select the data, as if they had been cut beforehand.

    Checks that a single spectrum has 40 bins and an averaged one has 4 segments,
    for both light curves and events, and that the powers equal those of the cut data.
    """
    gti = np.array([[20.0, 60.0]]) if gti_type == "array" else [[20.0, 60.0]]
    data = _light_curve_or_events_for_gti_test(data_kind)
    ref_data = _light_curve_or_events_for_gti_test(data_kind, interval=(20.0, 60.0))
    if segment_size is None:
        spec = Powerspectrum(data, dt=1, gti=gti, norm="leahy")
        ref = Powerspectrum(ref_data, dt=1, norm="leahy")
        assert spec.n == 40
    else:
        spec = AveragedPowerspectrum(
            data, segment_size=segment_size, dt=1, gti=gti, norm="leahy", silent=True
        )
        ref = AveragedPowerspectrum(
            ref_data, segment_size=segment_size, dt=1, norm="leahy", silent=True
        )
        assert spec.m == 4
    np.testing.assert_allclose(spec.power, ref.power)


def test_gti_argument_selects_data_for_dynamical_power_spectrum():
    """
    A gti passed to a dynamical power spectrum must be applied to the segments it averages.

    The dynamical spectrum calls the averaged power spectrum, so this checks that
    the gti reaches it: the result must equal that of the data cut beforehand.
    """
    gti = [[20.0, 60.0]]
    data = _light_curve_or_events_for_gti_test("lc")
    ref_data = _light_curve_or_events_for_gti_test("lc", interval=(20.0, 60.0))
    dps = DynamicalPowerspectrum(data, segment_size=10, norm="leahy", gti=gti, sample_time=1)
    ref = DynamicalPowerspectrum(ref_data, segment_size=10, norm="leahy", sample_time=1)
    np.testing.assert_allclose(dps.dyn_ps, ref.dyn_ps)


@pytest.mark.parametrize("func", [Powerspectrum, lambda lc, **kw: Crossspectrum(lc, lc, **kw)])
def test_gti_argument_selects_error_bars_of_gaussian_light_curves(func):
    """
    With Gaussian errors, a gti must select the error bars together with the fluxes.

    The error bars are all different, so the Leahy normalization is only right
    if the selected ones are those of the selected bins.
    """
    rng = np.random.default_rng(43)
    times = np.arange(0.5, 100, 1.0)
    flux = rng.normal(5, 0.5, times.size)
    err = rng.uniform(0.3, 0.7, times.size)
    keep = (times > 20) & (times < 60)
    gti = [[20, 60]]
    lc = Lightcurve(times, flux, err=err, dt=1, err_dist="gauss")
    ref_lc = Lightcurve(times[keep], flux[keep], err=err[keep], dt=1, err_dist="gauss", gti=gti)
    spec = func(lc, gti=gti, norm="leahy")
    ref = func(ref_lc, norm="leahy")
    assert spec.n == 40
    np.testing.assert_allclose(spec.power, ref.power)


def test_gti_argument_without_data_raises():
    """A gti that contains no bins of the light curve must give a clear error."""
    lc = _light_curve_or_events_for_gti_test("lc")
    with pytest.raises(ValueError, match="No bins of the light curve are inside the GTIs"):
        Powerspectrum(lc, gti=[[200, 300]])


def test_rebin_and_rebin_log_with_array_m_powerspectrum():
    """rebin and rebin_log preserve valid per-bin m for shift_and_add and notched spectra."""
    t = (np.arange(128) + 0.5) / 16
    c = 50.0 + 10.0 * np.sin(2 * np.pi * 4.0 * t)
    lc = Lightcurve(t, c, dt=1 / 16, skip_checks=True)
    dps = DynamicalPowerspectrum(lc, segment_size=2, norm="leahy")

    out = dps.shift_and_add([1.0, 1.5, 2.0, 2.5], nbins=6)
    reb = out.rebin(f=2)
    assert reb.m.shape == reb.freq.shape
    assert np.array_equal(reb.m, [5, 8, 8])
    assert reb.classical_significances().shape[1] <= reb.freq.size

    reb_log = out.rebin_log(0.2)
    assert reb_log.m.shape == reb_log.freq.shape
    assert np.sum(reb_log.m) == np.sum(out.m)
    assert reb_log.classical_significances().shape[1] <= reb_log.freq.size

    # Spectrum with array m and unnorm_power: compute_rms works after both rebin and rebin_log
    aps = AveragedPowerspectrum(lc, segment_size=2, norm="leahy")
    aps.m = np.full(aps.freq.shape, 40, dtype=int)
    aps_lin = aps.rebin(f=2)
    assert aps_lin.m.shape == aps_lin.freq.shape
    assert np.all(aps_lin.m == 80)
    rms_lin, _ = aps_lin.compute_rms(1.0, 6.0)
    assert np.isfinite(rms_lin)

    aps_log = aps.rebin_log(0.2)
    assert aps_log.m.shape == aps_log.freq.shape
    assert np.issubdtype(aps_log.m.dtype, np.integer)
    assert np.array_equal(aps_log.m, aps_log.k * 40)
    rms_log, _ = aps_log.compute_rms(1.0, 6.0)
    assert np.isfinite(rms_log)

    # Notched GtiCorrPowerspectrum: linear rebin (array m) followed by rebin_log with gaps
    lc_gap = Lightcurve(
        np.arange(0, 64, 1 / 16) + 1 / 32,
        50.0 + 5.0 * np.sin(2 * np.pi * 2.0 * (np.arange(0, 64, 1 / 16) + 1 / 32)),
        dt=1 / 16,
        gti=[[0, 28], [32, 64]],
        skip_checks=True,
    )
    gps = GtiCorrPowerspectrum(lc_gap)
    gps.mask[5:10] = False
    gps = gps.apply_mask(gps.mask)
    gps_lin = gps.rebin(df=0.25)
    gps_log = gps_lin.rebin_log(0.1)
    assert gps_log.m.shape == gps_log.freq.shape
    assert np.all(gps_log.m > 0)
    assert np.sum(gps_log.m) == np.sum(gps_lin.m)


def test_gti_corr_rebin_weighted_by_array_m():
    """GtiCorrPowerspectrum.rebin weights by m when averaging and agrees with Crossspectrum.rebin."""
    t = np.arange(0, 64, 1 / 16) + 1 / 32
    lc = Lightcurve(
        t,
        50.0 + 5.0 * np.sin(2 * np.pi * 2.0 * t),
        dt=1 / 16,
        gti=[[0, 28], [32, 64]],
        skip_checks=True,
    )
    gps = GtiCorrPowerspectrum(lc)
    gps.mask[10] = False
    gps = gps.apply_mask(gps.mask)
    gps.m = np.arange(1, gps.freq.size + 1)
    gps.power = np.linspace(1.0, 20.0, gps.freq.size)
    gps.power_err = np.linspace(0.2, 2.0, gps.freq.size)
    gps.unnorm_power = gps.power * 3.0
    gps.unnorm_power_err = gps.power_err * 3.0

    new_df = 4 * gps.df
    reb = gps.rebin(df=new_df, method="mean")
    m0 = gps.m[:4]
    assert reb.m[0] == np.sum(m0)
    assert np.isclose(reb.power[0], np.sum(m0 * gps.power[:4]) / np.sum(m0))
    assert np.isclose(reb.power_err[0], np.sqrt(np.sum((m0 * gps.power_err[:4]) ** 2)) / np.sum(m0))
    assert np.isclose(reb.unnorm_power[0], np.sum(m0 * gps.unnorm_power[:4]) / np.sum(m0))
    assert np.isclose(
        reb.unnorm_power_err[0],
        np.sqrt(np.sum((m0 * gps.unnorm_power_err[:4]) ** 2)) / np.sum(m0),
    )

    reb_sum = gps.rebin(df=new_df, method="sum")
    assert reb_sum.m[0] == np.sum(m0)
    assert np.isclose(reb_sum.power[0], np.sum(gps.power[:4]))
    assert np.isclose(reb_sum.power_err[0], np.sqrt(np.sum(gps.power_err[:4] ** 2)))
