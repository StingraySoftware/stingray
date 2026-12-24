import copy

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.interpolate import interp1d
from astropy.modeling.models import Lorentz1D

from stingray.events import EventList
from stingray.exceptions import StingrayError
from stingray.lightcurve import Lightcurve
from stingray.lombscargle import LombScargleCrossspectrum, LombScarglePowerspectrum
from stingray.lombscargle import _autofrequency
from stingray.simulator import Simulator

rng = np.random.RandomState(20150907)


def test_autofrequency():
    freqs = _autofrequency(min_freq=0.1, max_freq=0.5, df=0.1)
    assert np.allclose(freqs, [0.1, 0.2, 0.3, 0.4, 0.5])
    freqs = _autofrequency(min_freq=0.1, max_freq=0.5, length=10)
    assert np.allclose(freqs, [0.1, 0.2, 0.3, 0.4, 0.5])
    freqs = _autofrequency(max_freq=0.5, df=0.2)
    assert np.allclose(freqs, [0.1, 0.3, 0.5])
    freqs = _autofrequency(min_freq=0.1, dt=1, length=10)
    assert np.allclose(freqs, [0.1, 0.2, 0.3, 0.4, 0.5])
    with pytest.raises(ValueError, match="Either df or length must be specified."):
        _autofrequency(min_freq=0.01, max_freq=0.5)
    with pytest.raises(ValueError, match="Either max_freq or dt must be"):
        _autofrequency(min_freq=0.01, df=1)
    with pytest.warns(UserWarning, match="min_freq must be positive and >0."):
        freqs = _autofrequency(min_freq=-0.1, max_freq=0.5, df=0.1)


class TestLombScargleCrossspectrum:
    def setup_class(self):
        sim = Simulator(0.0001, 50, 100, 1, random_state=42, tstart=0)
        lc1 = sim.simulate(0)
        lc2 = sim.simulate(0)
        self.rate1 = lc1.countrate
        self.rate2 = lc2.countrate
        low, high = lc1.time.min(), lc1.time.max()
        s1 = lc1.counts
        s2 = lc2.counts
        t = lc1.time
        self.time = lc1.time
        t_new = t.copy()
        t_new[1:-1] = t[1:-1] + (rng.rand(len(t) - 2) / (high - low))
        s1_new = interp1d(t, s1, fill_value="extrapolate")(t_new)
        s2_new = interp1d(t, s2, fill_value="extrapolate")(t_new)
        self.lc1 = Lightcurve(t, s1_new, dt=lc1.dt)
        self.lc2 = Lightcurve(t, s2_new, dt=lc2.dt)
        self.lscs = LombScargleCrossspectrum(lc1, lc2)

    def test_eventlist(self):
        counts = rng.poisson(10, 1000)
        times = np.arange(0, 1000, 1)
        lc1 = Lightcurve(times, counts, dt=1)
        lc2 = Lightcurve(times, counts, dt=1)
        ev1 = EventList.from_lc(lc1)
        ev2 = EventList.from_lc(lc2)
        ev_lscs = LombScargleCrossspectrum(ev1, ev2, dt=1)
        lc_lscs = LombScargleCrossspectrum(lc1, lc2, dt=1)

        assert np.argmax(lc_lscs.power) == np.argmax(ev_lscs.power)
        assert np.all(ev_lscs.freq == lc_lscs.freq)
        assert np.all(ev_lscs.power == lc_lscs.power)
        assert ev_lscs.freq[np.argmax(ev_lscs.power)] == lc_lscs.freq[np.argmax(lc_lscs.power)] != 0
        # Same integer grid ends at Nyquist: cross power must stay finite there.
        assert ev_lscs.freq[-1] == 0.5 / lc1.dt
        assert np.all(np.isfinite(ev_lscs.power))

    @pytest.mark.parametrize("skip_checks", [True, False])
    def test_initialize_empty(self, skip_checks):
        lscs = LombScargleCrossspectrum(skip_checks=skip_checks)
        lscs.freq is None
        lscs.power is None

    def test_make_empty_crossspectrum(self):
        lscs = LombScargleCrossspectrum()
        assert lscs.freq is None
        assert lscs.power is None
        assert lscs.df is None
        assert lscs.nphots1 is None
        assert lscs.nphots2 is None
        assert lscs.m == 1
        assert lscs.n is None
        assert lscs.power_err is None
        assert lscs.dt is None
        assert lscs.err_dist is None
        assert lscs.variance1 is None
        assert lscs.variance2 is None
        assert lscs.meancounts1 is None
        assert lscs.meancounts2 is None
        assert lscs.oversampling is None
        assert lscs.method is None

    def test_bad_input(self):
        with pytest.raises(TypeError):
            lscs = LombScargleCrossspectrum(1, self.lc1)
        with pytest.raises(TypeError):
            lscs = LombScargleCrossspectrum("smooth", "criminal")

    def test_one_lightcurve(self):
        with pytest.raises(ValueError):
            lscs = LombScargleCrossspectrum(self.lc1, None)

    def test_init_with_norm_not_str(self):
        with pytest.raises(TypeError):
            lscs = LombScargleCrossspectrum(self.lc1, self.lc2, norm=1)

    def test_init_with_invalid_norm(self):
        with pytest.raises(ValueError):
            lscs = LombScargleCrossspectrum(self.lc1, self.lc2, norm="frabs")

    def test_init_with_power_type_not_str(self):
        with pytest.raises(TypeError):
            lscs = LombScargleCrossspectrum(self.lc1, self.lc2, power_type=3)

    def test_init_with_invalid_power_type(self):
        with pytest.raises(ValueError):
            lscs = LombScargleCrossspectrum(self.lc1, self.lc2, power_type="reel")

    def test_init_with_wrong_lc_instance(self):
        lc1_ = {"a": 1, "b": 2}
        lc2_ = {"a": 1, "b": 2}
        with pytest.raises(TypeError):
            lscs = LombScargleCrossspectrum(lc1_, lc2_, dt=1)

    def test_init_with_wrong_lc2_instance(self):
        lc_ = {"a": 1, "b": 2}
        with pytest.raises(TypeError):
            lscs = LombScargleCrossspectrum(self.lc1, lc_)

    def test_init_with_wrong_lc1_instance(self):
        lc_ = {"a": 1, "b": 2}
        with pytest.raises(TypeError):
            lscs = LombScargleCrossspectrum(lc_, self.lc2)

    def test_init_with_invalid_min_freq(self):
        with pytest.raises(ValueError):
            lscs = LombScargleCrossspectrum(self.lc1, self.lc2, min_freq=-1)

    def test_init_with_invalid_max_freq(self):
        with pytest.raises(ValueError):
            lscs = LombScargleCrossspectrum(self.lc1, self.lc2, max_freq=1, min_freq=3)

    def test_init_with_negative_max_freq(self):
        with pytest.raises(ValueError):
            lscs = LombScargleCrossspectrum(self.lc1, self.lc2, max_freq=-1)

    def test_make_crossspectrum_diff_lc_counts_shape(self):
        sim = Simulator(0.0001, 103, 100, 1, random_state=42, tstart=0)
        lc_ = sim.simulate(0)
        lscs = LombScargleCrossspectrum(self.lc1, lc_)

    def test_make_crossspectrum_diff_lc_stat(self):
        """A Poisson and a Gaussian light curve can be combined: the noise level of each is
        calculated from the counts and from the error bars, respectively."""
        lc_ = copy.deepcopy(self.lc1)
        lc_.counts_err = np.full(lc_.n, 3.0)
        lc_.err_dist = "gauss"
        cs = LombScargleCrossspectrum(self.lc1, lc_)
        assert np.isclose(cs.variance1, self.lc1.meancounts)
        assert np.isclose(cs.variance2, 9)

    @pytest.mark.parametrize("power_type", ["real", "absolute", "all"])
    def test_power_type(self, power_type):
        lscs = LombScargleCrossspectrum(self.lc1, self.lc2, power_type=power_type)
        assert lscs.power_type == power_type

    @pytest.mark.parametrize("method", ["fft", "randommethod"])
    def test_init_with_invalid_method(self, method):
        with pytest.raises(ValueError):
            lscs = LombScargleCrossspectrum(self.lc1, self.lc2, method=method)

    def test_with_invalid_fullspec(self):
        with pytest.raises(TypeError):
            lscs = LombScargleCrossspectrum(self.lc1, self.lc2, fullspec=1)

    def test_with_invalid_oversampling(self):
        with pytest.raises(TypeError):
            lscs = LombScargleCrossspectrum(self.lc1, self.lc2, oversampling="invalid")

    def test_invalid_mixed_data(self):
        data2 = EventList(self.lc2.time[3:], np.ones_like(self.lc2.time[3:]))
        with pytest.raises(TypeError):
            lscs = LombScargleCrossspectrum(self.lc1, data2)
        with pytest.raises(TypeError):
            lscs = LombScargleCrossspectrum(data2, self.lc1)

    def test_fullspec(self):
        lscs = LombScargleCrossspectrum(self.lc1, self.lc2, fullspec=True)
        assert lscs.fullspec

    def test_valid_method(self):
        lscs_s = LombScargleCrossspectrum(self.lc1, self.lc2, method="slow")
        assert lscs_s.method == "slow"
        lscs_f = LombScargleCrossspectrum(self.lc1, self.lc2, method="fast", oversampling=10)
        assert lscs_f.method == "fast"
        # Amplitude guards the normalization (Bug 2) end to end; the lag check
        # only exercises the lag plumbing, since a shared FT phase error
        # cancels in FT1*conj(FT2) (phase coverage lives in test_lsft_slow_fast).
        ok = np.abs(lscs_s.unnorm_power) > 1e-3 * np.max(np.abs(lscs_s.unnorm_power))
        amp = np.abs(np.abs(lscs_f.unnorm_power[ok]) - np.abs(lscs_s.unnorm_power[ok]))
        assert np.max(amp) / np.max(np.abs(lscs_s.unnorm_power)) < 5e-2
        dphi = np.angle(lscs_f.unnorm_power[ok] * np.conj(lscs_s.unnorm_power[ok]))
        assert np.max(np.abs(dphi)) < 2e-2

    @pytest.mark.parametrize(
        "func_name",
        [
            "classical_significances",
            "from_time_array",
            "from_events",
            "from_lightcurve",
            "from_lc_iterable",
        ],
    )
    def test_raise_on_invalid_function(self, func_name):
        with pytest.raises(AttributeError):
            lscs = LombScargleCrossspectrum(self.lc1, self.lc2)
            func = getattr(lscs, func_name)
            func()

    def test_no_dt(self):
        el1 = EventList(self.lc1.time, self.lc1.counts, dt=None)
        el2 = EventList(self.lc2.time, self.lc2.counts, dt=None)
        with pytest.raises(ValueError):
            lscs = LombScargleCrossspectrum(el1, el2)

    @pytest.mark.parametrize("phase_lag", [0.05, 0.1, 0.2, 0.4])
    def test_time_phase_lag(self, phase_lag):
        freq = 1.112323232252

        def func(time, phase=0):
            return 2 + np.sin(2 * np.pi * (time * freq - phase))

        time = np.sort(rng.uniform(0, 100, 3000))

        with pytest.warns(UserWarning):
            lc1 = Lightcurve(time, func(time, 0))
            lc2 = Lightcurve(time, func(time, phase_lag))

        lscs = LombScargleCrossspectrum(lc1, lc2)
        measured_time_lag = lscs.time_lag()[0] * 2 * np.pi * lscs.freq[lscs.freq >= 0]
        measured_phase_lag = lscs.phase_lag()[0]
        measured_time_lag[np.isnan(measured_time_lag)] = measured_phase_lag[
            np.isnan(measured_time_lag)
        ]
        assert np.allclose(measured_phase_lag, measured_time_lag, atol=1e-1)

    @pytest.mark.parametrize("phase_offset", [0.3, -0.5])
    def test_fast_matches_slow_phase_lag(self, phase_offset):
        # Sanity check: fast and slow cross spectra agree on peak bin, power and
        # phase lag. Shared phase errors cancel in the cross product, so this does
        # not guard against the lsft_fast phase bugs; lsft tests cover those.
        rng_ = np.random.default_rng(7)
        times = np.arange(0, 1000, 1.0)
        f = 0.05
        noise1 = 0.5 * rng_.normal(size=times.size)
        noise2 = 0.5 * rng_.normal(size=times.size)
        s1 = 10 + np.sin(2 * np.pi * f * times) + noise1
        s2 = 10 + np.sin(2 * np.pi * f * times - phase_offset) + noise2
        lc1 = Lightcurve(times, s1, dt=1)
        lc2 = Lightcurve(times, s2, dt=1)

        # Exact-Nyquist handling is out of scope for this interior-frequency check.
        slow = LombScargleCrossspectrum(lc1, lc2, method="slow", max_freq=0.49)
        fast = LombScargleCrossspectrum(lc1, lc2, method="fast", oversampling=10, max_freq=0.49)
        i = np.argmax(slow.power)
        assert np.argmax(fast.power) == i
        # Cross power carries the normalization, so check its magnitude too.
        assert np.isclose(fast.power[i], slow.power[i], rtol=1e-2)
        lag_diff = fast.phase_lag()[0][i] - slow.phase_lag()[0][i]
        assert np.abs(np.angle(np.exp(1j * lag_diff))) < 1e-2

    @pytest.mark.parametrize("method", ["fast", "slow"])
    def test_lag_with_different_sampling(self, method):
        """The lag of a delayed sinusoid is right even if the two light curves have different
        GTIs and time bins, so that the two Lomb-Scargle transforms have different time offsets."""
        delay = 1.3
        t1 = np.arange(0, 400, 1.0) + 0.5
        t2 = t1 + 0.4

        def make_cs(f):
            lc1 = Lightcurve(t1, 10 + np.sin(2 * np.pi * f * t1), dt=1, gti=[[0, 150], [200, 400]])
            lc2 = Lightcurve(
                t2, 10 + np.sin(2 * np.pi * f * (t2 - delay)), dt=1, gti=[[30, 180], [220, 400.4]]
            )
            return LombScargleCrossspectrum(lc1, lc2, method=method)

        # Put the signal exactly on a frequency of the grid
        freqs = make_cs(0.07).freq
        i = np.argmin(np.abs(freqs - 0.0725))
        f = freqs[i]
        lscs = make_cs(f)
        lag_diff = lscs.phase_lag()[0][i] + 2 * np.pi * f * delay
        assert np.abs(np.angle(np.exp(1j * lag_diff))) < 0.02


def test_lag_errors_match_scatter():
    """Lag errors of rebinned cross spectra contain the true lag ~68% of the times, with gaps and
    time bins offset between the light curves; noise-dominated or unbinned lags get error pi."""
    rand = np.random.default_rng(0)
    dt, length, delay, nsim = 0.1, 1000, 0.5, 30
    t = np.arange(0, length, dt) + dt / 2
    t_fine = np.arange(4 * t.size) * dt / 4
    freq_fine = np.fft.rfftfreq(t_fine.size, dt / 4)
    amplitude = np.sqrt(1 / (1 + (freq_fine / 0.05) ** 2))
    amplitude[0] = 0
    gti = [[0, 200], [550, 750]]
    covered, constrained, freq = [], [], None
    for i in range(nsim):
        noise = rand.normal(size=freq_fine.size) + 1j * rand.normal(size=freq_fine.size)
        x = np.fft.irfft(amplitude * noise, n=t_fine.size)
        x *= 0.3 / x.std()
        flux1 = np.clip(1 + np.interp(t, t_fine, x), 0, None)
        flux2 = np.clip(1 + np.interp(t + dt / 2 - delay, t_fine, x), 0, None)
        lc1 = Lightcurve(t, rand.poisson(5 * flux1), dt=dt, gti=gti, skip_checks=True)
        lc2 = Lightcurve(t + dt / 2, rand.poisson(5 * flux2), dt=dt, gti=gti, skip_checks=True)
        lscs = LombScargleCrossspectrum(lc1, lc2)
        if i == 0:
            assert np.all(lscs.phase_lag()[1] == np.pi)
        lscs = lscs.rebin(f=30)
        lag, lag_err = lscs.phase_lag()
        true_err = np.abs(np.angle(np.exp(1j * (lag + 2 * np.pi * lscs.freq * delay))))
        covered.append(true_err < lag_err)
        constrained.append(lag_err < np.pi)
        freq = lscs.freq
    covered, constrained = np.array(covered), np.array(constrained)
    assert 0.55 < np.mean(covered[constrained]) < 0.8
    # Signal-dominated below 0.1 Hz, noise-dominated above 1 Hz
    assert np.mean(constrained[:, freq < 0.1]) > 0.95
    assert not np.any(constrained[:, freq > 1])


class TestLombScarglePowerspectrum:
    def setup_class(self):
        sim = Simulator(0.0001, 100, 100, 1, random_state=42, tstart=0)
        lc = sim.simulate(0)
        self.rate = lc.countrate
        low, high = lc.time.min(), lc.time.max()
        s1 = lc.counts
        t = lc.time
        t_new = t.copy()
        t_new[1:-1] = t[1:-1] + (rng.rand(len(t) - 2) / (high - low))
        s_new = interp1d(t, s1, fill_value="extrapolate")(t_new)
        self.lc = Lightcurve(t, s_new, dt=lc.dt)

    @pytest.mark.parametrize("norm", ["leahy", "frac", "abs", "none"])
    def test_normalize_powerspectrum(self, norm):
        lps = LombScarglePowerspectrum(self.lc, norm=norm)
        assert lps.norm == norm

    @pytest.mark.parametrize("skip_checks", [True, False])
    def test_init_empty(self, skip_checks):
        ps = LombScarglePowerspectrum(skip_checks=skip_checks)
        assert ps.freq is None
        assert ps.power is None
        assert ps.power_err is None
        assert ps.df is None
        assert ps.m == 1

    def test_make_empty_powerspectrum(self):
        ps = LombScarglePowerspectrum()
        assert ps.freq is None
        assert ps.power is None
        assert ps.power_err is None
        assert ps.df is None
        assert ps.m == 1
        assert ps.nphots1 is None
        assert ps.nphots2 is None
        assert ps.method is None

    def test_ps_real(self):
        counts = rng.poisson(10, 1000)
        times = np.arange(0, 1000, 1)
        lc = Lightcurve(times, counts, dt=1)
        ps = LombScarglePowerspectrum(lc)
        assert np.allclose(ps.power.imag, np.zeros_like(ps.power.imag), atol=1e-4)
        # Integer grid ends exactly at Nyquist: the degenerate bin must stay
        # finite (guarded) rather than NaN.
        assert ps.freq[-1] == 0.5 / lc.dt
        assert np.all(np.isfinite(ps.power))

    @pytest.mark.parametrize("from_events", [False, True])
    @pytest.mark.parametrize(
        "norm,power_type",
        [("leahy", "all"), ("frac", "real"), ("abs", "absolute"), ("none", "all")],
    )
    def test_ps_powers_are_real(self, norm, power_type, from_events):
        """The powers of a Lomb-Scargle power spectrum are real, from light curves and event lists.

        A power spectrum is the squared modulus of the Fourier transform, so its imaginary part
        is only rounding noise: it must not be kept, unlike in the cross spectrum.
        """
        rng_ = np.random.default_rng(1)
        time = np.arange(0, 100, 0.1)
        if from_events:
            data = EventList(np.sort(rng_.uniform(0, 100, 3000)), gti=[[0, 100]])
        else:
            data = Lightcurve(time, rng_.poisson(100, time.size), dt=0.1, skip_checks=True)
        ps = LombScarglePowerspectrum(data, norm=norm, power_type=power_type, dt=0.1)
        for attr in ["power", "unnorm_power", "unnorm_power1", "unnorm_power2"]:
            assert not np.iscomplexobj(getattr(ps, attr)), attr

    def test_ps_plot_has_one_curve(self):
        """Plotting a Lomb-Scargle power spectrum draws one curve, with no imaginary-part axis.

        The plot shows an extra "Imaginary Part" axis only for complex powers, so a single
        axis with a single line means that the powers are real.
        """
        time = np.arange(0, 100, 0.1)
        counts = np.random.default_rng(1).poisson(100, time.size)
        lc = Lightcurve(time, counts, dt=0.1, skip_checks=True)
        LombScarglePowerspectrum(lc, norm="leahy").plot()
        fig = plt.gcf()
        assert len(fig.axes) == 1
        assert len(fig.axes[0].get_lines()) == 1
        plt.close(fig)

    def test_ps_uneven_fast_matches_slow(self):
        # Issue #988 repro shape: uneven sampling through the class plumbing.
        rng_ = np.random.default_rng(42)
        t = np.sort(rng_.uniform(0, 100, 300))
        y = rng_.normal(size=t.size)
        with pytest.warns(UserWarning, match="Bin sizes in input time array"):
            lc = Lightcurve(t, y, dt=0.01)
        slow = LombScarglePowerspectrum(lc, method="slow")
        fast = LombScarglePowerspectrum(lc, method="fast", oversampling=10)
        assert np.all(np.isfinite(fast.power))
        assert np.argmax(np.abs(fast.power)) == np.argmax(np.abs(slow.power))
        ok = np.abs(slow.power) > 1e-3 * np.max(np.abs(slow.power))
        amp = np.abs(np.abs(fast.power[ok]) - np.abs(slow.power[ok]))
        assert np.max(amp) / np.max(np.abs(slow.power)) < 1e-2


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
        cls.M = 1
        cls.nphots = 1_000_000
        cls.rms = 0.5
        meanrate = cls.nphots / cls.segment_size
        cls.poisson_noise_rms = 2 / meanrate
        pds_shape_rms = cls.pds_shape_raw / np.sum(cls.pds_shape_raw * cls.df) * cls.rms**2
        pds_shape_rms += cls.poisson_noise_rms

        random_part = rng.chisquare(2 * cls.M, size=cls.pds_shape_raw.size) / 2 / cls.M
        pds_rms_noisy = random_part * pds_shape_rms

        pds_unnorm = pds_rms_noisy * meanrate / 2 * cls.nphots
        cls.pds = LombScarglePowerspectrum()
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
        with pytest.warns(UserWarning, match="All power spectral bins have M<30."):
            rms_from_ps, rmse_from_ps = pds.compute_rms(self.freqs.min(), self.freqs.max())
        assert np.isclose(rms_from_ps, self.rms, atol=3 * rmse_from_ps)

    @pytest.mark.parametrize("norm", ["none", "frac", "leahy", "abs"])
    def test_rms_rebinning(self, norm):
        pds = self.pds.to_norm(norm)
        pds = pds.rebin_log(0.04)
        with pytest.warns(UserWarning, match="All power spectral bins have M<30."):
            rms_from_ps, rmse_from_ps = pds.compute_rms(self.freqs.min(), self.freqs.max())

        assert np.isclose(rms_from_ps, self.rms, atol=3 * rmse_from_ps)


def test_df_passed_and_default_from_lightcurve():
    """Verify df is respected when provided and populated from length when omitted."""
    t = np.linspace(0, 10, 50)
    lc1 = Lightcurve(t, 10 + np.sin(2 * np.pi * 0.5 * t), skip_checks=True)
    lc2 = Lightcurve(t, 10 + np.cos(2 * np.pi * 0.5 * t), skip_checks=True)

    cs_custom = LombScargleCrossspectrum(lc1, lc2, df=0.25)
    assert cs_custom.df == pytest.approx(0.25)
    assert np.allclose(np.diff(cs_custom.freq), 0.25)

    ps_default = LombScarglePowerspectrum(lc1)
    assert ps_default.df == pytest.approx(1 / (t[-1] - t[0]))
    assert ps_default.df == pytest.approx(ps_default.freq[1] - ps_default.freq[0])


def test_ps_preserves_dt_from_lightcurve():
    """Verify LombScarglePowerspectrum keeps lightcurve dt when dt is omitted."""
    t = np.linspace(0, 10, 50)
    lc = Lightcurve(t, 10 + np.sin(2 * np.pi * 0.5 * t), skip_checks=True)
    ps = LombScarglePowerspectrum(lc)
    assert ps.dt == pytest.approx(lc.dt)


@pytest.mark.parametrize("power_type,op", [("real", np.real), ("absolute", np.abs)])
def test_power_type_preserves_unnorm_power(power_type, op):
    """Verify unnorm_power is not overwritten with normalized power for real/absolute."""
    t = np.linspace(0, 10, 50)
    lc1 = Lightcurve(t, 10 + np.sin(2 * np.pi * 0.5 * t), skip_checks=True)
    lc2 = Lightcurve(t, 10 + np.cos(2 * np.pi * 0.5 * t), skip_checks=True)

    cs_all = LombScargleCrossspectrum(lc1, lc2, norm="frac", power_type="all")
    cs = LombScargleCrossspectrum(lc1, lc2, norm="frac", power_type=power_type)
    assert np.allclose(cs.unnorm_power, op(cs_all.unnorm_power))
    assert not np.allclose(cs.unnorm_power, cs.power)


def test_compute_rms_from_lightcurve():
    """Verify compute_rms works on LombScarglePowerspectrum and LombScargleCrossspectrum."""
    t = np.linspace(0, 10, 50)
    lc1 = Lightcurve(t, 10 + 5 * np.sin(2 * np.pi * 0.5 * t), skip_checks=True)
    lc2 = Lightcurve(t, 10 + 5 * np.cos(2 * np.pi * 0.5 * t), skip_checks=True)

    ps = LombScarglePowerspectrum(lc1, norm="frac")
    with pytest.warns(UserWarning, match="All power spectral bins have M<30."):
        rms_ps, rmse_ps = ps.compute_rms(0.4, 0.6)
    assert np.isfinite(rms_ps) and np.isfinite(rmse_ps)

    with pytest.warns(UserWarning, match="All power spectral bins have M<30."):
        rms_ps0, rmse_ps0 = ps.compute_rms(0.1, 1.0, poisson_noise_level=0)
    assert np.isfinite(rms_ps0) and np.isfinite(rmse_ps0)

    cs = LombScargleCrossspectrum(lc1, lc2, norm="frac", power_type="real")
    with pytest.warns(UserWarning, match="All power spectral bins have M<30."):
        rms_cs, rmse_cs = cs.compute_rms(0.1, 1.0, poisson_noise_level=0)
    assert np.isfinite(rms_cs) and np.isfinite(rmse_cs)


def test_time_lag_accepts_longdouble_event_times():
    """time_lag() gives the double-precision result when the event times are np.longdouble.

    The phase lag passes through the coherence code, which only accepts double precision.
    """
    rng = np.random.default_rng(7)
    times = np.sort(rng.uniform(0, 200, 4000))
    gti = [[0, 200]]
    kwargs = dict(dt=0.1, max_freq=2, norm="leahy")
    ref = LombScargleCrossspectrum(
        EventList(times, gti=gti), EventList(times[::2], gti=gti), **kwargs
    )
    ld_gti = np.longdouble(gti)
    ld = LombScargleCrossspectrum(
        EventList(times.astype(np.longdouble), gti=ld_gti),
        EventList(times[::2].astype(np.longdouble), gti=ld_gti),
        **kwargs,
    )
    assert np.allclose(np.asarray(ld.time_lag()), np.asarray(ref.time_lag()))
