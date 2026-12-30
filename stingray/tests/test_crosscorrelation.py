import numpy as np

import pytest
import warnings
import os

from stingray import AveragedCrossspectrum, Crossspectrum, EventList, LagSpectrum, Lightcurve
from stingray.crosscorrelation import CrossCorrelation, AutoCorrelation
from stingray.exceptions import StingrayError
from stingray.lombscargle import LombScargleCrossspectrum
from stingray.utils import ifft, fftfreq

import matplotlib.pyplot as plt


class TestCrossCorrelationBase(object):
    @classmethod
    def setup_class(cls):
        dt = 0.01
        length = 10000
        gti = [[0, length]]
        times = np.arange(dt / 2, length, dt)
        freq = 1 / 50
        flux1 = 0.5 + 0.5 * np.sin(2 * np.pi * freq * times)
        flux2 = 0.5 + 0.5 * np.sin(2 * np.pi * freq * (times - 20))
        kwargs = dict(err=np.zeros_like(times), err_dist="gauss", dt=dt, gti=gti, skip_checks=True)
        cls.lc1 = Lightcurve(times, flux1, **kwargs)
        cls.lc2 = Lightcurve(times, flux2, **kwargs)

    def test_crosscorr(self):
        cr = CrossCorrelation(self.lc1, self.lc2)
        assert np.isclose(cr.time_shift, -20, atol=0.1)

    def test_crosscorr_norm(self):
        cr = CrossCorrelation(self.lc1, self.lc2, norm="variance")
        assert np.isclose(cr.time_shift, -20, atol=0.1)
        assert np.isclose(np.max(cr.corr), 1, atol=0.01)
        assert np.isclose(np.min(cr.corr), -1, atol=0.01)

    def test_crosscorr_variance_norm_nonpositive_excess_variance(self):
        """Check that non-positive excess variance warns and returns NaN."""
        times = np.arange(10, dtype=float)
        counts = np.array([10.0, 20.0] * 5)
        lc_noisy = Lightcurve(
            times, counts, err=np.full(10, 10.0), err_dist="gauss", dt=1.0, skip_checks=True
        )
        lc_var = Lightcurve(
            times, counts, err=np.full(10, 1.0), err_dist="gauss", dt=1.0, skip_checks=True
        )
        for lc1, lc2 in [(lc_noisy, lc_noisy), (lc_noisy, lc_var)]:
            with pytest.warns(UserWarning, match="Excess variance is not positive"):
                cr = CrossCorrelation(lc1, lc2, norm="variance")
            assert cr.corr.shape == cr.time_lags.shape
            assert np.all(np.isnan(cr.corr))


class TestLagSign:
    """All lags are positive if the first light curve comes after the second."""

    delay = 0.3

    @classmethod
    def setup_class(cls):
        cls.dt, n_bins = 0.1, 1024
        rng = np.random.default_rng(1)
        times = np.arange(n_bins) * cls.dt
        noise = np.fft.rfft(rng.normal(size=n_bins))
        noise[np.fft.rfftfreq(n_bins, cls.dt) > 1] = 0
        signal = np.fft.irfft(noise)
        counts = 200 * (1 + 0.2 * signal / signal.std())
        late_counts = np.roll(counts, int(np.rint(cls.delay / cls.dt)))
        kwargs = dict(err=np.ones(n_bins), err_dist="gauss", dt=cls.dt, skip_checks=True)
        cls.late = Lightcurve(times, late_counts, **kwargs)
        cls.early = Lightcurve(times, counts, **kwargs)

    @pytest.mark.parametrize("fullspec", [True, False])
    @pytest.mark.parametrize("segment_size", [None, 25.6])
    def test_cross_correlation(self, fullspec, segment_size):
        """CrossCorrelation gives the same lag from light curves and from their cross spectrum."""
        assert np.isclose(CrossCorrelation(self.late, self.early).time_shift, self.delay)

        kwargs = dict(norm="none", fullspec=fullspec)
        if segment_size is None:
            cross = Crossspectrum(self.late, self.early, **kwargs)
        else:
            cross = AveragedCrossspectrum(self.late, self.early, segment_size, **kwargs)
        assert np.isclose(CrossCorrelation(cross=cross).time_shift, self.delay)

    @pytest.mark.parametrize("cross_class", [Crossspectrum, LombScargleCrossspectrum])
    def test_cross_spectrum(self, cross_class):
        """The time lags of cross spectra have the same sign as those of CrossCorrelation."""
        cross = cross_class(self.late, self.early, norm="none")
        lag = cross.time_lag()
        lag = lag[0] if isinstance(lag, tuple) else lag
        good = (cross.freq > 0) & (cross.freq < 0.5)
        assert np.isclose(np.median(np.real(lag[good])), self.delay, rtol=0.1)

    def test_lag_spectrum(self):
        """In a lag spectrum, the energy band is the first light curve, the reference the second."""
        rng = np.random.default_rng(2)
        times, energies = [], []
        for lc, energy in [(self.late, 6), (self.early, 1)]:
            events = np.repeat(lc.time, rng.poisson(lc.counts))
            times.append(events + rng.uniform(-self.dt / 2, self.dt / 2, events.size))
            energies.append(np.full(events.size, energy))
        times, energies = np.concatenate(times), np.concatenate(energies)
        order = np.argsort(times)
        gti = [[-self.dt / 2, self.late.time[-1] + self.dt / 2]]
        events = EventList(times[order], energy=energies[order], gti=gti)
        spec = LagSpectrum(
            events, [0.05, 0.5], [4, 8], [0.5, 2], bin_time=self.dt, segment_size=25.6
        )
        assert np.isclose(spec.spectrum[0], self.delay, rtol=0.1)


class TestCrossCorrelation(object):
    @classmethod
    def setup_class(cls):
        cls.lc1 = Lightcurve([1, 2, 3, 4, 5], [2, 3, 2, 4, 1])
        cls.lc2 = Lightcurve([1, 2, 3, 4, 5], [4, 8, 1, 9, 11])
        # Smaller Light curve
        cls.lc_s = Lightcurve([1, 2, 3], [5, 3, 2])
        # lc with different time resolution
        cls.lc_u = Lightcurve([1, 3, 5, 7, 9], [4, 8, 1, 9, 11])
        # Light curve with odd number of data points
        cls.lc_odd = Lightcurve([1, 2, 3, 4, 5], [2, 3, 2, 4, 1])
        # Light curve with even number of data points
        cls.lc_even = Lightcurve([1, 2, 3, 4, 5, 6], [2, 3, 2, 4, 1, 3])

    def test_empty_cross_correlation(self):
        cr = CrossCorrelation()
        assert cr.lc1 is None
        assert cr.lc2 is None
        assert cr.corr is None
        assert cr.time_shift is None
        assert cr.time_lags is None
        assert cr.dt is None
        assert cr.n is None
        assert cr.auto is False

    def test_almost_empty_works(self):
        cs = CrossCorrelation()
        cs.corr = np.array([660, 1790, 3026, 4019, 5164, 6647, 8105, 7023, 6012, 5162])
        _ = cs.cal_timeshift(dt=0.5)

    def test_empty_cross_correlation_with_dt(self):
        cr = CrossCorrelation()
        with pytest.raises(StingrayError):
            cr.cal_timeshift(dt=2.0)
        assert np.isclose(cr.dt, 2.0)

    def test_init_with_only_one_lc(self):
        with pytest.raises(TypeError):
            CrossCorrelation(self.lc1)

    def test_init_with_invalid_lc1(self):
        data = np.array([[2, 3, 2, 4, 1]])
        with pytest.raises(TypeError):
            CrossCorrelation(data, self.lc2)

    def test_init_with_invalid_lc2(self):
        data = np.array([[2, 3, 2, 4, 1]])
        with pytest.raises(TypeError):
            CrossCorrelation(self.lc1, data)

    def test_init_with_diff_time_bin(self):
        with pytest.raises(StingrayError):
            CrossCorrelation(self.lc_u, self.lc2)

    def test_corr_is_correct(self):
        result = np.array([1.92, 2.16, 1.8, -14.44, 11.12])
        lags_result = np.array([-2, -1, 0, 1, 2])
        cr = CrossCorrelation(self.lc1, self.lc2)
        assert np.allclose(cr.lc1, self.lc1)
        assert np.allclose(cr.lc2, self.lc2)
        assert np.allclose(cr.corr, result)
        assert np.isclose(cr.dt, self.lc1.dt)
        assert cr.n == 5
        assert np.allclose(cr.time_lags, lags_result)
        assert np.isclose(cr.time_shift, 2.0)
        assert cr.mode == "same"
        assert cr.auto is False

    def test_crossparam_input(self):
        # need to create new results to check against
        spec = Crossspectrum(self.lc1, self.lc2, fullspec=True)
        iff = ifft(np.conj(spec.power)).real
        time = fftfreq(len(iff), spec.df)
        time, resultifft = (list(t) for t in zip(*sorted(zip(time, iff))))
        cr2 = CrossCorrelation(cross=spec)
        lags_result = np.array([-2, -1, 0, 1, 2])

        assert np.allclose(cr2.cross.power, spec.power)
        assert np.allclose(cr2.cross.freq, spec.freq)
        assert np.allclose(cr2.corr, resultifft)
        assert np.isclose(cr2.dt, self.lc1.dt)
        assert cr2.n == 5
        assert np.allclose(cr2.time_lags, lags_result)
        assert cr2.mode == "same"
        assert cr2.auto is False

    @pytest.mark.parametrize("n_bins", [64, 65])
    @pytest.mark.parametrize("sign", [1, -1])
    def test_cross_with_positive_freqs_gives_the_true_delay(self, n_bins, sign):
        """A cross spectrum with only the positive frequencies gives the delay put in the data.

        The first light curve is early by 6 bins of 0.5 s: the lag is negative. With ``sign=-1``, the light curves are anticorrelated."""
        dt = 0.5
        times = np.arange(n_bins) * dt
        signal = np.random.default_rng(1).normal(size=n_bins)
        kwargs = dict(err=np.zeros(n_bins), err_dist="gauss", dt=dt, skip_checks=True)
        lc1 = Lightcurve(times, 100 + signal, **kwargs)
        lc2 = Lightcurve(times, 100 + sign * np.roll(signal, 6), **kwargs)
        cr = CrossCorrelation(cross=Crossspectrum(lc1, lc2, norm="none"))

        assert cr.n == n_bins
        assert np.isclose(cr.time_lags[np.argmax(sign * cr.corr)], -3.0)

    @pytest.mark.parametrize("rebin", ["rebin", "rebin_log"])
    def test_rebinned_cross_raises(self, rebin):
        times = np.arange(64) * 0.5
        counts = np.random.default_rng(1).poisson(100, 64)
        lc = Lightcurve(times, counts, dt=0.5, skip_checks=True)
        cs = getattr(Crossspectrum(lc, lc, norm="none"), rebin)(f=2)

        with pytest.raises(ValueError, match="rebinned"):
            CrossCorrelation(cross=cs)

    def test_cross_correlation_with_unequal_lc(self):
        result = np.array([-0.66666667, -0.33333333, -1.0, 0.66666667, 3.13333333])
        lags_result = np.array([-1.0, 0.0, 1.0, 2.0, 3.0])
        cr = CrossCorrelation(self.lc1, self.lc_s)
        assert np.allclose(cr.lc1, self.lc1)
        assert np.allclose(cr.lc2, self.lc_s)
        assert np.allclose(cr.corr, result)
        assert np.isclose(cr.dt, self.lc1.dt)
        assert cr.n == 5
        assert np.isclose(cr.time_shift, 3.0)
        assert np.allclose(cr.time_lags, lags_result)
        assert cr.mode == "same"
        assert cr.auto is False

    def test_mode_with_bad_input(self):
        with pytest.raises(TypeError):
            CrossCorrelation(self.lc1, self.lc2, mode=123)

    def test_mode_with_wrong_input(self):
        with pytest.raises(ValueError):
            CrossCorrelation(self.lc1, self.lc2, mode="default")

    def test_full_mode_is_correct(self):
        result = np.array([-1.76, 1.68, 1.92, 2.16, 1.8, -14.44, 11.12, -6.12, 3.64])
        lags_result = np.array([-4, -3, -2, -1, 0, 1, 2, 3, 4])
        cr = CrossCorrelation(self.lc1, self.lc2, mode="full")
        assert np.allclose(cr.lc1, self.lc1)
        assert np.allclose(cr.lc2, self.lc2)
        assert cr.mode == "full"
        assert cr.n == 9
        assert np.allclose(cr.corr, result)
        assert np.allclose(cr.time_lags, lags_result)
        assert np.isclose(cr.time_shift, 2.0)
        assert cr.auto is False

    def test_timeshift_with_no_corr_but_lc_assigned(self):
        result = np.array([1.92, 2.16, 1.8, -14.44, 11.12])
        lags_result = np.array([-2, -1, 0, 1, 2])
        cr = CrossCorrelation()
        cr.lc1 = self.lc1
        cr.lc2 = self.lc2
        cr.cal_timeshift(dt=1.0)
        assert np.allclose(cr.lc1, self.lc1)
        assert np.allclose(cr.lc2, self.lc2)
        assert np.allclose(cr.corr, result)
        assert np.isclose(cr.dt, self.lc1.dt)
        assert cr.n == 5
        assert np.allclose(cr.time_lags, lags_result)
        assert np.isclose(cr.time_shift, 2.0)
        assert cr.mode == "same"
        assert cr.auto is False

    def test_timeshift_with_corr_and_lc_assigned(self):
        result = np.array([1.92, 2.16, 1.8, -14.44, 11.12])
        lags_result = np.array([-2, -1, 0, 1, 2])
        cr = CrossCorrelation()
        cr.lc1 = self.lc1
        cr.lc2 = self.lc2
        cr.corr = result
        cr.cal_timeshift(dt=1.0)
        assert np.allclose(cr.lc1, self.lc1)
        assert np.allclose(cr.lc2, self.lc2)
        assert np.allclose(cr.corr, result)
        assert np.isclose(cr.dt, self.lc1.dt)
        assert cr.n == 5
        assert np.allclose(cr.time_lags, lags_result)
        assert np.isclose(cr.time_shift, 2.0)
        assert cr.mode == "same"
        assert cr.auto is False

    def test_simple_plot(self):
        cr = CrossCorrelation(self.lc1, self.lc2)
        cr.plot()
        assert plt.fignum_exists(1)

    def test_plot_wrong_label_type(self):
        cr = CrossCorrelation(self.lc1, self.lc2)
        with pytest.raises(TypeError):
            with pytest.warns(UserWarning, match="must be either a list or tuple") as w:
                cr.plot(labels=123)

    def test_plot_labels_index_error(self):
        cr = CrossCorrelation(self.lc1, self.lc2)
        with pytest.warns(UserWarning, match="must have two labels") as w:
            cr.plot(labels="x")

    def test_plot_axis(self):
        cr = CrossCorrelation(self.lc1, self.lc2)
        cr.plot(axis=[0, 1, 0, 100])
        assert plt.fignum_exists(1)

    def test_plot_title(self):
        cr = CrossCorrelation(self.lc1, self.lc2)
        cr.plot(title="Test for Cross Correlation")
        assert plt.fignum_exists(1)

    def test_plot_default_filename(self):
        cr = CrossCorrelation(self.lc1, self.lc2)
        cr.plot(save=True, title="Correlation")
        assert os.path.isfile("corr.pdf")
        os.unlink("corr.pdf")

    def test_plot_custom_filename(self):
        cr = CrossCorrelation(self.lc1, self.lc2)
        cr.plot(save=True, filename="cr.png")
        assert os.path.isfile("cr.png")
        os.unlink("cr.png")

    @pytest.mark.parametrize("err_dist", ["poisson", "gauss"])
    def test_variance_norm_subtracts_noise(self, err_dist):
        """Two light curves with the same signal and independent noise have a peak correlation
        of 1, for low-count Poisson data and for Gaussian data with unequal error bars."""
        rng = np.random.default_rng(1)
        times = np.arange(20000) + 0.5
        signal = 3 + 1.5 * np.sin(2 * np.pi * times / 100)
        lcs = []
        for _ in range(2):
            if err_dist == "poisson":
                counts, err = rng.poisson(signal), None
            else:
                err = np.tile([0.5, 2.5], times.size // 2)
                counts = rng.normal(signal, err)
            lcs.append(Lightcurve(times, counts, err=err, dt=1, err_dist=err_dist))
        cr = CrossCorrelation(*lcs, norm="variance")
        assert np.isclose(cr.corr.max(), 1, atol=0.1)

    def test_auto_correlation(self):
        result = np.array([1.68, -3.36, 5.2, -3.36, 1.68])
        lags_result = np.array([-2, -1, 0, 1, 2])
        ac = AutoCorrelation(self.lc1)
        assert np.allclose(ac.lc1, self.lc1)
        assert np.allclose(ac.lc2, self.lc1)
        assert np.allclose(ac.corr, result)
        assert np.isclose(ac.dt, self.lc1.dt)
        assert ac.n == 5
        assert np.allclose(ac.time_lags, lags_result)
        assert np.isclose(ac.time_shift, 0.0)
        assert ac.mode == "same"
        assert ac.auto is True

    def test_auto_correlation_with_full_mode(self):
        result = np.array([0.56, -1.48, 1.68, -3.36, 5.2, -3.36, 1.68, -1.48, 0.56])
        lags_result = np.array([-4, -3, -2, -1, 0, 1, 2, 3, 4])
        ac = AutoCorrelation(self.lc1, mode="full")
        assert np.allclose(ac.lc1, self.lc1)
        assert np.allclose(ac.lc2, self.lc1)
        assert np.allclose(ac.corr, result)
        assert np.isclose(ac.dt, self.lc1.dt)
        assert ac.n == 9
        assert np.allclose(ac.time_lags, lags_result)
        assert np.isclose(ac.time_shift, 0.0)
        assert ac.mode == "full"
        assert ac.auto is True

    def test_cross_correlation_with_identical_lc_oddlength(self):
        result = np.array([1.68, -3.36, 5.2, -3.36, 1.68])
        lags_result = np.array([-2, -1, 0, 1, 2])
        cr = CrossCorrelation(self.lc_odd, self.lc_odd)
        assert np.allclose(cr.lc1, cr.lc2)
        assert np.allclose(cr.corr, result)
        assert np.isclose(cr.dt, self.lc_odd.dt)
        assert cr.n == 5
        assert np.allclose(cr.time_lags, lags_result)
        assert np.isclose(cr.time_shift, 0.0)
        assert cr.mode == "same"
        assert cr.auto is False

    def test_cross_correlation_with_identical_lc_evenlength(self):
        result = np.array([-1.75, 2.5, -4.25, 5.5, -4.25, 2.5])
        lags_result = np.array([-3, -2, -1, 0, 1, 2])
        cr = CrossCorrelation(self.lc_even, self.lc_even)
        assert np.allclose(cr.lc1, cr.lc2)
        assert np.allclose(cr.corr, result)
        assert np.isclose(cr.dt, self.lc_even.dt)
        assert cr.n == 6
        assert np.allclose(cr.time_lags, lags_result)
        assert np.isclose(cr.time_shift, 0.0)
        assert cr.mode == "same"
        assert cr.auto is False
