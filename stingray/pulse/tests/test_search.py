import numpy as np
import pytest
import matplotlib.pyplot as plt

from stingray.pulse import epoch_folding_search, z_n_search
from stingray.pulse import phase_dispersion_search
from stingray.pulse import phaseogram, plot_phaseogram
from stingray.pulse.search import _profile_fast, _folding_search
from stingray.pulse import plot_profile
from stingray.pulse import ef_profile_stat, fold_events, z_n
from stingray import Lightcurve
from stingray.events import EventList
from stingray.utils import StingrayWarning

pytestmark = pytest.mark.slow

np.random.seed(20150907)


class TestAll(object):
    """Unit tests for the stingray.pulse.search module."""

    @classmethod
    def setup_class(cls):
        cls.pulse_frequency = 1 / 0.101
        cls.tstart = 0
        cls.tend = 25.25
        cls.tseg = cls.tend - cls.tstart
        cls.dt = 0.01212
        cls.times = np.arange(cls.tstart, cls.tend, cls.dt) + cls.dt / 2
        cls.counts = 100 + 20 * np.cos(2 * np.pi * cls.times * cls.pulse_frequency)
        cls.gti = [[cls.tstart, cls.tend]]
        no_err = np.zeros_like(cls.counts)
        lc = Lightcurve(cls.times, cls.counts, err=no_err, gti=cls.gti, err_dist="gauss")
        events = EventList()
        events.simulate_times(lc)
        counts = np.random.poisson(lc.counts)
        cls.lc = Lightcurve(lc.time, counts)
        cls.event_times = events.time

    def test_prepare(self):
        pass

    def test_phaseogram(self):
        phaseogr, phases, times, additional_info = phaseogram(
            self.event_times, self.pulse_frequency
        )
        assert np.all(times < 25.6)
        assert np.any(times > 25)
        assert np.all((phases >= 0) & (phases <= 2))
        plt.close(plt.gcf())

    def test_phaseogram_bad_weights(self):
        with pytest.raises(ValueError) as excinfo:
            phaseogr, phases, times, additional_info = phaseogram(
                self.event_times, self.pulse_frequency, weights=[0, 2]
            )
        assert "must match" in str(excinfo.value)

    def test_phaseogram_weights(self):
        phaseogr, phases, times, additional_info = phaseogram(
            self.times, self.pulse_frequency, weights=self.counts, nph=16
        )
        assert np.all(times < 25.6)
        assert np.any(times > 25)
        assert np.all((phases >= 0) & (phases <= 2))
        fig = plt.figure("Phaseogram direct weights")
        plot_phaseogram(phaseogr, phases, times)
        plt.savefig("phaseogram_weights.png")
        plt.close(fig)

    def test_phaseogram_mjdref(self):
        phaseogr, phases, times, additional_info = phaseogram(
            self.event_times,
            self.pulse_frequency,
            mjdref=57000,
            out_filename="phaseogram_mjdref.png",
        )
        assert np.all(times >= 57000)
        assert np.all((phases >= 0) & (phases <= 2))
        plt.close(plt.gcf())

    def test_phaseogram_mjdref_default_pepoch_fdot(self):
        """Ensure mjdref only changes the time axis units when pepoch is None."""
        ph_sec, phases_sec, _, _ = phaseogram(
            self.event_times,
            self.pulse_frequency,
            fdot=1e-4,
            plot=False,
        )
        ph_mjd, phases_mjd, times_mjd, _ = phaseogram(
            self.event_times,
            self.pulse_frequency,
            fdot=1e-4,
            mjdref=57000,
            plot=False,
        )
        assert np.all(times_mjd >= 57000)
        assert np.allclose(phases_mjd, phases_sec)
        assert np.allclose(ph_mjd.sum(axis=1), ph_sec.sum(axis=1))

    def test_phaseogram_mjdref_pepoch(self):
        phaseogr, phases, times, additional_info = phaseogram(
            self.event_times,
            self.pulse_frequency,
            mjdref=57000,
            out_filename="phaseogram_mjdref.png",
            pepoch=57000,
        )
        assert np.all(times >= 57000)
        assert np.all((phases >= 0) & (phases <= 2))

    def test_plot_phaseogram_fromfunc(self):
        fig = plt.figure("Phaseogram from func")
        ax = plt.subplot()
        phaseogr, phases, times, additional_info = phaseogram(
            self.event_times,
            self.pulse_frequency,
            mjdref=57000,
            pepoch=57000,
            phaseogram_ax=ax,
            plot=True,
        )
        plt.savefig("phaseogram_fromfunc.png")
        plt.close(fig)

    def test_plot_phaseogram_direct(self):
        phaseogr, phases, times, additional_info = phaseogram(
            self.event_times, self.pulse_frequency
        )
        plot_phaseogram(phaseogr, phases, times)
        plt.savefig("phaseogram_direct.png")
        plt.close(plt.gcf())

    def test_search_wrong_key_fails(self):
        with pytest.raises(
            TypeError, match=r"fold_events\(\) got an unexpected keyword argument 'fdot'"
        ):
            phase, prof, _ = fold_events(self.event_times, self.pulse_frequency, fdot=12, fddot=34)

    def test_plot_profile(self):
        phase, prof, _ = fold_events(self.event_times, self.pulse_frequency)
        ax = plot_profile(phase, prof)
        plt.savefig("profile_direct.png")
        plt.close(plt.gcf())

    def test_plot_profile_existing_ax(self):
        fig = plt.figure("Pulse profile")
        ax = plt.subplot()
        phase, prof, _ = fold_events(self.event_times, self.pulse_frequency)
        ax = plot_profile(phase, prof, ax=ax)
        plt.savefig("profile_existing_ax.png")
        plt.close(fig)

    def test_plot_profile_errorbars(self):
        fig = plt.figure("Pulse profile")
        ax = plt.subplot()
        phase, prof, err = fold_events(self.event_times, self.pulse_frequency)

        ax = plot_profile(phase, prof, err=err, ax=ax)
        plt.savefig("profile_errorbars.png")
        plt.close(fig)

    def test_profile_fast(self):
        test_phase = np.arange(0, 1, 1 / 16)
        prof = _profile_fast(test_phase, nbin=16)
        assert np.allclose(prof, np.ones(16))

    @pytest.mark.parametrize("segment_size", [np.inf, 5])
    def test_folding_search_uses_all_data(self, segment_size):
        times = np.arange(11.0)
        n_used = []

        def stat_func(t, f, fd=0, **kwargs):
            n_used.append(len(t))
            return 0

        _folding_search(stat_func, times, [1.0], segment_size=segment_size, use_times=True)
        assert np.sum(n_used) == times.size

    def test_epoch_folding_search(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        freq, stat = epoch_folding_search(self.event_times, frequencies, nbin=43)

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        maxstatbin = freq[np.argmax(stat)]
        assert np.allclose(maxstatbin, frequencies[minbin], atol=0.1 / self.tseg)

    def test_phase_dispersion_search(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        freq, stat = phase_dispersion_search(self.lc.time, self.lc.counts, frequencies, nbin=43)

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        minstatbin = freq[np.argmin(stat)]
        assert np.allclose(minstatbin, frequencies[minbin], atol=0.1 / self.tseg)

    def test_epoch_folding_search_fdot(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        fdots = [-0.1, 0, 0.1]
        freq, fdot, stat = epoch_folding_search(self.event_times, frequencies, nbin=43, fdots=fdots)

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        maxstatbin = freq.flatten()[np.argmax(stat)]
        assert np.allclose(maxstatbin, frequencies[minbin], atol=0.1 / self.tseg)
        maxfdot = fdot.flatten()[np.argmax(stat)]
        assert np.allclose(maxfdot, 0.0, atol=0.1 / self.tseg)

    def test_phase_dispersion_search_fdot(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        fdots = [-0.1, 0, 0.1]
        freq, fdot, stat = phase_dispersion_search(
            self.lc.time, self.lc.counts, frequencies, nbin=43, fdots=fdots
        )

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        minstatbin = freq.flatten()[np.argmin(stat)]
        assert np.allclose(minstatbin, frequencies[minbin], atol=0.1 / self.tseg)
        minfdot = fdot.flatten()[np.argmin(stat)]
        assert np.allclose(minfdot, 0.0, atol=0.1 / self.tseg)

    def test_epoch_folding_search_fdot_longdouble(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg, dtype=np.longdouble)
        fdots = np.array([-0.1, 0, 0.1], dtype=np.longdouble)
        freq, fdot, stat = epoch_folding_search(
            self.event_times.astype(np.longdouble), frequencies, nbin=43, fdots=fdots
        )

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        maxstatbin = freq.flatten()[np.argmax(stat)]
        assert np.allclose(maxstatbin, frequencies[minbin], atol=0.1 / self.tseg)
        maxfdot = fdot.flatten()[np.argmax(stat)]
        assert np.allclose(maxfdot, 0.0, atol=0.1 / self.tseg)

    def test_epoch_folding_search_expocorr_fails(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        with pytest.raises(ValueError) as excinfo:
            freq, stat = epoch_folding_search(self.event_times, frequencies, nbin=23, expocorr=True)
        assert "To calculate exposure correction" in str(excinfo.value)

    def test_epoch_folding_search_expocorr(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        with pytest.warns(UserWarning):
            freq, stat = epoch_folding_search(
                self.event_times, frequencies, nbin=42, expocorr=True, gti=self.gti
            )

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        maxstatbin = freq[np.argmax(stat)]
        assert np.allclose(maxstatbin, frequencies[minbin], atol=0.1 / self.tseg)

    def test_epoch_folding_search_expocorr_fdot(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        fdots = [-0.1, 0, 0.1]
        with pytest.warns(UserWarning):
            freq, fdot, stat = epoch_folding_search(
                self.event_times, frequencies, nbin=42, expocorr=True, gti=self.gti, fdots=fdots
            )

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        maxstatbin = freq.flatten()[np.argmax(stat)]

        assert np.allclose(maxstatbin, frequencies[minbin], atol=0.1 / self.tseg)
        maxfdot = fdot.flatten()[np.argmax(stat)]
        assert np.allclose(maxfdot, 0.0, atol=0.1 / self.tseg)

    def test_epoch_folding_search_weights(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        freq, stat = epoch_folding_search(self.times, frequencies, nbin=16, weights=self.counts)

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        maxstatbin = freq[np.argmax(stat)]
        assert np.allclose(maxstatbin, frequencies[minbin], atol=0.1 / self.tseg)

    def test_epoch_folding_search_weights_fdot(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        fdots = [-0.1, 0, 0.1]
        freq, fdot, stat = epoch_folding_search(
            self.times, frequencies, nbin=16, weights=self.counts, fdots=fdots
        )

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        maxstatbin = freq.flatten()[np.argmax(stat)]
        assert np.allclose(maxstatbin, frequencies[minbin], atol=0.1 / self.tseg)
        maxfdot = fdot.flatten()[np.argmax(stat)]
        assert np.allclose(maxfdot, 0.0, atol=0.1 / self.tseg)

    def test_z_n_search(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        freq, stat = z_n_search(self.event_times, frequencies, nbin=25, nharm=2)

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        maxstatbin = freq[np.argmax(stat)]
        assert np.allclose(maxstatbin, frequencies[minbin], atol=0.1 / self.tseg)

    def test_z_n_search_fdot(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        fdots = [-0.1, 0, 0.1]
        freq, fdot, stat = z_n_search(self.event_times, frequencies, nbin=25, nharm=2, fdots=fdots)

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        maxstatbin = freq.flatten()[np.argmax(stat)]
        assert np.allclose(maxstatbin, frequencies[minbin], atol=0.1 / self.tseg)
        maxfdot = fdot.flatten()[np.argmax(stat)]
        assert np.allclose(maxfdot, 0.0, atol=0.1 / self.tseg)

    def test_z_n_search_fdot_longdouble(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg, dtype=np.longdouble)
        fdots = np.array([-0.1, 0, 0.1], dtype=np.longdouble)
        freq, fdot, stat = z_n_search(
            self.event_times.astype(np.longdouble), frequencies, nbin=25, nharm=2, fdots=fdots
        )

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        maxstatbin = freq.flatten()[np.argmax(stat)]
        assert np.allclose(maxstatbin, frequencies[minbin], atol=0.1 / self.tseg)
        maxfdot = fdot.flatten()[np.argmax(stat)]
        assert np.allclose(maxfdot, 0.0, atol=0.1 / self.tseg)

    def test_z_n_search_expocorr(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        with pytest.warns(UserWarning):
            freq, stat = z_n_search(
                self.event_times, frequencies, nbin=64, nharm=2, expocorr=True, gti=self.gti
            )

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        maxstatbin = freq[np.argmax(stat)]
        assert np.allclose(maxstatbin, frequencies[minbin], atol=0.1 / self.tseg)

    def test_z_n_search_expocorr_fdot(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        fdots = [-0.1, 0, 0.1]
        with pytest.warns(UserWarning):
            freq, fdot, stat = z_n_search(
                self.event_times,
                frequencies,
                nbin=64,
                nharm=2,
                expocorr=True,
                gti=self.gti,
                fdots=fdots,
            )

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        maxstatbin = freq.flatten()[np.argmax(stat)]
        assert np.allclose(maxstatbin, frequencies[minbin], atol=0.1 / self.tseg)
        maxfdot = fdot.flatten()[np.argmax(stat)]
        assert np.allclose(maxfdot, 0.0, atol=0.1 / self.tseg)

    @pytest.mark.parametrize("search", [epoch_folding_search, z_n_search])
    def test_search_expocorr_time_offset(self, search):
        """Exposure-corrected searches give the same result if the event times and the
        GTIs are shifted by the same amount, as happens with mission times."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        offset = 1000.0
        message = "For exposure != 1, the uncertainty might be incorrect"
        with pytest.warns(StingrayWarning, match=message):
            _, stat = search(self.event_times, frequencies, nbin=16, expocorr=True, gti=self.gti)
        with pytest.warns(StingrayWarning, match=message):
            _, stat_offset = search(
                self.event_times + offset,
                frequencies,
                nbin=16,
                expocorr=True,
                gti=np.asanyarray(self.gti) + offset,
            )
        assert np.all(np.isfinite(stat_offset))
        assert np.allclose(stat_offset, stat)

    @pytest.mark.parametrize("search", [epoch_folding_search, z_n_search])
    def test_search_expocorr_segments(self, search):
        """In exposure-corrected searches split into segments, each segment uses only the
        GTIs inside it, so a constant source gives no signal in any segment."""
        gti = np.array([[0, 1000.0], [1300, 2000.0], [2500, 4400.0]])
        # One event per second: the same number of events in every phase bin and period
        times = np.concatenate([np.arange(start, stop) + 0.5 for start, stop in gti])
        with pytest.warns(StingrayWarning):
            _, stat = search(times, [0.0025], nbin=8, expocorr=True, gti=gti, segment_size=1200)
        assert stat[0] < 0.1

    @pytest.mark.parametrize("search", [epoch_folding_search, z_n_search])
    def test_search_expocorr_segment_without_gtis(self, search):
        """Exposure-corrected searches skip the segments that contain events but no GTIs."""
        rng = np.random.default_rng(1209)
        times = np.sort(np.concatenate([rng.uniform(0, 1000, 500), rng.uniform(1300, 2300, 500)]))
        gti = [[0, 1000.0]]
        with pytest.warns(StingrayWarning):
            _, stat = search(times, [0.0125], nbin=8, expocorr=True, gti=gti, segment_size=1200)
            _, stat_first = search(times[times < 1000], [0.0125], nbin=8, expocorr=True, gti=gti)
        assert np.allclose(stat, stat_first)

    def test_phase_dispersion_search_segment_without_gtis(self):
        """Without exposure correction, a segment with data but no GTIs does not make the
        search fail, and the GTIs do not change the result."""
        times = np.arange(0, 2300, 1.0)
        flux = 10 + np.sin(2 * np.pi * 0.0125 * times)
        kwargs = dict(nbin=8, segment_size=1200)
        _, stat = phase_dispersion_search(times, flux, [0.0125], gti=[[0, 1000.0]], **kwargs)
        _, stat_no_gti = phase_dispersion_search(times, flux, [0.0125], **kwargs)
        assert np.allclose(stat, stat_no_gti)

    def test_z_n_search_expocorr_fails(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        with pytest.raises(ValueError) as excinfo:
            freq, stat = z_n_search(self.event_times, frequencies, nharm=1, nbin=35, expocorr=True)
        assert "To calculate exposure correction" in str(excinfo.value)

    def test_z_n_search_weights(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        freq, stat = z_n_search(self.times, frequencies, nbin=44, nharm=1, weights=self.counts)

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        maxstatbin = freq[np.argmax(stat)]
        assert np.allclose(maxstatbin, frequencies[minbin], atol=0.1 / self.tseg)

    def test_z_n_search_weights_fdot(self):
        """Test pulse phase calculation, frequency only."""
        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        fdots = [-0.1, 0, 0.1]
        freq, fdot, stat = z_n_search(
            self.times, frequencies, nbin=44, nharm=1, weights=self.counts, fdots=fdots
        )

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        maxstatbin = freq.flatten()[np.argmax(stat)]
        assert np.allclose(maxstatbin, frequencies[minbin], atol=0.1 / self.tseg)
        maxfdot = fdot.flatten()[np.argmax(stat)]
        assert np.allclose(maxfdot, 0.0, atol=0.1 / self.tseg)

    def test_z_n_search_photon_probability_weights(self):
        """Test Kerr (2011) photon probability weights in z_n_search."""
        from stingray.pulse import z_n

        rng = np.random.default_rng(12345)
        nback = len(self.event_times) * 2
        bg_times = rng.uniform(self.tstart, self.tend, nback)
        all_times = np.concatenate([self.event_times, bg_times])
        all_weights = np.concatenate([np.full(len(self.event_times), 0.9), np.full(nback, 0.05)])
        order = np.argsort(all_times)
        all_times = all_times[order]
        all_weights = all_weights[order]

        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        freq, stat_w = z_n_search(
            all_times,
            frequencies,
            nbin=128,
            nharm=2,
            weights=all_weights,
            variances=all_weights**2,
        )
        _, stat_unw = z_n_search(all_times, frequencies, nbin=128, nharm=2)

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        assert np.isclose(freq[np.argmax(stat_w)], frequencies[minbin], atol=0.1 / self.tseg)
        assert np.max(stat_w) > np.max(stat_unw)

        # At the pulse frequency, the binned weighted search matches the unbinned weighted Z^2_n
        phases = ((all_times - all_times[0]) * self.pulse_frequency) % 1
        _, stat_at_pulse = z_n_search(
            all_times,
            [self.pulse_frequency],
            nbin=256,
            nharm=2,
            weights=all_weights,
            variances=all_weights**2,
        )
        z_exact = z_n(phases, n=2, datatype="events", weights=all_weights)
        assert np.isclose(stat_at_pulse[0], z_exact, rtol=0.02)

    def test_z_n_search_expocorr_variances(self):
        """With expocorr=True, variances=weights matches default and stays chi^2-calibrated."""
        import warnings

        rng = np.random.default_rng(0)
        gti = np.array([[0.0, 3.3], [4.1, 7.6], [8.0, 10.0]])
        t = np.sort(rng.uniform(0, 10, 5000))
        t = t[((t > 0) & (t < 3.3)) | ((t > 4.1) & (t < 7.6)) | ((t > 8) & (t < 10))]
        w = np.ones(t.size)
        kw = dict(nbin=16, nharm=2, expocorr=True, gti=gti, weights=w)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            _, z_default = z_n_search(t, [0.21], **kw)
            _, z_var = z_n_search(t, [0.21], variances=w, **kw)
        np.testing.assert_allclose(z_var, z_default)

        # Verify null distribution under expocorr=True has mean ~ 2 * nharm = 4
        rng_mc = np.random.default_rng(42)
        zs = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            for _ in range(300):
                ts = np.sort(rng_mc.uniform(0, 10, 2000))
                ts = ts[
                    ((ts > 0) & (ts < 3.3)) | ((ts > 4.1) & (ts < 7.6)) | ((ts > 8) & (ts < 10))
                ]
                ws = rng_mc.uniform(0, 1, ts.size)
                _, z_mc = z_n_search(
                    ts,
                    [0.21],
                    nbin=16,
                    nharm=2,
                    expocorr=True,
                    gti=gti,
                    weights=ws,
                    variances=ws**2,
                )
                zs.append(z_mc[0])
        assert np.isclose(np.mean(zs), 4.0, rtol=0.15)

    @pytest.mark.parametrize("variances", [None, "squared weights", 2.0])
    @pytest.mark.parametrize("nbin", [16, 43])
    @pytest.mark.parametrize("statistic", ["ef", "z_n"])
    def test_weighted_search_equals_folding_each_trial(self, statistic, nbin, variances):
        """Weighted searches give the same statistics as folding the data with ``fold_events``
        at each trial, also when many times fall exactly on the edges of the phase bins."""
        times = np.arange(0, 128, 0.125)
        frequencies = np.arange(1, 20) / 64
        fdots = [0, 1e-4]
        weights = np.random.default_rng(76).uniform(0, 1, times.size)
        if variances == "squared weights":
            variances = weights**2

        search = epoch_folding_search if statistic == "ef" else z_n_search
        fgrid, fdgrid, stats = search(
            times, frequencies, nbin=nbin, fdots=fdots, weights=weights, variances=variances
        )

        for f, fdot, stat in zip(fgrid.flatten(), fdgrid.flatten(), stats.flatten()):
            _, profile, err = fold_events(
                times, f, fdot, nbin=nbin, weights=weights, variances=variances
            )
            if statistic == "ef":
                expected = ef_profile_stat(profile, err=np.sqrt(np.mean(err**2)))
            else:
                expected = z_n(profile, n=4, datatype="binned", total_variance=np.sum(err**2))
            assert np.isclose(stat, expected)

    @pytest.mark.parametrize("search", [epoch_folding_search, z_n_search])
    def test_weighted_search_segments(self, search):
        """With segments, each photon keeps its own weight: the result is the average of the
        searches done on each segment."""
        rng = np.random.default_rng(77)
        times = np.concatenate([[0], np.sort(rng.uniform(0, 20, 500)), [20]])
        weights = rng.uniform(0, 1, times.size)
        frequencies = [0.9, 1.0, 1.1]

        _, stat = search(
            times, frequencies, nbin=16, segment_size=10, weights=weights, variances=weights**2
        )
        expected = np.zeros(len(frequencies))
        for good in (times < 10, times >= 10):
            t, w = times[good], weights[good]
            for i, f in enumerate(frequencies):
                _, profile, err = fold_events(t, f, nbin=16, weights=w, variances=w**2)
                if search is epoch_folding_search:
                    expected[i] += ef_profile_stat(profile, err=np.sqrt(np.mean(err**2))) / 2
                else:
                    z2 = z_n(profile, n=4, datatype="binned", total_variance=np.sum(err**2))
                    expected[i] += z2 / 2
        assert np.allclose(stat, expected)

    @pytest.mark.parametrize("search", [epoch_folding_search, z_n_search])
    def test_weighted_search_input(self, search):
        """Weights and variances can be lists, and must have one element per photon."""
        times = np.arange(0, 32, 0.25)
        weights = np.random.default_rng(78).uniform(0, 1, times.size)
        _, expected = search(times, [0.3], weights=weights, variances=weights**2)
        _, stat = search(times, [0.3], weights=list(weights), variances=list(weights**2))
        assert np.allclose(stat, expected)
        with pytest.raises(ValueError, match="weights"):
            search(times, [0.3], weights=weights[:-1])
        with pytest.raises(ValueError, match="variances"):
            search(times, [0.3], weights=weights, variances=weights[:-1])

    @pytest.mark.parametrize("search", [epoch_folding_search, z_n_search])
    def test_weighted_search_special_weights(self, search):
        """If all weights and variances are 1, the result is the same as without weights. If they
        are all 0, there is no signal and the statistic is 0, not NaN."""
        frequencies = [9.8, self.pulse_frequency]
        _, expected = search(self.event_times, frequencies, nbin=16)
        _, stat = search(self.event_times, frequencies, nbin=16, weights=1, variances=1)
        assert np.allclose(stat, expected)
        zeros = np.zeros(len(self.event_times))
        _, stat = search(self.event_times, frequencies, nbin=16, weights=zeros, variances=zeros)
        assert np.array_equal(stat, [0, 0])

    def test_epoch_folding_search_photon_probability_weights(self):
        """Epoch folding with photon probability weights and variances=w**2 boosts detection."""
        rng = np.random.default_rng(12345)
        nback = len(self.event_times) * 2
        bg_times = rng.uniform(self.tstart, self.tend, nback)
        all_times = np.concatenate([self.event_times, bg_times])
        all_weights = np.concatenate([np.full(len(self.event_times), 0.9), np.full(nback, 0.05)])
        order = np.argsort(all_times)
        all_times = all_times[order]
        all_weights = all_weights[order]

        frequencies = np.arange(9.8, 9.99, 0.1 / self.tseg)
        freq, stat_w = epoch_folding_search(
            all_times, frequencies, nbin=16, weights=all_weights, variances=all_weights**2
        )
        _, stat_unw = epoch_folding_search(all_times, frequencies, nbin=16)

        minbin = np.argmin(np.abs(frequencies - self.pulse_frequency))
        assert np.isclose(freq[np.argmax(stat_w)], frequencies[minbin], atol=0.1 / self.tseg)
        assert np.max(stat_w) > np.max(stat_unw)

        # Plain Poisson weights with variances=weights match the default Poisson path
        _, stat_def = epoch_folding_search(self.times, frequencies, nbin=16, weights=self.counts)
        _, stat_var = epoch_folding_search(
            self.times, frequencies, nbin=16, weights=self.counts, variances=self.counts
        )
        np.testing.assert_allclose(stat_var, stat_def)

    def test_epoch_folding_search_expocorr_variances(self):
        """With expocorr=True, epoch_folding_search with variances=weights matches default."""
        import warnings

        rng = np.random.default_rng(0)
        gti = np.array([[0.0, 3.3], [4.1, 7.6], [8.0, 10.0]])
        t = np.sort(rng.uniform(0, 10, 5000))
        t = t[((t > 0) & (t < 3.3)) | ((t > 4.1) & (t < 7.6)) | ((t > 8) & (t < 10))]
        w = np.ones(t.size)
        kw = dict(nbin=16, expocorr=True, gti=gti, weights=w)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            _, ef_default = epoch_folding_search(t, [0.21], **kw)
            _, ef_var = epoch_folding_search(t, [0.21], variances=w, **kw)
        np.testing.assert_allclose(ef_var, ef_default)
