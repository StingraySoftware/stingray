from __future__ import division
from stingray.simulator.base import simulate_times, simulate_times_from_count_array
from stingray.lightcurve import Lightcurve
import numpy as np
import pytest


class TestSimulator(object):
    @classmethod
    def setup_class(self):
        self.time = [0.5, 1.5, 2.5, 3.5]
        self.counts_flat = [3000, 3000, 3000, 3000]
        self.gti = [[0, 4]]

    def test_simulate_times(self):
        """Simulate photon arrival times for an event list
        from light curve.
        """
        lc = Lightcurve(self.time, self.counts_flat, gti=self.gti)
        times = simulate_times(lc)
        lc_sim = Lightcurve.make_lightcurve(
            times, gti=lc.gti, dt=lc.dt, tstart=lc.tstart, tseg=lc.tseg
        )
        print((lc - lc_sim).counts)
        assert np.all(np.abs((lc - lc_sim).counts) < 3 * np.sqrt(lc.counts))

    def test_simulate_times_with_spline(self):
        """Simulate photon arrival times, with use_spline option
        enabled.
        """
        lc = Lightcurve(self.time, self.counts_flat, gti=self.gti)
        times = simulate_times(lc, use_spline=True)
        lc_sim = Lightcurve.make_lightcurve(
            times, gti=lc.gti, dt=lc.dt, tstart=lc.tstart, tseg=lc.tseg
        )
        assert np.all((lc - lc_sim).counts < 3 * np.sqrt(lc.counts))

    def test_simulate_times_does_not_change_the_pulse_frequency(self):
        """If the GTI ends inside a bin, the times are not stretched to fit in it. Otherwise, the
        frequency of a pulsation changes by much more than its statistical error."""
        frequency, length, dt = 1 / 0.101, 25.25, 0.01212
        time = np.arange(0, length, dt) + dt / 2
        counts = 100 + 20 * np.cos(2 * np.pi * frequency * time)
        np.random.seed(1)
        times = simulate_times_from_count_array(time, counts, [[0, length]], dt)
        # The error on the frequency is ~0.0005 Hz
        frequencies = frequency + np.arange(-0.006, 0.0061, 0.0005)
        powers = [np.abs(np.sum(np.exp(2j * np.pi * f * times))) for f in frequencies]
        assert np.abs(frequencies[np.argmax(powers)] - frequency) < 0.002

    @pytest.mark.parametrize("use_spline", [False, True])
    @pytest.mark.parametrize("gti", [[[0.5, 7.25]], [[0, 2.5], [3, 8.25]]])
    def test_simulate_times_partial_and_missing_bins(self, gti, use_spline):
        """Photons fall in their own bins, with some bins out of GTIs, partially covered by them,
        or missing. Partial bins have photons in proportion to the time inside GTIs."""
        time = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 6.5, 7.5, 8.5, 9.5])
        counts = 10000 + 1000 * np.arange(time.size)
        np.random.seed(1)
        times = simulate_times_from_count_array(time, counts, gti, 1, use_spline=use_spline)
        expected = np.zeros(10)
        for start, stop in gti:
            exposure = np.minimum(time + 0.5, stop) - np.maximum(time - 0.5, start)
            expected[time.astype(int)] += counts * np.clip(exposure, 0, 1)
        simulated = np.histogram(times, bins=np.arange(11))[0]
        # The spline is not constant inside bins: leave some room for it in partial bins
        error = np.sqrt(expected) + 0.03 * expected * use_spline
        assert np.all(np.abs(simulated - expected) <= 4 * error)
