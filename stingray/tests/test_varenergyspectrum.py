import contextlib
import copy
from multiprocessing import Event
import os
import shutil
import warnings
import numpy as np
from astropy.io import fits
from stingray.events import EventList
from stingray.exceptions import StingrayWarning
from stingray.varenergyspectrum import VarEnergySpectrum
from stingray.varenergyspectrum import ComplexCovarianceSpectrum, CovarianceSpectrum
from stingray.varenergyspectrum import RmsSpectrum, RmsEnergySpectrum, CountSpectrum
from stingray.varenergyspectrum import LagSpectrum, LagEnergySpectrum
from stingray.varenergyspectrum import ExcessVarianceSpectrum
from stingray.lightcurve import Lightcurve

import pytest
from astropy.table import Table

_HAS_XARRAY = _HAS_PANDAS = _HAS_H5PY = True

try:
    import xarray
    from xarray import Dataset
except ImportError:
    _HAS_XARRAY = False

try:
    import pandas
    from pandas import DataFrame
except ImportError:
    _HAS_PANDAS = False

try:
    import h5py
except ImportError:
    _HAS_H5PY = False

_HAS_FLX2XSP = (os.getenv("HEADAS") is not None) and (shutil.which("ftflx2xsp") is not None)

np.random.seed(20150907)
curdir = os.path.abspath(os.path.dirname(__file__))
datadir = os.path.join(curdir, "data")


class DummyVarEnergy(VarEnergySpectrum):
    def _spectrum_function(self):
        return None, None


class TestExcVarEnergySpectrum(object):
    @classmethod
    def setup_class(cls):
        from ..simulator import Simulator

        simulator = Simulator(0.1, 10000, rms=0.2, mean=200)
        test_lc = simulator.simulate(1)
        cls.test_ev1, cls.test_ev2 = EventList(), EventList()
        cls.test_ev1.simulate_times(test_lc)
        cls.test_ev1.energy = np.random.uniform(0.3, 12, len(cls.test_ev1.time))

    def test_allocate(self):
        _ = ExcessVarianceSpectrum(
            self.test_ev1, [0.0, 100], (0.3, 12, 5, "lin"), bin_time=1, segment_size=100
        )

    def test_invalid_norm(self):
        with pytest.raises(ValueError):
            _ = ExcessVarianceSpectrum(
                self.test_ev1,
                [0.0, 100],
                (0.3, 12, 5, "lin"),
                bin_time=1,
                segment_size=100,
                normalization="asdfghjkl",
            )

    @pytest.mark.parametrize("normalization, expected", [("fvar", 0.2), ("none", 1600)])
    def test_values_in_gtis(self, normalization, expected):
        """The excess variance of a light curve with a known variability is stored in the
        spectrum, and the empty bins between good time intervals do not change it."""
        rng = np.random.default_rng(1)
        time = np.r_[0:2000, 3000:5000]
        counts = rng.poisson(200 * (1 + 0.2 * np.sqrt(2) * np.sin(2 * np.pi * time / 20)))
        times = np.sort(np.repeat(time, counts) + rng.uniform(size=counts.sum()))
        events = EventList(
            time=times, energy=np.full(times.size, 5.0), gti=[[0, 2000], [3000, 5000]]
        )
        spec = ExcessVarianceSpectrum(
            events, [0, 0.5], [3, 10], bin_time=1, normalization=normalization
        )
        assert np.isclose(spec.spectrum[0], expected, rtol=0.03)
        assert 0 < spec.spectrum_error[0] < 0.05 * expected


class TestVarEnergySpectrum(object):
    @classmethod
    def setup_class(cls):
        tstart = 0.0
        tend = 100.0
        nphot = 1000
        alltimes = np.random.uniform(tstart, tend, nphot)
        alltimes.sort()
        cls.events = EventList(
            alltimes, energy=np.random.uniform(0.3, 12, nphot), gti=[[tstart, tend]]
        )
        cls.vespec = DummyVarEnergy(
            cls.events, [0.0, 10000], (0.5, 5, 10, "lin"), [0.3, 10], bin_time=0.1
        )
        cls.vespeclog = DummyVarEnergy(cls.events, [0.0, 10000], (0.5, 5, 10, "log"), [0.3, 10])

    def test_no_spectrum_func_raises(self):
        with pytest.raises(TypeError):
            ref_int = VarEnergySpectrum(self.events, [0.0, 10000], (0.5, 5, 10, "log"), [0.3, 10])

    @pytest.mark.parametrize("energy_spec", [2, "a"])
    def test_invalid_energy_spec(self, energy_spec):
        with pytest.raises(
            ValueError,
            match=f"Energy specification must be a tuple or a list .input: {energy_spec}.",
        ):
            DummyVarEnergy(self.events, [0.0, 10000], energy_spec=energy_spec)

    def test_ref_band_none(self):
        events = EventList(
            [0.09, 0.21, 0.23, 0.32, 0.4, 0.54], energy=[0, 0, 0, 0, 1, 1], gti=[[0, 0.65]]
        )
        vespec = DummyVarEnergy(events, [0.0, 10000], (0, 1, 2, "lin"), bin_time=0.1)
        assert np.allclose(vespec.ref_band, np.array([[0, np.inf]]))

    def test_energy_spec_wrong_list_not_tuple(self):
        events = EventList(
            [0.09, 0.21, 0.23, 0.32, 0.4, 0.54], energy=[0, 0, 0, 0, 1, 1], gti=[[0, 0.65]]
        )
        # Test using a list instead of tuple
        # with pytest.raises(ValueError):
        vespec = DummyVarEnergy(events, [0.0, 10000], [0, 1, 2, "lin"], bin_time=0.1)

    def test_energy_spec_wrong_str(self):
        events = EventList(
            [0.09, 0.21, 0.23, 0.32, 0.4, 0.54], energy=[0, 0, 0, 0, 1, 1], gti=[[0, 0.65]]
        )
        # Test using a list instead of tuple
        with pytest.raises(ValueError):
            vespec = DummyVarEnergy(events, [0.0, 10000], (0, 1, 2, "xxx"), bin_time=0.1)

    def test_energy_property(self):
        events = EventList(
            [0.09, 0.21, 0.23, 0.8, 1.4, 1.9], energy=[0, 0, 0, 0, 1, 1], gti=[[0, 0.65]]
        )
        energy_spec = [0, 1, 2]
        vespec = DummyVarEnergy(events, [0.0, 10000], energy_spec, [0.5, 1.1], bin_time=0.1)
        assert np.allclose(vespec.energy, [0.5, 1.5])

    def test_construct_lightcurves(self):
        events = EventList(
            [0.09, 0.21, 0.23, 0.32, 0.4, 0.54], energy=[0, 0, 0, 0, 1, 1], gti=[[0, 0.65]]
        )
        vespec = DummyVarEnergy(events, [0.0, 10000], (0, 1, 2, "lin"), [0.5, 1.1], bin_time=0.1)
        base_lc, ref_lc = vespec._construct_lightcurves([0, 0.5], tstart=0, tstop=0.65)
        np.testing.assert_allclose(base_lc.counts, [1, 0, 2, 1, 0, 0])
        np.testing.assert_allclose(ref_lc.counts, [0, 0, 0, 0, 1, 1])

    def test_construct_lightcurves_no_exclude(self):
        events = EventList(
            [0.09, 0.21, 0.23, 0.32, 0.4, 0.54], energy=[0, 0, 0, 0, 1, 1], gti=[[0, 0.65]]
        )

        vespec = DummyVarEnergy(events, [0.0, 10000], (0, 1, 2, "lin"), [0, 0.5], bin_time=0.1)
        base_lc, ref_lc = vespec._construct_lightcurves(
            [0, 0.5], tstart=0, tstop=0.65, exclude=False
        )
        np.testing.assert_equal(base_lc.counts, ref_lc.counts)

    def test_construct_lightcurves_pi(self):
        events = EventList(
            [0.09, 0.21, 0.23, 0.32, 0.4, 0.54],
            pi=np.asanyarray([0, 0, 0, 0, 1, 1]),
            gti=[[0, 0.65]],
        )
        vespec = DummyVarEnergy(
            events, [0.0, 10000], (0, 1, 2, "lin"), [0.5, 1.1], use_pi=True, bin_time=0.1
        )
        base_lc, ref_lc = vespec._construct_lightcurves([0, 0.5], tstart=0, tstop=0.65)
        np.testing.assert_allclose(base_lc.counts, [1, 0, 2, 1, 0, 0])
        np.testing.assert_allclose(ref_lc.counts, [0, 0, 0, 0, 1, 1])


class TestCountSpectrum(object):
    @classmethod
    def setup_class(cls):
        cls.times = [0.1, 2, 4, 5.5]
        cls.energy = [3, 5, 2, 4]

        cls.events = EventList(time=cls.times, energy=cls.energy, pi=cls.energy, gti=[[0, 6.0]])

    @pytest.mark.parametrize("use_pi", [False, True])
    def test_counts(self, use_pi):
        ctsspec = CountSpectrum(self.events, [1.5, 3.5, 6.5], use_pi=use_pi)
        assert np.allclose(ctsspec.spectrum, 2)

    def test_counts_only_inside_gtis(self):
        """Events outside the GTIs are not counted, as with light curves."""
        rng = np.random.default_rng(1)
        times = np.sort(rng.uniform(0, 100, 1000))
        energy = rng.uniform(1, 10, 1000)
        events = EventList(time=times, energy=energy, gti=[[0, 40], [60, 100]])
        edges = [1, 4, 10]
        good = (times < 40) | (times > 60)
        expected = np.histogram(energy[good], bins=edges)[0]

        spec = CountSpectrum(events, edges)
        assert np.array_equal(spec.spectrum, expected)
        assert np.allclose(spec.spectrum_error, np.sqrt(expected))

        bands = [events.filter_energy_range([e0, e1]) for e0, e1 in zip(edges[:-1], edges[1:])]
        from_lcs = CountSpectrum([band.to_lc(1.0) for band in bands], edges)
        assert np.array_equal(from_lcs.spectrum, expected)

    def test_counts_with_default_gti_and_empty_band(self):
        """The first and last event are counted, and a band can have no events."""
        events = EventList(time=self.times, energy=self.energy)
        spec = CountSpectrum(events, [1.5, 3.5, 6.5, 8])
        assert np.array_equal(spec.spectrum, [2, 2, 0])


@pytest.mark.parametrize("two_detectors", [False, True])
@pytest.mark.parametrize("func", [RmsSpectrum, LagSpectrum, CovarianceSpectrum])
def test_use_pi_gives_same_results_as_energy(func, two_detectors):
    """Spectra in PI channels are the same as in the corresponding energies."""
    rng = np.random.default_rng(1234)

    def simulate_events():
        times = np.sort(rng.uniform(0, 40, 20000))
        times = times[rng.uniform(size=times.size) < 0.5 + 0.4 * np.sin(2 * np.pi * times)]
        pi = rng.integers(30, 200, times.size)
        return EventList(time=times, pi=pi, energy=1.6 + 0.04 * pi, gti=[[0, 40]])

    events = simulate_events()
    kwargs = dict(freq_interval=[0.5, 1.5], bin_time=0.1, segment_size=4)
    if two_detectors:
        kwargs["events2"] = simulate_events()

    pi_edges, pi_ref = np.array([29.5, 79.5, 199.5]), np.array([49.5, 149.5])
    from_pi = func(events, energy_spec=pi_edges, ref_band=pi_ref, use_pi=True, **kwargs)
    from_energy = func(
        events, energy_spec=1.6 + 0.04 * pi_edges, ref_band=1.6 + 0.04 * pi_ref, **kwargs
    )

    assert np.all(np.isfinite(from_energy.spectrum))
    assert np.allclose(from_pi.spectrum, from_energy.spectrum)
    # The error on a lag can be NaN in both, when the two bands are almost perfectly coherent
    assert np.allclose(from_pi.spectrum_error, from_energy.spectrum_error, equal_nan=True)


class TestLightcurveInput:
    """Spectra from one light curve per energy band, instead of event lists."""

    edges = [3, 5, 7, 9]
    kwargs = dict(energy_spec=edges, freq_interval=[0.1, 2], segment_size=16)
    all_classes = [
        CovarianceSpectrum,
        ComplexCovarianceSpectrum,
        LagSpectrum,
        RmsSpectrum,
        ExcessVarianceSpectrum,
        CountSpectrum,
    ]

    @classmethod
    def setup_class(cls):
        rng = np.random.default_rng(20261223)
        gti = [[0, 64], [80, 128]]
        times = np.sort(rng.uniform(0, 128, 60000))
        times = times[rng.uniform(size=times.size) < 0.5 + 0.3 * np.sin(2 * np.pi * times)]
        times = times[(times < 64) | (times >= 80)]
        cls.events, cls.events2 = [
            EventList(t, energy=rng.uniform(3, 9, t.size), gti=gti) for t in (times, times + 0.02)
        ]
        cls.events2.time[cls.events2.time >= 128] = 127.99
        cls.lcs, cls.lcs2 = [
            [cls.lightcurve(ev, *band) for band in zip(cls.edges[:-1], cls.edges[1:])]
            for ev in (cls.events, cls.events2)
        ]

    @staticmethod
    def lightcurve(events, emin, emax):
        good = (events.energy >= emin) & (events.energy < emax)
        return Lightcurve.make_lightcurve(
            events.time[good], 0.125, tstart=0, tseg=128, gti=events.gti
        )

    @staticmethod
    def gaussian(lc, factor=1.0):
        """The same light curve in other units, with Gaussian errors of the size of Poisson's."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return Lightcurve(
                lc.time,
                lc.counts * factor,
                err=np.sqrt(lc.counts) * factor,
                gti=lc.gti,
                dt=lc.dt,
                err_dist="gauss",
            )

    def assert_same(self, func, lcs, events, lc_kwargs={}, ev_kwargs={}):
        kwargs = dict(self.kwargs)
        if func is CountSpectrum:
            kwargs = dict(energy_spec=self.edges)
        else:
            ev_kwargs = dict(bin_time=0.125, **ev_kwargs)
        from_lcs = func(lcs, **kwargs, **lc_kwargs)
        from_events = func(events, **kwargs, **ev_kwargs)
        assert np.all(np.isfinite(from_events.spectrum))
        assert np.allclose(from_lcs.spectrum, from_events.spectrum)
        assert np.allclose(from_lcs.spectrum_error, from_events.spectrum_error, equal_nan=True)

    @pytest.mark.parametrize("func", all_classes)
    def test_same_as_events(self, func):
        """Light curves give the same results as the event list they are made from."""
        self.assert_same(func, self.lcs, self.events)

    @pytest.mark.parametrize("func", [CovarianceSpectrum, LagSpectrum])
    @pytest.mark.parametrize("ref_band", [[3, 7], [[3, 5], [7, 9]]])
    def test_same_as_events_ref_band(self, func, ref_band):
        """The reference band can be made of some of the light curves."""
        ref_band = dict(ref_band=ref_band)
        self.assert_same(func, self.lcs, self.events, ref_band, ref_band)

    @pytest.mark.parametrize("func", [CovarianceSpectrum, LagSpectrum, RmsSpectrum])
    def test_same_as_events_two_detectors(self, func):
        """The light curves of a second detector can be used as reference."""
        events2, lcs2 = dict(events2=self.events2), dict(events2=self.lcs2)
        self.assert_same(func, self.lcs, self.events, lcs2, events2)

    @pytest.mark.parametrize("func", [CovarianceSpectrum, LagSpectrum])
    def test_single_reference_lightcurve(self, func):
        """A single light curve can be the reference for all bands."""
        ref = dict(events2=self.lightcurve(self.events2, 3, 9))
        self.assert_same(func, self.lcs, self.events, ref, dict(events2=self.events2))

    @pytest.mark.parametrize("func", all_classes[:-1])
    def test_gaussian_errors(self, func):
        """The noise of light curves with Gaussian errors comes from their error bars, so that
        fractional spectra and lags do not depend on the units of the flux."""
        kwargs = {} if func in (LagSpectrum, ExcessVarianceSpectrum) else {"norm": "frac"}
        # Few "photons" per segment, but this has no meaning here
        lcs = [self.gaussian(lc, 1e-4) for lc in self.lcs]
        self.assert_same(func, lcs, self.events, kwargs, kwargs)

    def test_input_is_not_saved(self):
        """The input light curves are not mistaken for columns or metadata of the spectrum."""
        spec = CovarianceSpectrum(self.lcs, **self.kwargs)
        assert spec.array_attrs() == ["energy_intervals", "spectrum", "spectrum_error"]
        assert not {"events1", "events2"} & set(spec.meta_attrs())

    def test_count_spectrum_gaussian_errors(self):
        """The errors on the total counts come from the error bars of the light curves."""
        spec = CountSpectrum([self.gaussian(lc, 10) for lc in self.lcs], self.edges)
        expected = np.array([lc.counts.sum() for lc in self.lcs])
        assert np.allclose(spec.spectrum, 10 * expected)
        assert np.allclose(spec.spectrum_error, 10 * np.sqrt(expected))

    @pytest.mark.parametrize(
        "changes, match",
        [
            (dict(energy_spec=[3, 5, 7]), "one light curve per energy"),
            (dict(ref_band=[4, 7]), "edges of the energy"),
            (dict(ref_band=[10, 12]), "No light curves"),
        ],
    )
    def test_invalid_bands(self, changes, match):
        """Energy bands that do not correspond to the light curves are refused."""
        with pytest.raises(ValueError, match=match):
            CovarianceSpectrum(self.lcs, **{**self.kwargs, **changes})

    @pytest.mark.parametrize("func", all_classes)
    def test_unknown_noise_is_assumed_to_be_poisson(self, func):
        """Without error bars, and with ``err_dist="none"``, the results are the same as for
        Poisson light curves, and a warning says so."""
        unknown = [
            Lightcurve(lc.time, lc.counts, gti=lc.gti, dt=lc.dt, err_dist="none", skip_checks=True)
            for lc in self.lcs
        ]
        kwargs = dict(energy_spec=self.edges) if func is CountSpectrum else self.kwargs
        with pytest.warns(StingrayWarning, match="assuming Poisson noise"):
            spec = func(unknown, **kwargs)
        poisson = func(self.lcs, **kwargs)
        assert np.allclose(spec.spectrum, poisson.spectrum)
        assert np.allclose(spec.spectrum_error, poisson.spectrum_error)

    def test_invalid_lightcurves(self):
        """Light curves with different time bins, or mixed with event lists, are refused."""
        shifted = self.lcs[0].shift(0.05)
        with pytest.raises(ValueError, match="same time bins"):
            CovarianceSpectrum([shifted] + self.lcs[1:], **self.kwargs)
        with pytest.raises(TypeError, match="both be event lists or both light curves"):
            CovarianceSpectrum(self.lcs, events2=self.events, **self.kwargs)
        with pytest.raises(TypeError, match="both be event lists or both light curves"):
            CovarianceSpectrum(self.events, events2=self.lcs, **self.kwargs)
        with pytest.raises(ValueError, match="one light curve per energy"):
            RmsSpectrum(self.lcs, events2=self.lcs2[0], **self.kwargs)
        with pytest.warns(UserWarning, match="bin_time is ignored"):
            CovarianceSpectrum(self.lcs, bin_time=0.5, **self.kwargs)


@pytest.mark.parametrize("two_detectors, variability", [(False, 0.3), (True, 0.1)])
def test_rms_errors_match_scatter(two_detectors, variability):
    """The error bars of the rms are the same as its scatter over many simulations, also when the
    signal and the noise are comparable, with one detector or with two."""
    rng = np.random.default_rng(20261218)
    n_sims, n_bins, bin_time = 200, 2048, 1 / 16
    length = n_bins * bin_time

    def simulate_events(rate):
        counts = rng.poisson(rate * bin_time)
        times = np.repeat(np.arange(n_bins), counts) + rng.uniform(size=counts.sum())
        return EventList(
            time=np.sort(times) * bin_time, energy=np.full(times.size, 5.0), gti=[[0, length]]
        )

    rms, rms_err = [], []
    for _ in range(n_sims):
        rate = 100 * np.clip(1 + variability * rng.normal(size=n_bins), 0, None)
        spec = RmsSpectrum(
            simulate_events(rate),
            energy_spec=[3, 10],
            freq_interval=[1, 5],
            bin_time=bin_time,
            segment_size=16,
            events2=simulate_events(rate) if two_detectors else None,
            norm="abs",
        )
        rms.append(spec.spectrum[0])
        rms_err.append(spec.spectrum_error[0])

    assert np.isclose(np.median(rms_err), np.std(rms), rtol=0.15)


@pytest.mark.parametrize("two_detectors", [False, True])
def test_lag_errors_ignore_data_outside_segments(two_detectors):
    """The lags and their errors only depend on the photons in the segments that are analyzed, not
    on those in the last part of the good time interval, too short for another segment."""
    rng = np.random.default_rng(20261223)
    times = np.sort(rng.uniform(0, 60, 12000))
    times = times[rng.uniform(size=times.size) < 0.5 + 0.3 * np.sin(2 * np.pi * times)]
    events = EventList(times, energy=rng.uniform(3, 9, times.size), gti=[[0, 60]])
    in_segments = EventList(times, energy=events.energy, gti=[[0, 32]]).apply_mask(times < 32)

    kwargs = dict(freq_interval=[0.1, 2], energy_spec=[3, 6, 9], bin_time=0.1, segment_size=32)
    spec, expected = [
        LagSpectrum(ev, events2=copy.deepcopy(ev) if two_detectors else None, **kwargs)
        for ev in (events, in_segments)
    ]
    assert np.allclose(spec.spectrum, expected.spectrum)
    assert np.allclose(spec.spectrum_error, expected.spectrum_error)


@pytest.mark.parametrize("ref_band", [None, [3, 4], [[3, 5], [7, 9]]])
def test_shared_photons_do_not_bias_lag_and_covariance(ref_band):
    """The lags and the covariance are correct when some or all photons of the subject bands are
    also in the reference band, and when the reference band is split."""
    rng = np.random.default_rng(20261218)
    n_bins, bin_time, rate, variability, lag_bins = 65536, 1 / 16, 60, 0.35, 2
    freq_interval = [0.5, 2]

    # The same variable signal in three energy bands, the third one with a delay
    signal = rate * np.clip(1 + variability * rng.normal(size=n_bins), 0, None)
    times, energies = [], []
    for emin, shift in [(3, 0), (5, 0), (7, lag_bins)]:
        counts = rng.poisson(np.roll(signal, shift) * bin_time)
        times.append(np.repeat(np.arange(n_bins), counts) + rng.uniform(size=counts.sum()))
        energies.append(rng.uniform(emin, emin + 2, counts.sum()))
    times, energies = np.concatenate(times) * bin_time, np.concatenate(energies)
    order = np.argsort(times)
    events = EventList(time=times[order], energy=energies[order], gti=[[0, n_bins * bin_time]])

    kwargs = dict(
        freq_interval=freq_interval,
        energy_spec=[3, 5, 7, 9],
        ref_band=ref_band,
        bin_time=bin_time,
        segment_size=16,
    )
    lag = LagSpectrum(events, **kwargs).spectrum
    assert np.allclose(lag - lag[0], [0, 0, lag_bins * bin_time], atol=0.02)

    expected_cov = rate * variability * np.sqrt(2 * bin_time * np.diff(freq_interval))
    cov = CovarianceSpectrum(events, norm="abs", **kwargs).spectrum
    assert np.allclose(cov, expected_cov, rtol=0.12)


def _simulate_identical_bands(rng, rates, n_bins=1024, variability=0.25):
    """Counts in 1-s bins from the same variable signal, in energy bands with the given rates."""
    signal = np.clip(1 + variability * rng.normal(size=n_bins), 0, None)
    return [rng.poisson(rate * signal) for rate in rates]


@pytest.mark.parametrize("func", [CovarianceSpectrum, LagSpectrum])
@pytest.mark.parametrize("rate, ref_rate, rtol", [(100, 50, 0.15), (1000, 100, 0.3)])
def test_errors_match_scatter_between_bands(func, rate, ref_rate, rtol):
    """With a separate reference band, the error bars are the same as the scatter between identical
    energy bands. They are never NaN, even if the reference is much fainter than the bands."""
    rng = np.random.default_rng(20261223)
    n_bands, n_bins = 20, 1024
    variances, errors = [], []
    for _ in range(6):
        *lcs, ref = [
            Lightcurve(np.arange(n_bins) + 0.5, counts, gti=[[0, n_bins]], dt=1)
            for counts in _simulate_identical_bands(rng, [rate] * n_bands + [ref_rate], n_bins)
        ]
        spec = func(
            lcs,
            events2=ref,
            energy_spec=np.arange(n_bands + 1),
            freq_interval=[0.02, 0.4],
            segment_size=64,
        )
        variances.append(np.var(spec.spectrum, ddof=1))
        errors.append(spec.spectrum_error)

    assert np.all(np.isfinite(errors))
    assert np.isclose(np.sqrt(np.mean(np.square(errors)) / np.mean(variances)), 1, rtol=rtol)


@pytest.mark.parametrize("func", [CovarianceSpectrum, ComplexCovarianceSpectrum, LagSpectrum])
def test_errors_do_not_jump_outside_reference_band(func):
    """Identical energy bands have similar error bars inside and outside the reference band."""
    rng = np.random.default_rng(20261223)
    counts = np.array(_simulate_identical_bands(rng, [100] * 4))
    bands, bins = [np.repeat(idx.ravel(), counts.ravel()) for idx in np.indices(counts.shape)]
    times = bins + rng.uniform(size=bins.size)
    order = np.argsort(times)
    events = EventList(times[order], energy=bands[order] + 0.5, gti=[[0, 1024]])
    spec = func(
        events,
        ref_band=[0, 2],
        energy_spec=[0, 1, 2, 3, 4],
        freq_interval=[0.02, 0.4],
        segment_size=64,
    )
    assert np.allclose(spec.spectrum_error, spec.spectrum_error[0], rtol=0.15)


@pytest.mark.parametrize("ref_band", [None, [0, 1]])
def test_complex_covariance_errors_on_both_parts(ref_band):
    """The real and the imaginary part of the complex covariance have the same error bar, equal to
    the one of the covariance."""
    rng = np.random.default_rng(20261223)
    lcs = [
        Lightcurve(np.arange(1024) + 0.5, counts, gti=[[0, 1024]], dt=1)
        for counts in _simulate_identical_bands(rng, [100] * 3)
    ]
    kwargs = dict(
        energy_spec=[0, 1, 2, 3],
        ref_band=ref_band,
        freq_interval=[0.02, 0.4],
        segment_size=64,
        norm="abs",
    )
    expected = CovarianceSpectrum(lcs, **kwargs).spectrum_error
    errors = ComplexCovarianceSpectrum(lcs, **kwargs).spectrum_error
    assert np.allclose(errors.real, expected)
    assert np.allclose(errors.imag, expected)


@pytest.mark.slow
class TestRmsAndCovSpectrum(object):
    @classmethod
    def setup_class(cls):
        from ..simulator import Simulator

        cls.bin_time = 0.01

        data = Table.read(os.path.join(datadir, "sample_variable_series.fits"))["data"]
        # No need for huge count rates
        flux = data / 40
        times = np.arange(data.size) * cls.bin_time
        gti = np.asanyarray([[0, data.size * cls.bin_time]])
        test_lc = Lightcurve(
            times,
            flux,
            err=np.zeros_like(flux),
            err_dist="gauss",
            gti=gti,
            dt=cls.bin_time,
            skip_checks=True,
        )

        cls.test_ev1, cls.test_ev2 = EventList(), EventList()
        cls.test_ev1.simulate_times(test_lc)
        cls.test_ev2.simulate_times(test_lc)
        N1 = cls.test_ev1.time.size
        N2 = cls.test_ev2.time.size
        cls.test_ev1.energy = np.random.uniform(0.3, 12, N1)
        cls.test_ev2.energy = np.random.uniform(0.3, 12, N2)

        mask = np.sort(np.random.randint(0, min(N1, N2) - 1, 200000))
        cls.test_ev1_small = cls.test_ev1.apply_mask(mask)
        cls.test_ev2_small = cls.test_ev2.apply_mask(mask)

    def test_create_complexcovariance(self):
        spec = ComplexCovarianceSpectrum(
            self.test_ev1_small,
            freq_interval=[0.00001, 0.1],
            energy_spec=(0.3, 12, 2, "lin"),
            bin_time=self.bin_time / 2,
            segment_size=200,
            norm="abs",
            events2=self.test_ev2_small,
        )
        assert np.all(np.iscomplex(spec.spectrum))

    @pytest.mark.parametrize("cross", [True, False])
    def test_empty_subband_lag(self, cross):
        ev2 = None
        if cross:
            ev2 = self.test_ev2_small

        # Note: energy_spec is a list, so it's actually the edges
        # of the energy bins. So, the covariance spectrum will be
        # calculated in two bands: 0.3-12 keV and 12-15 keV. But
        # the 12-15 keV band is empty (see definition of test_ev1_small)
        spec = LagSpectrum(
            self.test_ev1_small,
            freq_interval=[0.00001, 0.1],
            energy_spec=[0.3, 12, 15],
            ref_band=[[0.3, 12]],
            bin_time=self.bin_time / 2,
            segment_size=200,
            events2=ev2,
        )
        good = ~np.isnan(spec.spectrum)
        assert np.count_nonzero(good) == 1

    @pytest.mark.parametrize("cross", [True, False])
    @pytest.mark.parametrize("kind", ["rms", "cov"])
    def test_empty_subband_cov(self, cross, kind):
        ev2 = None
        if cross:
            ev2 = self.test_ev2_small

        if kind == "rms":
            func = RmsSpectrum
        elif kind == "cov":
            func = ComplexCovarianceSpectrum
        # Note: energy_spec is a list, so it's actually the edges
        # of the energy bins. So, the covariance spectrum will be
        # calculated in two bands: 0.3-12 keV and 12-15 keV. But
        # the 12-15 keV band is empty (see definition of test_ev1_small)
        with pytest.warns(UserWarning, match="Low count rate in the 12-15 subject band"):
            spec = func(
                self.test_ev1_small,
                freq_interval=[0.00001, 0.1],
                energy_spec=[0.3, 12, 15],
                ref_band=[[0.3, 12]],
                bin_time=self.bin_time / 2,
                segment_size=200,
                events2=ev2,
            )
        good = ~np.isnan(spec.spectrum)
        assert np.count_nonzero(good) == 1

    def test_empty_subband_cov_ev2(self):
        ev2 = copy.deepcopy(self.test_ev2_small)
        # We empty out only the second event list above 5 keV
        ev2.filter_energy_range([0.3, 5], inplace=True)

        with pytest.warns(UserWarning, match="Low count rate in the 5-12 subject band"):
            spec = RmsSpectrum(
                self.test_ev1_small,
                freq_interval=[0.00001, 0.1],
                energy_spec=[0.3, 5, 12],
                bin_time=self.bin_time / 2,
                segment_size=200,
                events2=ev2,
            )
        good = ~np.isnan(spec.spectrum)
        assert np.count_nonzero(good) == 1

    @pytest.mark.parametrize("norm", ["frac", "abs"])
    def test_correct_rms_values_vs_cross(self, norm):
        """The rms calculated with independent event lists (from the cospectrum)
        is equivalent to the one calculated with one event list (from the PDS)"""

        rmsspec_cross = RmsEnergySpectrum(
            self.test_ev1,
            freq_interval=[0.00001, 0.1],
            energy_spec=(0.3, 12, 2, "lin"),
            bin_time=self.bin_time / 2,
            segment_size=9999,
            events2=self.test_ev2,
            norm=norm,
        )
        rmsspec_pds = RmsEnergySpectrum(
            self.test_ev1,
            freq_interval=[0.00001, 0.1],
            energy_spec=(0.3, 12, 2, "lin"),
            bin_time=self.bin_time / 2,
            segment_size=9999,
            norm=norm,
        )
        pds = rmsspec_pds.spectrum
        cross = rmsspec_cross.spectrum
        err = rmsspec_pds.spectrum_error
        cerr = rmsspec_cross.spectrum_error
        assert np.allclose(err, cerr, rtol=0.2)
        assert np.allclose(pds, cross, atol=3 * err)

        if norm == "frac":
            assert np.allclose(pds, 0.20, atol=3 * err)

    @pytest.mark.parametrize("norm", ["frac", "abs"])
    def test_correct_cov_values_vs_cross(self, norm):
        """The rms calculated with independent event lists (from the cospectrum)
        is equivalent to the one calculated with one event list (from the PDS)"""
        covar = CovarianceSpectrum(
            self.test_ev1,
            freq_interval=[0.00001, 0.1],
            energy_spec=(0.3, 12, 2, "lin"),
            bin_time=self.bin_time / 2,
            segment_size=100,
            norm=norm,
        )

        covar_cross = CovarianceSpectrum(
            self.test_ev1,
            freq_interval=[0.00001, 0.1],
            energy_spec=(0.3, 12, 2, "lin"),
            bin_time=self.bin_time / 2,
            segment_size=100,
            norm=norm,
            events2=self.test_ev2,
        )

        cov = covar.spectrum
        cross = covar_cross.spectrum
        coverr = covar.spectrum_error
        crosserr = covar_cross.spectrum_error

        assert np.allclose(cov, cross, atol=3 * coverr)

    @pytest.mark.parametrize("cross", [True, False])
    @pytest.mark.parametrize("norm", ["frac", "abs"])
    def test_correct_rms_values_vs_cov(self, cross, norm):
        """The rms calculated with independent event lists (from the cospectrum)
        is equivalent to the one calculated with one event list (from the PDS)"""
        ev2 = None
        if cross:
            ev2 = self.test_ev2
        covar = CovarianceSpectrum(
            self.test_ev1,
            freq_interval=[0.00001, 0.1],
            energy_spec=(0.3, 12, 2, "lin"),
            bin_time=self.bin_time / 2,
            segment_size=100,
            norm=norm,
            events2=ev2,
        )
        rmsspec = RmsSpectrum(
            self.test_ev1,
            freq_interval=[0.00001, 0.1],
            energy_spec=(0.3, 12, 2, "lin"),
            bin_time=self.bin_time / 2,
            segment_size=100,
            norm=norm,
            events2=ev2,
        )

        cov = covar.spectrum
        rms = rmsspec.spectrum
        coverr = covar.spectrum_error
        rmserr = covar.spectrum_error

        assert np.allclose(cov, rms, atol=3 * coverr)

    def test_cov_invalid_evlist_warns(self):
        ev = EventList(time=[], energy=[], gti=self.test_ev1.gti)
        with pytest.warns(UserWarning) as record:
            rms = CovarianceSpectrum(
                ev, [0.0, 100], (0.3, 12, 5, "lin"), bin_time=0.01, segment_size=100
            )
        assert np.all(np.isnan(rms.spectrum))
        assert np.all(np.isnan(rms.spectrum_error))

    def test_rms_invalid_evlist_warns(self):
        ev = EventList(time=[], energy=[], gti=self.test_ev1.gti)
        with pytest.warns(UserWarning) as record:
            rms = RmsEnergySpectrum(
                ev,
                [0.0, 100],
                (0.3, 12, 5, "lin"),
                bin_time=0.01,
                segment_size=100,
                events2=self.test_ev2,
            )
        assert np.all(np.isnan(rms.spectrum))
        assert np.all(np.isnan(rms.spectrum_error))


@pytest.mark.parametrize(
    "func,norm,integrated",
    [
        (CountSpectrum, None, True),
        (RmsSpectrum, "abs", True),
        (CovarianceSpectrum, "abs", True),
        (ComplexCovarianceSpectrum, "abs", True),
        (RmsSpectrum, "frac", False),
        (CovarianceSpectrum, "frac", False),
        (LagSpectrum, None, False),
    ],
)
def test_save_as_xspec_bin_width(func, norm, integrated, tmp_path):
    """Counts and absolute-norm spectra are totals in each bin: they reach XSPEC unchanged.

    Fractional quantities and lags are multiplied by the bin width, that XSPEC divides by in plots.
    Only the former need an instrument response, so only they warn that it is missing.
    """
    kwargs = {} if norm is None else {"norm": norm}
    spec = func(None, energy_spec=[3, 5, 10], **kwargs)
    values, errors = np.array([4.0, 6.0]), np.array([0.4, 0.6])
    spec.spectrum, spec.spectrum_error = values, errors
    if func is ComplexCovarianceSpectrum:
        spec.spectrum, spec.spectrum_error = values * (1 + 1j), errors * (1 + 1j)

    # The text file is written before the conversion, which fails without HEASOFT. For complex
    # spectra, this means that the imaginary part is only written if HEASOFT is available.
    expected_error = contextlib.nullcontext() if _HAS_FLX2XSP else pytest.raises(RuntimeError)
    with warnings.catch_warnings(record=True) as record, expected_error:
        warnings.simplefilter("always")
        spec.save_as_xspec(str(tmp_path / "spec"))
    assert any("flat response" in str(w.message) for w in record) == integrated

    factor = 1 if integrated else np.array([2, 5])
    text_files = list(tmp_path.glob("*.txt"))
    assert len(text_files) > 0
    for text_file in text_files:
        _, _, flux, flux_err = np.loadtxt(text_file, unpack=True)
        assert np.allclose(flux, values * factor)
        assert np.allclose(flux_err, errors * factor)


import abc


class BaseTestIO(abc.ABC):
    @property
    @abc.abstractmethod
    def variant(self):
        pass

    @classmethod
    def setup_class(cls):
        if cls.variant == "rms":
            cls.func = RmsSpectrum
        elif cls.variant == "complcov":
            cls.func = ComplexCovarianceSpectrum
        elif cls.variant == "cov":
            cls.func = CovarianceSpectrum
        elif cls.variant == "lag":
            cls.func = LagSpectrum
        spec = cls.func(energy_spec=[0.3, 12, 15])
        spec.freq_interval = [0.1, 0.2]
        spec.ref_band = [0.3, 12]
        spec.bin_time = 0.01
        spec.segment_size = 100
        spec.cross = cls.variant == "complcov"
        spec.spectrum = np.array([1.0, 2.0])
        spec.spectrum_error = np.array([0.1, 0.2])
        if spec.cross:
            spec.spectrum = spec.spectrum + 1.0j
            spec.spectrum_error = spec.spectrum_error + 0.1j
        spec.energy_intervals = np.array([[0.3, 12], [12, 15]])
        cls.sting_obj = spec

    def full_xspec_tst(self):
        """Check that the files created by save_as_xspec exist and have the correct content.

        This function is executed by two tests below. We write it separately here to avoid
        code duplication. This test checks that the files created by `save_as_xspec` exist,
        that the header keywords are correctly written in the PHA file, and that the warning
        about the files created by the mission pipelines is correctly issued. The test is run
        below by different tests that run both with and without the presence of ftflx2xsp.
        """
        so = copy.deepcopy(self.sting_obj)
        if self.variant == "complcov":
            try:
                with pytest.warns(UserWarning, match="The XSPEC-compatible files created "):
                    so.save_as_xspec("dummy", header_keywords={"RESPFILE": "dummy.rsp"})
                for part in ["real", "imag"]:
                    for ext in ["pha", "rsp", "txt"]:
                        assert os.path.exists(f"dummy_{part}.{ext}")
                    with fits.open(f"dummy_{part}.pha") as hdul:
                        assert "RESPFILE" in hdul[1].header
                        assert hdul[1].header["RESPFILE"] == "dummy.rsp"
            finally:
                for part in ["real", "imag"]:
                    for ext in ["pha", "rsp", "txt"]:
                        if os.path.exists(f"dummy_{part}.{ext}"):
                            os.unlink(f"dummy_{part}.{ext}")
        else:
            try:
                with pytest.warns(UserWarning, match="The XSPEC-compatible files created "):
                    so.save_as_xspec("dummy_pow", header_keywords={"RESPFILE": "dummy.rsp"})
                assert os.path.exists("dummy_pow.pha")
                assert os.path.exists("dummy_pow.rsp")
                assert os.path.exists("dummy_pow.txt")
                with fits.open("dummy_pow.pha") as hdul:
                    assert "RESPFILE" in hdul[1].header
                    assert hdul[1].header["RESPFILE"] == "dummy.rsp"
            finally:
                for ext in [".pha", ".rsp", ".txt"]:
                    if os.path.exists(f"dummy_pow{ext}"):
                        os.unlink(f"dummy_pow{ext}")

    def test_astropy_roundtrip(self):
        so = copy.deepcopy(self.sting_obj)
        ts = so.to_astropy_table()
        new_so = self.func.from_astropy_table(ts)
        assert so == new_so

    @pytest.mark.skipif("not _HAS_XARRAY")
    def test_xarray_roundtrip(self):
        so = copy.deepcopy(self.sting_obj)
        ts = so.to_xarray()
        new_so = self.func.from_xarray(ts)
        assert so == new_so

    @pytest.mark.skipif("not _HAS_PANDAS")
    def test_pandas_roundtrip(self):
        so = copy.deepcopy(self.sting_obj)
        ts = so.to_pandas()
        new_so = self.func.from_pandas(ts)
        assert so == new_so

    def test_astropy_roundtrip_empty(self):
        # Set an attribute to a DummyStingrayObj. It will *not* be saved
        so = self.func()
        ts = so.to_astropy_table()
        new_so = self.func.from_astropy_table(ts)
        assert new_so.energy == []
        assert so == new_so

    @pytest.mark.skipif("not _HAS_XARRAY")
    def test_xarray_roundtrip_empty(self):
        so = self.func()
        ts = so.to_xarray()
        new_so = self.func.from_xarray(ts)
        assert new_so.energy == []
        assert so == new_so

    @pytest.mark.skipif("not _HAS_PANDAS")
    def test_pandas_roundtrip_empty(self):
        so = self.func()
        ts = so.to_pandas()
        new_so = self.func.from_pandas(ts)
        assert new_so.energy == []
        assert so == new_so

    @pytest.mark.skipif("not _HAS_H5PY")
    def test_hdf_roundtrip(self):
        so = copy.deepcopy(self.sting_obj)
        so.write("dummy.hdf5")
        new_so = so.read("dummy.hdf5")
        os.unlink("dummy.hdf5")

        assert so == new_so

    def test_file_roundtrip_fits(self):
        so = copy.deepcopy(self.sting_obj)
        with pytest.warns(
            UserWarning, match=".* output does not serialize the metadata at the moment"
        ):
            so.write("dummy.fits")
        new_so = self.func.read("dummy.fits")
        os.unlink("dummy.fits")
        assert so == new_so

    @pytest.mark.parametrize("fmt", ["ascii", "ascii.ecsv"])
    def test_file_roundtrip(self, fmt):
        so = copy.deepcopy(self.sting_obj)
        with pytest.warns(UserWarning, match=".* output does not serialize the metadata"):
            so.write(f"dummy.{fmt}", fmt=fmt)
        new_so = self.func.read(f"dummy.{fmt}", fmt=fmt)
        os.unlink(f"dummy.{fmt}")

        assert so == new_so

    def test_file_roundtrip_pickle(self):
        fmt = "pickle"
        so = copy.deepcopy(self.sting_obj)
        so.write(f"dummy.{fmt}", fmt=fmt)
        with pytest.warns(UserWarning, match="Only read pickle files"):
            new_so = self.func.read(f"dummy.{fmt}", fmt=fmt)
        os.unlink(f"dummy.{fmt}")

        assert so == new_so

    @pytest.mark.filterwarnings("ignore:Counts and absolute-norm spectra:UserWarning")
    def test_save_as_xspec_without_xspec(self):
        from unittest.mock import patch

        def function(blah, root):
            table = Table(
                {"channel": [1, 2, 3], "rate": [10.0, 20.0, 30.0], "stat_err": [1.0, 2.0, 3.0]}
            )
            table.write(root + ".pha", format="fits", overwrite=True)
            for fnames in [root + ".rsp", root + ".txt"]:
                with open(fnames, "w") as f:
                    f.write("dummy")

        with patch("stingray.io.run_flx2xsp", side_effect=function) as mock_flx2xsp:
            self.full_xspec_tst()

    @pytest.mark.skipif("not _HAS_FLX2XSP", reason="ftflx2xsp is not available")
    @pytest.mark.filterwarnings("ignore:Counts and absolute-norm spectra:UserWarning")
    def test_save_as_xspec_with_xspec(self):
        from unittest.mock import patch

        def function(blah, root):
            table = Table(
                {"channel": [1, 2, 3], "rate": [10.0, 20.0, 30.0], "stat_err": [1.0, 2.0, 3.0]}
            )
            table.write(root + ".pha", format="fits", overwrite=True)
            for fnames in [root + ".rsp", root + ".txt"]:
                with open(fnames, "w") as f:
                    f.write("dummy")

        with patch("stingray.io.run_flx2xsp", side_effect=function) as mock_flx2xsp:
            self.full_xspec_tst()


class TestCovarianceIO(BaseTestIO):
    variant = "cov"


class TestComplexCovarianceIO(BaseTestIO):
    variant = "complcov"


class TestRmsIO(BaseTestIO):
    variant = "rms"


class TestLagIO(BaseTestIO):
    variant = "lag"


@pytest.mark.slow
class TestLagEnergySpectrum(object):
    @classmethod
    def setup_class(cls):
        from ..simulator import Simulator

        dt = 0.01
        cls.time_lag = 5.0
        data = Table.read(os.path.join(datadir, "sample_variable_series.fits"))["data"]
        flux = data
        times = np.arange(data.size) * dt
        maxfreq = 0.15 / cls.time_lag
        roll_amount = int(cls.time_lag // dt)
        good = slice(roll_amount, roll_amount + int(200 // dt))

        # When rolling, a positive delay is introduced
        rolled_flux = np.array(np.roll(flux, roll_amount))
        times, flux, rolled_flux = times[good], flux[good], rolled_flux[good]

        length = times[-1] - times[0]
        kwargs = dict(err=np.zeros_like(flux), err_dist="gauss", dt=dt)
        test_ref = Lightcurve(times, flux, skip_checks=True, **kwargs)
        test_sub = Lightcurve(times, rolled_flux, **kwargs)
        test_ref_ev, test_sub_ev = EventList(), EventList()
        test_ref_ev.simulate_times(test_ref)
        test_sub_ev.simulate_times(test_sub)

        test_sub_ev.energy = np.random.uniform(0.3, 9, len(test_sub_ev.time))
        test_ref_ev.energy = np.random.uniform(9, 12, len(test_ref_ev.time))

        cls.lag = LagEnergySpectrum(
            test_sub_ev,
            freq_interval=[maxfreq / 2, maxfreq],
            energy_spec=(0.3, 9, 1, "lin"),
            ref_band=[9, 12],
            bin_time=dt / 2,
            segment_size=length,
            events2=test_ref_ev,
        )

        # Make single event list
        test_ev = test_sub_ev.join(test_ref_ev)

        cls.lag_same = LagEnergySpectrum(
            test_ev,
            freq_interval=[0, maxfreq],
            energy_spec=(0.3, 9, 1, "lin"),
            ref_band=[9, 12],
            bin_time=dt / 2,
            segment_size=length,
        )

    def test_lagspectrum_values_and_errors(self):
        assert np.all(np.abs(self.lag.spectrum - self.time_lag) < 3 * self.lag.spectrum_error)

    def test_lagspectrum_values_and_errors_same(self):
        assert np.all(np.abs(self.lag_same.spectrum - self.time_lag) < 3 * self.lag.spectrum_error)

    def test_lagspectrum_invalid_warns(self):
        ev = EventList(time=[], energy=[], gti=self.lag.events1.gti)
        with pytest.warns(UserWarning) as record:
            lag = LagSpectrum(
                ev,
                [0.0, 0.5],
                (0.3, 9, 4, "lin"),
                [9, 12],
                bin_time=0.1,
                segment_size=30,
                events2=self.lag.events2,
            )

        assert np.all(np.isnan(lag.spectrum))
        assert np.all(np.isnan(lag.spectrum_error))
        assert np.all(np.isnan(lag.mean_freq))


def _faint_source_lags(signal_freq, amplitude, seed, n_bands=1):
    """Lags of faint light curves with a sinusoidal signal, measured from 0.1 to 3 Hz.

    The signal is delayed by 0.15 cycles with respect to the reference light curve.
    """
    rng = np.random.default_rng(seed)
    times = np.arange(0, 1024, 0.125) + 0.0625

    def lightcurve(rate, delay):
        flux = rate * (1 + amplitude * np.sin(2 * np.pi * signal_freq * (times - delay)))
        return Lightcurve(times, rng.poisson(flux * 0.125), dt=0.125, gti=[[0, 1024]])

    return LagSpectrum(
        [lightcurve(20, 0.15 / signal_freq) for _ in range(n_bands)],
        freq_interval=[0.1, 3],
        energy_spec=np.arange(n_bands + 1),
        segment_size=64,
        events2=lightcurve(20, 0),
    )


@pytest.mark.parametrize("signal_freq", [0.5, 2.5])
def test_lag_of_faint_source_is_not_biased(signal_freq):
    """The noise at the frequencies with no signal does not change the time lag, whether the
    signal is at the low or at the high end of the frequency interval (issue 1187)."""
    lag = _faint_source_lags(signal_freq, amplitude=0.5, seed=1)
    assert np.isclose(lag.spectrum[0], 0.15 / signal_freq, rtol=0.1)


def test_lag_spectrum_mean_freq_gives_phase_lag():
    """The stored mean frequency is that of the signal, not the middle of the frequency interval,
    and converts the time lag to the input phase lag."""
    lag = _faint_source_lags(2.5, amplitude=0.5, seed=1, n_bands=2)
    to_phase = 2 * np.pi * lag.mean_freq
    assert np.allclose(lag.mean_freq, 2.5, rtol=0.1)
    assert np.allclose(
        lag.spectrum * to_phase, 0.15 * 2 * np.pi, rtol=0, atol=3 * lag.spectrum_error * to_phase
    )


def test_lag_errors_are_positive_without_signal():
    """With only noise, the mean frequency stays in the frequency interval, so that no error
    bar is negative."""
    lag = _faint_source_lags(0.5, amplitude=0, seed=1, n_bands=20)
    assert np.all(lag.spectrum_error > 0)


@pytest.mark.parametrize("kind", ["events", "lightcurves"])
def test_covariance_spectrum_accepts_longdouble_bin_time(kind):
    """CovarianceSpectrum gives the double-precision result when bin_time is np.longdouble,
    from event lists and from light curves.

    A longdouble bin time makes the powers longdouble, which reach the bias term code that
    only accepts double precision, and shifts the frequency grid by a rounding error, which
    moves the bins at the band edges (issue 1147). The histogram step falls back to numpy with
    a warning for longdouble times, which is ignored here.
    """
    rng = np.random.default_rng(1)
    times = np.sort(rng.uniform(0, 200, 20000))
    times = times[rng.uniform(0, 2, times.size) < 1 + np.sin(2 * np.pi * times)]
    energy = rng.uniform(3, 10, times.size)
    gti = [[0, 200]]
    kwargs = dict(freq_interval=[0.5, 1.5], energy_spec=(3, 10, 2, "lin"), segment_size=20)

    def spectrum(bin_time):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Cannot calculate the histogram")
            if kind == "events":
                events = EventList(times, gti=gti, energy=energy)
                return CovarianceSpectrum(events, bin_time=bin_time, **kwargs).spectrum
            lcs = []
            for emin, emax in zip([3, 6.5], [6.5, 10]):
                good = (energy >= emin) & (energy < emax)
                lcs.append(
                    Lightcurve.make_lightcurve(times[good], bin_time, tstart=0, tseg=200, gti=gti)
                )
            return CovarianceSpectrum(lcs, **kwargs).spectrum

    ref = spectrum(0.05)
    assert np.all(np.isfinite(ref))
    assert np.allclose(spectrum(np.longdouble(0.05)), ref)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("func", [LagSpectrum, CovarianceSpectrum, ComplexCovarianceSpectrum])
def test_spectrum_without_frequencies_in_interval_is_nan(func):
    """If no frequency falls in the interval, the spectra are NaN, with and without Numba, and
    there is no exception."""
    times = np.arange(0, 256, 0.125) + 0.0625
    lcs = [Lightcurve(times, np.arange(times.size) % n, dt=0.125, gti=[[0, 256]]) for n in (5, 7)]
    spec = func(lcs, freq_interval=[0.101, 0.102], energy_spec=[1, 2, 3], segment_size=32)
    assert np.all(np.isnan(spec.spectrum))


def test_rms_spectrum_segment_not_multiple_of_bin_time():
    """A segment that is not a whole number of time bins (5 s with 0.03 s bins) must not crash
    RmsSpectrum, and the segment must be rounded to the same number of bins as in fourier.py."""
    rng = np.random.default_rng(856)
    times = np.sort(rng.uniform(0, 50, 5000))
    energy = rng.uniform(1, 10, times.size)
    events = EventList(times, gti=[[0, 50]], energy=energy)
    spec = RmsSpectrum(events, energy_spec=[1, 3, 10], segment_size=5, bin_time=0.03)
    # 5 / 0.03 = 166.67 bins: the segment is rounded to 166 bins, i.e. 4.98 s.
    assert np.isclose(spec.segment_size, 166 * 0.03)
    assert np.isclose(spec.delta_nu, 1 / (166 * 0.03))
    assert np.all(np.isfinite(spec.spectrum))
