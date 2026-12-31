import itertools
import warnings
import os

from collections.abc import Iterable
import pytest
import numpy as np
from astropy.table import Table

from stingray.fourier import fft, fftfreq, normalize_abs, normalize_frac, poisson_level
from stingray.fourier import (
    get_flux_iterable_from_segments,
    get_event_iterable_from_segments,
    avg_pds_from_timeseries,
    avg_cs_from_timeseries,
)
from stingray.fourier import normalize_periodograms, estimate_intrinsic_coherence
from stingray.fourier import raw_coherence, intrinsic_coherence
from stingray.fourier import bias_term, error_on_averaged_cross_spectrum, unnormalize_periodograms
from stingray.fourier import impose_symmetry_lsft, lsft_slow, lsft_fast
from stingray.fourier import get_average_ctrate, normalize_leahy_from_variance
from stingray.fourier import integrate_power_in_frequency_range
from stingray.fourier import get_rms_from_rms_norm_periodogram, get_rms_from_unnorm_periodogram
from stingray.fourier import check_powers_for_intrinsic_coherence, extract_pds_slice_around_freq
from stingray.fourier import _ft_iterable_from_events, _ft_iterable_from_fluxes
from stingray.fourier import cross_detector_coherence, _cross_coherence_score_variance
from stingray.fourier import _best_track, _drift_from_peaks

from stingray.utils import check_allclose_and_print, HAS_FINUFFT
from astropy.modeling.models import Lorentz1D

curdir = os.path.abspath(os.path.dirname(__file__))
datadir = os.path.join(curdir, "data")


rng = np.random.RandomState(137259723)


def compare_tables(table1, table2, rtol=0.001, atol_scale=None, discard=[]):

    def _allclose(oe, oc):
        # numpy default is 1e-8
        atol = 1e-8 if atol_scale is None else atol_scale * np.max(np.abs(oe), initial=0)
        return np.allclose(oe, oc, rtol=rtol, atol=atol)

    for key in table1.meta.keys():
        if key in discard:
            continue
        oe, oc = table1.meta[key], table2.meta[key]

        if isinstance(oe, (int, str)):
            assert oe == oc
        elif oe is None:
            assert oc is None
        elif isinstance(oe, Iterable):
            assert _allclose(oe, oc)
        else:
            assert np.isclose(oe, oc, rtol=rtol)
    for col in table1.colnames:
        if col in discard:
            continue
        oe, oc = table1[col], table2[col]
        assert _allclose(oe, oc)


def test_norm():
    mean = var = 100000
    N = 1000000
    dt = 0.2
    meanrate = mean / dt
    lc = rng.poisson(mean, N)
    pds = np.abs(fft(lc)) ** 2
    freq = fftfreq(N, dt)
    good = slice(1, N // 2)

    pdsabs = normalize_abs(pds, dt, lc.size)
    pdsfrac = normalize_frac(pds, dt, lc.size, mean)
    pois_abs = poisson_level(meanrate=meanrate, norm="abs")
    pois_frac = poisson_level(meanrate=meanrate, norm="frac")

    assert np.isclose(pdsabs[good].mean(), pois_abs, rtol=0.01)
    assert np.isclose(pdsfrac[good].mean(), pois_frac, rtol=0.01)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_flux_iterables(dtype):
    times = np.arange(4)
    fluxes = np.ones(4).astype(dtype)
    errors = np.ones(4).astype(dtype) * np.sqrt(2)
    gti = np.asanyarray([[-0.5, 3.5]])
    iter = get_flux_iterable_from_segments(times, gti, 2, n_bin=None, fluxes=fluxes, errors=errors)
    cast_kind = float
    if np.iscomplexobj(fluxes):
        cast_kind = complex
    for it, er in iter:
        assert np.allclose(it, 1, rtol=0.01)
        assert np.allclose(er, np.sqrt(2), rtol=0.01)
        assert isinstance(it[0], cast_kind)
        assert isinstance(er[0], cast_kind)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64, np.longdouble])
def test_event_iterables(dtype):
    times = np.arange(4).astype(dtype)
    gti = np.asanyarray([[-0.5, 3.5]])
    iter = get_event_iterable_from_segments(times, gti, 2)
    n_segments = 0
    for it in iter:
        # Events 0, 1 and 2, 3 fall in the segments starting at -0.5 and 1.5
        assert np.allclose(it, [0.5, 1.5])
        assert isinstance(it[0], float)
        n_segments += 1
    assert n_segments == 2


def test_event_iterables_few_events():
    # Segments with fewer than two events are yielded as None, in the same
    # positions as by get_flux_iterable_from_segments
    times = np.array([0.1, 2.2, 2.7, 4.1, 5.5, 5.6])
    gti = np.asanyarray([[0, 6]])
    events = list(get_event_iterable_from_segments(times, gti, 2))
    fluxes = list(get_flux_iterable_from_segments(times, gti, 2, n_bin=4))
    assert len(events) == len(fluxes) == 3
    assert events[0] is None
    assert fluxes[0] is None
    assert np.allclose(events[1], [0.2, 0.7])
    assert np.allclose(events[2], [0.1, 1.5, 1.6])


def test_event_iterables_no_segment_size():
    # Without a segment size, the full observation is a single segment,
    # starting at the start of the first GTI
    times = np.array([1.0, 2.5, 7.0, 8.5])
    gti = np.asanyarray([[0.5, 3], [6.5, 9]])
    events = list(get_event_iterable_from_segments(times, gti, None))
    assert len(events) == 1
    assert np.allclose(events[0], [0.5, 2.0, 6.5, 8.0])


def test_avg_pds_imperfect_lc_size():
    times = np.arange(100)
    fluxes = np.ones(100).astype(float)
    gti = np.asanyarray([[-0.5, 99.5]])
    segment_size = 5.99
    dt = 1
    res = avg_pds_from_timeseries(times, gti, segment_size, dt, fluxes=fluxes)
    assert res.meta["segment_size"] == 6
    assert res.meta["dt"] == 1


def test_avg_cs_imperfect_lc_size():
    times1 = times2 = np.arange(100)
    fluxes1 = np.ones(100).astype(float)
    fluxes2 = np.ones(100).astype(float)
    gti = np.asanyarray([[-0.5, 99.5]])
    segment_size = 5.99
    dt = 1
    res = avg_cs_from_timeseries(
        times1, times2, gti, segment_size, dt, fluxes1=fluxes1, fluxes2=fluxes2
    )
    assert res.meta["segment_size"] == 6
    assert res.meta["dt"] == 1


class TestCoherence(object):
    @classmethod
    def setup_class(cls):
        data = (
            Table.read(os.path.join(datadir, "sample_variable_series.fits"))["data"][:10000] * 1000
        )
        cls.data1 = rng.poisson(data)
        cls.data2 = rng.poisson(data)
        ft1 = np.fft.fft(cls.data1)
        ft2 = np.fft.fft(cls.data2)
        dt = 0.01
        cls.N = data.size
        mean = np.mean(data)
        meanrate = mean / dt
        freq = np.fft.fftfreq(data.size, dt)
        good = (freq > 0) & (freq < 0.1)
        ft1, ft2 = ft1[good], ft2[good]
        cls.cross = normalize_periodograms(
            ft1.conj() * ft2, dt, cls.N, mean, norm="abs", power_type="all"
        )
        cls.pds1 = normalize_periodograms(
            ft1 * ft1.conj(), dt, cls.N, mean, norm="abs", power_type="real"
        )
        cls.pds2 = normalize_periodograms(
            ft2 * ft2.conj(), dt, cls.N, mean, norm="abs", power_type="real"
        )

        cls.p1noise = poisson_level(meanrate=meanrate, norm="abs")
        cls.p2noise = poisson_level(meanrate=meanrate, norm="abs")

    def test_old_estimate_intrinsic_coherence(self):
        with pytest.warns(DeprecationWarning):
            coh = estimate_intrinsic_coherence(
                self.cross, self.pds1, self.pds2, self.p1noise, self.p2noise, self.N
            )
        assert np.allclose(coh, 1, atol=0.001)

    def test_raw_high_coherence(self):
        coh = raw_coherence(self.cross, self.pds1, self.pds2, self.p1noise, self.p2noise, self.N)
        assert np.allclose(coh, 1, atol=0.001)

    def test_raw_low_coherence(self):
        nbins = 2
        C, P1, P2 = self.cross[:nbins], self.pds1[:nbins], self.pds2[:nbins]
        bsq = bias_term(P1, P2, self.p1noise, self.p2noise, self.N)
        # must be lower than bsq!
        low_coh_cross = rng.normal(bsq**0.5 / 10, bsq**0.5 / 100) + 0.0j
        coh = raw_coherence(low_coh_cross, P1, P2, self.p1noise, self.p2noise, self.N)
        assert np.allclose(coh, 0)
        # Do it with a single number
        coh = raw_coherence(low_coh_cross[0], P1[0], P2[0], self.p1noise, self.p2noise, self.N)
        # Do it with a single complex object
        coh = raw_coherence(
            complex(low_coh_cross[0]), P1[0], P2[0], self.p1noise, self.p2noise, self.N
        )

    def test_intrinsic_neg_pow_warns(self):
        nbins = 2
        C, P1, P2 = np.array([4, 4]), np.array([3, 3]), np.array([1, 1])

        with pytest.warns(
            UserWarning, match="NaN values detected in intrinsic_coherence calculation."
        ):
            coh = intrinsic_coherence(C, P1, P2, 2, 2, 40)
            assert np.all(np.isnan(coh))
        # Do it with a single number

        with pytest.warns(
            UserWarning, match="NaN values detected in intrinsic_coherence calculation."
        ):
            coh = intrinsic_coherence(C[0], P1[0], P2[0], 2, 2, 40)
            assert np.isnan(coh)

    def test_intrinsic_value(self):
        """The bias of |C|^2 is P1 P2 / m and the denominator loses |C|^2 / m: with
        |C|^2 = 36, P = 8, N = 2, m = 2 the coherence is (36 - 32) / (36 - 4 / 2)."""
        C, P1, P2 = np.array([6, 6]), np.array([8, 8]), np.array([8, 8])
        assert np.allclose(intrinsic_coherence(C, P1, P2, 2, 2, 2), 4 / 34)
        coh = intrinsic_coherence(C[0], P1[0], P2[0], 2, 2, 2)
        assert np.shape(coh) == () and np.isclose(coh, 4 / 34)

    def test_intrinsic_coh_all_arrays(self):
        """Noise levels and numbers of averaged segments can be given per frequency."""
        C, P1, P2 = np.array([6, 6]), np.array([8, 8]), np.array([8, 8])
        coh = intrinsic_coherence(C, P1, P2, np.array([2, 2]), np.array([2, 2]), np.array([2, 4]))
        assert np.allclose(coh, [4 / 34, (36 - 16) / (36 - 20 / 4)])

    def test_adjust_bias_is_deprecated(self):
        """The bias is now exact, so the iterative adjustment is ignored, with a warning."""
        C, P1, P2 = np.array([6, 6]), np.array([8, 8]), np.array([8, 8])
        with pytest.warns(DeprecationWarning, match="adjust_bias"):
            coh = intrinsic_coherence(C, P1, P2, 2, 2, 2, adjust_bias=True)
        assert np.allclose(coh, 4 / 34)

    def test_intrinsic_negative_not_clipped(self):
        """A cross spectrum below its bias gives a negative coherence, kept as it is, and
        a finite uncertainty."""
        C, P1, P2 = np.array([3, 3]), np.array([8, 8]), np.array([8, 8])
        coh, unc = intrinsic_coherence(C, P1, P2, 2, 2, 2, return_uncertainty=True)
        assert np.allclose(coh, (9 - 32) / 36)
        assert np.all(np.isfinite(unc))

    def test_intrinsic_invalid_power(self):
        """A power at or below its noise level makes the coherence undefined."""
        C, P1, P2 = np.array([3, 3]), np.array([1, 1]), np.array([8, 8])
        with pytest.warns(UserWarning, match="NaN values detected in intrinsic_coherence"):
            coh, lo, hi = intrinsic_coherence(C, P1, P2, 2, 2, 2, return_interval=True)
        assert np.all(np.isnan(coh)) and np.all(np.isnan(lo)) and np.all(np.isnan(hi))

    def test_interval_contains_estimate(self):
        """The interval contains the estimate, and may extend outside [0, 1] like the
        estimate; return_uncertainty gives its half width."""
        C, P1, P2 = np.array([1, 6, 7.9]), np.array([8, 8, 8]), np.array([8, 8, 8])
        coh, lo, hi = intrinsic_coherence(C, P1, P2, 2, 2, 20, return_interval=True)
        assert np.all((lo <= coh) & (coh <= hi))
        assert lo[0] < 0 and hi[-1] > 1
        _, unc = intrinsic_coherence(C, P1, P2, 2, 2, 20, return_uncertainty=True)
        assert np.allclose(unc, (hi - lo) / 2)

    def test_interval_multidimensional(self):
        """Multi-dimensional input (e.g. a dynamical cross spectrum) gives the same interval,
        element by element, as the flattened input."""
        rng = np.random.default_rng(0)
        P1, P2 = rng.uniform(2, 4, (3, 5)), rng.uniform(2, 4, (3, 5))
        C = rng.uniform(0.5, 1.5, (3, 5)) + 0.3j
        res = intrinsic_coherence(C, P1, P2, 1.0, 1.0, 50, return_interval=True)
        flat = intrinsic_coherence(
            C.ravel(), P1.ravel(), P2.ravel(), 1.0, 1.0, 50, return_interval=True
        )
        for r, f in zip(res, flat):
            assert r.shape == (3, 5)
            assert np.allclose(r, f.reshape(3, 5), equal_nan=True)

    def test_raw_high_bias(self):
        """Test when squared bias higher than squared norm of cross spec"""
        # Values chosen to have a high bias term, larger than |C|^2
        C = np.array([12986.0 + 8694.0j])
        P1 = np.array([476156.0])
        P2 = np.array([482751.0])
        P1noise = 495955
        P2noise = 494967
        coh = raw_coherence(C, P1, P2, P1noise, P2noise, 499, 1)
        coh_sngl = raw_coherence(C[0], P1[0], P2[0], P1noise, P2noise, 499, 1)
        assert np.allclose(coh, 0)
        assert np.isclose(coh_sngl, 0)

    def test_check_powers_for_intrinsic_coherence(self):
        pow1 = np.array([10, 20, 30])
        pow2 = np.array([10, 20, 30])
        pow1_noise = 5
        pow2_noise = 5
        n_ave = np.array([1, 10, 10])
        # Only one power is below the threshold, due to the low number of averaged powers.
        res = check_powers_for_intrinsic_coherence(pow1, pow2, pow1_noise, pow2_noise, n_ave, 3.0)
        assert np.all(res == np.array([True, False, False]))


class TestFourier(object):
    @classmethod
    def setup_class(cls):
        cls.dt = 1
        cls.length = 100
        cls.ctrate = 10000
        cls.N = np.rint(cls.length / cls.dt).astype(int)
        cls.dt = cls.length / cls.N
        cls.times = np.sort(rng.uniform(0, cls.length, int(cls.length * cls.ctrate)))
        cls.gti = np.asanyarray([[0, cls.length]])
        cls.counts, bins = np.histogram(cls.times, bins=np.linspace(0, cls.length, cls.N + 1))
        cls.errs = np.ones_like(cls.counts) * np.sqrt(cls.ctrate)
        cls.bin_times = (bins[:-1] + bins[1:]) / 2
        cls.segment_size = 5.0
        cls.times2 = np.sort(rng.uniform(0, cls.length, int(cls.length * cls.ctrate)))
        cls.counts2, _ = np.histogram(cls.times2, bins=np.linspace(0, cls.length, cls.N + 1))
        cls.errs2 = np.ones_like(cls.counts2) * np.sqrt(cls.ctrate)

    def test_error_on_averaged_cross_spectrum_low_nave(self):
        with pytest.warns(UserWarning) as record:
            error_on_averaged_cross_spectrum(4 + 1.0j, 2, 4, 29, 2, 2)
        assert np.any(["n_ave is below 30." in r.message.args[0] for r in record])

    @pytest.mark.parametrize("n_ave, warns", [([30, 100], False), ([29, 100], True)])
    def test_error_on_averaged_cross_spectrum_nave_array(self, n_ave, warns):
        """The low ``n_ave`` warning appears only if at least one value is below 30."""
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            error_on_averaged_cross_spectrum(
                np.array([4 + 1.0j, 4 + 1.0j]), 2, 4, np.array(n_ave), 2, 2
            )
        assert np.any(["n_ave is below 30." in str(r.message) for r in record]) == warns

    def test_phase_lag_error_is_infinite_without_coherence(self):
        """With zero coherence the phase-lag error is infinite, and no numpy warning is raised."""
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            _, _, dphi, _ = error_on_averaged_cross_spectrum(
                np.array([0.0 + 0.0j]), np.array([4.0]), np.array([4.0]), 1000, 0.0, 0.0
            )
        assert np.isinf(dphi).all()
        assert not [r for r in record if issubclass(r.category, RuntimeWarning)]

    def test_phase_lag_error_is_zero_when_coherence_rounds_above_one(self):
        """Identical signals have coherence 1, so the phase-lag and imaginary errors are 0 even if
        rounding gives 1+e, and no numpy warning is raised."""
        cross, power = np.array([3.0 * (1 + 2.0**-52) + 0j]), np.array([3.0])
        # Check that the input really gives a coherence above one
        assert raw_coherence(cross, power, power, 0.0, 0.0, 1000)[0] > 1
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            _, d_im, dphi, _ = error_on_averaged_cross_spectrum(cross, power, power, 1000, 0.0, 0.0)
        assert np.all(dphi == 0)
        assert np.all(d_im == 0)
        assert not [r for r in record if issubclass(r.category, RuntimeWarning)]

    def test_single_precision_rounding_above_one_gives_zero_error(self):
        """Single-precision inputs with a coherence above one by a few parts in a million are
        rounding, so the phase-lag and imaginary errors are 0, not NaN."""
        cross = np.array([3.0 * (1 + 2e-6) + 0j], dtype=np.complex64)
        power = np.array([3.0], dtype=np.float32)
        assert raw_coherence(cross, power, power, 0.0, 0.0, 1000)[0] > 1
        _, d_im, dphi, _ = error_on_averaged_cross_spectrum(cross, power, power, 1000, 0.0, 0.0)
        assert np.all(dphi == 0)
        assert np.all(d_im == 0)

    def test_phase_lag_error_stays_nan_when_coherence_is_clearly_above_one(self):
        """A coherence well above one, beyond the rounding tolerance, means inconsistent inputs:
        the phase-lag and imaginary errors are kept as NaN, not set to zero."""
        cross, power = np.array([10.0 + 0j]), np.array([4.0])
        # Check that the input really gives a coherence well above one
        assert raw_coherence(cross, power, power, 0.0, 0.0, 1000)[0] > 2
        _, d_im, dphi, _ = error_on_averaged_cross_spectrum(cross, power, power, 1000, 0.0, 0.0)
        assert np.all(np.isnan(dphi))
        assert np.all(np.isnan(d_im))

    def test_coherence_uncertainty_at_zero_coherence_is_floor_without_warning(self):
        """At zero coherence the uncertainty is the floor 1/n_ave, and no numpy warning is raised."""
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            coh, unc = raw_coherence(
                np.array([0.0 + 0.0j]),
                np.array([4.0]),
                np.array([4.0]),
                0.0,
                0.0,
                100,
                return_uncertainty=True,
            )
        assert coh[0] == 0
        assert unc[0] == pytest.approx(0.01)
        assert not [r for r in record if issubclass(r.category, RuntimeWarning)]

    def test_coherence_uncertainty_is_nan_when_coherence_is_undefined(self):
        """With zero power in a band the coherence is 0/0, so the coherence and its uncertainty
        are NaN, not the floor 1/n_ave that would look like a measurement."""
        coh, unc = raw_coherence(
            np.array([0.0 + 0.0j]),
            np.array([0.0]),
            np.array([0.0]),
            0.0,
            0.0,
            100,
            return_uncertainty=True,
        )
        assert np.isnan(coh[0])
        assert np.isnan(unc[0])

    def test_ctrate_events(self):
        assert get_average_ctrate(self.times, self.gti, self.segment_size) == self.ctrate

    def test_ctrate_counts(self):
        assert (
            get_average_ctrate(self.bin_times, self.gti, self.segment_size, self.counts)
            == self.ctrate
        )

    def test_fts_from_segments_invalid(self):
        with pytest.raises(ValueError) as excinfo:
            # N and counts are both None. This should make the function fail immediately
            for _ in get_flux_iterable_from_segments(1, 2, 3, n_bin=None, fluxes=None):
                pass
        assert "At least one between fluxes" in str(excinfo.value)

    def test_fts_from_segments_cts_and_events_are_equal(self):
        N = np.rint(self.segment_size / self.dt).astype(int)
        fts_evts = [
            f
            for f in get_flux_iterable_from_segments(
                self.times, self.gti, self.segment_size, n_bin=N
            )
        ]
        fts_cts = [
            f
            for f in get_flux_iterable_from_segments(
                self.bin_times, self.gti, self.segment_size, fluxes=self.counts
            )
        ]
        for fe, fc in zip(fts_evts, fts_cts):
            assert np.allclose(fe, fc)

    def test_event_iterable_binned_equals_flux_iterable(self):
        # Binning the unbinned segments gives the binned segments
        N = np.rint(self.segment_size / self.dt).astype(int)
        evts = list(get_event_iterable_from_segments(self.times, self.gti, self.segment_size))
        cts = list(
            get_flux_iterable_from_segments(self.times, self.gti, self.segment_size, n_bin=N)
        )
        assert len(evts) == len(cts)
        for ev, ct in zip(evts, cts):
            binned, _ = np.histogram(ev, bins=N, range=[0, self.segment_size])
            assert np.allclose(binned, ct)

    def test_avg_pds_bad_input(self):
        times = np.sort(rng.uniform(0, 1000, 1))
        out_ev = avg_pds_from_timeseries(times, self.gti, self.segment_size, self.dt)
        assert out_ev is None

    @pytest.mark.parametrize("return_subcs", [True, False])
    @pytest.mark.parametrize("return_auxil", [True, False])
    def test_avg_cs_bad_input(self, return_auxil, return_subcs):
        times1 = np.sort(rng.uniform(0, 1000, 1))
        times2 = np.sort(rng.uniform(0, 1000, 1))
        out_ev = avg_cs_from_timeseries(
            times1,
            times2,
            self.gti,
            self.segment_size,
            self.dt,
            return_auxil=return_auxil,
            return_subcs=return_subcs,
        )
        assert out_ev is None

    @pytest.mark.parametrize("norm", ["frac", "abs", "none", "leahy"])
    def test_avg_pds_use_common_mean_similar_stats(self, norm):
        out_comm = avg_pds_from_timeseries(
            self.times,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=True,
            silent=True,
            fluxes=None,
        )
        out = avg_pds_from_timeseries(
            self.times,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=False,
            silent=True,
            fluxes=None,
        )
        assert np.isclose(out_comm["power"].std(), out["power"].std(), rtol=0.1)

    @pytest.mark.parametrize("norm", ["frac", "abs", "none", "leahy"])
    def test_avg_cs_use_common_mean_similar_stats(self, norm):
        out_comm = avg_cs_from_timeseries(
            self.times,
            self.times2,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=True,
            silent=True,
            return_subcs=True,
        )
        out = avg_cs_from_timeseries(
            self.times,
            self.times2,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=False,
            silent=True,
            return_subcs=True,
        )

        assert np.isclose(out_comm["power"].std(), out["power"].std(), rtol=0.1)
        assert np.isclose(out_comm["unnorm_power"].std(), out["unnorm_power"].std(), rtol=0.1)
        # Run the same check on the subcs
        assert np.isclose(out_comm.meta["subcs"].std(), out.meta["subcs"].std(), rtol=0.1)
        assert np.isclose(
            out_comm.meta["unnorm_subcs"].std(), out.meta["unnorm_subcs"].std(), rtol=0.1
        )
        # Now verify that the normalizations are consistent between single power and subcs
        assert np.isclose(
            out_comm["unnorm_power"].std() / out_comm["power"].std(),
            out_comm.meta["unnorm_subcs"].std() / out_comm.meta["subcs"].std(),
        )

    @pytest.mark.parametrize("norm", ["frac", "abs", "none", "leahy"])
    def test_avg_cs_return_auxil_use_common_mean_false(self, norm):
        out_cs = avg_cs_from_timeseries(
            self.times,
            self.times2,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=False,
            silent=True,
            return_auxil=True,
        )
        out_pds1 = avg_pds_from_timeseries(
            self.times,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=False,
            silent=True,
        )
        out_pds2 = avg_pds_from_timeseries(
            self.times2,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=False,
            silent=True,
        )
        assert out_cs.meta["m"] > 1
        assert np.allclose(out_cs["pds1"], out_pds1["power"])
        assert np.allclose(out_cs["pds2"], out_pds2["power"])

    @pytest.mark.parametrize("use_common_mean", [True, False])
    @pytest.mark.parametrize("norm", ["frac", "abs", "none", "leahy"])
    def test_avg_pds_cts_and_events_are_equal(self, norm, use_common_mean):
        out_ev = avg_pds_from_timeseries(
            self.times,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=use_common_mean,
            silent=True,
            fluxes=None,
            return_subcs=True,
        )
        out_ct = avg_pds_from_timeseries(
            self.bin_times,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=use_common_mean,
            silent=True,
            fluxes=self.counts,
            return_subcs=True,
        )
        compare_tables(out_ev, out_ct)

    @pytest.mark.parametrize("use_common_mean", [True, False])
    @pytest.mark.parametrize("norm", ["frac", "abs", "none", "leahy"])
    def test_avg_pds_cts_and_err_and_events_are_equal(self, norm, use_common_mean):
        out_ev = avg_pds_from_timeseries(
            self.times,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=use_common_mean,
            silent=True,
            fluxes=None,
            return_subcs=True,
        )
        out_ct = avg_pds_from_timeseries(
            self.bin_times,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=use_common_mean,
            silent=True,
            fluxes=self.counts,
            errors=self.errs,
            return_subcs=True,
        )
        assert "subcs" in out_ct.meta
        assert "subcs" in out_ev.meta
        # The variance is not _supposed_ to be equal, when we specify errors
        if use_common_mean:
            compare_tables(out_ev, out_ct, rtol=0.01, discard=["variance"])
        else:
            compare_tables(out_ev, out_ct, rtol=0.1, discard=["variance"])

    @pytest.mark.parametrize("use_common_mean", [True, False])
    @pytest.mark.parametrize("norm", ["frac", "abs", "none", "leahy"])
    def test_avg_cs_cts_and_events_are_equal(self, norm, use_common_mean):
        out_ev = avg_cs_from_timeseries(
            self.times,
            self.times2,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=use_common_mean,
            silent=False,
        )
        out_ct = avg_cs_from_timeseries(
            self.bin_times,
            self.bin_times,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=use_common_mean,
            silent=False,
            fluxes1=self.counts,
            fluxes2=self.counts2,
        )
        if use_common_mean:
            compare_tables(out_ev, out_ct, rtol=0.01)
        else:
            compare_tables(out_ev, out_ct, rtol=0.1)

    @pytest.mark.parametrize("use_common_mean", [True, False])
    @pytest.mark.parametrize("norm", ["frac", "abs", "none", "leahy"])
    def test_avg_cs_cts_and_err_and_events_are_equal(self, norm, use_common_mean):
        out_ev = avg_cs_from_timeseries(
            self.times,
            self.times2,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=use_common_mean,
            silent=False,
        )
        out_ct = avg_cs_from_timeseries(
            self.bin_times,
            self.bin_times,
            self.gti,
            self.segment_size,
            self.dt,
            norm=norm,
            use_common_mean=use_common_mean,
            silent=False,
            fluxes1=self.counts,
            fluxes2=self.counts2,
            errors1=self.errs,
            errors2=self.errs2,
        )
        discard = [m for m in out_ev.meta.keys() if "variance" in m]
        if use_common_mean:
            compare_tables(out_ev, out_ct, rtol=0.01, discard=discard)
        else:
            compare_tables(out_ev, out_ct, rtol=0.1, discard=discard)


@pytest.mark.parametrize("binned", [True, False])
def test_avg_pds_and_cs_accept_gti_list(binned):
    """GTIs given as a nested list give the same averaged spectra as a numpy array."""
    # Without segment_size, the GTIs give the length of the single segment
    dt = 0.1
    rng = np.random.default_rng(0)
    times = np.sort(rng.uniform(0, 10, 1000))
    fluxes = None
    if binned:
        times = np.arange(0.5 * dt, 10, dt)
        fluxes = rng.poisson(5, times.size).astype(float)
    gti = [[0.0, 10.0]]
    pds_list = avg_pds_from_timeseries(times, gti, None, dt, fluxes=fluxes, silent=True)
    pds_array = avg_pds_from_timeseries(times, np.array(gti), None, dt, fluxes=fluxes, silent=True)
    assert np.allclose(pds_list["power"], pds_array["power"])
    cs_list = avg_cs_from_timeseries(
        times, times, gti, None, dt, fluxes1=fluxes, fluxes2=fluxes, silent=True
    )
    cs_array = avg_cs_from_timeseries(
        times, times, np.array(gti), None, dt, fluxes1=fluxes, fluxes2=fluxes, silent=True
    )
    assert np.allclose(cs_list["power"], cs_array["power"])


# The absolute scale of acceptable error for each element of the NUFFT result
# against the FFT result
NUFFT_ATOL_SCALE = 1e-6


@pytest.mark.skipif("not HAS_FINUFFT")
class TestAvgPdsNufft(object):
    """Test ``ft_method="nufft"`` through the public ``avg_pds_from_timeseries``.

    These tests cover segmentation, ``n_bin``, the normalizations and the
    metadata, but they compare powers only. For real data
    :math:`|F(-k)|^2 = |F(k)|^2`, so a wrong sign convention in the NUFFT
    (``isign``) leaves every power unchanged and would not be detected here.
    The sign and phase of the amplitudes are checked by ``TestAvgCsNufft`` and
    ``test_ft_iterable_from_events_matches_fluxes`` below, and by the
    ``test_nufft_matches_*`` tests in ``test_utils.py``.
    """

    @classmethod
    def setup_class(cls):
        # A generator of its own, so as not to change the random numbers drawn
        # by the other tests in this module from the shared rng
        cls.rng = np.random.default_rng(20261116)
        cls.dt = 0.01
        cls.gti = np.asanyarray([[0.0, 30.0], [40.0, 62.0]])
        # Events at the bin centres of a grid of step dt inside the GTIs. Binning
        # them involves no rounding, and their NUFFT amplitudes differ from the FFT
        # amplitudes of the binned counts only by a phase, so the powers are equal
        grid = np.concatenate([np.arange(g0, g1, cls.dt) for g0, g1 in cls.gti]) + cls.dt / 2
        cls.grid_times = np.repeat(grid, cls.rng.poisson(3, grid.size))

    @pytest.mark.parametrize("segment_size", [5.0, 4.999, None])
    @pytest.mark.parametrize("use_common_mean", [True, False])
    @pytest.mark.parametrize("norm", ["frac", "abs", "none", "leahy"])
    def test_avg_pds_nufft_and_fft_are_equal(self, norm, use_common_mean, segment_size):
        gti = self.gti
        times = self.grid_times
        if segment_size is None:
            # A single periodogram from the first GTI
            gti = self.gti[:1]
            times = times[times < gti[-1, 1]]

        out_fft = avg_pds_from_timeseries(
            times,
            gti,
            segment_size,
            self.dt,
            norm=norm,
            use_common_mean=use_common_mean,
            silent=True,
            return_subcs=True,
            ft_method="fft",
        )
        out_nufft = avg_pds_from_timeseries(
            times,
            gti,
            segment_size,
            self.dt,
            norm=norm,
            use_common_mean=use_common_mean,
            silent=True,
            return_subcs=True,
            ft_method="nufft",
        )
        compare_tables(
            out_fft, out_nufft, rtol=1e-6, atol_scale=NUFFT_ATOL_SCALE, discard=["ft_method"]
        )

    def test_avg_pds_nufft_drops_events_after_last_bin(self):
        # A generator of its own, so as not to change the draws from self.rng
        rng = np.random.default_rng(20261120)
        # 30.004 s is 3000.4 bins of 0.01 s: n_bin is 3000, and the segment ends at 30 s
        gti = np.asanyarray([[0.0, 30.004]])
        times = np.sort(np.concatenate([rng.uniform(0, 30, 9000), [30.001, 30.002, 30.003]]))

        kw = dict(norm="none", silent=True, ft_method="nufft")
        out = avg_pds_from_timeseries(times, gti, None, self.dt, **kw)
        out_kept = avg_pds_from_timeseries(times[times < 30], gti, None, self.dt, **kw)

        assert out.meta["n"] == 3000
        assert out.meta["nphots"] == out_kept.meta["nphots"] == 9000
        assert np.allclose(out["power"], out_kept["power"])

    def test_avg_pds_nufft_drops_events_outside_gti(self):
        # A generator of its own, so as not to change the draws from self.rng
        rng = np.random.default_rng(1)
        gti = np.asanyarray([[0.0, 100.0]])
        times = np.sort(rng.uniform(-50, 150, 40000))
        inside = times[(times >= 0) & (times < 100)]

        kw = dict(norm="leahy", silent=True)
        out_fft = avg_pds_from_timeseries(times, gti, None, self.dt, ft_method="fft", **kw)
        out = avg_pds_from_timeseries(times, gti, None, self.dt, ft_method="nufft", **kw)
        out_kept = avg_pds_from_timeseries(inside, gti, None, self.dt, ft_method="nufft", **kw)

        assert out.meta["nphots"] == out_fft.meta["nphots"] == inside.size
        assert np.allclose(out["power"], out_kept["power"])

    def test_avg_pds_nufft_poisson_level(self):
        # Poisson events at random times: the Leahy-normalized white noise is 2
        times = np.sort(self.rng.uniform(0, 200, 400000))
        out = avg_pds_from_timeseries(
            times,
            np.asanyarray([[0, 200.0]]),
            1.0,
            0.001,
            norm="leahy",
            silent=True,
            ft_method="nufft",
        )
        err = 2 / np.sqrt(out.meta["m"] * len(out))
        assert np.isclose(out["power"].mean(), 2, atol=5 * err)

    # The two tests below observe a source whose count rate is proportional to
    # 1 + a sin(2 pi f t) with dt = 0.01 s (giving Nyquist frequency 50 Hz).
    # Its fractional rms is a / sqrt(2).
    T = 10.0
    a = 0.5

    def _sinusoid_events(self, f, seed):
        """About 2e5 Poisson events, with a rate proportional to 1 + a sin(2 pi f t)."""
        rng = np.random.default_rng(seed)
        times = rng.uniform(0, self.T, 300000)
        # Keep each event with a probability proportional to the rate at its time
        rate = 1 + self.a * np.sin(2 * np.pi * f * times)
        keep = rng.uniform(0, 1 + self.a, times.size) < rate
        return np.sort(times[keep])

    def _rms2_at(self, times, f, ft_method):
        """Fractional rms squared of the signal in the frequency bin at ``f``."""
        out = avg_pds_from_timeseries(
            times,
            np.asanyarray([[0, self.T]]),
            None,
            self.dt,
            norm="frac",
            silent=True,
            ft_method=ft_method,
        )
        power = out["power"][np.argmin(np.abs(out["freq"] - f))]
        # In the frac normalization, power times the bin width df = 1 / T is the
        # rms squared, on top of the Poisson noise level 2 / mean rate
        noise = poisson_level("frac", meanrate=out.meta["nphots"] / self.T)
        return (power - noise) / self.T

    def test_avg_pds_nufft_recovers_rms(self):
        """Binning averages the signal over each bin of width dt,
        which multiplies the amplitude of a sinusoid at frequency f by sinc(f dt).
        The NUFFT does not bin the events, so it recovers the full rms."""
        f = 40.0  # 0.8 times Nyquist. f T = 400 is an integer: all the signal is in one bin
        times = self._sinusoid_events(f, seed=20261207)
        true_rms = self.a / np.sqrt(2)

        # NUFFT: the full rms
        assert np.isclose(np.sqrt(self._rms2_at(times, f, "nufft")), true_rms, rtol=0.05)
        # FFT: the rms reduced by sinc(f dt) = sinc(0.4) = 0.76 (np.sinc(x) is sin(pi x) / (pi x))
        expected_fft = np.sinc(f * self.dt) * true_rms
        assert np.isclose(np.sqrt(self._rms2_at(times, f, "fft")), expected_fft, rtol=0.05)

    def test_avg_pds_nufft_does_not_alias(self):
        """A sinusoid above the Nyquist frequency is aliased by binning:
        it appears at its mirror below Nyquist, 1 / dt - f.
        The NUFFT does not bin the events, so it computes only the frequencies up to Nyquist,
        where there is no signal."""
        f = 60.0  # 1.2 times Nyquist
        f_alias = 1 / self.dt - f  # 40 Hz
        times = self._sinusoid_events(f, seed=20261207)
        true_rms = self.a / np.sqrt(2)

        # NUFFT: no signal at the alias frequency (within 1% of the signal's rms squared;
        # the Poisson scatter of rms squared is about 2 / n_events = 1e-5)
        assert np.abs(self._rms2_at(times, f_alias, "nufft")) < 0.01 * true_rms**2
        # FFT: the signal appears at the alias frequency, reduced by binning, as in
        # the test above, by sinc(f dt) = sinc(0.6) = 0.50
        expected_fft = np.sinc(f * self.dt) * true_rms
        assert np.isclose(np.sqrt(self._rms2_at(times, f_alias, "fft")), expected_fft, rtol=0.05)

    def test_avg_pds_nufft_light_curve_fails(self):
        bin_times = np.arange(0, 10, self.dt) + self.dt / 2
        with pytest.raises(ValueError, match="only available for event data"):
            avg_pds_from_timeseries(
                bin_times,
                np.asanyarray([[0, 10.0]]),
                1.0,
                self.dt,
                fluxes=np.ones(bin_times.size),
                ft_method="nufft",
            )

    def test_avg_pds_unknown_ft_method_fails(self):
        with pytest.raises(ValueError, match="Unknown ft_method"):
            avg_pds_from_timeseries(self.grid_times, self.gti, 5.0, self.dt, ft_method="nfft")


@pytest.mark.skipif("not HAS_FINUFFT")
class TestAvgCsNufft(object):
    """Test ``ft_method="nufft"`` through the public ``avg_cs_from_timeseries``.

    Unlike the power-spectrum tests in ``TestAvgPdsNufft``, these compare complex
    cross spectra. Both channels have events at bin centres, so the half-bin
    phase offset of the NUFFT amplitudes cancels in ``ft1.conj() * ft2``, and the
    channels share a signal with a lag of a whole number of bins, so the
    imaginary part is large. A wrong sign convention in the NUFFT (``isign``)
    conjugates the NUFFT cross spectrum, flipping its imaginary part, and fails
    the equality tests.

    Both methods share the averaging code, so these tests cannot detect errors
    there, e.g. a swapped conjugation (``ft1 * ft2.conj()``). In the full
    averaging path, that is caught by ``TestAveragedCrossspectrum.test_timelag``
    in ``test_crossspectrum.py``, which checks the sign of a known lag. No test
    checks the lag sign through the quick path (``avg_cs_from_iterables_quick``).
    """

    @classmethod
    def setup_class(cls):
        # A generator of its own, so as not to change the random numbers drawn
        # by the other tests in this module from the shared rng
        cls.rng = np.random.default_rng(20261117)
        cls.dt = 0.01
        cls.segment_size = 5.0
        cls.gti = np.asanyarray([[0.0, 30.0], [40.0, 62.0]])
        # Bin centres of a grid of step dt inside the GTIs
        grid = np.concatenate([np.arange(g0, g1, cls.dt) for g0, g1 in cls.gti]) + cls.dt / 2
        # A shared signal, seen by channel 2 with a lag of 3 bins, plus
        # independent noise in each channel. All events stay at bin centres
        shared = np.repeat(grid, cls.rng.poisson(3, grid.size))
        noise1 = np.repeat(grid, cls.rng.poisson(1, grid.size))
        noise2 = np.repeat(grid, cls.rng.poisson(1, grid.size))
        times1 = np.concatenate([shared, noise1])
        times2 = np.concatenate([shared + 3 * cls.dt, noise2])
        # Channel 2 has no events in the segment from 10 to 15 s, so that pair of
        # segments must be skipped by both methods
        times2 = times2[(times2 < 10) | (times2 >= 15)]
        cls.times1 = np.sort(times1)
        cls.times2 = np.sort(times2)

    def _both_methods(self, segment_size, gti=None, **kwargs):
        gti = self.gti if gti is None else gti
        times1 = self.times1[self.times1 < gti[-1, 1]]
        times2 = self.times2[self.times2 < gti[-1, 1]]
        out_fft = avg_cs_from_timeseries(
            times1, times2, gti, segment_size, self.dt, ft_method="fft", **kwargs
        )
        out_nufft = avg_cs_from_timeseries(
            times1, times2, gti, segment_size, self.dt, ft_method="nufft", **kwargs
        )
        return out_fft, out_nufft

    @pytest.mark.parametrize("segment_size", [5.0, 4.999, None])
    @pytest.mark.parametrize("use_common_mean", [True, False])
    @pytest.mark.parametrize("norm", ["frac", "abs", "none", "leahy"])
    def test_avg_cs_nufft_and_fft_are_equal(self, norm, use_common_mean, segment_size):
        # A single cross spectrum from the first GTI if segment_size is None
        gti = self.gti[:1] if segment_size is None else self.gti
        out_fft, out_nufft = self._both_methods(
            segment_size,
            gti=gti,
            norm=norm,
            use_common_mean=use_common_mean,
            silent=True,
            return_auxil=True,
            return_subcs=True,
        )
        compare_tables(
            out_fft, out_nufft, rtol=1e-6, atol_scale=NUFFT_ATOL_SCALE, discard=["ft_method"]
        )

    @pytest.mark.parametrize("segment_size", [5.0, 4.999])
    @pytest.mark.parametrize("norm", ["frac", "abs", "none", "leahy"])
    def test_avg_cs_nufft_and_fft_are_equal_quick(self, norm, segment_size):
        # These options select avg_cs_from_iterables_quick
        out_fft, out_nufft = self._both_methods(
            segment_size, norm=norm, silent=True, use_common_mean=True
        )
        assert "variance1" not in out_fft.meta
        compare_tables(
            out_fft, out_nufft, rtol=1e-6, atol_scale=NUFFT_ATOL_SCALE, discard=["ft_method"]
        )

    @pytest.mark.parametrize("power_type", ["all", "real", "abs"])
    @pytest.mark.parametrize("segment_size", [5.0, 5.01])
    def test_avg_cs_nufft_and_fft_are_equal_fullspec(self, segment_size, power_type):
        # Segments of 500 (even) and 501 (odd) bins, with negative frequencies
        out_fft, out_nufft = self._both_methods(
            segment_size, norm="leahy", silent=True, fullspec=True, power_type=power_type
        )
        assert out_nufft.meta["n"] == np.rint(segment_size / self.dt)
        assert np.any(out_nufft["freq"] < 0)
        compare_tables(
            out_fft, out_nufft, rtol=1e-6, atol_scale=NUFFT_ATOL_SCALE, discard=["ft_method"]
        )

    def test_avg_cs_nufft_skips_same_segments(self):
        # 6 segments in the first GTI and 4 in the second; the one where channel
        # 2 has no events is skipped by both methods
        out_fft, out_nufft = self._both_methods(self.segment_size, silent=True)
        assert out_fft.meta["m"] == out_nufft.meta["m"] == 9

    def test_avg_cs_nufft_drops_events_after_last_bin(self):
        # A generator of its own, so as not to change the draws from self.rng
        rng = np.random.default_rng(20261121)
        # 30.004 s is 3000.4 bins of 0.01 s: n_bin is 3000, and the segment ends at 30 s
        gti = np.asanyarray([[0.0, 30.004]])
        late = [30.001, 30.002, 30.003]
        times1 = np.sort(np.concatenate([rng.uniform(0, 30, 9000), late]))
        times2 = np.sort(np.concatenate([rng.uniform(0, 30, 6000), late]))

        kw = dict(norm="none", silent=True, ft_method="nufft")
        out = avg_cs_from_timeseries(times1, times2, gti, None, self.dt, **kw)
        out_kept = avg_cs_from_timeseries(
            times1[times1 < 30], times2[times2 < 30], gti, None, self.dt, **kw
        )
        assert out.meta["n"] == 3000
        assert out.meta["nphots1"] == out_kept.meta["nphots1"] == 9000
        assert out.meta["nphots2"] == out_kept.meta["nphots2"] == 6000
        assert np.allclose(out["power"], out_kept["power"])

    def test_avg_cs_nufft_drops_events_outside_gti(self):
        # A generator of its own, so as not to change the draws from self.rng
        rng = np.random.default_rng(1)
        gti = np.asanyarray([[0.0, 100.0]])
        times1 = np.sort(rng.uniform(-50, 150, 40000))
        times2 = np.sort(rng.uniform(-50, 150, 30000))
        in1 = times1[(times1 >= 0) & (times1 < 100)]
        in2 = times2[(times2 >= 0) & (times2 < 100)]

        kw = dict(norm="leahy", silent=True)
        out_fft = avg_cs_from_timeseries(times1, times2, gti, None, self.dt, ft_method="fft", **kw)
        out = avg_cs_from_timeseries(times1, times2, gti, None, self.dt, ft_method="nufft", **kw)
        out_kept = avg_cs_from_timeseries(in1, in2, gti, None, self.dt, ft_method="nufft", **kw)
        assert out.meta["nphots1"] == out_fft.meta["nphots1"] == in1.size
        assert out.meta["nphots2"] == out_fft.meta["nphots2"] == in2.size
        assert np.allclose(out["power"], out_kept["power"])

    @pytest.mark.parametrize("ft_method", ["fft", "nufft"])
    @pytest.mark.parametrize("silent", [True, False])
    def test_avg_cs_and_pds_record_ft_method(self, ft_method, silent):
        """The result tables record how they were calculated. ``silent=True``
        takes the quick route through ``avg_cs_from_iterables_quick``, and
        ``silent=False`` the one through ``avg_cs_from_iterables``."""
        times = np.sort(self.rng.uniform(0, 10, 2000))
        gti = np.asanyarray([[0, 10.0]])
        kw = dict(silent=silent, ft_method=ft_method)
        out_cs = avg_cs_from_timeseries(times, times, gti, 1.0, self.dt, **kw)
        out_pds = avg_pds_from_timeseries(times, gti, 1.0, self.dt, **kw)
        assert out_cs.meta["ft_method"] == out_pds.meta["ft_method"] == ft_method

    def test_avg_cs_nufft_poisson_level(self):
        # Independent Poisson channels: the Leahy-normalized auxiliary PDSs have a
        # white-noise level of 2, and the cospectrum averages to zero
        times1 = np.sort(self.rng.uniform(0, 200, 400000))
        times2 = np.sort(self.rng.uniform(0, 200, 400000))
        out = avg_cs_from_timeseries(
            times1,
            times2,
            np.asanyarray([[0, 200.0]]),
            1.0,
            0.001,
            norm="leahy",
            silent=True,
            return_auxil=True,
            ft_method="nufft",
        )
        n_powers = out.meta["m"] * len(out)
        err_pds = 2 / np.sqrt(n_powers)
        err_cos = np.sqrt(2 / n_powers)
        assert np.isclose(out["pds1"].mean(), 2, atol=5 * err_pds)
        assert np.isclose(out["pds2"].mean(), 2, atol=5 * err_pds)
        assert np.isclose(out["power"].real.mean(), 0, atol=5 * err_cos)

    @pytest.mark.parametrize("which", ["both", "fluxes1", "fluxes2"])
    def test_avg_cs_nufft_light_curve_fails(self, which):
        # A light curve in either channel rules out the NUFFT
        bin_times = np.arange(0, 10, self.dt) + self.dt / 2
        fluxes = {
            "both": dict(fluxes1=np.ones(bin_times.size), fluxes2=np.ones(bin_times.size)),
            "fluxes1": dict(fluxes1=np.ones(bin_times.size)),
            "fluxes2": dict(fluxes2=np.ones(bin_times.size)),
        }[which]
        with pytest.raises(ValueError, match="only available for event data"):
            avg_cs_from_timeseries(
                bin_times,
                bin_times,
                np.asanyarray([[0, 10.0]]),
                1.0,
                self.dt,
                ft_method="nufft",
                **fluxes,
            )

    @pytest.mark.parametrize("silent", [True, False])
    def test_avg_cs_unknown_ft_method_fails(self, silent):
        # Both the quick and the full path reject unknown methods
        with pytest.raises(ValueError, match="Unknown ft_method"):
            avg_cs_from_timeseries(
                self.times1, self.times2, self.gti, 5.0, self.dt, silent=silent, ft_method="nfft"
            )


class TestNorms(object):
    @classmethod
    def setup_class(cls):
        cls.mean = cls.var = 100000.0
        cls.N = 800000
        cls.dt = 0.2
        cls.df = 1 / (cls.N * cls.dt)
        freq = fftfreq(cls.N, cls.dt)
        good = freq > 0
        cls.good = good
        cls.meanrate = cls.mean / cls.dt
        cls.lc = rng.poisson(cls.mean, cls.N).astype(float)
        cls.nph = np.sum(cls.lc)
        cls.pds = (np.abs(np.fft.fft(cls.lc)) ** 2)[good]
        cls.cross = ((np.fft.fft(cls.lc)) ** 2)[good]
        cls.lc_bksub = cls.lc - cls.mean
        cls.pds_bksub = (np.abs(np.fft.fft(cls.lc_bksub)) ** 2)[good]
        cls.lc_renorm = cls.lc / cls.mean
        cls.pds_renorm = (np.abs(np.fft.fft(cls.lc_renorm)) ** 2)[good]
        cls.lc_renorm_bksub = cls.lc_renorm - 1
        cls.pds_renorm_bksub = (np.abs(np.fft.fft(cls.lc_renorm_bksub)) ** 2)[good]

    def test_leahy_bksub_var_vs_standard(self):
        """Test that the Leahy norm. does not change with background-subtracted lcs"""
        leahyvar = normalize_leahy_from_variance(self.pds_bksub, np.var(self.lc_bksub), self.N)
        leahy = 2 * self.pds / np.sum(self.lc)
        ratio = np.mean(leahyvar / leahy)
        assert np.isclose(ratio, 1, rtol=0.01)

    def test_abs_bksub(self):
        """Test that the abs rms normalization does not change with background-subtracted lcs"""
        ratio = normalize_abs(self.pds_bksub, self.dt, self.N) / normalize_abs(
            self.pds, self.dt, self.N
        )
        assert np.isclose(ratio.mean(), 1, rtol=0.01)

    def test_frac_renorm_constant(self):
        """Test that the fractional rms normalization is equivalent when renormalized"""
        ratio = normalize_frac(self.pds_renorm, self.dt, self.N, 1) / normalize_frac(
            self.pds, self.dt, self.N, self.mean
        )
        assert np.isclose(ratio.mean(), 1, rtol=0.01)

    def test_frac_to_abs_ctratesq(self):
        """Test that fractional rms normalization x ctrate**2 is equivalent to abs renormalized"""
        ratio = (
            normalize_frac(self.pds, self.dt, self.N, self.mean)
            / normalize_abs(self.pds, self.dt, self.N)
            * self.meanrate**2
        )
        assert np.isclose(ratio.mean(), 1, rtol=0.01)

    def test_total_variance(self):
        """Test that the total variance of the unnormalized pds is the same as
        the variance from the light curve
        Attention: VdK defines the variance as sum (x - x0)**2.
        The usual definition is divided by 'N'
        """
        vdk_total_variance = np.sum((self.lc - self.mean) ** 2)
        ratio = np.mean(self.pds) / vdk_total_variance
        assert np.isclose(ratio.mean(), 1, rtol=0.01)

    @pytest.mark.parametrize("norm", ["abs", "frac", "leahy"])
    def test_poisson_level(self, norm):
        pdsnorm = normalize_periodograms(
            self.pds, self.dt, self.N, self.mean, n_ph=self.nph, norm=norm
        )

        assert np.isclose(
            pdsnorm.mean(), poisson_level(meanrate=self.meanrate, norm=norm), rtol=0.01
        )

    @pytest.mark.parametrize("norm", ["abs", "frac", "leahy"])
    def test_poisson_level_real(self, norm):
        pdsnorm = normalize_periodograms(
            self.pds, self.dt, self.N, self.mean, n_ph=self.nph, norm=norm, power_type="real"
        )

        assert np.isclose(
            pdsnorm.mean(), poisson_level(meanrate=self.meanrate, norm=norm), rtol=0.01
        )

    @pytest.mark.parametrize("norm", ["abs", "frac", "leahy"])
    def test_poisson_level_absolute(self, norm):
        pdsnorm = normalize_periodograms(
            self.pds, self.dt, self.N, self.mean, n_ph=self.nph, norm=norm, power_type="abs"
        )

        assert np.isclose(
            pdsnorm.mean(), poisson_level(meanrate=self.meanrate, norm=norm), rtol=0.01
        )

    def test_normalize_with_variance(self):
        pdsnorm = normalize_periodograms(
            self.pds, self.dt, self.N, self.mean, variance=self.var, norm="leahy"
        )
        assert np.isclose(pdsnorm.mean(), 2, rtol=0.01)

    def test_normalize_with_variance_fails_if_variance_zero(self):
        # If the variance is zero, it will fail:
        with pytest.raises(ValueError) as excinfo:
            pdsnorm = normalize_leahy_from_variance(self.pds, 0.0, self.N)
        assert "The variance used to normalize the" in str(excinfo.value)

    def test_normalize_none(self):
        pdsnorm = normalize_periodograms(
            self.pds, self.dt, self.N, self.mean, n_ph=self.nph, norm="none"
        )
        assert np.isclose(pdsnorm.mean(), self.pds.mean(), rtol=0.01)

    def test_normalize_badnorm(self):
        with pytest.raises(ValueError):
            pdsnorm = normalize_periodograms(
                self.pds, self.var, self.N, self.mean, n_ph=self.nph, norm="asdfjlasdjf"
            )

    @pytest.mark.parametrize("norm", ["abs", "frac", "leahy", "none"])
    @pytest.mark.parametrize("power_type", ["all", "real", "abs"])
    def test_unnormalize_periodogram(self, norm, power_type):
        pdsnorm = normalize_periodograms(
            self.pds, self.dt, self.N, self.mean, n_ph=self.nph, norm=norm, power_type=power_type
        )

        pdsunnorm = unnormalize_periodograms(
            pdsnorm, self.dt, self.N, n_ph=self.nph, norm=norm, power_type=power_type
        )

        check_allclose_and_print(self.pds, pdsunnorm, rtol=0.001)

    @pytest.mark.parametrize("norm", ["leahy"])
    @pytest.mark.parametrize("power_type", ["all", "real", "abs"])
    def test_unnorm_periodograms_variance(self, norm, power_type):
        pdsnorm = normalize_periodograms(
            self.pds, self.dt, self.N, self.mean, n_ph=self.nph, norm=norm, power_type=power_type
        )

        pdsunnorm = unnormalize_periodograms(
            pdsnorm, self.dt, self.N, n_ph=self.nph, variance=None, norm=norm, power_type=power_type
        )

        pdsunnorm_var = unnormalize_periodograms(
            pdsnorm,
            self.dt,
            self.N,
            n_ph=self.nph,
            variance=self.mean,
            norm=norm,
            power_type=power_type,
        )

        check_allclose_and_print(pdsunnorm_var, pdsunnorm, rtol=0.001)

    @pytest.mark.parametrize("norm", ["leahy"])
    @pytest.mark.parametrize("power_type", ["all", "real", "abs"])
    def test_unnorm_periodograms_variance_roundtrip(self, norm, power_type):
        """Check that Leahy unnormalization with variance recovers power when n_ph != n_bin."""
        variance = 4.0
        pdsnorm = normalize_periodograms(
            self.pds,
            self.dt,
            self.N,
            self.mean,
            n_ph=self.nph,
            variance=variance,
            norm=norm,
            power_type=power_type,
        )
        pdsunnorm = unnormalize_periodograms(
            pdsnorm,
            self.dt,
            self.N,
            n_ph=self.nph,
            variance=variance,
            norm=norm,
            power_type=power_type,
        )
        check_allclose_and_print(self.pds, pdsunnorm, rtol=0.001)

    @pytest.mark.parametrize("power_type", ["all", "real", "abs"])
    def test_unnorm_periodograms_background(self, power_type):
        background = 1.0
        pdsnorm = normalize_frac(self.pds, self.dt, self.N, self.mean, background_flux=background)
        pdsunnorm_bkg = unnormalize_periodograms(
            pdsnorm,
            self.dt,
            self.N,
            n_ph=self.nph,
            background_flux=background,
            norm="frac",
            power_type=power_type,
        )
        check_allclose_and_print(self.pds, pdsunnorm_bkg, rtol=0.001)

    def test_unorm_periodogram_wrong_norm(self):
        with pytest.raises(ValueError, match="Unknown value for the norm"):
            unnormalize_periodograms(
                self.pds, self.dt, self.N, n_ph=self.nph, norm="wrong", power_type="all"
            )

    def test_unnorm_periodogram_wrong_type(self):
        with pytest.raises(ValueError, match="Unrecognized power type"):
            unnormalize_periodograms(
                self.pds, self.dt, self.N, n_ph=self.nph, norm="frac", power_type="None"
            )

    @pytest.mark.parametrize("norm", ["abs", "frac", "leahy"])
    @pytest.mark.parametrize("power_type", ["all", "real"])
    def test_unnormalize_poisson_noise(self, norm, power_type):
        noise = poisson_level(norm, self.meanrate, self.nph)
        unnorm_noise = unnormalize_periodograms(
            noise, self.dt, self.N, n_ph=self.nph, norm=norm, power_type=power_type
        )
        noise_notnorm = poisson_level("none", self.meanrate, self.nph)

        assert np.isclose(noise_notnorm, unnorm_noise)


@pytest.mark.parametrize("phlag", [0.05, 0.1, 0.2, 0.4])
def test_lags(phlag):
    freq = 1.1123232252

    def func(time, phase=0):
        return 2 + np.sin(2 * np.pi * (time * freq - phase))

    time = np.sort(rng.uniform(0, 100, 3000))
    ft0 = lsft_slow(func(time, 0), time, np.array([freq]))
    ft1 = lsft_slow(func(time, phlag), time, np.array([freq]))
    measured_lag = (np.angle(ft1) - np.angle(ft0)) / 2 / np.pi
    while measured_lag > 0.5:
        measured_lag -= 1
    while measured_lag <= -0.5:
        measured_lag += 1

    assert np.isclose(measured_lag, phlag, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("method", ["fast", "slow"])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("t_ref", [None, 50.0])
def test_lsft_matches_dft(method, sign, t_ref):
    """At unevenly sampled times, the Lomb-Scargle transform of a sum of sinusoids matches the
    discrete Fourier transform referenced to ``t_ref`` (its complex conjugate for ``sign=1``)."""
    rand = np.random.default_rng(3)
    t = np.sort(rand.uniform(100, 300, 3000))
    freqs = np.arange(1, 1000) / 200
    y = 10 + np.cos(2 * np.pi * 0.7 * t - 0.4) + 0.5 * np.sin(2 * np.pi * 1.2 * t)
    kwargs = {} if t_ref is None else {"t_ref": t_ref}
    t0 = t[0] if t_ref is None else t_ref
    y_ = y - y.mean()
    dft = np.array([np.sum(y_ * np.exp(-2j * np.pi * f * (t - t0))) for f in freqs])
    if sign == 1:
        dft = np.conj(dft)
    if method == "fast":
        ft = lsft_fast(y, t, freqs, sign=sign, **kwargs)
    else:
        ft = lsft_slow(y, t, freqs, sign=sign, **kwargs)
    for f in [0.7, 1.2]:
        i = np.argmin(np.abs(freqs - f))
        assert np.abs(ft[i] - dft[i]) < 0.05 * np.abs(dft[i])


def test_lsft_fast_no_power_excess_near_nyquist():
    """On evenly sampled white noise with a gap, the fast method gives the same mean power as the
    slow one up to the Nyquist frequency, with no excess (the "wiggle") above half of it."""
    rand = np.random.default_rng(0)
    dt, length = 0.05, 200.0
    t = np.arange(0, length, dt) + dt / 2
    t = t[(t < 80) | (t > 110)]
    y = rand.poisson(2, t.size).astype(float)
    freqs = np.arange(1, int(0.5 / dt * length) + 1) / length
    high = freqs >= 0.7 * 0.5 / dt
    slow = np.abs(lsft_slow(y, t, freqs[high])) ** 2
    fast = np.abs(lsft_fast(y, t, freqs)[high]) ** 2
    assert np.abs(np.mean(fast - slow)) < 3e-5 * np.mean(slow)


def test_lsft_slow_fast():
    np.random.seed(0)
    rand = np.random.default_rng(42)
    n = 1000
    t = np.sort(rand.random(n)) * np.sqrt(n)
    y = np.sin(2 * np.pi * 3.0 * t) + 0.5 * np.cos(2 * np.pi * 7.5 * t + 0.3)
    sub = np.min(y)
    y -= sub
    freqs = np.fft.fftfreq(n, np.median(np.diff(t, 1)))
    freqs = freqs[freqs >= 0]
    lsftslow = lsft_slow(y, t, freqs, sign=1)
    lsftfast = lsft_fast(y, t, freqs, sign=1, oversampling=10)
    assert np.argmax(np.abs(lsftslow)) == np.argmax(np.abs(lsftfast))
    peak_slow = freqs[np.argmax(np.abs(lsftslow))]
    peak_fast = freqs[np.argmax(np.abs(lsftfast))]
    assert round(peak_slow, 1) == round(peak_fast, 1) == 3.0
    # Compare amplitude and phase, not only the peak, on bins with real signal.
    ok = np.abs(lsftslow) > 1e-3 * np.max(np.abs(lsftslow))
    amp_err = np.max(np.abs(np.abs(lsftfast[ok]) - np.abs(lsftslow[ok])))
    amp_err /= np.max(np.abs(lsftslow))
    phase_err = np.max(np.abs(np.angle(lsftfast[ok] * np.conj(lsftslow[ok]))))
    assert amp_err < 1e-3
    assert phase_err < 1e-2


@pytest.mark.parametrize("sign", [1, -1])
def test_lsft_slow_fast_sign(sign):
    # The sign flips the imaginary part (direct vs inverse transform); both
    # paths share the wtau/normalization code, so pin both.
    rand = np.random.default_rng(42)
    n = 1000
    t = np.sort(rand.random(n)) * np.sqrt(n)
    y = np.sin(2 * np.pi * 3.0 * t)
    y -= np.min(y)
    freqs = np.fft.fftfreq(n, np.median(np.diff(t, 1)))
    freqs = freqs[freqs >= 0]
    slow = lsft_slow(y, t, freqs, sign=sign)
    fast = lsft_fast(y, t, freqs, sign=sign, oversampling=10)
    ok = np.abs(slow) > 1e-3 * np.max(np.abs(slow))
    amp = np.max(np.abs(np.abs(fast[ok]) - np.abs(slow[ok]))) / np.max(np.abs(slow))
    assert amp < 1e-3
    dphi = np.max(np.abs(np.angle(fast[ok] * np.conj(slow[ok]))))
    assert dphi < 1e-2


def test_lsft_fast_exact_nyquist_integer_grid():
    # Integer grid at exact Nyquist: sine basis is identically zero.
    rng = np.random.default_rng(0)
    t = np.arange(50, dtype=float)
    y = rng.normal(size=t.size)
    freqs = np.linspace(0.05, 0.5, 11)
    assert freqs[-1] == 0.5 / np.median(np.diff(t))
    fast = lsft_fast(y, t, freqs, sign=1, oversampling=10)
    assert np.all(np.isfinite(fast))
    # Guard zeroes pre-rotation imag; the phase factor leaves a small residual.
    assert abs(fast[-1].imag) < 1e-3 * np.max(np.abs(fast))


def test_lsft_fast_small_sine_norm_keeps_signal():
    # Tiny but legitimate sine norm (~3e-4 N) with real signal: keep, don't zero.
    t = np.sort(np.random.default_rng(3).uniform(0, 1, 100))
    y = np.random.default_rng(0).normal(size=t.size)
    freqs = np.linspace(0.01, 5.0, 200)
    slow = lsft_slow(y, t, freqs, sign=1)
    fast = lsft_fast(y, t, freqs, sign=1, oversampling=10)
    i = 0  # lowest bin: smallest sine norm on this grid
    assert np.isfinite(fast[i])
    assert abs(fast[i].imag) > 0.5 * abs(slow[i].imag)


def test_lsft_fast_lowfreq_ramp_keeps_signal():
    # Copilot review: t = linspace(0, 1, 100), y = t - 0.5, grid from 1e-4.
    # Both 1e-3 thresholds pass here, yet the true imag is ~20.6: the gate
    # must be signal-independent, not a fraction of sum|y|.
    t = np.linspace(0, 1, 100)
    y = t - 0.5
    freqs = np.linspace(1e-4, 1e-2, 11)
    slow = lsft_slow(y, t, freqs, sign=1)
    fast = lsft_fast(y, t, freqs, sign=1, oversampling=10)
    assert np.all(np.isfinite(fast))
    assert abs(slow[0].imag) > 1  # guards the premise: real signal present
    assert fast[0].imag == pytest.approx(slow[0].imag, rel=1e-2)


def test_lsft_fast_lowfreq_ramp_keeps_signal_exact_sums():
    # Same case with exact trig sums (dense oversampling): the basis is not
    # degenerate, so no gate may fire regardless of sum accuracy.
    t = np.linspace(0, 1, 100)
    y = t - 0.5
    freqs = np.linspace(1e-4, 1e-2, 11)
    slow = lsft_slow(y, t, freqs, sign=1)
    fast = lsft_fast(y, t, freqs, sign=1, oversampling=500)
    assert np.all(np.isfinite(fast))
    assert fast[0].imag == pytest.approx(slow[0].imag, rel=1e-2)


def test_impose_symmetry_lsft():
    np.random.seed(0)
    rand = np.random.default_rng(42)
    n = 1000
    t = np.sort(rand.random(n)) * np.sqrt(n)
    y = np.sin(2 * np.pi * 3.0 * t)
    sub = np.min(y)
    y -= sub
    freqs = np.fft.fftfreq(n, np.median(np.diff(t, 1)))
    freqs = freqs[freqs >= 0]
    lsftslow = lsft_slow(y, t, freqs, sign=1)
    lsftfast = lsft_fast(y, t, freqs, sign=1, oversampling=5)
    imp_sym_slow, freqs_new_slow = impose_symmetry_lsft(lsftslow, 0, n, freqs)
    imp_sym_fast, freqs_new_fast = impose_symmetry_lsft(lsftfast, 0, n, freqs)
    assert imp_sym_slow.shape == imp_sym_fast.shape == freqs_new_fast.shape == freqs_new_slow.shape
    assert np.all((imp_sym_slow.real) == np.flip(imp_sym_slow.real))
    assert np.all((imp_sym_slow.imag) == -np.flip(imp_sym_slow.imag))
    assert np.all((imp_sym_fast.real) == np.flip(imp_sym_fast.real))
    assert np.all((imp_sym_fast.imag) == (-np.flip(imp_sym_fast.imag)))
    assert np.all(freqs_new_slow == freqs_new_fast)


class TestIntegration(object):
    @classmethod
    def setup_class(cls):
        cls.freq = [0, 1, 2, 3]
        cls.power = [2, 2, 2, 2]
        cls.power_err = [1, 1, 1, 1]

    def test_power_integration_middle_bin(self):
        freq_range = [1, 2]
        pow, powe = integrate_power_in_frequency_range(self.freq, self.power, freq_range)
        assert np.isclose(pow, 2)
        assert np.isclose(powe, np.sqrt(2))

    @pytest.mark.parametrize("freq_range", [[1.1, 1.3], [2.0, 2.2], [1.6, 2.4]])
    def test_power_integration_within_one_bin(self, freq_range):
        # A range inside a single bin must use the fraction of that bin it covers
        pow, powe = integrate_power_in_frequency_range(self.freq, self.power, freq_range, df=1)
        width = freq_range[1] - freq_range[0]
        assert np.isclose(pow, 2 * width)
        assert np.isclose(powe, 2 * width)

    @pytest.mark.parametrize(
        "freq_range, covered",
        [
            # starts and ends mid-bin: 0.8 of bin 1, 0.7 of bin 2
            ([0.7, 2.2], 1.5),
            # starts mid-bin, ends on a bin edge
            ([1.25, 2.5], 1.25),
            # starts on a bin edge, ends mid-bin
            ([0.5, 2.1], 1.6),
            # ranges reaching past the first or last bin only cover the bins
            # that exist: bin 0 in full plus 0.7 of bin 1, and so on
            ([-1, 1.2], 1.7),
            ([2.2, 5], 1.3),
            ([-1, 5], 4.0),
        ],
    )
    def test_power_integration_partial_edge_bins(self, freq_range, covered):
        pow, powe = integrate_power_in_frequency_range(self.freq, self.power, freq_range, df=1)
        assert np.isclose(pow, 2 * covered)

    def test_power_integration_precise(self):
        freq_range = [0.5, 2.5]
        df = 1
        pow, powe = integrate_power_in_frequency_range(self.freq, self.power, freq_range, df=df)
        assert np.allclose(pow, 4)
        assert np.allclose(powe, 2 * np.sqrt(2))

    def test_power_integration_poisson(self):
        freq_range = [0.5, 2.5]
        for poisson_power in (1, np.ones_like(self.power)):
            pow, powe = integrate_power_in_frequency_range(
                self.freq, self.power, freq_range, poisson_power=poisson_power
            )
            assert np.allclose(pow, 2)
            assert np.allclose(powe, 2 * np.sqrt(2))

    def test_power_integration_err(self):
        freq_range = [0.5, 2.5]
        pow, powe = integrate_power_in_frequency_range(
            self.freq, self.power, freq_range, power_err=self.power_err
        )
        assert np.allclose(pow, 4)
        assert np.allclose(powe, np.sqrt(2))

    def test_power_integration_m(self):
        freq_range = [0.5, 2.5]
        pow, powe = integrate_power_in_frequency_range(self.freq, self.power, freq_range, m=4)
        assert np.allclose(pow, 4)
        assert np.allclose(powe, np.sqrt(2))


class TestRMS(object):
    @classmethod
    def setup_class(cls):
        fwhm = 0.23456
        cls.segment_size = 256
        cls.df = 1 / cls.segment_size

        cls.freqs = np.arange(cls.df, 1.54232, cls.df)
        pds_shape_func = Lorentz1D(x_0=0, fwhm=fwhm)
        cls.pds_shape_raw = pds_shape_func(cls.freqs)

        pds_shape_func_qpo = Lorentz1D(x_0=0, fwhm=0.312567) + Lorentz1D(x_0=0.5, fwhm=0.1)
        cls.pds_shape_qpo_raw = pds_shape_func_qpo(cls.freqs)

    def _prepare_pds_for_rms_tests(self, rms, nphots, M, distort_poisson_by=1, with_qpo=False):
        meanrate = nphots / self.segment_size
        poisson_noise_rms = 2 / meanrate
        pds_shape = self.pds_shape_raw if not with_qpo else self.pds_shape_qpo_raw

        pds_shape_rms = pds_shape / np.sum(pds_shape * self.df) * rms**2
        pds_shape_rms += poisson_noise_rms * distort_poisson_by

        random_part = rng.chisquare(2 * M, size=pds_shape.size) / 2 / M
        pds_rms_noisy = random_part * pds_shape_rms

        pds_unnorm = pds_rms_noisy * meanrate / 2 * nphots
        return pds_rms_noisy, pds_unnorm

    @pytest.mark.parametrize("M", [100, 10000])
    @pytest.mark.parametrize("nphots", [100_000, 1_000_000])
    @pytest.mark.parametrize("rms", [0.05, 0.1, 0.32, 0.5])
    @pytest.mark.parametrize("with_qpo", [False, True])
    def test_rms(self, M, nphots, rms, with_qpo):
        meanrate = nphots / self.segment_size
        poisson_noise_rms = 2 / meanrate
        pds_rms_noisy, pds_unnorm = self._prepare_pds_for_rms_tests(
            rms, nphots, M, with_qpo=with_qpo
        )

        rms_from_unnorm, rmse_from_unnorm = get_rms_from_unnorm_periodogram(
            pds_unnorm,
            nphots,
            self.df,
            M=M,
        )
        rms_from_rms, rmse_from_rms = get_rms_from_rms_norm_periodogram(
            pds_rms_noisy, poisson_noise_rms, self.df, M
        )

        assert np.isclose(rms_from_rms, rms, atol=3 * rmse_from_rms)
        assert np.isclose(rms_from_unnorm, rms, atol=3 * rmse_from_unnorm)

    @pytest.mark.parametrize("M", [100, 10000])
    @pytest.mark.parametrize("nphots", [100_000, 1_000_000])
    @pytest.mark.parametrize("rms", [0.05, 0.1, 0.32, 0.5])
    def test_rms_abs(self, M, nphots, rms):
        meanrate = nphots / self.segment_size
        _, pds_unnorm = self._prepare_pds_for_rms_tests(rms, nphots, M)

        rms_from_unnorm, rmse_from_unnorm = get_rms_from_unnorm_periodogram(
            pds_unnorm, nphots, self.df, M=M, kind="abs"
        )
        assert np.isclose(rms_from_unnorm, rms * meanrate, atol=3 * rmse_from_unnorm * meanrate)

    @pytest.mark.parametrize("M", [1, 10])
    @pytest.mark.parametrize("nphots", [100_000, 1_000_000])
    @pytest.mark.parametrize("rms", [0.05, 0.1, 0.32, 0.5])
    def test_rms_M_low(self, M, nphots, rms):
        """Test that the warning is raised when M is low."""
        meanrate = nphots / self.segment_size
        poisson_noise_rms = 2 / meanrate

        pds_rms_noisy, pds_unnorm = self._prepare_pds_for_rms_tests(rms, nphots, M)

        with pytest.warns(UserWarning, match="All power spectral bins have M<30."):
            rms_from_unnorm, rmse_from_unnorm = get_rms_from_unnorm_periodogram(
                pds_unnorm,
                nphots,
                self.df,
                M=M,
            )
        with pytest.warns(UserWarning, match="All power spectral bins have M<30."):
            rms_from_rms, rmse_from_rms = get_rms_from_rms_norm_periodogram(
                pds_rms_noisy, poisson_noise_rms, self.df, M
            )

        assert np.isclose(rms_from_rms, rms, atol=3 * rmse_from_rms)
        assert np.isclose(rms_from_unnorm, rms, atol=3 * rmse_from_unnorm)

    @pytest.mark.parametrize("nphots", [100_000, 1_000_000])
    def test_rms_low(self, nphots):
        meanrate = nphots / self.segment_size
        poisson_noise_rms = 2 / meanrate
        M = 100

        pds_rms_noisy, pds_unnorm = self._prepare_pds_for_rms_tests(
            0, nphots, M, distort_poisson_by=0.9
        )

        with pytest.warns(UserWarning, match="Poisson-subtracted power is below 0"):
            get_rms_from_unnorm_periodogram(
                pds_unnorm,
                nphots,
                self.df,
                M=M,
                kind="frac",
            )
        with pytest.warns(UserWarning, match="Poisson-subtracted power is below 0"):
            get_rms_from_rms_norm_periodogram(pds_rms_noisy, poisson_noise_rms, self.df, M)

    def test_array_m_and_df(self):
        # Very safe, high-rms dataset
        nphots = 1_000_000
        rms = 0.5
        M = 1000

        meanrate = nphots / self.segment_size
        poisson_noise_rms = 2 / meanrate

        pds_rms_noisy, _ = self._prepare_pds_for_rms_tests(rms, nphots, M)

        M = np.zeros_like(pds_rms_noisy) + 100
        df = np.zeros_like(pds_rms_noisy) + self.df

        rms_from_rms, rmse_from_rms = get_rms_from_rms_norm_periodogram(
            pds_rms_noisy, poisson_noise_rms, df, M
        )

        assert np.isclose(rms_from_rms, rms, atol=3 * rmse_from_rms)

    def test_incompatible_m_and_df(self):
        # Make df non constant
        df = np.zeros_like(self.pds_shape_raw) + self.df
        df[-1] = 2 * self.df

        with pytest.raises(
            ValueError, match="M and df must be either both constant, or none of them."
        ):
            get_rms_from_rms_norm_periodogram(self.pds_shape_raw, 2, df, M=100)

    def test_invalid_kind(self):
        # Make df non constant

        with pytest.raises(ValueError, match="Only 'frac' or 'abs' rms are supported."):
            get_rms_from_unnorm_periodogram(self.pds_shape_raw, 2, 0.1, M=100, kind="asdfkhf")


@pytest.mark.parametrize("ntimes", [100, 1000])
def test_shift_and_add_orbit(ntimes):
    # This time correct for orbital motion
    from stingray.fourier import shift_and_add

    fmid = 0.7
    freqs = np.linspace(0.699, 0.701, 1001)
    porb = 2.52 * 86400
    asini = 22.5
    t0 = porb / 2
    times = np.linspace(0, porb, ntimes + 1)[:-1]
    power_list = np.zeros((times.size, freqs.size))
    omega = 2 * np.pi / porb
    orbit_freqs = fmid * (1 - asini * omega * np.cos(omega * (times - t0)))

    idx = np.searchsorted(freqs, orbit_freqs)
    for i_t, power in zip(idx, power_list):
        power[i_t] = 1

    f, p, n = shift_and_add(freqs, power_list, orbit_freqs, nbins=5)
    # If we corrected well, the power should be the average of all max powers in the
    # original series
    assert np.max(p) == 1
    assert np.max(n) == times.size


@pytest.mark.skipif("not HAS_FINUFFT")
@pytest.mark.parametrize("eps", [1e-6, 1e-9, 1e-12])
@pytest.mark.parametrize("n_bin", [63, 64])
def test_ft_iterable_from_events_matches_fluxes(n_bin, eps):
    """Events on the same regular grid as the bins give the same Fourier amplitudes.

    Events placed exactly at the left edges of bins of width ``dt`` are binned
    without any rounding, so the NUFFT of the events must reproduce the FFT of
    the binned counts, within the requested NUFFT precision.

    This test compares the complex amplitudes, not the powers, so it is the one
    that detects a wrong sign convention or phase in the NUFFT, which the
    power-spectrum tests in ``TestAvgPdsNufft`` cannot (powers of real data are
    symmetric in frequency). It also checks that missing and empty segments
    are yielded as ``None`` in the same positions by both iterables, which the
    cross spectrum relies on when it zips two channels together.
    """
    dt = 0.01
    segment_size = n_bin * dt
    counts = [rng.poisson(rng.uniform(0.5, 20), n_bin).astype(float) for _ in range(4)]
    events = [np.repeat(np.arange(n_bin) * dt, c.astype(int)) for c in counts]

    # Missing and empty segments, in the same positions in both iterables
    counts[1] = None
    events[1] = None
    counts[2] = np.zeros(n_bin)
    events[2] = np.array([])

    ft_from_fluxes = list(_ft_iterable_from_fluxes(counts))
    ft_from_events = list(_ft_iterable_from_events(events, n_bin, segment_size, eps=eps))
    assert len(ft_from_events) == len(ft_from_fluxes)

    for from_events, from_fluxes in zip(ft_from_events, ft_from_fluxes):
        # Bad segments are yielded as None in both, so the iterables stay aligned
        if from_fluxes is None:
            assert from_events is None
            continue

        ft_ev, n_ph_ev, n_bin_ev, variance_ev = from_events
        ft_fl, n_ph_fl, n_bin_fl, variance_fl = from_fluxes

        assert n_bin_ev == n_bin_fl == n_bin
        assert n_ph_ev == n_ph_fl
        assert variance_ev is None
        assert variance_fl is None

        # finufft's eps is an approximate target for the relative l2 error of
        # the output, not a strict bound: allow a margin of 10
        rel_err = np.linalg.norm(ft_ev - ft_fl) / np.linalg.norm(ft_fl)
        assert rel_err < 10 * eps


def test_shift_and_add_window_wider_than_spectrum():
    # nbins larger than the spectrum: the window sticks out on both sides,
    # and only the bins that overlap the spectrum may receive power
    from stingray.fourier import shift_and_add

    freqs = np.arange(1.0, 11.0)
    power_list = np.array([np.ones(10), 2 * np.ones(10)])
    f, p, n = shift_and_add(freqs, power_list, [5.5, 5.5], nbins=30)

    assert np.array_equal(n, np.r_[np.zeros(10), 2 * np.ones(10), np.zeros(10)])
    assert np.allclose(p[10:20], 1.5)
    assert np.all(np.isnan(p[:10])) and np.all(np.isnan(p[20:]))


def test_shift_and_add_complex():
    """The average of complex cross spectra keeps the imaginary part, and the bins that are
    not covered by any spectrum are NaN."""
    from stingray.fourier import shift_and_add

    freqs = np.arange(1.0, 11.0)
    power_list = np.array([np.full(10, 1 + 2j), np.full(10, 3 - 4j)])
    f, p, n = shift_and_add(freqs, power_list, [5.5, 5.5], nbins=30)

    assert np.allclose(p[10:20], 2 - 1j)
    assert np.all(np.isnan(p[:10])) and np.all(np.isnan(p[20:]))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_raw_coherence_with_zero_power_is_nan():
    """A power of zero gives NaN at that frequency only, with and without Numba, and does not
    raise an exception."""
    power1, power2 = np.array([0.0, 2.0]), np.array([3.0, 3.0])
    coh = raw_coherence(np.array([0j, 1 + 0j]), power1, power2, 0.1, 0.1, 10)
    assert np.isnan(coh[0])
    assert np.isfinite(coh[1])


def test_raw_coherence_float32_computed_in_float64():
    """Same check as test_vectorized_float32_computed_in_float64 in test_stats, for the only
    vectorized function with a complex input.

    This test fails if complex64 inputs are computed in single precision.
    """
    rng = np.random.default_rng(0)
    power1 = rng.uniform(3, 10, 10).astype(np.float32)
    power2 = rng.uniform(3, 10, 10).astype(np.float32)
    cross = (np.sqrt(power1 * power2) * 0.9 * np.exp(1j * rng.uniform(0, 1, 10))).astype(
        np.complex64
    )
    res32 = raw_coherence(cross, power1, power2, 2.0, 2.0, 10)
    expected = raw_coherence(
        cross.astype(np.complex128),
        power1.astype(np.float64),
        power2.astype(np.float64),
        2.0,
        2.0,
        10,
    )
    assert res32.dtype == np.float64
    assert np.array_equal(res32, expected)


def test_coherence_accepts_longdouble_inputs():
    """bias_term and raw_coherence accept np.longdouble inputs and return the double-precision
    results, including the uncertainty on the coherence.

    The compiled kernels only take float64 and complex128, so the public functions must convert
    their inputs first. The values are exactly representable in double, so results must match.
    """
    rng = np.random.default_rng(2)
    power1 = rng.uniform(3, 10, 10)
    power2 = rng.uniform(3, 10, 10)
    cross = np.sqrt(power1 * power2) * 0.9 * np.exp(1j * rng.uniform(0, 1, 10))
    ld = np.longdouble

    bias = bias_term(power1.astype(ld), power2.astype(ld), 2.0, 2.0, 10)
    assert np.array_equal(bias, bias_term(power1, power2, 2.0, 2.0, 10))

    coh, err = raw_coherence(
        cross.astype(np.clongdouble),
        power1.astype(ld),
        power2.astype(ld),
        2.0,
        2.0,
        10,
        return_uncertainty=True,
    )
    coh_ref, err_ref = raw_coherence(cross, power1, power2, 2.0, 2.0, 10, return_uncertainty=True)
    assert coh.dtype == np.float64
    assert np.array_equal(coh, coh_ref)
    assert np.array_equal(err, err_ref)


def test_compiled_power_helpers_accept_longdouble_inputs():
    """check_powers_for_intrinsic_coherence and extract_pds_slice_around_freq accept np.longdouble
    inputs and return the double-precision results (NaNs in the slice count as equal).

    Both wrap compiled code that only takes float64, so the public functions convert first.
    """
    rng = np.random.default_rng(4)
    power1 = rng.uniform(3, 10, 20)
    power2 = rng.uniform(3, 10, 20)
    ld = np.longdouble

    low = check_powers_for_intrinsic_coherence(
        power1.astype(ld), power2.astype(ld), 2.0, 2.0, 10, 3.0
    )
    np.testing.assert_array_equal(
        low, check_powers_for_intrinsic_coherence(power1, power2, 2.0, 2.0, 10, 3.0)
    )

    freqs = np.arange(1, 50) * 0.1
    powers = 10 / freqs
    chunk = extract_pds_slice_around_freq(freqs.astype(ld), powers.astype(ld), ld(0.3), nbins=10)
    np.testing.assert_array_equal(
        chunk, extract_pds_slice_around_freq(freqs, powers, 0.3, nbins=10)
    )


def _two_band_amplitudes(rng, snr, coherence, m, n_real, noise=1.0):
    """Fourier amplitudes of two bands of one detector, averaged over m segments: signal
    power snr x noise in both bands, intrinsic coherence ``coherence``, unit noise.
    Returns the averaged cross spectrum and the two averaged power spectra."""

    def cgauss():
        return (rng.normal(size=(n_real, m)) + 1j * rng.normal(size=(n_real, m))) / np.sqrt(2)

    x, y = cgauss(), cgauss()
    s1 = np.sqrt(snr) * x
    s2 = np.sqrt(snr) * (np.sqrt(coherence) * x * np.exp(-0.3j) + np.sqrt(1 - coherence) * y)
    a1, a2 = s1 + np.sqrt(noise) * cgauss(), s2 + np.sqrt(noise) * cgauss()
    cross = np.mean(np.conj(a1) * a2, -1)
    return cross, np.mean(np.abs(a1) ** 2, -1), np.mean(np.abs(a2) ** 2, -1)


def _interval_coverage(rng, snr, coherence, m, n_real=500):
    cross, p1, p2 = _two_band_amplitudes(rng, snr, coherence, m, n_real)
    with warnings.catch_warnings():
        # weak signal, few segments: a power below its noise level gives NaN; skip it
        warnings.filterwarnings("ignore", "NaN values detected")
        _, lo, hi = intrinsic_coherence(cross, p1, p2, 1.0, 1.0, m, return_interval=True)
    good = ~np.isnan(lo)
    return np.mean((lo[good] <= coherence) & (coherence <= hi[good]))


@pytest.mark.parametrize(
    "snr, coherence, m", [(1.0, 0.0, 50), (0.3, 0.1, 300), (3.0, 0.5, 50), (10.0, 1.0, 50)]
)
def test_intrinsic_coherence_interval_coverage(snr, coherence, m):
    """The 1-sigma interval contains the true coherence about 68% of the time, from no
    coherence to full coherence and from weak to strong signal."""
    rng = np.random.default_rng(int(100 * snr + 10 * coherence + m))
    assert 0.60 < _interval_coverage(rng, snr, coherence, m) < 0.77


@pytest.mark.slow
def test_intrinsic_coherence_interval_coverage_grid():
    """On a grid of signal strength, coherence and number of averaged segments, the
    coverage of the 1-sigma interval stays close to 68% (conservative only when the signal
    is too weak to say anything)."""
    rng = np.random.default_rng(2026)
    cov = np.array(
        [
            _interval_coverage(rng, snr, coh, m, n_real=1000)
            for snr in (0.3, 1.0, 3.0, 10.0)
            for m in (10, 50, 300)
            for coh in (0.0, 0.02, 0.1, 0.3, 0.6, 0.9, 1.0)
        ]
    )
    assert np.all((cov > 0.62) & (cov < 0.80))
    assert np.mean(np.abs(cov - 0.68)) < 0.03


class TestCrossDetectorCoherence:
    auto = (5.0, 6.0, 2.0, 3.0)

    def test_exact_ratio(self):
        """Without averaging bias (n_ave infinite) it is |S12|^2 / (S11 S22), for scalars
        and arrays alike."""
        assert np.isclose(cross_detector_coherence(4.0, 1.0, 1 + 1j, self.auto, np.inf), 0.5)
        auto = [np.array([a, a]) for a in self.auto]
        res = cross_detector_coherence([4.0, 2.0], [1.0, 2.0], [1 + 1j, 2.0], auto, np.inf)
        assert np.allclose(res, [0.5, 1.0])

    def test_bias_corrected_value(self):
        """The numerator loses (pA1 pB2 + pB1 pA2 + 2 S11 S22) / (4 m), the denominator
        |S12|^2 / m, with |S12|^2 itself bias-corrected."""
        bias = (5 * 3 + 6 * 2 + 2 * 4 * 1) / 40
        expected = (2 - bias) / (4 - (2 - bias) / 10)
        assert np.isclose(cross_detector_coherence(4.0, 1.0, 1 + 1j, self.auto, 10), expected)

    def test_negative_not_clipped(self):
        """A cross spectrum below its bias gives a negative coherence, kept as it is."""
        assert cross_detector_coherence(4.0, 1.0, 0.1, self.auto, 10) < 0

    def test_nonpositive_cospectrum_is_nan(self):
        """A cospectrum that is not positive means no signal in that band: NaN, with a
        warning."""
        with pytest.warns(UserWarning, match="NaN values detected in cross_detector"):
            coh, lo, hi = cross_detector_coherence(
                -4.0, 1.0, 1 + 1j, self.auto, 10, return_interval=True
            )
        assert np.isnan(coh) and np.isnan(lo) and np.isnan(hi)

    def test_interval_contains_estimate(self):
        """The interval contains the estimate; return_uncertainty gives its half width."""
        cross = np.array([0.1, 1 + 1j, 1.9])
        auto = [np.full(3, a) for a in self.auto]
        coh, lo, hi = cross_detector_coherence(4.0, 1.0, cross, auto, 10, return_interval=True)
        assert np.all((lo <= coh) & (coh <= hi)) and lo[0] < 0
        _, unc = cross_detector_coherence(4.0, 1.0, cross, auto, 10, return_uncertainty=True)
        assert np.allclose(unc, (hi - lo) / 2)

    def test_recovers_injected_coherence_from_amplitudes(self):
        """Two detectors with independent noise, averaged over many samples, give the injected
        coherence without any noise level being subtracted."""
        c = 0.5
        a1, b1, a2, b2 = _four_amplitudes(np.random.default_rng(1), 1.0, c, 200000, 1, 4.0)
        res = cross_detector_coherence(*_cross_matrix(a1, b1, a2, b2), 200000)
        assert np.isclose(res, c, atol=0.03)


def _four_amplitudes(rng, snr, coherence, m, n_real, noise=(1.0, 1.0, 1.0, 1.0), crosstalk=0.0):
    """Fourier amplitudes of two bands seen by two detectors, shape (n_real, m) each:
    signal power snr in both bands, shared by the detectors, with intrinsic coherence
    ``coherence``; noise of power ``noise`` (A1, B1, A2, B2), independent between the
    detectors and with correlation coefficient ``crosstalk`` between the two bands of the
    same detector (as dead time does)."""

    def cgauss():
        return (rng.normal(size=(n_real, m)) + 1j * rng.normal(size=(n_real, m))) / np.sqrt(2)

    x, y = cgauss(), cgauss()
    s1 = np.sqrt(snr) * x
    s2 = np.sqrt(snr) * (np.sqrt(coherence) * x * np.exp(-0.3j) + np.sqrt(1 - coherence) * y)
    noise = np.broadcast_to(noise, 4)
    za, zb = cgauss(), cgauss()  # band 1 noise of detectors A and B
    unit = [
        za,
        zb,
        crosstalk * za + np.sqrt(1 - crosstalk**2) * cgauss(),
        crosstalk * zb + np.sqrt(1 - crosstalk**2) * cgauss(),
    ]
    return [s + np.sqrt(n) * z for s, n, z in zip((s1, s1, s2, s2), noise, unit)]


def _cross_matrix(a1, b1, a2, b2):
    """Averaged S11, S22, S12 and single-detector powers, as cross_detector_coherence wants."""
    s11 = np.mean(np.conj(a1) * b1, -1).real
    s22 = np.mean(np.conj(a2) * b2, -1).real
    s12 = np.mean(np.conj(a1) * b2 + np.conj(b1) * a2, -1) / 2
    auto = [np.mean(np.abs(a) ** 2, -1) for a in (a1, b1, a2, b2)]
    return s11, s22, s12, auto


def _cross_interval_coverage(
    rng, snr, coherence, m, noise, n_real=500, crosstalk=0.0, use_crosstalk=True
):
    a1, b1, a2, b2 = _four_amplitudes(rng, snr, coherence, m, n_real, noise, crosstalk)
    same = (np.mean(np.conj(a1) * a2, -1), np.mean(np.conj(b1) * b2, -1))
    with warnings.catch_warnings():
        # weak signal, few segments: a cospectrum below zero gives NaN; skip it
        warnings.filterwarnings("ignore", "NaN values detected")
        _, lo, hi = cross_detector_coherence(
            *_cross_matrix(a1, b1, a2, b2),
            m,
            return_interval=True,
            same_detector_cross=same if use_crosstalk else None,
        )
    good = ~np.isnan(lo)
    return np.mean((lo[good] <= coherence) & (coherence <= hi[good]))


@pytest.mark.parametrize(
    "snr, coherence, m, noise",
    [
        (1.0, 0.0, 50, 1.0),
        (0.3, 0.1, 300, (0.5, 2.0, 0.5, 2.0)),
        (3.0, 0.5, 50, (0.2, 5.0, 1.0, 1.0)),
        (3.0, 1.0, 50, 1.0),
    ],
)
def test_cross_detector_coherence_interval_coverage(snr, coherence, m, noise):
    """The 1-sigma interval contains the true coherence about 68% of the time, from no to
    full coherence, from weak to strong signal, with equal or different detectors."""
    rng = np.random.default_rng(int(100 * snr + 10 * coherence + m))
    assert 0.60 < _cross_interval_coverage(rng, snr, coherence, m, noise) < 0.77


def test_cross_detector_variance_without_crosstalk():
    """Without crosstalk, the general error propagation gives the closed-form first-order
    variance (here the second-order term vanishes, as the bias equals g0 S11 S22)."""
    rng = np.random.default_rng(5)
    g0, s11, s22 = rng.uniform(0, 1, 50), rng.uniform(0.1, 2, 50), rng.uniform(0.1, 2, 50)
    r = rng.uniform(0, 20, (4, 50))
    pa1, pb1, pa2, pb2 = s11 * (1 + r[0]), s11 * (1 + r[1]), s22 * (1 + r[2]), s22 * (1 + r[3])
    m = 37
    closed = (
        2 * g0 * (1 - g0) ** 2
        + g0 * (1 - g0) * r.sum(0) / 2
        + g0**2 * (r[0] * r[1] + r[2] * r[3]) / 2
        + g0 * (r[0] * r[3] + r[2] * r[1]) / 2
    ) / m
    second = (0.83 * ((pa1 * pb2 + pb1 * pa2 + 2 * s11 * s22) / 4 - g0 * s11 * s22)) ** 2
    second /= (m * s11 * s22) ** 2
    phase = rng.uniform(-np.pi, np.pi, 50)
    var = _cross_coherence_score_variance(g0, s11, s22, pa1, pb1, pa2, pb2, m, phase, 0.0, 0.0)
    assert np.allclose(var, closed + second, rtol=1e-12)


def test_cross_detector_coherence_interval_multidimensional():
    """Multi-dimensional input gives the same interval, element by element, as the
    flattened input, also with the same-detector cross spectra."""
    rng = np.random.default_rng(3)
    a1, b1, a2, b2 = _four_amplitudes(rng, 1.0, 0.5, 30, 12, 2.0, crosstalk=-0.4)
    s11, s22, s12, auto = _cross_matrix(a1, b1, a2, b2)
    same = (np.mean(np.conj(a1) * a2, -1), np.mean(np.conj(b1) * b2, -1))
    entries = [s11, s22, s12, *auto, *same]
    square = [e.reshape(3, 4) for e in entries]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "NaN values detected")
        res = cross_detector_coherence(
            *square[:3], square[3:7], 30, return_interval=True, same_detector_cross=square[7:]
        )
        flat = cross_detector_coherence(
            *entries[:3], entries[3:7], 30, return_interval=True, same_detector_cross=entries[7:]
        )
    for r, f in zip(res, flat):
        assert np.allclose(r, f.reshape(3, 4), equal_nan=True)


@pytest.mark.parametrize("crosstalk", [-0.5, 0.5])
def test_cross_detector_coherence_interval_coverage_crosstalk(crosstalk):
    """When the noise of the two bands is correlated within each detector (as dead time
    does), the interval needs the same-detector cross spectra: with them the coverage is
    about 68%, without them it is too low (negative crosstalk) or too high (positive)."""
    rng = np.random.default_rng(int(10 * crosstalk) + 30)
    args = (1.0, 0.5, 300, 5.0)
    new = _cross_interval_coverage(rng, *args, crosstalk=crosstalk)
    old = _cross_interval_coverage(rng, *args, crosstalk=crosstalk, use_crosstalk=False)
    assert 0.60 < new < 0.77
    assert old < 0.6 if crosstalk < 0 else old > 0.8


@pytest.mark.slow
def test_cross_detector_coherence_interval_coverage_grid():
    """On a grid of signal strength, coherence, number of averaged segments and detector
    noise, the coverage of the 1-sigma interval stays close to 68% wherever the coherence
    can be measured (both cospectra positive in at least 90% of the cases)."""
    rng = np.random.default_rng(2027)
    cov = np.array(
        [
            _cross_interval_coverage(rng, snr, coh, m, noise, n_real=1000)
            for noise in (1.0, (0.5, 2.0, 0.5, 2.0))
            for snr in (0.3, 1.0, 3.0)
            for m in (30, 100, 300)
            for coh in (0.0, 0.1, 0.5, 0.9, 1.0)
        ]
    )
    assert np.all((cov > 0.61) & (cov < 0.80))
    assert np.mean(np.abs(cov - 0.68)) < 0.03


@pytest.mark.parametrize("jump_penalty", [2.0, np.inf])
def test_best_track_is_the_optimal_path(jump_penalty):
    """The fast track search finds the same best total as trying every possible path, when
    a move costs a quadratic penalty or, if that is cheaper, the penalty of a jump."""
    rng = np.random.default_rng(5)
    nbin, ntime = 7, 4
    paths = np.array(list(itertools.product(range(nbin), repeat=ntime)))
    for sigma in ([0.5, 0.5, 0.5], [0.8, 3.0, 1.0], [50.0, 50.0, 50.0]):
        sigma = np.array(sigma)
        score = rng.normal(0, 2, (nbin, ntime))

        def total(path):
            cost = np.minimum(0.5 * (np.diff(path, axis=-1) / sigma) ** 2, jump_penalty)
            return score[path, np.arange(ntime)].sum(axis=-1) - cost.sum(axis=-1)

        assert np.isclose(total(_best_track(score, sigma, jump_penalty)), total(paths).max())


@pytest.mark.parametrize("step", [1.5, 8])
def test_drift_from_peaks_when_most_peaks_are_noise(step):
    """The typical move of a QPO is recovered, within a factor of two, even if only 30% of the
    maxima belong to the QPO, and the others are noise peaks at random frequencies."""
    rng = np.random.default_rng(8)
    nbin, ntime = 200, 1000
    walk = 100 + np.cumsum(rng.normal(0, step, ntime))
    qpo = 180 - np.abs((walk - 20) % 320 - 160)  # fold the walk back into bins 20-180
    is_qpo = rng.uniform(size=ntime) < 0.3
    peaks = np.where(is_qpo, qpo, rng.integers(0, nbin, ntime)).astype(int)
    power = np.zeros((nbin, ntime))
    power[peaks, np.arange(ntime)] = 1
    drift = _drift_from_peaks(power, np.ones(ntime - 1, dtype=bool))
    assert step / 2 < drift < 2 * step


def test_shift_and_add_rebin_weights_by_count():
    """shift_and_add(..., rebin=...) averages powers weighted by per-bin count."""
    from stingray.fourier import shift_and_add

    freqs = np.arange(5) * 0.1
    power_list = [[10.0, 2.0, 2.0, 2.0, 2.0], [1.0, 4.0, 6.0, 8.0, 10.0]]
    f0_list = [0.1, 0.2]

    f_raw, p_raw, n_raw = shift_and_add(freqs, power_list, f0_list, nbins=4)
    f_reb, p_reb, n_reb = shift_and_add(freqs, power_list, f0_list, nbins=4, rebin=2)

    assert np.array_equal(n_reb, [n_raw[0] + n_raw[1], n_raw[2] + n_raw[3]])
    expected_p = [
        (n_raw[0] * p_raw[0] + n_raw[1] * p_raw[1]) / (n_raw[0] + n_raw[1]),
        (n_raw[2] * p_raw[2] + n_raw[3] * p_raw[3]) / (n_raw[2] + n_raw[3]),
    ]
    assert np.allclose(p_reb, expected_p)
    assert not np.allclose(p_reb, [0.5 * (p_raw[0] + p_raw[1]), 0.5 * (p_raw[2] + p_raw[3])])
