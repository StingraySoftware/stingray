import numpy as np
import pytest
import stingray.spectroscopy as spec
from stingray.filters import Window1D
from stingray import (
    Lightcurve,
    AveragedPowerspectrum,
    AveragedCrossspectrum,
    Powerspectrum,
    Crossspectrum,
    EventList,
)
from stingray.utils import fft
from stingray.modeling import fit_lorentzians, fit_crossspectrum, fit_powerspectrum
from stingray.filters import Optimal1D
from astropy.modeling import models
from astropy.table import Table, Column

from os import remove


def random_walk(n, step, rng=None):
    """Generate a uniform random walk of length ``n``.

    Parameters
    ----------
    n : int
        number of points
    step : float
        maximum step
    rng : numpy.random.Generator, optional
        Random number generator instance.
    """
    if rng is None:
        rng = np.random.default_rng()
    return np.cumsum(rng.uniform(-step, step, n))


def normalize_angle(angle):
    """Refer angle to 0-pi."""
    while angle < 0:
        angle += np.pi
    while angle > np.pi:
        angle -= np.pi
    return angle


def waveform_simple(phases, dph=np.pi / 5, dampl=2.0, initial_phase=np.pi / 3):
    """Phases are in radians!"""
    fine_phases = np.arange(0, 2 * np.pi, 0.002)
    fine_shape = np.cos(fine_phases) + 1 / dampl * np.cos(2 * (fine_phases - dph))
    mean = np.mean(fine_shape)
    ampl = (np.max(fine_shape) - np.min(fine_shape)) / 2

    shape = np.cos(phases - initial_phase) + 1 / dampl * np.cos(2 * (phases - initial_phase - dph))
    shape -= mean
    shape /= ampl

    return shape


def fake_qpo(
    t,
    f0=1.0,
    waveform=None,
    timescale=10,
    astep=0,
    phstep=0,
    waveform_opts=None,
    rms=0.1,
    rng=None,
):
    """
    Parameters
    ----------
    t : array
        Times at which the lightcurve is calculated
    f0: float
        mean frequency of the QPO
    waveform : function
        Function that accepts phases from 0 to pi as input and returns an
        waveform with mean 0 and total amplitude 2 (typically from -1 to 1).
        Default is ``np.sin``
    timescale : float
        In this timescale, expressed in seconds, the waveform changes its phase
        or amplitude or both by an entire step
    astep : float
        Steps of variation of amplitude
    phstep : float
        Steps of variation of phase
    rng : numpy.random.Generator, optional
        Random number generator instance.
    """

    if waveform is None:
        waveform = np.sin
    if waveform_opts is None:
        waveform_opts = {}
    if rng is None:
        rng = np.random.default_rng()

    n = len(t)
    phase = 2 * np.pi * f0 * t + random_walk(n, phstep / timescale, rng=rng)
    amp = np.exp(random_walk(n, astep / timescale, rng=rng))
    qpo_lc = amp * (1 + rms * waveform(phase, **waveform_opts))

    return phase, qpo_lc


@pytest.mark.slow
class TestCCF(object):
    @classmethod
    def setup_class(cls):
        rng = np.random.default_rng(123412525)
        total_length = 16000
        f_qpo = 1.5
        cls.dt = 1 / f_qpo / 40
        approx_Q = 10
        q_len = approx_Q / f_qpo
        sigma = 0.1
        astep = 0.01
        phstep = 1
        real_dphi = 0.4 * np.pi
        cls.n_seconds = 500
        cls.n_seg = int(total_length / cls.n_seconds)
        cls.n_bins = cls.n_seconds / cls.dt

        times = np.arange(0, total_length, cls.dt)
        _, cls.ref_counts = fake_qpo(
            times,
            f0=f_qpo,
            astep=astep,
            rms=sigma,
            waveform=waveform_simple,
            phstep=phstep,
            timescale=q_len,
            waveform_opts={"dph": real_dphi},
            rng=rng,
        )
        _, ci_counts = fake_qpo(
            times,
            f0=f_qpo,
            astep=astep,
            rms=sigma,
            waveform=waveform_simple,
            phstep=phstep,
            timescale=q_len,
            waveform_opts={"dph": real_dphi},
            rng=rng,
        )
        cls.ci_counts = np.array([ci_counts])

        cls.ref_times = np.arange(0, cls.n_seconds * cls.n_seg, cls.dt)
        cls.ref_lc = Lightcurve(cls.ref_times, cls.ref_counts, dt=cls.dt)
        ref_aps = AveragedPowerspectrum(cls.ref_lc, segment_size=cls.n_seconds, norm="abs")
        df = ref_aps.freq[1] - ref_aps.freq[0]
        amplitude_0 = np.max(ref_aps.power)
        x_0_0 = ref_aps.freq[np.argmax(ref_aps.power)]
        amplitude_1 = amplitude_0 / 2
        x_0_1 = x_0_0 * 2
        fwhm = df

        cls.model = models.Lorentz1D(
            amplitude=amplitude_0, x_0=x_0_0, fwhm=fwhm
        ) + models.Lorentz1D(amplitude=amplitude_1, x_0=x_0_1, fwhm=fwhm)
        cls.ref_aps = ref_aps

    def test_ccf(self):
        # to make testing faster, fitting is not done.
        ref_ps = Powerspectrum(self.ref_lc, norm="abs")

        ci_counts_0 = self.ci_counts[0]
        ci_times = np.arange(0, self.n_seconds * self.n_seg, self.dt)
        ci_lc = Lightcurve(ci_times, ci_counts_0, dt=self.dt)

        # rebinning factor used in `rebin_log`
        rebin_log_factor = 0.4

        acs = AveragedCrossspectrum(
            data1=ci_lc,
            data2=self.ref_lc,
            segment_size=self.n_seconds,
            norm="leahy",
            power_type="absolute",
        )
        acs = acs.rebin_log(rebin_log_factor)

        # parest, res = fit_crossspectrum(acs, self.model, fitmethod="CG")
        acs_result_model = self.model

        # using optimal filter
        optimal_filter = Optimal1D(acs_result_model)
        optimal_filter_freq = optimal_filter(acs.freq)
        filtered_acs_power = optimal_filter_freq * np.abs(acs.power)

        # rebinning power spectrum
        new_df = spec.get_new_df(ref_ps, self.n_bins)
        ref_ps_rebinned = ref_ps.rebin(df=new_df)

        # parest, res = fit_powerspectrum(ref_ps_rebinned, self.model)
        ref_ps_rebinned_result_model = self.model

        # calculating rms from power spectrum
        ref_ps_rebinned_rms = spec.compute_rms(
            ref_ps_rebinned, ref_ps_rebinned_result_model, criteria="optimal"
        )

        # calculating normalized ccf
        ccf_norm = spec.ccf(filtered_acs_power, ref_ps_rebinned_rms, self.n_bins)

        # calculating ccf error
        meta = {
            "N_SEG": self.n_seg,
            "NSECONDS": self.n_seconds,
            "DT": self.dt,
            "N_BINS": self.n_bins,
        }

        error_ccf, avg_seg_ccf = spec.ccf_error(
            self.ref_counts,
            ci_counts_0,
            acs_result_model,
            rebin_log_factor,
            meta,
            ref_ps_rebinned_rms,
            filter_type="optimal",
        )

        assert np.all(np.isfinite(ccf_norm))
        assert np.all(np.isfinite(avg_seg_ccf))
        assert np.all(np.isfinite(error_ccf))
        assert np.all(np.isclose(ccf_norm, avg_seg_ccf, atol=0.01))
        assert np.all(np.isclose(error_ccf, np.zeros(shape=error_ccf.shape), atol=0.01))

        # using window function
        tophat_filter = Window1D(acs_result_model)
        tophat_filter_freq = tophat_filter(acs.freq)
        filtered_acs_power = tophat_filter_freq * np.abs(acs.power)

        ref_ps_rebinned_rms = spec.compute_rms(
            ref_ps_rebinned, ref_ps_rebinned_result_model, criteria="window"
        )

        ccf_norm = spec.ccf(filtered_acs_power, ref_ps_rebinned_rms, self.n_bins)

        error_ccf, avg_seg_ccf = spec.ccf_error(
            self.ref_counts,
            ci_counts_0,
            acs_result_model,
            rebin_log_factor,
            meta,
            ref_ps_rebinned_rms,
            filter_type="window",
        )

        assert np.all(np.isfinite(ccf_norm))
        assert np.all(np.isfinite(avg_seg_ccf))
        assert np.all(np.isfinite(error_ccf))
        assert np.all(np.isclose(ccf_norm, avg_seg_ccf, atol=0.01))
        assert np.all(np.isclose(error_ccf, np.zeros(shape=error_ccf.shape), atol=0.01))


@pytest.mark.parametrize("fundamental_lag", [-0.4, 0.4])
def test_phase_lag_second_harmonic_uses_reference_phase(fundamental_lag):
    """The second harmonic uses the reference phase, independent of the
    fundamental lag, as in equation 3 of Ingram et al. (2016). All phases are
    the simulated ones."""
    dt = 1 / 64
    time = np.arange(128) * dt
    phase = 2 * np.pi * 2 * time
    counts = 10 + np.cos(phase - 0.2) + 0.5 * np.cos(2 * phase - 0.8)
    other_counts = 10 + np.cos(phase - 0.2 - fundamental_lag) + 0.5 * np.cos(2 * phase - 0.8)
    first = Lightcurve(time, counts, dt=dt)
    reference = Lightcurve(time, 10 + np.cos(phase - 0.2) + 0.5 * np.cos(2 * phase - 1.1), dt=dt)
    second = Lightcurve(time, other_counts, dt=dt)
    cross = Crossspectrum(second, reference, norm="none")
    model = models.Lorentz1D(x_0=2) + models.Lorentz1D(x_0=4)

    _, reference_phi_2, reference_psi = spec.get_phase_lag(
        Crossspectrum(first, reference, norm="none"), model
    )
    phi_1, phi_2, psi = spec.get_phase_lag(cross, model)

    np.testing.assert_allclose(psi, reference_psi, atol=1e-7)
    np.testing.assert_allclose(phi_1, np.pi / 2 + fundamental_lag, atol=1e-7)
    np.testing.assert_allclose(phi_2, reference_phi_2, atol=1e-7)

    # The reference band has phases 0.2 and 1.1, the other band has 0.8 in the second harmonic
    expected_psi = 1.1 / 2 - 0.2
    np.testing.assert_allclose(psi, expected_psi, atol=1e-6)
    np.testing.assert_allclose(phi_2, 2 * (np.pi / 2 + expected_psi) + (0.8 - 1.1), atol=1e-6)


def test_phase_lag_uses_reference_band_phase_difference():
    """Different channel waveforms must not change the reference band's
    measured harmonic phase difference."""
    dt = 1 / 64
    time = np.arange(128) * dt
    frequency = 2.25
    phase = 2 * np.pi * frequency * time
    channel = Lightcurve(time, 10 + np.cos(phase + 0.2) + 0.5 * np.cos(2 * phase + 0.8), dt=dt)
    reference = Lightcurve(time, 10 + np.cos(phase + 0.4) + 0.5 * np.cos(2 * phase + 1.8), dt=dt)
    cross = Crossspectrum(channel, reference, norm="none")
    model = models.Lorentz1D(x_0=frequency) + models.Lorentz1D(x_0=2 * frequency)

    reference_psi, _ = spec.get_mean_phase_difference(
        Crossspectrum(reference, reference, norm="none"), model
    )
    channel_psi, _ = spec.get_mean_phase_difference(
        Crossspectrum(channel, channel, norm="none"), model
    )
    _, _, psi = spec.get_phase_lag(cross, model)

    assert not np.isclose(channel_psi, reference_psi)
    np.testing.assert_allclose(psi, reference_psi, atol=1e-7)


def test_load_lc_fits():
    dt = 0.1
    n_seg = 5
    n_seconds = 100
    output_file = "out.fits"

    ref_lc = np.arange(0, n_seconds, dt)
    ci_lc = np.array(np.array_split(np.arange(0, n_seconds * n_seg, dt), n_seg))

    n_bins = len(ref_lc)

    lightcurves = Table()
    lightcurves.add_column(Column(name="REF", data=ref_lc.T / dt))
    lightcurves.add_column(Column(name="CI", data=ci_lc.T / dt))
    lightcurves.meta["N_BINS"] = n_bins
    lightcurves.meta["DT"] = dt
    lightcurves.meta["N_SEG"] = n_seg
    lightcurves.meta["NSECONDS"] = n_seconds
    lightcurves.write(output_file, format="fits", overwrite=True)

    ref, ci, meta = spec.load_lc_fits(output_file, counts_type=False)
    remove(output_file)

    assert np.allclose(ref_lc, ref)
    assert np.allclose(ci_lc, ci)
    assert meta["N_BINS"] == n_bins
    assert meta["DT"] == dt
    assert meta["N_SEG"] == n_seg
    assert meta["NSECONDS"] == n_seconds


@pytest.mark.parametrize("psi", [0.2, 1.7, 2.4, 3.0])
def test_mean_phase_difference_recovers_input(psi):
    """The measured phase difference between harmonics is the simulated one,
    over the whole range between 0 and pi."""
    dt = 1 / 64
    time = np.arange(128) * dt
    phase = 2 * np.pi * 2 * time
    counts = 10 + np.cos(phase - 0.3) + 0.5 * np.cos(2 * phase - 2 * (psi + 0.3))
    lc = Lightcurve(time, counts, dt=dt)
    model = models.Lorentz1D(x_0=2) + models.Lorentz1D(x_0=4)

    measured, _ = spec.get_mean_phase_difference(Crossspectrum(lc, lc, norm="none"), model)

    np.testing.assert_allclose(measured, psi, atol=1e-6)


@pytest.mark.parametrize("mean_psi", [0.0, 1.5])
@pytest.mark.parametrize("scatter", [0.0, 0.1])
def test_mean_phase_difference_error(mean_psi, scatter):
    """The error on the mean comes from the scatter of the segments. It is zero if they all have
    the same phase difference, also when this is close to 0, which is the same as pi."""
    dt = 1 / 64
    n_seg = 4
    time = (np.arange(n_seg * 128) + 0.5) * dt
    phase = 2 * np.pi * 2 * time
    psi = np.repeat(mean_psi + scatter * np.array([-1, 1, -1, 1]), 128)
    counts = 10 + np.cos(phase - 0.3) + 0.5 * np.cos(2 * phase - 2 * (psi + 0.3))
    lc = Lightcurve(time, counts, dt=dt, gti=[[0, n_seg * 2]])
    cs = AveragedCrossspectrum(lc, lc, segment_size=2, norm="none", silent=True)
    model = models.Lorentz1D(x_0=2) + models.Lorentz1D(x_0=4)

    measured, error = spec.get_mean_phase_difference(cs, model)

    np.testing.assert_allclose(spec.psi_distance(measured, mean_psi), 0, atol=1e-6)
    np.testing.assert_allclose(error, scatter / np.sqrt(n_seg - 1), atol=1e-6)


def test_mean_phase_difference_error_single_segment():
    """With a single segment there is no scatter to measure, so the error is NaN."""
    time = (np.arange(128) + 0.5) / 64
    lc = Lightcurve(time, 10 + np.cos(4 * np.pi * time) + np.cos(8 * np.pi * time), dt=1 / 64)
    model = models.Lorentz1D(x_0=2) + models.Lorentz1D(x_0=4)

    _, error = spec.get_mean_phase_difference(Crossspectrum(lc, lc, norm="none"), model)

    assert np.isnan(error)


def test_mean_phase_difference_of_simulated_qpo():
    """Averaging over segments recovers the waveform of a QPO with drifting phase."""
    times = np.arange(0, 1000, 1 / 60)
    _, counts = fake_qpo(
        times,
        f0=1.5,
        waveform=waveform_simple,
        timescale=20 / 3,
        phstep=1,
        waveform_opts={"dph": 0.4 * np.pi},
        rng=np.random.default_rng(150),
    )
    lc = Lightcurve(times, counts, dt=1 / 60)
    cs = AveragedCrossspectrum(lc, lc, segment_size=10, norm="none", silent=True)
    model = models.Lorentz1D(x_0=1.5) + models.Lorentz1D(x_0=3)

    measured, _ = spec.get_mean_phase_difference(cs, model)

    assert np.isclose(measured, 0.4 * np.pi, atol=0.1)


@pytest.mark.parametrize("cycles", [7, 7.3, 7.7])
def test_phase_difference_when_segments_have_fractional_cycles(cycles):
    """The phase difference is the simulated one also if the segments do not contain an integer
    number of cycles. The bin nearest to the second harmonic is then not always at twice the
    frequency of the first, and using it would shift the result by pi / 2."""
    dt = 1 / 64
    seg = 16
    time = (np.arange(40 * seg / dt) + 0.5) * dt
    freq = cycles / seg
    phase = 2 * np.pi * freq * time
    lc = Lightcurve(
        time,
        100 + np.cos(phase - 0.2) + 0.5 * np.cos(2 * phase - 1.0),
        dt=dt,
        gti=[[0, 40 * seg]],
    )
    cs = AveragedCrossspectrum(lc, lc, segment_size=seg, norm="none", silent=True)
    model = models.Lorentz1D(x_0=freq) + models.Lorentz1D(x_0=2 * freq)

    psi, _ = spec.get_mean_phase_difference(cs, model)

    np.testing.assert_allclose(psi, 0.3, atol=0.01)


@pytest.mark.parametrize("freq", [0.1, 16, 20])
def test_get_parameters_harmonics_out_of_range(freq):
    """Harmonics at zero frequency, or at the Nyquist frequency (32 Hz here) and above, have no
    usable phase, so they raise an error."""
    model = models.Lorentz1D(x_0=freq) + models.Lorentz1D(x_0=2 * freq)
    with pytest.raises(ValueError, match="between zero and the Nyquist frequency"):
        spec.get_parameters(np.arange(64.0), 1 / 64, model)


def _segmented_qpo(length, gti, bad=None, bad_value=None):
    """Light curve with a phase difference of 0.3 between harmonics in each second of good data.
    The bins between the two times in ``bad`` are replaced with ``bad_value``, or with a signal
    with other phases."""
    dt = 1 / 64
    time = (np.arange(length / dt) + 0.5) * dt
    phase = 2 * np.pi * 4 * time
    counts = 30 + np.cos(phase - 0.2) + 0.6 * np.cos(2 * phase - 1.0)
    if bad is not None:
        mask = (time > bad[0]) & (time < bad[1])
        other = 30 + 8 * np.cos(phase + 1.3) + 6 * np.cos(2 * phase + 1.2)
        counts[mask] = other[mask] if bad_value is None else bad_value
    return Lightcurve(time, counts, dt=dt, gti=gti, skip_checks=True)


@pytest.mark.parametrize(
    "lc",
    [
        _segmented_qpo(4, [[0, 4]]),
        _segmented_qpo(2.5, [[0, 1], [1.5, 2.5]], bad=(1, 1.5)),
        _segmented_qpo(3.4, [[0, 3.4]], bad=(3, 3.4)),
        _segmented_qpo(5, [[0, 2.25], [3, 5]], bad=(2, 3)),
        _segmented_qpo(4, [[0, 4]], bad=(1, 2), bad_value=0),
    ],
    ids=["contiguous", "gap", "trailing", "partial_and_gap", "empty_segment"],
)
@pytest.mark.parametrize("rebin", [None, "rebin", "rebin_log"])
def test_phase_difference_uses_segments_of_spectrum(lc, rebin):
    """The phases come from the same segments as the cross spectrum: no data outside good time
    intervals, in incomplete segments, or in empty segments. Rebinning changes nothing."""
    cs = AveragedCrossspectrum(lc, lc, segment_size=1, norm="none", silent=True)
    if rebin == "rebin":
        cs = cs.rebin(2)
    elif rebin == "rebin_log":
        cs = cs.rebin_log(0.1)
    model = models.Lorentz1D(x_0=4) + models.Lorentz1D(x_0=8)

    psi, error = spec.get_mean_phase_difference(cs, model)

    np.testing.assert_allclose(psi, 0.3, atol=1e-6)
    np.testing.assert_allclose(error, 0, atol=1e-6)


def test_phase_difference_uses_gtis_of_spectrum():
    """The good time intervals given to the cross spectrum, and the segments that are empty only
    in the other band, also count when selecting the segments."""
    reference = _segmented_qpo(5, [[0, 5]], bad=(1, 2.5))
    subject = _segmented_qpo(5, [[0, 5]], bad=(1, 2), bad_value=0)
    model = models.Lorentz1D(x_0=4) + models.Lorentz1D(x_0=8)

    for gti in ([[0, 1], [2.5, 5]], [[0, 2], [2.5, 5]]):
        cs = AveragedCrossspectrum(
            subject, reference, segment_size=1, gti=gti, norm="none", silent=True
        )
        psi, error = spec.get_mean_phase_difference(cs, model)
        np.testing.assert_allclose(psi, 0.3, atol=1e-6)
        np.testing.assert_allclose(error, 0, atol=1e-6)


def test_phase_difference_without_light_curves():
    """Spectra that do not keep their light curves, such as those from events, raise an error."""
    events = EventList(np.arange(0.005, 4, 0.01), gti=[[0, 4]])
    cs = AveragedCrossspectrum(events, events, dt=1 / 64, segment_size=1, silent=True)
    model = models.Lorentz1D(x_0=4) + models.Lorentz1D(x_0=8)
    with pytest.raises(ValueError, match="two light curves"):
        spec.get_mean_phase_difference(cs, model)


def test_mean_phase_difference_is_global_minimum():
    """If the phase differences are widely spread, the sum of squared distances has many local
    minima. The mean must be the lowest one, for which the search of a single minimum failed."""
    psis = np.array([2.2, 1.4, 1.6, 3.1, 1.3, 3.1])
    time = (np.arange(psis.size * 64) + 0.5) / 64
    phase = 2 * np.pi * 4 * time
    counts = 10 + np.cos(phase) + 0.5 * np.cos(2 * phase - 2 * np.repeat(psis, 64))
    lc = Lightcurve(time, counts, dt=1 / 64, gti=[[0, psis.size]])
    cs = AveragedCrossspectrum(lc, lc, segment_size=1, norm="none", silent=True)
    model = models.Lorentz1D(x_0=4) + models.Lorentz1D(x_0=8)

    psi, _ = spec.get_mean_phase_difference(cs, model)

    grid = np.linspace(0, np.pi, 1001)
    lowest = min(spec.x_2_function(x, psis) for x in grid)
    assert spec.x_2_function(psi, psis) <= lowest + 1e-9


@pytest.mark.parametrize("n", [1, 2, 7, 300])
@pytest.mark.parametrize("width", [1e-7, 0.3, 10])
def test_circular_mean_against_grid(n, width):
    """The mean is never worse than the best point of a fine grid, for narrow and wide
    distributions. If all phases are rotated, also across the boundary at pi, so is the mean."""
    psis = np.random.default_rng(n).normal(3.1, width, n)
    mean = spec._circular_mean(psis)

    assert 0 <= mean <= np.pi
    lowest = min(spec.x_2_function(x, psis) for x in np.linspace(0, np.pi, 2001))
    assert spec.x_2_function(mean, psis) <= lowest + 1e-9
    rotated = spec._circular_mean(psis + 0.7)
    np.testing.assert_allclose(spec.psi_distance(rotated, mean + 0.7), 0, atol=1e-9)


def test_circular_mean_equal_minima():
    """With two equally good means, the same one is always returned, in any order of the input."""
    first = spec._circular_mean([0, np.pi / 2])
    assert np.isclose(spec.x_2_function(first, [0, np.pi / 2]), np.pi**2 / 8)
    assert spec._circular_mean([np.pi / 2, 0]) == first


@pytest.mark.parametrize("psis", [[], [0.1, np.nan], [np.inf]])
def test_circular_mean_invalid(psis):
    """Without phases, or with phases that are not finite, the mean raises an error."""
    with pytest.raises(ValueError, match="finite phase"):
        spec._circular_mean(psis)


def test_phase_lag_with_given_phase_difference():
    """A phase difference measured elsewhere, e.g. in the full energy band, replaces the one of
    the reference band, and does not change the lags. Light curves are then not needed."""
    lc = _segmented_qpo(4, [[0, 4]])
    cs = AveragedCrossspectrum(lc, lc, segment_size=1, norm="none", silent=True)
    model = models.Lorentz1D(x_0=4) + models.Lorentz1D(x_0=8)
    phi_1, phi_2, psi = spec.get_phase_lag(cs, model)
    cs.lc1 = cs.lc2 = None

    new_phi_1, new_phi_2, new_psi = spec.get_phase_lag(cs, model, mean_phase_difference=0.5)

    assert new_psi == 0.5
    np.testing.assert_allclose(new_phi_1, phi_1)
    np.testing.assert_allclose(new_phi_2 - phi_2, 2 * (0.5 - psi))


@pytest.mark.parametrize("shift", [-7, 7])
def test_delay_does_not_change_waveform(shift):
    """A pure delay moves the reconstructed waveform and does not change its shape. This is true
    for equation 3 of Ingram et al. (2016), but not for equation 8 of Ingram & van der Klis (2015)."""
    dt = 1 / 16
    time = (np.arange(512) + 0.5) * dt
    phase = 2 * np.pi * 0.25 * np.arange(512) * dt
    counts = spec.waveform(phase, 100, 0.12, 0.06, np.pi / 2, np.pi + 2 * 1.04)
    delayed = np.roll(counts, shift)
    cs = Crossspectrum(
        Lightcurve(time, delayed, dt=dt), Lightcurve(time, counts, dt=dt), norm="none"
    )
    model = models.Lorentz1D(x_0=0.25) + models.Lorentz1D(x_0=0.5)

    phi_1, phi_2, _ = spec.get_phase_lag(cs, model)

    np.testing.assert_allclose(spec.waveform(phase, 100, 0.12, 0.06, phi_1, phi_2), delayed)


def test_waveform_rms():
    """The standard deviation of the waveform, divided by its mean, is the fractional rms: the
    sum in quadrature of those of the two harmonics."""
    phase = 2 * np.pi * np.arange(128) / 128
    wave = spec.waveform(phase, 50, 0.12, 0.05, 0.3, 1.4)
    np.testing.assert_allclose(np.std(wave) / np.mean(wave), 0.13)


def test_mean_phase_difference_error_wide_scatter():
    """If the phase differences are widely spread, the error agrees with the scatter of the mean in
    many simulations. The formula used in the literature, still available, gives less than half."""
    rng = np.random.default_rng(76)
    n_seg = 100
    means = [spec._circular_mean(rng.normal(1.5, 0.85, n_seg)) for _ in range(1000)]
    real_scatter = np.sqrt(np.mean(spec.psi_distance(1.5, np.array(means)) ** 2))

    time = (np.arange(n_seg * 64) + 0.5) / 64
    phase = 2 * np.pi * 4 * time
    model = models.Lorentz1D(x_0=4) + models.Lorentz1D(x_0=8)
    errors, formula = [], []
    for _ in range(20):
        psi = np.repeat(rng.normal(1.5, 0.85, n_seg), 64)
        counts = 10 + np.cos(phase) + 0.5 * np.cos(2 * phase - 2 * psi)
        lc = Lightcurve(time, counts, dt=1 / 64, gti=[[0, n_seg]])
        cs = AveragedCrossspectrum(lc, lc, segment_size=1, norm="none", silent=True)
        errors.append(spec.get_mean_phase_difference(cs, model, n_bootstrap=300)[1])
        formula.append(spec.get_mean_phase_difference(cs, model, n_bootstrap=0)[1])

    np.testing.assert_allclose(np.median(errors), real_scatter, rtol=0.25)
    assert np.median(formula) < 0.5 * real_scatter
    # The same data always give the same error
    assert spec.get_mean_phase_difference(cs, model, n_bootstrap=300)[1] == errors[-1]


def test_psi_distance():
    """Phase differences repeat every pi, so the distance is never above pi / 2."""
    dist = spec.psi_distance(0.1, np.array([0.1, 1.1, 3.1, 0.1 + np.pi, -0.4]))
    np.testing.assert_allclose(dist, [0, 1, np.pi - 3, 0, 0.5], atol=1e-12)


def test_get_new_df():
    np.random.seed(150)

    amplitude_0 = 200.0
    amplitude_1 = 100.0
    amplitude_2 = 50.0

    x_0_0 = 0.5
    x_0_1 = 2.0
    x_0_2 = 7.5

    fwhm_0 = 0.1
    fwhm_1 = 1.0
    fwhm_2 = 0.5

    whitenoise = 100.0

    model = (
        models.Lorentz1D(amplitude_0, x_0_0, fwhm_0)
        + models.Lorentz1D(amplitude_1, x_0_1, fwhm_1)
        + models.Lorentz1D(amplitude_2, x_0_2, fwhm_2)
        + models.Const1D(whitenoise)
    )

    freq = np.linspace(0.01, 10.0, 1000)
    p = model(freq)
    noise = np.random.exponential(size=len(freq))

    power = p * noise
    cs = Crossspectrum()
    cs.freq = freq
    cs.power = power
    cs.df = cs.freq[1] - cs.freq[0]
    cs.n = len(freq)
    cs.m = 1

    assert np.isclose(cs.df, spec.get_new_df(cs, cs.n), rtol=0.001)


def test_waveform():
    mu = 1
    avg_sigma_1 = 1
    avg_sigma_2 = 2
    cap_phi_1 = np.pi / 2
    cap_phi_2 = np.pi / 2
    x = np.linspace(0, 2 * 2 * np.pi, 100)

    y1 = spec.waveform(x, mu, avg_sigma_1, avg_sigma_2, cap_phi_1, cap_phi_2)
    y2 = mu * (
        1
        + np.sqrt(2)
        * (avg_sigma_1 * np.cos(x - cap_phi_1) + avg_sigma_2 * np.cos(2 * x - cap_phi_2))
    )

    assert np.allclose(y1, y2)


@pytest.mark.parametrize("psi", [0.3, 0.8, 1.5, 2.5])
def test_waveform_from_measured_phases(psi):
    """The waveform built from the measured phases is the simulated one, and not its mirror
    image in time."""
    phi_1 = np.pi / 2
    phi_2 = 2 * (phi_1 + psi)
    phase = 2 * np.pi * np.arange(128) / 32
    lc = Lightcurve(
        np.arange(128) / 64, spec.waveform(phase, 100, 0.2, 0.1, phi_1, phi_2), dt=1 / 64
    )
    model = models.Lorentz1D(x_0=2) + models.Lorentz1D(x_0=4)

    phases = spec.get_phase_lag(Crossspectrum(lc, lc, norm="none"), model)[:2]

    np.testing.assert_allclose(spec.waveform(phase, 100, 0.2, 0.1, *phases), lc.counts, rtol=1e-6)


def test_x_2_function():
    a = [-1.5, -1, 0, 1, 1.5]
    y1 = spec.x_2_function(0, a)
    y2 = np.sum(np.array(a) ** 2)
    assert np.allclose(y1, y2)


def test_compute_rms():
    np.random.seed(150)

    amplitude_0 = 200.0
    amplitude_1 = 100.0
    amplitude_2 = 50.0

    x_0_0 = 0.5
    x_0_1 = 2.0
    x_0_2 = 7.5

    fwhm_0 = 0.1
    fwhm_1 = 1.0
    fwhm_2 = 0.5

    whitenoise = 100.0

    model = (
        models.Lorentz1D(amplitude_0, x_0_0, fwhm_0)
        + models.Lorentz1D(amplitude_1, x_0_1, fwhm_1)
        + models.Lorentz1D(amplitude_2, x_0_2, fwhm_2)
        + models.Const1D(whitenoise)
    )

    freq = np.linspace(-10.0, 10.0, 1000)
    p = model(freq)
    noise = np.random.exponential(size=len(freq))

    power = p * noise
    cs = Crossspectrum()
    cs.freq = freq
    cs.power = power
    cs.df = cs.freq[1] - cs.freq[0]
    cs.n = len(freq)
    cs.m = 1

    rms = np.sqrt(np.sum(model(cs.freq) * cs.df)).mean()

    assert rms == spec.compute_rms(cs, model, criteria="all")

    rms_pos = np.sqrt(np.sum(model(cs.freq[cs.freq > 0]) * cs.df)).mean()

    assert rms_pos == spec.compute_rms(cs, model, criteria="posfreq")

    optimal_filter = Window1D(model)
    optimal_filter_freq = optimal_filter(cs.freq)
    filtered_cs_power = optimal_filter_freq * np.abs(model(cs.freq))

    rms = np.sqrt(np.sum(filtered_cs_power * cs.df)).mean()
    assert rms == spec.compute_rms(cs, model, criteria="window")

    with pytest.raises(ValueError):
        spec.compute_rms(cs, model, criteria="filter")
