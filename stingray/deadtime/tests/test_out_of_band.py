"""Dead-time unmixing when the two bands do not hold all the events that cause dead time.

Every event causes dead time, so the bands of interest are mixed with everything else
the detector records: other energies, other parts of the detector, and events that never
reach the cleaned event file. The correction of each band then needs the Fourier
amplitude of the *total* light curve, not of the other band.
"""

import numpy as np
import pytest

from stingray import EventList
from stingray.deadtime.crosstalk import (
    cross_module_lag_errors,
    module_fourier_amplitudes,
    unmix_amplitudes,
    unmix_band_amplitude,
)
from stingray.deadtime.model import deadtime_response
from stingray.filters import filter_for_deadtime

NORMS = ["none", "leahy", "frac"]
DEAD_TIME = 2.5e-3

# Amplitude units of a band with mean rate m, up to factors common to all bands.
SCALE = {"none": lambda m: 1.0, "leahy": lambda m: 1 / np.sqrt(m), "frac": lambda m: 1 / m}


@pytest.mark.parametrize("dead_time", [None, DEAD_TIME])
@pytest.mark.parametrize("norm", NORMS)
def test_band_unmixing_with_a_two_band_total_is_the_two_band_unmixing(norm, dead_time):
    """When the total is just band 1 + band 2, correcting each band from the total must
    give exactly what the two-band matrix gives, so the new path extends the old one."""
    rng = np.random.default_rng(21)
    nfreq = 30
    freq = np.linspace(0.5, 2 / DEAD_TIME, nfreq)
    f_live, n1, n2 = 0.45, 300.0, 1700.0
    raw1, raw2 = (rng.normal(size=nfreq) + 1j * rng.normal(size=nfreq) for _ in "12")
    x1, x2 = raw1 * SCALE[norm](n1), raw2 * SCALE[norm](n2)
    total = (raw1 + raw2) * SCALE[norm](n1 + n2)
    options = dict(norm=norm, dead_time=dead_time, freq=freq if dead_time else None)

    expected = unmix_amplitudes(x1, x2, f_live, n1 / (n1 + n2), **options)
    got = [
        unmix_band_amplitude(x, total, f_live, n / (n1 + n2), **options)
        for x, n in ((x1, n1), (x2, n2))
    ]
    assert np.allclose(got[0], expected[0])
    assert np.allclose(got[1], expected[1])


@pytest.mark.parametrize("missing", ["steady", "like_source"])
@pytest.mark.parametrize("dead_time", [None, DEAD_TIME])
@pytest.mark.parametrize("norm", NORMS)
def test_band_unmixing_inverts_the_dead_time_equation_with_a_third_band(norm, dead_time, missing):
    """A third band causes dead time but is absent from the total (rejected events, shield
    vetoes). If it is steady, or varies like the rest of the source, the two bands are
    still recovered exactly from the linearised dead-time equation, written out here."""
    rng = np.random.default_rng(22)
    nfreq = 25
    freq = np.linspace(0.5, 2 / DEAD_TIME, nfreq)
    f_live = 0.5
    p = np.array([0.15, 0.55, 0.30])
    w = (1 - f_live) / f_live * (1 if dead_time is None else deadtime_response(freq, dead_time))
    big_a = w / (1 + w)

    dr1, dr2 = (rng.normal(size=nfreq) + 1j * rng.normal(size=nfreq) for _ in "12")
    dr3 = np.zeros(nfreq) if missing == "steady" else p[2] / (p[0] + p[1]) * (dr1 + dr2)
    true = [dr1, dr2, dr3]
    total_true = sum(true)
    # delta m_i = f_live (delta r_i - A(f) p_i sum_j delta r_j), Bachetti et al. (in prep.)
    meas = [f_live * (dr - big_a * pi * total_true) for dr, pi in zip(true, p)]
    mean = f_live * p  # detected mean rates, in units of the incident total

    x = [dm * SCALE[norm](m) for dm, m in zip(meas, mean)]
    x_total = (meas[0] + meas[1]) * SCALE[norm](mean[0] + mean[1])
    options = dict(norm=norm, dead_time=dead_time, freq=freq if dead_time else None)

    for i in (0, 1):
        got = unmix_band_amplitude(
            x[i], x_total, f_live, p[i], total_fraction=p[0] + p[1], missing=missing, **options
        )
        assert np.allclose(got, f_live * true[i] * SCALE[norm](mean[i]))

    if missing == "steady" and dead_time is None:
        # The two-band matrix with renormalised fractions is not a fix
        two_band = unmix_amplitudes(x[0], x[1], f_live, p[0] / (p[0] + p[1]), **options)
        expected = f_live * true[0] * SCALE[norm](mean[0])
        assert np.median(np.abs(two_band[0] / expected - 1)) > 0.05


def test_module_amplitudes_with_a_total_give_fractions_of_the_total():
    """Given the total light curve, the band fractions refer to it and no longer add up to
    one, and its amplitude comes out normalised by its own counts."""
    length, dt, segment_size = 64.0, 1 / 64, 8.0
    rng = np.random.default_rng(23)
    gti = [[0, length]]
    events = [np.sort(rng.uniform(0, length, rng.poisson(r * length))) for r in (60, 90, 50)]
    soft, hard = (EventList(t, gti=gti) for t in events[:2])
    total = EventList(np.sort(np.concatenate(events)), gti=gti)

    amp = module_fourier_amplitudes(soft, hard, segment_size, dt=dt, total=total)
    plain = module_fourier_amplitudes(total, total, segment_size, dt=dt)

    edges = np.arange(0, length + segment_size, segment_size)
    n1, n2, nt = (np.histogram(t, bins=edges)[0] for t in (events[0], events[1], total.time))
    assert np.allclose(amp.band_fraction, n1 / nt)
    assert np.allclose(amp.band_fraction2, n2 / nt)
    assert np.allclose(amp.total_amplitude, plain.amplitude1)

    two_band = module_fourier_amplitudes(soft, hard, segment_size, dt=dt)
    assert np.allclose(two_band.band_fraction + two_band.band_fraction2, 1)


def _module_with_a_steady_third_band(rng, length, dt, rate, p, phase, frequency, amplitude):
    """One detector: two bands sharing a lagged sinusoid and a steady third band, through
    dead time. The third band is then thrown away, as rejected events are.

    Returns the two bands, their sum, the live time fraction and the fraction of the
    detected events that the sum holds.
    """
    t = np.arange(0, length, dt)
    curves = (
        1 + amplitude * np.sin(2 * np.pi * frequency * t),
        1 + amplitude * np.sin(2 * np.pi * frequency * t - phase),
        np.ones_like(t),
    )
    times, labels = [], []
    for label, (fraction, curve) in enumerate(zip(p, curves)):
        counts = rng.poisson(rate * fraction * dt * curve)
        times.append(np.repeat(t, counts) + rng.uniform(0, dt, counts.sum()))
        labels.append(np.full(counts.sum(), label))
    merged, label = np.concatenate(times), np.concatenate(labels)
    order = np.argsort(merged)
    merged, label = merged[order], label[order]
    kept = np.isin(merged, filter_for_deadtime(merged, DEAD_TIME))

    gti = [[0, length]]
    clean = kept & (label < 2)
    return (
        EventList(merged[kept & (label == 0)], gti=gti),
        EventList(merged[kept & (label == 1)], gti=gti),
        EventList(merged[clean], gti=gti),
        kept.mean(),
        clean.sum() / kept.sum(),
    )


def test_unmixing_recovers_a_lag_with_events_missing_from_the_data():
    """Simulated events, f_live = 0.5, 30% of the events steady and dropped after dead
    time. With the total, the live time fraction and the fraction of the detected events
    that the data hold, the lag comes back (0.47-0.51 rad for 0.5 over eight seeds); the
    two-band matrix with renormalised fractions gives 0.36-0.39."""
    length, dt, rate = 1024.0, 1 / 256, 400.0
    phase, frequency, p = 0.5, 4.0, (0.25, 0.45, 0.30)
    rng = np.random.default_rng(24)
    kwargs = dict(
        length=length, dt=dt, rate=rate, p=p, phase=phase, frequency=frequency, amplitude=0.5
    )

    corrected, two_band = [], []
    for _ in "AB":
        soft, hard, total, f_live, total_fraction = _module_with_a_steady_third_band(rng, **kwargs)
        amp = module_fourier_amplitudes(soft, hard, 8.0, dt=dt, total=total)
        corrected.append(
            [
                unmix_band_amplitude(
                    x, amp.total_amplitude, f_live, frac * total_fraction, total_fraction
                )
                for x, frac in (
                    (amp.amplitude1, amp.band_fraction),
                    (amp.amplitude2, amp.band_fraction2),
                )
            ]
        )
        two_band.append(unmix_amplitudes(amp.amplitude1, amp.amplitude2, f_live, amp.band_fraction))

    peak = np.argmin(np.abs(amp.freq - frequency))
    lag, lag_two_band = (
        -cross_module_lag_errors(*[[x[peak] for x in det] for det in dets]).phase_lag
        for dets in (corrected, two_band)
    )
    assert lag == pytest.approx(phase, rel=0.1)
    assert lag_two_band < 0.85 * phase
