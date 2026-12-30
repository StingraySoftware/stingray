import numpy as np
import pytest
from stingray.pulse.accelsearch import accelsearch, create_responses, _create_responses
from stingray.pulse.accelsearch import convolve
from stingray.utils import HAS_NUMBA


np.random.seed(235425899)


def test_create_responses_old_name_warns_and_matches():
    """The old private name still returns the same responses, with a DeprecationWarning.

    A zero acceleration gives the integer 0 as its response (no convolution).
    """
    z = np.array([-2.0, 0.0, 1.5])
    new = create_responses(z)
    with pytest.warns(DeprecationWarning):
        old = _create_responses(z)
    assert len(new) == len(old) == 3
    assert np.size(new[1]) == 1
    for a, b in zip(new, old):
        assert np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("mode", ["ols", "scipy"])
def test_convolve_matches_numpy(mode):
    """The two methods for the convolution give the same result as the direct sum of NumPy."""
    rng = np.random.default_rng(1217)
    a = rng.normal(size=200) + 1j * rng.normal(size=200)
    b = rng.normal(size=11) + 1j * rng.normal(size=11)
    assert np.allclose(convolve(a, b, mode=mode), np.convolve(a, b, mode="same"))


def test_accelsearch_no_false_detections_close_to_zero_frequency():
    """The total number of counts does not leak into the lowest frequencies.

    With the default ``fmin`` and ``zmax``, 64 s of Poisson noise gave hundreds of candidates.
    """
    rng = np.random.default_rng(64)
    times = np.arange(0, 64, 1 / 64) + 1 / 128
    counts = rng.poisson(100 / 64, times.size)
    table = accelsearch(times, counts, nproc=1, det_p_value=1e-5)
    assert len(table) == 0


def test_accelsearch_finds_slow_pulsations():
    """A pulsation of only 40 cycles is the best candidate, not the zero frequency."""
    rng = np.random.default_rng(40)
    length = 2048
    times = np.arange(0, length, 1 / 4) + 1 / 8
    freq, fdot = 40 / length, 8 / length**2
    counts = rng.poisson(5 * (1 + 0.2 * np.cos(2 * np.pi * phase(times, freq, fdot))))
    table = accelsearch(times, counts, fmin=0.003, zmax=20, nproc=1)
    best = np.argmax(table["power"])
    assert np.isclose(table["frequency"][best], freq, atol=2 / length)
    assert np.isclose(table["fdot"][best], fdot, atol=3 / length**2)


def test_accelsearch_single_gti_shorter_than_light_curve():
    """A bright constant source, padded with zeros outside its only GTI, gives no candidates.

    The zeros used to stay there, and the step at the borders of the GTI looked like a signal.
    """
    length, dt = 256, 1 / 16
    times = np.arange(-length / 2, 1.5 * length, dt) + dt / 2
    in_gti = (times > 0) & (times < length)
    counts = np.where(in_gti, np.random.default_rng(1).poisson(200, times.size), 0)

    table = accelsearch(times, counts, gti=[[0, length]], fmin=0.02, fmax=5, zmax=0, nproc=1)
    assert len(table) == 0


@pytest.mark.filterwarnings("ignore:Data contain multiple GTIs")
@pytest.mark.parametrize("gti", [[[0, 512]], [[0, 246], [266, 512]]])
def test_accelsearch_time_is_the_reference_of_the_frequency(gti):
    """With padded data, the frequency of a drifting signal is right at the time in the table."""
    length, dt, freq, z = 512, 1 / 16, 1.0, -16
    fdot = z / (2 * length) ** 2
    times = np.arange(-length / 2, 1.5 * length, dt) + dt / 2
    in_gti = np.any([(times > start) & (times < stop) for start, stop in gti], axis=0)
    signal = 100 * (1 + 0.3 * np.cos(2 * np.pi * phase(times, freq, fdot)))

    table = accelsearch(
        times, np.where(in_gti, signal, 0), gti=gti, fmin=0.5, fmax=1.5, zmax=20, nproc=1
    )
    best = table[np.argmax(table["power"])]
    assert np.isclose(best["fdot"], fdot, atol=1.1 / (2 * length) ** 2)
    assert np.isclose(best["frequency"], freq + fdot * best["time"], atol=0.6 / length)


@pytest.mark.filterwarnings("ignore:Data contain multiple GTIs")
@pytest.mark.parametrize("gti", [[[0, 256]], [[0, 100], [110, 256]]])
def test_accelsearch_photons_outside_gtis_do_not_change_the_power(gti):
    """Only the photons inside the GTIs count for the power, also if there are others outside."""
    dt, amplitude = 1 / 16, 0.2
    times = np.arange(0, 1024, dt) + dt / 2
    in_gti = np.any([(times > start) & (times < stop) for start, stop in gti], axis=0)
    signal = 10 * (1 + amplitude * np.cos(2 * np.pi * times))

    table = accelsearch(times, signal, gti=gti, fmin=0.9, fmax=1.1, zmax=0, nproc=1)
    # Leahy power of a sinusoid without noise
    expected_power = np.sum(signal[in_gti]) * amplitude**2 / 2
    assert np.isclose(np.max(table["power"]), expected_power, rtol=0.03)


def test_accelsearch_no_data_in_gti_fails():
    """GTIs that do not overlap the data give a clear error, not a search on invalid numbers."""
    times = np.arange(0, 16, 1 / 16)
    with pytest.raises(ValueError, match="No data inside the good time intervals"):
        accelsearch(times, np.ones_like(times), gti=[[100, 200]], zmax=0, nproc=1)


def test_accelsearch_gaps_with_integer_counts():
    """Integer and floating-point counts give the same candidates, and the input does not change."""
    rng = np.random.default_rng(3)
    length = 2048
    times = np.arange(0, length, 1 / 16) + 1 / 32
    gti = np.array([[0, 500], [700, 1200], [1400, length]])
    in_gti = np.any([(times > start) & (times < stop) for start, stop in gti], axis=0)
    # On average, 0.6 counts per bin: as an integer, this mean would be 0.
    lam = 0.6 * (1 + 0.3 * np.cos(2 * np.pi * phase(times, 0.02)))
    counts = np.where(in_gti, rng.poisson(lam), 0)
    counts_float = counts.astype(float)

    tables = []
    for signal in (counts, counts_float):
        original = signal.copy()
        with pytest.warns(UserWarning, match="Data contain multiple GTIs."):
            table = accelsearch(times, signal, gti=gti, fmin=0.003, zmax=5, nproc=1)
        assert np.array_equal(signal, original)
        tables.append(table)

    assert len(tables[0]) == len(tables[1]) > 0
    for col in ("frequency", "fdot", "power"):
        assert np.allclose(tables[0][col], tables[1][col])


@pytest.mark.parametrize("z", [-20.0, -3.0, 3.0, 20.0])
def test_create_responses_matches_numerical_integral(z):
    """The response is the Fourier transform of a drifting signal, for both signs of the drift.

    The sign of one term was wrong for positive accelerations. The global phase is free, because
    it does not change the powers.
    """
    response = create_responses([z])[0]
    bins = np.arange(response.size) - response.size // 2
    x = (np.arange(20000) + 0.5) / 20000
    expected = np.array([np.mean(np.exp(-2j * np.pi * (q * x + 0.5 * z * x**2))) for q in bins])

    global_phase = np.vdot(response, expected)
    global_phase /= np.abs(global_phase)
    assert np.allclose(response * global_phase, expected, atol=1e-6)


@pytest.mark.parametrize("z", [-8, 8])
def test_accelsearch_recovers_power_for_both_signs_of_fdot(z):
    """Signals with increasing and decreasing frequency are found with their full power."""
    length = 512
    times = np.arange(0, length, 1 / 16) + 1 / 32
    freq, fdot, amplitude, mean = 1.0, z / length**2, 0.2, 10
    signal = mean * (1 + amplitude * np.cos(2 * np.pi * phase(times, freq, fdot)))
    table = accelsearch(times, signal, fmin=0.5, fmax=1.5, zmax=10, nproc=1)
    best = np.argmax(table["power"])
    # Leahy power of a sinusoid without noise
    expected_power = np.sum(signal) * amplitude**2 / 2
    assert np.isclose(table["power"][best], expected_power, rtol=0.03)
    assert np.isclose(table["frequency"][best], freq, atol=0.1 / length)
    assert np.isclose(table["fdot"][best], fdot, atol=0.1 / length**2)


def phase(time, freq, fdot=0.0):
    return time * freq + 0.5 * time**2 * fdot


def pulsar(phase, amplitude=1, pf=1):
    mean = amplitude * (1 - pf / 2)
    TWOPI = np.pi * 2
    return mean + 0.5 * amplitude * pf * np.sin(TWOPI * phase)


@pytest.mark.slow
class TestAccelsearch(object):
    """Unit tests for the stingray.pulse.search module."""

    @classmethod
    def setup_class(cls):
        cls.freq = 3.3456
        cls.fdot = 5e-8
        cls.tstart = 0
        cls.tstop = 10000
        cls.dt = 1 / cls.freq / 5.11
        cls.df = 1 / cls.tstop
        cls.dfdot = 1 / cls.tstop**2

        cls.times = np.arange(cls.tstart, cls.tstop, cls.dt)
        cls.phases = phase(cls.times, cls.freq, cls.fdot)
        cls.signal = pulsar(cls.phases)

        cls.phases_neg = phase(cls.times, cls.freq, -cls.fdot)
        cls.signal_neg = pulsar(cls.phases_neg)

        cls.noisy = np.random.uniform(cls.signal, 0.1)
        cls.noisy_neg = np.random.uniform(cls.signal_neg, 0.1)
        cls.rescale_fdot = 10 ** (-int(np.log10(cls.fdot)) + 1)

    def test_prepare(self):
        pass

    @pytest.mark.parametrize("kind", [float, np.longdouble])
    def test_create_response_types(self, kind):
        z = np.array([-1, 0, 1], dtype=kind)
        zint = np.array([-1, 0, 1], dtype=int)

        rs = create_responses(z)
        rints = create_responses(zint)
        for r, rint in zip(rs, rints):
            assert np.allclose(r, rint)

    def test_signal(self):
        candidate_table = accelsearch(
            self.times,
            self.signal,
            zmax=10,
            candidate_file="bubu.csv",
            delta_z=0.5,
            gti=[[self.tstart, self.tstop]],
            debug=True,
            interbin=True,
            nproc=1,
        )
        best = np.argmax(candidate_table["power"])
        assert np.isclose(candidate_table["frequency"][best], self.freq, atol=5 * self.df)

        print(candidate_table["fdot"][best] * self.rescale_fdot, self.fdot * self.rescale_fdot)

        assert np.isclose(
            candidate_table["fdot"][best] * self.rescale_fdot,
            self.fdot * self.rescale_fdot,
            atol=2 * self.dfdot * self.rescale_fdot,
        )

    def test_signal_neg_fdot(self):
        candidate_table = accelsearch(
            self.times, self.signal_neg, zmax=10, candidate_file="bubu.csv", delta_z=0.5, nproc=1
        )
        best = np.argmax(candidate_table["power"])
        assert np.isclose(candidate_table["frequency"][best], self.freq, atol=5 * self.df)

        assert np.isclose(
            candidate_table["fdot"][best] * self.rescale_fdot,
            -self.fdot * self.rescale_fdot,
            atol=2 * self.dfdot * self.rescale_fdot,
        )

    def test_noisy(self):
        candidate_table = accelsearch(
            self.times, self.noisy, zmax=10, candidate_file="bubu.csv", delta_z=0.5, nproc=1
        )
        best = np.argmax(candidate_table["power"])
        assert np.isclose(candidate_table["frequency"][best], self.freq, atol=5 * self.df)

        assert np.isclose(
            candidate_table["fdot"][best] * self.rescale_fdot,
            self.fdot * self.rescale_fdot,
            atol=2 * self.dfdot * self.rescale_fdot,
        )

    def test_noisy_neg_fdot(self):
        candidate_table = accelsearch(
            self.times, self.noisy_neg, zmax=10, candidate_file="bubu.csv", delta_z=0.5, nproc=1
        )
        best = np.argmax(candidate_table["power"])
        assert np.isclose(candidate_table["frequency"][best], self.freq, atol=5 * self.df)

        assert np.isclose(
            candidate_table["fdot"][best] * self.rescale_fdot,
            -self.fdot * self.rescale_fdot,
            atol=2 * self.dfdot * self.rescale_fdot,
        )

    def test_signal_with_gaps(self):
        with pytest.warns(UserWarning, match="Data contain multiple GTIs."):
            candidate_table = accelsearch(
                self.times,
                self.signal,
                zmax=10,
                candidate_file="bubu.csv",
                delta_z=0.5,
                gti=[[self.tstart, self.tstart + 10], [self.tstart + 20, self.tstop]],
                debug=True,
                interbin=True,
                nproc=1,
            )
        best = np.argmax(candidate_table["power"])
        assert np.isclose(candidate_table["frequency"][best], self.freq, atol=5 * self.df)

        print(candidate_table["fdot"][best] * self.rescale_fdot, self.fdot * self.rescale_fdot)

        assert np.isclose(
            candidate_table["fdot"][best] * self.rescale_fdot,
            self.fdot * self.rescale_fdot,
            atol=2 * self.dfdot * self.rescale_fdot,
        )
