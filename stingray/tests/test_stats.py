import pytest
import numpy as np
from collections.abc import Iterable
from scipy import stats
from stingray.stats import (
    p_single_trial_from_p_multitrial,
    p_multitrial_from_single_trial,
    fold_detection_level,
    phase_dispersion_detection_level,
    z2_n_detection_level,
    fold_profile_probability,
    phase_dispersion_probability,
    z2_n_probability,
    equivalent_gaussian_Nsigma_from_logp,
    chi2_logp,
    fold_profile_logprobability,
    phase_dispersion_logprobability,
    z2_n_logprobability,
    htest_detection_level,
    htest_probability,
    htest_logprobability,
    power_upper_limit,
    amplitude_upper_limit,
    power_confidence_limits,
    signal_power_interval,
)


@pytest.mark.parametrize("ntrial", [1, 10, 100, 1000, 10000, 100000])
def test_p_single_from_multi(ntrial):
    epsilon_1 = 0.00000001
    epsilon_n = p_multitrial_from_single_trial(epsilon_1, ntrial)
    epsilon_1_corr = p_single_trial_from_p_multitrial(epsilon_n, ntrial)

    assert np.isclose(epsilon_1_corr, epsilon_1, rtol=1e-2)


def test_p_single_from_multi_fails():
    epsilon_n = 1
    with pytest.warns(UserWarning) as record:
        p1 = p_single_trial_from_p_multitrial(epsilon_n, 1000)

    assert np.any(
        ["Multi-trial probability is very close to 1" in r.message.args[0] for r in record]
    )
    assert np.isnan(p1)


def test_fold_detection_level():
    """Test pulse phase calculation, frequency only."""
    np.testing.assert_almost_equal(fold_detection_level(16, 0.01), 30.577914166892498)
    epsilon_corr = p_single_trial_from_p_multitrial(0.01, 2)
    np.testing.assert_almost_equal(
        fold_detection_level(16, 0.01, ntrial=2), fold_detection_level(16, epsilon_corr)
    )


def test_pdm_detection_level():
    """Test pulse phase calculation, frequency only."""
    nsamples = 10000
    nbin = 32
    beta_ppf = 0.9947853493529972
    np.testing.assert_almost_equal(phase_dispersion_detection_level(nsamples, nbin), beta_ppf)
    epsilon_corr = p_single_trial_from_p_multitrial(0.01, 2)
    np.testing.assert_almost_equal(
        phase_dispersion_detection_level(nsamples, nbin, 0.01, ntrial=2),
        phase_dispersion_detection_level(nsamples, nbin, epsilon_corr),
    )


def test_zn_detection_level():
    np.testing.assert_almost_equal(z2_n_detection_level(2), 13.276704135987625)
    epsilon_corr = p_single_trial_from_p_multitrial(0.01, 2)
    np.testing.assert_almost_equal(
        z2_n_detection_level(4, 0.01, ntrial=2), z2_n_detection_level(4, epsilon_corr)
    )


def test_zn_detection_level_is_one_sided():
    """Noise exceeds the detection level as often as requested, not half of the times."""
    rng = np.random.default_rng(76)
    nphot = 200
    phases = rng.uniform(0, 2 * np.pi, (10000, nphot))
    z2 = 2 / nphot * (np.cos(phases).sum(axis=1) ** 2 + np.sin(phases).sum(axis=1) ** 2)
    assert np.isclose(np.mean(z2 > z2_n_detection_level(1, epsilon=0.1)), 0.1, atol=0.015)


def test_htest_detection_level():
    """H-test detection level matches -ln(epsilon)/0.4 and multi-trial correction."""
    np.testing.assert_almost_equal(htest_detection_level(0.01), -np.log(0.01) / 0.4)
    epsilon_corr = p_single_trial_from_p_multitrial(0.01, 2)
    np.testing.assert_almost_equal(
        htest_detection_level(0.01, ntrial=2), htest_detection_level(epsilon_corr)
    )


@pytest.mark.parametrize("ntrial", [1, 10, 100, 1000, 100000])
def test_fold_probability(ntrial):
    detlev = fold_detection_level(16, 0.1, ntrial=ntrial)
    np.testing.assert_almost_equal(fold_profile_probability(detlev, 16, ntrial=ntrial), 0.1)


@pytest.mark.parametrize("ntrial", [1, 10, 100, 1000, 100000])
def test_pdm_probability(ntrial):
    nsamples = 10000
    nbin = 32
    detec_level = 0.01
    detlev = phase_dispersion_detection_level(nsamples, nbin, epsilon=detec_level, ntrial=ntrial)
    np.testing.assert_almost_equal(
        phase_dispersion_probability(detlev, nsamples, nbin, ntrial=ntrial), detec_level
    )


@pytest.mark.parametrize("ntrial", [1, 10, 100, 1000, 100000])
def test_zn_probability(ntrial):
    detlev = z2_n_detection_level(2, 0.1, ntrial=ntrial)
    np.testing.assert_almost_equal(z2_n_probability(detlev, 2, ntrial=ntrial), 0.1)


@pytest.mark.parametrize("ntrial", [1, 10, 100, 1000, 100000])
def test_htest_probability(ntrial):
    """H-test probability and log-probability invert htest_detection_level across ntrial."""
    detlev = htest_detection_level(0.1, ntrial=ntrial)
    np.testing.assert_almost_equal(htest_probability(detlev, ntrial=ntrial), 0.1)
    np.testing.assert_almost_equal(htest_logprobability(detlev, ntrial=ntrial), np.log(0.1))


def ncx2_ppf(xs, n=1, c=0.99, summed_flag=True):
    if isinstance(xs, Iterable):
        return [ncx2_ppf(x, n, c, summed_flag) for x in xs]
    if not summed_flag:
        xs = xs * n
    rv = stats.ncx2(2 * n, xs)
    val = rv.ppf(1 - c)
    if not summed_flag:
        val = val / n
    return val


class TestClassicalSignificances(object):
    def test_equivalent_Nsigma_logp(self):
        pvalues = [
            0.15865525393145707,
            0.0013498980316301035,
            9.865877004244794e-10,
            6.661338147750939e-16,
            3.09e-138,
        ]
        log_pvalues = np.log(np.array(pvalues))
        sigmas = np.array([1, 3, 6, 8, 25])
        # Single number
        assert np.isclose(
            equivalent_gaussian_Nsigma_from_logp(log_pvalues[0]), sigmas[0], atol=0.01
        )
        # Array
        assert np.allclose(equivalent_gaussian_Nsigma_from_logp(log_pvalues), sigmas, atol=0.01)

    def test_chi2_logp(self):
        chi2 = 31
        # Test check on dof
        with pytest.raises(ValueError) as excinfo:
            chi2_logp(chi2, 1)
        message = str(excinfo.value)
        assert "The number of degrees of freedom cannot be < 2" in message

        # Test that approximate function works as expected. chi2 / dof > 15,
        # but small and safe number in order to compare to scipy.stats
        assert np.isclose(chi2_logp(chi2, 2), stats.chi2.logsf(chi2, 2), atol=0.1)
        chi2 = np.array([5, 32])
        assert np.allclose(chi2_logp(chi2, 2), stats.chi2.logsf(chi2, 2), atol=0.1)

    @pytest.mark.parametrize("nbin", [8, 16, 23, 72])
    def test_compare_fold_logprob_with_prob(self, nbin):
        stat = np.random.uniform(5, 200, 5)
        logp = fold_profile_logprobability(stat, nbin)
        p = fold_profile_probability(stat, nbin)
        assert np.allclose(logp, np.log(p))

    @pytest.mark.parametrize("nbin", [8, 16, 23, 72])
    def test_compare_pdm_logprob_with_prob(self, nbin):
        nsamples = 10000
        stat = np.random.uniform(5, 200, 5)
        logp = phase_dispersion_logprobability(stat, nsamples, nbin)
        p = phase_dispersion_probability(stat, nsamples, nbin)
        assert np.allclose(logp, np.log(p))

    @pytest.mark.parametrize("n", [2, 16, 23, 72])
    def test_compare_z2n_logprob_with_prob(self, n):
        stat = np.random.uniform(5, 200, 5)
        logp = z2_n_logprobability(stat, n=n)
        p = z2_n_probability(stat, n=n)
        assert np.allclose(logp, np.log(p))

    def test_compare_htest_logprob_with_prob(self):
        """htest_logprobability equals the natural log of htest_probability."""
        rng = np.random.default_rng(0)
        stat = rng.uniform(5, 200, 5)
        logp = htest_logprobability(stat)
        p = htest_probability(stat)
        assert np.allclose(logp, np.log(p))

    def test_power_upper_limit(self):
        # Use example from Vaughan+94
        assert np.isclose(power_upper_limit(40, 1, 0.99), 75, rtol=0.1)

    def test_amplitude_upper_limit(self):
        # The measured power is much lower than the expected noise level
        # (100 vs ~200 for n=100). The upper limit should be 0.
        assert np.isclose(
            amplitude_upper_limit(
                100, 100000, n=100, c=0.95, fft_corr=False, nyq_ratio=0.01, summed_flag=True
            ),
            0.0,
            atol=1e-4,
        )

    def test_amplitude_upper_limit_averaging(self):
        assert np.isclose(
            amplitude_upper_limit(
                100, 100000, n=100, c=0.95, fft_corr=False, nyq_ratio=0.01, summed_flag=False
            ),
            0.045,
            rtol=0.1,
        )

    def test_power_upper_limit_averaging(self):
        assert np.isclose(power_upper_limit(100, 10, 0.997, summed_flag=False), 115, rtol=0.1)

    def test_power_confidence_limits(self):
        from scipy.stats import ncx2

        preal = 25.0
        n = 2
        c = 0.95
        low, high = power_confidence_limits(preal, n, c)

        # Check boundaries against Scipy CDF definition
        assert np.isclose(ncx2.cdf(high, df=2 * n, nc=preal), 0.975, atol=1e-4)
        assert np.isclose(ncx2.cdf(low, df=2 * n, nc=preal), 0.025, atol=1e-4)

    @pytest.mark.parametrize("n", [1, 10, 100, 1000])
    @pytest.mark.parametrize("c", [0.50, 0.95, 0.99])
    @pytest.mark.parametrize("summed_flag", [True, False])
    def test_power_upper_limit_roundtrip(self, n, c, summed_flag):
        # our pmeas should be the lower limit of a certain preal. Let us go backwards,
        # and simulate preal.
        preal = 10 ** np.random.uniform(-1, 3, 100)
        # and create the pmeas from there
        pmeas = ncx2_ppf(preal, n=n, c=c, summed_flag=summed_flag)
        # Now calculate the upper limit, which should coincide with preal.
        uplim = [power_upper_limit(p, c=c, n=n, summed_flag=summed_flag) for p in pmeas]
        assert np.allclose(uplim, preal, rtol=0.1)

    @pytest.mark.parametrize("n", [1, 100])
    @pytest.mark.parametrize("c", [0.50, 0.99])
    @pytest.mark.parametrize("summed_flag", [True, False])
    def test_power_upper_limit_low_val(self, n, c, summed_flag):
        # consistent with power==0 if the measured power is below the given confidence limit
        # for no power
        maxval = ncx2_ppf(0, n=n, c=c, summed_flag=summed_flag)

        vals = np.random.uniform(0, maxval, 10)
        for val in vals:
            assert np.isclose(power_upper_limit(val, c=c, n=n, summed_flag=summed_flag), 0.0)

    @pytest.mark.parametrize("n", [1, 4, 7.5])
    @pytest.mark.parametrize("nsigma", [1, 3])
    @pytest.mark.parametrize("summed_flag", [True, False])
    def test_signal_power_interval(self, n, nsigma, summed_flag):
        """Measuring less than pmeas (more than pmeas) is as unlikely as requested if the true
        signal is at the upper (lower) end of the interval. The upper end is also the one-sided
        upper limit for the same number of sigmas."""
        tail = stats.norm.sf(nsigma)
        for total in (60.0, 1000.0):
            pmeas = total if summed_flag else total / n
            low, high = signal_power_interval(pmeas, n, c=1 - 2 * tail, summed_flag=summed_flag)
            assert 0 < low < high
            total_low, total_high = (low, high) if summed_flag else (low * n, high * n)
            assert np.isclose(stats.ncx2.sf(total, 2 * n, total_low), tail, rtol=1e-4)
            assert np.isclose(stats.ncx2.cdf(total, 2 * n, total_high), tail, rtol=1e-4)
            upper_limit = power_upper_limit(pmeas, n, c=1 - tail, summed_flag=summed_flag)
            assert np.isclose(high, upper_limit)

    def test_signal_power_interval_groth(self):
        """Example from Groth (1975), Sect. III: if the measured power is 3, the 95% upper limit is
        7.7. His powers are half of ours."""
        assert np.isclose(signal_power_interval(2 * 3, n=1, c=0.90)[1], 2 * 7.7, atol=0.1)

    def test_signal_power_interval_best_value(self):
        """With c=0 the two ends coincide, and noise is subtracted from the measured power."""
        low, high = signal_power_interval(100, n=10, c=0)
        assert np.isclose(low, high)
        assert np.isclose(low, 100 - 2 * 10, atol=1.5)

    def test_signal_power_interval_only_noise(self):
        """If noise alone easily gives the measured power, the signal can be zero."""
        low, high = signal_power_interval(5, n=2, c=0.95)
        assert low == 0
        assert high > 5


@pytest.mark.parametrize(
    "func,args",
    [
        ("_extended_equiv_gaussian_Nsigma", [[-50.0, -300.0, -1000.0]]),
        ("_log_asymptotic_gamma", [[20.1, 75.3, 400.7]]),
        ("_log_asymptotic_incomplete_gamma", [[2.0, 8.5, 20.0], [60.3, 200.1, 900.9]]),
    ],
)
def test_vectorized_float32_computed_in_float64(func, args):
    """The vectorized functions of stats have only float64 signatures, so float32 inputs have to be
    computed in float64, with and without Numba.

    This test fails if float32 signatures are added, or if the calculation is done in float32.
    """
    import stingray.stats as st

    func = getattr(st, func)
    res32 = func(*[np.asarray(a, dtype=np.float32) for a in args])
    expected = func(*[np.asarray(a, dtype=np.float32).astype(np.float64) for a in args])
    assert res32.dtype == np.float64
    assert np.array_equal(res32, expected)


def test_z2_n_logprobability_many_trials():
    """With int32 signatures listed before int64 ones, a Python integer above 2**31 as number of
    trials raised OverflowError.

    This test fails if int32 signatures are listed before int64 ones again.
    """
    # A scalar, not an array: z2_n_logprobability calls np.double, which collapses a size-1
    # array to a scalar on NumPy 1.24 but not on NumPy 2, so the result's shape is not the
    # same across the supported range of NumPy versions.
    logp = z2_n_logprobability(100.0, 2, ntrial=3_000_000_000)
    logp_int64 = z2_n_logprobability(100.0, 2, ntrial=np.int64(3_000_000_000))
    assert np.isfinite(logp)
    assert logp == logp_int64


@pytest.mark.parametrize(
    "func,value,args",
    [
        (z2_n_logprobability, 100.0, (2,)),
        (htest_logprobability, 100.0, ()),
        (htest_probability, 100.0, ()),
        (htest_detection_level, 0.01, ()),
        (p_multitrial_from_single_trial, 0.01, (10,)),
    ],
)
def test_stats_functions_preserve_the_shape_of_their_input(func, value, args):
    """``np.double`` and ``np.longdouble`` collapse a size-1 array to a scalar on NumPy 1.24 but
    not on NumPy 2, so these functions have to convert with ``np.asarray`` instead.

    This test can only fail on the oldest supported NumPy, which is what the
    ``py311-test-oldestdeps`` job is for.
    """
    assert np.ndim(func(value, *args)) == 0
    assert np.shape(func(np.array([value]), *args)) == (1,)
    assert np.shape(func(np.array([value, value * 1.2]), *args)) == (2,)


@pytest.mark.parametrize(
    "dof,reduced_chi2",
    [(8, 3.0), (8, 40.0), (200, 10.0), (200, 3.0)],
)
def test_chi2_logp_array_matches_elementwise(dof, reduced_chi2):
    """``chi2_logp`` evaluates whole arrays, picking a different formula per element, so every
    element has to come out exactly as it would from a scalar call.

    The four cases cover the ``scipy`` branch, the asymptotic branch, the ``dof > 150`` branch and
    an array that straddles two of them. This test fails if the per-element results are
    misplaced.
    """
    chi2 = np.linspace(0.3, 1.7, 25) * reduced_chi2 * dof
    assert np.array_equal(chi2_logp(chi2, dof), [chi2_logp(c, dof) for c in chi2])


def test_chi2_logp_shape_follows_its_input():
    """``chi2_logp`` returns a scalar for scalar arguments, as a ufunc does, or, otherwise, the
    shape its arguments broadcast to.

    This test fails if ``chi2_logp`` is wrapped in ``np.vectorize`` again, which returns a
    zero-dimensional array for scalar arguments.
    """
    res = chi2_logp(100.0, 2)
    assert np.ndim(res) == 0
    assert not isinstance(res, np.ndarray)
    assert np.shape(chi2_logp(np.array([100.0]), 2)) == (1,)
    assert np.shape(chi2_logp(np.array([100.0, 3.0]), np.array([2, 200]))) == (2,)


def test_chi2_logp_rejects_dof_below_two_in_an_array():
    """The check on the degrees of freedom applies to array arguments too.

    This test fails if the check only looks at the first element.
    """
    with pytest.raises(ValueError, match="degrees of freedom cannot be < 2"):
        chi2_logp(np.array([10.0, 10.0]), np.array([4, 1]))
