import pytest
import numpy as np
import stingray.utils as utils
from stingray.utils import HAS_NUMBA, HAS_FINUFFT
from stingray.exceptions import StingrayWarning
from scipy.stats import sem

np.random.seed(20150907)


class TestRebinData(object):
    @classmethod
    def setup_class(cls):
        cls.dx = 1.0
        cls.n = 10
        cls.counts = 2.0
        cls.x = np.arange(cls.dx / 2, cls.dx / 2 + cls.n * cls.dx, cls.dx)
        cls.y = np.zeros_like(cls.x) + cls.counts
        cls.yerr = np.sqrt(cls.y)

    def test_new_stepsize(self):
        dx_new = 2.0
        xbin, ybin, yerr, step_size = utils.rebin_data(self.x, self.y, dx_new, self.yerr)
        assert np.allclose(step_size, dx_new / self.dx)

    def test_arrays(self):
        dx_new = 2.0
        xbin, ybin, yerr, step_size = utils.rebin_data(self.x, self.y, dx_new, self.yerr)
        assert isinstance(xbin, np.ndarray)
        assert isinstance(ybin, np.ndarray)

    def test_length_matches(self):
        dx_new = 2.0
        xbin, ybin, yerr, step_size = utils.rebin_data(self.x, self.y, dx_new, self.yerr)
        assert xbin.shape[0] == ybin.shape[0]

    def test_binned_counts(self):
        dx_new = 2.0

        xbin, ybin, yerr, step_size = utils.rebin_data(self.x, self.y, dx_new, self.yerr)

        ybin_test = np.zeros_like(xbin) + self.counts * dx_new / self.dx
        assert np.allclose(ybin, ybin_test)

    def test_uneven_bins(self):
        dx_new = 1.5
        xbin, ybin, yerr, step_size = utils.rebin_data(self.x, self.y, dx_new, self.yerr)
        assert np.isclose(xbin[1] - xbin[0], dx_new)

    def test_uneven_binned_counts(self):
        dx_new = 1.5
        xbin, ybin, yerr, step_size = utils.rebin_data(self.x, self.y, dx_new, self.yerr)
        ybin_test = np.zeros_like(xbin) + self.counts * dx_new / self.dx
        assert np.allclose(ybin_test, ybin)

    def test_rebin_data_should_raise_error_when_method_is_not_allowed(self):
        dx_new = 2.0
        with pytest.raises(ValueError):
            utils.rebin_data(self.x, self.y, dx_new, self.yerr, method="not_allowed_method")

    def test_rebin_variable_input_sampling(self):
        x1 = np.linspace(0, 10, 11)
        x2 = np.linspace(10.33, 20.0, 30)
        x3 = np.linspace(21, 30, 10)
        x = np.hstack([x1, x2, x3])

        counts = 2.0
        y = np.zeros_like(x) + counts

        yerr = np.sqrt(y)
        dx_new = 1.5
        xbin, ybin, yerr_bin, step_size = utils.rebin_data(x, y, dx_new, yerr)

        assert np.allclose(ybin, counts * step_size)
        assert len(xbin) == 20

    def test_rebin_variable_input_mean(self):
        x1 = np.linspace(0, 10, 11)
        x2 = np.linspace(10.33, 20.0, 30)
        x3 = np.linspace(21, 30, 10)
        x = np.hstack([x1, x2, x3])

        counts = 2.0
        y = np.zeros_like(x) + counts

        yerr = np.sqrt(y)
        dx_new = 1.5
        xbin, ybin, yerr_bin, step_size = utils.rebin_data(x, y, dx_new, yerr, method="average")
        assert len(xbin) == 20
        assert np.allclose(ybin, counts)

    def test_rebin_error_propagation(self):
        x = np.arange(0, 4, 1.0)  # 4 points
        y = np.ones(4) * 10
        yerr = np.ones(4) * 2  # Each point has σ=2

        xbin, ybin, ybinerr, _ = utils.rebin_data(x, y, 4.0, yerr=yerr, method="sum")
        # Correct: sqrt(4*2**2) = sqrt(16) = 4
        assert np.allclose(ybinerr, 4.0)

        xbin, ybin, ybinerr, _ = utils.rebin_data(x, y, 4.0, yerr=yerr, method="mean")
        # Correct: sqrt(4*2**2) / 4 = 4/4 = 1
        assert np.allclose(ybinerr, 1.0)

    @pytest.mark.parametrize("method", ["sum", "mean"])
    def test_rebin_data_integer_counts_non_integer_factor(self, method):
        """Integer counts must not be truncated when new bins split old ones."""
        x = np.arange(6.0)
        expected = utils.rebin_data(x, np.full(6, 3.0), 1.5, dx=1.0, method=method)[1]
        _, ybin, _, _ = utils.rebin_data(x, np.full(6, 3), 1.5, dx=1.0, method=method)
        assert np.allclose(ybin, expected)
        assert np.allclose(ybin, 4.5 if method == "sum" else 3.0)

    @pytest.mark.parametrize("x0", [0.0, 3e8])
    @pytest.mark.parametrize("dx", [0.1, 0.3])
    def test_rebin_data_rounding(self, dx, x0):
        """Bin sizes that are not exact in binary must not add, lose or double bins."""
        y = np.arange(1.0, 49.0)
        x = x0 + (np.arange(48) + 0.5) * dx
        for n in [1, 2, 3, 4.8, 6, 7, 16, 48]:
            nbins = int(round(48 / n, 6))
            xbin, ybin, _, step = utils.rebin_data(x, y, n * dx, dx=dx)
            assert xbin.size == ybin.size == nbins
            assert np.isclose(step, n)
            # The cumulative sum at the new bin edges does not depend on the binning
            total = np.interp(np.arange(nbins + 1) * n, np.arange(49), np.append(0, np.cumsum(y)))
            assert np.allclose(ybin, np.diff(total), rtol=1e-5)

    def test_rebin_data_matrix(self):
        """Rebinning a matrix is the same as rebinning its rows one by one."""
        rng = np.random.default_rng(1)
        x = np.cumsum(rng.uniform(0.5, 1, 30))
        y, yerr = rng.random((2, 3, 30))
        xbin, ybin, ybinerr, step = utils.rebin_data(x, y, 2.5, yerr=yerr, method="mean")
        for i in range(3):
            row = utils.rebin_data(x, y[i], 2.5, yerr=yerr[i], method="mean")
            for matrix_result, row_result in zip((xbin, ybin[i], ybinerr[i], step), row):
                assert np.allclose(matrix_result, row_result)

    def test_rebin_data_longer_than_data(self):
        """If the data do not fill a single new bin, the error says so."""
        with pytest.raises(ValueError, match="longer than the data"):
            utils.rebin_data(self.x, self.y, 11.0, dx=self.dx)


class TestRebinDataLog(object):
    @classmethod
    def setup_class(cls):
        cls.dx = 1
        cls.xmax = 21
        cls.xmin = 1
        cls.x = np.arange(cls.xmin, cls.xmax, cls.dx)
        cls.y = np.arange(cls.xmin, cls.xmax, cls.dx)
        cls.y_err = np.ones_like(cls.y) * 2

        cls.true_bins = np.array([1.0, 1.0, 1.5, 1.5, 1.5, 1.5, 1.5, 2.5, 2.5, 2.5, 2.0])

        cls.true_bin_edges = np.array(
            [1.0, 2.0, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5, 13.0, 15.5, 18.0, 20.0]
        )

        cls.true_values = np.array(
            [1.0, 2.0, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5, 13.0, 15.5, 18.0, 20.0]
        )
        cls.true_nsamples = np.array([1, 1, 1, 2, 1, 2, 1, 2, 3, 2, 3, 1])

        cls.f = 0.1

    def test_rebin_data_log_runs(self):
        _, _, _, _ = utils.rebin_data_log(self.x, self.y, self.f, yerr=self.y_err, dx=self.dx)

    def test_deprecated_y_err_warns_and_is_used(self):
        expected = utils.rebin_data_log(self.x, self.y, self.f, yerr=self.y_err, dx=self.dx)
        with pytest.warns(DeprecationWarning, match="``y_err`` argument"):
            got = utils.rebin_data_log(self.x, self.y, self.f, y_err=self.y_err, dx=self.dx)
        for new, old in zip(expected, got):
            assert np.allclose(new, old)

    def test_explicit_yerr_wins_over_deprecated_y_err(self):
        expected = utils.rebin_data_log(self.x, self.y, self.f, yerr=self.y_err, dx=self.dx)
        with pytest.warns(DeprecationWarning, match="``y_err`` argument"):
            got = utils.rebin_data_log(
                self.x, self.y, self.f, yerr=self.y_err, y_err=self.y_err * 10, dx=self.dx
            )
        for new, old in zip(expected, got):
            assert np.allclose(new, old)

    def test_method_fails_if_x_and_y_of_unequal_length(self):
        with pytest.raises(ValueError):
            _, _, _, _ = utils.rebin_data_log(
                self.x[1:], self.y, self.f, yerr=self.y_err, dx=self.dx
            )

    def test_method_fails_if_y_and_yerr_of_unequal_length(self):
        with pytest.raises(ValueError):
            _, _, _, _ = utils.rebin_data_log(
                self.x, self.y, self.f, yerr=self.y_err[1:], dx=self.dx
            )

    def test_all_outputs_have_the_same_dimension_except_binx(self):
        binx, biny, binyerr, nsamples = utils.rebin_data_log(
            self.x, self.y, self.f, yerr=self.y_err, dx=self.dx
        )

        # binx describes the bin _edges_ rather than midpoints, so has one
        # more entry than biny and the rest
        assert binx.shape[0] == biny.shape[0]
        assert biny.shape[0] == binyerr.shape[0]
        assert binyerr.shape[0] == nsamples.shape[0]

    def test_binning_works_correctly(self):
        binx, biny, binyerr, nsamples = utils.rebin_data_log(
            self.x,
            self.y,
            self.f,
            yerr=self.y_err,
            dx=self.dx,
        )

        assert np.allclose(np.diff(binx), self.true_bins)
        assert np.allclose(binx, self.true_bin_edges)
        assert np.allclose(biny, self.true_values)
        assert np.allclose(nsamples, self.true_nsamples)
        assert np.allclose(binyerr, 2 / np.sqrt(self.true_nsamples))

    def test_method_works_on_complex_numbers(self):
        re = np.arange(self.xmin, self.xmax, self.dx)
        im = np.arange(self.xmin, self.xmax, self.dx)

        y = np.zeros(re.shape[0], dtype=np.complex64)
        yerr = np.zeros(re.shape[0], dtype=complex)

        for k, (r, i) in enumerate(zip(re, im)):
            y[k] = r + i * 1j
            yerr[k] = r + i * 1j

        real_binned = np.zeros(self.true_values.shape[0], dtype=complex)

        for i in range(self.true_values.shape[0]):
            real_binned[i] = self.true_values[i] + self.true_values[i] * 1j

        _, _, binyerr_real, _ = utils.rebin_data_log(
            self.x, y.real, self.f, yerr=yerr.real, dx=self.dx
        )
        _, biny, binyerr, _ = utils.rebin_data_log(self.x, y, self.f, yerr=yerr, dx=self.dx)

        assert np.iscomplexobj(biny)
        assert np.iscomplexobj(binyerr)
        assert np.allclose(biny, real_binned)
        assert np.allclose(binyerr, binyerr_real + 1.0j * binyerr_real)

    def test_return_float_with_floats(self):
        _, biny, binyerr, _ = utils.rebin_data_log(
            self.x, self.y, self.f, yerr=self.y_err, dx=self.dx
        )
        assert not np.iscomplexobj(biny)
        assert not np.iscomplexobj(binyerr)


class TestUtils(object):
    def test_optimal_bin_time(self):
        assert utils.optimal_bin_time(512, 2.1) == 2
        assert utils.optimal_bin_time(512, 3.9) == 2
        assert utils.optimal_bin_time(512, 4.1) == 4

    def test_order_list_of_arrays(self):
        alist = [np.array([1, 0]), np.array([2, 3])]

        order = np.argsort(alist[0])
        assert np.allclose(
            np.array([np.array([0, 1]), np.array([3, 2])]),
            np.array(utils.order_list_of_arrays(alist, order)),
        )

        alist = {"a": np.array([1, 0]), "b": np.array([2, 3])}
        alist_new = utils.order_list_of_arrays(alist, order)
        assert np.allclose(np.array([0, 1]), alist_new["a"])
        assert np.allclose(np.array([3, 2]), alist_new["b"])

        alist = 0
        assert utils.order_list_of_arrays(alist, order) is None

    def test_look_for_array(self):
        assert utils.look_for_array_in_array(np.arange(2), np.arange(1, 3))
        assert not utils.look_for_array_in_array(np.arange(2), np.arange(2, 4))

    def test_assign_value_if_none(self):
        assert utils.assign_value_if_none(None, 2) == 2
        assert utils.assign_value_if_none(1, 2) == 1

    def test_apply_function_if_none(self):
        assert utils.apply_function_if_none(None, [1, 2, 3], np.median) == 2
        assert utils.apply_function_if_none(1, [1, 2, 3], np.median) == 1

    def test_contiguous(self):
        """A more complicated example of intersection of GTIs."""
        array = np.array([0, 1, 1, 0, 1, 1, 1], dtype=bool)
        cont = utils.contiguous_regions(array)
        assert np.allclose(cont, np.array([[1, 3], [4, 7]])), "Contiguous region wrong"

    def test_get_random_state(self):
        # Life, Universe and Everything
        lue = 42
        random_state = np.random.RandomState(lue)

        assert utils.get_random_state(None) is np.random.mtrand._rand
        assert np.all(
            utils.get_random_state(lue).randn(lue) == np.random.RandomState(lue).randn(lue)
        )
        assert np.all(
            utils.get_random_state(np.random.RandomState(lue)).randn(lue)
            == np.random.RandomState(lue).randn(lue)
        )

        with pytest.raises(ValueError):
            utils.get_random_state("foobar")

    @pytest.mark.parametrize("seed", [0, np.int64(0)])
    def test_get_random_state_seed_zero(self, seed):
        random_state = utils.get_random_state(seed)

        assert random_state is not np.random.mtrand._rand
        assert np.all(random_state.randn(10) == np.random.RandomState(0).randn(10))

    def test_check_allclose_and_print(self):
        with pytest.raises(AssertionError, match="Different values in the arrays check"):
            utils.check_allclose_and_print(
                [1.1],
                [4.5],
                rtol=1e-05,
                atol=1e-08,
            )


class TestCreateWindow(object):
    @classmethod
    def setup_class(cls):
        cls.N = 5
        cls.uniform_window = "uniform"
        cls.parzen_window = "parzen"
        cls.hamming_window = "hamming"
        cls.hanning_window = "hanning"
        cls.triangular_window = "triangular"
        cls.welch_window = "welch"
        cls.blackmann_window = "blackmann"
        cls.flattop_window = "flat-top"

    def test_bad_N(self):
        N_bad = "abc"
        with pytest.raises(TypeError):
            window = utils.create_window(N_bad, self.uniform_window)

    def test_bad_window_type(self):
        window_bad = 123
        with pytest.raises(TypeError):
            window = utils.create_window(self.N, window_bad)

    def test_not_available_window(self):
        window_not = "kaiser"
        with pytest.raises(ValueError):
            window = utils.create_window(self.N, window_not)

    def test_N_equals_zero(self):
        N = 0
        window = utils.create_window(N)
        assert len(window) == 0

    def test_uniform_window(self):
        result = np.ones(self.N)
        window = utils.create_window(self.N)
        assert np.allclose(window, result)

    def test_parzen_window(self):
        result = np.array([0, 0.25, 1, 0.25, 0])
        window = utils.create_window(self.N, self.parzen_window)
        assert np.allclose(window, result)

    def test_hamming_window(self):
        result = np.array([0.08, 0.54, 1, 0.54, 0.08])
        window = utils.create_window(self.N, self.hamming_window)
        assert np.allclose(window, result)

    def test_hanning_window(self):
        result = np.array([0, 0.5, 1, 0.5, 0])
        window = utils.create_window(self.N, self.hanning_window)
        assert np.allclose(window, result)

    def test_triangular_window(self):
        result = np.array([0.6, 0.8, 1, 0.8, 0.6])
        window = utils.create_window(self.N, self.triangular_window)
        assert np.allclose(window, result)

    def test_welch_window(self):
        result = np.array([0, 0.75, 1, 0.75, 0])
        window = utils.create_window(self.N, self.welch_window)
        assert np.allclose(window, result)

    def test_blackmann_window(self):
        result = np.array([0.006879, 0.349741, 0.999999, 0.349741, 0.006879])
        window = utils.create_window(self.N, self.blackmann_window)
        assert np.allclose(window, result)

    def test_flat_top_window(self):
        result = np.array(
            [8.67361738e-17, -2.62000000e-01, 4.63600000e00, -2.62000000e-01, 8.67361738e-17]
        )
        window = utils.create_window(self.N, self.flattop_window)
        assert np.allclose(window, result)

    @pytest.mark.parametrize(
        "window_type",
        ["uniform", "parzen", "hamming", "hanning", "triangular", "welch", "blackmann", "flat-top"],
    )
    def test_single_point_window(self, window_type):
        """A window of length 1 is a single point of weight 1."""
        window = utils.create_window(1, window_type)
        assert np.allclose(window, [1])

    @pytest.mark.parametrize(
        "window_type",
        ["uniform", "parzen", "hamming", "hanning", "triangular", "welch", "blackmann", "flat-top"],
    )
    @pytest.mark.parametrize("N", [2, 3, 4, 6, 7, 8])
    def test_window_is_symmetric(self, window_type, N):
        """Short and even length windows are symmetric."""
        window = utils.create_window(N, window_type)
        assert len(window) == N
        assert np.allclose(window, window[::-1])

    def test_parzen_window_short(self):
        """A Parzen window of length 3 is zero at both ends."""
        window = utils.create_window(3, self.parzen_window)
        assert np.allclose(window, [0, 1, 0])

    def test_parzen_window_outer_lags(self):
        """Points beyond half of the Parzen window use 2 * (1 - x) ** 3."""
        result = np.array([0, 2 / 27, 5 / 9, 1, 5 / 9, 2 / 27, 0])
        window = utils.create_window(7, self.parzen_window)
        assert np.allclose(window, result)

    def test_triangular_window_even(self):
        """An even length triangular window is symmetric."""
        result = np.array([0.625, 0.875, 0.875, 0.625])
        window = utils.create_window(4, self.triangular_window)
        assert np.allclose(window, result)


def test_standard_error():
    x = np.arange(1, 100)
    x = np.array(np.split(x, 3))
    error = utils.standard_error(x, x.mean(axis=0))
    assert np.allclose(error, sem(x))


def test_nearest_power_of_two():
    assert utils.nearest_power_of_two(4) == 4
    assert utils.nearest_power_of_two(5) == 4
    assert utils.nearest_power_of_two(6) == 8
    assert utils.nearest_power_of_two(7) == 8


@pytest.mark.parametrize(
    "x, expected",
    [
        (0, 1),
        (1, 1),
        (2, 2),
        (3, 4),
        (9, 8),
        (10, 8),
        (11, 8),
        (13, 16),
        (17, 16),
        (18, 16),
        (19, 16),
        (100, 128),
        (1000, 1024),
    ],
)
def test_nearest_power_of_two_is_nearest(x, expected):
    assert utils.nearest_power_of_two(x) == expected


def test_find_nearest():
    x = np.arange(1, 10)
    assert utils.find_nearest(x, 2) == (2, 1)
    assert utils.find_nearest(x, 4.5) == (5, 4)
    assert utils.find_nearest(x, 7.4) == (7, 6)


def test_equal_count_energy_ranges():
    energies = np.random.uniform(0.3, 12, 1000000)
    edges = utils.equal_count_energy_ranges(energies, 100, emin=0.3, emax=12)
    for e0, e1 in zip(edges[:-1], edges[1:]):
        good = energies[(energies >= e0) & (energies < e1)]
        assert np.count_nonzero(good) == 10000


def test_heaviside():
    assert utils.heaviside(2) == 1
    assert utils.heaviside(0) == 1
    assert utils.heaviside(-1) == 0


def test_histogram_equiv_numpy():
    x = np.random.uniform(0.0, 1.0, 100)
    (H, _) = np.histogram(x, bins=5, range=(0.0, 1.0))

    Hn = utils.histogram(x, bins=5, range=np.array([0.0, 1.0]))
    assert np.all(H == Hn)


@pytest.mark.parametrize("dtype, n_events", [(np.int8, 200), (np.float32, 2**24 + 1)])
def test_histogram_counts_do_not_depend_on_input_type(dtype, n_events):
    """The counts must not be limited by the largest number that the type of the input can count."""
    hist = utils.histogram(np.zeros(n_events, dtype=dtype), bins=2, range=(0, 1))
    np.testing.assert_array_equal(hist, [n_events, 0])
    assert np.issubdtype(hist.dtype, np.integer)


@pytest.mark.parametrize("dtype", [np.int16, np.float32])
def test_weighted_histogram_does_not_depend_on_input_type(dtype):
    """The sum of the weights must not be rounded to the type of the input data."""
    x = np.array([0, 0, 1, 2], dtype=dtype)
    weights = np.array([0.1, 0.2, 0.7, 1.4])
    hist = utils.histogram(x, bins=3, range=(0, 3), weights=weights)
    np.testing.assert_allclose(hist, [0.3, 0.7, 1.4], rtol=1e-14)


def test_histogram2d_equiv_numpy():
    x = np.random.uniform(0.0, 1.0, 100)
    y = np.random.uniform(2.0, 3.0, 100)
    H, _, _ = np.histogram2d(x, y, bins=np.array((5, 5)), range=[(0.0, 1.0), (2.0, 3.0)])

    Hn = utils.histogram2d(x, y, bins=np.array([5, 5]), range=np.array([[0.0, 1.0], [2.0, 3.0]]))
    assert np.all(H == Hn)


@pytest.mark.skipif("not HAS_NUMBA")
@pytest.mark.parametrize("kind", [list, np.int64, np.float32, np.float64])
def test_hist2d_numba_input_types_match_numpy(kind):
    """Lists, integer and single-precision inputs give the same 2-d histogram as numpy.

    The values are integers, so they are exact in every input type and sit exactly on
    the bin edges, which checks the edge handling of the compiled code too.
    """
    rng = np.random.default_rng(12)
    x = rng.integers(0, 4, 200)
    y = rng.integers(2, 5, 200)
    H, _, _ = np.histogram2d(x, y, bins=(4, 3), range=[(0.0, 4.0), (2.0, 5.0)])

    Hn = utils.hist2d_numba_seq(kind(x), kind(y), bins=(4, 3), range=[[0.0, 4.0], [2.0, 5.0]])
    assert np.array_equal(H, Hn)


@pytest.mark.skipif("not HAS_NUMBA")
def test_hist2d_numba_rejects_inputs_of_different_length():
    """Inputs of different length raise ValueError instead of reading past the shorter one.

    The compiled loops do not check array bounds, so this check has to be done before.
    """
    x = np.random.uniform(0.0, 1.0, 100)
    y = np.random.uniform(2.0, 3.0, 99)
    with pytest.raises(ValueError, match="same shape"):
        utils.hist2d_numba_seq(x, y, bins=(5, 5), range=[[0.0, 1.0], [2.0, 3.0]])
    with pytest.raises(ValueError, match="same shape"):
        utils.hist2d_numba_seq_weight(
            x, y, np.ones(99), bins=(5, 5), range=[[0.0, 1.0], [2.0, 3.0]]
        )
    with pytest.raises(ValueError, match="same shape"):
        utils.hist3d_numba_seq(
            (x, y, y), bins=(5, 5, 5), range=[[0.0, 1.0], [2.0, 3.0], [2.0, 3.0]]
        )


@pytest.mark.skipif("not HAS_NUMBA")
@pytest.mark.skipif(
    np.dtype(np.longdouble).itemsize <= np.dtype(np.float64).itemsize,
    reason="this platform's longdouble is no wider than float64",
)
def test_histogram2d_longdouble_event_stays_in_its_bin():
    """An event just below a bin edge, closer than double precision can resolve, stays in
    the lower bin. The compiled code cannot read longdouble, so NumPy must do the binning."""
    x = np.array([np.longdouble(0.2) - np.longdouble(1e-18)], dtype=np.longdouble)
    y = np.array([0.5], dtype=np.longdouble)
    with pytest.warns(UserWarning, match="Cannot calculate the histogram with the numba"):
        Hn = utils.histogram2d(x, y, bins=(5, 5), range=[[0.0, 1.0], [0.0, 1.0]])
    assert Hn[0, 2] == 1
    assert Hn.sum() == 1


@pytest.mark.skipif("not HAS_NUMBA")
def test_histogramnd_numba_fail_safely():
    x = np.random.uniform(0.0, 1.0, 100)
    y = np.random.uniform(2.0, 3.0, 100)
    z = np.random.uniform(4.0, 5.0, 100)
    w = np.random.uniform(6.0, 8.0, 100)
    H, _ = np.histogramdd(
        (x, y, z, w),
        bins=np.array((5, 6, 7, 8)),
        range=[(0.0, 1.0), (2.0, 3.0), (4.0, 5), (6.0, 8)],
        density=True,
    )

    with pytest.warns(UserWarning, match="Cannot calculate the histogram with the numba"):
        Hn = utils.histogramnd(
            (x, y, z, w),
            bins=np.array((5, 6, 7, 8)),
            range=[(0.0, 1.0), (2.0, 3.0), (4.0, 5), (6.0, 8)],
            density=True,
        )
    assert np.all(H == Hn)


@pytest.mark.skipif("not HAS_NUMBA")
def test_histogram3d_numba_fail_safely():
    x = np.random.uniform(0.0, 1.0, 100)
    y = np.random.uniform(2.0, 3.0, 100)
    z = np.random.uniform(4.0, 5.0, 100)
    H, _ = np.histogramdd(
        (x, y, z), bins=np.array((5, 6, 7)), range=[(0.0, 1.0), (2.0, 3.0), (4.0, 5)], density=True
    )

    with pytest.warns(UserWarning, match="Cannot calculate the histogram with the numba"):
        Hn = utils.histogram3d(
            (x, y, z),
            bins=np.array((5, 6, 7)),
            range=[(0.0, 1.0), (2.0, 3.0), (4.0, 5)],
            density=True,
        )
    assert np.all(H == Hn)


@pytest.mark.skipif("not HAS_NUMBA")
def test_histogram2d_numba_fail_safely():
    x = np.random.uniform(0.0, 1.0, 100)
    y = np.random.uniform(2.0, 3.0, 100)
    H, _, _ = np.histogram2d(
        x, y, bins=np.array((5, 5)), range=[(0.0, 1.0), (2.0, 3.0)], density=True
    )

    with pytest.warns(UserWarning, match="Cannot calculate the histogram with the numba"):
        Hn = utils.histogram2d(
            x,
            y,
            bins=np.array([5, 5]),
            range=np.array([[0.0, 1.0], [2.0, 3.0]]),
            density=True,
        )
    assert np.all(H == Hn)


@pytest.mark.skipif("not HAS_NUMBA")
def test_histogram_numba_fail_safely():
    x = np.random.uniform(0.0, 1.0, 100)
    (H, _) = np.histogram(x, bins=5, range=(0.0, 1.0), density=True)
    with pytest.warns(UserWarning, match="Cannot calculate the histogram with the numba"):
        Hn = utils.histogram(
            x,
            bins=5,
            range=np.array([0.0, 1.0]),
            density=True,
        )
    assert np.all(H == Hn)


@pytest.mark.skipif("not HAS_NUMBA")
def test_histogramnd_accept_complex_warns_with_numba():
    x = np.random.uniform(0.0, 1.0, 100)
    y = np.random.uniform(2.0, 3.0, 100)
    z = np.random.uniform(4.0, 5.0, 100)
    w = np.random.uniform(6.0, 8.0, 100)
    H, _ = np.histogramdd(
        (x, y, z, w),
        bins=np.array((5, 6, 7, 8)),
        range=[(0.0, 1.0), (2.0, 3.0), (4.0, 5), (6.0, 8)],
    )

    # This implementation does not support weights
    with pytest.warns(
        UserWarning, match="Cannot calculate the histogram with the numba implementation"
    ):
        Hn = utils.histogramnd(
            (x, y, z, w),
            bins=np.array((5, 6, 7, 8)),
            range=[(0.0, 1.0), (2.0, 3.0), (4.0, 5), (6.0, 8)],
            weights=np.ones_like(x) + 1.0j,
        )
    assert np.all(H == Hn.real)
    assert np.all(H == Hn.imag)


@pytest.mark.skipif("HAS_NUMBA")
def test_histogramnd_accept_complex():
    x = np.random.uniform(0.0, 1.0, 100)
    y = np.random.uniform(2.0, 3.0, 100)
    z = np.random.uniform(4.0, 5.0, 100)
    w = np.random.uniform(6.0, 8.0, 100)
    H, _ = np.histogramdd(
        (x, y, z, w),
        bins=np.array((5, 6, 7, 8)),
        range=[(0.0, 1.0), (2.0, 3.0), (4.0, 5), (6.0, 8)],
    )

    Hn = utils.histogramnd(
        (x, y, z, w),
        bins=np.array((5, 6, 7, 8)),
        range=[(0.0, 1.0), (2.0, 3.0), (4.0, 5), (6.0, 8)],
        weights=np.ones_like(x) + 1.0j,
    )
    assert np.all(H == Hn.real)
    assert np.all(H == Hn.imag)


def test_histogram3d_accept_complex():
    x = np.random.uniform(0.0, 1.0, 100)
    y = np.random.uniform(2.0, 3.0, 100)
    z = np.random.uniform(4.0, 5.0, 100)
    H, _ = np.histogramdd(
        (x, y, z), bins=np.array((5, 6, 7)), range=[(0.0, 1.0), (2.0, 3.0), (4.0, 5)]
    )

    Hn = utils.histogram3d(
        (x, y, z),
        bins=np.array((5, 6, 7)),
        range=[(0.0, 1.0), (2.0, 3.0), (4.0, 5)],
        weights=np.ones_like(x) + 1.0j,
    )
    assert np.all(H == Hn.real)
    assert np.all(H == Hn.imag)


@pytest.mark.parametrize("weighted", [False, True])
def test_hist3d_numba_ignores_events_outside_third_range(weighted):
    """Events whose third coordinate is outside the range must not be counted, as in NumPy.

    The numba 3-d histograms checked only the first two coordinates, so such events were
    written to a wrong bin, or just past the end of the array.
    """
    # The second and third events have z slightly outside [0, 1]: z = 1.1 and z = -0.3
    x = np.array([0.1, 0.1, 0.1, 0.6])
    y = np.array([0.1, 0.1, 0.1, 0.6])
    z = np.array([0.1, 1.1, -0.3, 0.6])
    weights = np.array([1.0, 2.0, 3.0, 4.0]) if weighted else None
    bins = (4, 4, 4)
    ranges = [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]

    H, _ = np.histogramdd((x, y, z), bins=bins, range=ranges, weights=weights)
    if weighted:
        Hn = utils.hist3d_numba_seq_weight((x, y, z), weights, bins=bins, range=ranges)
    else:
        Hn = utils.hist3d_numba_seq((x, y, z), bins=bins, range=ranges)
    np.testing.assert_array_equal(H, Hn)


def test_histogram2d_accept_complex():
    x = np.random.uniform(0.0, 1.0, 100)
    y = np.random.uniform(2.0, 3.0, 100)
    H, _, _ = np.histogram2d(x, y, bins=np.array((5, 5)), range=[(0.0, 1.0), (2.0, 3.0)])

    Hn = utils.histogram2d(
        x,
        y,
        bins=np.array([5, 5]),
        range=np.array([[0.0, 1.0], [2.0, 3.0]]),
        weights=np.ones_like(x) + 1.0j,
    )
    assert np.all(H == Hn.real)
    assert np.all(H == Hn.imag)


def test_histogram_accept_complex():
    x = np.random.uniform(0.0, 1.0, 100)
    (H, _) = np.histogram(x, bins=5, range=(0.0, 1.0))
    Hn = utils.histogram(x, bins=5, range=np.array([0.0, 1.0]), weights=np.ones_like(x) + 1.0j)
    assert np.all(H == Hn.real)
    assert np.all(H == Hn.imag)


def test_compute_bin():
    bin_edges = np.array([0, 5, 10])
    assert utils.compute_bin(1, bin_edges) == 0
    assert utils.compute_bin(5, bin_edges) == 1
    assert utils.compute_bin(10, bin_edges) == 1


@pytest.mark.parametrize("kind", [list, np.float32, np.float64, np.longdouble])
def test_is_sorted(kind):
    input_array = kind([1, 2, 3, 4, 5])
    input_array_unsrt = kind([1, 2, 3, 5, 4])

    assert utils.is_sorted(input_array)
    assert not utils.is_sorted(input_array_unsrt)


def test_is_sorted_no_array():
    input_array = 1.0

    assert utils.is_sorted(input_array)


@utils.njit()
def bla_1():
    return


@utils.njit
def bla_2():
    return


@utils.vectorize(["float64(float64)"])
def bla_3(j):
    return j


def test_numba_compiled_or_mocked():
    bla_1()
    bla_2()
    bla_3(1.0)


@pytest.mark.skipif("not HAS_FINUFFT")
@pytest.mark.parametrize("n_bin", [63, 64])
def test_nufft_matches_fft_of_binned_events(n_bin):
    """Events at the left bin edges give exactly the FFT of the binned counts.

    Compares complex amplitudes, so it checks the sign convention (``isign``)
    and the frequency order (``modeord``) that ``nufft`` sets: a wrong sign
    would not change any power, and so would not be detected by the
    power-spectrum tests.
    """
    segment_size = 8.0
    dt = segment_size / n_bin
    counts = np.random.poisson(3, n_bin)
    times = np.repeat(np.arange(n_bin) * dt, counts)

    # Establish baseline
    gold = np.fft.fft(counts)

    # Verify nufft, with the conventions of numpy's fft
    ft = utils.nufft(
        2 * np.pi * times / segment_size,
        np.ones(times.size, dtype=complex),
        n_bin,
        eps=1e-12,
    )
    assert np.allclose(ft, gold)


@pytest.mark.skipif("not HAS_FINUFFT")
@pytest.mark.parametrize("n_bin", [63, 64])
def test_nufft_matches_direct_dft_of_events(n_bin):
    """Arbitrary event times give the direct Fourier sum at f_k = k / T.

    Like the test above, compares complex amplitudes, so it checks the sign
    convention and frequency order that ``nufft`` sets, for unbinned times.
    """
    segment_size = 8.0
    times = np.sort(np.random.uniform(0, segment_size, 200))

    # Establish baseline: integer modes k, in the same order as numpy's fft
    k = np.fft.fftfreq(n_bin, 1 / n_bin)
    gold = np.exp(-2j * np.pi * np.outer(k, times) / segment_size).sum(axis=1)

    # Verify nufft
    ft = utils.nufft(
        2 * np.pi * times / segment_size,
        np.ones(times.size, dtype=complex),
        n_bin,
        eps=1e-12,
    )
    assert np.allclose(ft, gold)


def test_numba_import_warning_quotes_the_error():
    """An installed Numba that fails to load must not be reported as missing: the
    warning has to carry the real import error, e.g. the NumPy version mismatch."""
    message = utils._numba_import_warning(ImportError("Numba needs NumPy 2.4 or less"))
    assert "Numba needs NumPy 2.4 or less" in message


def test_mad_matches_statsmodels():
    """``mad`` is computed locally now instead of imported from statsmodels, so check it
    still returns bit-for-bit what statsmodels did, for 1-D and 2-D data on each axis and
    for float32, whose medians statsmodels took in double precision."""
    statsmodels_mad = pytest.importorskip("statsmodels.robust").mad
    rng = np.random.default_rng(20150907)
    # Around 1e8 the spacing between float32 values is 8, so taking the medians in
    # float32 rather than double changes this answer from 11.86 to 17.79.
    float32_data = np.array([100000000, 100000008, 100000016, 100000040], dtype=np.float32)
    for data in (rng.normal(size=101), rng.normal(size=(17, 13)), float32_data):
        for axis in (0, 1, None):
            if axis == 1 and data.ndim == 1:
                continue
            assert np.array_equal(utils.mad(data, axis=axis), statsmodels_mad(data, axis=axis))


@pytest.mark.skipif(
    np.dtype(np.longdouble).itemsize <= np.dtype(np.float64).itemsize,
    reason="this platform's longdouble is no wider than float64",
)
def test_mad_keeps_extended_precision():
    """Input carrying more than double precision must keep it. statsmodels reduced
    float128 to float64, and simply casting to float64 would reintroduce that loss."""
    # At 1e18 the spacing between float64 values is 128, so float64 cannot tell these
    # four apart at all and their MAD collapses to zero.
    data = np.longdouble(10) ** 18 + np.array([0, 1, 2, 4], dtype=np.longdouble)
    result = utils.mad(data)

    assert np.asarray(result).dtype == np.dtype(np.longdouble)
    assert result > 1.0
    assert utils.mad(data.astype(np.float64)) == 0.0


def test_mad_does_not_come_from_statsmodels():
    """Importing statsmodels just for ``mad`` cost half a second at every ``import
    stingray``, so the local implementation has to stay in place."""
    assert utils.mad.__module__ == "stingray.utils"


def test_simon_warns_a_stingray_warning():
    """Stingray's own warnings carry a class of their own, so they can be silenced
    without silencing every other UserWarning in the process."""
    with pytest.warns(StingrayWarning, match="SIMON says: beware"):
        utils.simon("beware")


def test_stingray_warning_still_matches_userwarning_filters():
    """StingrayWarning subclasses UserWarning, so filters and ``pytest.warns`` calls
    written before it existed keep working."""
    assert issubclass(StingrayWarning, UserWarning)
    with pytest.warns(UserWarning, match="SIMON says: beware"):
        utils.simon("beware")


def _make_lazy_log():
    @utils.lazy_vectorize(["float32(float32, float32)", "float64(float64, float64)"])
    def lazy_log(a, z):
        return a * np.log(z)

    return lazy_log


def test_lazy_vectorize_results():
    """Check the results of a function decorated with lazy_vectorize, with and without Numba.

    It is the only test of lazy_vectorize that also runs on the np.vectorize fallback.
    """
    lazy_log = _make_lazy_log()
    assert np.allclose(lazy_log(np.array([1.0, 2.0]), 0.1), [np.log(0.1), 2 * np.log(0.1)])


def test_lazy_vectorize_returns_a_scalar_for_scalar_inputs():
    """A ufunc returns a scalar when every input is a scalar, and the np.vectorize fallback used
    without Numba has to behave the same way.

    This test fails if the fallback returns a zero-dimensional array instead.
    """
    res = _make_lazy_log()(1.0, 0.1)
    assert np.ndim(res) == 0
    assert not isinstance(res, np.ndarray)


@pytest.mark.skipif("not HAS_NUMBA")
class TestNumbaCache:
    @classmethod
    def setup_class(cls):
        # Numba cannot store a function without a source file. The error is the same as when
        # there is no folder where it can write
        namespace = {}
        exec("def add_one(x):\n    return x + 1", namespace)
        cls.add_one = staticmethod(namespace["add_one"])

    def test_histograms_are_stored_on_disk(self):
        """The compiled histograms are kept on disk, not compiled again in each new process."""
        utils.hist1d_numba_seq(np.array([0.1, 0.2]), 2, (0, 1))
        assert utils._hist1d_numba_seq.stats.cache_path is not None

    def test_cached_njit_works_if_storing_is_impossible(self):
        """If Numba cannot write to disk the function is compiled anyway, otherwise
        ``import stingray`` would fail on read-only file systems."""
        assert utils.cached_njit(self.add_one)(1.0) == 2.0

    def test_lazy_vectorize_works_if_storing_is_impossible(self):
        """As above, for the functions of single numbers that work on arrays."""
        add_one = utils.lazy_vectorize(["float64(float64)"], nopython=True, cache=True)(
            self.add_one
        )
        assert np.array_equal(add_one(np.array([1.0, 2.0])), [2.0, 3.0])


@pytest.mark.skipif("not HAS_NUMBA")
class TestLazyVectorize:
    def test_not_compiled_before_first_call(self):
        """Not compiling at import is the purpose of lazy_vectorize.

        This test fails if the signatures are compiled when the function is defined.
        """
        lazy_log = _make_lazy_log()
        assert lazy_log.types == []
        lazy_log(1.0, 0.1)
        assert lazy_log.types == ["ff->f", "dd->d"]

    def test_float64_never_computed_in_float32(self):
        """Without fixed signatures, after a call with float32 and float64 arrays, a float64 array
        and a Python float are computed in float32.

        This test fails if lazy_vectorize compiles loops for the input types instead of the
        signatures.
        """
        lazy_log = _make_lazy_log()
        a64 = np.array([1.0])
        assert lazy_log(a64, np.array([0.1], dtype=np.float32)).dtype == np.float64
        res = lazy_log(a64, 0.1)
        assert res.dtype == np.float64
        assert res[0] == np.log(0.1)

    def test_unsupported_types(self):
        """After the first call no other loops are compiled, so that unsupported types raise an
        error as with numba.vectorize with signatures.

        Without this, a complex input would silently compile a new loop.
        """
        lazy_log = _make_lazy_log()
        with pytest.raises(TypeError):
            lazy_log(np.array([1.0 + 1j]), 0.1)
        # The other signatures are not compiled
        assert lazy_log.types == ["ff->f", "dd->d"]

    def test_first_call_from_numba(self):
        """Calls from Numba-compiled code reach the compilation through a different method than
        calls from Python.

        This test fails if only the Python calls compile the signatures.
        """
        lazy_log = _make_lazy_log()

        @utils.njit
        def call_lazy_log(a):
            return lazy_log(a, 0.1)

        res = call_lazy_log(np.array([1.0]))
        assert res[0] == np.log(0.1)
        assert lazy_log.types == ["ff->f", "dd->d"]

    def test_add_after_first_call(self):
        """As with numba.vectorize with signatures, no signature can be added after compilation.

        This test fails if ``add`` compiles a new loop after the first call.
        """
        lazy_log = _make_lazy_log()
        lazy_log(1.0, 0.1)
        with pytest.raises(RuntimeError, match="compilation disabled"):
            lazy_log.add("complex128(complex128, complex128)")

    def test_first_call_from_numba_other_types(self):
        """From Numba-compiled code, inputs that can be safely cast to a signature are accepted and
        the others raise an error.

        This test fails if the first call from Numba only accepts exact matches of a signature.
        """
        int_log = _make_lazy_log()
        complex_log = _make_lazy_log()

        @utils.njit
        def call_int_log(a):
            return int_log(a, 1)

        @utils.njit
        def call_complex_log(a):
            return complex_log(a, 1j)

        res = call_int_log(np.array([1, 2]))
        assert res.dtype == np.float64
        assert np.all(res == 0.0)

        with pytest.raises(TypeError, match="does not support the input types"):
            call_complex_log(np.array([1.0]))

    def test_pickle_before_first_call(self):
        """Pickling keeps the signatures that are not compiled yet.

        This test fails if they are lost when pickling, and the unpickled function can't compile.
        """
        import pickle

        unpickled = pickle.loads(pickle.dumps(_make_lazy_log()))
        assert unpickled(np.array([1.0]), 0.1)[0] == np.log(0.1)
        assert unpickled.types == ["ff->f", "dd->d"]

    def test_compilation_and_freezing_are_atomic(self, monkeypatch):
        """The signatures are compiled, and the function frozen, while holding Numba's compiler
        lock, so that two threads calling the function for the first time cannot interleave.

        This test fails if the lazy compilation is not protected by the lock: one thread could
        then freeze the function while the other is still compiling, raising a RuntimeError.
        """
        from numba.core.compiler_lock import global_compiler_lock
        from numba.np.ufunc.dufunc import DUFunc

        locked = []

        def spy(method):
            # ``is_locked`` is true only if the *calling* thread already owns the lock, and
            # these two methods are called before they take it themselves
            def wrapper(self, *args, **kwargs):
                locked.append(global_compiler_lock.is_locked())
                return method(self, *args, **kwargs)

            return wrapper

        monkeypatch.setattr(DUFunc, "_compile_for_argtys", spy(DUFunc._compile_for_argtys))
        monkeypatch.setattr(DUFunc, "disable_compile", spy(DUFunc.disable_compile))

        lazy_log = _make_lazy_log()
        lazy_log(1.0, 0.1)

        # One call per signature, plus the call that freezes the function
        assert locked == [True, True, True]

    def test_compile_for_args_after_another_thread_compiled(self):
        """A thread whose call finds no loop, while another thread is compiling the signatures,
        has nothing left to compile once it gets the lock: NumPy then repeats its call.

        This test fails if it tries to compile the frozen function, raising a RuntimeError. It
        reproduces that state without threads, which would need a lucky interleaving.
        """
        lazy_log = _make_lazy_log()
        lazy_log(1.0, 0.1)
        assert lazy_log._compile_for_args(np.array([1.0]), np.array([0.1])) is None


def test_excess_variance_uses_unbiased_sample_variance():
    """The sample variance in excess_variance is normalised by 1/(N-1), as in
    Vaughan et al. (2003), eq. 6."""
    from stingray import Lightcurve

    counts = np.array([10, 14, 9, 13, 11, 15, 8, 12])
    lc = Lightcurve(np.arange(counts.size), counts, err=np.sqrt(counts))
    # Squared deviations from the mean (11.5) sum to 42; the mean err**2 is 11.5
    expected_xs = 42 / 7 - 11.5

    var_xs, _ = utils.excess_variance(lc, normalization="none")
    var_nxs, _ = utils.excess_variance(lc, normalization="norm_xs")
    assert np.isclose(var_xs, expected_xs)
    assert np.isclose(var_nxs, expected_xs / 11.5**2)


@pytest.mark.parametrize("rms", [0.0, 0.2])
def test_excess_variance_poisson_low_counts(rms):
    """For a Poisson light curve with a few counts per bin, the normalized excess variance
    recovers the intrinsic rms squared, with a finite error even when the estimate is negative."""
    from stingray import Lightcurve

    rng = np.random.default_rng(1234)
    n_bins = 2000
    rate = 3 * (1 + rms * rng.standard_normal(n_bins))
    lc = Lightcurve(np.arange(n_bins), rng.poisson(np.clip(rate, 0, None)), skip_checks=True)

    var_nxs, var_nxs_err = utils.excess_variance(lc, normalization="norm_xs")
    assert np.isfinite(var_nxs_err)
    assert np.abs(var_nxs - rms**2) < 3 * var_nxs_err


def test_excess_variance_without_error_bars_warns():
    """If the noise is unknown, the excess variance is the total variance, and a warning says
    that no noise is subtracted."""
    from stingray import Lightcurve

    counts = np.array([10, 14, 9, 13, 11, 15, 8, 12])
    lc = Lightcurve(np.arange(counts.size), counts, dt=1, err_dist="none")
    with pytest.warns(StingrayWarning, match="no noise is subtracted"):
        var_xs, _ = utils.excess_variance(lc, normalization="none")
    assert np.isclose(var_xs, np.var(counts, ddof=1))
