import numbers
import os
import re
import copy
import importlib.util
import random
import string
import sys
import warnings
import tempfile
from collections.abc import Iterable

import numpy as np
import scipy
from numpy import histogram as histogram_np
from numpy import histogram2d as histogram2d_np
from numpy import histogramdd as histogramdd_np
from astropy.io import fits
from .exceptions import StingrayWarning
from .loggingconfig import setup_logger

logger = setup_logger()

try:
    import pyfftw
    from pyfftw.interfaces.numpy_fft import (
        ifft,
        fft,
        fftfreq,
        fftn,
        ifftn,
        fftshift,
        fft2,
        ifftshift,
        rfft,
        rfftfreq,
    )

    pyfftw.interfaces.cache.enable()
    HAS_PYFFTW = True
    logger.info("Using PyFFTW")
except ImportError:
    from numpy.fft import ifft, fft, fftfreq, fftn, ifftn, fftshift, fft2, ifftshift, rfft, rfftfreq

    HAS_PYFFTW = False

# finufft is optional; it is needed for the unbinned NUFFT of event data.
HAS_FINUFFT = importlib.util.find_spec("finufft") is not None


def nufft(x, c, n_modes, eps=1e-9):
    """Type-1 NUFFT with the same conventions as numpy ``fft``.

    Calculates :math:`F_k = \\sum_j c_j \\exp(-i k x_j)` with ``finufft``.
    ``isign=-1`` gives the same sign convention as ``fft``, and
    ``modeord=1`` the same order of the output frequencies
    (``0, 1, ..., -2, -1``).

    Parameters
    ----------
    x : float `np.array`
        Non-uniform points, in radians (e.g. :math:`2\\pi t_j / T`)
    c : complex `np.array`
        Strengths (weights) of the points
    n_modes : int
        Number of Fourier modes to calculate

    Other Parameters
    ----------------
    eps : float, default 1e-9
        Requested relative precision

    Returns
    -------
    ft : complex `np.array`
        The Fourier amplitudes, in the same order as the output of ``fft``

    Raises
    ------
    ImportError
        If ``finufft`` is not installed
    """
    from finufft import nufft1d1

    return nufft1d1(x, c, n_modes, eps=eps, isign=-1, modeord=1)


# If numba is installed, import jit. Otherwise, define an empty decorator with
# the same name.


def _numba_import_warning(error):
    """Explain that numba is not being used, quoting the error that says why.

    Numba usually lags new NumPy releases, so an *installed* numba often fails to
    import with something like "Numba needs NumPy 2.4 or less". Reporting that as
    a missing package sends users looking in the wrong place, so the original
    error is part of the message.
    """
    return (
        f"Numba is not being used, so some functionality might be slower. "
        f"Importing it failed with: {error}"
    )


try:
    from numba import jit

    HAS_NUMBA = True
except ImportError as e:
    warnings.warn(_numba_import_warning(e))
    HAS_NUMBA = False
    NumbaValueError = NumbaNotImplementedError = TypingError = Exception

    def njit(f=None, *args, **kwargs):
        def decorator(func, *a, **kw):
            return func

        if callable(f):
            return f
        else:
            return decorator

    jit = njit

    def vectorize(*args, **kwargs):
        def decorator(func, *a, **kw):
            return np.vectorize(func)

        return decorator

    def _to_double_precision(value):
        """Convert float and complex values with less than double precision to double precision."""
        value = np.asarray(value)
        if value.dtype.kind == "f" and value.dtype.itemsize < 8:
            return value.astype(np.float64)
        if value.dtype.kind == "c" and value.dtype.itemsize < 16:
            return value.astype(np.complex128)
        return value

    def lazy_vectorize(signatures, **kwargs):
        # As the Numba version with float64 signatures, compute float32 inputs in float64
        def decorator(func):
            vectorized = np.vectorize(func)

            def wrapper(*args):
                result = vectorized(*[_to_double_precision(arg) for arg in args])
                # A ufunc returns a scalar when every input is a scalar; np.vectorize
                # returns a zero-dimensional array instead.
                return result[()] if result.ndim == 0 else result

            wrapper.__name__ = func.__name__
            wrapper.__doc__ = func.__doc__
            return wrapper

        return decorator

    def generic(*args, **kwargs):
        return None

    float32 = float64 = int32 = int64 = generic

    def prange(x):
        return range(x)


if HAS_NUMBA:
    from numba import njit, prange, vectorize, float32, float64, int32, int64

    from numba.core.errors import NumbaValueError, NumbaNotImplementedError, TypingError
    from numba.core import sigutils
    from numba.core.compiler_lock import global_compiler_lock
    from numba.np.numpy_support import ufunc_find_matching_loop
    from numba.np.ufunc.dufunc import DUFunc

    class _LazyDUFunc(DUFunc):
        """Vectorized function compiled for a fixed list of signatures at its first call.

        With a list of signatures, ``numba.vectorize`` compiles all of them when the
        module is imported, which takes time even when they are loaded from the cache.
        Without signatures, it compiles a new loop for each new combination of input
        types, and NumPy uses the first loop that accepts the inputs: e.g., after a call
        with a float64 and a float32 array, a call with a float64 array and a Python
        float would compute in float32.

        This class compiles all the signatures, in the given order, the first time the
        function is called (from Python or from Numba-compiled code), and then disables
        the compilation of other signatures, as ``numba.vectorize`` does when the
        signatures are given.
        """

        def __init__(self, py_func, signatures, **kwargs):
            super().__init__(py_func, **kwargs)
            self._lazy_signatures = list(signatures)

        @global_compiler_lock
        def _compile_lazy_signatures(self):
            """Compile the signatures, if not done yet. Return True if they were compiled now.

            Numba's compiler lock makes compiling the signatures and freezing the function
            atomic: without it, two threads calling the function for the first time could
            both start compiling, and the one that gets there first would freeze the
            function while the other is still compiling, raising a ``RuntimeError``. It is
            the same lock that ``DUFunc._compile_for_argtys`` takes, and it is reentrant, so
            taking it here cannot deadlock with the compilation of a Numba-compiled caller.
            """
            signatures = getattr(self, "_lazy_signatures", None)
            if not signatures:
                return False
            for sig in signatures:
                super()._compile_for_argtys(*sigutils.normalize_signature(sig))
            self._lazy_signatures = None
            self.disable_compile()
            return True

        def _compile_for_args(self, *args, **kws):
            # Called from Python when no loop accepts the inputs. After compiling, the
            # call is repeated, and NumPy chooses the loop (or raises) as for any ufunc
            if self._compile_lazy_signatures() or self._frozen:
                # NumPy does not hold any lock here, so another thread may have compiled
                # the signatures in the meantime: there is nothing left to compile
                return
            return super()._compile_for_args(*args, **kws)  # pragma: no cover

        def _compile_for_argtys(self, argtys, return_type=None):
            # Called when typing a call from Numba-compiled code, and by ``add``. Numba only
            # gets here if the function is not frozen yet, and it holds the compiler lock from
            # that check to this call, so no other thread can have frozen it in between
            if not self._compile_lazy_signatures():
                return super()._compile_for_argtys(argtys, return_type)

            # Numba-compiled callers expect a loop for these types
            if ufunc_find_matching_loop(self, argtys) is None:
                raise TypeError(f"{self.__name__} does not support the input types {argtys}")
            for sig, cres in self._dispatcher.overloads.items():
                if sig.args == argtys:
                    return cres
            return None

        def _reduce_states(self):
            return dict(super()._reduce_states(), signatures=self._lazy_signatures)

        @classmethod
        def _rebuild(cls, signatures, **states):
            self = super()._rebuild(**states)
            self._lazy_signatures = signatures
            return self

    def lazy_vectorize(signatures, identity=None, cache=False, **targetoptions):
        """Like ``numba.vectorize`` with signatures, but compile at the first call.

        Parameters
        ----------
        signatures : list
            The signatures to compile, in order of preference: NumPy uses the first
            one that accepts the input types without losing precision.

        Other Parameters
        ----------------
        identity, cache, **targetoptions :
            As in ``numba.vectorize``
        """

        def decorator(func):
            kwargs = dict(identity=identity, targetoptions=targetoptions)
            if not cache:
                return _LazyDUFunc(func, signatures, **kwargs)
            try:
                return _LazyDUFunc(func, signatures, cache=True, **kwargs)
            except RuntimeError:
                # As in cached_njit, defined below
                return _LazyDUFunc(func, signatures, **kwargs)

        return decorator


def cached_njit(func):
    """Like ``numba.njit(nogil=True)``, but keep the compiled function on disk if possible.

    The function is compiled only once, and not again in each new Python process. If there is
    no folder where Numba can write (e.g. in a container with a read-only file system), Numba
    raises a ``RuntimeError`` as soon as the function is defined, that is, when Stingray is
    imported. In this case, the function is compiled in each process.
    """
    try:
        return njit(nogil=True, cache=True)(func)
    except RuntimeError:
        return njit(nogil=True)(func)


try:
    from tqdm import tqdm as show_progress
except ImportError:

    def show_progress(a):
        return a


def mad(data, c=0.6744897501960817, axis=0):
    """
    Median Absolute Deviation (MAD) along an axis.

    Equivalent to ``statsmodels.robust.mad``, which this used to be imported
    from. Importing statsmodels costs about half a second, and this is the only
    thing stingray needed from it at import time. Extended-precision input is
    handled better than statsmodels handled it: see the note below.

    Parameters
    ----------
    data : iterable
        The data along which to calculate the MAD

    c : float, optional
        The normalization constant, ``scipy.stats.norm.ppf(3/4.)``. Dividing by
        it makes the result a consistent estimator of the standard deviation of
        normally distributed data.

    axis : int or None, optional, default ``0``
        Axis along which to calculate ``mad``. Pass ``None`` to calculate it
        over the flattened array.

    Examples
    --------
    >>> assert np.isclose(mad([1.0, 1.0, 2.0, 2.0]), 0.7413011092528009)

    Notes
    -----
    The medians are taken in at least double precision, as statsmodels took them.
    Left in single precision they are visibly worse: for float32 samples around
    1e8, where the spacing between representable values is 8, the result comes out
    half as large again. Promoting rather than casting to float64 means that input
    carrying *more* than double precision keeps it, which statsmodels did not do --
    it reduced float128 to float64 and so threw away the very precision the caller
    had gone to the trouble of providing.
    """
    from scipy.stats import median_abs_deviation

    data = np.asanyarray(data)
    data = data.astype(np.promote_types(data.dtype, np.float64), copy=False)
    return median_abs_deviation(data, axis=axis, scale=c)


__all__ = [
    "make_1d_arrays_into_nd",
    "make_nd_into_arrays",
    "simon",
    "rebin_data",
    "rebin_data_log",
    "look_for_array_in_array",
    "is_string",
    "is_iterable",
    "order_list_of_arrays",
    "optimal_bin_time",
    "contiguous_regions",
    "is_int",
    "get_random_state",
    "baseline_als",
    "excess_variance",
    "create_window",
    "poisson_symmetrical_errors",
    "standard_error",
    "nearest_power_of_two",
    "find_nearest",
    "check_isallfinite",
    "heaviside",
    "make_dictionary_lowercase",
    "is_fits_file",
]


def make_dictionary_lowercase(dictionary, recursive=False):
    """Make all keys of a dictionary lowercase.

    Optionally, if some values are dictionaries, they can be made lowercase too.

    Parameters
    ----------
    dictionary : dict
        The dictionary to be made lowercase

    Other Parameters
    ----------------
    recursive : bool
        If ``True``, make all keys of nested dictionaries lowercase too.

    Examples
    --------
    >>> d1 = {"A": 1, "B": 2, "C": {"D": 3, "E": {"F": 4}}}
    >>> d2 = make_dictionary_lowercase(d1)
    >>> assert d2 == {"a": 1, "b": 2, "c": {"D": 3, "E": {"F": 4}}}
    >>> d3 = make_dictionary_lowercase(d1, recursive=True)
    >>> assert d3 == {"a": 1, "b": 2, "c": {"d": 3, "e": {"f": 4}}}
    """
    new_dict = {}
    for key, value in dictionary.items():
        if recursive and isinstance(value, dict):
            value = make_dictionary_lowercase(value, recursive=True)

        new_dict[key.lower()] = value

    return new_dict


def force_array(x):
    """Convert an input to a numpy array.

    If it is not iterable, convert to a 1-element array.

    Parameters
    ----------
    x : iterable or number
        The input to be converted

    Returns
    -------
    x : numpy.ndarray
        The input converted to a numpy array

    Examples
    --------
    >>> assert isinstance(force_array(1), np.ndarray)
    >>> assert isinstance(force_array([1]), np.ndarray)
    """
    if not isinstance(x, Iterable):
        x = [x]

    return np.asanyarray(x)


@njit()
def heaviside(x):
    """Heaviside function. Returns 1 if x>0, and 0 otherwise.

    Examples
    --------
    >>> heaviside(2)
    1
    >>> heaviside(-1)
    0
    """
    if x >= 0:
        return 1
    else:
        return 0


@njit
def any_complex_in_array(array):
    """Check if any element of an array is complex.

    Examples
    --------
    >>> any_complex_in_array(np.array([1, 2, 3]))
    False
    >>> assert any_complex_in_array(np.array([1, 2 + 1.j, 3]))
    """
    for a in array:
        if np.iscomplex(a):
            return True
    return False


def make_nd_into_arrays(array: np.ndarray, label: str) -> dict:
    """If an array is n-dimensional, make it into many 1-dimensional arrays.

    Call additional dimensions, e.g. ``_dimN_M``. See examples below.

    Parameters
    ----------
    array : ``np.ndarray``
        Input data
    label : `str`
        Label for the array

    Returns
    -------
    data : `dict`
        Dictionary of arrays. Defaults to ``{label: array}`` if ``array`` is 1-dimensional,
        otherwise, e.g.: ``{label_dim1_2_3: array[1, 2, 3], ... }``

    Examples
    --------
    >>> a1, a2, a3 = np.arange(3), np.arange(3, 6), np.arange(6, 9)
    >>> A = np.array([a1, a2, a3]).T
    >>> data = make_nd_into_arrays(A, "test")
    >>> assert np.array_equal(data["test_dim0"], a1)
    >>> assert np.array_equal(data["test_dim1"], a2)
    >>> assert np.array_equal(data["test_dim2"], a3)
    >>> A3 = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
    >>> data = make_nd_into_arrays(A3, "test")
    >>> assert np.array_equal(data["test_dim0_0"], [1, 5])
    """
    data = {}
    array = np.asanyarray(array)
    shape = np.shape(array)
    ndim = len(shape)
    if ndim <= 1:
        data[label] = array
    else:
        for i in range(shape[1]):
            new_label = f"_dim{i}" if "_dim" not in label else f"_{i}"
            dumdata = make_nd_into_arrays(array[:, i], label=label + new_label)
            data.update(dumdata)
    return data


def get_dimensions_from_list_of_column_labels(labels: list, label: str) -> list:
    """Get the dimensions of a multi-dimensional array from a list of column labels.

    Examples
    --------
    >>> labels = ['test_dim0_0', 'test_dim0_1', 'test_dim0_2',
    ...           'test_dim1_0', 'test_dim1_1', 'test_dim1_2', 'test', 'bu']
    >>> keys, dimensions = get_dimensions_from_list_of_column_labels(labels, "test")
    >>> for key0, key1 in zip(labels[:6], keys): assert key0 == key1
    >>> assert np.array_equal(dimensions, [2, 3])
    """
    all_keys = []
    count_dimensions = None
    for key in labels:
        if label not in key:
            continue
        match = re.search("^" + label + r"_dim([0-9]+(_[0-9]+)*)", key)
        if match is None:
            continue
        all_keys.append(key)
        new_count_dimensions = [int(val) for val in match.groups()[0].split("_")]
        if count_dimensions is None:
            count_dimensions = np.array(new_count_dimensions)
        else:
            count_dimensions = np.max([count_dimensions, new_count_dimensions], axis=0)

    return sorted(all_keys), count_dimensions + 1


def make_1d_arrays_into_nd(data: dict, label: str) -> np.ndarray:
    """Literally the opposite of make_nd_into_arrays.

    Call additional dimensions, e.g. ``_dimN_M``

    Parameters
    ----------
    data : dict
        Input data
    label : `str`
        Label for the array

    Returns
    -------
    array : ``np.array``
        N-dimensional array that was stored in the data.

    Examples
    --------
    >>> a1, a2, a3 = np.arange(3), np.arange(3, 6), np.arange(6, 9)
    >>> A = np.array([a1, a2, a3]).T
    >>> data = make_nd_into_arrays(A, "test")
    >>> A_ret = make_1d_arrays_into_nd(data, "test")
    >>> assert np.array_equal(A, A_ret)
    >>> A = np.array([[[1, 2, 12], [3, 4, 34]],
    ...               [[5, 6, 56], [7, 8, 78]],
    ...               [[9, 10, 910], [11, 12, 1112]],
    ...               [[13, 14, 1314], [15, 16, 1516]]])
    >>> data = make_nd_into_arrays(A, "_test")
    >>> A_ret = make_1d_arrays_into_nd(data, "_test")
    >>> assert np.array_equal(A, A_ret)
    >>> data = make_nd_into_arrays(a1, "_test")
    >>> A_ret = make_1d_arrays_into_nd(data, "_test")
    >>> assert np.array_equal(a1, A_ret)
    """

    if label in list(data.keys()):
        return data[label]

    # Get the dimensionality of the data
    dim = 0
    all_keys = []

    all_keys, dimensions = get_dimensions_from_list_of_column_labels(list(data.keys()), label)
    arrays = np.array([np.array(data[key]) for key in all_keys])

    return arrays.T.reshape([len(arrays[0])] + list(dimensions))


@njit
def _check_isallfinite_numba(array):
    """Check if all elements of an array are finite.

    This is faster than ``np.isfinite`` for large arrays, because it
    exits at the first occurrence of a non-finite value.

    Examples
    --------
    >>> assert _check_isallfinite_numba(np.array([1., 2., 3.]))
    >>> _check_isallfinite_numba(np.array([1., np.inf, 3.]))
    False
    """
    for a in array:
        if not np.isfinite(a):
            return False
    return True


def check_isallfinite(array):
    """Check if all elements of an array are finite.

    Calls ``_check_isallfinite_numba`` if numba is installed, otherwise
    it uses ``np.isfinite``.

    Examples
    --------
    >>> assert check_isallfinite([1, 2, 3])
    >>> check_isallfinite([1, np.inf, 3])
    False
    >>> check_isallfinite([1, np.nan, 3])
    False
    """
    if HAS_NUMBA:
        # Numba is very picky about the type of the input array. If an exception
        # occurs in the numba-compiled function, use the default Numpy implementation.
        try:
            return _check_isallfinite_numba(np.asanyarray(array))
        except Exception:
            pass
    return bool(np.all(np.isfinite(array)))


def is_sorted(array):
    """Check if an array is sorted.

    Checks if an array has extended precision before calling the
    ``is_sorted`` numba-compiled function.

    Parameters
    ----------
    array : iterable
        The array to be checked

    Returns
    -------
    is_sorted : bool
        True if the array is sorted, False otherwise
    """

    array = np.asanyarray(array)
    # If the array is empty or has only one element, it is sorted
    if array.size <= 1:
        return True

    # If Numba is not installed, use numpy's implementation
    if not HAS_NUMBA:
        return np.all(np.diff(array) >= 0)
    # Test if value is compatible with Numba's type system
    try:
        _is_sorted_numba(array[:2])
    except (NumbaValueError, TypingError):
        array = array.astype(float)

    return _is_sorted_numba(array)


@njit()
def _is_sorted_numba(array):
    """Check if an array is sorted.

    .. note::
        The array cannot have extended precision.
        This function should always be wrapped into a function that
        checks the type of the array and converts it to float if needed.

    Parameters
    ----------
    array : iterable
        The array to be checked

    Returns
    -------
    is_sorted : bool
        True if the array is sorted, False otherwise
    """
    for i in prange(len(array) - 1):
        if array[i] > array[i + 1]:
            return False
    return True


def _root_squared_mean(array):
    array = np.asanyarray(array)
    return np.sqrt(np.sum(array**2)) / array.size


def simon(message, **kwargs):
    """The Statistical Interpretation MONitor.

    A warning system designed to always remind the user that Simon
    is watching him/her.

    Parameters
    ----------
    message : string
        The message that is thrown

    kwargs : dict
        The rest of the arguments that are passed to ``warnings.warn``.
        ``category`` defaults to :class:`stingray.exceptions.StingrayWarning`.
    """

    kwargs.setdefault("category", StingrayWarning)
    warnings.warn("SIMON says: {0}".format(message), **kwargs)


def _round_if_close(values, tolerance):
    """Round to the nearest integer the values that are closer to it than ``tolerance``."""
    nearest = np.rint(values)
    return np.where(np.abs(values - nearest) < tolerance, nearest, values)


def _sum_between_edges(y, edges, power=1):
    """Sum the samples of ``y`` (along the last axis) between consecutive edges.

    Edges are in units of samples, and can be fractional: between 0.5 and 2, we sum half of
    the first sample and all of the second. Fractions are elevated to ``power`` (2 is needed
    to propagate variances).

    Examples
    --------
    >>> y = np.array([2, 4, 6, 8])
    >>> assert np.allclose(_sum_between_edges(y, np.array([0.5, 2, 2.25, 2.5, 4])), [5, 1.5, 1.5, 11])
    """
    start, stop = edges[:-1], edges[1:]
    # First and last whole samples, and the fractions of samples before and after them.
    first, last = np.ceil(start).astype(int), np.floor(stop).astype(int)
    before, after = first - start, stop - last
    # If the edges are inside the same sample, there is a single fraction
    same = first > last
    before = np.where(same, stop - start, before)
    after = np.where(same, 0, after)

    # An additional zero, so that indices can point to the end of the data.
    y = np.concatenate([y, np.zeros_like(y[..., :1])], axis=-1)
    total = np.zeros(y.shape[:-1] + start.shape, dtype=np.result_type(y.dtype, float))

    whole = last > first
    if np.any(whole):
        # reduceat also sums the samples between one bin and the next: take every other sum
        indices = np.column_stack([first[whole], last[whole]]).ravel()
        total[..., whole] = np.add.reduceat(y, indices, axis=-1)[..., ::2]

    for fraction, index in ((before, first - 1), (after, last)):
        good = fraction > 0
        total[..., good] += y[..., index[good]] * fraction[good] ** power

    return total


def rebin_data(x, y, dx_new, yerr=None, method="sum", dx=None):
    """Rebin some data to an arbitrary new data resolution. Either sum
    the data points in the new bins or average them.

    Parameters
    ----------
    x: iterable
        The dependent variable with some resolution, which can vary throughout
        the time series.

    y: iterable
        The independent variable to be binned. It can be a matrix, whose rows are
        rebinned all at once. Its last axis corresponds to ``x``.

    dx_new: float
        The new resolution of the dependent variable ``x``

    Other parameters
    ----------------
    yerr: iterable, optional
        The uncertainties of ``y``, to be propagated during binning. Same shape as ``y``.

    method: {``sum`` | ``average`` | ``mean``}, optional, default ``sum``
        The method to be used in binning. Either sum the samples ``y`` in
        each new bin of ``x``, or take the arithmetic mean.

    dx: float
        The old resolution (otherwise, calculated from difference between
        time bins)

    Returns
    -------
    xbin: numpy.ndarray
        The midpoints of the new bins in ``x``

    ybin: float numpy.ndarray
        The binned quantity ``y``

    ybin_err: float numpy.ndarray
        The uncertainties of the binned values of ``y``.

    step_size: float
        The size of the binning step, in number of old bins per new bin. If the old
        resolution is variable, this is an array with one value per new bin.

    Examples
    --------
    >>> x = np.arange(0, 100, 0.01)
    >>> y = np.ones(x.size)
    >>> yerr = np.ones(x.size) * 2  # Each point has σ=2
    >>> xbin, ybin, ybinerr, step_size = rebin_data(
    ...     x, y, 4, yerr=yerr, method='sum', dx=0.01)
    >>> assert np.allclose(ybin, 400)
    >>> assert np.allclose(ybinerr, 40)  # sqrt(400 * 2**2) = 40
    >>> xbin, ybin, ybinerr, step_size = rebin_data(
    ...     x, y, 4, yerr=yerr, method='mean')
    >>> assert np.allclose(ybin, 1)
    >>> assert np.allclose(ybinerr, 0.1)  # sqrt(400 * 2**2) / 400 = 0.1
    """

    if method not in ["sum", "mean", "avg", "average", "arithmetic mean"]:
        raise ValueError(
            "Method for summing or averaging not recognized. Please enter either 'sum' or 'mean'."
        )

    x = np.asanyarray(x)
    y = np.asanyarray(y)

    if isinstance(dx, Iterable):
        dx_old = np.asanyarray(dx)
    elif dx is None or dx == 0:
        dx_old = np.diff(x)
    else:
        dx_old = np.array([dx])

    if np.any(dx_new < dx_old):
        raise ValueError("New frequency resolution must be larger than old frequency resolution.")

    # Edges of the old bins, from the start of the data.
    # Assumes that the points given in ``x`` correspond to the left bin edges
    old_edges = np.append(x - x[0], x[-1] - x[0] + dx_old[-1]).astype(float)

    # Count only full bins. Numbers closer to an integer than the precision of ``x`` are
    # that integer, or else rounding errors would add or drop bins.
    x_precision = 8 * np.spacing(float(np.max(np.abs(x))))
    nbins = int(_round_if_close(old_edges[-1] / dx_new, 1e-9 + x_precision / dx_new))

    # Edges of the new bins, in units of old bins: 2.5 is halfway through the third bin
    # (np.interp does not accept long doubles)
    new_edges = (np.arange(nbins + 1) * dx_new).astype(float)
    edges = np.interp(new_edges, old_edges, np.arange(old_edges.size))
    edges = _round_if_close(edges, 1e-9 + x_precision / np.min(dx_old))
    step_size = np.diff(edges)

    ybin = _sum_between_edges(y, edges)
    if yerr is None:
        ybinerr = np.zeros_like(ybin)
    else:
        ybinerr = np.sqrt(_sum_between_edges(np.asanyarray(yerr) ** 2, edges, power=2))

    if method != "sum":
        ybin = ybin / step_size
        ybinerr = ybinerr / step_size

    dx_var = np.var(dx_old) / np.mean(dx_old)

    if np.size(dx_old) == 1 or dx_var < 1e-6:
        if nbins == 0:
            raise ValueError("The new resolution is longer than the data.")
        step_size = step_size[0]

    new_x0 = (x[0] - (0.5 * dx_old[0])) + (0.5 * dx_new)
    xbin = np.arange(nbins) * dx_new + new_x0

    return xbin, ybin, ybinerr, step_size


def rebin_data_log(x, y, f, yerr=None, dx=None, y_err=None):
    """Logarithmic re-bin of some data. Particularly useful for the power
    spectrum.

    The new dependent variable depends on the previous dependent variable
    modified by a factor f:

    .. math::

        d\\nu_j = d\\nu_{j-1} (1+f)

    Parameters
    ----------
    x: iterable
        The dependent variable with some resolution ``dx_old = x[1]-x[0]``

    y: iterable
        The independent variable to be binned

    f: float
        The factor of increase of each bin wrt the previous one.

    Other Parameters
    ----------------
    yerr: iterable, optional
        The uncertainties of ``y`` to be propagated during binning.

    dx: float, optional
        The binning step of the initial ``x``

    y_err: iterable, optional
        Deprecated alias for ``yerr``. Passing it raises a ``DeprecationWarning``,
        and it is ignored if ``yerr`` is given as well.

    Returns
    -------
    xbin: numpy.ndarray
        The midpoints of the new bins in ``x``

    ybin: numpy.ndarray
        The binned quantity ``y``

    ybin_err: numpy.ndarray
        The uncertainties of the binned values of ``y``

    step_size: float
        The size of the binning step
    """

    if y_err is not None:
        warnings.warn(
            "The ``y_err`` argument of rebin_data_log is deprecated; use ``yerr`` instead.",
            DeprecationWarning,
        )
        if yerr is None:
            yerr = y_err

    dx_init = apply_function_if_none(dx, np.diff(x), np.median)
    x = np.asanyarray(x)
    y = np.asanyarray(y)
    yerr = np.asanyarray(apply_function_if_none(yerr, y, np.zeros_like))

    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must be of the same length!")
    if y.shape[0] != yerr.shape[0]:
        raise ValueError("y and yerr must be of the same length!")

    minx = x[0] * 0.5  # frequency to start from
    maxx = x[-1]  # maximum frequency to end
    binx_for_stats = [minx, minx + dx_init]  # first
    dx = dx_init  # the frequency resolution of the first bin

    # until we reach the maximum frequency, increase the width of each
    # frequency bin by f
    while binx_for_stats[-1] <= maxx:
        binx_for_stats.append(binx_for_stats[-1] + dx * (1.0 + f))
        dx = binx_for_stats[-1] - binx_for_stats[-2]

    binx_for_stats = np.asanyarray(binx_for_stats)

    real = y.real
    real_err = yerr.real
    # compute the mean of the ys that fall into each new frequency bin.
    # we cast to np.double due to scipy's bad handling of longdoubles
    binx, bin_edges, binno = scipy.stats.binned_statistic(
        x.astype(np.double), x.astype(np.double), statistic="mean", bins=binx_for_stats
    )

    biny, bin_edges, binno = scipy.stats.binned_statistic(
        x.astype(np.double), real.astype(np.double), statistic="mean", bins=binx_for_stats
    )

    biny_err, bin_edges, binno = scipy.stats.binned_statistic(
        x.astype(np.double),
        real_err.astype(np.double),
        statistic=_root_squared_mean,
        bins=binx_for_stats,
    )

    if np.iscomplexobj(y):
        imag = y.imag
        biny_imag, bin_edges, binno = scipy.stats.binned_statistic(
            x.astype(np.double), imag.astype(np.double), statistic="mean", bins=binx_for_stats
        )

        biny = biny + 1j * biny_imag

    if np.iscomplexobj(yerr):
        imag_err = yerr.imag

        biny_err_imag, bin_edges, binno = scipy.stats.binned_statistic(
            x.astype(np.double),
            imag_err.astype(np.double),
            statistic=_root_squared_mean,
            bins=binx_for_stats,
        )
        biny_err = biny_err + 1j * biny_err_imag

    # compute the number of powers in each frequency bin
    nsamples = np.array(
        [len(binno[np.where(binno == i)[0]]) for i in range(1, np.max(binno) + 1, 1)]
    )

    return binx, biny, biny_err, nsamples


def apply_function_if_none(variable, value, func):
    """
    Assign a function value to a variable if that variable has value ``None`` on input.

    Parameters
    ----------
    variable : object
        A variable with either some assigned value, or ``None``

    value : object
        A variable to go into the function

    func : function
        Function to apply to ``value``. Result is assigned to ``variable``

    Returns
    -------
        new_value : object
            The new value of ``variable``

    Examples
    --------
    >>> var = 4
    >>> value = np.zeros(10)
    >>> apply_function_if_none(var, value, np.mean)
    4
    >>> var = None
    >>> apply_function_if_none(var, value, lambda y: float(np.mean(y)))
    0.0
    """
    if variable is None:
        return func(value)
    else:
        return variable


def assign_value_if_none(value, default):
    """
    Assign a value to a variable if that variable has value ``None`` on input.

    Parameters
    ----------
    value : object
        A variable with either some assigned value, or ``None``

    default : object The value to assign to the variable ``value`` if
    ``value is None`` returns ``True``

    Returns
    -------
        new_value : object
            The new value of ``value``

    """
    return default if value is None else value


def look_for_array_in_array(array1, array2):
    """
    Find a subset of values in an array.

    Parameters
    ----------
    array1 : iterable
        An array with values to be searched

    array2 : iterable
        A second array which potentially contains a subset of values
        also contained in ``array1``

    Returns ------- array3 : iterable An array with the subset of values
    contained in both ``array1`` and ``array2``

    """
    return next((i for i in array1 if i in array2), None)


def is_string(s):
    """
    Portable function to answer whether a variable is a string.

    Parameters
    ----------
    s : object
        An object that is potentially a string

    Returns
    -------
    isstring : bool
        A boolean decision on whether ``s`` is a string or not
    """
    return isinstance(s, str)


def is_iterable(var):
    """Test if a variable  is an iterable.

    Parameters
    ----------
    var : object
        The variable to be tested for iterably-ness

    Returns
    -------
    is_iter : bool
        Returns ``True`` if ``var`` is an ``Iterable``, ``False`` otherwise
    """
    return isinstance(var, Iterable)


def order_list_of_arrays(data, order):
    """Sort an array according to the specified order.

    Parameters
    ----------
    data : iterable

    Returns
    -------
    data : list or dict
    """
    if hasattr(data, "items"):
        data = dict([(key, value[order]) for key, value in data.items()])
    elif is_iterable(data):
        data = [i[order] for i in data]
    else:
        data = None
    return data


def optimal_bin_time(fftlen, tbin):
    """Vary slightly the bin time to have a power of two number of bins.

    Given an FFT length and a proposed bin time, return a bin time
    slightly shorter than the original, that will produce a power-of-two number
    of FFT bins.

    Parameters
    ----------
    fftlen : int
        Number of positive frequencies in a proposed Fourier spectrum

    tbin : float
        The proposed time resolution of a light curve

    Returns
    -------
    res : float
        A time resolution that will produce a Fourier spectrum with ``fftlen`` frequencies and
        a number of FFT bins that are a power of two
    """

    return fftlen / (2 ** np.ceil(np.log2(fftlen / tbin)))


def contiguous_regions(condition):
    """Find contiguous ``True`` regions of the boolean array ``condition``.

    Return a 2D array where the first column is the start index of the region
    and the second column is the end index, found on [so-contiguous]_.

    Parameters
    ----------
    condition : bool array

    Returns
    -------
    idx : ``[[i0_0, i0_1], [i1_0, i1_1], ...]``
        A list of integer couples, with the start and end of each ``True`` blocks
        in the original array

    Notes
    -----
    .. [so-contiguous] https://stackoverflow.com/questions/4494404/find-large-number-of-consecutive-values-fulfilling-condition-in-a-numpy-array
    """
    # Find the indices of changes in "condition"
    diff = np.logical_xor(condition[1:], condition[:-1])
    (idx,) = diff.nonzero()
    # We need to start things after the change in "condition". Therefore,
    # we'll shift the index by 1 to the right.
    idx += 1
    if condition[0]:
        # If the start of condition is True prepend a 0
        idx = np.r_[0, idx]
    if condition[-1]:
        # If the end of condition is True, append the length of the array
        idx = np.r_[idx, condition.size]
    # Reshape the result into two columns
    idx = idx.reshape(-1, 2)
    return idx


def is_int(obj):
    """Test if object is an integer."""
    return isinstance(obj, (numbers.Integral, np.integer))


def get_random_state(random_state=None):
    """Return a Mersenne Twister pseudo-random number generator.

    Parameters
    ----------
    random_state : integer or ``numpy.random.RandomState``, optional, default ``None``

    Returns
    -------
    random_state : mtrand.RandomState object
    """
    if random_state is None:
        random_state = np.random.mtrand._rand
    else:
        if is_int(random_state):
            random_state = np.random.RandomState(random_state)
        elif not isinstance(random_state, np.random.RandomState):
            raise ValueError(
                "{value} can't be used to generate a numpy.random.RandomState".format(
                    value=random_state
                )
            )

    return random_state


def _offset(x, off):
    """An offset."""
    return off


def offset_fit(x, y, offset_start=0):
    """Fit a constant offset to the data.

    Parameters
    ----------
    x : array-like
    y : array-like
    offset_start : float
        Constant offset, initial value

    Returns
    -------
    offset : float
        Fitted offset
    """
    from scipy.optimize import curve_fit

    par, _ = curve_fit(_offset, x, y, [offset_start], maxfev=6000)
    return par[0]


def _als(y, lam, p, niter=10):
    """Baseline Correction with Asymmetric Least Squares Smoothing.

    Modifications to the routine from Eilers & Boelens 2005 [eilers-2005]_.
    The Python translation is partly from [so-als]_.

    Parameters
    ----------
    y : array-like
        the data series corresponding to ``x``
    lam : float
        the lambda parameter of the ALS method. This control how much the
        baseline can adapt to local changes. A higher value corresponds to a
        stiffer baseline
    p : float
        the asymmetry parameter of the ALS method. This controls the overall
        slope tollerated for the baseline. A higher value correspond to a
        higher possible slope

    Other parameters
    ----------------
    niter : int
        The number of iterations to perform

    Returns
    -------
    z : array-like, same size as ``y``
        Fitted baseline.

    References
    ----------
    .. [eilers-2005] https://www.researchgate.net/publication/228961729_Technical_Report_Baseline_Correction_with_Asymmetric_Least_Squares_Smoothing
    .. [so-als] https://stackoverflow.com/questions/29156532/python-baseline-correction-library

    """
    from scipy import sparse

    L = len(y)

    indptr = np.arange(0, L - 1, dtype=np.int32) * 3
    indices = np.vstack(
        (np.arange(0, L - 2).T, np.arange(0, L - 2).T + 1, np.arange(0, L - 2).T + 2)
    ).T.flatten()
    data = np.tile([1, -2, 1], L - 2)
    D = sparse.csc_array((data, indices, indptr), shape=(L, L - 2))

    w = np.ones(L)
    for _ in range(niter):
        # ``dia_array`` rather than ``diags_array``, which only exists from
        # scipy 1.11 and this package still supports 1.10.
        W = sparse.dia_array((w[np.newaxis, :], [0]), shape=(L, L))
        Z = W + lam * D.dot(D.transpose())
        z = sparse.linalg.spsolve(Z, w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def fix_segment_size_to_integer_samples(segment_size, dt, tolerance=0.01):
    """Fix segment size to an integer number of time bins (in the light curve).

    In the most common case, it will be reduced to an integer number of bins,
    approximating to the lower integer. However, when it is close to the next
    integer, it will be approximated to the higher integer.

    Parameters
    ----------
    segment_size : float
        The segment size in seconds
    dt : float
        The sample time in seconds

    Other Parameters
    ----------------
    tolerance : float
        The tolerance to consider when approximating to the higher integer

    Returns
    -------
    segment_size : float
        The segment size in seconds, fixed to an integer number of bins
    n_bin : int
        The number of bins in the segment

    Examples
    --------
    >>> seg, n = fix_segment_size_to_integer_samples(1.0, 0.1)
    >>> assert seg == 1.0, n == 10
    >>> seg, n = fix_segment_size_to_integer_samples(0.999, 0.1)
    >>> assert seg == 1.0, n == 10
    """
    n_bin_float = segment_size / dt
    n_bin_down = np.floor(segment_size / dt)
    n_bin_up = np.ceil(segment_size / dt)
    n_bin = n_bin_down

    if n_bin_up - n_bin_float < tolerance:
        n_bin = n_bin_up

    segment_size = n_bin * dt
    return segment_size, int(n_bin)


def baseline_als(x, y, lam=None, p=None, niter=10, return_baseline=False, offset_correction=False):
    """Baseline Correction with Asymmetric Least Squares Smoothing.

    Parameters
    ----------
    x : array-like
        the sample time/number/position
    y : array-like
        the data series corresponding to ``x``
    lam : float
        the lambda parameter of the ALS method. This control how much the
        baseline can adapt to local changes. A higher value corresponds to a
        stiffer baseline
    p : float
        the asymmetry parameter of the ALS method. This controls the overall
        slope tolerated for the baseline. A higher value correspond to a
        higher possible slope

    Other Parameters
    ----------------
    niter : int
        The number of iterations to perform
    return_baseline : bool
        return the baseline?
    offset_correction : bool
        also correct for an offset to align with the running mean of the scan

    Returns
    -------
    y_subtracted : array-like, same size as ``y``
        The initial time series, subtracted from the trend
    baseline : array-like, same size as ``y``
        Fitted baseline. Only returned if return_baseline is ``True``

    Examples
    --------
    >>> x = np.arange(0, 10, 0.01)
    >>> y = np.zeros_like(x) + 10
    >>> ysub = baseline_als(x, y)
    >>> assert np.all(ysub < 0.001)
    """

    if lam is None:
        lam = 1e11
    if p is None:
        p = 0.001

    z = _als(y, lam, p, niter=niter)

    ysub = y - z
    offset = 0
    if offset_correction:
        std = mad(ysub)
        good = np.abs(ysub) < 10 * std
        if len(x[good]) < 10:
            good = np.ones(len(x), dtype=bool)
            warnings.warn(
                "Too few bins to perform baseline offset correction precisely. Beware of results"
            )
        offset = offset_fit(x[good], ysub[good], 0)

    if return_baseline:
        return ysub - offset, z + offset
    else:
        return ysub - offset


def _noise_variance(lc):
    """Variance per bin expected from the noise alone."""
    if lc.err_dist.lower() == "poisson":
        # The symmetrical Poisson error bars of the light curve overestimate the
        # variance at low counts.
        return np.mean(lc.counts)
    variance = np.mean(lc.counts_err**2)
    if lc.err_dist.lower() == "none" and variance == 0:
        simon(
            "The light curve has err_dist='none' and no error bars: no noise is subtracted from "
            "the variance. Please use err_dist='poisson', or err_dist='gauss' with error bars."
        )
    return variance


def excess_variance(lc, normalization="fvar"):
    r"""Calculate the excess variance.

    Vaughan et al. 2003, MNRAS 345, 1271 give three measurements of source
    intrinsic variance: if a light curve has a total variance of :math:`S^2`
    (the sample variance, normalized by :math:`1/(N-1)`),
    and each point has an error bar :math:`\sigma_{err}`, the *excess variance*
    is defined as

    .. math:: \sigma_{XS} = S^2 - \overline{\sigma_{err}}^2;

    the *normalized excess variance* is the excess variance divided by the
    square of the mean intensity:

    .. math:: \sigma_{NXS} = \dfrac{\sigma_{XS}}{\overline{x}^2};

    the *fractional mean square variability amplitude*, or
    :math:`F_{var}`, is finally defined as

    .. math:: F_{var} = \sqrt{\dfrac{\sigma_{XS}}{\overline{x}^2}}

    If ``lc.err_dist`` is ``"poisson"``, the mean squared error
    :math:`\overline{\sigma_{err}^2}` is the mean counts per bin, the expected
    Poisson variance, and the error bars of the light curve are not used. To
    use your own error bars, set ``lc.err_dist = "gauss"``. If ``lc.err_dist`` is
    ``"none"`` and there are no error bars, no noise is subtracted, with a warning.
    If the excess variance is negative, :math:`F_{var}` and its error are NaN.

    Parameters
    ----------
    lc : a :class:`~stingray.Lightcurve` object
    normalization : str
        if ``fvar``, return the fractional mean square variability :math:`F_{var}`.
        If ``none``, return the unnormalized excess variance variance
        :math:`\sigma_{XS}`. If ``norm_xs``, return the normalized excess variance
        :math:`\sigma_{XS}`
    Returns
    -------
    var_xs : float
    var_xs_err : float
    """
    mean_lc = np.mean(lc.counts)
    lc_mean_var = _noise_variance(lc)
    lc_actual_var = np.var(lc.counts, ddof=1)
    var_xs = lc_actual_var - lc_mean_var
    var_nxs = var_xs / mean_lc**2

    with np.errstate(invalid="ignore", divide="ignore"):
        fvar = np.sqrt(var_nxs)

    N = len(lc.counts)
    var_nxs_err_A = np.sqrt(2 / N) * lc_mean_var / mean_lc**2
    # Vaughan et al. (2003), eq. 11, with F_var^2 clipped at zero
    var_nxs_err_B = np.sqrt(lc_mean_var / N) * 2 * np.sqrt(max(var_nxs, 0)) / mean_lc
    var_nxs_err = np.sqrt(var_nxs_err_A**2 + var_nxs_err_B**2)

    with np.errstate(invalid="ignore", divide="ignore"):
        fvar_err = var_nxs_err / (2 * fvar)

    if normalization == "fvar":
        return fvar, fvar_err
    elif normalization == "norm_xs":
        return var_nxs, var_nxs_err
    elif normalization == "none" or normalization is None:
        return var_xs, var_nxs_err * mean_lc**2


def create_window(N, window_type="uniform"):
    """A method to create window functions commonly used in signal processing.

    Windows supported are:
    Hamming, Hanning, uniform (rectangular window), triangular window,
    blackmann window among others.

    Parameters
    ----------
    N : int
        Total number of data points in window. If negative, abs is taken.
    window_type : {``uniform``, ``parzen``, ``hamming``, ``hanning``, ``triangular``,\
                 ``welch``, ``blackmann``, ``flat-top``}, optional, default ``uniform``
        Type of window to create.

    Returns
    -------
    window: numpy.ndarray
        Window function of length ``N``.
    """

    if not isinstance(N, int):
        raise TypeError("N (window length) must be an integer")

    windows = [
        "uniform",
        "parzen",
        "hamming",
        "hanning",
        "triangular",
        "welch",
        "blackmann",
        "flat-top",
    ]

    if not isinstance(window_type, str):
        raise TypeError("type of window must be specified as string!")

    window_type = window_type.lower()
    if window_type not in windows:
        raise ValueError("Wrong window type specified or window function is not available")

    # Return empty array as window if N = 0
    if N == 0:
        return np.array([])

    window = None
    N = abs(N)

    # A single point window is just one, as in scipy.signal.windows
    if N == 1:
        return np.ones(1)

    # Window samples index
    n = np.arange(N)

    # Constants
    N_minus_1 = N - 1

    # Create Windows
    if window_type == "uniform":
        window = np.ones(N)

    if window_type == "parzen":
        x = np.abs(n - N_minus_1 / 2) / (N_minus_1 / 2)
        window = np.where(x <= 0.5, 1 - 6 * x**2 * (1 - x), 2 * (1 - x) ** 3)

    if window_type == "hamming":
        window = 0.54 - 0.46 * np.cos((2 * np.pi * n) / N_minus_1)

    if window_type == "hanning":
        window = 0.5 * (1 - np.cos(2 * np.pi * n / N_minus_1))

    if window_type == "triangular":
        window = 1 - np.abs((n - N_minus_1 / 2) / N)

    if window_type == "welch":
        N_minus_1_by_2 = N_minus_1 / 2
        window = 1 - np.square((n - N_minus_1_by_2) / N_minus_1_by_2)

    if window_type == "blackmann":
        a0 = 0.42659
        a1 = 0.49656
        a2 = 0.076849
        window = (
            a0 - a1 * np.cos((2 * np.pi * n) / N_minus_1) + a2 * np.cos((4 * np.pi * n) / N_minus_1)
        )

    if window_type == "flat-top":
        a0 = 1
        a1 = 1.93
        a2 = 1.29
        a3 = 0.388
        a4 = 0.028
        window = (
            a0
            - a1 * np.cos((2 * np.pi * n) / N_minus_1)
            + a2 * np.cos((4 * np.pi * n) / N_minus_1)
            - a3 * np.cos((6 * np.pi * n) / N_minus_1)
            + a4 * np.cos((8 * np.pi * n) / N_minus_1)
        )

    return window


def poisson_symmetrical_errors(counts):
    """Optimized version of frequentist symmetrical errors.

    Uses a lookup table in order to limit the calls to poisson_conf_interval

    Parameters
    ----------
    counts : iterable
        An array of Poisson-distributed numbers

    Returns
    -------
    err : numpy.ndarray
        An array of uncertainties associated with the Poisson counts in
        ``counts``

    Examples
    --------
    >>> from astropy.stats import poisson_conf_interval
    >>> counts = np.random.randint(0, 1000, 100)
    >>> # ---- Do it without the lookup table ----
    >>> err_low, err_high = poisson_conf_interval(np.asanyarray(counts),
    ...                 interval='frequentist-confidence', sigma=1)
    >>> err_low -= np.asanyarray(counts)
    >>> err_high -= np.asanyarray(counts)
    >>> err = (np.absolute(err_low) + np.absolute(err_high))/2.0
    >>> # Do it with this function
    >>> err_thisfun = poisson_symmetrical_errors(counts)
    >>> # Test that results are always the same
    >>> assert np.allclose(err_thisfun, err)
    """
    from astropy.stats import poisson_conf_interval

    counts_int = np.asanyarray(counts, dtype=np.int64)
    count_values = np.nonzero(np.bincount(counts_int))[0]
    err_low, err_high = poisson_conf_interval(
        count_values, interval="frequentist-confidence", sigma=1
    )
    # calculate approximately symmetric uncertainties
    err_low -= np.asanyarray(count_values)
    err_high -= np.asanyarray(count_values)
    err = (np.absolute(err_low) + np.absolute(err_high)) / 2.0

    idxs = np.searchsorted(count_values, counts_int)
    return err[idxs]


def standard_error(xs, mean):
    """
    Return the standard error of the mean (SEM) of an array of arrays.

    Parameters
    ----------
    xs : 2-d float array
        List of data point arrays.

    mean : 1-d float array
        Average of the data points.

    Returns
    -------
    standard_error : 1-d float array
        Standard error of the mean (SEM).

    """

    n_seg = len(xs)
    xs_diff_sq = np.subtract(xs, mean) ** 2
    standard_deviation = np.sum(xs_diff_sq, axis=0) / (n_seg - 1)
    error = np.sqrt(standard_deviation / n_seg)
    return error


def nearest_power_of_two(x):
    """
    Return a number which is nearest to ``x`` and is the integral power of two.

    Parameters
    ----------
    x : int, float

    Returns
    -------
    x_nearest : int
        Number closest to ``x`` and is the integral power of two.

    """
    x = int(x)
    if x < 1:
        return 1
    # Largest power of two <= x, and smallest power of two >= x
    x_lower = 2 ** (x.bit_length() - 1)
    x_upper = 2 ** (x - 1).bit_length()
    x_nearest = x_lower if (x - x_lower) < (x_upper - x) else x_upper
    return x_nearest


def find_nearest(array, value, side="left"):
    """
    Return the array value that is closest to the input value (Abigail Stevens:
    Thanks StackOverflow!)

    Parameters
    ----------
    array : np.array of ints or floats
        1-D array of numbers to search through. Should already be sorted
        from low values to high values.

    value : int or float
        The value you want to find the closest to in the array.

    Other Parameters
    ----------------
    side : str
        Look at the ``numpy.searchsorted`` documentation for more information.

    Returns
    -------
    array[idx] : int or float
        The array value that is closest to the input value.

    idx : int
        The index of the array of the closest value.

    """
    idx = np.searchsorted(array, value, side=side)
    if idx == len(array) or np.fabs(value - array[idx - 1]) < np.fabs(value - array[idx]):
        return array[idx - 1], idx - 1
    else:
        return array[idx], idx


def check_iterables_close(iter0, iter1, **kwargs):
    """Check that the values produced by iterables are equal.

    Uses `np.isclose` if the iterables produce single values per iteration,
    `np.allclose` otherwise.

    Additional keyword arguments are passed to `np.allclose`
    and `np.isclose`.

    Parameters
    ----------
    iter0 : iterable
    iter1 : iterable

    Examples
    --------
    >>> iter0 = [0, 1]
    >>> iter1 = [0, 2]
    >>> check_iterables_close(iter0, iter1)
    False
    >>> iter0 = [(0, 0), (0, 1)]
    >>> iter1 = [(0, 0.), (0, 1.)]
    >>> assert check_iterables_close(iter0, iter1)
    >>> iter1 = [(0, 0.), (0, 3.)]
    >>> check_iterables_close(iter0, iter1)
    False
    """
    for i0, i1 in zip(iter0, iter1):
        if isinstance(i0, Iterable):
            if not np.allclose(i0, i1):
                return False
            continue
        if not np.isclose(i0, i1):
            return False
    return True


def check_allclose_and_print(
    v1,
    v2,
    rtol=1e-05,
    atol=1e-08,
):
    """Check that the values in the array v1 and v2 are equal.
    It prints the values that are different.

    Uses `np.allclose` and it has the option to specify rtol and atol

    Parameters
    ----------
    v1 : array
    v2 : array
    rtol : The relative tolerance parameter
    atol : The absolute tolerance parameter

    If the following equation element-wise True, then allclose returns True.
    absolute(a - b) <= (atol + rtol * absolute(b))

    """
    try:
        assert np.allclose(v1, v2, rtol, atol)
    except Exception as e:
        v1 = np.asanyarray(v1)
        v2 = np.asanyarray(v2)
        bad = np.abs(v1 - v2) >= (atol + rtol * np.abs(v2))

        raise AssertionError(
            f"Different values in the arrays check by allclose: \
                        {v1[bad]} vs {v2[bad]}, indices are {np.where(v1[bad])[0]}\
                        and {np.where(v2[bad])[0]}"
        )


@cached_njit
def compute_bin(x, bin_edges):
    """Given a list of bin edges, get what bin will a number end up to

    Parameters
    ----------
    x : float
        The value to insert
    bin_edges: array
        The list of bin edges

    Returns
    -------
    bin : int
        The bin number. None if outside bin edges.

    Examples
    --------
    >>> bin_edges = np.array([0, 5, 10])
    >>> compute_bin(1, bin_edges)
    0
    >>> compute_bin(5, bin_edges)
    1
    >>> compute_bin(10, bin_edges)
    1
    >>> assert compute_bin(11, bin_edges) is None
    """

    # assuming uniform bins for now
    n = bin_edges.shape[0] - 1
    a_min = bin_edges[0]
    a_max = bin_edges[-1]

    # special case to mirror NumPy behavior for last bin
    if x == a_max:
        return n - 1  # a_max always in last bin

    bin = int(n * (x - a_min) / (a_max - a_min))

    if bin < 0 or bin >= n:
        return None
    return bin


@cached_njit
def _hist1d_numba_seq(H, tracks, bins, ranges):
    delta = 1 / ((ranges[1] - ranges[0]) / bins)

    for t in range(tracks.size):
        i = (tracks[t] - ranges[0]) * delta
        if 0 <= i < bins:
            H[int(i)] += 1

    return H


def _allocate_array_or_memmap(shape, dtype, use_memmap=False, tmp=None):
    """Allocate an array. If very big and user asks for it, allocate a memory map.

    Parameters
    ----------
    shape : tuple
        Shape of the output array
    dtype : str or anything compatible with `np.dtype`
        Type of the output array
    use_memmap : bool
        If ``True`` and the number of bins is above 10 million,
        the histogram is created into a memory-mapped Numpy array
    tmp : str, default None
        Temporary file name for the memory map (only relevant if
        ``use_memmap`` is ``True``). A temporary file with random
        name is allocated if this is not specified.

    Returns
    -------
    H : array
        The output array
    """
    if use_memmap and np.prod(shape) > 10**7:
        if tmp is None:
            tmp = tempfile.NamedTemporaryFile("w+", suffix=".npy").name
        H = np.lib.format.open_memmap(tmp, mode="w+", dtype=dtype, shape=shape)
    else:
        H = np.zeros(shape, dtype=dtype)
    return H


def hist1d_numba_seq(a, bins, range, use_memmap=False, tmp=None):
    """Numba-compiled 1-d histogram.

    Parameters
    ----------
    a : array-like
        Input array, to be histogrammed
    bins : integer
        number of bins in the final histogram
    range : [min, max]
        Minimum and maximum value of the histogram

    Other parameters
    ----------------
    use_memmap : bool
        If ``True`` and the number of bins is above 10 million,
        the histogram is created into a memory-mapped Numpy array
    tmp : str
        Temporary file name for the memory map (only relevant if
        ``use_memmap`` is ``True``)

    Returns
    -------
    histogram: array-like
        Histogrammed values of a, in ``bins`` bins, as 64-bit integers.

    From https://iscinumpy.dev/post/histogram-speeds-in-python/

    Examples
    --------
    >>> if os.path.exists('out.npy'): os.unlink('out.npy')
    >>> x = np.random.uniform(0., 1., 100)
    >>> H, xedges = np.histogram(x, bins=5, range=[0., 1.])
    >>> Hn = hist1d_numba_seq(x, bins=5, range=[0., 1.], tmp='out.npy',
    ...                       use_memmap=True)
    >>> assert np.all(H == Hn)
    >>> # The number of bins is small, memory map was not used!
    >>> assert not os.path.exists('out.npy')
    >>> H, xedges = np.histogram(x, bins=10**8, range=[0., 1.])
    >>> Hn = hist1d_numba_seq(x, bins=10**8, range=[0., 1.],
    ...                       use_memmap=True, tmp='out.npy')
    >>> assert np.all(H == Hn)
    >>> assert os.path.exists('out.npy')  # Created!
    >>> # Here, instead, it will create a temporary file for the memory map
    >>> Hn = hist1d_numba_seq(x, bins=10**8, range=[0., 1.],
    ...                       use_memmap=True)
    >>> assert np.all(H == Hn)
    """
    # Not the type of the input, whose largest number can be smaller than the counts
    hist_arr = _allocate_array_or_memmap((bins,), np.int64, use_memmap=use_memmap, tmp=tmp)

    return _hist1d_numba_seq(hist_arr, a, bins, np.asanyarray(range))


def _as_numba_tracks(*arrays):
    """Prepare the coordinate arrays of a histogram for the compiled functions.

    The compiled functions take the coordinates one by one, instead of a stacked copy
    (which costs time and memory at every call). Integer and ``float32`` arrays are
    converted to double precision, which is exact for ``float32`` and is what the compiled
    code does anyway. Double precision arrays are returned without a copy. Anything else
    (e.g. ``longdouble``) is returned untouched: converting it would round the values, and
    the compiled code cannot read it, so the caller falls back to NumPy as before.

    Raises ``ValueError`` if the arrays do not all have the same shape.
    """
    arrays = [np.asarray(a) for a in arrays]
    arrays = [
        a.astype(np.float64) if a.dtype != np.float64 and np.can_cast(a.dtype, np.float64) else a
        for a in arrays
    ]
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("All coordinate arrays must have the same shape")
    return arrays


@cached_njit
def _hist2d_numba_seq(H, x, y, bins, ranges):
    delta = 1 / ((ranges[:, 1] - ranges[:, 0]) / bins)

    for t in range(x.size):
        i = (x[t] - ranges[0, 0]) * delta[0]
        j = (y[t] - ranges[1, 0]) * delta[1]
        if 0 <= i < bins[0] and 0 <= j < bins[1]:
            H[int(i), int(j)] += 1

    return H


def hist2d_numba_seq(x, y, bins, range, use_memmap=False, tmp=None):
    """Numba-compiled 2-d histogram.

    From https://iscinumpy.dev/post/histogram-speeds-in-python/

    Parameters
    ----------
    x : array-like
        Input array, to be histogrammed
    y : array-like
        Input array (equal length to x), to be histogrammed
    bins : (int, int)
        shape of the final histogram
    range : [min, max]
        Minimum and maximum value of the histogram

    Other parameters
    ----------------
    use_memmap : bool
        If ``True`` and the number of bins is above 10 million,
        the histogram is created into a memory-mapped Numpy array
    tmp : str
        Temporary file name for the memory map (only relevant if
        ``use_memmap`` is ``True``)

    Returns
    -------
    histogram: array-like
        Output Histogram

    Examples
    --------
    >>> x = np.random.uniform(0., 1., 100)
    >>> y = np.random.uniform(2., 3., 100)
    >>> H, xedges, yedges = np.histogram2d(x, y, bins=(5, 5),
    ...                                    range=[(0., 1.), (2., 3.)])
    >>> Hn = hist2d_numba_seq(x, y, bins=(5, 5),
    ...                       range=[[0., 1.], [2., 3.]])
    >>> assert np.all(H == Hn)
    >>> H, xedges, yedges = np.histogram2d(x, y, bins=(5000, 5000),
    ...                                    range=[(0., 1.), (2., 3.)])
    >>> Hn = hist2d_numba_seq(x, y, bins=(5000, 5000),
    ...                       range=[[0., 1.], [2., 3.]],
    ...                       use_memmap=True)
    >>> assert np.all(H == Hn)
    """

    x, y = _as_numba_tracks(x, y)

    H = _allocate_array_or_memmap(bins, np.uint64, use_memmap=use_memmap, tmp=tmp)
    return _hist2d_numba_seq(H, x, y, np.asanyarray(list(bins)), np.asanyarray(range))


@cached_njit
def _hist3d_numba_seq(H, x, y, z, bins, ranges):
    delta = 1 / ((ranges[:, 1] - ranges[:, 0]) / bins)

    for t in range(x.size):
        i = (x[t] - ranges[0, 0]) * delta[0]
        j = (y[t] - ranges[1, 0]) * delta[1]
        k = (z[t] - ranges[2, 0]) * delta[2]
        if 0 <= i < bins[0] and 0 <= j < bins[1] and 0 <= k < bins[2]:
            H[int(i), int(j), int(k)] += 1

    return H


def hist3d_numba_seq(tracks, bins, range, use_memmap=False, tmp=None):
    """Numba-compiled 3d histogram

    From https://iscinumpy.dev/post/histogram-speeds-in-python/

    Parameters
    ----------
    tracks : (array-like, array-like, array-like)
        List of input arrays of identical length, to be histogrammed
    bins : (int, int, int)
        shape of the final histogram
    range : [min, max]
        Minimum and maximum value of the histogram

    Other parameters
    ----------------
    use_memmap : bool
        If ``True`` and the number of bins is above 10 million,
        the histogram is created into a memory-mapped Numpy array
    tmp : str
        Temporary file name for the memory map (only relevant if
        ``use_memmap`` is ``True``)

    Returns
    -------
    histogram: array-like
        Output Histogram

    Examples
    --------
    >>> x = np.random.uniform(0., 1., 100)
    >>> y = np.random.uniform(2., 3., 100)
    >>> z = np.random.uniform(4., 5., 100)
    >>> H, _ = np.histogramdd((x, y, z), bins=(5, 6, 7),
    ...                       range=[(0., 1.), (2., 3.), (4., 5)])
    >>> Hn = hist3d_numba_seq((x, y, z), bins=(5, 6, 7),
    ...                       range=[[0., 1.], [2., 3.], [4., 5.]])
    >>> assert np.all(H == Hn)
    >>> H, _ = np.histogramdd((x, y, z), bins=(300, 300, 300),
    ...                       range=[(0., 1.), (2., 3.), (4., 5)])
    >>> Hn = hist3d_numba_seq((x, y, z), bins=(300, 300, 300),
    ...                       range=[[0., 1.], [2., 3.], [4., 5.]])
    >>> assert np.all(H == Hn)
    """
    x, y, z = _as_numba_tracks(tracks[0], tracks[1], tracks[2])

    H = _allocate_array_or_memmap(bins, np.uint64, use_memmap=use_memmap, tmp=tmp)

    return _hist3d_numba_seq(H, x, y, z, np.asanyarray(list(bins)), np.asanyarray(range))


@cached_njit
def _hist1d_numba_seq_weight(H, tracks, weights, bins, ranges):
    delta = 1 / ((ranges[1] - ranges[0]) / bins)

    for t in range(tracks.size):
        i = (tracks[t] - ranges[0]) * delta
        if 0 <= i < bins:
            H[int(i)] += weights[t]

    return H


def hist1d_numba_seq_weight(a, weights, bins, range, use_memmap=False, tmp=None):
    """Numba-compiled 1-d histogram with weights.

    Parameters
    ----------
    a : array-like
        Input array, to be histogrammed
    weights : array-like
        Input weight of each of the input values ``a``
    bins : integer
        number of bins in the final histogram
    range : [min, max]
        Minimum and maximum value of the histogram

    Other parameters
    ----------------
    use_memmap : bool
        If ``True`` and the number of bins is above 10 million,
        the histogram is created into a memory-mapped Numpy array
    tmp : str
        Temporary file name for the memory map (only relevant if
        ``use_memmap`` is ``True``)

    Returns
    -------
    histogram: array-like
        Histogrammed values of a, in ``bins`` bins, in double precision.

    Adapted from https://iscinumpy.dev/post/histogram-speeds-in-python/

    Examples
    --------
    >>> if os.path.exists('out.npy'): os.unlink('out.npy')
    >>> x = np.random.uniform(0., 1., 100)
    >>> weights = np.random.uniform(0, 1, 100)
    >>> H, xedges = np.histogram(x, bins=5, range=[0., 1.], weights=weights)
    >>> Hn = hist1d_numba_seq_weight(x, weights, bins=5, range=[0., 1.], tmp='out.npy',
    ...                              use_memmap=True)
    >>> assert np.all(H == Hn)
    >>> # The number of bins is small, memory map was not used!
    >>> assert not os.path.exists('out.npy')
    >>> H, xedges = np.histogram(x, bins=10**8, range=[0., 1.], weights=weights)
    >>> Hn = hist1d_numba_seq_weight(x, weights, bins=10**8, range=[0., 1.], tmp='out.npy',
    ...                              use_memmap=True)
    >>> assert np.all(H == Hn)
    >>> assert os.path.exists('out.npy')
    >>> # Now use memmap but do not specify a tmp file
    >>> Hn = hist1d_numba_seq_weight(x, weights, bins=10**8, range=[0., 1.],
    ...                              use_memmap=True)
    >>> assert np.all(H == Hn)
    """
    if bins > 10**7 and use_memmap:
        if tmp is None:
            tmp = tempfile.NamedTemporaryFile("w+").name
        hist_arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float64, shape=(bins,))
    else:
        hist_arr = np.zeros((bins,), dtype=np.float64)

    return _hist1d_numba_seq_weight(hist_arr, a, weights, bins, np.asanyarray(range))


@cached_njit
def _hist2d_numba_seq_weight(H, x, y, weights, bins, ranges):
    delta = 1 / ((ranges[:, 1] - ranges[:, 0]) / bins)

    for t in range(x.size):
        i = (x[t] - ranges[0, 0]) * delta[0]
        j = (y[t] - ranges[1, 0]) * delta[1]
        if 0 <= i < bins[0] and 0 <= j < bins[1]:
            H[int(i), int(j)] += weights[t]

    return H


def hist2d_numba_seq_weight(x, y, weights, bins, range, use_memmap=False, tmp=None):
    """Numba-compiled 2d histogram with weights

    From https://iscinumpy.dev/post/histogram-speeds-in-python/

    Parameters
    ----------
    x : array-like
        List of input values in the x-direction
    y : array-like
        List of input values in the y-direction, of the same length of ``x``
    weights : array-like
        Input weight of each of the input values.
    bins : (int, int, int)
        shape of the final histogram
    range : [min, max]
        Minimum and maximum value of the histogram

    Other parameters
    ----------------
    use_memmap : bool
        If ``True`` and the number of bins is above 10 million,
        the histogram is created into a memory-mapped Numpy array
    tmp : str
        Temporary file name for the memory map (only relevant if
        ``use_memmap`` is ``True``)

    Returns
    -------
    histogram: array-like
        Output Histogram

    From https://iscinumpy.dev/post/histogram-speeds-in-python/

    Examples
    --------
    >>> x = np.random.uniform(0., 1., 100)
    >>> y = np.random.uniform(2., 3., 100)
    >>> weight = np.random.uniform(0, 1, 100)
    >>> H, xedges, yedges = np.histogram2d(x, y, bins=(5, 5),
    ...                                    range=[(0., 1.), (2., 3.)],
    ...                                    weights=weight)
    >>> Hn = hist2d_numba_seq_weight(x, y, bins=(5, 5),
    ...                              range=[[0., 1.], [2., 3.]],
    ...                              weights=weight)
    >>> assert np.all(H == Hn)
    """
    x, y = _as_numba_tracks(x, y)

    H = _allocate_array_or_memmap(bins, np.double, use_memmap=use_memmap, tmp=tmp)

    return _hist2d_numba_seq_weight(
        H,
        x,
        y,
        weights,
        np.asanyarray(list(bins)),
        np.asanyarray(range),
    )


@cached_njit
def _hist3d_numba_seq_weight(H, x, y, z, weights, bins, ranges):
    delta = 1 / ((ranges[:, 1] - ranges[:, 0]) / bins)

    for t in range(x.size):
        i = (x[t] - ranges[0, 0]) * delta[0]
        j = (y[t] - ranges[1, 0]) * delta[1]
        k = (z[t] - ranges[2, 0]) * delta[2]
        if 0 <= i < bins[0] and 0 <= j < bins[1] and 0 <= k < bins[2]:
            H[int(i), int(j), int(k)] += weights[t]

    return H


def hist3d_numba_seq_weight(tracks, weights, bins, range, use_memmap=False, tmp=None):
    """Numba-compiled weighted 3d histogram

    From https://iscinumpy.dev/post/histogram-speeds-in-python/

    Parameters
    ----------
    tracks : (x, y, z)
        List of input arrays of identical length, to be histogrammed
    weights : array-like
        List of weights for each point of the input arrays
    bins : (int, int, int)
        shape of the final histogram
    range : [[xmin, xmax], [ymin, ymax], [zmin, zmax]]]
        Minimum and maximum value of the histogram, in each dimension

    Other parameters
    ----------------
    use_memmap : bool
        If ``True`` and the number of bins is above 10 million,
        the histogram is created into a memory-mapped Numpy array
    tmp : str
        Temporary file name for the memory map (only relevant if
        ``use_memmap`` is ``True``)

    Returns
    -------
    histogram: array-like
        Output Histogram

    From https://iscinumpy.dev/post/histogram-speeds-in-python/

    Examples
    --------
    >>> x = np.random.uniform(0., 1., 100)
    >>> y = np.random.uniform(2., 3., 100)
    >>> z = np.random.uniform(4., 5., 100)
    >>> weights = np.random.uniform(0, 1., 100)
    >>> H, _ = np.histogramdd((x, y, z), bins=(5, 6, 7),
    ...                       range=[(0., 1.), (2., 3.), (4., 5)],
    ...                       weights=weights)
    >>> Hn = hist3d_numba_seq_weight(
    ...    (x, y, z), weights, bins=(5, 6, 7),
    ...    range=[[0., 1.], [2., 3.], [4., 5.]])
    >>> assert np.all(H == Hn)
    """

    x, y, z = _as_numba_tracks(tracks[0], tracks[1], tracks[2])

    H = _allocate_array_or_memmap(bins, np.double, use_memmap=use_memmap, tmp=tmp)
    return _hist3d_numba_seq_weight(
        H,
        x,
        y,
        z,
        weights,
        np.asanyarray(list(bins)),
        np.asanyarray(range),
    )


@cached_njit
def _index_arr(a, ix_arr):
    strides = np.array(a.strides) / a.itemsize
    ix = int((ix_arr * strides).sum())
    return a.ravel()[ix]


@cached_njit
def _index_set_arr(a, ix_arr, val):
    strides = np.array(a.strides) / a.itemsize
    ix = int((ix_arr * strides).sum())
    a.ravel()[ix] = val


@cached_njit
def _histnd_numba_seq(H, tracks, bins, ranges, slice_int):
    delta = 1 / ((ranges[:, 1] - ranges[:, 0]) / bins)

    for t in range(tracks.shape[1]):
        slicearr = np.array(
            [(tracks[dim, t] - ranges[dim, 0]) * delta[dim] for dim in range(tracks.shape[0])]
        )

        good = np.all((slicearr < bins) & (slicearr >= 0))
        slice_int[:] = slicearr

        if good:
            curr = _index_arr(H, slice_int)
            _index_set_arr(H, slice_int, curr + 1)

    return H


def histnd_numba_seq(tracks, bins, range, use_memmap=False, tmp=None):
    """Numba-compiled n-d histogram

    From https://iscinumpy.dev/post/histogram-speeds-in-python/

    Parameters
    ----------
    tracks : (array-like, array-like, array-like)
        List of input arrays, to be histogrammed
    bins : (int, int, ...)
        shape of the final histogram
    range : [[min, max], ...]
        Minimum and maximum value of the histogram, in each dimension

    Other parameters
    ----------------
    use_memmap : bool
        If ``True`` and the number of bins is above 10 million,
        the histogram is created into a memory-mapped Numpy array
    tmp : str
        Temporary file name for the memory map (only relevant if
        ``use_memmap`` is ``True``)

    Returns
    -------
    histogram: array-like
        Output Histogram

    From https://iscinumpy.dev/post/histogram-speeds-in-python/

    Examples
    --------
    >>> x = np.random.uniform(0., 1., 100)
    >>> y = np.random.uniform(2., 3., 100)
    >>> z = np.random.uniform(4., 5., 100)
    >>> # 2d example
    >>> H, _, _ = np.histogram2d(x, y, bins=np.array((5, 5)),
    ...                          range=[(0., 1.), (2., 3.)])
    >>> alldata = np.array([x, y])
    >>> Hn = histnd_numba_seq(alldata, bins=np.array([5, 5]),
    ...                       range=np.array([[0., 1.], [2., 3.]]))
    >>> assert np.all(H == Hn)
    >>> # 3d example
    >>> H, _ = np.histogramdd((x, y, z), bins=np.array((5, 6, 7)),
    ...                       range=[(0., 1.), (2., 3.), (4., 5)])
    >>> alldata = np.array([x, y, z])
    >>> Hn = histnd_numba_seq(alldata, bins=np.array((5, 6, 7)),
    ...                       range=np.array([[0., 1.], [2., 3.], [4., 5.]]))
    >>> assert np.all(H == Hn)
    """
    tracks = np.asanyarray(tracks)
    H = _allocate_array_or_memmap(bins, np.uint64, use_memmap=use_memmap, tmp=tmp)
    slice_int = np.zeros(len(bins), dtype=np.uint64)

    return _histnd_numba_seq(H, tracks, bins, range, slice_int)


def _wrap_histograms(numba_func, weight_numba_func, np_func, *args, **kwargs):
    """Histogram wrapper.

    Make sure that the histogram fails safely if numba is not available or does not work.

    In particular, if weights are complex, it will split them in real and imaginary part.
    """
    weights = kwargs.pop("weights", None)
    use_memmap = kwargs.pop("use_memmap", False)
    tmp = kwargs.pop("tmp", None)

    if np.iscomplexobj(weights):
        return (
            _wrap_histograms(
                numba_func,
                weight_numba_func,
                np_func,
                *args,
                weights=weights.real,
                use_memmap=use_memmap,
                tmp=tmp,
                **kwargs,
            )
            + _wrap_histograms(
                numba_func,
                weight_numba_func,
                np_func,
                *args,
                weights=weights.imag,
                use_memmap=use_memmap,
                tmp=tmp,
                **kwargs,
            )
            * 1.0j
        )

    if not HAS_NUMBA:
        return np_func(*args, weights=weights, **kwargs)[0]

    try:
        if weights is None:
            return numba_func(*args, use_memmap=use_memmap, tmp=tmp, **kwargs)
        if weight_numba_func is None:
            raise TypeError("Weights not supported for this histogram")
        return weight_numba_func(*args, weights=weights, use_memmap=use_memmap, tmp=tmp, **kwargs)
    except (NumbaValueError, NumbaNotImplementedError, TypingError, TypeError):
        warnings.warn(
            "Cannot calculate the histogram with the numba implementation. Trying standard numpy."
        )

        return np_func(*args, weights=weights, **kwargs)[0]


def histogram3d(*args, **kwargs):
    """Histogram implementation.

    Accepts the same arguments as `numpy.histogramdd`, but tries to use a Numba implementation
    of the histogram. Bonus: weights can be complex.

    Examples
    --------
    >>> x = np.random.uniform(0., 1., 100)
    >>> y = np.random.uniform(2., 3., 100)
    >>> z = np.random.uniform(4., 5., 100)
    >>> # 3d example
    >>> H, _ = np.histogramdd((x, y, z), bins=np.array((5, 6, 7)),
    ...                       range=[(0., 1.), (2., 3.), (4., 5)])
    >>> Hn = histogram3d((x, y, z), bins=np.array((5, 6, 7)),
    ...                  range=[(0., 1.), (2., 3.), (4., 5)])
    >>> assert np.all(H == Hn)
    """

    return _wrap_histograms(
        hist3d_numba_seq, hist3d_numba_seq_weight, histogramdd_np, *args, **kwargs
    )


def histogramnd(*args, **kwargs):
    """Histogram implementation.

    Accepts the same arguments as `numpy.histogramdd`, but tries to use a Numba implementation
    of the histogram. Bonus: weights can be complex.

    Examples
    --------
    >>> x = np.random.uniform(0., 1., 100)
    >>> y = np.random.uniform(2., 3., 100)
    >>> z = np.random.uniform(4., 5., 100)
    >>> # 2d example
    >>> H, _, _ = np.histogram2d(x, y, bins=np.array((5, 5)),
    ...                          range=[(0., 1.), (2., 3.)])
    >>> Hn = histogramnd((x, y), bins=np.array([5, 5]),
    ...                  range=np.array([[0., 1.], [2., 3.]]))
    >>> assert np.all(H == Hn)
    >>> # 3d example
    >>> H, _ = np.histogramdd((x, y, z), bins=np.array((5, 6, 7)),
    ...                       range=[(0., 1.), (2., 3.), (4., 5)])
    >>> alldata = (x, y, z)
    >>> Hn = histogramnd(alldata, bins=np.array((5, 6, 7)),
    ...                  range=np.array([[0., 1.], [2., 3.], [4., 5.]]))
    >>> assert np.all(H == Hn)
    """

    return _wrap_histograms(histnd_numba_seq, None, histogramdd_np, *args, **kwargs)


def histogram2d(*args, **kwargs):
    """Histogram implementation.

    Accepts the same arguments as `numpy.histogramdd`, but tries to use a Numba implementation
    of the histogram. Bonus: weights can be complex.

    Examples
    --------
    >>> x = np.random.uniform(0., 1., 100)
    >>> y = np.random.uniform(2., 3., 100)
    >>> weight = np.random.uniform(0, 1, 100)
    >>> H, xedges, yedges = np.histogram2d(x, y, bins=(5, 5),
    ...                                    range=[(0., 1.), (2., 3.)],
    ...                                    weights=weight)
    >>> Hn = histogram2d(x, y, bins=(5, 5),
    ...                  range=[[0., 1.], [2., 3.]],
    ...                  weights=weight)
    >>> assert np.array_equal(H, Hn)
    >>> Hn1 = histogram2d(x, y, bins=(5, 5),
    ...                   range=[[0., 1.], [2., 3.]],
    ...                   weights=None)
    >>> Hn2 = histogram2d(x, y, bins=(5, 5),
    ...                   range=[[0., 1.], [2., 3.]])
    >>> assert np.array_equal(Hn1, Hn2)
    >>> Hn = histogram2d(x, y, bins=(5, 5),
    ...                  range=[[0., 1.], [2., 3.]],
    ...                  weights=weight + 1.j * weight)
    >>> assert np.array_equal(Hn.real, Hn.imag)
    >>> assert np.array_equal(H, Hn.real)
    """
    return _wrap_histograms(
        hist2d_numba_seq, hist2d_numba_seq_weight, histogram2d_np, *args, **kwargs
    )


def histogram(*args, **kwargs):
    """Histogram implementation.

    Accepts the same arguments as `numpy.histogramdd`, but tries to use a Numba implementation
    of the histogram. Bonus: weights can be complex.

    Examples
    --------
    >>> x = np.random.uniform(0., 1., 100)
    >>> weights = np.random.uniform(0, 1, 100)
    >>> H, xedges = np.histogram(x, bins=5, range=[0., 1.], weights=weights)
    >>> Hn = histogram(x, weights=weights, bins=5, range=[0., 1.], tmp='out.npy',
    ...                use_memmap=True)
    >>> assert np.array_equal(H, Hn)
    >>> Hn1 = histogram(x, weights=None, bins=5, range=[0., 1.])
    >>> Hn2 = histogram(x, bins=5, range=[0., 1.])
    >>> assert np.array_equal(Hn1, Hn2)
    >>> Hn = histogram(x, weights=weights + weights * 2.j, bins=5, range=[0., 1.],
    ...                tmp='out.npy', use_memmap=True)
    >>> assert np.array_equal(Hn.real, Hn.imag / 2)
    """

    return _wrap_histograms(
        hist1d_numba_seq, hist1d_numba_seq_weight, histogram_np, *args, **kwargs
    )


def equal_count_energy_ranges(energies, n_ranges, emin=None, emax=None):
    """Find energy ranges containing an approximately equal number of events.

    Parameters
    ----------
    energies : array-like
        List of event energies
    n_ranges : int
        Number of output ranges

    Other parameters
    ----------------
    emin : float, default None
        Minimum energy. Defaults to the minimum of ``energies``
    emax : float, default None
        Maximum energy. Defaults to the maximum of ``energies``

    Returns
    -------
    bin_edges : array-like
        Edges of the energy ranges, in a single array of length
        ``n_ranges+1``

    Examples
    --------
    >>> energies = np.random.uniform(0, 10, 1000000)
    >>> edges = equal_count_energy_ranges(energies, 5, emin=0, emax=10)
    >>> assert np.allclose(edges, [0, 2, 4, 6, 8, 10], atol=0.05)
    >>> edges = equal_count_energy_ranges(energies, 5)
    >>> assert np.allclose(edges, [0, 2, 4, 6, 8, 10], atol=0.05)
    >>> edges = equal_count_energy_ranges(energies, 0)
    >>> assert np.allclose(edges, [0, 10], atol=0.05)
    """
    need_filtering = False
    if emin is not None or emax is not None:
        need_filtering = True

    if emin is None:
        emin = energies.min()

    if emax is None:
        emax = energies.max()

    if need_filtering:
        good = (energies >= emin) & (energies <= emax)
        energies = energies[good]

    if n_ranges > 1:
        percentiles = np.percentile(energies, np.linspace(0, 100, n_ranges + 1)[1:-1])
        percentiles = np.concatenate([[emin], percentiles, [emax]])
    else:
        percentiles = [emin, emax]

    return percentiles


def sum_if_not_none_or_initialize(A, B):
    """If A is None, define A as a copy of B. Otherwise, sum A + B.

    Parameters
    ----------
    A : object
        The initial value
    B : object
        The value to be summed

    Examples
    --------
    >>> sum_if_not_none_or_initialize(None, 2)
    2
    >>> sum_if_not_none_or_initialize(1, 2)
    3
    """
    if A is None:
        return copy.deepcopy(B)
    return A + B


def assign_if_not_finite(value, default):
    """Check if a value is finite. Otherwise, return the default.

    Parameters
    ----------
    value : float, int or ``np.array``
        The input value
    default : float
        The default value

    Returns
    -------
    output : same as ``value``
        The result

    Examples
    --------
    >>> assign_if_not_finite(1, 3.2)
    1
    >>> assign_if_not_finite(np.inf, 3.2)
    3.2
    >>> input_arr = np.array([np.nan, 1, np.inf, 2])
    >>> assert np.allclose(assign_if_not_finite(input_arr, 3.2), [3.2, 1, 3.2, 2])

    """
    if isinstance(value, Iterable):
        values = [assign_if_not_finite(val, default) for val in value]
        values = np.array(values)
        return values

    if not np.isfinite(value):
        return default
    return value


def sqsum(array1, array2):
    """Return the square root of the sum of the squares of two arrays."""
    return np.sqrt(np.add(np.square(array1), np.square(array2)))


@njit
def _int_sum_non_zero(array):
    """Sum all positive elements of an array of integers.

    Parameters
    ----------
    array : array-like
        Array of integers
    """
    sum = 0
    for a in array:
        if a > 0:
            sum += int(a)
    return sum


def is_fits_file(filename):
    """Check if a local file is a FITS file from its first bytes, and not from its name.

    Files compressed with gzip, bzip2 and xz are also recognized. This is similar to what the
    ``file`` command does. All FITS files start with ``SIMPLE  =`` (FITS Standard 4.0,
    Section 4.4.1.1).

    Parameters
    ----------
    filename : str
        The name of the file. Remote files are not supported.

    Returns
    -------
    is_fits : bool
        ``True`` if the file is a FITS file.

    Examples
    --------
    >>> import os
    >>> import stingray
    >>> datadir = os.path.join(os.path.dirname(stingray.__file__), "tests", "data")
    >>> is_fits_file(os.path.join(datadir, "xte_test.evt.gz"))
    True
    >>> is_fits_file(stingray.__file__)
    False
    """
    fits_start = b"SIMPLE  ="
    with open(filename, "rb") as fobj:
        start = fobj.read(len(fits_start))

    # The compression libraries might be missing in some installations of Python
    if start.startswith(b"\x1f\x8b"):
        from gzip import open as open_compressed
    elif start.startswith(b"BZh"):
        from bz2 import open as open_compressed
    elif start.startswith(b"\xfd7zXZ\x00"):
        from lzma import open as open_compressed
    else:
        return start == fits_start

    with open_compressed(filename, "rb") as fobj:
        return fobj.read(len(fits_start)) == fits_start


def fits_open_remote(filename, **kwargs):
    """Open a remote FITS file.

    This function attempts to open a FITS file using `astropy.io.fits.open`. If a
    `PermissionError` is raised and the filename appears to be a remote URL,
    it retries opening the file with fsspec.

    Requires the `botocore` package to be installed.

    Parameters
    ----------
    filename : str
        The path or URL to the FITS file to open. Can be a local file path or a remote URL.
    **kwargs
        Additional keyword arguments passed to `astropy.io.fits.open`.

    Returns
    -------
    hdulist : astropy.io.fits.HDUList
        The opened FITS file as an HDUList object.

    Raises
    ------
    PermissionError
        If the file cannot be opened and anonymous access is not possible or fails.

    """
    import botocore
    import botocore.exceptions

    try:
        # This will work for local files and remote files with proper permissions
        return fits.open(filename, **kwargs)
    except (PermissionError, botocore.exceptions.NoCredentialsError) as e:
        if "://" in filename:
            logger.info(f"Permission denied for {filename}, trying with fsspec.")
            return fits.open(filename, use_fsspec=True, fsspec_kwargs={"anon": True}, **kwargs)
        raise e


def fits_open_including_remote(filename, **kwargs):
    """Open a FITS file, including remote files with anonymous access if needed.

    If the filename appears to be a remote URL, it calls `fits_open_remote` to handle
    potential permission issues. Otherwise, it opens the file directly with
    `astropy.io.fits.open`.

    Parameters
    ----------
    filename : str
        The path or URL to the FITS file to open. Can be a local file path or a remote URL.
    **kwargs
        Additional keyword arguments passed to `astropy.io.fits.open`.

    Returns
    -------
    hdulist : astropy.io.fits.HDUList
        The opened FITS file as an HDUList object.

    """

    if "://" in filename:
        return fits_open_remote(filename, **kwargs)

    return fits.open(filename, **kwargs)
