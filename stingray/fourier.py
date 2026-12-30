import copy
import warnings
from collections.abc import Iterable
from typing import Optional

import numpy as np
import numpy.typing as npt

from .gti import (
    generate_indices_of_segment_boundaries_binned,
    generate_indices_of_segment_boundaries_unbinned,
)

from .utils import (
    fft,
    fftfreq,
    histogram,
    show_progress,
    sum_if_not_none_or_initialize,
    fix_segment_size_to_integer_samples,
    rebin_data,
    njit,
    nufft,
    HAS_FINUFFT,
    lazy_vectorize,
)

# either the nufft is available through finufft, checked with HAS_FINUFFT flag
FT_METHODS = ("fft", "nufft")

__all__ = [
    "integrate_power_in_frequency_range",
    "positive_fft_bins",
    "poisson_level",
    "normalize_frac",
    "normalize_abs",
    "normalize_leahy_from_variance",
    "normalize_leahy_poisson",
    "normalize_periodograms",
    "unnormalize_periodograms",
    "get_rms_from_unnorm_periodogram",
    "bias_term",
    "raw_coherence",
    "intrinsic_coherence",
    "error_on_averaged_cross_spectrum",
    "cross_to_covariance",
    "get_average_ctrate",
    "get_flux_iterable_from_segments",
    "get_event_iterable_from_segments",
    "shift_and_add",
    "avg_pds_from_iterable",
    "avg_pds_from_timeseries",
    "avg_cs_from_iterables",
    "avg_cs_from_timeseries",
    "lsft_fast",
    "lsft_slow",
    "impose_symmetry_lsft",
    "avg_bispectrum_from_iterable",
    "avg_bispectrum_from_timeseries",
    "avg_cross_bispectrum_from_iterables",
    "avg_cross_bispectrum_from_timeseries",
    "bicoherence_from_sums",
    "BICOHERENCE_NORMS",
    "check_powers_for_intrinsic_coherence",
    "estimate_intrinsic_coherence",
    "cross_detector_coherence",
    "get_rms_from_rms_norm_periodogram",
    "extract_pds_slice_around_freq",
    "avg_cs_from_iterables_quick",
]


def integrate_power_in_frequency_range(
    frequency,
    power,
    frequency_range,
    power_err=None,
    df=None,
    m=1,
    poisson_power=0,
):
    """
    Integrate the power in a given frequency range.

    Parameters
    ----------
    frequency : iterable
        The frequencies of the power spectrum
    power : iterable
        The power at each frequency
    frequency_range : iterable of length 2
        The frequency range to integrate
    power_err : iterable, optional, default None
        The power error bar at each frequency
    df : float or float iterable, optional, default None
        The frequency resolution of the input data. If None, it is calculated
        from the median difference of input frequencies.
    m : int, optional, default 1
        The number of segments and/or contiguous frequency bins averaged to obtain power.
        Only needed if ``power_err`` is None
    poisson_power : float, optional, default 0
        The Poisson noise level of the power spectrum.

    Returns
    -------
    power_integrated : float
        The integrated power
    power_integrated_err : float
        The error on the integrated power

    """
    frequency = np.array(frequency, dtype=float)
    power = np.array(power)
    if not np.iscomplexobj(power):
        power = power.astype(float)
    if not isinstance(poisson_power, Iterable):
        poisson_power = np.ones_like(frequency) * poisson_power
    if df is None:
        df = np.median(np.diff(frequency))
    if not isinstance(df, Iterable):
        df = np.ones_like(frequency) * df

    # The frequency_range is in the middle or at the edge of each bin. When only a part of the
    # bin is included, we need to add the fraction of the bin that is included.
    frequency_mask = (frequency + df / 2 > frequency_range[0]) & (
        frequency - df / 2 < frequency_range[1]
    )

    freqs_to_integrate = frequency[frequency_mask]
    poisson_power = poisson_power[frequency_mask]
    dfs_to_integrate = df[frequency_mask]

    # The first and last bins may be only partially included, and a range can also fall
    # inside a single bin or extend past the first or last bin. Weight each bin by the
    # fraction of it that overlaps with the frequency range.
    overlap = np.minimum(freqs_to_integrate + 0.5 * dfs_to_integrate, frequency_range[-1]) - (
        np.maximum(freqs_to_integrate - 0.5 * dfs_to_integrate, frequency_range[0])
    )
    correction_ratios = overlap / dfs_to_integrate
    dfs_to_integrate = dfs_to_integrate * correction_ratios

    powers_to_integrate = power[frequency_mask]

    if power_err is None:
        power_err_to_integrate = powers_to_integrate / np.sqrt(m)
    else:
        power_err_to_integrate = np.asanyarray(power_err)[frequency_mask]

    power_integrated = np.sum((powers_to_integrate - poisson_power) * dfs_to_integrate)
    power_err_integrated = np.sqrt(np.sum((power_err_to_integrate * dfs_to_integrate) ** 2))
    return power_integrated, power_err_integrated


def positive_fft_bins(n_bin, include_zero=False):
    """
    Give the range of positive frequencies of a complex FFT.

    This assumes we are using Numpy's FFT, or something compatible
    with it, like ``pyfftw.interfaces.numpy_fft``, where the positive
    frequencies come before the negative ones, the Nyquist frequency is
    included in the negative frequencies but only in even number of bins,
    and so on.
    This is mostly to avoid using the ``freq > 0`` mask, which is
    memory-hungry and inefficient with large arrays. We use instead a
    slice object, giving the range of bins of the positive frequencies.

    See https://numpy.org/doc/stable/reference/routines.fft.html#implementation-details

    Parameters
    ----------
    n_bin : int
        The number of bins in the FFT, including all frequencies

    Other Parameters
    ----------------
    include_zero : bool, default False
        Include the zero frequency in the output slice

    Returns
    -------
    positive_bins : `slice`
        Slice object encoding the positive frequency bins. See examples.

    Examples
    --------
    Let us calculate the positive frequencies using the usual mask
    >>> freq = np.fft.fftfreq(10)
    >>> good = freq > 0

    This works well, but it is highly inefficient in large arrays.
    This function will instead return a ``slice object``, which will work
    as an equivalent mask for the positive bins. Below, a few tests that
    this works as expected.
    >>> goodbins = positive_fft_bins(10)
    >>> assert np.allclose(freq[good], freq[goodbins])
    >>> freq = np.fft.fftfreq(11)
    >>> good = freq > 0
    >>> goodbins = positive_fft_bins(11)
    >>> assert np.allclose(freq[good], freq[goodbins])
    >>> freq = np.fft.fftfreq(10)
    >>> good = freq >= 0
    >>> goodbins = positive_fft_bins(10, include_zero=True)
    >>> assert np.allclose(freq[good], freq[goodbins])
    >>> freq = np.fft.fftfreq(11)
    >>> good = freq >= 0
    >>> goodbins = positive_fft_bins(11, include_zero=True)
    >>> assert np.allclose(freq[good], freq[goodbins])
    """
    # The zeroth bin is 0 Hz. We usually don't include it, but
    # if the user wants it, we do.
    minbin = 1
    if include_zero:
        minbin = 0

    if n_bin % 2 == 0:
        return slice(minbin, n_bin // 2)

    return slice(minbin, (n_bin + 1) // 2)


def poisson_level(norm="frac", meanrate=None, n_ph=None, backrate=0):
    r"""
    Poisson (white)-noise level in a periodogram of pure counting noise.

    For Leahy normalization, this is:

    .. math::

        P = 2

    For the fractional r.m.s. normalization, this is

    .. math::

        P = \frac{2}{\mu}

    where :math:`\mu` is the average count rate

    For the absolute r.m.s. normalization, this is

    .. math::

        P = 2 \mu

    Finally, for the unnormalized periodogram, this is

    .. math::

        P = N_{\rm ph}

    Parameters
    ----------
    norm : str, default "frac"
        Normalization of the periodogram. One of ["abs", "frac", "leahy",
        "none"].

    Other Parameters
    ----------------
    meanrate : float, default None
        Mean count rate in counts/s. Needed for r.m.s. norms ("abs" and
        "frac").
    n_ph : float, default None
        Total number of counts in the light curve. Needed if ``norm=="none"``.
    backrate : float, default 0
        Background count rate in counts/s. Optional for fractional r.m.s. norm.

    Raises
    ------
    ValueError
        If the inputs are incompatible with the required normalization.

    Returns
    -------
    power_noise : float
        The Poisson noise level in the wanted normalization.

    Examples
    --------
    >>> poisson_level(norm="leahy")
    2.0
    >>> poisson_level(norm="abs", meanrate=10.)
    20.0
    >>> poisson_level(norm="frac", meanrate=10.)
    0.2
    >>> poisson_level(norm="none", n_ph=10)
    10.0
    >>> poisson_level(norm="asdfwrqfasdh3r", meanrate=10.)
    Traceback (most recent call last):
    ...
    ValueError: Unknown value for norm: asdfwrqfasdh3r...
    >>> poisson_level(norm="none", meanrate=10)
    Traceback (most recent call last):
    ...
    ValueError: Bad input parameters for norm none...
    >>> poisson_level(norm="abs", n_ph=10)
    Traceback (most recent call last):
    ...
    ValueError: Bad input parameters for norm abs...
    """
    # Various ways the parameters are wrong.
    # We want the noise in rms norm, but don't specify the mean rate.
    bad_input = norm.lower() in ["abs", "frac"] and meanrate is None
    # We want the noise in unnormalized powers, without giving n_ph.
    bad_input = bad_input or (norm.lower() == "none" and n_ph is None)

    if bad_input:
        raise ValueError(f"Bad input parameters for norm {norm}: n_ph={n_ph}, meanrate={meanrate}")

    if norm == "abs":
        return 2.0 * meanrate
    if norm == "frac":
        return 2.0 / (meanrate - backrate) ** 2 * meanrate
    if norm == "leahy":
        return 2.0
    if norm == "none":
        return float(n_ph)

    raise ValueError(f"Unknown value for norm: {norm}")


def normalize_frac(unnorm_power, dt, n_bin, mean_flux, background_flux=0):
    r"""
    Fractional rms normalization.

    .. math::

        P = \frac{P_{\rm Leahy}}{\mu} = \frac{2T}{N_{\rm ph}^2}P_{\rm unnorm}

    where :math:`\mu` is the mean count rate, :math:`T` is the length of
    the observation, and :math:`N_{\rm ph}` the number of photons.
    Alternative formulas found in the literature substitute :math:`T=N\,dt`,
    :math:`\mu=N_{\rm ph}/T`, which give equivalent results.

    If the background can be estimated, one can calculate the source rms
    normalized periodogram as

    .. math::

        P = P_{\rm Leahy} \frac{\mu}{(\mu - \beta)^2}

    or

    .. math::

        P = \frac{2T}{(N_{\rm ph} - \beta T)^2}P_{\rm unnorm}

    where :math:`\beta` is the background count rate.

    This is also called the Belloni or Miyamoto normalization.
    In this normalization, the periodogram is in units of
    :math:`(rms/mean)^2 Hz^{-1}`, and the squared root of the
    integrated periodogram will give the fractional rms in the
    required frequency range.

    Belloni & Hasinger (1990) A&A 230, 103

    Miyamoto et al. (1991), ApJ 383, 784

    Parameters
    ----------
    unnorm_power : ``np.array`` of `float` or `complex`
        The unnormalized (cross-)spectral powers
    dt : float
        The sampling time
    n_bin : int
        The number of bins in the light curve
    mean_flux : float
        The mean of the light curve used to calculate the periodogram.
        If the light curve is in counts, it gives the mean counts per
        bin.

    Other parameters
    ----------------
    background_flux : float, default 0
        The background flux, in the same units as ``mean_flux``.

    Returns
    -------
    power : ``np.array`` of the same kind and shape as ``unnorm_power``
        The normalized powers.

    Examples
    --------
    >>> mean = var = 1000000
    >>> back = 100000
    >>> n_bin = 1000000
    >>> dt = 0.2
    >>> meanrate = mean / dt
    >>> backrate = back / dt
    >>> lc = np.random.poisson(mean, n_bin)
    >>> pds = np.abs(fft(lc))**2
    >>> pdsnorm = normalize_frac(pds, dt, lc.size, mean)
    >>> assert np.isclose(
    ...     pdsnorm[1:n_bin//2].mean(), poisson_level(meanrate=meanrate,norm="frac"), rtol=0.01)
    >>> pdsnorm = normalize_frac(pds, dt, lc.size, mean, background_flux=back)
    >>> assert np.isclose(pdsnorm[1:n_bin//2].mean(),
    ...                   poisson_level(meanrate=meanrate,norm="frac",backrate=backrate),
    ...                   rtol=0.01)
    """
    #     (mean * n_bin) / (mean /dt) = n_bin * dt
    #     It's Leahy / meanrate;
    #     n_ph = mean * n_bin
    #     meanrate = mean / dt
    #     norm = 2 / (n_ph * meanrate) = 2 * dt / (mean**2 * n_bin)

    if background_flux > 0:
        power = unnorm_power * 2.0 * dt / ((mean_flux - background_flux) ** 2 * n_bin)
    else:
        # Note: this corresponds to eq. 3 in Uttley+14
        power = unnorm_power * 2.0 * dt / (mean_flux**2 * n_bin)
    return power


def normalize_abs(unnorm_power, dt, n_bin):
    r"""
    Absolute rms normalization.

    .. math::

        P = P_{\rm frac} * \mu^2

    where :math:`\mu` is the mean count rate, or equivalently

    .. math::

        P = \frac{2}{T}P_{\rm unnorm}

    In this normalization, the periodogram is in units of
    :math:`rms^2 Hz^{-1}`, and the squared root of the
    integrated periodogram will give the absolute rms in the
    required frequency range.

    e.g. Uttley & McHardy, MNRAS 323, L26

    Parameters
    ----------
    unnorm_power : ``np.array`` of `float` or `complex`
        The unnormalized (cross-)spectral powers
    dt : float
        The sampling time
    n_bin : int
        The number of bins in the light curve

    Returns
    -------
    power : ``np.array`` of the same kind and shape as ``unnorm_power``
        The normalized powers.

    Examples
    --------
    >>> mean = var = 100000
    >>> n_bin = 1000000
    >>> dt = 0.2
    >>> meanrate = mean / dt
    >>> lc = np.random.poisson(mean, n_bin)
    >>> pds = np.abs(fft(lc))**2
    >>> pdsnorm = normalize_abs(pds, dt, lc.size)
    >>> assert np.isclose(
    ...     pdsnorm[1:n_bin//2].mean(), poisson_level(norm="abs", meanrate=meanrate), rtol=0.01)
    """
    #     It's frac * meanrate**2; Leahy / meanrate * meanrate**2
    #     n_ph = mean * n_bin
    #     meanrate = mean / dt
    #     norm = 2 / (n_ph * meanrate) * meanrate**2 = 2 * dt / (mean**2 * n_bin) * mean**2 / dt**2

    return unnorm_power * 2.0 / n_bin / dt


def normalize_leahy_from_variance(unnorm_power, variance, n_bin):
    r"""
    Leahy+83 normalization, from the variance of the lc.

    .. math::

        P = \frac{P_{\rm unnorm}}{N <\delta{x}^2>}

    In this normalization, the periodogram of a single light curve
    is distributed according to a chi squared distribution with two
    degrees of freedom.

    In this version, the normalization is obtained by the variance
    of the light curve bins, instead of the more usual version with the
    number of photons. This allows to obtain this normalization also
    in the case of non-Poisson distributed data.

    Parameters
    ----------
    unnorm_power : ``np.array`` of `float` or `complex`
        The unnormalized (cross-)spectral powers
    variance : float
        The mean variance of the light curve bins
    n_bin : int
        The number of bins in the light curve

    Returns
    -------
    power : ``np.array`` of the same kind and shape as ``unnorm_power``
        The normalized powers.

    Examples
    --------
    >>> mean = var = 100000.
    >>> n_bin = 1000000
    >>> lc = np.random.poisson(mean, n_bin).astype(float)
    >>> pds = np.abs(fft(lc))**2
    >>> pdsnorm = normalize_leahy_from_variance(pds, var, lc.size)
    >>> assert np.isclose(pdsnorm[0], 2 * np.sum(lc), rtol=0.01)
    >>> assert np.isclose(pdsnorm[1:n_bin//2].mean(), poisson_level(norm="leahy"), rtol=0.01)

    If the variance is zero, it will fail:
    >>> pdsnorm = normalize_leahy_from_variance(pds, 0., lc.size)
    Traceback (most recent call last):
    ...
    ValueError: The variance used to normalize the ...
    """
    if variance == 0.0:
        raise ValueError("The variance used to normalize the periodogram is 0.")
    return unnorm_power * 2.0 / (variance * n_bin)


def normalize_leahy_poisson(unnorm_power, n_ph):
    r"""
    Leahy+83 normalization.

    .. math::

        P = \frac{2}{N_{\rm ph}} P_{\rm unnorm}

    In this normalization, the periodogram of a single light curve
    is distributed according to a chi squared distribution with two
    degrees of freedom.

    Leahy et al. 1983, ApJ 266, 160

    Parameters
    ----------
    unnorm_power : ``np.array`` of `float` or `complex`
        The unnormalized (cross-)spectral powers
    n_ph : int or float
        The number of counts in the light curve used to calculate the unnormalized
        periodogram.

    Returns
    -------
    power : ``np.array`` of the same kind and shape as ``unnorm_power``
        The normalized powers.

    Examples
    --------
    >>> mean = var = 100000.
    >>> n_bin = 1000000
    >>> lc = np.random.poisson(mean, n_bin).astype(float)
    >>> pds = np.abs(fft(lc))**2
    >>> pdsnorm = normalize_leahy_poisson(pds, np.sum(lc))
    >>> assert np.isclose(pdsnorm[0], 2 * np.sum(lc), rtol=0.01)
    >>> assert np.isclose(pdsnorm[1:n_bin//2].mean(), poisson_level(norm="leahy"), rtol=0.01)
    """
    return unnorm_power * 2.0 / n_ph


def normalize_periodograms(
    unnorm_power,
    dt,
    n_bin,
    mean_flux=None,
    n_ph=None,
    variance=None,
    background_flux=0.0,
    norm="frac",
    power_type="all",
):
    """
    Wrapper around all the normalize_NORM methods.

    Normalize the cross-spectrum or the power-spectrum to Leahy, absolute rms^2,
    fractional rms^2 normalization, or not at all.

    Parameters
    ----------
    unnorm_power : numpy.ndarray
        The unnormalized cross spectrum.

    dt : float
        The sampling time of the light curve

    n_bin : int
        The number of bins in the light curve

    Other parameters
    ----------------
    mean_flux : float
        The mean of the light curve used to calculate the powers
        (If a cross spectrum, the geometrical mean of the light
        curves in the two channels). Only relevant for "frac" normalization

    n_ph : int or float
        The number of counts in the light curve used to calculate
        the unnormalized periodogram. Only relevant for Leahy normalization.

    variance : float
        The average variance of the measurements in light curve (if a cross
        spectrum,  the geometrical mean of the variances in the two channels).
        **NOT** the variance of the light curve, but of each flux measurement
        (square of light curve error bar)! Only relevant for the Leahy
        normalization of non-Poissonian data.

    norm : str
        One of ``leahy`` (Leahy+83), ``frac`` (fractional rms), ``abs``
        (absolute rms),

    power_type : str
        One of ``real`` (real part), ``all`` (all complex powers), ``abs``
        (absolute value)

    background_flux : float, default 0
        The background flux, in the same units as ``mean_flux``.

    Returns
    -------
    power : numpy.nd.array
        The normalized co-spectrum (real part of the cross spectrum). For
        'none' normalization, imaginary part is returned as well.
    """

    if norm == "leahy" and variance is not None:
        pds = normalize_leahy_from_variance(unnorm_power, variance, n_bin)
    elif norm == "leahy":
        pds = normalize_leahy_poisson(unnorm_power, n_ph)
    elif norm == "frac":
        pds = normalize_frac(unnorm_power, dt, n_bin, mean_flux, background_flux=background_flux)
    elif norm == "abs":
        pds = normalize_abs(unnorm_power, dt, n_bin)
    elif norm == "none":
        pds = unnorm_power
    else:
        raise ValueError("Unknown value for the norm")

    if power_type == "all":
        return pds
    if power_type == "real":
        return pds.real
    if power_type in ["abs", "absolute"]:
        return np.abs(pds)
    raise ValueError("Unrecognized power type")


def _mean_conversion_factor(norm_powers, unnorm_powers, axis=None):
    """Average of ``norm_powers / unnorm_powers``, skipping the bins with no unnormalized power.

    Where the unnormalized power is zero the ratio is 0/0, so that bin has no conversion
    factor and is left out of the average. A slice with no valid bins gives NaN, and no
    numpy warning is raised. The result is the same as ``np.nanmean`` of the ratio.

    Parameters
    ----------
    norm_powers : float or complex ``np.array``
        normalized powers
    unnorm_powers : float or complex ``np.array``
        unnormalized powers, same shape as ``norm_powers``

    Other Parameters
    ----------------
    axis : int or None, default None
        Axis along which to average. None averages over all the bins.

    Returns
    -------
    conversion : float or complex ``np.array``
        The average conversion factor
    """
    norm_powers = np.asanyarray(norm_powers)
    unnorm_powers = np.asanyarray(unnorm_powers)
    dtype = np.result_type(norm_powers, unnorm_powers, np.float64)
    ratio = np.divide(
        norm_powers,
        unnorm_powers,
        out=np.full(norm_powers.shape, np.nan, dtype=dtype),
        where=unnorm_powers != 0,
    )
    valid = ~np.isnan(ratio)
    counts = valid.sum(axis=axis)
    sums = np.where(valid, ratio, 0).sum(axis=axis)
    mean = np.divide(
        sums, counts, out=np.full(np.shape(sums), np.nan, dtype=dtype), where=counts > 0
    )
    # Return a plain number, not a zero-dimensional array, when averaging over all the bins
    return mean[()]


def _unnormalized_noise_level(n_ph, n_bin, variance=None):
    """White noise level of an unnormalized periodogram.

    Parameters
    ----------
    n_ph : float
        The number of photons in the light curve (or in each segment)
    n_bin : int
        The number of bins in the light curve (or in each segment)

    Other Parameters
    ----------------
    variance : float, default None
        The mean of the squared error bars of the light curve. If None, the light curve
        has Poisson statistics.

    Returns
    -------
    noise_level : float

    Examples
    --------
    >>> float(_unnormalized_noise_level(1000, 10))
    1000.0
    >>> float(_unnormalized_noise_level(1000, 10, variance=4.))
    40.0
    """
    if variance is None:
        return poisson_level(norm="none", n_ph=n_ph)
    return n_bin * variance


def unnormalize_periodograms(
    norm_power, dt, n_bin, n_ph, variance=None, background_flux=0.0, norm=None, power_type="all"
):
    """
    Wrapper around all the normalize_NORM methods.

    Unnormalize the power of the cross-spectrum to Leahy, absolute rms^2,
    fractional rms^2 normalization, or not at all.

    Parameters
    ----------
    norm_power : numpy.ndarray
        The normalized cross-spectrum or poisson noise

    dt : float
        The sampling time of the light curve

    n_bin : int
        The number of bins in the light curve

    Other parameters
    ----------------
    mean_flux : float
        The mean of the light curve used to calculate the powers
        (If a cross spectrum, the geometrical mean of the light
        curves in the two channels). Only relevant for "frac" normalization

    n_ph : int or float
        The number of counts in the light curve used to calculate
        the unnormalized periodogram. Only relevant for Leahy normalization.

    variance : float
        The average variance of the measurements in light curve (if a cross
        spectrum,  the geometrical mean of the variances in the two channels).
        **NOT** the variance of the light curve, but of each flux measurement
        (square of light curve error bar)! Only relevant for the Leahy
        normalization of non-Poissonian data.

    norm : str
        One of ``leahy`` (Leahy+83), ``frac`` (fractional rms), ``abs``
        (absolute rms),

    power_type : str
        One of ``real`` (real part), ``all`` (all complex powers), ``abs``
        (absolute value)

    background_flux : float, default 0
        The background flux, in the same units as ``mean_flux``.

    Returns
    -------
    power : numpy.nd.array
        The normalized co-spectrum (real part of the cross spectrum). For
        'none' normalization, imaginary part is returned as well.
    """

    if norm == "leahy" and variance is not None:
        unnorm_power = norm_power * (variance * n_bin) / 2.0
    elif norm == "leahy":
        unnorm_power = norm_power * n_ph / 2.0
    elif norm == "frac":
        if background_flux > 0:
            unnorm_power = norm_power * ((n_ph / n_bin - background_flux) ** 2 * n_bin) / (2.0 * dt)
        else:
            unnorm_power = norm_power * (n_ph**2 / n_bin) / (2.0 * dt)
    elif norm == "abs":
        unnorm_power = norm_power * dt * n_bin / 2.0
    elif norm == "none":
        unnorm_power = norm_power
    else:
        raise ValueError("Unknown value for the norm")

    if power_type == "all":
        return unnorm_power
    if power_type == "real":
        return unnorm_power.real
    if power_type in ["abs", "absolute"]:
        return np.abs(unnorm_power)
    raise ValueError("Unrecognized power type")


@lazy_vectorize(
    ["float64(float64, float64, float64, float64, float64, float64)"],
    nopython=True,
    cache=True,
)
def _bias_term(power1, power2, power1_noise, power2_noise, n_ave, input_intrinsic_coherence):
    if n_ave > 500:
        return 0.0
    bsq = power1 * power2 - input_intrinsic_coherence * (power1 - power1_noise) * (
        power2 - power2_noise
    )
    # Without Numba, dividing Python numbers by zero raises an exception; NumPy numbers do not
    return np.float64(bsq) / n_ave


def bias_term(power1, power2, power1_noise, power2_noise, n_ave, intrinsic_coherence=1.0):
    """
    Bias term needed to calculate the coherence.

    Introduced by
    Vaughan & Nowak 1997, ApJ 474, L43

    but implemented here according to the formulation in
    Ingram 2019, MNRAS 489, 392

    As recommended in the latter paper, returns 0 if n_ave > 500

    Parameters
    ----------
    power1 : float ``np.array``
        sub-band periodogram
    power2 : float ``np.array``
        reference-band periodogram
    power1_noise : float
        Poisson noise level of the sub-band periodogram
    power2_noise : float
        Poisson noise level of the reference-band periodogram
    n_ave : int or float
        number of intervals that have been averaged to obtain the input spectra

    Other Parameters
    ----------------
    intrinsic_coherence : float, default 1
        If known, the intrinsic coherence.

    Returns
    -------
    bias : float ``np.array``, same shape as ``power1`` and ``power2``
        The bias term
    """

    # The compiled kernel only accepts double precision, so convert the inputs first.
    return _bias_term(
        np.asarray(power1, dtype=np.float64),
        np.asarray(power2, dtype=np.float64),
        np.asarray(power1_noise, dtype=np.float64),
        np.asarray(power2_noise, dtype=np.float64),
        np.asarray(n_ave, dtype=np.float64),
        np.asarray(intrinsic_coherence, dtype=np.float64),
    )


@lazy_vectorize(
    ["float64(float64, float64, float64)"],
    nopython=True,
    cache=True,
)
def _apply_low_lim_to_coherence_uncertainty(coherence, uncertainty, min_uncertainty):
    """
    Apply a low limit to the uncertainty on the coherence, to avoid zero or negative uncertainties.

    Parameters
    ----------
    coherence : float or float ``np.array``
        The coherence values at all frequencies.
    uncertainty : float or float ``np.array``
        The uncertainty on the coherence at all frequencies. Must have the same
        shape as `coherence`.
    min_uncertainty : float or float ``np.array``
        The minimum uncertainty to apply. Can be a single value or an array of
        the same shape as `coherence` and `uncertainty`.

    Returns
    -------
    uncertainty : float or float ``np.array``
        The uncertainty on the coherence, with the low limit applied.

    Examples
    --------
    >>> coherence = np.array([0.5, 0.0, 0.5])
    >>> uncertainty = np.array([0.1, 0.0, 0.05])
    >>> min_uncertainty = 0.01
    >>> expected = np.array([0.1, 0.01, 0.05])
    >>> res = _apply_low_lim_to_coherence_uncertainty(coherence, uncertainty, min_uncertainty)
    >>> assert np.allclose(res, expected)

    # The same, but with a different minimum uncertainty for each frequency.
    >>> min_uncertainty = np.array([0.01, 0.1, 0.1])
    >>> res = _apply_low_lim_to_coherence_uncertainty(coherence, uncertainty, min_uncertainty)
    >>> expected = np.array([0.1, 0.1, 0.1])
    >>> assert np.allclose(res, expected)

    # All the same, but with scalar inputs.
    >>> coherence = 0.5
    >>> uncertainty = 0.0
    >>> min_uncertainty = 0.01
    >>> expected = 0.01
    >>> res = _apply_low_lim_to_coherence_uncertainty(coherence, uncertainty, min_uncertainty)
    >>> assert np.isclose(res, expected)

    """

    bad = (coherence == 0) | (uncertainty < min_uncertainty)
    if bad:
        uncertainty = min_uncertainty
    return uncertainty


@lazy_vectorize(
    ["float64(complex128, float64, float64, float64, float64, float64, float64)"],
    nopython=True,
    cache=True,
)
def _raw_coherence(
    cross_power,
    power1,
    power2,
    power1_noise,
    power2_noise,
    n_ave,
    intrinsic_coherence,
):
    """
    Raw coherence estimations from cross and power spectra.

    Vaughan & Nowak 1997, ApJ 474, L43

    Parameters
    ----------
    cross_power : complex ``np.array``
        cross spectrum
    power1 : float ``np.array``
        sub-band periodogram
    power2 : float ``np.array``
        reference-band periodogram
    power1_noise : float
        Poisson noise level of the sub-band periodogram
    power2_noise : float
        Poisson noise level of the reference-band periodogram
    n_ave : int or float
        number of intervals that have been averaged to obtain the input spectra

    Other Parameters
    ----------------
    intrinsic_coherence : float, default 1
        If known, the intrinsic coherence.
    return_uncertainty : bool, default False
        Whether to return the uncertainty on the coherence, calculated according to VN97

    Returns
    -------
    coherence : float ``np.array``
        The raw coherence values at all frequencies.
    """
    bsq = _bias_term(power1, power2, power1_noise, power2_noise, n_ave, intrinsic_coherence)
    num = (cross_power * np.conj(cross_power)).real - bsq
    if num < 0:
        num = 0

    den = power1 * power2

    # As in _bias_term, a power of zero must not raise an exception
    coherence = np.float64(num) / den

    return coherence


def raw_coherence(
    cross_power,
    power1,
    power2,
    power1_noise,
    power2_noise,
    n_ave,
    intrinsic_coherence=1.0,
    return_uncertainty=False,
):
    r"""
    Raw coherence estimations from cross and power spectra.

    The function is defined as (see Ingram 2019 [#]_ :

    .. math::

        \tilde{g}^2(f) = \frac{|\langle \tilde{C}(f) \rangle|^2 - \tilde{b}^2}
        {\langle \tilde{P}_1(f) \rangle \langle \tilde{P}_2(f) \rangle}

    where :math:`\tilde{b}^2` is the bias term that accounts for the contribution of Poisson
    noise to the cross spectrum (see :func:`stingray.fourier.bias_term`), and tilde generally indicates noisy
    measurements of the cross spectrum :math:`C` and the power spectra :math:`P_n`.

    Parameters
    ----------
    cross_power : complex ``np.array``
        cross spectrum
    power1 : float ``np.array``
        sub-band periodogram
    power2 : float ``np.array``
        reference-band periodogram
    power1_noise : float
        Poisson noise level of the sub-band periodogram
    power2_noise : float
        Poisson noise level of the reference-band periodogram
    n_ave : int or float
        number of intervals that have been averaged to obtain the input spectra

    Other Parameters
    ----------------
    intrinsic_coherence : float, default 1
        If known, the intrinsic coherence.
    return_uncertainty : bool, default False
        Whether to return the uncertainty on the coherence, calculated according to VN97

    Returns
    -------
    coherence : float ``np.array``
        The raw coherence values at all frequencies.

    References
    ----------
    .. [#] https://doi.org/10.1093/mnras/stz2409
    """

    # The compiled kernels only accept double precision, so convert the inputs first.
    n_ave = np.asarray(n_ave, dtype=np.float64)
    coherence = _raw_coherence(
        np.asarray(cross_power, dtype=np.complex128),
        np.asarray(power1, dtype=np.float64),
        np.asarray(power2, dtype=np.float64),
        np.asarray(power1_noise, dtype=np.float64),
        np.asarray(power2_noise, dtype=np.float64),
        n_ave,
        np.asarray(intrinsic_coherence, dtype=np.float64),
    )
    if return_uncertainty:
        min_uncertainty = 1 / n_ave
        # At zero coherence the formula is 0/0. Its limit is 0, and the low limit below
        # replaces it with min_uncertainty anyway, so leave those entries at 0 here.
        numerator = 2**0.5 * coherence * (1 - coherence)
        denominator = np.sqrt(coherence) * n_ave**0.5
        uncertainty = np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=coherence != 0
        )
        uncertainty = _apply_low_lim_to_coherence_uncertainty(
            coherence, uncertainty, min_uncertainty
        )
        return coherence, uncertainty
    return coherence


@lazy_vectorize(
    ["bool(float64, float64, float64, float64, float64, float64)"],
    nopython=True,
    cache=True,
)
def _check_powers_for_intrinsic_coherence(
    power1, power2, power1_noise, power2_noise, n_ave, threshold
):
    """Compiled core of :func:`check_powers_for_intrinsic_coherence`. Only takes float64."""
    # Consider low power when the power is less than 3 sigma above the noise level.
    # This is somewhat arbitrary, better criteria suggestions are welcome.
    low_power1 = (power1 - power1_noise) <= threshold * power1_noise / np.sqrt(n_ave)
    low_power2 = (power2 - power2_noise) <= threshold * power2_noise / np.sqrt(n_ave)
    return low_power1 or low_power2


def check_powers_for_intrinsic_coherence(
    power1, power2, power1_noise, power2_noise, n_ave, threshold
):
    """Check if the powers are above the threshold for the intrinsic coherence to be well defined.

    Parameters
    ----------
    power1 : float ``np.array``
        sub-band periodogram
    power2 : float ``np.array``
        reference-band periodogram
    power1_noise : float
        Poisson noise level of the sub-band periodogram
    power2_noise : float
        Poisson noise level of the reference-band periodogram
    n_ave : int or float
        number of intervals that have been averaged to obtain the input spectra
    threshold : float
        The threshold in sigma above the noise level for the powers to be considered "high".

    Returns
    -------
    low_power1 : bool ``np.array``
        Whether the powers of the first band are below the threshold.
    low_power2 : bool ``np.array``
        Whether the powers of the second band are below the threshold.

    """
    # The compiled core only accepts double precision, so convert the inputs first.
    return _check_powers_for_intrinsic_coherence(
        *[
            np.asarray(x, dtype=np.float64)
            for x in (power1, power2, power1_noise, power2_noise, n_ave, threshold)
        ]
    )


# Coherence above one within this many machine epsilons of the input precision is rounding.
# Measured rounding excesses for identical signals: about 1e-15 in complex128 and 7e-6 in
# complex64. 1000 eps gives 2e-13 and 1e-4, far from the excesses that noise produces.
_ROUNDING_TOLERANCE_IN_EPS = 1000

_SCORE_KAPPA = 0.83
"""Solves 2 sinh(k) / e = 0.6827: a band of +-k times the mean around the mean of an
exponential distribution contains 68.27% of it. Sets the second-order term of the
coherence variance, so that the 1-sigma interval covers 68% also at zero coherence."""


def _coherence_score_variance(g0, power1, power2, power1_sub, power2_sub, n_ave):
    """Variance of the intrinsic coherence estimate if the true coherence were ``g0``.

    The first-order term is the exact error propagation for Gaussian Fourier amplitudes
    (it reduces to Bendat & Piersol's 2 g (1 - g)^2 / m without noise). The second-order
    term, which dominates at low coherence, comes from the exponential scatter of
    the squared cross spectrum when the true cross spectrum is zero.
    """
    r1 = (power1 - power1_sub) / power1_sub
    r2 = (power2 - power2_sub) / power2_sub
    q = r1 + r2 + r1 * r2
    g0 = np.clip(g0, 0, None)
    first = (2 * g0 * (1 - g0) * (1 - g0 + q) + g0**2 * (r1 + r2) ** 2) / n_ave
    second = (
        _SCORE_KAPPA
        * (power1 * power2 - g0 * power1_sub * power2_sub)
        / (n_ave * power1_sub * power2_sub)
    ) ** 2
    return np.clip(first, 0, None) + second


def _coherence_score_interval(
    coherence, *args, variance=None, upper_limit=2.0, n_grid=201, n_bisect=30
):
    """1-sigma interval on the intrinsic coherence, by test inversion.

    It contains all the values ``g0`` for which the measured coherence is within one
    standard deviation of ``g0``, the standard deviation being calculated assuming that
    ``g0`` is the true value (see ``_coherence_score_variance``). The interval is not
    restricted to [0, 1]: an interval below zero means that the cross spectrum is weaker
    than expected from noise alone. Below zero the standard deviation is that at zero, so
    the lower end there is analytic; above zero, the values are searched up to
    ``upper_limit``, or up to the estimate if larger; ``upper_limit`` is returned as the
    upper end if it is accepted (the data do not constrain the coherence). ``args`` are
    the remaining arguments of ``variance``, all with the shape of ``coherence``;
    ``variance`` defaults to ``_coherence_score_variance``. Input of any shape is
    flattened for the calculation.
    """
    if variance is None:
        variance = _coherence_score_variance
    shape = coherence.shape
    coherence = coherence.ravel()
    args = [np.broadcast_to(a, shape).ravel() for a in args]
    grid = np.linspace(0, upper_limit, n_grid)
    col = lambda x: np.asarray(x)[..., None]
    lower = np.full(coherence.shape, np.nan)
    upper = np.full(coherence.shape, np.nan)

    chunk = 10000
    for start in range(0, coherence.size, chunk):
        idx = slice(start, start + chunk)
        g = coherence[idx]

        def accepted(g0):
            var = variance(g0, *[col(a[idx]) for a in args])
            return (col(g) - g0) ** 2 <= var

        def refine(inside, outside):
            # bisection between an accepted and a rejected value
            for _ in range(n_bisect):
                mid = 0.5 * (inside + outside)
                good = accepted(mid[:, None])[:, 0]
                inside, outside = np.where(good, mid, inside), np.where(good, outside, mid)
            return inside

        s0 = np.sqrt(variance(0.0, *[a[idx] for a in args]))
        negative = g - s0 <= 0  # some values below zero are accepted
        # The estimate itself is always accepted; add it to the grid values, so that
        # intervals narrower than the grid step are found too.
        ok = accepted(grid)
        found = ok.any(-1)
        top = np.where(found, grid[n_grid - 1 - np.argmax(ok[:, ::-1], -1)], -np.inf)
        bottom = np.where(found, grid[np.argmax(ok, -1)], np.inf)
        v_hi = np.maximum(top, g)
        v_lo = np.clip(np.minimum(bottom, g), 0, None)

        below = grid[np.clip(np.searchsorted(grid, v_lo) - 1, 0, None)]
        lo = np.where(v_lo <= 0, 0.0, refine(v_lo, below))
        above = grid[np.clip(np.searchsorted(grid, v_hi, side="right"), None, n_grid - 1)]
        hi = np.where(v_hi >= upper_limit, v_hi, refine(v_hi, above))

        lower[idx] = np.where(negative, g - s0, lo)
        # nothing accepted above zero: the whole interval is negative
        upper[idx] = np.where(found | (g >= 0), hi, g + s0)
    return lower.reshape(shape), upper.reshape(shape)


def intrinsic_coherence(
    cross_power,
    power1,
    power2,
    power1_noise,
    power2_noise,
    n_ave,
    return_uncertainty=False,
    return_interval=False,
    adjust_bias=None,
    atol=None,
):
    r"""
    Intrinsic coherence estimations from cross and power spectra.

    The coherence measures how much of the variability in two energy bands is linearly
    related, from 0 (unrelated) to 1 (one band is a filtered copy of the other).
    Following Vaughan & Nowak 1997, ApJ 474, L43 (VN97), the "intrinsic" coherence removes
    the effect of Poisson noise:

    .. math::

        \tilde{\gamma}^2(f) = \frac{|\langle \tilde{C}(f) \rangle|^2 - \tilde{b}^2}
        {S_1 S_2 - \tilde{c}^2}

    where :math:`\langle \tilde{C}\rangle` is the cross spectrum and
    :math:`\langle \tilde{P}_n\rangle` the power spectra, averaged over :math:`m` segments,
    and :math:`S_n = \langle \tilde{P}_n\rangle - P_{n, \rm noise}` the noise-subtracted
    powers.

    * :math:`\tilde{b}^2 = \langle \tilde{P}_1\rangle \langle \tilde{P}_2\rangle / m` is
      the bias of the squared cross spectrum: the averaged cross spectrum scatters around
      its true value, and its squared modulus is on average larger than the true one by
      the variance of this scatter. This includes the incoherent part of the signal, which
      the bias term of VN97 does not.
    * :math:`\tilde{c}^2 = \max(|\langle \tilde{C}\rangle|^2 - \tilde{b}^2, 0) / m`
      corrects a smaller bias of the denominator: the two powers are correlated when the
      bands are coherent.

    The result is not clipped: when the cross spectrum is weaker than expected from noise,
    the estimate is negative, as an unbiased estimate of a value close to zero should
    sometimes be. It is NaN where a power is not above its noise level.

    The 1-sigma interval (``return_interval``) is valid from zero to full coherence and
    from weak to strong signals. It contains all the values :math:`\gamma^2_0` for which
    the measured coherence is within one standard deviation of :math:`\gamma^2_0`, the
    standard deviation being calculated assuming that :math:`\gamma^2_0` is the true
    value. The standard deviation adds the exact first-order error propagation and a
    second-order term that dominates at low coherence. The interval is asymmetric in
    general, and, like the estimate, it is not restricted to [0, 1]: an interval entirely
    below 0 means that the cross spectrum is weaker than expected from noise alone, one
    entirely above 1 that the powers fluctuated low. Values are searched up to 2, or up to
    the estimate if larger; an upper end of 2 means that the data do not constrain the
    coherence from above. In simulations, the interval contains the true value 64-75% of
    the time when the signal is significant, and somewhat more often (up to 78%) when it
    is not.

    If the reference band contains the subject band, subtract the subject band's noise
    level from ``cross_power`` first (Ingram 2019, MNRAS 489, 3927, eq. 6). If the subject
    band is a large part of the reference band, the estimate is then biased low by up to
    about :math:`2/m`, and the interval is too wide; see the coherence page of the docs.

    Parameters
    ----------
    cross_power : complex ``np.array``
        Cross spectrum
    power1 : float ``np.array``
        Sub-band periodogram. Must have the same shape as ``cross_power``.
    power2 : float ``np.array``
        Reference-band periodogram. Must have the same shape as ``cross_power``.
    power1_noise : float or float ``np.array`` of the same shape as ``cross_power``
        Poisson noise level of the sub-band periodogram
    power2_noise : float or float ``np.array`` of the same shape as ``cross_power``
        Poisson noise level of the reference-band periodogram
    n_ave : int or float or int ``np.array`` of the same shape as ``cross_power``
        number of intervals that have been averaged to obtain the input spectra

    Other Parameters
    ----------------
    return_uncertainty : bool, default False
        Also return a symmetric uncertainty, half the width of the 1-sigma interval.
    return_interval : bool, default False
        Also return the lower and upper ends of the 1-sigma interval. If True,
        ``return_uncertainty`` is ignored.
    adjust_bias : bool
        Deprecated and ignored: the bias term is now exact, and needs no iterative
        adjustment.
    atol : float
        Deprecated and ignored.

    Returns
    -------
    coherence : float ``np.array``
        The intrinsic coherence values at all frequencies.
    uncertainty : float ``np.array``, optional
        Half the width of the 1-sigma interval, if ``return_uncertainty`` is True.
    lower, upper : float ``np.array``, optional
        The ends of the 1-sigma interval, if ``return_interval`` is True.

    """
    if adjust_bias is not None or atol is not None:
        warnings.warn(
            "adjust_bias and atol are deprecated and ignored in intrinsic_coherence: the bias "
            "term is now exact, and needs no iterative adjustment.",
            DeprecationWarning,
        )
    single_power = np.ndim(cross_power) == 0
    cross_power, power1, power2, power1_noise, power2_noise, n_ave = [
        np.atleast_1d(a)
        for a in np.broadcast_arrays(cross_power, power1, power2, power1_noise, power2_noise, n_ave)
    ]
    power1 = power1.real.astype(float)
    power2 = power2.real.astype(float)
    n_ave = n_ave.astype(float)

    bad = (power1 <= power1_noise) | (power2 <= power2_noise)
    power1_sub = np.where(bad, np.nan, power1 - power1_noise)
    power2_sub = np.where(bad, np.nan, power2 - power2_noise)

    csq = cross_power.real**2 + cross_power.imag**2
    bsq = power1 * power2 / n_ave
    csq_true = np.clip(csq - bsq, 0, power1_sub * power2_sub)
    coherence = (csq - bsq) / (power1_sub * power2_sub - csq_true / n_ave)

    if np.any(bad):
        warnings.warn(
            "NaN values detected in intrinsic_coherence calculation. This happens when the powers "
            "are not above the noise level, and the coherence is not defined. Consider "
            "rebinning the spectra to increase the signal-to-noise ratio."
        )

    extra = ()
    if return_interval or return_uncertainty:
        lower, upper = _coherence_score_interval(
            coherence, power1, power2, power1_sub, power2_sub, n_ave
        )
        extra = (lower, upper) if return_interval else ((upper - lower) / 2,)

    out = (coherence,) + extra
    if single_power:
        out = tuple(o[0] for o in out)
    return out if len(out) > 1 else out[0]


def estimate_intrinsic_coherence(cross_power, power1, power2, power1_noise, power2_noise, n_ave):
    """
    Estimate intrinsic coherence

    Deprecated: use :func:`intrinsic_coherence`.

    Parameters
    ----------
    cross_power : complex ``np.array``
        cross spectrum
    power1 : float ``np.array``
        sub-band periodogram
    power2 : float ``np.array``
        reference-band periodogram
    power1_noise : float
        Poisson noise level of the sub-band periodogram
    power2_noise : float
        Poisson noise level of the reference-band periodogram
    n_ave : int or float
        number of intervals that have been averaged to obtain the input spectra

    Returns
    -------
    coherence : float ``np.array``
        The estimated intrinsic coherence, at all frequencies.
    """
    warnings.warn(
        "estimate_intrinsic_coherence is deprecated. Use intrinsic_coherence instead.",
        DeprecationWarning,
    )
    return intrinsic_coherence(cross_power, power1, power2, power1_noise, power2_noise, n_ave)


def _cross_coherence_score_variance(
    x, s11, s22, pa1, pb1, pa2, pb2, n_ave, phase=0.0, crosstalk_a=0.0, crosstalk_b=0.0
):
    r"""Variance of the cross-detector coherence estimate if the true coherence were ``x``.

    First-order error propagation for Gaussian Fourier amplitudes, plus the second-order
    term of ``_coherence_score_variance``, which dominates at low coherence. The first
    order uses all the averaged products of the amplitudes :math:`(A_1, B_1, A_2, B_2)`
    and Isserlis' theorem. If the true coherence is ``x``, then
    :math:`S_{12} = \sqrt{x S_{11} S_{22}} e^{i\phi}`, and the same-detector cross spectra are
    :math:`C_A = S_{12} + ` ``crosstalk_a`` and :math:`C_B = S_{12} + ` ``crosstalk_b``.
    The crosstalk terms are what dead time adds to the cross spectrum of the two bands in
    the same detector. Without them, the result does not depend on ``phase``.
    """
    x = np.clip(x, 0, None)
    s12 = np.sqrt(x * s11 * s22) * np.exp(1j * phase)
    # R[i][j] = <a_i^* a_j>, for amplitudes 0: A1, 1: B1, 2: A2, 3: B2
    upper = {
        (0, 0): pa1,
        (1, 1): pb1,
        (2, 2): pa2,
        (3, 3): pb2,
        (0, 1): s11,
        (2, 3): s22,
        (0, 3): s12,
        (1, 2): s12,
        (0, 2): s12 + crosstalk_a,
        (1, 3): s12 + crosstalk_b,
    }

    def r(i, j):
        return upper[(i, j)] if i <= j else np.conj(upper[(j, i)])

    # The estimate changes by Re(sum of c * d(a_i^* a_j)) when the averaged products change
    c12 = np.conj(s12) / (s11 * s22)
    terms = [(0, 1, -x / s11), (2, 3, -x / s22), (0, 3, c12), (1, 2, c12)]
    total = 0
    for i, j, c in terms:
        for k, l, d in terms:
            # Isserlis: covariance and pseudo-covariance of a_i^* a_j and a_k^* a_l
            total = total + c * np.conj(d) * r(i, k) * r(l, j) + c * d * r(i, l) * r(k, j)
    first = total.real / (2 * n_ave)
    bias = (pa1 * pb2 + pb1 * pa2 + 2 * s11 * s22) / 4
    second = (_SCORE_KAPPA * (bias - x * s11 * s22) / (n_ave * s11 * s22)) ** 2
    return np.clip(first, 0, None) + second


def cross_detector_coherence(
    power1,
    power2,
    cross_power,
    auto_powers,
    n_ave,
    return_uncertainty=False,
    return_interval=False,
    same_detector_cross=None,
):
    r"""Intrinsic coherence from a cross-spectral matrix built by crossing two detectors.

    For detectors :math:`A` and :math:`B` and energy bands 1 and 2, the matrix has
    entries :math:`S_{11} = {\rm Re}\langle A_1^* B_1\rangle`,
    :math:`S_{22} = {\rm Re}\langle A_2^* B_2\rangle` and
    :math:`S_{12} = \langle A_1^* B_2 + B_1^* A_2\rangle / 2`, averaged over :math:`m`
    segments (and/or frequencies). The Poisson noise of two detectors is independent, so
    none of these entries contains a noise level and nothing is subtracted (Bachetti et
    al. 2015 did this for the power spectrum). The coherence is

    .. math::

        \gamma^2 = \frac{|S_{12}|^2 - b^2}{S_{11} S_{22} - c^2}

    * :math:`b^2 = (p_{A1} p_{B2} + p_{B1} p_{A2} + 2 S_{11} S_{22}) / (4m)` is the bias
      of the squared cross spectrum, where :math:`p_{Xn} = \langle |X_n|^2 \rangle` are
      the power spectra of each detector in each band. The averaged cross spectrum
      scatters around its true value, and its squared modulus is on average larger than
      the true one by the variance of this scatter.
    * :math:`c^2 = \max(|S_{12}|^2 - b^2, 0) / m` corrects the bias of the denominator:
      the two cospectra are correlated when the bands are coherent.

    Average or rebin the entries **first**, then calculate the coherence. Negative values
    are returned as they are, not clipped: they are expected when the signal is weak. The
    result is NaN where a cospectrum is not positive, meaning that no signal is measured
    in that band.

    The 1-sigma interval works as in :func:`intrinsic_coherence` (see there): it contains
    all values :math:`\gamma^2_0` for which the measured coherence is within one standard
    deviation of :math:`\gamma^2_0`, the standard deviation being calculated assuming
    that :math:`\gamma^2_0` is the true value. It is not restricted to [0, 1]. In
    simulations with equal and unequal detectors, it contains the true value 63-76% of the
    time when at least 30 segments are averaged and the coherence can be measured; with
    10 segments, it can drop to 56% at high coherence.

    Dead time correlates the noise of the two bands *within* each detector: a photon in one
    band blinds the detector to the other. This does not bias the coherence, but it changes
    its scatter, making the interval too wide or too narrow. Pass the cross spectra of the
    two bands within each detector, :math:`C_A = \langle A_1^* A_2\rangle` and
    :math:`C_B = \langle B_1^* B_2\rangle`, as ``same_detector_cross`` to take this into
    account. In a simulation with 2.5 ms of dead time, at frequencies from 0.1 to 400 Hz,
    the coverage is 64-72% with them, and 49-78% without them.

    Parameters
    ----------
    power1, power2 : float or `np.ndarray`
        The averaged cospectra :math:`S_{11}` and :math:`S_{22}` of the two bands.
    cross_power : complex or `np.ndarray`
        The averaged cross spectrum :math:`S_{12}` between the two bands.
    auto_powers : tuple of four floats or `np.ndarray`
        The averaged power spectra of detector A in band 1, B in band 1, A in band 2 and B
        in band 2 (as in ``CrossDetectorSpectralMatrix.auto_powers``), in the same
        normalization as the cospectra.
    n_ave : int, float or `np.ndarray`
        Number of segments times number of frequencies averaged to obtain the entries.
        With ``np.inf``, no bias is subtracted.

    Other Parameters
    ----------------
    return_uncertainty : bool, default False
        Also return a symmetric uncertainty, half the width of the 1-sigma interval.
    return_interval : bool, default False
        Also return the lower and upper ends of the 1-sigma interval. If True,
        ``return_uncertainty`` is ignored.
    same_detector_cross : tuple of two complex or `np.ndarray`, optional
        The averaged cross spectra of band 1 and band 2 within detector A and within
        detector B (as in ``CrossDetectorSpectralMatrix.same_detector_cross``). They only
        change the interval. Recommended when the detectors have dead time.

    Returns
    -------
    coherence : float or `np.ndarray`
        The intrinsic coherence, 1 for perfectly correlated bands.
    uncertainty : float or `np.ndarray`, optional
        Half the width of the 1-sigma interval, if ``return_uncertainty`` is True.
    lower, upper : float or `np.ndarray`, optional
        The ends of the 1-sigma interval, if ``return_interval`` is True.

    Examples
    --------
    >>> float(cross_detector_coherence(4.0, 1.0, 1 + 1j, (5.0, 6.0, 2.0, 3.0), np.inf))
    0.5
    """
    single_power = np.ndim(cross_power) == 0
    same = (cross_power, cross_power) if same_detector_cross is None else same_detector_cross
    arrays = [
        np.atleast_1d(a)
        for a in np.broadcast_arrays(power1, power2, cross_power, *auto_powers, n_ave, *same)
    ]
    s11, s22 = arrays[0].real.astype(float), arrays[1].real.astype(float)
    cross_power = arrays[2]
    auto = [a.real.astype(float) for a in arrays[3:7]]
    n_ave = arrays[7].astype(float)
    # what the same-detector cross spectra have in addition to the source (e.g. dead time)
    crosstalk = [a.astype(complex) - cross_power for a in arrays[8:10]]

    bad = (s11 <= 0) | (s22 <= 0)
    s11, s22 = np.where(bad, np.nan, s11), np.where(bad, np.nan, s22)

    pa1, pb1, pa2, pb2 = auto
    bsq = (pa1 * pb2 + pb1 * pa2 + 2 * s11 * s22) / (4 * n_ave)
    num = cross_power.real**2 + cross_power.imag**2 - bsq
    coherence = num / (s11 * s22 - np.clip(num, 0, s11 * s22) / n_ave)

    if np.any(bad):
        warnings.warn(
            "NaN values detected in cross_detector_coherence calculation. This happens when "
            "a cospectrum is not positive, and the coherence is not defined. Consider "
            "rebinning the spectra to increase the signal-to-noise ratio."
        )

    extra = ()
    if return_interval or return_uncertainty:
        lower, upper = _coherence_score_interval(
            coherence,
            s11,
            s22,
            *auto,
            n_ave,
            np.angle(cross_power),
            *crosstalk,
            variance=_cross_coherence_score_variance,
        )
        extra = (lower, upper) if return_interval else ((upper - lower) / 2,)

    out = (coherence,) + extra
    if single_power:
        out = tuple(o[0] for o in out)
    return out if len(out) > 1 else out[0]


def get_rms_from_rms_norm_periodogram(power_sqrms, poisson_noise_sqrms, df, M, low_M_buffer_size=4):
    r"""Calculate integrated rms spectrum (frac or abs).

    If M=1, it starts by rebinning the powers slightly in order to get a slightly
    better approximation for the error bars.

    Parameters
    ----------
    power_sqrms : array-like
        Powers, in units of fractional rms ($(rms/mean)^2 Hz{-1}$)
    poisson_noise_sqrms : float
        Poisson noise level, in units of fractional rms ($(rms/mean)^2 Hz{-1}$
    df : float or ``np.array``, same dimension of ``power_sqrms``
        The frequency resolution of each power
    M : int or ``np.array``, same dimension of ``power_sqrms``
        The number of powers averaged to obtain each value of power.

    Other Parameters
    ----------------
    low_M_buffer_size : int, default 4
        If M=1, the powers are rebinned to have a minimum of ``low_M_buffer_size`` powers
        in each bin. This is done to get a better estimate of the error bars.
    """
    from stingray.utils import rebin_data

    m_is_iterable = isinstance(M, Iterable)
    df_is_iterable = isinstance(df, Iterable)

    # if M is an iterable but all values are the same, let's simplify
    if m_is_iterable and len(list(set(M))) == 1:
        M = M[0]
        m_is_iterable = False
    # the same with df
    if df_is_iterable and len(list(set(df))) == 1:
        df = df[0]
        df_is_iterable = False

    low_M_values = M < 30

    if np.any(M < 30):
        quantity = "Some"
        if not m_is_iterable or np.count_nonzero(low_M_values) == M.size:
            quantity = "All"
        warnings.warn(
            f"{quantity} power spectral bins have M<30. The error bars on the rms might be wrong. "
            "In some cases one might try to increase the number of segments, for example by "
            "reducing the segment size, in order to obtain at least 30 segments."
        )
    # But they cannot be of different kind. There would be something wrong with the data
    if m_is_iterable != df_is_iterable:
        raise ValueError("M and df must be either both constant, or none of them.")

    # If powers are not rebinned and M=1, we rebin them slightly. The error on the power is tricky,
    # because powers follow a non-central chi squared distribution. If we combine powers with
    # very different underlying signal level, the error bars will be completely wrong. But
    # nearby powers have a higher chance of having similar values, and so, by combining them,
    # we have a higher chance of obtaining sensible quasi-Gaussian error bars, easier to
    # propagate through standard quadrature summation
    if not m_is_iterable and M == 1 and power_sqrms.size > low_M_buffer_size:
        _, local_power_sqrms, _, local_M = rebin_data(
            np.arange(power_sqrms.size) * df,
            power_sqrms,
            df * low_M_buffer_size,
            yerr=None,
            method="average",
            dx=df,
        )
        local_df = df * local_M
        total_local_powers = local_M * local_power_sqrms.size
        total_power_err = np.sqrt(np.sum(local_power_sqrms**2 * local_df**2 / local_M))
        total_power_err *= power_sqrms.size / total_local_powers
    else:
        total_power_err = np.sqrt(np.sum(power_sqrms**2 * df**2 / M))

    powers_sub = power_sqrms - poisson_noise_sqrms

    total_power_sub = np.sum(powers_sub * df)

    if total_power_sub < 0:
        # By the definition, it makes no sense to define an error bar here.
        warnings.warn("Poisson-subtracted power is below 0")
        return 0.0, 0.0

    rms = np.sqrt(total_power_sub)

    high_snr_err = 0.5 / rms * total_power_err

    return rms, high_snr_err


def get_rms_from_unnorm_periodogram(
    unnorm_powers,
    nphots_per_segment,
    df,
    M=1,
    poisson_noise_unnorm=None,
    segment_size=None,
    kind="frac",
):
    """Calculate the fractional rms amplitude from unnormalized powers.

    We assume the powers come from an unnormalized Bartlett periodogram.
    If so, the Poisson noise level is ``nphots_per_segment``, but the user
    can specify otherwise (e.g. if the Poisson noise level is altered by dead time, or
    if the light curve has Gaussian error bars).
    The ``segment_size`` and ``nphots_per_segment`` parameters refer to the length
    and averaged counts of each segment of data used for the Bartlett periodogram.

    Parameters
    ----------
    unnorm_powers : np.ndarray
        The unnormalized power spectrum
    nphots_per_segment : float
        The averaged number of photons per segment of the data used for the Bartlett periodogram
    df : float
        The frequency resolution of the periodogram

    Other parameters
    ----------------
    poisson_noise_unnorm : float
        The unnormalized Poisson noise level
    segment_size : float
        The size of the segment, in seconds
    M : int
        The number of segments averaged to obtain the periodogram
    kind : str
        One of "frac" or "abs"
    """
    if segment_size is None:
        segment_size = 1 / np.min(df)

    if poisson_noise_unnorm is None:
        poisson_noise_unnorm = nphots_per_segment

    meanrate = nphots_per_segment / segment_size

    def to_leahy(powers):
        return powers * 2.0 / nphots_per_segment

    def to_frac(powers):
        return to_leahy(powers) / meanrate

    def to_abs(powers):
        return to_leahy(powers) * meanrate

    if kind.startswith("frac"):
        to_norm = to_frac
    elif kind.startswith("abs"):
        to_norm = to_abs
    else:
        raise ValueError("Only 'frac' or 'abs' rms are supported.")

    poisson = to_norm(poisson_noise_unnorm)
    powers = to_norm(unnorm_powers)

    return get_rms_from_rms_norm_periodogram(powers, poisson, df, M)


def error_on_averaged_cross_spectrum(
    cross_power, seg_power, ref_power, n_ave, seg_power_noise, ref_power_noise, common_ref=False
):
    """
    Error on cross spectral quantities.

    `Ingram 2019 <https://scixplorer.org/abs/2019MNRAS.489.3927I/abstract>`__ details
    the derivation of the corrected formulas when the subject band is included in the reference
    band (and photons are presents in both bands, so this does _not_ involve overlapping bands from
    different detectors).
    The keyword argument ``common_ref`` indicates if the reference band also contains the photons
    of the subject band.

    The same formulas (``common_ref=True``) describe the scatter between many energy bands with the
    same reference band, even if they have no photons in common with it. Use them for quantities
    versus energy, such as covariance spectra. For quantities versus frequency, with separate bands,
    use ``common_ref=False``.

    Note: this is only valid for a very large number of averaged powers.
    Beware if n_ave < 50 or so. With few averaged powers, noise can push the coherence above
    one; the phase-lag errors in those bins are NaN.

    Parameters
    ----------
    cross_power : complex ``np.array``
        cross spectrum
    seg_power : float ``np.array``
        sub-band periodogram
    ref_power : float ``np.array``
        reference-band periodogram
    seg_power_noise : float
        Poisson noise level of the sub-band periodogram
    ref_power_noise : float
        Poisson noise level of the reference-band periodogram
    n_ave : int or float
        number of intervals that have been averaged to obtain the input spectra

    Other Parameters
    ----------------
    common_ref : bool, default False
        Are data in the sub-band also included in the reference band?

    Returns
    -------
    dRe : float ``np.array``
        Error on the real part of the cross spectrum
    dIm : float ``np.array``
        Error on the imaginary part of the cross spectrum
    dphi : float ``np.array``
        Error on the angle (or phase lag)
    dG : float ``np.array``
        Error on the modulus of the cross spectrum

    """
    if np.any(np.asarray(n_ave) < 30):
        warnings.warn(
            "n_ave is below 30. Please note that the error bars "
            "on the quantities derived from the cross spectrum "
            "are only reliable for a large number of averaged "
            "powers."
        )
    two_n_ave = 2 * n_ave
    if common_ref:
        Gsq = (cross_power * np.conj(cross_power)).real
        bsq = bias_term(seg_power, ref_power, seg_power_noise, ref_power_noise, n_ave)
        frac = (Gsq - bsq) / (ref_power - ref_power_noise)
        power_over_2n = ref_power / two_n_ave

        # Eq. 18
        dRe = dIm = dG = np.sqrt(power_over_2n * (seg_power - frac))
        # Eq. 19
        dphi = np.sqrt(
            power_over_2n * (seg_power / (Gsq - bsq) - 1 / (ref_power - ref_power_noise))
        )

    else:
        PrPs = ref_power * seg_power
        dRe = np.sqrt((PrPs + cross_power.real**2 - cross_power.imag**2) / two_n_ave)

        gsq = raw_coherence(
            cross_power,
            seg_power,
            ref_power,
            seg_power_noise,
            ref_power_noise,
            n_ave,
            return_uncertainty=False,
        )
        # A coherence above one, but only by rounding (within a few machine epsilons of the
        # input precision), is compatible with one: the errors are set to zero. Anything larger
        # gives NaN: noise bins where the bias correction pushes the coherence above one, or
        # inconsistent inputs.
        eps = np.finfo(np.result_type(cross_power, seg_power, ref_power, np.float32)).eps
        # The coherence is calculated in double precision, even if the inputs have more
        tol = _ROUNDING_TOLERANCE_IN_EPS * max(eps, np.finfo(np.float64).eps)
        rounding_above_one = (gsq > 1) & (gsq - 1 <= tol)
        dim_num = PrPs - cross_power.real**2 + cross_power.imag**2
        rounding_negative = (dim_num < 0) & (-dim_num <= tol * PrPs)
        dim_num = np.where(rounding_negative, 0, dim_num)
        dIm = np.sqrt(dim_num / two_n_ave)

        # A coherence of exactly zero gives an infinite error on the phase lag, which is the
        # correct limit. Zero power in a band gives NaN or infinite values on purpose.
        # The square root keeps its warning, for the coherences above one.
        dphi_num = np.where(rounding_above_one, 0, 1 - gsq)
        with np.errstate(divide="ignore", invalid="ignore"):
            dphi_ratio = dphi_num / (2 * gsq * n_ave)
        dphi = np.sqrt(dphi_ratio)
        dG = np.sqrt(PrPs / n_ave)

    return dRe, dIm, dphi, dG


def cross_to_covariance(cross_power, ref_power, ref_power_noise, delta_nu):
    """
    Convert a cross spectrum into a covariance spectrum.

    Covariance:
    Wilkinson & Uttley 2009, MNRAS, 397, 666

    Complex covariance:
    Mastroserio et al. 2018, MNRAS, 475, 4027

    Parameters
    ----------
    cross_power : complex ``np.array``
        cross spectrum
    ref_power : float ``np.array``
        reference-band periodogram
    ref_power_noise : float
        Poisson noise level of the reference-band periodogram
    delta_nu : float or ``np.array``
        spectral resolution. Can be a float, or an array if the spectral
        resolution is not constant throughout the periodograms

    Returns
    -------
    covariance : complex ``np.array``
        The cross spectrum, normalized as a covariance.

    """
    return cross_power * np.sqrt(delta_nu / (ref_power - ref_power_noise))


def _which_segment_idx_fun(binned=False, dt=None):
    """
    Select which segment index function from ``gti.py`` to use.

    If ``binned`` is ``False``, call the unbinned function.

    If ``binned`` is not ``True``, call the binned function.

    Note that in the binned function ``dt`` is an optional parameter.
    We pass it if the user specifies it.
    """
    # Make function interface equal (fluxes gets ignored)
    if not binned:
        # Define a new function, make sure that, by default, the sort check
        # is disabled.
        def fun(*args, **kwargs):
            check_sorted = kwargs.pop("check_sorted", False)
            return generate_indices_of_segment_boundaries_unbinned(
                *args, check_sorted=check_sorted, **kwargs
            )

    else:
        # Define a new function, so that we can pass the correct dt as an
        # argument.
        def fun(*args, **kwargs):
            return generate_indices_of_segment_boundaries_binned(*args, dt=dt, **kwargs)

    return fun


def get_average_ctrate(times, gti, segment_size, counts=None):
    """
    Calculate the average count rate during the observation.

    This function finds the same segments that the averaged periodogram
    functions (``avg_cs_from_iterables``, ``avg_pds_from_iterables`` etc) will
    use, and returns the mean count rate.
    If ``counts`` is ``None``, the input times are interpreted as events.
    Otherwise, the number of events is taken from ``counts``

    Parameters
    ----------
    times : float ``np.array``
        Array of times
    gti : [[gti00, gti01], [gti10, gti11], ...]
        good time intervals
    segment_size : float
        length of segments

    Other parameters
    ----------------
    counts : float ``np.array``, default None
        Array of counts per bin

    Returns
    -------
    ctrate : float
        The average count rate in the segments that are used for the analysis.

    Examples
    --------
    >>> times = np.sort(np.random.uniform(0, 1000, 1000))
    >>> gti = np.asanyarray([[0, 1000]])
    >>> counts, _ = np.histogram(times, bins=np.linspace(0, 1000, 11))
    >>> bin_times = np.arange(50, 1000, 100)
    >>> assert get_average_ctrate(bin_times, gti, 1000, counts=counts) == 1.0
    >>> assert get_average_ctrate(times, gti, 1000) == 1.0
    """
    n_ph = 0
    n_intvs = 0
    binned = counts is not None
    func = _which_segment_idx_fun(binned)

    for _, _, idx0, idx1 in func(times, gti, segment_size):
        if not binned:
            n_ph += idx1 - idx0
        else:
            n_ph += np.sum(counts[idx0:idx1])
        n_intvs += 1

    return n_ph / (n_intvs * segment_size)


def get_flux_iterable_from_segments(
    times, gti, segment_size, n_bin=None, dt=None, fluxes=None, errors=None
):
    """
    Get fluxes from different segments of the observation.

    If ``fluxes`` is ``None``, the input times are interpreted as events, and
    they are split into many binned series of length ``segment_size`` with
    ``n_bin`` bins.

    If ``fluxes`` is an array, the number of events corresponding to each time
    bin is taken from ``fluxes``

    Therefore, at least one of either ``n_bin`` and ``fluxes`` needs to be
    specified.

    Parameters
    ----------
    times : float ``np.array``
        Array of times
    gti : [[gti00, gti01], [gti10, gti11], ...]
        good time intervals
    segment_size : float
        length of segments. If ``None``, the full light curve is used.

    Other parameters
    ----------------
    n_bin : int, default None
        Number of bins to divide the ``segment_size`` in
    fluxes : float ``np.array``, default None
        Array of fluxes.
    errors : float ``np.array``, default None
        Array of error bars corresponding to the flux values above.
    dt : float, default None
        Time resolution of the light curve used to produce periodograms

    Yields
    ------
    flux : ``np.array``
        Array of fluxes
    err : ``np.array``
        (optional) if ``errors`` is None, an array of errors in the segment

    """
    if fluxes is None and n_bin is None:
        raise ValueError(
            "At least one between fluxes (if light curve) and n_bin (if events) has to be set"
        )

    binned = fluxes is not None
    cast_kind = float
    if dt is None and binned:
        dt = np.median(np.diff(times[:100]))

    if binned:
        fluxes = np.asanyarray(fluxes)
        if np.iscomplexobj(fluxes):
            cast_kind = complex

    if segment_size is None:
        segment_size = gti[-1, 1] - gti[0, 0]

        def fun(times, gti, segment_size):
            return [[gti[0, 0], gti[-1, 1], 0, times.size]]

    else:
        fun = _which_segment_idx_fun(binned, dt)

    for s, e, idx0, idx1 in fun(times, gti, segment_size):
        if idx1 - idx0 < 2:
            yield None
            continue
        if not binned:
            # astype here serves to avoid integer rounding issues in Windows,
            # where long is a 32-bit integer.
            cts = histogram(
                (times[idx0:idx1] - s).astype(float), bins=n_bin, range=[0, segment_size]
            ).astype(float)
            cts = np.array(cts)
        else:
            cts = fluxes[idx0:idx1].astype(cast_kind)
            if errors is not None:
                cts = cts, errors[idx0:idx1].astype(cast_kind)

        yield cts


def get_event_iterable_from_segments(times, gti, segment_size):
    """Get the event times in each segment of the observation, without binning.

    The unbinned counterpart of `get_flux_iterable_from_segments` for events,
    for use with ``ft_method="nufft"``.

    Parameters
    ----------
    times : float `np.array`
        Array of event times
    gti : [[gti00, gti01], [gti10, gti11], ...]
        Good time intervals
    segment_size : float
        Length of segments. If ``None``, the full observation is used.

    Yields
    ------
    times : float `np.array` or None
        The event times in each segment, relative to the start of the segment.
        As in `get_flux_iterable_from_segments`, ``None`` is yielded for
        segments with fewer than two events.
    """
    if segment_size is None:

        def fun(times, gti, segment_size):
            return [[gti[0, 0], gti[-1, 1], 0, times.size]]

    else:
        fun = _which_segment_idx_fun(binned=False)

    for s, _, idx0, idx1 in fun(times, gti, segment_size):
        if idx1 - idx0 < 2:
            yield None
            continue

        # astype here serves to avoid integer rounding issues in Windows,
        # where long is a 32-bit integer.
        yield (times[idx0:idx1] - s).astype(float)


@njit()
def _safe_array_slice_indices(input_size, input_center_idx, nbins):
    """Calculate the indices needed to extract a n-bin slice of an array, centered at an index.

    Let us say we have an array of size ``input_size`` and we want to extract a slice of
    ``nbins`` centered at index ``input_center_idx``. We should be robust when the slice goes
    beyond the edges of the input array, possibly leaving missing values in the output array.
    This function calculates the indices needed to extract the slice from the input array, and
    the indices in the output array that will be filled.

    In the most common case, the slice is entirely contained within the input array, so that the
    output slice will just be ``[0:nbins]`` and the input slice
    ``[input_center_idx - nbins // 2: input_center_idx - nbins // 2 + nbins]``.

    Parameters
    ----------
    input_size : int
        Input array size
    center_idx : int
        Index of the center of the slice
    nbins : int
        Number of bins to extract

    Returns
    -------
    input_slice : list
        Indices to extract the slice from the input array
    output_slice : list
        Indices to fill the output array

    Examples
    --------
    >>> _safe_array_slice_indices(input_size=10, input_center_idx=5, nbins=3)
    ([4, 7], [0, 3])

    If the slice goes beyond the right edge: the output slice will only cover
    the first two bins of the output array, and up to the end of the input array.
    >>> _safe_array_slice_indices(input_size=6, input_center_idx=5, nbins=3)
    ([4, 6], [0, 2])

    """

    minbin = input_center_idx - nbins // 2
    maxbin = minbin + nbins

    if minbin < 0:
        output_slice = [-minbin, min(nbins, input_size - minbin)]
        input_slice = [0, min(input_size, minbin + nbins)]
    elif maxbin > input_size:
        output_slice = [0, nbins - (maxbin - input_size)]
        input_slice = [minbin, input_size]
    else:
        output_slice = [0, nbins]
        input_slice = [minbin, maxbin]

    return input_slice, output_slice


@njit()
def _extract_pds_slice_around_freq_core(freqs, powers, f0, nbins):
    """Compiled core of :func:`extract_pds_slice_around_freq`. Only takes float64."""
    chunk = np.zeros(nbins) + np.nan
    start_f_idx = np.searchsorted(freqs, f0)

    input_slice, output_slice = _safe_array_slice_indices(powers.size, start_f_idx, nbins)
    chunk[output_slice[0] : output_slice[1]] = powers[input_slice[0] : input_slice[1]]
    return chunk


def extract_pds_slice_around_freq(freqs, powers, f0, nbins=100):
    """Extract a slice of PDS around a given frequency.

    This function extracts a slice of the power spectrum around a given frequency.
    The slice has a length of ``nbins``. If the slice goes beyond the edges of the
    power spectrum, the missing values are filled with NaNs.

    Parameters
    ----------
    freqs : np.array
        Array of frequencies, the same for all powers
    powers : np.array
        Array of powers
    f0 : float
        Central frequency

    Other parameters
    ----------------
    nbins : int, default 100
        Number of bins to extract

    Examples
    --------
    >>> freqs = np.arange(1, 100) * 0.1
    >>> powers = 10 / freqs
    >>> f0 = 0.3
    >>> p = extract_pds_slice_around_freq(freqs, powers, f0)
    >>> assert np.isnan(p[0])
    >>> assert not np.any(np.isnan(p[48:]))
    """
    # The compiled core only accepts double precision, so convert the inputs first.
    return _extract_pds_slice_around_freq_core(
        np.asarray(freqs, dtype=np.float64),
        np.asarray(powers, dtype=np.float64),
        float(f0),
        nbins,
    )


@njit()
def _shift_and_average_core(input_array_list, weight_list, center_indices, nbins):
    """Core function to shift_and_add, JIT-compiled for your convenience.

    Parameters
    ----------
    input_array_list : list of np.array
        List of input arrays
    weight_list : list of float
        List of weights for each input array
    center_indices : list of int
        Central indices of the slice of each input array to be summed
    nbins : int
        Number of bins to extract around the central index of each input array

    Returns
    -------
    output_array : np.array
        Average of the input arrays, weighted by the weights
    sum_of_weights : np.array
        Sum of the weights at each output bin
    """
    input_size = input_array_list[0].size
    output_array = np.zeros(nbins)
    sum_of_weights = np.zeros(nbins)
    for idx, array, weight in zip(center_indices, input_array_list, weight_list):
        input_slice, output_slice = _safe_array_slice_indices(input_size, idx, nbins)

        for i in range(input_slice[1] - input_slice[0]):
            output_array[output_slice[0] + i] += array[input_slice[0] + i] * weight

            sum_of_weights[output_slice[0] + i] += weight

    output_array = output_array / sum_of_weights

    return output_array, sum_of_weights


def shift_and_add(freqs, power_list, f0_list, nbins=100, rebin=None, df=None, M=None):
    """Add a list of power spectra, centered on different frequencies.

    This is the basic operation for the shift-and-add operation used to track
    kHz QPOs in X-ray binaries (e.g. Méndez et al. 1998, ApJ, 494, 65).

    Parameters
    ----------
    freqs : np.array
        Array of frequencies, the same for all powers. Must be sorted and on a uniform
        grid.
    power_list : list of np.array
        List of power spectra, or of (complex) cross spectra. Each spectrum must have the
        same length as the frequency array.
    f0_list : list of float
        List of central frequencies

    Other parameters
    ----------------
    nbins : int, default 100
        Number of bins to extract
    rebin : int, default None
        Rebin the final spectrum by this factor. At the moment, the rebinning
        is linear.
    df : float, default None
        Frequency resolution of the power spectra. If not given, it is calculated
        from the input frequencies.
    M : int or list of int, default None
        Number of segments used to calculate each power spectrum. If a list is
        given, it must have the same length as the power list.

    Returns
    -------
    f : np.array
        Array of output frequencies
    p : np.array
        Array of output powers
    n : np.array
        Number of contributing power spectra at each frequency

    Notes
    -----
    Each power spectrum contributes only the bins of the ``nbins`` window that
    fall inside its frequency range. Near the edges of the window, and especially
    when ``nbins`` is large compared to the spectra, an output bin can be covered
    by only some of the spectra, or by none:

    * a bin covered by only some spectra is the (``M``-weighted) average of those
      spectra alone, and ``n`` is lower there (the sum of ``M`` of the
      contributing spectra, if ``M`` is given);
    * a bin covered by no spectrum has power ``NaN`` and ``n`` equal to 0.

    With ``rebin``, a rebinned bin that includes any ``NaN`` bin is also ``NaN``.

    Examples
    --------
    >>> power_list = [[2, 5, 2, 2, 2], [1, 1, 5, 1, 1], [3, 3, 3, 5, 3]]
    >>> freqs = np.arange(5) * 0.1
    >>> f0_list = [0.1, 0.2, 0.3, 0.4]
    >>> f, p, n = shift_and_add(freqs, power_list, f0_list, nbins=5)
    >>> assert np.array_equal(n, [2, 3, 3, 3, 2])
    >>> assert np.array_equal(p, [2. , 2. , 5. , 2. , 1.5])
    >>> assert np.allclose(f, [0.05, 0.15, 0.25, 0.35, 0.45])

    With a window wider than the spectra, the outermost bins get no contribution:

    >>> f, p, n = shift_and_add(freqs, power_list, [0.1, 0.2, 0.3], nbins=9)
    >>> assert np.array_equal(n, [0, 1, 2, 3, 3, 3, 2, 1, 0])
    >>> assert np.isnan(p[0]) and np.isnan(p[-1])
    >>> assert np.array_equal(p[1:-1], [3, 2, 2, 5, 2, 1.5, 2])
    """

    # Check if the input list of power contains numpy arrays
    if not hasattr(power_list[0], "size"):
        power_list = np.asarray(power_list)
    # input_size = np.size(power_list[0])
    freqs = np.asarray(freqs)

    # mid_idx = np.searchsorted(freqs, np.mean(f0_list))
    if M is None:
        M = 1
    if not isinstance(M, Iterable):
        M = np.ones(len(power_list)) * M

    center_f_indices = np.searchsorted(freqs, f0_list)

    if np.iscomplexobj(power_list):
        # The compiled core only accepts real numbers
        power_list = np.asarray(power_list)
        real, count = _shift_and_average_core(power_list.real, M, center_f_indices, nbins)
        imag, _ = _shift_and_average_core(power_list.imag, M, center_f_indices, nbins)
        final_powers = real + 1j * imag
    else:
        final_powers, count = _shift_and_average_core(power_list, M, center_f_indices, nbins)

    if df is None:
        df = freqs[1] - freqs[0]

    final_freqs = np.arange(-nbins // 2, nbins // 2 + 1)[:nbins] * df
    final_freqs = final_freqs - (final_freqs[0] + final_freqs[-1]) / 2 + np.mean(f0_list)

    if rebin is not None:
        _, new_count, _, _ = rebin_data(final_freqs, count, rebin * df, dx=df)
        final_freqs, weighted_powers, _, _ = rebin_data(
            final_freqs, final_powers * count, rebin * df, dx=df
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            final_powers = weighted_powers / new_count
        count = new_count

    return final_freqs, final_powers, count


def _smooth_along_frequency(power, smooth_bins):
    """Boxcar-average a (frequency, time) array along frequency, ignoring NaNs.

    Near the band edges, and next to NaNs, fewer bins enter the average, so its
    noise scatters more. The returned ``weight`` (the square root of the fraction
    of the boxcar that had data) makes up for this: multiplying deviations from
    the typical level by ``weight`` gives them the same noise scatter everywhere,
    so that noise peaks do not gather at the edges.

    Parameters
    ----------
    power : np.array
        Powers, with frequency along the first axis.
    smooth_bins : int or None
        Width of the boxcar, in bins. ``None`` or values below 2 do nothing.

    Returns
    -------
    smoothed : np.array
        The smoothed powers. A bin with no finite value in its window is NaN.
    weight : np.array
        The square root of the fraction of each window that had data.
    """
    if smooth_bins is None or int(smooth_bins) < 2:
        return power, np.ones_like(power)
    from scipy.ndimage import uniform_filter1d

    width = int(smooth_bins)

    def boxcar(array):
        smooth = uniform_filter1d(array, width, axis=0, mode="constant")
        if width % 2 == 0:
            # An even window is half a bin off center: average it with its mirror image
            mirror = uniform_filter1d(array, width, axis=0, mode="constant", origin=-1)
            smooth = 0.5 * (smooth + mirror)
        return smooth

    good = np.isfinite(power)
    total = boxcar(np.where(good, power, 0.0))
    fraction = boxcar(good.astype(float))
    # A threshold well below 1/width avoids rounding residuals of empty windows
    has_data = fraction > 0.25 / width
    with np.errstate(invalid="ignore", divide="ignore"):
        smoothed = np.where(has_data, total / fraction, np.nan)
    return smoothed, np.sqrt(np.where(has_data, fraction, 0.0))


def _parabolic_peak(power, idx):
    """Refine the peak index of each column of ``power`` to a fraction of a bin.

    A parabola is drawn through the peak bin and its two neighbours, and its
    vertex is returned. Positions that are not a local maximum, at the edges, or
    next to non-finite values are returned unchanged, so that the refinement never
    moves a position by more than half a bin.

    Parameters
    ----------
    power : np.array
        Powers, with frequency along the first axis.
    idx : np.array of int
        Index of the peak in each column.

    Returns
    -------
    refined : np.array of float
        The refined peak positions, in bins.
    """
    idx = np.asarray(idx)
    nbin = power.shape[0]
    cols = np.arange(power.shape[1])
    left = power[np.clip(idx - 1, 0, nbin - 1), cols]
    mid = power[idx, cols]
    right = power[np.clip(idx + 1, 0, nbin - 1), cols]
    curvature = left - 2 * mid + right
    ok = (idx > 0) & (idx < nbin - 1) & np.isfinite(left + mid + right)
    ok &= (mid >= left) & (mid >= right) & (curvature < 0)
    refined = idx.astype(float)
    refined[ok] += 0.5 * (left - right)[ok] / curvature[ok]
    return refined


def _standardize_over_time(power, center=None):
    """Remove the continuum from a (frequency, time) array of powers.

    At each frequency, ``center`` (by default the median over time) is
    subtracted, and the result is divided by its robust scatter over time
    (1.4826 times the median absolute deviation). Unlike a division by the
    continuum, this works for any normalization and for powers that scatter
    around zero, like the real part of a cross spectrum.

    Parameters
    ----------
    power : np.array
        Powers, with frequency along the first axis.

    Other Parameters
    ----------------
    center : np.array, optional
        Continuum model, with the shape of ``power`` or with one value per frequency.

    Returns
    -------
    standardized : np.array
        The powers in units of the noise scatter at each frequency.
    """
    with warnings.catch_warnings():
        # All-NaN frequencies are left as NaN
        warnings.simplefilter("ignore", category=RuntimeWarning)
        if center is None:
            center = np.nanmedian(power, axis=1, keepdims=True)
        elif np.ndim(center) == 1:
            center = np.asarray(center)[:, None]
        residual = power - center
        scatter = 1.4826 * np.nanmedian(np.abs(residual), axis=1, keepdims=True)
    scatter = np.where(np.isfinite(scatter) & (scatter > 0), scatter, 1.0)
    return residual / scatter


def _peak_scores(power):
    """Express each column of ``power`` in units of its own noise scatter.

    The median is subtracted and the result divided by the scatter, estimated
    from the median absolute deviation so that a narrow peak does not inflate it.
    NaNs get a score of 0 (no evidence either way).

    Parameters
    ----------
    power : np.array
        Powers, with frequency along the first axis.

    Returns
    -------
    score : np.array
        The scores, same shape as ``power``.
    """
    with warnings.catch_warnings():
        # All-NaN columns are expected (e.g. bad segments); they get score 0 below
        warnings.simplefilter("ignore", category=RuntimeWarning)
        median = np.nanmedian(power, axis=0)
        scatter = 1.4826 * np.nanmedian(np.abs(power - median), axis=0)
    scatter = np.where(np.isfinite(scatter) & (scatter > 0), scatter, 1.0)
    score = (power - median) / scatter
    return np.where(np.isfinite(score), score, 0.0)


def _drift_from_peaks(power, contiguous, n_iter=100):
    """Estimate how far a peak typically moves between consecutive columns.

    The per-column maxima are found, and their moves between columns that are
    contiguous in time are modelled as a mix of two populations: a Gaussian
    "core", from a feature (e.g. a QPO) that moves little, and a "background"
    of moves between unrelated noise peaks, which follows the triangular
    distribution of the difference of two random positions in the band. The
    two are separated by expectation-maximization (alternately giving each move
    a probability of belonging to the core, and refitting the core with these
    weights). Unlike a median-based scatter, this keeps working when most
    maxima are noise.

    Parameters
    ----------
    power : np.array
        Powers, with frequency along the first axis.
    contiguous : np.array of bool
        For each pair of consecutive columns, whether they are adjacent in time.

    Other Parameters
    ----------------
    n_iter : int, default 100
        Number of expectation-maximization iterations.

    Returns
    -------
    drift : float
        The standard deviation of the core, in bins; at least 1.
    """
    finite = np.isfinite(power)
    has_data = np.any(finite, axis=0)
    peaks = np.argmax(np.where(finite, power, -np.inf), axis=0)
    good = contiguous & has_data[1:] & has_data[:-1]
    moves = np.diff(peaks)[good].astype(float)
    if moves.size < 3:
        return 1.0
    nbin = power.shape[0]
    background = np.clip(nbin - np.abs(moves), 0.5, None) / nbin**2

    def likelihood_terms(mean, sigma, frac_bkg):
        core = np.exp(-0.5 * ((moves - mean) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
        return (1 - frac_bkg) * core, frac_bkg * background

    # With many noise peaks, the fit can get stuck in a wrong solution, with a very wide
    # core: start from several widths and keep the solution with the highest likelihood
    best_drift, best_likelihood = float(nbin), -np.inf
    for sigma in 2.0 ** np.arange(max(np.log2(nbin / 3), 1)):
        mean, frac_bkg = 0.0, 0.5
        for _ in range(n_iter):
            core, bkg = likelihood_terms(mean, sigma, frac_bkg)
            weight = core / (core + bkg)
            total = weight.sum()
            if total < 1e-3:
                break  # No core at all: moves are all noise
            mean = np.sum(weight * moves) / total
            sigma = max(np.sqrt(np.sum(weight * (moves - mean) ** 2) / total), 1.0)
            frac_bkg = np.clip(1 - total / moves.size, 1e-6, 1 - 1e-6)
        else:
            likelihood = np.sum(np.log(np.add(*likelihood_terms(mean, sigma, frac_bkg))))
            if likelihood > best_likelihood:
                best_drift, best_likelihood = sigma, likelihood
    return best_drift


def _track_gain(score, path, sigma, n_null=3, seed=0):
    """Compare the score collected by a track with that of tracks through scrambled data.

    Each column of ``score`` is rolled along frequency by a random offset, so that no
    continuous track exists, and the best track through it is found without jumps
    (with jumps it would just collect a strong feature, wherever the roll put it).
    The gain is the median score along ``path`` minus the average of the same quantity
    along these null tracks: in pure noise it is close to zero.

    Parameters
    ----------
    score : np.array
        Scores (no NaNs), with frequency along the first axis.
    path : np.array of int
        The frequency index of the track in each column.
    sigma : np.array
        Typical move, in bins, between each pair of consecutive columns.

    Other Parameters
    ----------------
    n_null : int
        Number of scrambled copies.
    seed : int
        Seed of the random offsets, so that the result is reproducible.

    Returns
    -------
    gain : float
        The excess median score of the track over the null tracks.
    null_scatter : float
        The standard deviation of the median score along the null tracks.
    """
    rng = np.random.default_rng(seed)
    nbin, ntime = score.shape
    cols = np.arange(ntime)
    null = []
    for _ in range(n_null):
        shift = rng.integers(0, nbin, ntime)
        rolled = score[(np.arange(nbin)[:, None] - shift) % nbin, cols]
        null.append(np.median(rolled[_best_track(rolled, sigma, np.inf), cols]))
    return np.median(score[path, cols]) - np.mean(null), np.std(null)


@njit()
def _best_quadratic_move(total, curvature, best_from):
    """For each bin ``j``, find the ``k`` maximizing ``total[k] - curvature * (k - j)**2``.

    Seen as a function of ``j``, each ``k`` is a parabola with the same width. Only the
    parabolas on the upper envelope can win, and they are found in a single pass
    (Felzenszwalb & Huttenlocher 2012, Theory of Computing 8, 415), so that the time
    does not depend on ``curvature``. The result is written to ``best_from``.
    """
    nbin = total.size
    peak = np.zeros(nbin, dtype=np.int64)  # centers of the parabolas on the envelope
    start = np.empty(nbin)  # position from which each of them is the highest
    last = 0
    start[0] = -np.inf
    for k in range(1, nbin):
        while True:
            p = peak[last]
            cross = 0.5 * (k + p) + (total[p] - total[k]) / (2 * curvature * (k - p))
            if cross > start[last]:
                break
            last -= 1
        last += 1
        peak[last] = k
        start[last] = cross
    i = 0
    for j in range(nbin):
        while i < last and start[i + 1] < j:
            i += 1
        best_from[j] = peak[i]


@njit()
def _best_track(score, sigma, jump_penalty):
    """Find the path through a (frequency, time) score image with the highest total.

    This is the Viterbi algorithm (dynamic programming). Moving by ``d`` bins
    between columns ``i - 1`` and ``i`` costs ``0.5 * (d / sigma[i - 1])**2``, or
    ``jump_penalty`` if this is cheaper.

    Parameters
    ----------
    score : np.array
        Scores, with frequency along the first axis.
    sigma : np.array
        Typical move, in bins, between each pair of consecutive columns.
    jump_penalty : float
        Cost of a jump, in the units of ``score``.

    Returns
    -------
    path : np.array of int
        The frequency index of the best path in each column.
    """
    nbin, ntime = score.shape
    back = np.zeros((nbin, ntime), dtype=np.int32)
    total = score[:, 0].copy()
    new_total = np.empty(nbin)
    best_from = np.empty(nbin, dtype=np.int64)
    for i in range(1, ntime):
        curvature = 0.5 / sigma[i - 1] ** 2
        _best_quadratic_move(total, curvature, best_from)
        jump_from = np.argmax(total)
        jump_value = total[jump_from] - jump_penalty
        for j in range(nbin):
            k = best_from[j]
            value = total[k] - curvature * (k - j) ** 2
            if value < jump_value:
                value = jump_value
                k = jump_from
            new_total[j] = value + score[j, i]
            back[j, i] = k
        total[:] = new_total
    path = np.empty(ntime, dtype=np.int64)
    path[-1] = np.argmax(total)
    for i in range(ntime - 1, 0, -1):
        path[i - 1] = back[path[i], i]
    return path


def avg_pds_from_iterable(
    flux_iterable,
    dt,
    norm="frac",
    use_common_mean=True,
    silent=False,
    return_subcs=False,
    ft_method="fft",
    n_bin=None,
):
    """
    Calculate the average periodogram from an iterable of light curves

    Parameters
    ----------
    flux_iterable : ``iterable`` of ``np.array``s or of tuples (``np.array``, ``np.array``)
        Iterable providing either equal-length series of count measurements,
        or of tuples (fluxes, errors). They must all be of the same length.
        If ``ft_method`` is ``"nufft"``, iterable providing instead arrays of
        event times, relative to the start of each segment.
    dt : float
        Time resolution of the light curves used to produce periodograms. If
        ``ft_method`` is ``"nufft"``, the events are not binned, and ``dt`` only
        sets the Nyquist frequency.

    Other Parameters
    ----------------
    ft_method : str, default "fft"
        How to Fourier-transform each segment. "fft" for the FFT of binned light
        curves; "nufft" for the non-uniform FFT of unbinned events, which
        requires the optional ``finufft`` package.
    n_bin : int, default None
        The number of Fourier frequencies (equivalently, of bins of width ``dt``)
        per segment. Required if ``ft_method`` is ``"nufft"``, where it fixes
        the segment length to ``n_bin * dt``. Ignored otherwise.
    norm : str, default "frac"
        The normalization of the periodogram. "abs" is absolute rms, "frac" is
        fractional rms, "leahy" is Leahy+83 normalization, and "none" is the
        unnormalized periodogram
    use_common_mean : bool, default True
        The mean of the light curve can be estimated in each interval, or on
        the full light curve. This gives different results (Alston+2013).
        Here we assume the mean is calculated on the full light curve, but
        the user can set ``use_common_mean`` to False to calculate it on a
        per-segment basis.
    silent : bool, default False
        Silence the progress bars
    return_subcs : bool, default False
        Return all sub spectra from each light curve chunk, and the number of
        photons in each chunk (``nphots_subcs`` in the metadata)

    Returns
    -------
    results : :class:`astropy.table.Table`
        Table containing the following columns:

        freq : ``np.array``
            The periodogram frequencies
        power : ``np.array``
            The normalized periodogram powers
        unnorm_power : ``np.array``
            The unnormalized periodogram powers

        And a number of other useful diagnostics in the metadata, including
        all attributes needed to allocate Powerspectrum objects, such as all
        the input arguments of this function (``dt``, ``segment_size``), and,
        e.g.

        n : int
            the number of bins in the light curves used in each segment
        m : int
            the number of averaged periodograms
        mean : float
            the mean flux
    """
    ft_iterable = _get_ft_iterable(flux_iterable, dt, ft_method=ft_method, n_bin=n_bin)

    results = _avg_pds_from_ft_iterable(
        ft_iterable,
        dt,
        norm=norm,
        use_common_mean=use_common_mean,
        silent=silent,
        return_subcs=return_subcs,
    )
    # Recorded so that later steps (e.g. the dead time correction) know whether
    # the events were binned
    if results is not None:
        results.meta["ft_method"] = ft_method
    return results


def _get_ft_iterable(segment_iterable, dt, ft_method="fft", n_bin=None):
    """Select the Fourier-transform approach for each segment, based on ``ft_method``.

    Parameters
    ----------
    segment_iterable : `iterable`
        Iterable providing the segments:
        if ``ft_method = "fft"`` then binned light curves (or tuples of fluxes and errors),
        if ``ft_method = "nufft"`` then arrays of event times relative to the start of each segment
    dt : float
        Time resolution of the light curves.
        For unbinned events, this only sets the Nyquist frequency.

    Other Parameters
    ----------------
    ft_method : str, default "fft"
        One of ``FT_METHODS``
    n_bin : int, default None
        The number of Fourier frequencies per segment. Required if
        ``ft_method`` is ``"nufft"``. Ignored otherwise.

    Returns
    -------
    ft_iterable : `iterable` of tuples ``(ft, n_ph, n_bin, variance)``, or None
        See `_ft_iterable_from_fluxes` and `_ft_iterable_from_events`

    Raises
    ------
    ValueError
        If ``ft_method`` is unknown, or if ``n_bin`` is missing for the NUFFT
    ImportError
        If ``ft_method`` is ``"nufft"`` and ``finufft`` is not installed
    """
    if ft_method not in FT_METHODS:
        raise ValueError(f"Unknown ft_method: {ft_method}. Use one of {FT_METHODS}")

    if ft_method == "nufft":
        if not HAS_FINUFFT:
            raise ImportError(
                "ft_method='nufft' requires finufft. Install finufft first (see "
                "https://docs.stingray.science/en/latest/ft_method.html)"
            )
        if n_bin is None:
            raise ValueError(
                "ft_method='nufft' requires n_bin, the number of bins per segment, to be specified"
            )
        return _ft_iterable_from_events(segment_iterable, n_bin, n_bin * dt)

    return _ft_iterable_from_fluxes(segment_iterable)


def _ft_iterable_from_fluxes(flux_iterable):
    """Fourier-transform an iterable of binned light curve segments (with FFT).

    Parameters
    ----------
    flux_iterable : `iterable` of `np.array`s or of tuples (`np.array`, `np.array`)
        Iterable providing either equal-length series of count measurements,
        or of tuples (fluxes, errors). They must all be of the same length.

    Yields
    ------
    ft_segment : tuple ``(ft, n_ph, n_bin, variance)``, or None
        ft : complex `np.array`
            The Fourier amplitudes of the segment, in the order given by ``fft``
        n_ph : float
            The sum of the fluxes in the segment
        n_bin : int
            The number of bins in the segment
        variance : float or None
            The mean of the squared error bars, if errors are given

        ``None`` is yielded for missing or empty segments, so that iterables
        from two channels stay aligned when zipped together.
    """
    for flux in flux_iterable:
        if flux is None or np.all(flux == 0):
            yield None
            continue

        # If the iterable returns the uncertainty, use it to calculate the
        # variance.
        variance = None
        if isinstance(flux, tuple):
            flux, err = flux
            variance = np.mean(err**2)

        yield fft(flux), flux.sum(), flux.size, variance


def _ft_iterable_from_events(events_iterable, n_bin, segment_size, eps=1e-9):
    """Fourier-transform an iterable of unbinned event segments (with NUFFT).

    Parameters
    ----------
    events_iterable : `iterable` of `np.array`s
        Iterable providing arrays of event times, relative to the start of
        each segment
    n_bin : int
        The number of Fourier frequencies to calculate
    segment_size : float
        The length of each segment (:math:`T` above)

    Other Parameters
    ----------------
    eps : float, default 1e-9
        Requested relative precision of the NUFFT. The error on each Fourier
        amplitude is of order ``eps`` times the number of events, and it should
        be much smaller than the Poisson noise amplitude, the square root of the
        number of events.

    Yields
    ------
    ft_segment : tuple ``(ft, n_ph, n_bin, variance)``, or None
        ft : complex `np.array`
            The Fourier amplitudes of the segment, in the order given by ``fft``
        n_ph : float
            The number of events in the segment
        n_bin : int
            The number of Fourier frequencies
        variance : None
            Events have no error bars

        ``None`` is yielded for missing or empty segments, so that iterables
        from two channels stay aligned when zipped together.
    """
    for times in events_iterable:
        if times is None or len(times) == 0:
            yield None
            continue

        times = np.asarray(times, dtype=float)

        # nufft expects phase in radians
        ft = nufft(
            2 * np.pi * times / segment_size,
            np.ones(times.size, dtype=complex),
            n_bin,
            eps=eps,
        )

        yield ft, float(times.size), n_bin, None


def _avg_pds_from_ft_iterable(
    ft_iterable, dt, norm="frac", use_common_mean=True, silent=False, return_subcs=False
):
    """Calculate the average periodogram from an iterable of Fourier amplitudes.

    This is the core of `avg_pds_from_iterable`. It does not depend on how the
    Fourier amplitudes were calculated (e.g. FFT of a binned light curve, or
    NUFFT of unbinned events), as long as they all sample the same frequencies,
    in the order given by ``fft``.

    Parameters
    ----------
    ft_iterable : `iterable` of tuples ``(ft, n_ph, n_bin, variance)``, or None
        See the output of `_ft_iterable_from_fluxes`. ``None`` entries are skipped.
    dt : float
        Time resolution of the light curves used to produce periodograms. For
        unbinned events, this only sets the Nyquist frequency.

    Other Parameters
    ----------------
    norm, use_common_mean, silent, return_subcs
        See `avg_pds_from_iterable`.

    Returns
    -------
    results : :class:`astropy.table.Table`
        See `avg_pds_from_iterable`.
    """
    from astropy.table import Table

    local_show_progress = show_progress
    if silent:

        def local_show_progress(a):
            return a

    # Initialize stuff
    cross = unnorm_cross = None
    n_ave = 0

    sum_of_photons = 0
    common_variance = None
    if return_subcs:
        subcs = []
        unnorm_subcs = []
        nphots_subcs = []
        variance_subcs = []

    for ft_segment in local_show_progress(ft_iterable):
        if ft_segment is None:
            continue

        # n_ph will only be used by the Leahy normalization,
        # so only if the input light curve is in units of counts/bin
        ft, n_ph, n_bin, variance = ft_segment  # always unpacked in the same way
        unnorm_power = (ft * ft.conj()).real

        # To get the final mean and variance the end,
        # accumulate the sum of means and variances
        sum_of_photons += n_ph

        if variance is not None:
            common_variance = sum_if_not_none_or_initialize(common_variance, variance)

        # In the first loop, define the frequency and the freq. interval > 0
        if cross is None:
            fgt0 = positive_fft_bins(n_bin)
            freq = fftfreq(n_bin, dt)[fgt0]

        # No need for the negative frequencies
        unnorm_power = unnorm_power[fgt0]

        # If the user wants to normalize using the mean of the total
        # lightcurve, normalize it here
        cs_seg = copy.deepcopy(unnorm_power)
        if not use_common_mean:
            mean = n_ph / n_bin

            cs_seg = normalize_periodograms(
                unnorm_power,
                dt,
                n_bin,
                mean,
                n_ph=n_ph,
                norm=norm,
                variance=variance,
            )

        # Accumulate the total sum cross spectrum
        cross = sum_if_not_none_or_initialize(cross, cs_seg)
        unnorm_cross = sum_if_not_none_or_initialize(unnorm_cross, unnorm_power)

        if return_subcs:
            subcs.append(cs_seg)
            unnorm_subcs.append(unnorm_power)
            nphots_subcs.append(n_ph)
            variance_subcs.append(variance)

        n_ave += 1

    # If there were no good intervals, return None
    if cross is None:
        return None

    # Calculate the mean number of photons per chunk
    n_ph = sum_of_photons / n_ave
    # Calculate the mean number of photons per bin
    common_mean = n_ph / n_bin

    if common_variance is not None:
        # Note: the variances we summed were means, not sums.
        # Hence M, not M*n_bin
        common_variance /= n_ave

    # Transform a sum into the average
    unnorm_cross = unnorm_cross / n_ave
    cross = cross / n_ave

    # Final normalization (If not done already!)
    if use_common_mean:
        factor = normalize_periodograms(
            1, dt, n_bin, common_mean, n_ph=n_ph, norm=norm, variance=common_variance
        )
        cross = unnorm_cross * factor
        if return_subcs:
            for i in range(len(subcs)):
                subcs[i] *= factor

    results = Table()
    results["freq"] = freq
    results["power"] = cross
    results["unnorm_power"] = unnorm_cross
    results.meta.update(
        {
            "n": n_bin,
            "m": n_ave,
            "dt": dt,
            "norm": norm,
            "df": 1 / (dt * n_bin),
            "nphots": n_ph,
            "mean": common_mean,
            "variance": common_variance,
            "segment_size": dt * n_bin,
        }
    )
    if return_subcs:
        results.meta["subcs"] = subcs
        results.meta["unnorm_subcs"] = unnorm_subcs
        results.meta["nphots_subcs"] = np.array(nphots_subcs)
        if common_variance is not None:
            results.meta["variance_subcs"] = np.array(variance_subcs)

    return results


def avg_cs_from_iterables_quick(
    flux_iterable1, flux_iterable2, dt, norm="frac", ft_method="fft", n_bin=None
):
    """Like `avg_cs_from_iterables`, with default options that make it quick.

    Assumes that:

    * the flux iterables return counts/bin, no other units
    * the mean is calculated over the whole light curve, and normalization
      is done at the end
    * no auxiliary PDSs are returned
    * only positive frequencies are returned
    * the spectrum is complex, no real parts or absolutes
    * no progress bars

    Parameters
    ----------
    flux_iterable1 : ``iterable`` of ``np.array``s or of tuples (``np.array``, ``np.array``)
        Iterable providing either equal-length series of count measurements, or
        of tuples (fluxes, errors). They must all be of the same length.
        If ``ft_method`` is ``"nufft"``, iterable providing instead arrays of
        event times, relative to the start of each segment.
    flux_iterable2 : ``iterable`` of ``np.array``s or of tuples (``np.array``, ``np.array``)
        Same as ``flux_iterable1``, for the reference channel
    dt : float
        Time resolution of the light curves used to produce periodograms. If
        ``ft_method`` is ``"nufft"``, the events are not binned, and ``dt`` only
        sets the Nyquist frequency.

    Other Parameters
    ----------------
    norm : str, default "frac"
        The normalization of the periodogram. "abs" is absolute rms, "frac" is
        fractional rms, "leahy" is Leahy+83 normalization, and "none" is the
        unnormalized periodogram
    ft_method : str, default "fft"
        How to Fourier-transform each segment. "fft" for the FFT of binned light
        curves; "nufft" for the non-uniform FFT of unbinned events, which
        requires the optional ``finufft`` package.
    n_bin : int, default None
        The number of Fourier frequencies (equivalently, of bins of width ``dt``)
        per segment. Required if ``ft_method`` is ``"nufft"``, where it fixes
        the segment length to ``n_bin * dt``. Ignored otherwise.

    Returns
    -------
    results : :class:`astropy.table.Table`
        Table containing the following columns:

        freq : ``np.array``
            The periodogram frequencies
        power : ``np.array``
            The normalized periodogram powers
        unnorm_power : ``np.array``
            The unnormalized periodogram powers

        And a number of other useful diagnostics in the metadata, including
        all attributes needed to allocate Crossspectrum objects, such as all
        the input arguments of this function (``dt``, ``segment_size``), and,
        e.g.

        n : int
            the number of bins in the light curves used in each segment
        m : int
            the number of averaged periodograms
        mean : float
            the mean flux (geometrical average of the mean fluxes in the two
            channels)

    """
    ft_iterable1 = _get_ft_iterable(flux_iterable1, dt, ft_method=ft_method, n_bin=n_bin)
    ft_iterable2 = _get_ft_iterable(flux_iterable2, dt, ft_method=ft_method, n_bin=n_bin)

    results = _avg_cs_from_ft_iterables_quick(ft_iterable1, ft_iterable2, dt, norm=norm)
    if results is not None:
        results.meta["ft_method"] = ft_method
    return results


def _avg_cs_from_ft_iterables_quick(ft_iterable1, ft_iterable2, dt, norm="frac"):
    """Calculate the average cross spectrum from two iterables of Fourier amplitudes.

    This is the core of `avg_cs_from_iterables_quick`. It does not depend on
    how the Fourier amplitudes were calculated (e.g. FFT of binned light curves,
    or NUFFT of unbinned events), as long as they all sample the same
    frequencies, in the order given by ``fft``.

    Parameters
    ----------
    ft_iterable1 : `iterable` of tuples ``(ft, n_ph, n_bin, variance)``, or None
        See the output of `_ft_iterable_from_fluxes`. Pairs where either
        entry is ``None`` are skipped.
    ft_iterable2 : `iterable` of tuples ``(ft, n_ph, n_bin, variance)``, or None
        Same as ``ft_iterable1``, for the reference channel
    dt : float
        Time resolution of the light curves used to produce periodograms. For
        unbinned events, this only sets the Nyquist frequency.

    Other Parameters
    ----------------
    norm
        See `avg_cs_from_iterables_quick`.

    Returns
    -------
    results : :class:`astropy.table.Table`
        See `avg_cs_from_iterables_quick`.
    """
    from astropy.table import Table

    # Initialize stuff
    unnorm_cross = None
    n_ave = 0

    sum_of_photons1 = sum_of_photons2 = 0

    for ft_segment1, ft_segment2 in zip(ft_iterable1, ft_iterable2):
        if ft_segment1 is None or ft_segment2 is None:
            continue

        # The Fourier amplitudes, and the sum of each light curve, to calculate
        # the mean
        ft1, n_ph1, n_bin, _ = ft_segment1
        ft2, n_ph2, _, _ = ft_segment2

        # At the first loop, we define the frequency array and the range of
        # positive frequency bins (after the first loop, cross will not be
        # None anymore)
        if unnorm_cross is None:
            freq = fftfreq(n_bin, dt)
            fgt0 = positive_fft_bins(n_bin)

        # Calculate the unnormalized cross spectrum
        unnorm_power = ft1.conj() * ft2

        # Accumulate the sum to calculate the total mean of the lc
        sum_of_photons1 += n_ph1
        sum_of_photons2 += n_ph2

        # Take only positive frequencies
        unnorm_power = unnorm_power[fgt0]

        # Initialize or accumulate final averaged spectrum
        unnorm_cross = sum_if_not_none_or_initialize(unnorm_cross, unnorm_power)

        n_ave += 1

    # If no valid intervals were found, return only `None`s
    if unnorm_cross is None:
        return None

    # Calculate the mean number of photons per chunk
    n_ph1 = sum_of_photons1 / n_ave
    n_ph2 = sum_of_photons2 / n_ave
    n_ph = np.sqrt(np.abs(n_ph1 * n_ph2))
    # Calculate the mean number of photons per bin
    common_mean1 = n_ph1 / n_bin
    common_mean2 = n_ph2 / n_bin
    common_mean = n_ph / n_bin

    # Transform the sums into averages
    unnorm_cross /= n_ave

    # Finally, normalize the cross spectrum (only if not already done on an
    # interval-to-interval basis)
    cross = normalize_periodograms(
        unnorm_cross,
        dt,
        n_bin,
        common_mean,
        n_ph=n_ph,
        norm=norm,
        variance=None,
        power_type="all",
    )

    # No negative frequencies
    freq = freq[fgt0]

    results = Table()
    results["freq"] = freq
    results["power"] = cross
    results["unnorm_power"] = unnorm_cross
    results.meta.update(
        {
            "n": n_bin,
            "m": n_ave,
            "dt": dt,
            "norm": norm,
            "df": 1 / (dt * n_bin),
            "nphots": n_ph,
            "nphots1": n_ph1,
            "nphots2": n_ph2,
            "variance": None,
            "mean": common_mean,
            "mean1": common_mean1,
            "mean2": common_mean2,
            "power_type": "all",
            "fullspec": False,
            "segment_size": dt * n_bin,
        }
    )

    return results


def avg_cs_from_iterables(
    flux_iterable1,
    flux_iterable2,
    dt,
    norm="frac",
    use_common_mean=True,
    silent=False,
    fullspec=False,
    power_type="all",
    return_auxil=False,
    return_subcs=False,
    ft_method="fft",
    n_bin=None,
):
    """Calculate the average cross spectrum from an iterable of light curves

    Parameters
    ----------
    flux_iterable1 : ``iterable`` of ``np.array``s or of tuples (``np.array``, ``np.array``)
        Iterable providing either equal-length series of count measurements, or
        of tuples (fluxes, errors). They must all be of the same length.
        If ``ft_method`` is ``"nufft"``, iterable providing instead arrays of
        event times, relative to the start of each segment.
    flux_iterable2 : ``iterable`` of ``np.array``s or of tuples (``np.array``, ``np.array``)
        Same as ``flux_iterable1``, for the reference channel
    dt : float
        Time resolution of the light curves used to produce periodograms. If
        ``ft_method`` is ``"nufft"``, the events are not binned, and ``dt`` only
        sets the Nyquist frequency.

    Other Parameters
    ----------------
    ft_method : str, default "fft"
        How to Fourier-transform each segment. "fft" for the FFT of binned light
        curves; "nufft" for the non-uniform FFT of unbinned events, which
        requires the optional ``finufft`` package.
    n_bin : int, default None
        The number of Fourier frequencies (equivalently, of bins of width ``dt``)
        per segment. Required if ``ft_method`` is ``"nufft"``, where it fixes
        the segment length to ``n_bin * dt``. Ignored otherwise.
    norm : str, default "frac"
        The normalization of the periodogram. "abs" is absolute rms, "frac" is
        fractional rms, "leahy" is Leahy+83 normalization, and "none" is the
        unnormalized periodogram
    use_common_mean : bool, default True
        The mean of the light curve can be estimated in each interval, or on
        the full light curve. This gives different results (Alston+2013).
        Here we assume the mean is calculated on the full light curve, but
        the user can set ``use_common_mean`` to False to calculate it on a
        per-segment basis.
    fullspec : bool, default False
        Return the full periodogram, including negative frequencies
    silent : bool, default False
        Silence the progress bars
    power_type : str, default 'all'
        If 'all', give complex powers. If 'abs', the absolute value; if 'real',
        the real part
    return_auxil : bool, default False
        Return the auxiliary unnormalized PDSs from the two separate channels
    return_subcs : bool, default False
        Return all sub spectra from each light curve chunk, and the number of
        photons in each chunk (``nphots_subcs`` in the metadata)

    Returns
    -------
    results : :class:`astropy.table.Table`
        Table containing the following columns:

        freq : ``np.array``
            The frequencies.
        power : ``np.array``
            The normalized cross spectral powers.
        unnorm_power : ``np.array``
            The unnormalized cross spectral power.
        unnorm_pds1 : ``np.array``
            The unnormalized auxiliary PDS from channel 1. Only returned if
            ``return_auxil`` is ``True``.
        unnorm_pds2 : ``np.array``
            The unnormalized auxiliary PDS from channel 2. Only returned if
            ``return_auxil`` is ``True``.

        And a number of other useful diagnostics in the metadata, including
        all attributes needed to allocate Crossspectrum objects, such as all
        the input arguments of this function (``dt``, ``segment_size``), and,
        e.g.

        n : int
            The number of bins in the light curves used in each segment.
        m : int
            The number of averaged periodograms.
        mean : float
            The mean flux (geometrical average of the mean fluxes in the two
            channels).
    """
    ft_iterable1 = _get_ft_iterable(flux_iterable1, dt, ft_method=ft_method, n_bin=n_bin)
    ft_iterable2 = _get_ft_iterable(flux_iterable2, dt, ft_method=ft_method, n_bin=n_bin)

    results = _avg_cs_from_ft_iterables(
        ft_iterable1,
        ft_iterable2,
        dt,
        norm=norm,
        use_common_mean=use_common_mean,
        silent=silent,
        fullspec=fullspec,
        power_type=power_type,
        return_auxil=return_auxil,
        return_subcs=return_subcs,
    )
    if results is not None:
        results.meta["ft_method"] = ft_method
    return results


def _avg_cs_from_ft_iterables(
    ft_iterable1,
    ft_iterable2,
    dt,
    norm="frac",
    use_common_mean=True,
    silent=False,
    fullspec=False,
    power_type="all",
    return_auxil=False,
    return_subcs=False,
):
    """Calculate the average cross spectrum from two iterables of Fourier amplitudes.

    This is the core of `avg_cs_from_iterables`. It does not depend on how the
    Fourier amplitudes were calculated (e.g. FFT of binned light curves, or
    NUFFT of unbinned events), as long as they all sample the same frequencies,
    in the order given by ``fft``.

    Parameters
    ----------
    ft_iterable1 : `iterable` of tuples ``(ft, n_ph, n_bin, variance)``, or None
        See the output of `_ft_iterable_from_fluxes`. Pairs where either
        entry is ``None`` are skipped.
    ft_iterable2 : `iterable` of tuples ``(ft, n_ph, n_bin, variance)``, or None
        Same as ``ft_iterable1``, for the reference channel
    dt : float
        Time resolution of the light curves used to produce periodograms. For
        unbinned events, this only sets the Nyquist frequency.

    Other Parameters
    ----------------
    norm, use_common_mean, silent, fullspec, power_type, return_auxil, return_subcs
        See `avg_cs_from_iterables`.

    Returns
    -------
    results : :class:`astropy.table.Table`
        See `avg_cs_from_iterables`.
    """
    from astropy.table import Table

    local_show_progress = show_progress
    if silent:

        def local_show_progress(a):
            return a

    # Initialize stuff
    cross = unnorm_cross = unnorm_pds1 = unnorm_pds2 = pds1 = pds2 = None
    n_ave = 0

    sum_of_photons1 = sum_of_photons2 = 0
    common_variance1 = common_variance2 = common_variance = None

    if return_subcs:
        subcs = []
        unnorm_subcs = []
        nphots_subcs = []

    for ft_segment1, ft_segment2 in local_show_progress(zip(ft_iterable1, ft_iterable2)):
        if ft_segment1 is None or ft_segment2 is None:
            continue

        # The Fourier amplitudes, the sum of each light curve chunk (to
        # calculate the mean), and the variances, if the flux iterables
        # returned the uncertainties
        ft1, n_ph1, n_bin, variance1 = ft_segment1
        ft2, n_ph2, _, variance2 = ft_segment2
        # The mean flux can be negative, e.g. if the background was subtracted
        n_ph = np.sqrt(np.abs(n_ph1 * n_ph2))

        # If only one flux iterable defines the variance, the other channel is Poisson,
        # and its variance per bin is the mean number of counts per bin.
        if variance1 is not None or variance2 is not None:
            if variance1 is None:
                variance1 = n_ph1 / n_bin
            if variance2 is None:
                variance2 = n_ph2 / n_bin
            common_variance1 = sum_if_not_none_or_initialize(common_variance1, variance1)
            common_variance2 = sum_if_not_none_or_initialize(common_variance2, variance2)

        # At the first loop, we define the frequency array and the range of
        # positive frequency bins (after the first loop, cross will not be
        # None anymore)
        if cross is None:
            freq = fftfreq(n_bin, dt)
            fgt0 = positive_fft_bins(n_bin)

        # Calculate the unnormalized cross spectrum
        unnorm_power = ft1.conj() * ft2
        unnorm_pd1 = unnorm_pd2 = 0

        # If requested, calculate the auxiliary PDSs
        if return_auxil:
            unnorm_pd1 = (ft1 * ft1.conj()).real
            unnorm_pd2 = (ft2 * ft2.conj()).real

        # Accumulate the sum to calculate the total mean of the lc
        sum_of_photons1 += n_ph1
        sum_of_photons2 += n_ph2

        # Take only positive frequencies unless the user wants the full
        # spectrum
        if not fullspec:
            unnorm_power = unnorm_power[fgt0]
            if return_auxil:
                unnorm_pd1 = unnorm_pd1[fgt0]
                unnorm_pd2 = unnorm_pd2[fgt0]

        cs_seg = copy.deepcopy(unnorm_power)
        p1_seg = unnorm_pd1
        p2_seg = unnorm_pd2

        # If normalization has to be done interval by interval, do it here.
        if not use_common_mean:
            mean1 = n_ph1 / n_bin
            mean2 = n_ph2 / n_bin
            mean = n_ph / n_bin
            variance = None

            if variance1 is not None:
                variance = np.sqrt(variance1 * variance2)

            cs_seg = normalize_periodograms(
                unnorm_power,
                dt,
                n_bin,
                mean,
                n_ph=n_ph,
                norm=norm,
                power_type=power_type,
                variance=variance,
            )
            if return_auxil:
                p1_seg = normalize_periodograms(
                    unnorm_pd1,
                    dt,
                    n_bin,
                    mean1,
                    n_ph=n_ph1,
                    norm=norm,
                    power_type=power_type,
                    variance=variance1,
                )
                p2_seg = normalize_periodograms(
                    unnorm_pd2,
                    dt,
                    n_bin,
                    mean2,
                    n_ph=n_ph2,
                    norm=norm,
                    power_type=power_type,
                    variance=variance2,
                )

        if return_subcs:
            subcs.append(cs_seg)
            unnorm_subcs.append(unnorm_power)
            nphots_subcs.append(n_ph)

        # Initialize or accumulate final averaged spectra
        cross = sum_if_not_none_or_initialize(cross, cs_seg)
        unnorm_cross = sum_if_not_none_or_initialize(unnorm_cross, unnorm_power)

        if return_auxil:
            unnorm_pds1 = sum_if_not_none_or_initialize(unnorm_pds1, unnorm_pd1)
            unnorm_pds2 = sum_if_not_none_or_initialize(unnorm_pds2, unnorm_pd2)
            pds1 = sum_if_not_none_or_initialize(pds1, p1_seg)
            pds2 = sum_if_not_none_or_initialize(pds2, p2_seg)

        n_ave += 1

    # If no valid intervals were found, return only `None`s
    if cross is None:
        return None

    # Calculate the mean number of photons per chunk
    n_ph1 = sum_of_photons1 / n_ave
    n_ph2 = sum_of_photons2 / n_ave
    n_ph = np.sqrt(np.abs(n_ph1 * n_ph2))

    # Calculate the common mean number of photons per bin
    common_mean1 = n_ph1 / n_bin
    common_mean2 = n_ph2 / n_bin
    common_mean = n_ph / n_bin

    if common_variance1 is not None:
        # Note: the variances we summed were means, not sums. Hence M, not M*N
        common_variance1 /= n_ave
        common_variance2 /= n_ave
        common_variance = np.sqrt(common_variance1 * common_variance2)

    # Transform the sums into averages
    cross /= n_ave
    unnorm_cross /= n_ave
    if return_auxil:
        unnorm_pds1 /= n_ave
        unnorm_pds2 /= n_ave
        if not use_common_mean:
            pds1 /= n_ave
            pds2 /= n_ave

    # Finally, normalize the cross spectrum (only if not already done on an
    # interval-to-interval basis)
    if use_common_mean:
        cross = normalize_periodograms(
            unnorm_cross,
            dt,
            n_bin,
            common_mean,
            n_ph=n_ph,
            norm=norm,
            variance=common_variance,
            power_type=power_type,
        )

        if return_subcs:
            for i in range(len(subcs)):
                subcs[i] = normalize_periodograms(
                    unnorm_subcs[i],
                    dt,
                    n_bin,
                    common_mean,
                    n_ph=n_ph,
                    norm=norm,
                    variance=common_variance,
                    power_type=power_type,
                )

        if return_auxil:
            pds1 = normalize_periodograms(
                unnorm_pds1,
                dt,
                n_bin,
                common_mean1,
                n_ph=n_ph1,
                norm=norm,
                variance=common_variance1,
                power_type=power_type,
            )
            pds2 = normalize_periodograms(
                unnorm_pds2,
                dt,
                n_bin,
                common_mean2,
                n_ph=n_ph2,
                norm=norm,
                variance=common_variance2,
                power_type=power_type,
            )
    # If the user does not want negative frequencies, don't give them
    if not fullspec:
        freq = freq[fgt0]

    results = Table()
    results["freq"] = freq
    results["power"] = cross
    results["unnorm_power"] = unnorm_cross
    results.meta.update(
        {
            "n": n_bin,
            "m": n_ave,
            "dt": dt,
            "norm": norm,
            "df": 1 / (dt * n_bin),
            "segment_size": dt * n_bin,
            "nphots": n_ph,
            "nphots1": n_ph1,
            "nphots2": n_ph2,
            "countrate1": common_mean1 / dt,
            "countrate2": common_mean2 / dt,
            "mean": common_mean,
            "mean1": common_mean1,
            "mean2": common_mean2,
            "power_type": power_type,
            "fullspec": fullspec,
            "variance": common_variance,
            "variance1": common_variance1,
            "variance2": common_variance2,
        }
    )

    if return_auxil:
        results["pds1"] = pds1
        results["pds2"] = pds2
        results["unnorm_pds1"] = unnorm_pds1
        results["unnorm_pds2"] = unnorm_pds2

    if return_subcs:
        results.meta["subcs"] = np.array(subcs)
        results.meta["unnorm_subcs"] = np.array(unnorm_subcs)
        results.meta["nphots_subcs"] = np.array(nphots_subcs)

    return results


def _select_bins_inside_gti(times, gti, fluxes, errors=None):
    """
    Keep only the bins from the start of the first GTI to the end of the last one.

    Used when the full light curve is a single segment (``segment_size=None``),
    so that bins outside the GTIs do not count in the number of bins. The
    selection is between the start of the first GTI and the end of the last one,
    so the gaps between GTIs are kept: ``GtiCorrPowerspectrum`` fills them on
    purpose. The input arrays are not modified: new arrays are returned.

    Parameters
    ----------
    times : float ``np.array``
        Times of the bins (bin centers).
    gti : 2-d ``np.array``
        Good time intervals, ``[[gti00, gti01], [gti10, gti11], ...]``.
    fluxes : float ``np.array``
        Counts or fluxes in each bin.

    Other Parameters
    ----------------
    errors : float ``np.array``, default None
        Errors on the fluxes above.

    Returns
    -------
    times : float ``np.array``
        Times of the selected bins.
    fluxes : float ``np.array``
        Fluxes of the selected bins.
    errors : float ``np.array`` or None
        Errors of the selected bins, or None if ``errors`` was None.

    Raises
    ------
    ValueError
        If no bin is inside the GTIs.
    """
    inside = (times > gti[0, 0]) & (times < gti[-1, 1])
    if not np.any(inside):
        raise ValueError("No bins of the light curve are inside the GTIs.")
    if errors is not None:
        errors = errors[inside]
    return times[inside], fluxes[inside], errors


def avg_pds_from_timeseries(
    times,
    gti,
    segment_size,
    dt,
    norm="frac",
    use_common_mean=True,
    silent=False,
    fluxes=None,
    errors=None,
    return_subcs=False,
    ft_method="fft",
):
    """
    Calculate the average periodogram from a list of event times or a light curve.

    If the input is a light curve, the time array needs to be uniformly sampled
    inside GTIs (it can have gaps outside), and the fluxes need to be passed
    through the ``fluxes`` array.
    Otherwise, times are interpreted as photon arrival times.

    Parameters
    ----------
    times : float ``np.array``
        Array of times.
    gti : [[gti00, gti01], [gti10, gti11], ...]
        Good time intervals.
    segment_size : float
        Length of segments. If ``None``, all the data between the start of the first GTI
        and the end of the last one are used.
    dt : float
        Time resolution of the light curves used to produce periodograms.
        If ``ft_method="nufft"``, the events are not binned,
        and ``dt`` only sets the Nyquist frequency.

    Other Parameters
    ----------------
    norm : str, default "frac"
        The normalization of the periodogram. "abs" is absolute rms, "frac" is
        fractional rms, "leahy" is Leahy+83 normalization, and "none" is the
        unnormalized periodogram
    use_common_mean : bool, default True
        The mean of the light curve can be estimated in each interval, or on
        the full light curve. This gives different results (Alston+2013).
        Here we assume the mean is calculated on the full light curve, but
        the user can set ``use_common_mean`` to False to calculate it on a
        per-segment basis.
    silent : bool, default False
        Silence the progress bars
    fluxes : float ``np.array``, default None
        Array of counts per bin or fluxes
    errors : float ``np.array``, default None
        Array of errors on the fluxes above
    return_subcs : bool, default False
        Return all sub spectra from each light curve chunk
    ft_method : str, default "fft"
        How to Fourier-transform each segment. "fft" bins the events (or uses
        the light curve as it is) and uses the FFT; "nufft" uses the non-uniform
        FFT of the unbinned events, which requires the optional ``finufft``
        package. Only "fft" is available for light curves.

    Returns
    -------
    freq : ``np.array``
        The periodogram frequencies
    power : ``np.array``
        The normalized periodogram powers
    n_bin : int
        the number of bins in the light curves used in each segment
    n_ave : int or float
        the number of averaged periodograms
    mean : float
        the mean flux
    """
    if ft_method == "nufft" and fluxes is not None:
        raise ValueError("ft_method='nufft' is only available for event data")

    if gti is not None:
        gti = np.asarray(gti)
    if segment_size is not None:
        segment_size, n_bin = fix_segment_size_to_integer_samples(segment_size, dt)
    elif fluxes is not None:
        # this is the already binned case: only the bins inside the GTIs count
        if gti is not None:
            times, fluxes, errors = _select_bins_inside_gti(times, gti, fluxes, errors)
        n_bin = fluxes.size
    else:
        # segment_size is None, fluxes is None; times are read as event times
        # now the gti is used as the observation length,
        # dt is read as the 1 / Nyquist freq, i.e. the frequency sampling for output
        # n_bin is derived from the segment size / dt (rounded as appropriate)
        _, n_bin = fix_segment_size_to_integer_samples(gti.max() - gti.min(), dt)

    if ft_method == "nufft":
        if segment_size is None:
            # The NUFFT is periodic in segment_size = n_bin * dt, where n_bin set above;
            # this may be one bin shorter than the GTIs.
            # Keep only the events within the segment; events outside otherwise wrap around
            times = times[(gti[0, 0] <= times) & (times < gti[0, 0] + n_bin * dt)]
        segment_iterable = get_event_iterable_from_segments(times, gti, segment_size)
    else:
        segment_iterable = get_flux_iterable_from_segments(
            times, gti, segment_size, n_bin, dt=dt, fluxes=fluxes, errors=errors
        )

    cross = avg_pds_from_iterable(
        segment_iterable,
        dt,
        norm=norm,
        use_common_mean=use_common_mean,
        silent=silent,
        return_subcs=return_subcs,
        ft_method=ft_method,
        n_bin=n_bin,
    )
    if cross is not None:
        cross.meta["gti"] = gti
    return cross


def _bispectrum_frequency_grid(n_bin, dt, fullspec=False):
    """Frequency axis and (f1, f2) bin-index grid for a bispectrum.

    The bispectrum ``B(f1, f2)`` is sampled on the Fourier frequencies of an
    ``n_bin``-point FFT. Because the third frequency is ``f3 = f1 + f2``, the
    quantity is only defined where ``f1 + f2`` is still a resolved (``|f| <=``
    Nyquist) frequency. This helper returns the frequency array, the integer
    FFT bin indices of ``f1`` and ``f2`` on a 2D grid, the bin indices of
    ``f1 + f2``, and a boolean mask of the valid (resolved) region.

    Parameters
    ----------
    n_bin : int
        Number of bins in the FFT of each segment.
    dt : float
        Time resolution of the light curve.

    Other Parameters
    ----------------
    fullspec : bool, default False
        If ``False`` (the auto-bispectrum case), sample only positive
        frequencies. The auto-bispectrum is symmetric under ``f1 <-> f2``, so
        the Nyquist triangle ``f1, f2 >= 0, f1 + f2 <= f_Nyq`` is enough.
        If ``True`` (the cross-bispectrum case), sample **signed** frequencies:
        ``f1`` and ``f2`` each range over positive and negative frequencies,
        with the region ``|f1 + f2| <= f_Nyq``. The cross-bispectrum is not
        symmetric under ``f1 <-> f2`` when the input channels differ, so the
        larger domain is needed.

    Returns
    -------
    freq : ``np.array``
        The Fourier frequencies (length ``nf``). Positive only if
        ``fullspec=False``, signed and sorted if ``fullspec=True``.
    idx1, idx2 : ``np.array``
        ``(nf, nf)`` integer arrays with the FFT bin indices of ``f1`` and
        ``f2``.
    idx3_safe : ``np.array``
        ``(nf, nf)`` integer array with the FFT bin index of ``f1 + f2``.
    valid : ``np.array``
        ``(nf, nf)`` boolean mask, ``True`` where ``f1 + f2`` is resolved.
    """
    nyquist_bin = n_bin // 2

    if not fullspec:
        fgt0 = positive_fft_bins(n_bin)
        freq = fftfreq(n_bin, dt)[fgt0]
        # FFT bin indices of the positive frequencies (fgt0 starts at bin 1)
        kbins = np.arange(fgt0.start, fgt0.stop)

        idx1, idx2 = np.meshgrid(kbins, kbins, indexing="ij")
        idx3 = idx1 + idx2
        valid = idx3 <= nyquist_bin
        idx3_safe = np.where(valid, idx3, 0)
        return freq, idx1, idx2, idx3_safe, valid

    # Full (signed) grid for the cross-bispectrum. Signed non-zero integer
    # frequency indices, from -kmax to +kmax; the corresponding FFT bin of a
    # signed index k is ``k % n_bin`` (the FFT is periodic).
    kmax = (n_bin - 1) // 2
    kvals = np.concatenate([np.arange(-kmax, 0), np.arange(1, kmax + 1)])
    freq = kvals / (n_bin * dt)

    k1, k2 = np.meshgrid(kvals, kvals, indexing="ij")
    k3 = k1 + k2
    valid = (np.abs(k3) <= nyquist_bin) & (k3 != 0)

    idx1 = k1 % n_bin
    idx2 = k2 % n_bin
    idx3_safe = np.where(valid, k3 % n_bin, 0)
    return freq, idx1, idx2, idx3_safe, valid


#: Recognised bicoherence normalizations (see ``bicoherence_from_sums``).
BICOHERENCE_NORMS = ("kim_powers", "sigl_chamoun", "hagihira")


def bicoherence_from_sums(
    norm,
    abs_bispec_sum,
    denom1,
    denom2,
    sum_abs_triple,
    valid=None,
    n_seg=None,
    bias_subtract=False,
):
    r"""Compute a bicoherence from the accumulated bispectrum sums.

    Given, for each frequency pair :math:`(f_1, f_2)`, the summed triple
    product magnitude :math:`|\sum_i T_i|` (with
    :math:`T_i = X_i(f_1) X_i(f_2) X_i^{*}(f_1+f_2)`), the summed power terms
    :math:`\sum_i |X_i(f_1) X_i(f_2)|^2` and :math:`\sum_i |X_i(f_1+f_2)|^2`,
    and the summed per-segment magnitude :math:`\sum_i |T_i|`, return the
    bicoherence under one of several normalizations. All variants lie in
    ``[0, 1]`` by construction (Cauchy-Schwarz for ``"kim_powers"`` /
    ``"sigl_chamoun"``, the triangle inequality for ``"hagihira"``).

    Parameters
    ----------
    norm : str
        One of:

        ``"kim_powers"``
            Squared bicoherence of Kim & Powers (1979); the plasma-physics
            standard (Nagashima 2006) and the form used by Maccarone (2013):

            .. math::

                b^2 = \frac{\left|\sum_i T_i\right|^2}
                           {\sum_i |X_i(f_1) X_i(f_2)|^2 \;
                            \sum_i |X_i(f_1+f_2)|^2}

            Note this returns the **squared** bicoherence.

        ``"sigl_chamoun"``
            Sigl & Chamoun (1994); the (unsquared) square root of the
            Kim & Powers value:

            .. math::

                b = \frac{\left|\sum_i T_i\right|}
                         {\sqrt{\sum_i |X_i(f_1) X_i(f_2)|^2 \;
                                \sum_i |X_i(f_1+f_2)|^2}}

        ``"hagihira"``
            Hagihira (2001) / Hayashi (2007); normalizes by the summed
            magnitude of the per-segment triple products (the value the
            numerator would reach with perfect phase coupling):

            .. math::

                b = \frac{\left|\sum_i T_i\right|}{\sum_i |T_i|}

    abs_bispec_sum : ``np.array``
        :math:`|\sum_i T_i|`.
    denom1 : ``np.array``
        :math:`\sum_i |X_i(f_1) X_i(f_2)|^2`.
    denom2 : ``np.array``
        :math:`\sum_i |X_i(f_1+f_2)|^2`.
    sum_abs_triple : ``np.array``
        :math:`\sum_i |T_i|`.
    valid : ``np.array``, optional
        Boolean mask; entries where it is ``False`` are set to ``NaN``.
    n_seg : int, optional
        Number of averaged segments, ``M``. Required when ``bias_subtract`` is
        True.
    bias_subtract : bool, default False
        Subtract the statistical bias of the **squared** bicoherence. For
        uncoupled signals the expected squared bicoherence is not zero but
        :math:`\approx 1/M` with ``M = n_seg`` averaged segments (Fackrell 1996;
        Elgar & Guza 1988; Kim & Powers 1979). With this option the bias is
        removed in the squared domain, :math:`b^2 \rightarrow b^2 - 1/M`, and the
        result mapped back to the requested normalization. Only defined for
        ``"kim_powers"`` (the squared form) and ``"sigl_chamoun"`` (its
        signed root); a ``ValueError`` is raised for ``"hagihira"``.

    Returns
    -------
    bicoherence : ``np.array``
        The bicoherence.
    """
    norm = norm.lower()
    if norm not in BICOHERENCE_NORMS:
        raise ValueError(f"Unknown bicoherence norm '{norm}'. Choose one of {BICOHERENCE_NORMS}.")

    with np.errstate(invalid="ignore", divide="ignore"):
        if norm == "kim_powers":
            out = abs_bispec_sum**2 / (denom1 * denom2)
        elif norm == "sigl_chamoun":
            out = abs_bispec_sum / np.sqrt(denom1 * denom2)
        else:  # hagihira
            out = abs_bispec_sum / sum_abs_triple

    if bias_subtract:
        if n_seg is None or n_seg < 1:
            raise ValueError(
                "bias_subtract requires n_seg (the number of averaged segments, >= 1)."
            )
        # The squared bicoherence has an ~1/M noise floor for uncoupled signals
        # (M = n_seg). Subtract it in the squared domain, then map back to the
        # requested normalization.
        if norm == "kim_powers":
            out = out - 1.0 / n_seg
        elif norm == "sigl_chamoun":
            debiased_sq = out**2 - 1.0 / n_seg
            # Signed square root, so a below-floor (negative) estimate keeps its
            # sign instead of being folded back up to zero.
            out = np.sign(debiased_sq) * np.sqrt(np.abs(debiased_sq))
        else:  # hagihira
            raise ValueError(
                "bias_subtract (the 1/M bias) is defined for the squared Kim & Powers "
                "bicoherence ('kim_powers') and its root ('sigl_chamoun'), not 'hagihira'."
            )

    if valid is not None:
        out = np.where(valid, out, np.nan)
    return out


def avg_bispectrum_from_iterable(
    flux_iterable,
    dt,
    bicoherence_norm="kim_powers",
    poisson_subtract=False,
    bias_subtract=False,
    silent=False,
    return_subbs=False,
    save_diagonal=False,
):
    """Bispectrum, bicoherence and biphase from an iterable of segments.

    Implements the direct Fourier-decomposition estimator of the bispectrum
    (Maccarone 2013, MNRAS 435, 3547; see also Kim & Powers 1979). For ``K``
    segments with Fourier transforms ``X_i(f)``, the bispectrum is

    .. math::

        B(f_1, f_2) = \\frac{1}{K} \\sum_{i=0}^{K-1}
            X_i(f_1)\\, X_i(f_2)\\, X_i^{*}(f_1 + f_2)

    the squared bicoherence (Kim & Powers 1979 normalization) is

    .. math::

        b^2(f_1, f_2) =
            \\frac{\\left|\\sum_i X_i(f_1) X_i(f_2) X_i^{*}(f_1+f_2)\\right|^2}
                 {\\sum_i |X_i(f_1) X_i(f_2)|^2 \\; \\sum_i |X_i(f_1+f_2)|^2}

    and the biphase is the phase of the (complex) bispectrum, defined over the
    full :math:`2\\pi` interval.

    Parameters
    ----------
    flux_iterable : iterable of ``np.array``
        Iterable of equal-length flux (counts/bin) arrays, one per segment, as
        produced by `get_flux_iterable_from_segments`. Tuples of
        ``(flux, error)`` are accepted; the error is ignored.
    dt : float
        Time resolution of the light curves.

    Other Parameters
    ----------------
    poisson_subtract : bool, default False
        If True, subtract the Poisson-noise bias from each per-segment
        bispectrum before averaging, using the correction of Wirnitzer (1985)
        (see Nathan et al. 2022; Maccarone 2013),

        .. math::

            B_i(f_1, f_2) \\rightarrow X_i(f_1) X_i(f_2) X_i^{*}(f_1+f_2)
            - |X_i(f_1)|^2 - |X_i(f_2)|^2 - |X_i(f_1+f_2)|^2 + 2 N_i,

        where :math:`N_i` is the number of photons in the segment. Only
        appropriate for photon-counting (Poisson) light curves in counts.
    silent : bool, default False
        Silence the progress bar.
    return_subbs : bool, default False
        If True, also return the full per-segment 2D bispectra in the metadata
        (under ``subbs``). Uses a lot of memory (``m x nf x nf``).
    save_diagonal : bool, default False
        If True, return only the diagonal (``f1 = f2``) of each per-segment
        bispectrum (under ``subbs_diagonal``, shape ``m x nf``). This is all a
        jellyfish plot needs, at a fraction of the memory of ``return_subbs``.

    Returns
    -------
    results : `astropy.table.Table` or None
        A table with a ``freq`` column (the positive frequency axis) and, in
        its metadata, the 2D arrays ``bispec``, ``bicoherence``, ``biphase``,
        ``bispec_err`` and ``biphase_err`` (all ``nf x nf``, with the redundant
        region set to ``NaN``), plus diagnostics (``m``, ``n``, ``dt``, ``df``,
        ``nphots``, ``segment_size``). ``None`` if no usable segment was found.

    Notes
    -----
    The bicoherence only becomes meaningful once several segments are averaged.
    For a single segment (``m = 1``) it is identically 1 and the biphase error
    is 0, by construction.
    """
    from astropy.table import Table

    local_show_progress = show_progress
    if silent:

        def local_show_progress(a):
            return a

    idx1 = idx2 = idx3 = valid = freq = None
    n_bin = None
    bispec_sum = None  # complex: sum of X(f1) X(f2) X*(f1+f2)
    denom1_sum = None  # real: sum of |X(f1) X(f2)|^2
    denom2_sum = None  # real: sum of |X(f1+f2)|^2
    abs_triple_sum = None  # real: sum of |X(f1) X(f2) X*(f1+f2)| (Hagihira norm)
    # Accumulators for the standard error of the mean of the complex triple
    sum_sq_re = None
    sum_sq_im = None
    # Accumulators for circular statistics of the biphase (unit phasors)
    cos_sum = None
    sin_sum = None

    sum_of_photons = 0
    n_ave = 0
    subbs = [] if return_subbs else None
    subbs_diag = [] if save_diagonal else None

    for flux in local_show_progress(flux_iterable):
        if flux is None or np.all(flux == 0):
            continue
        if isinstance(flux, tuple):
            flux, _ = flux

        flux = np.asarray(flux)
        if n_bin is None:
            n_bin = flux.size
            freq, idx1, idx2, idx3, valid = _bispectrum_frequency_grid(n_bin, dt)

        ft = fft(flux)
        n_ph_seg = flux.sum()
        sum_of_photons += n_ph_seg

        x1 = ft[idx1]
        x2 = ft[idx2]
        x3 = ft[idx3]
        triple = x1 * x2 * np.conj(x3)
        denom1 = (x1 * x2).real ** 2 + (x1 * x2).imag ** 2
        denom2 = x3.real**2 + x3.imag**2

        if poisson_subtract:
            # Wirnitzer (1985) photon-noise bias: subtract the individual power
            # terms and add back twice the photon count. denom2 is |X(f1+f2)|^2.
            p1 = x1.real**2 + x1.imag**2
            p2 = x2.real**2 + x2.imag**2
            triple = triple - (p1 + p2 + denom2 - 2.0 * n_ph_seg)

        bispec_sum = sum_if_not_none_or_initialize(bispec_sum, triple)
        denom1_sum = sum_if_not_none_or_initialize(denom1_sum, denom1)
        denom2_sum = sum_if_not_none_or_initialize(denom2_sum, denom2)
        sum_sq_re = sum_if_not_none_or_initialize(sum_sq_re, triple.real**2)
        sum_sq_im = sum_if_not_none_or_initialize(sum_sq_im, triple.imag**2)

        magnitude = np.abs(triple)
        abs_triple_sum = sum_if_not_none_or_initialize(abs_triple_sum, magnitude)
        # Avoid division by zero for empty bins; those phasors contribute 0.
        with np.errstate(invalid="ignore", divide="ignore"):
            unit = np.where(magnitude > 0, triple / magnitude, 0.0 + 0.0j)
        cos_sum = sum_if_not_none_or_initialize(cos_sum, unit.real)
        sin_sum = sum_if_not_none_or_initialize(sin_sum, unit.imag)

        if return_subbs:
            subbs.append(triple)
        if save_diagonal:
            # .copy() is essential: a np.diag view would keep the whole 2D
            # ``triple`` alive, defeating the memory saving.
            subbs_diag.append(np.diag(triple).copy())

        n_ave += 1

    if bispec_sum is None:
        return None

    m = n_ave
    bispec = bispec_sum / m

    abs_bispec_sum = np.abs(bispec_sum)
    bicoherence = bicoherence_from_sums(
        bicoherence_norm,
        abs_bispec_sum,
        denom1_sum,
        denom2_sum,
        abs_triple_sum,
        valid=valid,
        n_seg=m,
        bias_subtract=bias_subtract,
    )

    biphase = np.angle(bispec)

    # Standard error of the mean of the (complex) triple product.
    if m > 1:
        var_re = sum_sq_re / m - bispec.real**2
        var_im = sum_sq_im / m - bispec.imag**2
        bispec_err = np.sqrt((var_re + var_im) / m)

        # Circular standard error of the biphase (Fisher 1993). rbar is the
        # mean resultant length of the per-segment biphase phasors.
        rbar = np.sqrt(cos_sum**2 + sin_sum**2) / m
        with np.errstate(invalid="ignore", divide="ignore"):
            circ_std = np.sqrt(-2.0 * np.log(rbar))
        biphase_err = circ_std / np.sqrt(m)
    else:
        bispec_err = np.zeros_like(biphase)
        biphase_err = np.zeros_like(biphase)

    # Mask out the redundant / unresolved region.
    for arr in (bispec, bispec_err, biphase, biphase_err):
        arr[~valid] = np.nan
    bicoherence = np.where(valid, bicoherence, np.nan)

    n_ph = sum_of_photons / m

    results = Table()
    results["freq"] = freq
    results.meta.update(
        {
            "freq": freq,
            "bispec": bispec,
            "bicoherence": bicoherence,
            "bicoherence_norm": bicoherence_norm,
            "poisson_subtract": poisson_subtract,
            "bias_subtract": bias_subtract,
            "biphase": biphase,
            "bispec_err": bispec_err,
            "biphase_err": biphase_err,
            "valid": valid,
            # Raw accumulated sums, kept so the bicoherence can be recomputed
            # under a different normalization without redoing the FFTs.
            "bicoh_abs_bispec_sum": abs_bispec_sum,
            "bicoh_denom1": denom1_sum,
            "bicoh_denom2": denom2_sum,
            "bicoh_sum_abs": abs_triple_sum,
            "n": n_bin,
            "m": m,
            "dt": dt,
            "df": 1 / (dt * n_bin),
            "nphots": n_ph,
            "segment_size": dt * n_bin,
        }
    )
    if return_subbs:
        results.meta["subbs"] = subbs
    if save_diagonal:
        results.meta["subbs_diagonal"] = subbs_diag
    return results


def avg_bispectrum_from_timeseries(
    times,
    gti,
    segment_size,
    dt,
    bicoherence_norm="kim_powers",
    poisson_subtract=False,
    bias_subtract=False,
    silent=False,
    fluxes=None,
    errors=None,
    return_subbs=False,
    save_diagonal=False,
):
    """Average bispectrum from event times or a light curve.

    Splits the input into segments of length ``segment_size`` and averages the
    Fourier-decomposition bispectrum over them. See
    `avg_bispectrum_from_iterable` for the estimator definition.

    Parameters
    ----------
    times : float ``np.array``
        Array of times (photon arrival times, or light-curve bin centers).
    gti : [[gti00, gti01], ...]
        Good time intervals.
    segment_size : float
        Length of segments. If ``None``, all the data between the start of the first GTI
        and the end of the last one are used as a single segment (in which case the
        bicoherence is degenerate).
    dt : float
        Time resolution of the light curves.

    Other Parameters
    ----------------
    poisson_subtract : bool, default False
        Subtract the Poisson-noise bias (Wirnitzer 1985). See
        `avg_bispectrum_from_iterable`.
    silent : bool, default False
        Silence the progress bar.
    fluxes : float ``np.array``, default None
        Array of counts per bin. If ``None``, ``times`` is treated as event
        arrival times and binned internally.
    errors : float ``np.array``, default None
        Array of errors on the fluxes (currently unused by the estimator).
    return_subbs : bool, default False
        Return the full per-segment 2D bispectra in the metadata.
    save_diagonal : bool, default False
        Return only the diagonal of each per-segment bispectrum. See
        `avg_bispectrum_from_iterable`.

    Returns
    -------
    results : `astropy.table.Table` or None
        See `avg_bispectrum_from_iterable`.
    """
    binned = fluxes is not None
    if gti is not None:
        gti = np.asarray(gti)
    if segment_size is not None:
        segment_size, n_bin = fix_segment_size_to_integer_samples(segment_size, dt)
    elif binned:
        # only the bins inside the GTIs count, as in avg_pds_from_timeseries
        if gti is not None:
            times, fluxes, errors = _select_bins_inside_gti(times, gti, fluxes, errors)
        n_bin = fluxes.size
    else:
        _, n_bin = fix_segment_size_to_integer_samples(gti.max() - gti.min(), dt)

    flux_iterable = get_flux_iterable_from_segments(
        times, gti, segment_size, n_bin, dt=dt, fluxes=fluxes, errors=errors
    )
    bs = avg_bispectrum_from_iterable(
        flux_iterable,
        dt,
        bicoherence_norm=bicoherence_norm,
        poisson_subtract=poisson_subtract,
        bias_subtract=bias_subtract,
        silent=silent,
        return_subbs=return_subbs,
        save_diagonal=save_diagonal,
    )
    if bs is not None:
        bs.meta["gti"] = gti
    return bs


def avg_cross_bispectrum_from_iterables(
    flux_iterable1,
    flux_iterable2,
    flux_iterable3,
    dt,
    bicoherence_norm="kim_powers",
    poisson_subtract=False,
    bias_subtract=False,
    channels_overlap=False,
    silent=False,
    return_subbs=False,
    save_diagonal=False,
):
    r"""Cross-bispectrum, cross-bicoherence and cross-biphase from three
    iterables of simultaneous segments.

    The cross-bispectrum of three (real) channels with per-segment Fourier
    transforms :math:`X_i`, :math:`Y_i`, :math:`Z_i` is

    .. math::

        B(f_1, f_2) = \frac{1}{m} \sum_{i=0}^{m-1}
            X_i(f_1)\, Y_i(f_2)\, Z_i^{*}(f_1 + f_2).

    It reduces to the auto-bispectrum (`avg_bispectrum_from_iterable`) when the
    three iterables yield the same fluxes. Unlike the auto case it is *not*
    symmetric under ``f1 <-> f2``, so it is sampled on the full signed
    frequency grid (see `_bispectrum_frequency_grid` with ``fullspec=True``).

    Parameters
    ----------
    flux_iterable1, flux_iterable2, flux_iterable3 : iterable of ``np.array``
        Iterables of equal-length flux (counts/bin) arrays, one per segment,
        for the three channels. They must be simultaneous: segment ``i`` must
        cover the same time interval in all three. Tuples of ``(flux, error)``
        are accepted; the error is ignored.
    dt : float
        Time resolution of the light curves.

    Other Parameters
    ----------------
    bicoherence_norm : {"kim_powers", "sigl_chamoun", "hagihira"}, default "kim_powers"
        Bicoherence normalization. See `bicoherence_from_sums`.
    poisson_subtract : bool, default False
        Subtract the Poisson-noise bias. Only has an effect when
        ``channels_overlap`` is True (the three channels share the same
        photons); for independent channels the Poisson noise is uncorrelated
        between factors and the cross-bispectrum is unbiased, so nothing is
        subtracted. See `avg_bispectrum_from_iterable` for the correction.
    channels_overlap : bool, default False
        Whether the three channels are the same photon stream. Controls the
        Poisson-noise correction (above). Independent bands: leave False.
    silent : bool, default False
        Silence the progress bar.
    return_subbs, save_diagonal : bool, default False
        As in `avg_bispectrum_from_iterable`.

    Returns
    -------
    results : `astropy.table.Table` or None
        As in `avg_bispectrum_from_iterable`, with ``nphots`` the geometric
        mean of the three channels' photon counts. ``None`` if no usable
        segment triple was found.
    """
    from astropy.table import Table

    local_show_progress = show_progress
    if silent:

        def local_show_progress(a):
            return a

    idx1 = idx2 = idx3 = valid = freq = None
    n_bin = None
    bispec_sum = None
    denom1_sum = None  # sum of |X(f1) Y(f2)|^2
    denom2_sum = None  # sum of |Z(f1+f2)|^2
    abs_triple_sum = None
    sum_sq_re = None
    sum_sq_im = None
    cos_sum = None
    sin_sum = None

    sum_of_photons1 = sum_of_photons2 = sum_of_photons3 = 0
    n_ave = 0
    subbs = [] if return_subbs else None
    subbs_diag = [] if save_diagonal else None

    iterables = zip(flux_iterable1, flux_iterable2, flux_iterable3)
    for flux1, flux2, flux3 in local_show_progress(iterables):
        fluxes = []
        skip = False
        for flux in (flux1, flux2, flux3):
            if flux is None or np.all(flux == 0):
                skip = True
                break
            if isinstance(flux, tuple):
                flux = flux[0]
            fluxes.append(np.asarray(flux))
        if skip:
            continue

        f1arr, f2arr, f3arr = fluxes
        if n_bin is None:
            n_bin = f1arr.size
            freq, idx1, idx2, idx3, valid = _bispectrum_frequency_grid(n_bin, dt, fullspec=True)

        ft1 = fft(f1arr)
        ft2 = fft(f2arr)
        ft3 = fft(f3arr)
        sum_of_photons1 += f1arr.sum()
        sum_of_photons2 += f2arr.sum()
        sum_of_photons3 += f3arr.sum()

        x1 = ft1[idx1]
        x2 = ft2[idx2]
        x3 = ft3[idx3]
        triple = x1 * x2 * np.conj(x3)
        denom1 = (x1 * x2).real ** 2 + (x1 * x2).imag ** 2
        denom2 = x3.real**2 + x3.imag**2

        if poisson_subtract and channels_overlap:
            # Only the fully-overlapping case has a well-defined Wirnitzer bias
            # (the three factors are the same photon stream). Independent
            # channels have no Poisson bias, so nothing is subtracted.
            p1 = x1.real**2 + x1.imag**2
            p2 = x2.real**2 + x2.imag**2
            triple = triple - (p1 + p2 + denom2 - 2.0 * f1arr.sum())

        bispec_sum = sum_if_not_none_or_initialize(bispec_sum, triple)
        denom1_sum = sum_if_not_none_or_initialize(denom1_sum, denom1)
        denom2_sum = sum_if_not_none_or_initialize(denom2_sum, denom2)
        sum_sq_re = sum_if_not_none_or_initialize(sum_sq_re, triple.real**2)
        sum_sq_im = sum_if_not_none_or_initialize(sum_sq_im, triple.imag**2)

        magnitude = np.abs(triple)
        abs_triple_sum = sum_if_not_none_or_initialize(abs_triple_sum, magnitude)
        with np.errstate(invalid="ignore", divide="ignore"):
            unit = np.where(magnitude > 0, triple / magnitude, 0.0 + 0.0j)
        cos_sum = sum_if_not_none_or_initialize(cos_sum, unit.real)
        sin_sum = sum_if_not_none_or_initialize(sin_sum, unit.imag)

        if return_subbs:
            subbs.append(triple)
        if save_diagonal:
            subbs_diag.append(np.diag(triple).copy())

        n_ave += 1

    if bispec_sum is None:
        return None

    m = n_ave
    bispec = bispec_sum / m

    abs_bispec_sum = np.abs(bispec_sum)
    bicoherence = bicoherence_from_sums(
        bicoherence_norm,
        abs_bispec_sum,
        denom1_sum,
        denom2_sum,
        abs_triple_sum,
        valid=valid,
        n_seg=m,
        bias_subtract=bias_subtract,
    )

    biphase = np.angle(bispec)

    if m > 1:
        var_re = sum_sq_re / m - bispec.real**2
        var_im = sum_sq_im / m - bispec.imag**2
        bispec_err = np.sqrt((var_re + var_im) / m)
        rbar = np.sqrt(cos_sum**2 + sin_sum**2) / m
        with np.errstate(invalid="ignore", divide="ignore"):
            circ_std = np.sqrt(-2.0 * np.log(rbar))
        biphase_err = circ_std / np.sqrt(m)
    else:
        bispec_err = np.zeros_like(biphase)
        biphase_err = np.zeros_like(biphase)

    for arr in (bispec, bispec_err, biphase, biphase_err):
        arr[~valid] = np.nan
    bicoherence = np.where(valid, bicoherence, np.nan)

    nphots1 = sum_of_photons1 / m
    nphots2 = sum_of_photons2 / m
    nphots3 = sum_of_photons3 / m

    results = Table()
    results["freq"] = freq
    results.meta.update(
        {
            "freq": freq,
            "bispec": bispec,
            "bicoherence": bicoherence,
            "bicoherence_norm": bicoherence_norm,
            "poisson_subtract": poisson_subtract and channels_overlap,
            "bias_subtract": bias_subtract,
            "channels_overlap": channels_overlap,
            "biphase": biphase,
            "bispec_err": bispec_err,
            "biphase_err": biphase_err,
            "valid": valid,
            "bicoh_abs_bispec_sum": abs_bispec_sum,
            "bicoh_denom1": denom1_sum,
            "bicoh_denom2": denom2_sum,
            "bicoh_sum_abs": abs_triple_sum,
            "n": n_bin,
            "m": m,
            "dt": dt,
            "df": 1 / (dt * n_bin),
            "nphots1": nphots1,
            "nphots2": nphots2,
            "nphots3": nphots3,
            # Geometric mean of the per-channel counts. np.cbrt (not ** (1/3))
            # stays real for non-count inputs, where the product can be negative.
            "nphots": np.cbrt(nphots1 * nphots2 * nphots3),
            "segment_size": dt * n_bin,
        }
    )
    if return_subbs:
        results.meta["subbs"] = subbs
    if save_diagonal:
        results.meta["subbs_diagonal"] = subbs_diag
    return results


def avg_cross_bispectrum_from_timeseries(
    times1,
    times2,
    times3,
    gti,
    segment_size,
    dt,
    bicoherence_norm="kim_powers",
    poisson_subtract=False,
    bias_subtract=False,
    channels_overlap=False,
    silent=False,
    fluxes1=None,
    fluxes2=None,
    fluxes3=None,
    return_subbs=False,
    save_diagonal=False,
):
    """Average cross-bispectrum from three simultaneous event/light-curve series.

    Splits each channel into segments of length ``segment_size`` on a common
    GTI and averages the cross-bispectrum over them. See
    `avg_cross_bispectrum_from_iterables` for the estimator definition.

    Parameters are the three-channel analogues of
    `avg_bispectrum_from_timeseries`: ``times1/2/3`` and ``fluxes1/2/3`` are the
    per-channel arrays; all other parameters are as in
    `avg_cross_bispectrum_from_iterables`.
    """
    binned = fluxes1 is not None
    if gti is not None:
        gti = np.asarray(gti)
    if segment_size is not None:
        segment_size, n_bin = fix_segment_size_to_integer_samples(segment_size, dt)
    elif binned:
        # Only the bins inside the GTIs count. The same GTI cuts all three channels,
        # so they keep the same number of bins.
        if gti is not None:
            times1, fluxes1, _ = _select_bins_inside_gti(times1, gti, fluxes1)
            times2, fluxes2, _ = _select_bins_inside_gti(times2, gti, fluxes2)
            times3, fluxes3, _ = _select_bins_inside_gti(times3, gti, fluxes3)
        n_bin = fluxes1.size
    else:
        _, n_bin = fix_segment_size_to_integer_samples(gti.max() - gti.min(), dt)

    fluxes = (fluxes1, fluxes2, fluxes3)
    iterables = [
        get_flux_iterable_from_segments(t, gti, segment_size, n_bin, dt=dt, fluxes=f)
        for t, f in zip((times1, times2, times3), fluxes)
    ]
    bs = avg_cross_bispectrum_from_iterables(
        *iterables,
        dt,
        bicoherence_norm=bicoherence_norm,
        poisson_subtract=poisson_subtract,
        bias_subtract=bias_subtract,
        channels_overlap=channels_overlap,
        silent=silent,
        return_subbs=return_subbs,
        save_diagonal=save_diagonal,
    )
    if bs is not None:
        bs.meta["gti"] = gti
    return bs


def avg_cs_from_timeseries(
    times1,
    times2,
    gti,
    segment_size,
    dt,
    norm="frac",
    use_common_mean=True,
    fullspec=False,
    silent=False,
    power_type="all",
    fluxes1=None,
    fluxes2=None,
    errors1=None,
    errors2=None,
    return_auxil=False,
    return_subcs=False,
    ft_method="fft",
):
    """
    Calculate the average cross spectrum from a list of event times or a light
    curve.

    If the input is a light curve, the time arrays need to be uniformly sampled
    inside GTIs (they can have gaps outside), and the fluxes need to be passed
    through the ``fluxes1`` and ``fluxes2`` arrays.
    Otherwise, times are interpreted as photon arrival times

    Parameters
    ----------
    times1 : float ``np.array``
        Array of times in the sub-band
    times2 : float ``np.array``
        Array of times in the reference band
    gti : [[gti00, gti01], [gti10, gti11], ...]
        common good time intervals
    segment_size : float
        length of segments. If ``None``, all the data between the start of the first GTI
        and the end of the last one are used.
    dt : float
        Time resolution of the light curves used to produce periodograms. If
        ``ft_method`` is ``"nufft"``, the events are not binned, and ``dt`` only
        sets the Nyquist frequency.

    Other Parameters
    ----------------
    norm : str, default "frac"
        The normalization of the periodogram. "abs" is absolute rms, "frac" is
        fractional rms, "leahy" is Leahy+83 normalization, and "none" is the
        unnormalized periodogram
    use_common_mean : bool, default True
        The mean of the light curve can be estimated in each interval, or on
        the full light curve. This gives different results (Alston+2013).
        Here we assume the mean is calculated on the full light curve, but
        the user can set ``use_common_mean`` to False to calculate it on a
        per-segment basis.
    fullspec : bool, default False
        Return the full periodogram, including negative frequencies
    silent : bool, default False
        Silence the progress bars
    power_type : str, default 'all'
        If 'all', give complex powers. If 'abs', the absolute value; if 'real',
        the real part
    fluxes1 : float ``np.array``, default None
        Array of fluxes or counts per bin for channel 1
    fluxes2 : float ``np.array``, default None
        Array of fluxes or counts per bin for channel 2
    errors1 : float ``np.array``, default None
        Array of errors on the fluxes on channel 1
    errors2 : float ``np.array``, default None
        Array of errors on the fluxes on channel 2
    return_subcs : bool, default False
        Return all sub spectra from each light curve chunk
    ft_method : str, default "fft"
        How to Fourier-transform each segment. "fft" bins the events (or uses
        the light curves as they are) and uses the FFT; "nufft" uses the
        non-uniform FFT of the unbinned events, which requires the optional
        ``finufft`` package. Only "fft" is available for light curves.

    Returns
    -------
    freq : ``np.array``
        The periodogram frequencies
    pds : ``np.array``
        The normalized periodogram powers
    n_bin : int
        the number of bins in the light curves used in each segment
    n_ave : int or float
        the number of averaged periodograms
    """

    is_events = np.all([val is None for val in (fluxes1, fluxes2, errors1, errors2)])

    # Not only `binned` below: a light curve in either channel rules out the NUFFT
    if ft_method == "nufft" and not is_events:
        raise ValueError("ft_method='nufft' is only available for event data")

    binned = fluxes1 is not None and fluxes2 is not None

    if gti is not None:
        gti = np.asarray(gti)
    if segment_size is not None:
        segment_size, n_bin = fix_segment_size_to_integer_samples(segment_size, dt)
    elif binned and segment_size is None:
        # Only the bins inside the GTIs count, as in avg_pds_from_timeseries
        if gti is not None:
            times1, fluxes1, errors1 = _select_bins_inside_gti(times1, gti, fluxes1, errors1)
            times2, fluxes2, errors2 = _select_bins_inside_gti(times2, gti, fluxes2, errors2)
        n_bin = fluxes1.size
    else:
        _, n_bin = fix_segment_size_to_integer_samples(gti.max() - gti.min(), dt)

    if ft_method == "nufft":
        if segment_size is None:
            # The NUFFT is periodic in segment_size = n_bin * dt, where n_bin set above;
            # this may be one bin shorter than the GTIs.
            # Keep only the events within the segment; events outside otherwise wrap around
            start = gti[0, 0]
            end = start + n_bin * dt
            times1 = times1[(start <= times1) & (times1 < end)]
            times2 = times2[(start <= times2) & (times2 < end)]
        segment_iterable1 = get_event_iterable_from_segments(times1, gti, segment_size)
        segment_iterable2 = get_event_iterable_from_segments(times2, gti, segment_size)
    else:
        segment_iterable1 = get_flux_iterable_from_segments(
            times1, gti, segment_size, n_bin=n_bin, dt=dt, fluxes=fluxes1, errors=errors1
        )
        segment_iterable2 = get_flux_iterable_from_segments(
            times2, gti, segment_size, n_bin=n_bin, dt=dt, fluxes=fluxes2, errors=errors2
        )

    if (
        is_events
        and silent
        and use_common_mean
        and power_type == "all"
        and not fullspec
        and not return_auxil
        and not return_subcs
    ):
        results = avg_cs_from_iterables_quick(
            segment_iterable1,
            segment_iterable2,
            dt,
            norm=norm,
            ft_method=ft_method,
            n_bin=n_bin,
        )

    else:
        results = avg_cs_from_iterables(
            segment_iterable1,
            segment_iterable2,
            dt,
            norm=norm,
            use_common_mean=use_common_mean,
            silent=silent,
            fullspec=fullspec,
            power_type=power_type,
            return_auxil=return_auxil,
            return_subcs=return_subcs,
            ft_method=ft_method,
            n_bin=n_bin,
        )

    if results is not None:
        results.meta["gti"] = gti
    return results


def lsft_fast(
    y: npt.ArrayLike,
    t: npt.ArrayLike,
    freqs: npt.ArrayLike,
    sign: Optional[int] = 1,
    oversampling: Optional[int] = 10,
    t_ref: Optional[float] = None,
) -> npt.NDArray:
    """
    Calculates the Lomb-Scargle Fourier transform of a light curve.
    Only considers non-negative frequencies.
    Subtracts mean from data as it is required for the working of the algorithm.

    Adapted from original Matlab code by J. D. Scargle, using Astropy's ``trig_sum`` for speed.

    Parameters
    ----------
    y : a ``numpy.array`` of floats
        Observations to be transformed.

    t : ``numpy.array`` of floats
        Times of the observations

    freqs : ``numpy.array``
        An array of frequencies at which the transform is sampled.

    sign : int, optional, default: 1
        The sign of the fourier transform. 1 implies positive sign and -1 implies negative sign.

    oversampling : float, optional, default: 10
        Interpolation Oversampling Factor

    t_ref : float, optional, default: ``t[0]``
        Reference time of the phases. Use the same value for light curves that will be
        cross-correlated, so that their phases can be compared.

    Returns
    -------
    ft_res : numpy.ndarray
        An array of Fourier transformed data.
    """
    from astropy.timeseries.periodograms.lombscargle.implementations.utils import trig_sum

    y_ = copy.deepcopy(y) - np.mean(y)
    freqs = freqs[freqs >= 0]
    # Constants initialization
    sum_xx = np.sum(y_)
    num_xt = len(y_)
    num_ww = len(freqs)

    # Arrays initialization
    ft_real = ft_imag = np.zeros((num_ww))
    f0, df, N = freqs[0], freqs[1] - freqs[0], len(freqs)

    # The trig sums spread each point over Mfft grid points before the FFT. Astropy's default,
    # Mfft=4, overestimates the power by ~0.1% close to the Nyquist frequency; Mfft=8 brings
    # this below 1e-5 at about the same speed.
    Mfft = 8

    # Sum (y_i * cos(wt - wtau))
    Sh, Ch = trig_sum(t, y_, df, N, f0, oversampling=oversampling, Mfft=Mfft)

    # Angular Frequency
    w = freqs * 2 * np.pi

    # Summation of cos(2wt) and sin(2wt)
    ssum, csum = trig_sum(
        t,
        np.ones_like(y_) / len(y_),
        df,
        N,
        f0,
        freq_factor=2,
        oversampling=oversampling,
        Mfft=Mfft,
    )

    S2, C2 = trig_sum(
        t,
        np.ones_like(y_),
        df,
        N,
        f0,
        freq_factor=2,
        oversampling=oversampling,
        Mfft=Mfft,
    )

    wtau = 0.5 * np.arctan2(ssum, csum)

    const = np.sqrt(0.5) * np.sqrt(len(y_))

    coswtau = np.cos(wtau)
    sinwtau = np.sin(wtau)

    sumr = Ch * coswtau + Sh * sinwtau
    sumi = Sh * coswtau - Ch * sinwtau

    cos2wtau = np.cos(2 * wtau)
    sin2wtau = np.sin(2 * wtau)

    scos2 = 0.5 * (len(y_) + C2 * cos2wtau + S2 * sin2wtau)
    ssin2 = 0.5 * (len(y_) - C2 * cos2wtau - S2 * sin2wtau)

    with np.errstate(divide="ignore", invalid="ignore"):
        ft_real = const * sumr / np.sqrt(scos2)
        ft_imag = const * np.sign(sign) * sumi / np.sqrt(ssin2)

    # Recompute suspect bins directly. The fast trig sums carry interpolation
    # error, which matters most where the sine basis is near zero, so both
    # the time shift and the projections are rebuilt from direct sums here.
    # A bin is degenerate when its sine basis is no larger than its own
    # rounding floor (each sin errs by ~eps*|theta|). That test uses only the
    # basis, never the signal size: small denominators with real signal keep
    # the direct denominator. At true degeneracy (e.g. exact Nyquist on
    # integer grids) the coefficient is unidentifiable, so the imaginary part
    # is set to 0 by the minimum-norm convention. Bins run in bounded chunks
    # so suspect bins never allocate an (n_suspect x N) matrix.
    suspect = np.flatnonzero(ssin2 < 0.1 * len(y_))
    if suspect.size:
        t_arr = np.asanyarray(t, dtype=float)
        eps = np.finfo(float).eps
        degenerate_mask = np.zeros(suspect.size, dtype=bool)
        sumi_direct = np.empty(suspect.size)
        ssin2_direct = np.empty(suspect.size)
        for start in range(0, suspect.size, 512):
            blk = slice(start, min(start + 512, suspect.size))
            idx = suspect[blk]
            arg2 = 2.0 * w[idx, None] * t_arr[None, :]
            tau_dir = 0.5 * np.arctan2(np.sum(np.sin(arg2), axis=1), np.sum(np.cos(arg2), axis=1))
            wtau[idx] = tau_dir
            arg = w[idx, None] * t_arr[None, :] - tau_dir[:, None]
            s = np.sin(arg)
            ssin2_direct[blk] = np.sum(s**2, axis=1)
            sumi_direct[blk] = np.sum(y_[None, :] * s, axis=1)
            theta_norm_sq = np.sum(arg**2, axis=1)
            floor = (10.0 * eps) ** 2 * theta_norm_sq
            degenerate_mask[blk] = ssin2_direct[blk] <= floor
        ft_imag[suspect[degenerate_mask]] = 0.0
        keep = suspect[~degenerate_mask]
        ft_imag[keep] = (
            const
            * np.sign(sign)
            * sumi_direct[~degenerate_mask]
            / np.sqrt(ssin2_direct[~degenerate_mask])
        )

    ft_real[freqs == 0] = sum_xx / np.sqrt(num_xt)
    ft_imag[freqs == 0] = 0

    if t_ref is None:
        t_ref = t[0]
    # The sums above are phased to t - tau; rotate them back to t - t_ref. The direction of
    # the rotation follows the sign of the transform.
    phase = np.sign(sign) * (wtau - w * t_ref)

    ft_res = np.complex128(ft_real + (1j * ft_imag)) * np.exp(1j * phase)

    return ft_res


def lsft_slow(
    y: npt.ArrayLike,
    t: npt.ArrayLike,
    freqs: npt.ArrayLike,
    sign: Optional[int] = 1,
    t_ref: Optional[float] = None,
) -> npt.NDArray:
    """
    Calculates the Lomb-Scargle Fourier transform of a light curve.
    Only considers non-negative frequencies.
    Subtracts mean from data as it is required for the working of the algorithm.

    Adapted from original Matlab code by J. D. Scargle.

    Parameters
    ----------
    y : a ``numpy.array`` of floats
        Observations to be transformed.

    t : ``numpy.array`` of floats
        Times of the observations

    freqs : numpy.ndarray
        An array of frequencies at which the transform is sampled.

    sign : int, optional, default: 1
        The sign of the fourier transform. 1 implies positive sign and -1 implies negative sign.

    t_ref : float, optional, default: ``t[0]``
        Reference time of the phases. Use the same value for light curves that will be
        cross-correlated, so that their phases can be compared.

    Returns
    -------
    ft_res : numpy.ndarray
        An array of Fourier transformed data.
    """
    y_ = y - np.mean(y)
    freqs = np.asanyarray(freqs[np.asanyarray(freqs) >= 0])

    ft_real = np.zeros_like(freqs)
    ft_imag = np.zeros_like(freqs)
    ft_res = np.zeros_like(freqs, dtype=np.complex128)

    if t_ref is None:
        t_ref = t[0]
    num_y = y_.shape[0]
    num_freqs = freqs.shape[0]
    sum_y = np.sum(y_)
    const1 = np.sqrt(0.5 * num_y)
    const2 = const1 * np.sign(sign)
    ft_real = ft_imag = np.zeros(num_freqs)
    ft_res = np.zeros(num_freqs, dtype=np.complex128)

    for i in range(num_freqs):
        wrun = freqs[i] * 2 * np.pi
        if wrun == 0:
            ft_real = sum_y / np.sqrt(num_y)
            ft_imag = 0
            phase_this = 0
        else:
            # Calculation of \omega \tau (II.5) --
            csum = np.sum(np.cos(2.0 * wrun * t))
            ssum = np.sum(np.sin(2.0 * wrun * t))

            watan = np.arctan2(ssum, csum)
            wtau = 0.5 * watan
            # --
            # In the following, instead of t'_n we are using \omega t'_n = \omega t - \omega\tau

            # Terms of kind X_n * cos or sin (II.1) --
            sumr = np.sum(y_ * np.cos(wrun * t - wtau))
            sumi = np.sum(y_ * np.sin(wrun * t - wtau))
            # --

            # A and B before the square root and inversion in (II.3) --
            scos2 = np.sum(np.power(np.cos(wrun * t - wtau), 2))
            ssin2 = np.sum(np.power(np.sin(wrun * t - wtau), 2))

            # const2 is const1 times the sign.
            # It's the F0 in II.2 without the phase factor
            # The sign decides whether we are calculating the direct or inverse transform
            ft_real = const1 * sumr / np.sqrt(scos2)
            ft_imag = const2 * sumi / np.sqrt(ssin2)

            # Rotate from t - tau back to t - t_ref, as in lsft_fast
            phase_this = np.sign(sign) * (wtau - wrun * t_ref)

        ft_res[i] = np.complex128(ft_real + (1j * ft_imag)) * np.exp(1j * phase_this)
    return ft_res


def impose_symmetry_lsft(
    ft_res: npt.ArrayLike,
    sum_y: float,
    len_y: int,
    freqs: npt.ArrayLike,
) -> npt.ArrayLike:
    """
    Impose symmetry on the input fourier transform.

    Parameters
    ----------
    ft_res : np.array
        The Fourier transform of the signal.
    sum_y : float
        The sum of the values of the signal.
    len_y : int
        The length of the signal.
    freqs : np.array
        An array of frequencies at which the transform is sampled.

    Returns
    -------
    lsft_res : np.array
        The Fourier transform of the signal with symmetry imposed.
    freqs_new : np.array
        The new frequencies
    """
    ft_res_new = np.concatenate([np.conjugate(np.flip(ft_res)), [0.0], ft_res])
    freqs_new = np.concatenate([np.flip(-freqs), [0.0], freqs])
    return ft_res_new, freqs_new
