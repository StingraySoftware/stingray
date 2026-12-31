"""
Basic pulsar-related functions and statistics.
"""

import functools
import math
from collections.abc import Iterable
import warnings
import numpy as np

from .fftfit import fftfit as taylor_fftfit
from ..utils import simon, jit


__all__ = [
    "pulse_phase",
    "phase_exposure",
    "fold_events",
    "ef_profile_stat",
    "pdm_profile_stat",
    "z_n",
    "fftfit",
    "get_TOA",
    "z_n_binned_events",
    "z_n_gauss",
    "z_n_events",
    "htest",
    "p_to_f",
    "z_n_binned_events_all",
    "z_n_gauss_all",
    "z_n_events_all",
    "get_orbital_correction_from_ephemeris_file",
    "load_and_prepare_TOAs",
]

#: Largest number of points where PINT calculates the orbital delay by default
MAX_ORBIT_POINTS = 200_000


def __getattr__(name):
    """Give access to the PINT names of ``stingray.pulse``, without importing PINT before."""
    from stingray import pulse

    if name in pulse._PINT_NAMES:
        return getattr(pulse, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _default_value_if_no_key(dictionary, key, default):
    try:
        return dictionary[key]
    except:
        return default


def _per_event_array(values, size, name, non_negative=False):
    """Return ``values`` as a float array with one finite element per event.

    A scalar is broadcast to all events.

    Parameters
    ----------
    values : float or array-like
        The per-event values (e.g. weights or variances)
    size : int
        The number of events
    name : str
        The name of the quantity, used in error messages
    non_negative : bool, optional, default False
        If True, require all values to be >= 0

    Returns
    -------
    values : ``numpy.ndarray``
        Array of ``size`` floats

    Examples
    --------
    >>> assert np.allclose(_per_event_array(2, 3, "weights"), [2, 2, 2])
    >>> _per_event_array([1, 2], 3, "weights")
    Traceback (most recent call last):
    ...
    ValueError: weights must be a scalar or have one element per event (3), got 2
    >>> _per_event_array([1, np.nan], 2, "weights")
    Traceback (most recent call last):
    ...
    ValueError: weights must be finite
    >>> _per_event_array([-1, 2], 2, "variances", non_negative=True)
    Traceback (most recent call last):
    ...
    ValueError: variances must be non-negative
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 0:
        values = np.full(size, values)
    elif values.shape != (size,):
        raise ValueError(
            f"{name} must be a scalar or have one element per event ({size}), got {values.size}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite")
    if non_negative and np.any(values < 0):
        raise ValueError(f"{name} must be non-negative")
    return values


def p_to_f(*period_derivatives):
    """Convert periods into frequencies, and vice versa.

    For now, limited to third derivative. Raises when a
    fourth derivative is passed.

    Parameters
    ----------
    p, pdot, pddot, ... : floats
        period derivatives, starting from zeroth and in
        increasing order

    Examples
    --------
    >>> assert p_to_f() == []
    >>> assert np.allclose(p_to_f(1), [1])
    >>> assert np.allclose(p_to_f(1, 2), [1, -2])
    >>> assert np.allclose(p_to_f(1, 2, 3), [1, -2, 5])
    >>> assert np.allclose(p_to_f(1, 2, 3, 4), [1, -2, 5, -16])
    """
    nder = len(period_derivatives)
    if nder == 0:
        return []
    # At least float64, so that integer periods do not truncate the frequencies
    fder = np.zeros_like(period_derivatives, dtype=np.result_type(np.float64, *period_derivatives))
    p = period_derivatives[0]
    fder[0] = 1 / p

    if nder > 1:
        pd = period_derivatives[1]
        fder[1] = -1 / p**2 * pd

    if nder > 2:
        pdd = period_derivatives[2]
        fder[2] = 2 / p**3 * pd**2 - 1 / p**2 * pdd

    if nder > 3:
        pddd = period_derivatives[3]
        fder[3] = -6 / p**4 * pd**3 + 6 / p**3 * pd * pdd - 1 / p**2 * pddd
    if nder > 4:
        warnings.warn("Derivatives above third are not supported")

    return fder


def pulse_phase(times, *frequency_derivatives, **opts):
    """
    Calculate pulse phase from the frequency and its derivatives.

    Parameters
    ----------
    times : array of floats
        The times at which the phase is calculated
    *frequency_derivatives: floats
        List of derivatives in increasing order, starting from zero.

    Other Parameters
    ----------------
    ph0 : float
        The starting phase
    to_1 : bool, default True
        Only return the fractional part of the phase, normalized from 0 to 1

    Returns
    -------
    phases : array of floats
        The absolute pulse phase

    """

    ph0 = opts.pop("ph0", 0)
    to_1 = opts.pop("to_1", True)
    ph = ph0

    for i_f, f in enumerate(frequency_derivatives):
        ph += 1 / math.factorial(i_f + 1) * times ** (i_f + 1) * f

    if to_1:
        ph -= np.floor(ph)
    return ph


def phase_exposure(start_time, stop_time, period, nbin=16, gti=None):
    """Calculate the exposure on each phase of a pulse profile.

    Parameters
    ----------
    start_time, stop_time : float
        Starting and stopping time (or phase if ``period==1``)
    period : float
        The pulse period (if 1, equivalent to phases)

    Other parameters
    ----------------
    nbin : int, optional, default 16
        The number of bins in the profile
    gti : [[gti00, gti01], [gti10, gti11], ...], optional, default None
        Good Time Intervals

    Returns
    -------
    expo : array of floats
        The normalized exposure of each bin in the pulse profile (1 is the
        highest exposure, 0 the lowest)
    """
    if gti is None:
        gti = np.array([[start_time, stop_time]])

    # Use precise floating points -------------
    start_time = np.longdouble(start_time)
    stop_time = np.longdouble(stop_time)
    period = np.longdouble(period)
    gti = np.array(gti, dtype=np.longdouble)
    # -----------------------------------------

    expo = np.zeros(nbin)
    phs = np.linspace(0, 1, nbin + 1)
    phs = np.array(list(zip(phs[0:-1], phs[1:])))

    # Discard gtis outside [start, stop]
    good = np.logical_and(gti[:, 0] < stop_time, gti[:, 1] > start_time)
    gti = gti[good]

    for g in gti:
        g0 = g[0]
        g1 = g[1]
        if g0 < start_time:
            # If the start of the fold is inside a gti, start from there
            g0 = start_time
        if g1 > stop_time:
            # If the end of the fold is inside a gti, end there
            g1 = stop_time
        length = g1 - g0
        # How many periods inside this length?
        nraw = length / period
        # How many integer periods?
        nper = nraw.astype(int)

        # First raw exposure: the number of periods
        expo += nper / nbin

        # FRACTIONAL PART =================
        # What remains is additional exposure for part of the profile.
        # np.mod, unlike np.fmod, keeps the phase in [0, 1) for negative times
        start_phase = np.mod(g0 / period, 1)
        end_phase = nraw - nper + start_phase

        limits = [[start_phase, end_phase]]
        # start_phase is always < 1. end_phase not always. In this case...
        if end_phase > 1:
            limits = [[0, end_phase - 1], [start_phase, 1]]

        for l in limits:
            l0 = l[0]
            l1 = l[1]
            # Discards bins untouched by these limits
            goodbins = np.logical_and(phs[:, 0] <= l1, phs[:, 1] >= l0)
            idxs = np.arange(len(phs), dtype=int)[goodbins]
            for i in idxs:
                start = np.max([phs[i, 0], l0])
                stop = np.min([phs[i, 1], l1])
                w = stop - start
                expo[i] += w

    return expo / np.max(expo)


def fold_events(
    times,
    *frequency_derivatives,
    mode="ef",
    nbin=16,
    weights=1,
    gti=None,
    ref_time=0,
    expocorr=False,
    variances=None,
):
    """Epoch folding with exposure correction.

    By default, the keyword ``times`` accepts a list of
    unbinned photon arrival times. If the input data is
    a (binned) light curve, then ``times`` will contain the
    time stamps of the observation, and ``weights`` should
    be set to the corresponding fluxes or counts.

    Parameters
    ----------
    times : array of floats
        Photon arrival times, or, if ``weights`` is set,
        time stamps of a light curve.

    f, fdot, fddot... : float
        The frequency and any number of derivatives.

    Other Parameters
    ----------------
    nbin : int, optional, default 16
        The number of bins in the pulse profile

    weights : float or array of floats, optional, default 1
        The weights of the data. It can either be specified as a single value
        for all points, or an array with the same length as ``time``

    gti : [[gti0_0, gti0_1], [gti1_0, gti1_1], ...], optional, default None
        Good time intervals

    ref_time : float, optional, default 0
        Reference time for the timing solution

    expocorr : bool, optional, default False
        Correct each bin for exposure (use when the period of the pulsar is
        comparable to that of GTIs)

    mode : str, ["ef", "pdm"], optional, default "ef"
        Whether to calculate the epoch folding or phase dispersion
        minimization folded profile. For "ef", it calculates the (weighted)
        sum of the data points in each phase bin, for "pdm", the variance
        in each phase bin

    variances : float or array of floats, optional, default None
        The variance of each data point. In ``"ef"`` mode, the variances of
        the points falling in each phase bin are summed to give the
        uncertainty on the profile. If None, the data are treated as Poisson
        counts, so that the variance of each point equals its weight: this is
        correct for unweighted photon events and for light curves in counts.
        For photon events carrying probability weights (Kerr 2011, ApJ 732,
        38), the correct choice is ``variances=weights**2``. In ``"pdm"``
        mode, the inverse variances are used to weight each data point.

    Returns
    -------
    phase_bins : array of floats
        The phases corresponding to the pulse profile

    profile : array of floats
        The pulse profile

    profile_err : array of floats
        The uncertainties on the pulse profile

    Examples
    --------
    Photons with probability weights: the profile errors follow the
    weights, rather than the (incorrect) square root of the weighted counts.

    >>> times = np.array([0.1, 0.35, 0.6, 0.85, 1.1, 1.35])
    >>> weights = np.array([0.5, 0.2, 1.0, 0.1, 0.5, 0.3])
    >>> _, prof, err = fold_events(
    ...     times, 1, nbin=4, weights=weights, variances=weights**2
    ... )
    >>> assert np.allclose(prof, [1.0, 0.5, 1.0, 0.1])
    >>> assert np.allclose(err, np.sqrt([0.5, 0.13, 1.0, 0.01]))
    """

    # If no key is passed, *or gti is None*, defaults to the
    # initial and final event
    if gti is None:
        gti = [[times[0], times[-1]]]
    # Be safe if gtis are a list
    gti = np.asanyarray(gti)

    if not isinstance(weights, Iterable):
        weights *= np.ones(len(times))

    gti = gti - ref_time
    times = times - ref_time

    phases = pulse_phase(times, *frequency_derivatives, to_1=True)
    gti_phases = pulse_phase(gti, *frequency_derivatives, to_1=False)

    if mode == "ef":
        bin_edges = np.linspace(0, 1, nbin + 1)
        raw_profile, bins = np.histogram(phases, bins=bin_edges, weights=weights)

        # Each phase bin is a sum of independent data points, so its variance is
        # the sum of their variances. When these are not given, the data points
        # are Poisson counts, whose variance is the value itself.
        if variances is None:
            raw_profile_var = raw_profile
        else:
            point_variances = _per_event_array(
                variances, np.size(times), "variances", non_negative=True
            )
            raw_profile_var, _ = np.histogram(phases, bins=bin_edges, weights=point_variances)
        raw_profile_err = np.sqrt(raw_profile_var)

        if expocorr:
            # The exposure is that of the whole GTIs, not only of the interval between
            # the first and the last event
            start_phase, stop_phase = np.min(gti_phases), np.max(gti_phases)
            expo_norm = phase_exposure(start_phase, stop_phase, 1, nbin, gti=gti_phases)
            simon("For exposure != 1, the uncertainty might be incorrect")
        else:
            expo_norm = 1

        raw_profile = raw_profile / expo_norm
        raw_profile_err = raw_profile_err / expo_norm

    elif mode == "pdm":
        # Convert the weights to a numpy array just in case it is a list
        weights = np.asarray(weights)
        if np.allclose(weights, 1.0):
            raise ValueError(
                "Can only calculate PDM for binned light curves!"
                + "``weights`` attribute must be set to fluxes!"
            )

        # For weighted pdm, the measured uncertainties (variances) for each event are required
        # set the event_weights as 1/variances or else 1s if variances=None
        event_weights = (
            (1.0 / np.asarray(variances)) if variances is not None else np.ones_like(weights)
        )

        bins = np.linspace(0, 1, nbin + 1)
        # phases are already fractional values in [0, 1]
        # casting float to int removes the fractional part
        bin_indices = (phases * nbin).astype(int)
        # to wrap: for phase = 1 then bin_index = nbin; clipping changes it to bin_index = 0
        bin_indices = np.clip(bin_indices, 0, nbin - 1)

        # for efficiency, the sum-of-squared deviations for each bin is split
        # sosdev = sum_in_bin( (values_in_bin - mean_in_bin)**2 )
        # mean_in_bin = sum_in_bin(values_in_bin) / n_in_bin
        # so need n_in_bin, sum_in_bin, sos_in_bin (sum-of-squares)
        # now compute the stats for each bin using bincount
        # minlength=nbin prevents array shortening when a bin index is not represented in bin_indices
        n_in_bin = np.bincount(bin_indices, weights=event_weights, minlength=nbin)
        sum_in_bin = np.bincount(bin_indices, weights=weights * event_weights, minlength=nbin)
        sos_in_bin = np.bincount(bin_indices, weights=weights**2 * event_weights, minlength=nbin)
        # put it together to make sum-of-squared deviations: sosdev
        raw_profile = sos_in_bin - sum_in_bin**2 / n_in_bin

        # dummy array for the error, which we don't have for the variance
        raw_profile_err = np.zeros_like(raw_profile)

    else:
        raise ValueError(
            "mode can only be `ef` for Epoch Folding or "
            + "`pdm` for Phase Dispersion Minimization!"
        )

    return bins[:-1] + np.diff(bins) / 2, raw_profile, raw_profile_err


def ef_profile_stat(profile, err=None):
    """Calculate the epoch folding statistics \'a la Leahy et al. (1983).

    Parameters
    ----------
    profile : array
        The pulse profile

    Other Parameters
    ----------------
    err : float or array
        The uncertainties on the pulse profile

    Returns
    -------
    stat : float
        The epoch folding statistics
    """
    mean = np.mean(profile)
    if err is None:
        err = np.sqrt(mean)
    return np.sum((profile - mean) ** 2 / err**2)


def pdm_profile_stat(profile, sum_dev2, nsample):
    """Calculate the phase dispersion minimization
    statistic following Stellingwerf (1978)

    Parameters
    ----------
    profile : array
        The PDM pulse profile (normalised sum-of-squared-deviations),
        which uses the within bin means

    sum_dev2 : float
        The sum-of-squared-deviations of the whole sample,
        which uses the grand (whole sample together) mean

    nsample : int
        The number of time bins in the initial time
        series.

    Returns
    -------
    stat : float
        The epoch folding statistics
    """
    # Get the mean-of-squared-deviations from sum-of-squared-deviations by
    # considering the number of degrees of freedom:
    # - (nsample - nbin) since there are nbin means used for
    #   the within bin sum-of-squared-deviations, which is stored in the profile
    # - (nsample - 1) for the grand sum_dev2 because there is 1 grand mean used
    mean_dev2_in_bin = np.sum(profile) / (nsample - len(profile))
    mean_dev2_grand = sum_dev2 / (nsample - 1)
    stat = mean_dev2_in_bin / mean_dev2_grand
    return stat


@functools.lru_cache(maxsize=128)
def _cached_sin_harmonics(nbin, z_n_n):
    """Cached sine values corresponding to each of the nbin bins.

    Parameters
    ----------
    nbin : int
        Number of bins
    z_n_n : int
        The number of harmonics (n) in the Z^2_n search
    """
    dph = 1.0 / nbin
    twopiphases = np.pi * 2 * np.arange(dph / 2, 1, dph)
    cached_sin = np.zeros(z_n_n * nbin)
    for i in range(z_n_n):
        cached_sin[i * nbin : (i + 1) * nbin] = np.sin(twopiphases)
    return cached_sin


@functools.lru_cache(maxsize=128)
def _cached_cos_harmonics(nbin, z_n_n):
    """Cached cosine values corresponding to each of the nbin bins.

    Parameters
    ----------
    nbin : int
        Number of bins
    z_n_n : int
        The number of harmonics (n) in the Z^2_n search
    """
    dph = 1.0 / nbin
    twopiphases = np.pi * 2 * np.arange(dph / 2, 1, dph)
    cached_cos = np.zeros(z_n_n * nbin)
    for i in range(z_n_n):
        cached_cos[i * nbin : (i + 1) * nbin] = np.cos(twopiphases)
    return cached_cos


@jit(nopython=True)
def _z_n_fast_cached_sums_unnorm(prof, ks, cached_sin, cached_cos):
    """Calculate the unnormalized Z^2_k, for (k=1,.. n), of a pulsed profile.

    Parameters
    ----------
    prof : ``numpy.array``
        The pulsed profile
    ks : ``numpy.array`` of int
        The harmonic numbers, from 1 to n
    cached_sin : ``numpy.array``
        Cached sine values for each phase bin in the profile
    cached_cos : ``numpy.array``
        Cached cosine values for each phase bin in the profile
    """

    all_zs = np.zeros(ks.size)
    N = prof.size

    total_sum = 0
    for k in ks:
        local_z = (
            np.sum(cached_cos[: N * k : k] * prof) ** 2
            + np.sum(cached_sin[: N * k : k] * prof) ** 2
        )
        total_sum += local_z
        all_zs[k - 1] = total_sum

    return all_zs


def z_n_binned_events_all(profile, nmax=20, total_variance=None):
    """Z^2_n statistic for multiple harmonics and binned events

    See Bachetti+2021, arXiv:2012.11397

    Parameters
    ----------
    profile : array of floats
        The folded pulse profile (containing the number of
        photons falling in each pulse bin)
    nmax : int
        Maximum number of harmonics, including the fundamental

    Other Parameters
    ----------------
    total_variance : float, optional, default None
        The sum of the variances of all the events that were folded into
        ``profile``, which sets the normalization of the statistic. If None,
        the events are unweighted photons and this is the total number of
        counts, ``sum(profile)``. For a profile folded from photons with
        probability weights ``w``, use ``sum(w**2)`` (Kerr 2011, ApJ 732, 38).

    Returns
    -------
    ks : list of ints
        Harmonic numbers, from 1 to nmax (included)
    z2_n : float
        The value of the statistic for all ks
    """
    profile = np.asanyarray(profile, dtype=float)
    cached_sin = _cached_sin_harmonics(profile.size, nmax)
    cached_cos = _cached_cos_harmonics(profile.size, nmax)
    ks = np.arange(1, nmax + 1, dtype=int)

    if total_variance is None:
        total = np.sum(profile)
    else:
        tv = np.asarray(total_variance, dtype=float)
        if tv.ndim != 0:
            raise ValueError("total_variance must be a scalar")
        total = float(tv)
        if not np.isfinite(total):
            raise ValueError("total_variance must be finite")
        if total < 0:
            raise ValueError("total_variance must be non-negative")
    if total == 0:
        return ks, np.zeros(nmax)
    all_zs = _z_n_fast_cached_sums_unnorm(profile, ks, cached_sin, cached_cos)

    return ks, all_zs * 2 / total


def z_n_gauss_all(profile, err, nmax=20):
    """Z^2_n statistic for n harmonics and normally-distributed profiles

    See Bachetti+2021, arXiv:2012.11397

    Parameters
    ----------
    profile : array of floats
        The folded pulse profile
    err : float
        The (assumed constant) uncertainty on the flux in each bin.
    nmax : int
        Maximum number of harmonics, including the fundamental

    Returns
    -------
    ks : list of ints
        Harmonic numbers, from 1 to nmax (included)
    z2_n : list of floats
        The value of the statistic for all ks
    """
    cached_sin = _cached_sin_harmonics(profile.size, nmax)
    cached_cos = _cached_cos_harmonics(profile.size, nmax)
    ks = np.arange(1, nmax + 1, dtype=int)

    all_zs = _z_n_fast_cached_sums_unnorm(profile, ks, cached_sin, cached_cos)

    return ks, all_zs * (2 / profile.size / err**2)


@jit(nopython=True)
def _z_n_events_all_unnorm(phase, weights, nmax):
    r"""Cumulative, unnormalized power of the first ``nmax`` harmonics of events.

    Computes, for k = 1, ..., nmax,

    .. math::

        \sum_{j=1}^{k} \left[\left(\sum_i w_i \cos 2\pi j\phi_i\right)^2 +
                              \left(\sum_i w_i \sin 2\pi j\phi_i\right)^2\right]

    The harmonics of each event are generated from the fundamental through the
    angle-addition formulas, so that only one sine and one cosine are evaluated
    per event, independent of ``nmax``.

    Parameters
    ----------
    phase : ``numpy.array`` of floats
        The phases of the events
    weights : ``numpy.array`` of floats
        The weight of each event
    nmax : int
        Maximum number of harmonics, including the fundamental
    """
    all_zs = np.zeros(nmax)
    twopiphase = 2 * np.pi * phase
    cos_1 = np.cos(twopiphase)
    sin_1 = np.sin(twopiphase)
    cos_k = cos_1.copy()
    sin_k = sin_1.copy()

    total_sum = 0.0
    for k in range(nmax):
        total_sum += np.sum(weights * cos_k) ** 2 + np.sum(weights * sin_k) ** 2
        all_zs[k] = total_sum
        # cos and sin of the (k+1)-th harmonic, from the k-th and the fundamental
        cos_k, sin_k = cos_k * cos_1 - sin_k * sin_1, sin_k * cos_1 + cos_k * sin_1

    return all_zs


def z_n_events_all(phase, nmax=20, weights=None):
    r"""Z^2_n statistics, a` la Buccheri+83, A&A, 128, 245, eq. 2.

    If ``weights`` are given, it calculates the weighted version of the
    statistic from Kerr 2011, ApJ 732, 38:

    .. math::

        Z^2_n = \frac{2}{\sum_i w_i^2} \sum_{k=1}^{n}
        \left[\left(\sum_i w_i \cos 2\pi k\phi_i\right)^2 +
               \left(\sum_i w_i \sin 2\pi k\phi_i\right)^2\right]

    which, in the absence of a signal, has the same :math:`\chi^2_{2n}`
    distribution as the unweighted statistic. Weighting each photon by the
    probability that it comes from the source, instead of applying hard cuts
    in energy or position, can substantially increase the sensitivity to faint
    pulsations.

    Parameters
    ----------
    phase : array of floats
        The phases of the events
    nmax : int, default 20
        Maximum number of harmonics, including the fundamental

    Other Parameters
    ----------------
    weights : float or array of floats, optional, default None
        The weight of each event, e.g. the probability that it comes from the
        source. If None, all events have unit weight.

    Returns
    -------
    ks : list of ints
        Harmonic numbers, from 1 to nmax (included)
    z2_n : float
        The Z^2_n statistic for all ks

    Examples
    --------
    With unit weights, the weighted statistic is the standard one.

    >>> rng = np.random.default_rng(42)
    >>> phase = rng.normal(0.5, 0.1, 1000) % 1
    >>> ks, z = z_n_events_all(phase, nmax=4)
    >>> ks_w, z_w = z_n_events_all(phase, nmax=4, weights=np.ones(phase.size))
    >>> assert np.allclose(z, z_w)

    Weights rescale the statistic only through their relative values.

    >>> _, z_w2 = z_n_events_all(phase, nmax=4, weights=2 * np.ones(phase.size))
    >>> assert np.allclose(z, z_w2)
    """
    phase = np.asanyarray(phase, dtype=float).ravel()
    ks = np.arange(1, nmax + 1)
    if weights is None:
        weights = np.ones(phase.size)
    else:
        weights = _per_event_array(weights, phase.size, "weights")

    norm = np.sum(weights**2)
    if norm == 0:
        return ks, np.zeros(nmax)

    return ks, 2 / norm * _z_n_events_all_unnorm(phase, weights, nmax)


def z_n_binned_events(profile, n, total_variance=None):
    """Z^2_n statistic for pulse profiles from binned events

    See Bachetti+2021, arXiv:2012.11397

    Parameters
    ----------
    profile : array of floats
        The folded pulse profile (containing the number of
        photons falling in each pulse bin)
    n : int
        Number of harmonics, including the fundamental

    Other Parameters
    ----------------
    total_variance : float, optional, default None
        The sum of the variances of all the events folded into ``profile``.
        See :func:`~stingray.pulse.z_n_binned_events_all`.

    Returns
    -------
    z2_n : float
        The value of the statistic
    """
    _, all_zs = z_n_binned_events_all(profile, nmax=n, total_variance=total_variance)
    return all_zs[-1]


def z_n_gauss(profile, err, n):
    """Z^2_n statistic for normally-distributed profiles

    See Bachetti+2021, arXiv:2012.11397

    Parameters
    ----------
    profile : array of floats
        The folded pulse profile
    err : float
        The (assumed constant) uncertainty on the flux in each bin.
    n : int
        Number of harmonics, including the fundamental

    Returns
    -------
    z2_n : float
        The value of the statistic
    """
    _, all_zs = z_n_gauss_all(profile, err, nmax=n)
    return all_zs[-1]


def z_n_events(phase, n, weights=None):
    """Z^2_n statistics, a` la Buccheri+83, A&A, 128, 245, eq. 2.

    If ``weights`` are given, uses the weighted formulation of
    Kerr 2011, ApJ 732, 38 (see :func:`~stingray.pulse.z_n_events_all`).

    Parameters
    ----------
    phase : array of floats
        The phases of the events
    n : int, default 2
        Number of harmonics, including the fundamental

    Other Parameters
    ----------------
    weights : float or array of floats, optional, default None
        The weight of each event, e.g. the probability that it comes from the
        source. If None, all events have unit weight.

    Returns
    -------
    z2_n : float
        The Z^2_n statistic
    """
    ks, all_zs = z_n_events_all(phase, nmax=n, weights=weights)
    return all_zs[-1]


def z_n(data, n, datatype="events", err=None, weights=None, total_variance=None):
    """Z^2_n statistics, a` la Buccheri+83, A&A, 128, 245, eq. 2.

    If datatype is "binned" or "gauss", uses the formulation from
    Bachetti+2021, ApJ, arxiv:2012.11397. If datatype is "events" and
    ``weights`` are given, uses the weighted formulation from
    Kerr 2011, ApJ 732, 38.

    Parameters
    ----------
    data : array of floats
        Phase values or binned flux values
    n : int, default 2
        Number of harmonics, including the fundamental

    Other Parameters
    ----------------
    datatype : str
        The data type: "events" if phase values between 0 and 1,
        "binned" if folded pulse profile from photons, "gauss" if
        folded pulse profile with normally-distributed fluxes
    err : float
        The uncertainty on the pulse profile fluxes (required for
        datatype="gauss", ignored otherwise)
    weights : float or array of floats, optional, default None
        The weight of each event, e.g. the probability that it comes from the
        source (only for datatype="events")
    total_variance : float, optional, default None
        The sum of the variances of all the events folded into ``data``
        (only for datatype="binned"). See :func:`~stingray.pulse.z_n_binned_events_all`.

    Returns
    -------
    z2_n : float
        The Z^2_n statistics of the events.

    Examples
    --------
    Down-weighting events which are likely background increases the
    significance of a faint pulsation.

    >>> rng = np.random.default_rng(1)
    >>> source = rng.normal(0.5, 0.05, 200) % 1
    >>> background = rng.uniform(0, 1, 2000)
    >>> phase = np.concatenate([source, background])
    >>> weights = np.concatenate([np.full(200, 0.9), np.full(2000, 0.1)])
    >>> assert z_n(phase, n=2, weights=weights) > z_n(phase, n=2)
    """
    data = np.asanyarray(data)

    _check_weights_only_with_events(weights, datatype, total_variance=total_variance)
    if data.size == 0:
        return 0

    if datatype == "binned":
        return z_n_binned_events(data, n, total_variance=total_variance)
    elif datatype == "events":
        return z_n_events(data, n, weights=weights)
    elif datatype == "gauss":
        if err is None:
            raise ValueError("If datatype='gauss', you need to specify an uncertainty (err)")
        return z_n_gauss(data, n=n, err=err)

    raise ValueError(f"Unknown datatype requested for Z_n ({datatype})")


def _check_weights_only_with_events(weights, datatype, total_variance=None):
    """Raise if event weights or binned total_variance do not match ``datatype``.

    Examples
    --------
    >>> _check_weights_only_with_events(None, "binned")
    >>> _check_weights_only_with_events([1, 2], "events")
    >>> _check_weights_only_with_events([1, 2], "binned")
    Traceback (most recent call last):
    ...
    ValueError: weights can only be used with datatype='events' ...
    >>> _check_weights_only_with_events(None, "events", total_variance=10.0)
    Traceback (most recent call last):
    ...
    ValueError: total_variance can only be used with datatype='binned' ...
    """
    if weights is not None and datatype != "events":
        raise ValueError(
            "weights can only be used with datatype='events' (got "
            f"datatype='{datatype}'). For a profile folded from weighted events, "
            "pass total_variance=np.sum(weights**2) with datatype='binned'"
        )
    if total_variance is not None and datatype != "binned":
        raise ValueError(
            f"total_variance can only be used with datatype='binned' (got datatype='{datatype}')"
        )


def htest(data, nmax=20, datatype="binned", err=None, weights=None, total_variance=None):
    """htest-test statistic, a` la De Jager+89, A&A, 221, 180D, eq. 2.

    If datatype is "binned" or "gauss", uses the formulation from
    Bachetti+2021, ApJ, arxiv:2012.11397. If datatype is "events" and
    ``weights`` are given, it is the weighted H-test of Kerr 2011, ApJ 732,
    38, built on the weighted :math:`Z^2_n` (see
    :func:`~stingray.pulse.z_n_events_all`), with false-alarm probability given
    by :func:`~stingray.stats.htest_probability`.

    Parameters
    ----------
    data : array of floats
        Phase values or binned flux values
    nmax : int, default 20
        Maximum of harmonics for Z^2_n

    Other Parameters
    ----------------
    datatype : str
        The datatype of data: "events" if phase values between 0 and 1,
        "binned" if folded pulse profile from photons, "gauss" if
        folded pulse profile with normally-distributed fluxes
    err : float
        The uncertainty on the pulse profile fluxes (required for
        datatype="gauss", ignored otherwise)
    weights : float or array of floats, optional, default None
        The weight of each event, e.g. the probability that it comes from the
        source (only for datatype="events")
    total_variance : float, optional, default None
        The sum of the variances of all the events folded into ``data``
        (only for datatype="binned"). See :func:`~stingray.pulse.z_n_binned_events_all`.

    Returns
    -------
    M : int
        The best number of harmonics that describe the signal.
    htest : float
        The htest statistics of the events.

    Examples
    --------
    >>> rng = np.random.default_rng(3)
    >>> phase = np.concatenate([rng.normal(0.2, 0.02, 100) % 1, rng.uniform(0, 1, 1000)])
    >>> weights = np.concatenate([np.full(100, 0.8), np.full(1000, 0.2)])
    >>> m, h = htest(phase, nmax=20, datatype="events", weights=weights)
    >>> m_unw, h_unw = htest(phase, nmax=20, datatype="events")
    >>> assert h > h_unw
    """
    _check_weights_only_with_events(weights, datatype, total_variance=total_variance)

    if datatype == "binned":
        ks, zs = z_n_binned_events_all(data, nmax, total_variance=total_variance)
    elif datatype == "events":
        ks, zs = z_n_events_all(data, nmax, weights=weights)
    elif datatype == "gauss":
        if err is None:
            raise ValueError("If datatype='gauss', you need to specify an uncertainty (err)")
        ks, zs = z_n_gauss_all(data, nmax=nmax, err=err)
    else:
        raise ValueError(f"Unknown datatype requested for htest ({datatype})")

    Hs = zs - 4 * ks + 4
    bestidx = np.argmax(Hs)

    return ks[bestidx], Hs[bestidx]


def fftfit_fun(profile, template, amplitude, phase):
    """Function to be minimized for the FFTFIT method."""

    pass


def fftfit(prof, template=None, quick=False, sigma=None, use_bootstrap=False, **fftfit_kwargs):
    """Align a template to a pulse profile.

    Parameters
    ----------
    prof : array
        The pulse profile
    template : array, default None
        The template of the pulse used to perform the TOA calculation. If None,
        a simple sinusoid is used

    Other parameters
    ----------------
    sigma : float or array, default None
        Error on the profile, for each bin or the same for all bins. If None, use Poisson errors
        if all the values of the profile are non-negative integers. Otherwise, measure the noise
        from the scatter around the best-fit pulse. See :func:`stingray.pulse.fftfit.fftfit`
    use_bootstrap : bool
        Deprecated. It never had any effect
    **fftfit_kwargs : additional arguments, ignored

    Returns
    -------
    mean_amp, std_amp : floats
        Mean and standard deviation of the amplitude
    mean_phase, std_phase : floats
        Mean and standard deviation of the phase
    """
    if use_bootstrap:
        warnings.warn(
            "The use_bootstrap option never had any effect, and is deprecated. The errors from "
            "fftfit already take into account the noise in each bin.",
            DeprecationWarning,
            stacklevel=2,
        )
    return taylor_fftfit(prof, template, sigma=sigma)


def _plot_TOA_fit(
    profile, template, toa, mod=None, toaerr=None, additional_phase=0.0, show=True, period=1
):
    """Plot diagnostic information on the TOA."""
    import matplotlib.pyplot as plt
    from scipy.interpolate import interp1d
    import time

    phases = np.arange(0, 2, 1 / len(profile))
    profile = np.concatenate((profile, profile))
    template = np.concatenate((template, template))
    if mod is None:
        mod = interp1d(phases, template, fill_value="extrapolate")

    fig = plt.figure()
    plt.plot(phases, profile, drawstyle="steps-mid")
    fine_phases = np.linspace(0, 1, 1000)
    fine_phases_shifted = fine_phases - toa / period + additional_phase
    model = mod(fine_phases_shifted - np.floor(fine_phases_shifted))
    model = np.concatenate((model, model))
    plt.plot(np.linspace(0, 2, 2000), model)
    if toaerr is not None:
        plt.axvline((toa - toaerr) / period)
        plt.axvline((toa + toaerr) / period)
    plt.axvline(toa / period - 0.5 / len(profile), ls="--")
    plt.axvline(toa / period + 0.5 / len(profile), ls="--")
    timestamp = int(time.time())
    plt.savefig("{}.png".format(timestamp))
    if not show:
        plt.close(fig)


def get_TOA(
    prof,
    period,
    tstart,
    template=None,
    additional_phase=0,
    quick=False,
    debug=False,
    use_bootstrap=False,
    **fftfit_kwargs,
):
    """Calculate the Time-Of-Arrival of a pulse.

    Parameters
    ----------
    prof : array
        The pulse profile
    template : array, default None
        The template of the pulse used to perform the TOA calculation, if any.
        Otherwise use the default of fftfit
    tstart : float
        The time at the start of the pulse profile

    Other parameters
    ----------------
    use_bootstrap : bool
        Deprecated. It never had any effect
    sigma : float or array, default None
        Error on the profile, for each bin or the same for all bins. See
        :func:`stingray.pulse.pulsar.fftfit` for what happens if it is not given

    Returns
    -------
    toa, toastd : floats
        Mean and standard deviation of the TOA. NaN if there is no clear pulse
    """
    nbin = len(prof)

    ph = np.arange(0, 1, 1 / nbin)
    if template is None:
        template = np.cos(2 * np.pi * ph)

    mean_amp, std_amp, phase_res, phase_res_err = fftfit(
        prof, template=template, quick=quick, use_bootstrap=use_bootstrap, **fftfit_kwargs
    )
    phase_res = phase_res + additional_phase
    phase_res = phase_res - np.floor(phase_res)

    toa = tstart + phase_res * period
    toaerr = phase_res_err * period

    if debug:
        _plot_TOA_fit(
            prof,
            template,
            toa - tstart,
            toaerr=toaerr,
            additional_phase=additional_phase,
            period=period,
        )

    return toa, toaerr


def load_and_prepare_TOAs(mjds, ephem="DE421"):
    """Prepare times as PINT time-of-arrival (TOA) objects.

    The times are taken as already corrected to the solar-system barycentre
    (the centre of mass of the Solar System), in the barycentric dynamical
    time scale (TDB). PINT, the optional pulsar-timing package, then fills in
    the TDB times and the position of the observatory with respect to the
    barycentre (zero here, as the times are already barycentred), using the
    JPL planetary ephemeris ``ephem``.

    Parameters
    ----------
    mjds : array of floats
        Times in Modified Julian Days (MJD), in TDB at the barycentre. They
        are stored in double precision, which resolves about a microsecond.
    ephem : str
        Name of the JPL planetary ephemeris, as understood by PINT (e.g.
        ``"DE405"`` or ``"DE421"``). Default ``"DE421"``.

    Returns
    -------
    toalist : ``pint.toa.TOAs``
        PINT object with one TOA per input time. Its table has the columns
        ``tdb`` and ``ssb_obs_pos``.

    Raises
    ------
    ImportError
        If the optional dependency PINT is not installed.
    """
    from . import HAS_PINT, toa

    if not HAS_PINT:
        raise ImportError(
            "You need the optional dependency PINT to use this "
            "functionality: github.com/nanograv/pint"
        )

    toalist = [None] * len(mjds)
    for i, m in enumerate(mjds):
        toalist[i] = toa.TOA(m, obs="Barycenter", scale="tdb")

    toalist = toa.TOAs(toalist=toalist)
    if "tdb" not in toalist.table.colnames:
        toalist.compute_TDBs(ephem=ephem)
    if "ssb_obs_pos" not in toalist.table.colnames:
        toalist.compute_posvels(ephem, False)
    return toalist


def _load_and_prepare_TOAs(mjds, ephem="DE421"):
    """Old private name of :func:`load_and_prepare_TOAs`, kept for a while.

    Emits a DeprecationWarning. Use :func:`load_and_prepare_TOAs` instead.
    """
    warnings.warn(
        "_load_and_prepare_TOAs is deprecated; use load_and_prepare_TOAs instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return load_and_prepare_TOAs(mjds, ephem=ephem)


def _orbit_size(model):
    """Orbital period (s), projected semi-major axis (light-seconds) and eccentricity.

    ``model`` is a PINT timing model. Returns None if it has no orbit.
    """

    def value(name):
        return float(getattr(getattr(model, name, None), "value", None) or 0)

    if value("PB"):
        period = value("PB") * 86400
    elif value("FB0"):
        period = 1 / value("FB0")
    else:
        return None

    ecc = max(value("ECC"), np.hypot(value("EPS1"), value("EPS2")))
    return abs(period), abs(value("A1")), min(ecc, 0.99)


def _interpolate_delay(model, mjdstart, mjdstop, ntimes=None, ephem="DE421", precision=1e-7):
    """Smooth curve through the delays that PINT calculates at regular intervals.

    The interval is chosen from the size of the orbit. Then, the curve is compared with PINT
    halfway between the points and, if it is not precise enough, the points are doubled.

    Parameters
    ----------
    model : ``pint.models.TimingModel``
        Timing model
    mjdstart, mjdstop : float
        Start and end of the time interval

    Other Parameters
    ----------------
    ntimes : int
        Number of points. If None, it is chosen automatically
    ephem : str
        Name of the JPL planetary ephemeris
    precision : float
        Desired error on the delay, in seconds. If it is 10 times larger, there is a warning

    Returns
    -------
    delay_fun : :class:`scipy.interpolate.CubicSpline`
        The delay in seconds, at a given time in seconds from ``mjdstart``
    """
    from scipy.interpolate import CubicSpline

    def pint_delay(times):
        toas = load_and_prepare_TOAs(times / 86400 + mjdstart, ephem=ephem)
        return np.asarray(model.delay(toas).to_value("s"), dtype=float)

    length = float(mjdstop - mjdstart) * 86400
    n_attempts = 1
    if ntimes is None:
        n_attempts = 4
        ntimes = 100
        orbit = _orbit_size(model)
        if orbit is not None and orbit[1] > 0:
            period, asini, ecc = orbit
            # The error of a cubic spline through a sinusoid of amplitude A is
            # A (2 pi step / period)^4 * 5 / 384. Eccentric orbits are faster at periastron.
            step = (0.3 * precision * 384 / 5 / asini) ** 0.25 * period / (2 * np.pi)
            step *= (1 - ecc) ** 1.5
            ntimes = int(np.clip(length / step + 2, ntimes, MAX_ORBIT_POINTS))

    for _ in range(n_attempts):
        times = np.linspace(0, length, ntimes)
        delay_fun = CubicSpline(times, pint_delay(times))
        halfway = (times[1:] + times[:-1]) / 2
        halfway = halfway[:: max(1, halfway.size // 1000)]
        error = np.max(np.abs(delay_fun(halfway) - pint_delay(halfway)))
        if error <= precision or 2 * ntimes > MAX_ORBIT_POINTS:
            break
        ntimes *= 2

    # Small excesses do not matter: MJDs in double precision only resolve 0.6 microseconds
    if error > 10 * precision:
        warnings.warn(
            f"The orbital delays are only precise to {error:.1g} s. "
            "Use a shorter time interval, or more points (``ntimes``)."
        )
    return delay_fun


def get_orbital_correction_from_ephemeris_file(
    mjdstart, mjdstop, parfile, ntimes=None, ephem="DE421", return_pint_model=False
):
    """Get a correction for orbital motion from pulsar parameter file.

    PINT is slow for many photons. So, we use it to calculate the orbital delay at regular
    intervals, and draw a smooth curve through these points. By default, the number of points
    is chosen so that the error on the delay is about 0.1 microseconds or less. If the error is
    larger than 1 microsecond, there is a warning.

    Parameters
    ----------
    mjdstart, mjdstop : float
        Start and end of the time interval where we want the orbital solution
    parfile : str
        Any parameter file understood by PINT (Tempo or Tempo2 format)

    Other parameters
    ----------------
    ntimes : int
        Number of points where the delay is calculated with PINT. By default, it is chosen
        from the length of the time interval and the size of the orbit (at most 200000). This
        can take up to about a minute, for long intervals and short orbits.
    ephem : str
        Name of the JPL planetary ephemeris used by PINT. Default ``"DE421"``.
    return_pint_model : bool
        If True, also return the PINT timing model.

    Returns
    -------
    correction_sec : function
        Function that accepts in input an array of times in seconds and a
        floating-point MJDref value, and returns the deorbited times
    correction_mjd : function
        Function that accepts times in MJDs and returns the deorbited times.
        MJDs in double precision only resolve about 0.6 microseconds: use
        ``correction_sec`` for the best precision.
    model : ``pint.models.TimingModel``
        The timing model. Only if ``return_pint_model`` is True.
    """
    from . import HAS_PINT, get_model

    if not HAS_PINT:
        raise ImportError(
            "You need the optional dependency PINT to use this "
            "functionality: github.com/nanograv/pint"
        )

    simon("Assuming events are already referred to the solar system barycenter (timescale is TDB)")

    m = get_model(parfile)
    delay_fun = _interpolate_delay(m, mjdstart, mjdstop, ntimes=ntimes, ephem=ephem)
    last = delay_fun.x[-1]

    def delay(times, mjds):
        """Delay in seconds. ``times`` are in seconds from ``mjdstart``."""
        times = np.asarray(times, dtype=float)
        inside = np.clip(times, 0, last)
        # Allow for the rounding of the MJDs
        bad = np.abs(times - inside) > 2e-6
        if np.any(bad):
            warnings.warn(f"Some points are outside the interpolation range: {mjds[bad]}")
        # Outside the range, a straight line: the smooth curve would diverge.
        return delay_fun(inside) + delay_fun(inside, 1) * (times - inside)

    def correction_mjd(mjds):
        """Get the orbital correction.

        Parameters
        ----------
        mjds : array-like
            The input times in MJD

        Returns
        -------
        mjds: Corrected times in MJD
        """
        mjds = np.asarray(mjds)
        return mjds - delay((mjds - mjdstart) * 86400, mjds) / 86400

    def correction_sec(times, mjdref):
        """Get the orbital correction.

        Parameters
        ----------
        times : array-like
            The input times in seconds of Mission Elapsed Time (MET)
        mjdref : float
            MJDREF, reference MJD for the mission

        Returns
        -------
        mets: array-like
            Corrected times in MET seconds
        """
        times = np.asarray(times)
        # Subtract the delay in seconds, and not in MJD, to avoid rounding errors
        return times - delay(times - (mjdstart - mjdref) * 86400, times / 86400 + mjdref)

    retvals = [correction_sec, correction_mjd]
    if return_pint_model:
        retvals.append(m)
    return retvals
