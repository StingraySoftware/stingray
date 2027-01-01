import copy
import warnings
from collections.abc import Iterable, Iterator, Generator
from typing import NamedTuple

import numpy as np
import scipy

from stingray.exceptions import StingrayError
from stingray.utils import rebin_data, rebin_data_log, simon

from .base import StingrayObject
from .events import EventList, _check_events_not_empty
from .gti import cross_two_gtis, time_intervals_from_gtis
from .lightcurve import Lightcurve
from .fourier import avg_cs_from_iterables, error_on_averaged_cross_spectrum
from .fourier import avg_cs_from_timeseries, _unnormalized_noise_level, FT_METHODS
from .fourier import normalize_periodograms
from .fourier import get_flux_iterable_from_segments
from .fourier import get_rms_from_unnorm_periodogram
from .fourier import intrinsic_coherence, raw_coherence, _mean_conversion_factor
from .power_colors import power_color


__all__ = [
    "Crossspectrum",
    "AveragedCrossspectrum",
    "DynamicalCrossspectrum",
    "cospectra_pvalue",
    "cross_detector_spectral_matrix",
    "CrossDetectorSpectralMatrix",
    "get_flux_generator",
    "crossspectrum_from_time_array",
    "crossspectrum_from_events",
    "crossspectrum_from_lightcurve",
    "crossspectrum_from_timeseries",
    "crossspectrum_from_lc_iterable",
]


def get_flux_generator(data, segment_size, dt=None):
    """Get a flux generator from different segments of a data object

    It is just a wrapper around
    ``stingray.fourier.get_flux_iterable_from_segments``, providing
    this method with the information it needs to create the iterables,
    starting from an event list or a light curve.

    Only accepts :class:`~stingray.Lightcurve` and
    :class:`~stingray.events.EventList` objects.

    Parameters
    ----------
    data : :class:`~stingray.Lightcurve` or :class:`~stingray.events.EventList`
        Input data
    segment_size : float
        Segment size in seconds

    Other parameters
    ----------------
    dt : float, default None
        Sampling time of the output flux iterables. Required if input data
        is an event list, otherwise the light curve sampling time is selected.

    Returns
    -------
    flux_iterable : ``generator``
        Generator of flux arrays.

    Examples
    --------
    >>> mean = 256
    >>> length = 128
    >>> times = np.sort(np.random.uniform(0, length, int(mean * length)))
    >>> events = EventList(time=times, gti=[[0, length]])
    >>> dt = 0.125
    >>> segment_size = 4

    Create a light curve
    >>> lc = events.to_lc(dt=dt)

    Create a light curve with a different error distribution
    >>> lc_renorm = copy.deepcopy(lc)
    >>> lc_renorm.counts = lc.counts / mean
    >>> lc_renorm.counts_err = lc.counts_err / mean
    >>> lc_renorm.err_dist = "gauss"

    Create an iterable from events, forgetting ``dt``. Should fail
    >>> get_flux_generator(events, segment_size, dt=None)
    Traceback (most recent call last):
    ...
    ValueError: If data is an EventList, you need to specify...

    Create an iterable from events
    >>> iter_ev = get_flux_generator(events, segment_size, dt=dt)

    Create an iterable from the light curve
    >>> iter_lc = get_flux_generator(lc, segment_size, dt=dt)

    Create an iterable from the non-poisson light curve
    >>> iter_lc_nonpois = get_flux_generator(lc_renorm, segment_size, dt=dt)

    Verify that they are equivalent
    >>> for l1, l2 in zip(iter_ev, iter_lc): assert np.allclose(l1, l2)

    Note that the iterable for non-Poissonian light curves also returns the uncertainty
    >>> for l1, (l2, l2e) in zip(iter_lc, iter_lc_nonpois): assert np.allclose(l1, l2 * mean)

    """
    times = data.time
    gti = data.gti

    counts = err = None
    if isinstance(data, Lightcurve):
        counts = data.counts
        N = counts.size
        err = data._gaussian_counts_err()
    elif isinstance(data, EventList):
        if dt is None:
            raise ValueError("If data is an EventList, you need to specify the bin time dt")
        N = int(np.rint(segment_size / dt))

    flux_iterable = get_flux_iterable_from_segments(
        times, gti, segment_size, N, fluxes=counts, errors=err
    )
    return flux_iterable


class CrossDetectorSpectralMatrix(NamedTuple):
    """Cross-spectral matrix of two energy bands, built by crossing two detectors.

    Output of :func:`cross_detector_spectral_matrix`.

    Attributes
    ----------
    freq : `np.ndarray`
        Frequencies, Hz.
    power1, power2 : `np.ndarray`
        Cospectra between the detectors in band 1 and band 2, :math:`S_{11}` and
        :math:`S_{22}`.
    cross_power : `np.ndarray`
        Cross spectrum between the bands, averaged over the two ways of pairing the
        detectors, :math:`S_{12}`.
    auto_powers : tuple of `np.ndarray`
        Power spectra of band 1 in detector 1 and 2, then of band 2 in detector 1 and 2.
        They contain the Poisson level; the uncertainties need them.
    m : int
        Number of averaged segments.
    norm : str
        Normalisation of all the entries.
    same_detector_cross : tuple of `np.ndarray`
        Cross spectra of band 1 and band 2 within detector 1 and within detector 2. Dead
        time makes the noise of the two bands correlated in the same detector; the
        uncertainties need them in that case.
    """

    freq: np.ndarray
    power1: np.ndarray
    power2: np.ndarray
    cross_power: np.ndarray
    auto_powers: tuple
    m: int
    norm: str
    same_detector_cross: tuple


def cross_detector_spectral_matrix(
    band1_det1, band2_det1, band1_det2, band2_det2, segment_size, norm="frac", **kwargs
):
    r"""Cross-spectral matrix of two energy bands, built by crossing two detectors.

    Two detectors observing the same source see the same variability, but their Poisson
    noise is independent. Crossing them gives every entry of the matrix without a noise
    level:

    .. math::

        S_{11} = {\rm Re}\langle A_1^* B_1\rangle, \qquad
        S_{22} = {\rm Re}\langle A_2^* B_2\rangle, \qquad
        S_{12} = \langle A_1^* B_2 + B_1^* A_2\rangle / 2,

    where :math:`A` and :math:`B` are the Fourier amplitudes of the two detectors and the
    subscript is the energy band. This extends the cospectrum of Bachetti et al. 2015 to
    the whole matrix. Pass ``power1``, ``power2``, ``cross_power``, ``auto_powers`` and
    ``m`` of the result (averaged over frequency, if needed, multiplying ``m`` by the
    number of frequencies) to :func:`stingray.fourier.cross_detector_coherence`, and
    ``same_detector_cross`` (averaged in the same way) if the detectors have dead time.

    Parameters
    ----------
    band1_det1, band2_det1 : `stingray.EventList` or `stingray.Lightcurve`
        The two energy bands seen by the first detector.
    band1_det2, band2_det2 : `stingray.EventList` or `stingray.Lightcurve`
        The same two bands seen by the second detector.
    segment_size : float
        Length of each Fourier segment, s.

    Other Parameters
    ----------------
    norm : str, default 'frac'
        Normalisation of the entries. Keep ``'frac'`` unless the two detectors have the
        same count rate in each band: in the other normalisations the two terms of
        :math:`S_{12}` are scaled differently when the detectors have different spectral
        responses.
    **kwargs : dict
        Passed to :class:`AveragedCrossspectrum`; ``dt`` is required for event lists.

    Returns
    -------
    matrix : `CrossDetectorSpectralMatrix`
    """
    options = dict(segment_size=segment_size, norm=norm, silent=True, **kwargs)
    diag1 = AveragedCrossspectrum(band1_det1, band1_det2, **options)
    diag2 = AveragedCrossspectrum(band2_det1, band2_det2, **options)
    off_a = AveragedCrossspectrum(band1_det1, band2_det2, **options)
    off_b = AveragedCrossspectrum(band1_det2, band2_det1, **options)
    same_a = AveragedCrossspectrum(band1_det1, band2_det1, **options)
    same_b = AveragedCrossspectrum(band1_det2, band2_det2, **options)

    return CrossDetectorSpectralMatrix(
        freq=diag1.freq,
        power1=diag1.power.real,
        power2=diag2.power.real,
        cross_power=0.5 * (off_a.power + off_b.power),
        auto_powers=(diag1.pds1.power, diag1.pds2.power, diag2.pds1.power, diag2.pds2.power),
        m=diag1.m,
        norm=norm,
        same_detector_cross=(same_a.power, same_b.power),
    )


def _averaged_cospectra_cdf(xcoord, n):
    """
    Function calculating the cumulative distribution function for
    averaged cospectra, Equation 19 of Huppenkothen & Bachetti (2018).

    Parameters
    ----------
    xcoord : float or iterable
        The cospectral power for which to calculate the CDF.

    n : int
        The number of averaged cospectra

    Returns
    -------
    cdf : float
        The value of the CDF at `xcoord` for `n` averaged cospectra
    """
    import scipy.special
    from scipy.special import factorial

    if np.size(xcoord) == 1:
        xcoord = [xcoord]

    cdf = np.zeros_like(xcoord)

    for i, x in enumerate(xcoord):
        prefac_bottom1 = factorial(n - 1)
        for j in range(n):
            prefac_top = factorial(n - 1 + j)
            prefac_bottom2 = factorial(n - 1 - j) * factorial(j)
            prefac_bottom3 = 2.0 ** (n + j)

            prefac = prefac_top / (prefac_bottom1 * prefac_bottom2 * prefac_bottom3)

            gf = -j + n

            first_fac = scipy.special.gamma(gf)
            if x >= 0:
                second_fac = scipy.special.gammaincc(gf, n * x) * first_fac
                fac = 2.0 * first_fac - second_fac
            else:
                fac = scipy.special.gammaincc(gf, -n * x) * first_fac

            cdf[i] += prefac * fac
        if np.size(xcoord) == 1:
            return cdf[i]

    return cdf


def cospectra_pvalue(power, nspec):
    """
    This function computes the single-trial p-value that the power was
    observed under the null hypothesis that there is no signal in
    the data.

    Important: the underlying assumption that make this calculation valid
    is that the powers in the cross spectrum follow a Laplace distribution,
    and this requires that:

    1. the co-spectrum is normalized according to [Leahy 1983]_
    2. there is only white noise in the light curve. That is, there is no
       aperiodic variability that would change the overall shape of the power
       spectrum.

    Also note that the p-value is for a *single trial*, i.e. the power
    currently being tested. If more than one power or more than one power
    spectrum are being tested, the resulting p-value must be corrected for the
    number of trials (Bonferroni correction).

    Mathematical formulation in [Huppenkothen 2017]_.

    Parameters
    ----------
    power :  float
        The squared Fourier amplitude of a spectrum to be evaluated

    nspec : int
        The number of spectra or frequency bins averaged in ``power``.
        This matters because averaging spectra or frequency bins increases
        the signal-to-noise ratio, i.e. makes the statistical distributions
        of the noise narrower, such that a smaller power might be very
        significant in averaged spectra even though it would not be in a single
        cross spectrum.

    Returns
    -------
    pval : float
        The classical p-value of the observed power being consistent with
        the null hypothesis of white noise

    References
    ----------

    * .. [Leahy 1983] https://scixplorer.org/abs/1983ApJ...266..160L/abstract
    * .. [Huppenkothen 2017] https://scixplorer.org/abs/2018ApJS..236...13H

    """
    import scipy.stats

    if not np.all(np.isfinite(power)):
        raise ValueError("power must be a finite floating point number!")

    # if power < 0:
    #    raise ValueError("power must be a positive real number!")

    if not np.isfinite(nspec):
        raise ValueError("nspec must be a finite integer number")

    if not np.isclose(nspec % 1, 0):
        raise ValueError("nspec must be an integer number!")

    if nspec < 1:
        raise ValueError("nspec must be larger or equal to 1")

    elif nspec == 1:
        lapl = scipy.stats.laplace(0, 1)
        pval = lapl.sf(power)

    elif nspec > 50:
        exp_sigma = np.sqrt(2) / np.sqrt(nspec)
        gauss = scipy.stats.norm(0, exp_sigma)
        pval = gauss.sf(power)

    else:
        pval = 1.0 - _averaged_cospectra_cdf(power, nspec)

    return pval


class Crossspectrum(StingrayObject):
    """
    Make a cross spectrum from a (binned) light curve.
    You can also make an empty :class:`~stingray.Crossspectrum` object to populate with your
    own Fourier-transformed data (this can sometimes be useful when making
    binned power spectra). Stingray uses the scipy.fft standards for the sign
    of the Nyquist frequency.

    Parameters
    ----------
    data1: :class:`stingray.Lightcurve` or :class:`stingray.events.EventList`, optional, default ``None``
        The dataset for the first channel/band of interest.

    data2: :class:`stingray.Lightcurve` or :class:`stingray.events.EventList`, optional, default ``None``
        The dataset for the second, or "reference", band.

    norm: {``frac``, ``abs``, ``leahy``, ``none``}, default ``none``
        The normalization of the (real part of the) cross spectrum.

    power_type: string, optional, default ``real``
        Parameter to choose among complete, real part and magnitude of the cross spectrum.

    fullspec: boolean, optional, default ``False``
        If False, keep only the positive frequencies, or if True, keep all of them .

    Other Parameters
    ----------------
    gti: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
        Good Time intervals. Defaults to the common GTIs from the two input
        objects. Could throw errors if these GTIs have overlaps with the input
        :class:`~stingray.Lightcurve` GTIs! If you're getting errors regarding your GTIs, don't
        use this and only give GTIs to the :class:`~stingray.Lightcurve` objects before making
        the cross spectrum.

    dt: float
        The time resolution of the light curve. Only needed when constructing
        light curves in the case where ``data1``, ``data2`` are
        :class:`~stingray.events.EventList` objects

    skip_checks: bool
        Skip initial checks, for speed or other reasons (you need to trust your
        inputs!)

    channels_overlap: bool, default False
        If True, the reference band contains all the photons of the subject band.
        This happens, for example, when calculating covariance spectra (see, e.g.,
        the docs for ``CovarianceSpectrum``). This will generally be false in a
        single cross spectrum.

    ft_method : str, default "fft"
        How to Fourier-transform each segment. "fft" bins the events (or uses
        the light curve as it is) and uses the FFT; "nufft" uses the non-uniform
        FFT of the unbinned events, which requires the optional ``finufft``
        package. Only available for :class:`EventList` inputs.
        Not available yet for :class:`~stingray.DynamicalPowerspectrum`,
        :class:`~stingray.DynamicalCrossspectrum` or the variability spectra in
        ``stingray.varenergyspectrum`` (e.g. :class:`~stingray.varenergyspectrum.LagSpectrum`,
        :class:`~stingray.varenergyspectrum.RmsSpectrum`), which always bin the events.

    Attributes
    ----------
    freq: numpy.ndarray
        The array of mid-bin frequencies that the Fourier transform samples

    power: numpy.ndarray
        The array of cross spectra (complex numbers)

    power_err: numpy.ndarray
        The uncertainties of ``power``.
        An approximation for each bin given by ``power_err= power/sqrt(m)``.
        Where ``m`` is the number of power averaged in each bin (by frequency
        binning, or averaging more than one spectra). Note that for a single
        realization (``m=1``) the error is equal to the power.

    df: float
        The frequency resolution

    m: int
        The number of averaged cross-spectra amplitudes in each bin.

    n: int
        The number of data points/time bins in one segment of the light
        curves.

    k: array of int
        The rebinning scheme if the object has been rebinned otherwise is set to 1.

    nphots1: float
        The total number of photons in light curve 1

    nphots2: float
        The total number of photons in light curve 2

    ft_method: str
        How the spectrum was calculated: "fft" if the events were binned (or
        the input was a light curve), "nufft" if they were not.

    """

    main_array_attr = "freq"
    type = "crossspectrum"

    def __init__(
        self,
        data1=None,
        data2=None,
        norm="frac",
        gti=None,
        *,
        power_type="all",
        dt=None,
        fullspec=False,
        skip_checks=False,
        save_all=False,
        channels_overlap=False,
        ft_method="fft",
    ):
        self._type = None
        self.channels_overlap = channels_overlap
        empty = data1 is None and data2 is None
        good_input = not empty

        if not skip_checks:
            good_input = self.initial_checks(
                data1=data1,
                data2=data2,
                norm=norm,
                gti=gti,
                power_type=power_type,
                dt=dt,
                fullspec=fullspec,
            )

        self.dt = dt
        norm = norm.lower()
        self.norm = norm
        self.k = 1

        if empty or not good_input:
            return self._initialize_empty()

        return self._initialize_from_any_input(
            data1,
            data2,
            dt=dt,
            norm=norm,
            power_type=power_type,
            fullspec=fullspec,
            gti=gti,
            save_all=save_all,
            ft_method=ft_method,
        )

    def initial_checks(
        self,
        data1=None,
        data2=None,
        norm="frac",
        gti=None,
        segment_size=None,
        power_type="real",
        dt=None,
        fullspec=False,
    ):
        """Run initial checks on the input.

        Returns True if checks are passed, False if they are not.

        Raises various errors for different bad inputs

        Examples
        --------
        >>> times = np.arange(0, 10)
        >>> counts = np.random.poisson(100, 10)
        >>> lc1 = Lightcurve(times, counts, skip_checks=True)
        >>> lc2 = Lightcurve(times, counts, skip_checks=True)
        >>> ev1 = EventList(times)
        >>> ev2 = EventList(times)
        >>> c = Crossspectrum()
        >>> ac = AveragedCrossspectrum()

        If norm is not a string, raise a TypeError
        >>> Crossspectrum.initial_checks(c, norm=1)
        Traceback (most recent call last):
        ...
        TypeError: norm must be a string...

        If ``norm`` is not one of the valid norms, raise a ValueError
        >>> Crossspectrum.initial_checks(c, norm="blabla")
        Traceback (most recent call last):
        ...
        ValueError: norm must be 'frac'...

        If ``power_type`` is not one of the valid norms, raise a ValueError
        >>> Crossspectrum.initial_checks(c, power_type="blabla")
        Traceback (most recent call last):
        ...
        ValueError: ``power_type`` not recognized!

        If the user passes only one light curve, raise a ValueError

        >>> Crossspectrum.initial_checks(c, data1=lc1, data2=None)
        Traceback (most recent call last):
        ...
        ValueError: You can't do a cross spectrum...

        If the user passes an event list without dt, raise a ValueError

        >>> Crossspectrum.initial_checks(c, data1=ev1, data2=ev2, dt=None)
        Traceback (most recent call last):
        ...
        ValueError: If using event lists, please specify...
        """
        if isinstance(norm, str) is False:
            raise TypeError("norm must be a string")

        if norm.lower() not in ["frac", "abs", "leahy", "none"]:
            raise ValueError("norm must be 'frac', 'abs', 'leahy', or 'none'!")

        if power_type not in ["all", "absolute", "real"]:
            raise ValueError("``power_type`` not recognized!")

        # check if input data is a Lightcurve object, if not make one or
        # make an empty Crossspectrum object if lc1 == ``None`` or lc2 == ``None``

        if data1 is None or data2 is None:
            if data1 is not None or data2 is not None:
                raise ValueError("You can't do a cross spectrum with just one light curve!")
            else:
                return False

        dt_is_invalid = (dt is None) or (dt <= np.finfo(float).resolution)

        if segment_size is None:
            # checks to be run for non-averaged spectra
            if gti is not None and len(gti) > 1:
                raise TypeError("Non-averaged cross spectra need a single GTI")

        if type(data1) != type(data2):
            raise TypeError("Input data have to be of the same kind")

        if isinstance(data1, EventList):
            if dt_is_invalid:
                raise ValueError(
                    "If using event lists, please specify the bin time to generate lightcurves."
                )
        elif isinstance(data1, Lightcurve):
            # If dt differs slightly, its propagated error must not be more than
            # 1/100th of the bin
            if not np.isclose(data1.dt, data2.dt, rtol=0.01 * data1.dt / data1.tseg):
                raise StingrayError("Light curves do not have same time binning dt.")

            if data1.tseg != data2.tseg:
                simon(
                    "Lightcurves do not have same tseg. This means that the data"
                    "from the two channels are not completely in sync. This "
                    "might or might not be an issue. Keep an eye on it."
                )
        elif isinstance(data1, (list, tuple)):
            if not isinstance(data1[0], Lightcurve) or not isinstance(data2[0], Lightcurve):
                raise TypeError("Inputs lists have to contain light curve objects")
        elif isinstance(data1, (Generator, Iterator)):
            pass
        else:
            raise TypeError("Input data are invalid")

        return True

    def rebin(self, df=None, f=None, method="mean"):
        """
        Rebin the cross spectrum to a new frequency resolution ``df``.

        Parameters
        ----------
        df: float
            The new frequency resolution

        Other Parameters
        ----------------
        f: float
            the rebin factor. If specified, it substitutes df with ``f*self.df``

        Returns
        -------
        bin_cs = :class:`~stingray.Crossspectrum` (or one of its subclasses) object
            The newly binned cross spectrum or power spectrum.
            Note: this object will be of the same type as the object
            that called this method. For example, if this method is called
            from :class:`~stingray.AveragedPowerspectrum`, it will return an object of class
            :class:`~stingray.AveragedPowerspectrum`, too.
        """

        if f is None and df is None:
            raise ValueError("You need to specify at least one between f and df")
        elif f is not None:
            df = f * self.df

        if method not in ["sum", "mean", "avg", "average", "arithmetic mean"]:
            raise ValueError(
                "Method for summing or averaging not recognized. Please enter either 'sum' or 'mean'."
            )

        has_array_m = np.size(self.m) > 1
        if has_array_m:
            m = np.asanyarray(self.m)
            _, bin_m, _, _ = rebin_data(self.freq, m, df, method="sum", dx=self.df)

        if has_array_m and method != "sum":

            def _rebin_attr(values, err=None):
                weighted_err = None if err is None else m * err
                bf, bv, berr, step = rebin_data(
                    self.freq, m * values, df, yerr=weighted_err, method="sum", dx=self.df
                )
                with np.errstate(invalid="ignore", divide="ignore"):
                    bv = bv / bin_m
                    berr = berr / bin_m
                return bf, bv, berr, step

        else:

            def _rebin_attr(values, err=None):
                return rebin_data(self.freq, values, df, yerr=err, method=method, dx=self.df)

        # rebin cross spectrum to new resolution
        binfreq, bincs, binerr, step_size = _rebin_attr(self.power, self.power_err)
        # make an empty cross spectrum object
        # note: syntax deliberate to work with subclass Powerspectrum
        bin_cs = copy.copy(self)

        # store the binned periodogram in the new object
        bin_cs.freq = binfreq
        bin_cs.power = bincs
        bin_cs.df = df
        bin_cs.power_err = binerr

        if hasattr(self, "unnorm_power") and self.unnorm_power is not None:
            unnorm_power_err = None
            if hasattr(self, "unnorm_power_err") and self.unnorm_power_err is not None:
                unnorm_power_err = self.unnorm_power_err

            _, binpower_unnorm, binpower_err_unnorm, _ = _rebin_attr(
                self.unnorm_power, unnorm_power_err
            )

            if hasattr(self, "unnorm_power_err") and self.unnorm_power_err is not None:
                bin_cs.unnorm_power_err = binpower_err_unnorm

            bin_cs.unnorm_power = binpower_unnorm

        if hasattr(self, "cs_all"):
            bin_cs.cs_all = [_rebin_attr(c)[1] for c in self.cs_all]
        if hasattr(self, "pds1"):
            bin_cs.pds1 = self.pds1.rebin(df=df, f=f, method=method)
        if hasattr(self, "pds2"):
            bin_cs.pds2 = self.pds2.rebin(df=df, f=f, method=method)

        if has_array_m:
            bin_m_rounded = np.rint(bin_m)
            if np.issubdtype(m.dtype, np.integer):
                bin_m_rounded = bin_m_rounded.astype(int)
            bin_cs.m = bin_m_rounded
        else:
            bin_cs.m = np.rint(step_size * self.m)

        return bin_cs

    def to_norm(self, norm, inplace=False):
        """Convert Cross spectrum to new normalization.

        Parameters
        ----------
        norm : str
            The new normalization of the spectrum

        Other parameters
        ----------------
        inplace: bool, default False
            If True, change the current instance. Otherwise, return a new one

        Returns
        -------
        new_spec : object, same class as input
            The new, normalized, spectrum.
        """
        if norm == self.norm:
            return copy.deepcopy(self)

        variance1 = variance2 = variance = None
        if self.type == "powerspectrum":
            # This is the case for Powerspectrum
            mean = mean1 = mean2 = self.nphots / self.n
            if hasattr(self, "err_dist") and self.err_dist != "poisson":
                variance = self.variance
            nph = self.nphots
        else:
            nph = np.sqrt(np.abs(self.nphots1 * self.nphots2))
            mean1 = self.nphots1 / self.n
            mean2 = self.nphots2 / self.n
            mean = nph / self.n
            if hasattr(self, "err_dist") and self.err_dist != "poisson":
                variance1 = self.variance1
                variance2 = self.variance2
                variance = np.sqrt(self.variance1 * self.variance2)

        if inplace:
            new_spec = self
        else:
            new_spec = copy.deepcopy(self)

        power_type = "all"
        if hasattr(self, "power_type"):
            power_type = self.power_type

        for attr in ["power", "power_err"]:
            unnorm_attr = "unnorm_" + attr
            if not hasattr(self, unnorm_attr) or getattr(self, unnorm_attr) is None:
                continue
            power = normalize_periodograms(
                getattr(self, unnorm_attr),
                self.dt,
                self.n,
                mean,
                n_ph=nph,
                variance=variance,
                norm=norm,
                power_type=power_type,
            )
            setattr(new_spec, attr, power)
            new_spec.norm = norm
            if hasattr(self, "pds1"):
                p1 = normalize_periodograms(
                    getattr(self.pds1, unnorm_attr),
                    self.dt,
                    self.n,
                    mean1,
                    n_ph=self.nphots1,
                    variance=variance1,
                    norm=norm,
                    power_type=power_type,
                )
                setattr(new_spec.pds1, attr, p1)
                p2 = normalize_periodograms(
                    getattr(self.pds2, unnorm_attr),
                    self.dt,
                    self.n,
                    mean2,
                    n_ph=self.nphots2,
                    variance=variance2,
                    norm=norm,
                    power_type=power_type,
                )
                setattr(new_spec.pds2, attr, p2)
                new_spec.pds1.norm = new_spec.pds2.norm = norm

        return new_spec

    def _normalize_crossspectrum(self, unnorm_power):
        """
        Normalize the real part of the cross spectrum to Leahy, absolute rms^2,
        fractional rms^2 normalization, or not at all.

        Parameters
        ----------
        unnorm_power: numpy.ndarray
            The unnormalized cross spectrum.

        Returns
        -------
        power: numpy.nd.array
            The normalized co-spectrum (real part of the cross spectrum). For
            'none' normalization, imaginary part is returned as well.
        """

        nph = np.sqrt(np.abs(self.nphots1 * self.nphots2))
        mean = nph / self.n
        variance = None
        if self.err_dist != "poisson":
            variance = np.sqrt(self.variance1 * self.variance2)
        return normalize_periodograms(
            unnorm_power,
            self.dt,
            self.n,
            mean,
            n_ph=nph,
            variance=variance,
            norm=self.norm,
            power_type=self.power_type,
        )

    def rebin_log(self, f=0.01):
        """
        Logarithmic rebin of the periodogram.
        The new frequency depends on the previous frequency
        modified by a factor f:

        .. math::

            d\\nu_j = d\\nu_{j-1} (1+f)

        Parameters
        ----------
        f: float, optional, default ``0.01``
            parameter that steers the frequency resolution


        Returns
        -------
        new_spec : :class:`~stingray.Crossspectrum` (or one of its subclasses) object
            The newly binned cross spectrum or power spectrum.
            Note: this object will be of the same type as the object
            that called this method. For example, if this method is called
            from :class:`~stingray.AveragedPowerspectrum`, it will return an object of class
        """

        has_array_m = np.size(self.m) > 1
        if has_array_m:
            m = np.asanyarray(self.m)
            _, mean_m, _, _ = rebin_data_log(self.freq, m, f, dx=self.df)

            def _rebin_log_attr(values, err=None):
                weighted_err = None if err is None else m * err
                bf, bv, berr, ns = rebin_data_log(
                    self.freq, m * values, f, yerr=weighted_err, dx=self.df
                )
                with np.errstate(invalid="ignore", divide="ignore"):
                    bv = bv / mean_m
                    berr = berr / mean_m
                return bf, bv, berr, ns

        else:

            def _rebin_log_attr(values, err=None):
                return rebin_data_log(self.freq, values, f, yerr=err, dx=self.df)

        binfreq, binpower, binpower_err, nsamples = _rebin_log_attr(self.power, self.power_err)

        new_spec = copy.copy(self)
        new_spec.freq = binfreq
        new_spec.power = binpower
        new_spec.power_err = binpower_err
        if has_array_m:
            valid = nsamples > 0
            bin_m = np.zeros(nsamples.shape, dtype=float)
            bin_m[valid] = np.rint(mean_m[valid] * nsamples[valid])
            if np.issubdtype(m.dtype, np.integer):
                bin_m = bin_m.astype(int)
            new_spec.m = bin_m
        else:
            new_spec.m = nsamples * self.m
        new_spec.dt = self.dt
        new_spec.k = nsamples

        if hasattr(self, "unnorm_power") and self.unnorm_power is not None:
            unnorm_power_err = None
            if hasattr(self, "unnorm_power_err") and self.unnorm_power_err is not None:
                unnorm_power_err = self.unnorm_power_err
            _, binpower_unnorm, binpower_err_unnorm, _ = _rebin_log_attr(
                self.unnorm_power, unnorm_power_err
            )

            new_spec.unnorm_power = binpower_unnorm
            if hasattr(self, "unnorm_power_err") and self.unnorm_power_err is not None:
                new_spec.unnorm_power_err = binpower_err_unnorm

        if hasattr(self, "pds1"):
            new_spec.pds1 = self.pds1.rebin_log(f)
        if hasattr(self, "pds2"):
            new_spec.pds2 = self.pds2.rebin_log(f)

        if hasattr(self, "cs_all"):
            new_spec.cs_all = [_rebin_log_attr(c)[1] for c in self.cs_all]

        return new_spec

    def coherence(self):
        """Compute Raw Coherence function of the cross spectrum.

        Deprecated. Please use the :func:`~stingray.fourier.raw_coherence` method of AveragedCrossspectrum, with the correct parameters.

        Returns
        -------
        coh : numpy.ndarray
            Coherence function

        """
        # this computes the averaged power spectrum, but using the
        # cross spectrum code to avoid circular imports
        warnings.warn(
            "The coherence method of Crossspectrum is now deprecated as it is indentically 1"
            " in the context of a single cross spectrum. Please use the "
            "raw_coherence method of AveragedCrossspectrum, with the correct parameters.",
            DeprecationWarning,
        )

        return (self.unnorm_power * self.unnorm_power.conj()).real / (
            self.pds1.unnorm_power * self.pds2.unnorm_power
        )

    def phase_lag(self):
        """Calculate the fourier phase lag of the cross spectrum.

        This is defined as the argument of the complex cross spectrum, and gives
        the delay at all frequencies, in cycles, of one input light curve with respect
        to the other.
        """
        return np.angle(self.unnorm_power)

    def time_lag(self):
        r"""Calculate the fourier time lag of the cross spectrum.
        The time lag is calculated by taking the phase lag :math:`\phi` and

        ..math::

            \tau = \frac{\phi}{\two pi \nu}

        where :math:`\nu` is the center of the frequency bins.
        """
        if self.__class__ in [Crossspectrum, AveragedCrossspectrum]:
            ph_lag = self.phase_lag()

            return ph_lag / (2 * np.pi * self.freq)
        else:
            raise AttributeError("Object has no attribute named 'time_lag'!")

    def save_as_xspec(self, outroot, header_keywords=None):
        """Save the cross spectrum in a format that can be read by XSPEC.

        For power spectra (``self.type == "powerspectrum"``), the method will
        produce three files using ``outroot`` as the base name:

        * ``outroot.txt``: a plain-text file containing the frequency, power,
          and error columns used as input to XSPEC.
        * ``outroot.pha``: the spectral file.
        * ``outroot.rsp``: the corresponding response file.

        For non-powerspectrum cross spectra, the method will produce six files,
        corresponding to the real and imaginary parts of the cross spectrum:

        * ``outroot_real.txt``, ``outroot_real.pha``, ``outroot_real.rsp`` for
          the real part.
        * ``outroot_imag.txt``, ``outroot_imag.pha``, ``outroot_imag.rsp`` for
          the imaginary part.

        Parameters
        ----------
        outroot : str
            The root name of the output files.
        header_keywords : dict, optional
            A dictionary of header keys and values to be added to the output files.

        Raises
        ------
        ValueError
            If the object has no ``df`` attribute or ``power_err`` attribute, or
            if either of them is ``None``.
        RuntimeError
            If the underlying XSPEC/HEASOFT tools needed to create the XSPEC
            files are not available. This is raised by :func:`stingray.io.save_as_xspec`.
        """
        from .io import save_as_xspec

        if not hasattr(self, "df") or self.df is None:
            raise ValueError(
                f"{self.type} object has no attribute 'df' or it is None. Cannot save as xspec."
            )
        if not hasattr(self, "power_err") or self.power_err is None:
            raise ValueError(
                f"{self.type} object has no attribute 'power_err' or it is None. "
                "Cannot save as xspec."
            )

        if self.type == "powerspectrum":
            save_as_xspec(
                self.freq,
                self.df,
                self.power.real,
                self.power_err.real,
                outroot,
                header_keywords=header_keywords,
            )
        else:
            save_as_xspec(
                self.freq,
                self.df,
                self.power.real,
                self.power_err.real,
                outroot + "_real",
                header_keywords=header_keywords,
            )
            save_as_xspec(
                self.freq,
                self.df,
                self.power.imag,
                self.power_err.imag,
                outroot + "_imag",
                header_keywords=header_keywords,
            )

    def plot(
        self, labels=None, axis=None, title=None, marker="-", save=False, filename=None, ax=None
    ):
        """
        Plot the amplitude of the cross spectrum vs. the frequency using ``matplotlib``.

        Parameters
        ----------
        labels : iterable, default ``None``
            A list of tuple with ``xlabel`` and ``ylabel`` as strings.

        axis : list, tuple, string, default ``None``
            Parameter to set axis properties of the ``matplotlib`` figure. For example
            it can be a list like ``[xmin, xmax, ymin, ymax]`` or any other
            acceptable argument for the``matplotlib.pyplot.axis()`` method.

        title : str, default ``None``
            The title of the plot.

        marker : str, default '-'
            Line style and color of the plot. Line styles and colors are
            combined in a single format string, as in ``'bo'`` for blue
            circles. See ``matplotlib.pyplot.plot`` for more options.

        save : boolean, optional, default ``False``
            If ``True``, save the figure with specified filename.

        filename : str
            File name of the image to save. Depends on the boolean ``save``.

        ax : ``matplotlib.Axes`` object
            An axes object to fill with the cross correlation plot.
        """
        import matplotlib.pyplot as plt

        if ax is None:
            fig = plt.figure("crossspectrum")
            ax = fig.add_subplot(1, 1, 1)

        ax2 = None
        if np.any(np.iscomplex(self.power)):
            ax.plot(self.freq, np.abs(self.power), marker, color="k", label="Amplitude")

            ax2 = ax.twinx()
            ax2.tick_params("y", colors="b")
            ax2.plot(
                self.freq, self.power.imag, marker, color="b", alpha=0.5, label="Imaginary Part"
            )

            ax.plot(self.freq, self.power.real, marker, color="r", alpha=0.5, label="Real Part")

            lines, line_labels = ax.get_legend_handles_labels()
            lines2, line_labels2 = ax2.get_legend_handles_labels()
            lines = lines + lines2
            line_labels = line_labels + line_labels2

        else:
            ax.plot(self.freq, np.abs(self.power), marker, color="b")
            lines, line_labels = ax.get_legend_handles_labels()

        xlabel = "Frequency (Hz)"
        ylabel = f"Power ({self.norm})"

        if labels is not None:
            try:
                xlabel = labels[0]
                ylabel = labels[1]

            except IndexError:
                simon("``labels`` must have two labels for x and y axes.")
                # Not raising here because in case of len(labels)==1, only
                # x-axis will be labelled.

        ax.set_xlabel(xlabel)
        if ax2 is not None:
            ax.set_ylabel(ylabel + "-Real")
            ax2.set_ylabel(ylabel + "-Imaginary")
        else:
            ax.set_ylabel(ylabel)

        ax.legend(lines, line_labels, loc="best")

        if axis is not None:
            ax.set_xlim(axis[0:2])
            ax.set_ylim(axis[2:4])
            if ax2 is not None:
                ax2.set_ylim(axis[2:4])
        if title is not None:
            ax.set_title(title)

        if save:
            if filename is None:
                plt.gcf().savefig("spec.png")
            else:
                plt.gcf().savefig(filename)

        return ax

    def classical_significances(self, threshold=1, trial_correction=False):
        """
        Compute the classical significances for the powers in the power
        spectrum, assuming an underlying noise distribution that follows a
        chi-square distributions with 2M degrees of freedom, where M is the
        number of powers averaged in each bin.

        Note that this function will *only* produce correct results when the
        following underlying assumptions are fulfilled:

        1. The power spectrum is Leahy-normalized
        2. There is no source of variability in the data other than the
           periodic signal to be determined with this method. This is important!
           If there are other sources of (aperiodic) variability in the data, this
           method will *not* produce correct results, but instead produce a large
           number of spurious false positive detections!
        3. There are no significant instrumental effects changing the
           statistical distribution of the powers (e.g. pile-up or dead time)

        By default, the method produces ``(index,p-values)`` for all powers in
        the power spectrum, where index is the numerical index of the power in
        question. If a ``threshold`` is set, then only powers with p-values
        *below* that threshold with their respective indices. If
        ``trial_correction`` is set to ``True``, then the threshold will be corrected
        for the number of trials (frequencies) in the power spectrum before
        being used.

        Parameters
        ----------
        threshold : float, optional, default ``1``
            The threshold to be used when reporting p-values of potentially
            significant powers. Must be between 0 and 1.
            Default is ``1`` (all p-values will be reported).

        trial_correction : bool, optional, default ``False``
            A Boolean flag that sets whether the ``threshold`` will be corrected
            by the number of frequencies before being applied. This decreases
            the ``threshold`` (p-values need to be lower to count as significant).
            Default is ``False`` (report all powers) though for any application
            where ``threshold`` is set to something meaningful, this should also
            be applied!

        Returns
        -------
        pvals : iterable
            A list of ``(index, p-value)`` tuples for all powers that have p-values
            lower than the threshold specified in ``threshold``.

        """
        if not self.norm == "leahy":
            raise ValueError("This method only works on Leahy-normalized power spectra!")

        if np.size(self.m) == 1:
            # calculate p-values for all powers
            # leave out zeroth power since it just encodes the number of photons!
            pv = np.array([cospectra_pvalue(power, self.m) for power in self.power])
        else:
            pv = np.array([cospectra_pvalue(power, m) for power, m in zip(self.power, self.m)])

        # if trial correction is used, then correct the threshold for
        # the number of powers in the power spectrum
        if trial_correction:
            threshold /= self.power.shape[0]

        # need to add 1 to the indices to make up for the fact that
        # we left out the first power above!
        indices = np.where(pv < threshold)[0]

        pvals = np.vstack([pv[indices], indices])

        return pvals

    @staticmethod
    def from_time_array(
        times1,
        times2,
        dt,
        segment_size=None,
        gti=None,
        norm="none",
        power_type="all",
        silent=False,
        fullspec=False,
        use_common_mean=True,
        channels_overlap=False,
        ft_method="fft",
    ):
        """Calculate AveragedCrossspectrum from two arrays of event times.

        Parameters
        ----------
        times1 : ``np.array``
            Event arrival times of channel 1
        times2 : ``np.array``
            Event arrival times of channel 2
        dt : float
            The time resolution of the intermediate light curves
            (sets the Nyquist frequency)

        Other parameters
        ----------------
        segment_size : float
            The length, in seconds, of the light curve segments that will be
            averaged. Only relevant (and required) for :class:`~stingray.AveragedCrossspectrum`.
        gti : [[gti0, gti1], ...]
            Good Time intervals. Defaults to the common GTIs from the two input
            objects. Could throw errors if these GTIs have overlaps with the
            input object GTIs! If you're getting errors regarding your GTIs,
            don't use this and only give GTIs to the input objects before
            making the cross spectrum.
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
        channels_overlap: bool, default False
            If True, the reference band contains all the photons of the subject band.
            This happens, for example, when calculating covariance spectra (see, e.g.,
            the docs for ``CovarianceSpectrum``). This will generally be false in a
            single cross spectrum.
        ft_method : str, default "fft"
            How to Fourier-transform each segment. "fft" bins the events and uses
            the FFT; "nufft" uses the non-uniform FFT of the unbinned events, which
            requires the optional ``finufft`` package.
        """

        return crossspectrum_from_time_array(
            times1,
            times2,
            dt,
            segment_size=segment_size,
            gti=gti,
            norm=norm,
            power_type=power_type,
            silent=silent,
            fullspec=fullspec,
            use_common_mean=use_common_mean,
            channels_overlap=channels_overlap,
            ft_method=ft_method,
        )

    @staticmethod
    def from_events(
        events1,
        events2,
        dt,
        segment_size=None,
        norm="none",
        power_type="all",
        silent=False,
        fullspec=False,
        use_common_mean=True,
        gti=None,
        channels_overlap=False,
        ft_method="fft",
    ):
        """Calculate AveragedCrossspectrum from two event lists

        Parameters
        ----------
        events1 : :class:`~stingray.events.EventList`
            Events from channel 1
        events2 : :class:`~stingray.events.EventList`
            Events from channel 2
        dt : float
            The time resolution of the intermediate light curves
            (sets the Nyquist frequency)

        Other parameters
        ----------------
        segment_size : float
            The length, in seconds, of the light curve segments that will be averaged.
            Only relevant (and required) for AveragedCrossspectrum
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
        gti: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
            Good Time intervals. Defaults to the common GTIs from the two input
            objects. Could throw errors if these GTIs have overlaps with the
            input object GTIs! If you're getting errors regarding your GTIs,
            don't use this and only give GTIs to the input objects before
            making the cross spectrum.
        channels_overlap: bool, default False
            If True, the reference band contains all the photons of the subject band.
            This happens, for example, when calculating covariance spectra (see, e.g.,
            the docs for ``CovarianceSpectrum``). This will generally be false in a
            single cross spectrum.
        ft_method : str, default "fft"
            How to Fourier-transform each segment. "fft" bins the events and uses
            the FFT; "nufft" uses the non-uniform FFT of the unbinned events, which
            requires the optional ``finufft`` package.
        """

        return crossspectrum_from_events(
            events1,
            events2,
            dt,
            segment_size=segment_size,
            norm=norm,
            power_type=power_type,
            silent=silent,
            fullspec=fullspec,
            use_common_mean=use_common_mean,
            gti=gti,
            channels_overlap=channels_overlap,
            ft_method=ft_method,
        )

    @staticmethod
    def from_lightcurve(
        lc1,
        lc2,
        segment_size=None,
        norm="none",
        power_type="all",
        silent=False,
        fullspec=False,
        use_common_mean=True,
        gti=None,
        channels_overlap=False,
    ):
        """Calculate AveragedCrossspectrum from two light curves

        Parameters
        ----------
        lc1 : `stingray.Lightcurve`
            Light curve from channel 1
        lc2 : `stingray.Lightcurve`
            Light curve from channel 2

        Other parameters
        ----------------
        segment_size : float
            The length, in seconds, of the light curve segments that will be averaged.
            Only relevant (and required) for AveragedCrossspectrum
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
        gti: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
            Good Time intervals. Defaults to the common GTIs from the two input
            objects. Could throw errors if these GTIs have overlaps with the
            input object GTIs! If you're getting errors regarding your GTIs,
            don't  use this and only give GTIs to the input objects before
            making the cross spectrum.
        channels_overlap: bool, default False
            If True, the reference band contains all the photons of the subject band.
            This happens, for example, when calculating covariance spectra (see, e.g.,
            the docs for ``CovarianceSpectrum``). This will generally be false in a
            single cross spectrum.
        """
        return crossspectrum_from_lightcurve(
            lc1,
            lc2,
            segment_size=segment_size,
            norm=norm,
            power_type=power_type,
            silent=silent,
            fullspec=fullspec,
            use_common_mean=use_common_mean,
            gti=gti,
            channels_overlap=channels_overlap,
        )

    @staticmethod
    def from_stingray_timeseries(
        ts1,
        ts2,
        flux_attr,
        error_flux_attr=None,
        segment_size=None,
        norm="none",
        power_type="all",
        silent=False,
        fullspec=False,
        use_common_mean=True,
        gti=None,
        channels_overlap=False,
    ):
        """Calculate AveragedCrossspectrum from two light curves

        Parameters
        ----------
        ts1 : :class:`~stingray.base.StingrayTimeseries`
            Time series from channel 1
        ts2 : :class:`~stingray.base.StingrayTimeseries`
            Time series from channel 2
        flux_attr : `str`
            What attribute of the time series will be used.

        Other parameters
        ----------------
        error_flux_attr : `str`
            What attribute of the time series will be used as error bar.
        segment_size : float
            The length, in seconds, of the light curve segments that will be averaged.
            Only relevant (and required) for AveragedCrossspectrum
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
        gti: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
            Good Time intervals. Defaults to the common GTIs from the two input
            objects. Could throw errors if these GTIs have overlaps with the
            input object GTIs! If you're getting errors regarding your GTIs,
            don't  use this and only give GTIs to the input objects before
            making the cross spectrum.
        channels_overlap: bool, default False
            If True, the reference band contains all the photons of the subject band.
            This happens, for example, when calculating covariance spectra (see, e.g.,
            the docs for ``CovarianceSpectrum``). This will generally be false in a
            single cross spectrum.
        """
        return crossspectrum_from_timeseries(
            ts1,
            ts2,
            flux_attr=flux_attr,
            error_flux_attr=error_flux_attr,
            segment_size=segment_size,
            norm=norm,
            power_type=power_type,
            silent=silent,
            fullspec=fullspec,
            use_common_mean=use_common_mean,
            gti=gti,
            channels_overlap=channels_overlap,
        )

    @staticmethod
    def from_lc_iterable(
        iter_lc1,
        iter_lc2,
        dt,
        segment_size,
        norm="none",
        power_type="all",
        silent=False,
        fullspec=False,
        use_common_mean=True,
        gti=None,
        channels_overlap=False,
    ):
        """Calculate AveragedCrossspectrum from two light curves

        Parameters
        ----------
        iter_lc1 : iterable of `stingray.Lightcurve` objects or ``np.array``
            Light curves from channel 1. If arrays, use them as counts
        iter_lc1 : iterable of `stingray.Lightcurve` objects or ``np.array``
            Light curves from channel 2. If arrays, use them as counts
        dt : float
            The time resolution of the light curves
            (sets the Nyquist frequency)

        Other parameters
        ----------------
        segment_size : float
            The length, in seconds, of the light curve segments that will be averaged.
            Only relevant (and required) for AveragedCrossspectrum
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
        gti: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
            Good Time intervals. Defaults to the common GTIs from the two input
            objects. Could throw errors if these GTIs have overlaps with the
            input object GTIs! If you're getting errors regarding your GTIs,
            don't  use this and only give GTIs to the input objects before
            making the cross spectrum.
        save_all : bool, default False
            If True, save the cross spectrum of each segment in the ``cs_all``
            attribute of the output :class:`~stingray.Crossspectrum` object.
        channels_overlap: bool, default False
            If True, the reference band contains all the photons of the subject band.
            This happens, for example, when calculating covariance spectra (see, e.g.,
            the docs for ``CovarianceSpectrum``). This will generally be false in a
            single cross spectrum.
        """

        return crossspectrum_from_lc_iterable(
            iter_lc1,
            iter_lc2,
            dt,
            segment_size,
            norm=norm,
            power_type=power_type,
            silent=silent,
            fullspec=fullspec,
            use_common_mean=use_common_mean,
            gti=gti,
            channels_overlap=channels_overlap,
        )

    def _initialize_from_any_input(
        self,
        data1,
        data2,
        dt=None,
        segment_size=None,
        norm="frac",
        power_type="all",
        silent=False,
        fullspec=False,
        gti=None,
        use_common_mean=True,
        save_all=False,
        ft_method="fft",
    ):
        """Initialize the class, trying to understand the input types.

        The input arguments are the same as ``__init__()``. Based on the type
        of ``data1``, this method will call the appropriate
        ``crossspectrum_from_XXXX`` function, and initialize ``self`` with
        the correct attributes.
        """
        # ft_method is checked here, because the light curve routes do not pass it on
        if ft_method not in FT_METHODS:
            raise ValueError(f"Unknown ft_method: {ft_method}. Use one of {FT_METHODS}")
        if ft_method == "nufft" and not isinstance(data1, EventList):
            raise ValueError("ft_method='nufft' is only available for event data")
        if isinstance(data1, EventList):
            # Before applying the GTIs below, which fails with empty event lists
            _check_events_not_empty("cross spectrum", data1, data2)
        if segment_size is None and isinstance(data1, StingrayObject):
            # The gti argument replaces the GTIs of the data
            common_gti = cross_two_gtis(data1.gti, data2.gti) if gti is None else np.asanyarray(gti)
            # Shallow copies, so that the GTIs of the input objects do not change
            data1, data2 = copy.copy(data1), copy.copy(data2)
            data1.gti = common_gti
            data2.gti = common_gti
            data1 = data1.apply_gtis(inplace=False)
            data2 = data2.apply_gtis(inplace=False)

            data1_is_binned = (
                "counts" in data1.array_attrs() or "_counts" in data1.internal_array_attrs()
            )
            data2_is_binned = (
                "counts" in data2.array_attrs() or "_counts" in data2.internal_array_attrs()
            )

            if data1_is_binned and data2_is_binned:
                assert data2.time.size == data1.time.size and np.allclose(
                    data2.time - data1.time, 0
                ), "Time arrays are not the same"
            elif data1_is_binned or data2_is_binned:
                raise ValueError("Please use input data of the same kind")

        if isinstance(data1, EventList):
            spec = crossspectrum_from_events(
                data1,
                data2,
                dt,
                segment_size,
                norm=norm,
                power_type=power_type,
                silent=silent,
                fullspec=fullspec,
                use_common_mean=use_common_mean,
                gti=gti,
                save_all=save_all,
                channels_overlap=self.channels_overlap,
                ft_method=ft_method,
            )
        elif isinstance(data1, Lightcurve):
            spec = crossspectrum_from_lightcurve(
                data1,
                data2,
                segment_size,
                norm=norm,
                power_type=power_type,
                silent=silent,
                fullspec=fullspec,
                use_common_mean=use_common_mean,
                gti=gti,
                save_all=save_all,
                channels_overlap=self.channels_overlap,
            )
            spec.lc1 = data1
            spec.lc2 = data2
        elif isinstance(data1, (tuple, list)):
            dt = data1[0].dt
            # This is a list of light curves.
            spec = crossspectrum_from_lc_iterable(
                data1,
                data2,
                dt,
                segment_size,
                norm=norm,
                power_type=power_type,
                silent=silent,
                fullspec=fullspec,
                gti=gti,
                use_common_mean=use_common_mean,
                save_all=save_all,
                channels_overlap=self.channels_overlap,
            )
        else:  # pragma: no cover
            raise TypeError(f"Bad inputs to Crosssspectrum: {type(data1)}")

        for key, val in spec.__dict__.items():
            setattr(self, key, val)
        return

    def _initialize_empty(self):
        """Set all attributes to None."""
        self.freq = None
        self.power = None
        self.power_err = None
        self.unnorm_power = None
        self.unnorm_power_err = None
        self.df = None
        self.dt = None
        self.nphots1 = None
        self.nphots2 = None
        self.m = 1
        self.n = None
        self.fullspec = None
        self.k = 1
        self.ft_method = "fft"
        return

    def deadtime_correct(
        self, dead_time, rate, background_rate=0, limit_k=None, n_approx=None, paralyzable=False
    ):
        """
        Correct the power spectrum for dead time effects.

        This correction assumes a constant, non-paralyzable dead time for all events.
        For spectra of binned light curves (``ft_method="fft"``), it uses the formula of
        Zhang et al. 1995 for bins of width ``dt``. For spectra of unbinned events
        (``ft_method="nufft"``), it uses the Vikhlinin et al. 1994 model without
        binning, which is exact for a constant source; the binned model would be wrong
        there by tens of percent when ``dt`` is longer than a few tenths of the dead
        time. For more advanced dead time corrections, see the FAD method from
        `stingray.deadtime.fad`

        Parameters
        ----------
        dead_time: float
            The dead time of the detector.
        rate : float
            Detected source count rate

        Other Parameters
        ----------------
        background_rate : float, default 0
            Detected background count rate. This is important to estimate when deadtime is given by the
            combination of the source counts and background counts (e.g. in an imaging X-ray detector).
        paralyzable: bool, default False
            If True, the dead time correction is done assuming a paralyzable
            dead time. If False, the correction is done assuming a non-paralyzable
            (more common) dead time.
        limit_k : int, default None
            Limit to this value the number of terms in the inner loops of
            calculations. If None, it is derived from the live time fraction implied by
            ``rate`` -- see `stingray.deadtime.model.non_paralyzable_dead_time_model`.
            Check the plots returned by the `check_B` and `check_A` functions to test
            that the number is adequate.
            Not used with ``ft_method="nufft"``.
        n_approx : int, default None
            Number of bins to calculate the model power spectrum. If None, it will use the size of
            the input frequency array. Relatively simple models (e.g., low count rates compared to
            dead time) can use a smaller number of bins to speed up the calculation, and the final
            power values will be interpolated. Not used with ``ft_method="nufft"``.

        Returns
        -------
        spectrum: :class:`~stingray.Crossspectrum` or derivative.
            The dead-time corrected spectrum.

        Raises
        ------
        NotImplementedError
            If the dead time is paralyzable.
        """
        # I put it here to avoid circular imports
        from stingray.deadtime import non_paralyzable_dead_time_model, vikhlinin_dead_time_model

        if paralyzable:
            raise NotImplementedError("Paralyzable dead time correction is not implemented yet.")

        # The NUFFT does not bin the events, so the noise is not aliased and the
        # unbinned model applies. getattr, for spectra pickled before ft_method was
        # recorded, which were all calculated with the FFT
        if getattr(self, "ft_method", "fft") == "nufft":
            model = vikhlinin_dead_time_model(
                self.freq, dead_time, rate, background_rate=background_rate
            )
        else:
            model = non_paralyzable_dead_time_model(
                self.freq,
                dead_time,
                rate,
                bin_time=self.dt,
                limit_k=limit_k,
                background_rate=background_rate,
                n_approx=n_approx,
            )
        correction = 2 / model
        new_spec = copy.deepcopy(self)
        new_spec.power *= correction

        # Now correct internal attributes for both the spectrum and its possible
        # sub-spectra (PDSs from single channels, dynamical spectra, etc.)
        objects = [new_spec]
        if hasattr(new_spec, "pds1"):
            objects += [new_spec.pds1, new_spec.pds2]

        for obj in objects:
            for attr in ["unnorm_power", "power_err", "unnorm_power_err"]:
                if hasattr(obj, attr):
                    setattr(obj, attr, getattr(obj, attr) * correction)

        for attr in ["cs_all", "unnorm_cs_all"]:
            if hasattr(new_spec, attr):
                dynsp = getattr(new_spec, attr)
                for i, power in enumerate(dynsp):
                    dynsp[i] = power * correction

        return new_spec

    def _unnormalized_noise_levels(self):
        """White noise levels of the unnormalized periodograms of the two channels."""
        return tuple(
            _unnormalized_noise_level(
                getattr(self, f"nphots{channel}"),
                self.n,
                getattr(self, f"variance{channel}", None),
            )
            for channel in (1, 2)
        )

    def _calculate_errors(self):
        """Calculate the errors on cross powers and lags.

        Uses different formulas if the reference band contains the photons of the subject band.
        This might happen, for example, when calculating covariance spectra using a large
        reference band.
        See the details in the documentation of
        :func:`stingray.fourier.error_on_averaged_cross_spectrum`.

        Please note that we have dedicated methods for covariance spectra and other variability
        versus energy spectra in ``stingray.varenergyspectrum``, even though they only work for
        input event lists at the moment.
        """
        P1noise, P2noise = self._unnormalized_noise_levels()

        dRe, dIm, dphi, _ = error_on_averaged_cross_spectrum(
            self.unnorm_power,
            self.pds1.unnorm_power,
            self.pds2.unnorm_power,
            self.m,
            P1noise,
            P2noise,
            common_ref=self.channels_overlap,
        )
        bad = np.isnan(dRe) | np.isnan(dIm)

        if np.any(bad):
            warnings.warn(
                "Some error bars in the Averaged Crossspectrum are invalid."
                "Defaulting to sqrt(2 / M) in Leahy norm, rescaled to the appropriate norm."
            )

        default_err = np.sqrt(2 / self.m) * np.sqrt(P1noise * P2noise) / 2
        if isinstance(default_err, Iterable):
            default_err = np.array(default_err)[bad]

        dRe[bad] = default_err
        dIm[bad] = default_err

        power_err = dRe + 1.0j * dIm

        self.unnorm_power_err = power_err

        self.power_err = normalize_periodograms(
            power_err,
            self.dt,
            self.n,
            self.mean,
            n_ph=self.nph,
            variance=self.variance,
            norm=self.norm,
        )

        self.pds1.power_err = self.pds1.power / np.sqrt(self.pds1.m)
        self.pds2.power_err = self.pds2.power / np.sqrt(self.pds2.m)
        self.pds1.unnorm_power_err = self.pds1.unnorm_power / np.sqrt(self.pds1.m)
        self.pds2.unnorm_power_err = self.pds2.unnorm_power / np.sqrt(self.pds2.m)
        self.lag_err = dphi

        assert hasattr(self, "df")
        assert hasattr(self, "dt")


class AveragedCrossspectrum(Crossspectrum):
    """
    Make an averaged cross spectrum from a light curve by segmenting two
    light curves, Fourier-transforming each segment and then averaging the
    resulting cross spectra.

    Parameters
    ----------
    data1: :class:`stingray.Lightcurve`object OR iterable of :class:`stingray.Lightcurve` objects OR :class:`~stingray.events.EventList` object
        A light curve from which to compute the cross spectrum. In some cases,
        this would be the light curve of the wavelength/energy/frequency band
        of interest.

    data2: :class:`stingray.Lightcurve`object OR iterable of :class:`stingray.Lightcurve` objects OR :class:`~stingray.events.EventList` object
        A second light curve to use in the cross spectrum. In some cases, this
        would be the wavelength/energy/frequency reference band to compare the
        band of interest with.

    segment_size: float
        The size of each segment to average. Note that if the total duration of
        each :class:`Lightcurve` object in ``lc1`` or ``lc2`` is not an
        integer multiple of the ``segment_size``, then any fraction left-over
        at the end of the time series will be lost. Otherwise you introduce
        artifacts.

    norm: {``frac``, ``abs``, ``leahy``, ``none``}, default ``none``
        The normalization of the (real part of the) cross spectrum.

    Other Parameters
    ----------------
    gti: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
        Good Time intervals. Defaults to the common GTIs from the two input
        objects. Could throw errors if these GTIs have overlaps with the
        input object GTIs! If you're getting errors regarding your GTIs,
        don't  use this and only give GTIs to the input objects before
        making the cross spectrum.

    dt : float
        The time resolution of the light curve. Only needed when constructing
        light curves in the case where data1 or data2 are of :class:`~stingray.events.EventList`

    power_type: string, optional, default ``all``
         Parameter to choose among complete, real part and magnitude of
         the cross spectrum.

    silent : bool, default False
         Do not show a progress bar when generating an averaged cross spectrum.
         Useful for the batch execution of many spectra

    fullspec: boolean, optional, default ``False``
        If True, return the full array of frequencies, otherwise return just the
        positive frequencies.

    save_all : bool, default False
        Save all intermediate PDSs used for the final average. Use with care.
        This is likely to fill up your RAM on medium-sized datasets, and to
        slow down the computation when rebinning.

    skip_checks: bool
        Skip initial checks, for speed or other reasons (you need to trust your
        inputs!)

    use_common_mean: bool
        Averaged cross spectra are normalized in two possible ways: one is by normalizing
        each of the single spectra that get averaged, the other is by normalizing after the
        averaging. If ``use_common_mean`` is selected, the spectrum will be normalized
        after the average.

    gti: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
        Good Time intervals. Defaults to the common GTIs from the two input
        objects. Could throw errors if these GTIs have overlaps with the
        input object GTIs! If you're getting errors regarding your GTIs,
        don't  use this and only give GTIs to the input objects before
        making the cross spectrum.

    channels_overlap: bool, default False
        If True, the reference band contains all the photons of the subject band.
        This happens, for example, when calculating covariance spectra (see, e.g.,
        the docs for ``CovarianceSpectrum``). This will generally be false in a
        single cross spectrum.

    ft_method : str, default "fft"
        How to Fourier-transform each segment. "fft" bins the events (or uses
        the light curve as it is) and uses the FFT; "nufft" uses the non-uniform
        FFT of the unbinned events, which requires the optional ``finufft``
        package. Only available for :class:`EventList` inputs.
        Not available yet for :class:`~stingray.DynamicalPowerspectrum`,
        :class:`~stingray.DynamicalCrossspectrum` or the variability spectra in
        ``stingray.varenergyspectrum`` (e.g. :class:`~stingray.varenergyspectrum.LagSpectrum`,
        :class:`~stingray.varenergyspectrum.RmsSpectrum`), which always bin the events.

    Attributes
    ----------
    freq: numpy.ndarray
        The array of mid-bin frequencies that the Fourier transform samples.

    power: numpy.ndarray
        The array of cross spectra.

    power_err: numpy.ndarray
        The uncertainties of ``power``.
        An approximation for each bin given by ``power_err= power/sqrt(m)``.
        Where ``m`` is the number of power averaged in each bin (by frequency
        binning, or averaging power spectra of segments of a light curve).
        Note that for a single realization (``m=1``) the error is equal to the
        power.

    df: float
        The frequency resolution.

    m: int
        The number of averaged cross spectra.

    n: int
        The number of time bins per segment of light curve.

    nphots1: float
        The total number of photons in the first (interest) light curve.

    nphots2: float
        The total number of photons in the second (reference) light curve.

    gti: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
        Good Time intervals.

    ft_method: str
        How the spectrum was calculated: "fft" if the events were binned (or
        the input was a light curve), "nufft" if they were not.
    """

    type = "crossspectrum"

    def __init__(
        self,
        data1=None,
        data2=None,
        segment_size=None,
        norm="frac",
        gti=None,
        power_type="all",
        silent=False,
        *,
        dt=None,
        fullspec=False,
        save_all=False,
        use_common_mean=True,
        skip_checks=False,
        channels_overlap=False,
        ft_method="fft",
    ):
        self._type = None

        empty = data1 is None and data2 is None
        good_input = not empty

        if not skip_checks:
            good_input = self.initial_checks(
                data1=data1,
                data2=data2,
                norm=norm,
                gti=gti,
                power_type=power_type,
                dt=dt,
                fullspec=fullspec,
                segment_size=segment_size,
            )
        norm = norm.lower()
        self.norm = norm
        self.dt = dt
        self.save_all = save_all
        self.segment_size = segment_size
        self.show_progress = not silent
        self.channels_overlap = channels_overlap

        if empty or not good_input:
            return self._initialize_empty()

        if isinstance(data1, Generator):
            warnings.warn(
                "The averaged Cross spectrum from a generator of "
                "light curves pre-allocates the full list of light "
                "curves, losing all advantage of lazy loading. If it "
                "is important for you, use the "
                "AveragedCrossspectrum.from_lc_iterable static "
                "method, specifying the sampling time `dt`."
            )
            data1 = list(data1)
            data2 = list(data2)

        return self._initialize_from_any_input(
            data1,
            data2,
            dt=dt,
            segment_size=segment_size,
            gti=gti,
            norm=norm,
            power_type=power_type,
            silent=silent,
            fullspec=fullspec,
            use_common_mean=use_common_mean,
            save_all=save_all,
            ft_method=ft_method,
        )

    def initial_checks(self, data1, segment_size=None, **kwargs):
        """

        Examples
        --------
        >>> times = np.arange(0, 10)
        >>> ev1 = EventList(times)
        >>> ev2 = EventList(times)
        >>> ac = AveragedCrossspectrum()

        If AveragedCrossspectrum, you need ``segment_size``
        >>> AveragedCrossspectrum.initial_checks(ac, data1=ev1, data2=ev2, dt=1)
        Traceback (most recent call last):
        ...
        ValueError: segment_size must be specified...

        And it needs to be finite!
        >>> AveragedCrossspectrum.initial_checks(ac, data1=ev1, data2=ev2, dt=1., segment_size=np.nan)
        Traceback (most recent call last):
        ...
        ValueError: segment_size must be finite!
        """
        good = Crossspectrum.initial_checks(self, data1, segment_size=segment_size, **kwargs)
        if not good:
            return False
        if isinstance(self, AveragedCrossspectrum) and segment_size is None and data1 is not None:
            raise ValueError("segment_size must be specified")

        if (
            isinstance(self, AveragedCrossspectrum)
            and segment_size is not None
            and not np.isfinite(segment_size)
        ):
            raise ValueError("segment_size must be finite!")
        return True

    def coherence(self):
        r"""Averaged Raw Coherence function.

        Coherence is a Fourier frequency dependent measure of the linear correlation
        between time series measured simultaneously in two energy channels.

        .. note::

            This function is deprecated. Please use :func:`~stingray.fourier.raw_coherence` or
            :func:`~stingray.fourier.intrinsic_coherence` instead, depending on your needs.

        Note : The uncertainty in coherence function is strictly valid for Gaussian \
               statistics only.

        Returns
        -------
        (coh, uncertainty) : tuple of np.ndarray
            Tuple comprising the coherence function and uncertainty.
        """
        warnings.warn(
            "The `coherence` method is deprecated. Please use :func:`~stingray.fourier.raw_coherence` or "
            ":func:`~stingray.fourier.intrinsic_coherence` instead, depending on your needs.",
            DeprecationWarning,
        )

        return self.raw_coherence()

    def _poisson_levels(self, power1_noise=None, power2_noise=None):
        """White noise level of each sub-band periodogram, or the caller's override.

        Returned in the unnormalized units the coherence estimators work in.
        """
        default1, default2 = self._unnormalized_noise_levels()
        return (
            default1 if power1_noise is None else power1_noise,
            default2 if power2_noise is None else power2_noise,
        )

    def raw_coherence(self, power1_noise=None, power2_noise=None):
        r"""Averaged Raw Coherence function.

        Coherence is a Fourier frequency dependent measure of the linear correlation
        between time series measured simultaneously in two energy channels.

        The function is defined as (see Ingram 2019 [#]_ :

        .. math::

            \tilde{g}^2(f) = \frac{|\langle \tilde{C}(f) \rangle|^2 - \tilde{b}^2}
            {\langle \tilde{P}_1(f) \rangle \langle \tilde{P}_2(f) \rangle}

        where :math:`\tilde{b}^2` is the bias term that accounts for the contribution of Poisson
        noise to the cross spectrum (see :func:`stingray.fourier.bias_term`), and tilde generally indicates noisy
        measurements of the cross spectrum :math:`C` and the power spectra :math:`P_n`.

        .. note::

            This definition is strictly valid for Gaussian statistics only, meaning that the
            cross spectrum and the power spectra estimates have been obtained by averaging over
            at least 50 intervals. A warning will be raised if this is not the case

        Other Parameters
        ----------------
        power1_noise, power2_noise : float or `np.ndarray`, default None
            Poisson noise level of each sub-band periodogram, in the **unnormalized**
            units of ``unnorm_power``, which is what ``norm="none"`` produces. If None,
            the flat level of pure counting statistics is used (or, for Gaussian light
            curves, the one given by the error bars), which is the right answer only
            when nothing else contributes. Pass an
            array, one value per Fourier frequency, when the noise level is not flat --
            dead time is the usual reason, and
            :mod:`stingray.deadtime.crosstalk` describes the alternative of building a
            matrix that needs no noise level at all. To convert a Leahy-normalized
            level ``N(f)``, multiply by ``nphots / 2``.

        Returns
        -------
        (coh, uncertainty) : tuple of np.ndarray
            Tuple comprising the coherence function and uncertainty.

        References
        ----------
        .. [#] https://doi.org/10.1093/mnras/stz2409
        """
        if np.any(self.m < 50):
            simon(
                "Number of segments used in averaging is "
                "significantly low. The result might not follow the "
                "expected statistical distributions."
            )
        c = self.unnorm_power
        p1 = self.pds1.unnorm_power
        p2 = self.pds2.unnorm_power

        P1noise, P2noise = self._poisson_levels(power1_noise, power2_noise)

        return raw_coherence(c, p1, p2, P1noise, P2noise, self.m, return_uncertainty=True)

    def intrinsic_coherence(
        self, adjust_bias=None, return_interval=False, power1_noise=None, power2_noise=None
    ):
        r"""Averaged intrinsic coherence, with its uncertainty.

        The intrinsic coherence (Vaughan and Nowak, 1997 [#]_) is the fraction of the
        variability in the two bands that is linearly related, after removing the effect of
        Poisson noise:

        .. math::

            \tilde{\gamma}^2(f) = \frac{|\langle \tilde{C}(f) \rangle|^2 - \tilde{b}^2}
            {S_1 S_2 - \tilde{c}^2}

        where :math:`S_n` are the noise-subtracted powers and :math:`\tilde{b}^2`,
        :math:`\tilde{c}^2` correct the biases of the numerator and the denominator. See
        :func:`~stingray.fourier.intrinsic_coherence` for the definitions, and for how the
        1-sigma interval is calculated. The coherence and its interval are not clipped to
        [0, 1].

        .. note::

            This definition is strictly valid for Gaussian statistics only, meaning that the
            cross spectrum and the power spectra estimates have been obtained by averaging over
            at least 50 intervals. A warning will be raised if this is not the case

        .. note::

            The two bands must not share photons: ``channels_overlap`` is not taken into
            account here. For a reference band containing the subject band, use
            :func:`~stingray.fourier.intrinsic_coherence` as described on the coherence page
            of the docs.

        Parameters
        ----------
        adjust_bias: bool
            Deprecated and ignored: the bias term is now exact.
        return_interval: bool, default False
            If True, return the ends of the 1-sigma interval instead of a symmetric
            uncertainty.

        Other Parameters
        ----------------
        power1_noise, power2_noise : float or `np.ndarray`, default None
            Poisson noise level of each sub-band periodogram, in the **unnormalized**
            units of ``unnorm_power``, which is what ``norm="none"`` produces. If None,
            the flat level of pure counting statistics is used (or, for Gaussian light
            curves, the one given by the error bars), which is the right answer only
            when nothing else contributes. This is
            the quantity the intrinsic coherence subtracts, so getting it wrong biases
            the result directly: with dead time the level is neither flat nor equal to 2
            in Leahy units, and it is frequency dependent. Pass an array, one value per
            Fourier frequency, in that case, or see
            :mod:`stingray.deadtime.crosstalk` for the alternative of building a matrix
            that needs no noise level at all. To convert a Leahy-normalized level
            ``N(f)``, multiply by ``nphots / 2``.

        Returns
        -------
        (coh, uncertainty) : tuple of np.ndarray
            The coherence and half the width of its 1-sigma interval, or
        (coh, lower, upper) : tuple of np.ndarray
            if ``return_interval`` is True.

        References
        ----------
        .. [#] https://iopscience.iop.org/article/10.1086/310430
        """
        if np.any(self.m < 50):
            simon(
                "Number of segments used in averaging is "
                "significantly low. The result might not follow the "
                "expected statistical distributions."
            )
        c = self.unnorm_power
        p1 = self.pds1.unnorm_power
        p2 = self.pds2.unnorm_power

        P1noise, P2noise = self._poisson_levels(power1_noise, power2_noise)

        kwargs = {} if adjust_bias is None else {"adjust_bias": adjust_bias}
        return intrinsic_coherence(
            c,
            p1,
            p2,
            P1noise,
            P2noise,
            self.m,
            return_uncertainty=not return_interval,
            return_interval=return_interval,
            **kwargs,
        )

    def phase_lag(self):
        """Return the fourier phase lag of the cross spectrum."""
        lag = np.angle(self.unnorm_power)
        if not hasattr(self, "lag_err") or self.lag_err.size != lag.size:
            self._calculate_errors()
        return lag, self.lag_err

    def time_lag(self):
        """Calculate time lag and uncertainty.

        Equation from Bendat & Piersol, 2011 [bendat-2011]__.

        Returns
        -------
        lag : np.ndarray
            The time lag

        lag_err : np.ndarray
            The uncertainty in the time lag
        """
        ph_lag, ph_lag_err = self.phase_lag()

        lag = ph_lag / (2 * np.pi * self.freq)
        lag_err = ph_lag_err / (2 * np.pi * self.freq)

        return lag, lag_err


class DynamicalCrossspectrum(AveragedCrossspectrum):
    """
    Create a dynamical cross spectrum, also often called a *spectrogram*.

    This class will divide two :class:`Lightcurve` objects into segments of
    length ``segment_size``, create a cross spectrum for each segment and store
    all powers in a matrix as a function of both time (using the mid-point of
    each segment) and frequency.

    This is often used to trace changes in period of a (quasi-)periodic signal
    over time.

    Parameters
    ----------
    data1 : :class:`stingray.Lightcurve` or :class:`~stingray.events.EventList` object
        The time series or event list from the subject band, or channel, for which
        the dynamical cross spectrum is to be calculated. If :class:`~stingray.events.EventList`, ``dt``
        must be specified as well.

    data2 : :class:`stingray.Lightcurve` or :class:`~stingray.events.EventList` object
        The time series or event list from the reference band, or channel, of the dynamical
        cross spectrum. If :class:`~stingray.events.EventList`, ``dt`` must be specified as well.

    segment_size : float, default 1
         Length of the segment of light curve, default value is 1 (in whatever
         units the ``time`` array in the :class:`~stingray.Lightcurve` object uses).

    norm: {"leahy" | "frac" | "abs" | "none" }, optional, default "frac"
        The normalization of the periodogram to be used. The mean count rate that
        is used in the fractional normalization is selected with ``use_common_mean``.

    Other Parameters
    ----------------
    gti: 2-d float array
        ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]`` -- Good Time intervals.
        This choice overrides the GTIs in the single light curves. Use with
        care, especially if these GTIs have overlaps with the input
        object GTIs! If you're getting errors regarding your GTIs, don't
        use this and only give GTIs to the input object before making
        the cross spectrum.

    sample_time: float
        Compulsory for input :class:`~stingray.events.EventList` data. The time resolution of the
        lightcurve that is created internally from the input event lists. Drives the
        Nyquist frequency.

    use_common_mean: bool, default True
        Select the mean count rate used to normalize each segment. If ``True``,
        every segment is normalized by the mean count rate of the whole
        observation, so a change of count rate between segments shows up in the
        normalized powers. If ``False``, each segment is normalized by its own
        mean count rate. The latter is usually what one wants when comparing the
        columns of a dynamical spectrum with each other: with ``norm="frac"`` it
        removes the effect of a varying count rate at constant fractional rms,
        as produced by an rms-flux relation. Note that with ``use_common_mean``
        set to ``False`` the Poisson noise level follows each segment's own count
        rate, so a single noise level no longer applies to the whole matrix, and
        ``compute_rms`` returns the fractional rms of each segment relative to its
        own mean count rate.

    silent: bool, default False
        Do not show the progress bar while the segments are being transformed.

    Attributes
    ----------
    segment_size: float
        The size of each segment to average. Note that if the total
        duration of each input object in lc is not an integer multiple
        of the ``segment_size``, then any fraction left-over at the end of the
        time series will be lost.

    dyn_ps : np.ndarray
        The matrix of normalized squared absolute values of Fourier
        amplitudes. The axis are given by the ``freq``
        and ``time`` attributes.

    norm: {``leahy`` | ``frac`` | ``abs`` | ``none``}
        The normalization of the periodogram.

    freq: numpy.ndarray
        The array of mid-bin frequencies that the Fourier transform samples.

    time: numpy.ndarray
        The array of mid-point times of each interval used for the dynamical
        power spectrum.

    df: float
        The frequency resolution.

    dt: float
        The time resolution of the dynamical spectrum. It is **not** the time resolution of the
        input light curve. It is the integration time of each line of the dynamical power
        spectrum (typically, an integer multiple of ``segment_size``).

    m: int
        The number of averaged powers in each spectral bin (initially 1, it changes after rebinning).

    use_common_mean: bool
        Whether the normalization uses the mean count rate of the whole
        observation (``True``) or of each segment (``False``).

    nphots_all: numpy.ndarray
        The number of photons in each segment. For a cross spectrum, the
        geometric mean of the two light curves.
    """

    type = "crossspectrum"

    def __init__(
        self,
        data1=None,
        data2=None,
        segment_size=None,
        norm="frac",
        gti=None,
        sample_time=None,
        use_common_mean=True,
        silent=False,
    ):
        self.segment_size = segment_size
        self.sample_time = sample_time
        self.gti = gti
        self.norm = norm
        self.use_common_mean = use_common_mean
        self.silent = silent
        self.nphots_all = None

        if segment_size is None and data1 is None and data2 is None:
            self._initialize_empty()
            self.dyn_ps = None
            return

        if segment_size is None or data1 is None or data2 is None:
            raise TypeError("data1, data2, and segment_size must all be specified")

        if isinstance(data1, EventList) and sample_time is None:
            raise ValueError("To pass input event lists, please specify sample_time")
        elif isinstance(data1, Lightcurve):
            sample_time = data1.dt
            if segment_size > data1.tseg:
                raise ValueError(
                    "Length of the segment is too long to create any segments of the light curve!"
                )
        if segment_size < 2 * sample_time:
            raise ValueError("Length of the segment is too short to form a light curve!")

        self._make_matrix(data1, data2)

    def _make_matrix(self, data1, data2):
        """
        Create a matrix of powers for each time step and each frequency step.

        Time increases with row index, frequency with column index.

        Parameters
        ----------
        data1 : :class:`Lightcurve` or :class:`~stingray.events.EventList`
            The object providing the subject band/channel for the dynamical
            cross spectrum.
        data2 : :class:`Lightcurve` or :class:`~stingray.events.EventList`
            The object providing the reference band for the dynamical
            cross spectrum.
        """
        avg = AveragedCrossspectrum(
            data1,
            data2,
            dt=self.sample_time,
            segment_size=self.segment_size,
            norm=self.norm,
            gti=self.gti,
            use_common_mean=self.use_common_mean,
            silent=self.silent,
            save_all=True,
        )
        self.dyn_ps = np.array(avg.cs_all).T
        self.unnorm_conversion = _mean_conversion_factor(
            avg.cs_all, avg.unnorm_cs_all, axis=None if self.use_common_mean else 1
        )
        self.freq = avg.freq
        current_gti = avg.gti
        self.nphots1 = avg.nphots1
        self.nphots2 = avg.nphots2
        self.nphots_all = avg.nphots_all

        tstart, _ = time_intervals_from_gtis(current_gti, self.segment_size)

        self.time = tstart + 0.5 * self.segment_size
        self.df = avg.df
        self.dt = self.segment_size
        self.m = 1

    def rebin_frequency(self, df_new, method="average"):
        """
        Rebin the Dynamic Power Spectrum to a new frequency resolution.
        Rebinning is an in-place operation, i.e. will replace the existing
        ``dyn_ps`` attribute.

        While the new resolution does not need to be an integer of the previous frequency
        resolution, be aware that if this is the case, the last frequency bin will be cut
        off by the fraction left over by the integer division

        Parameters
        ----------
        df_new: float
            The new frequency resolution of the dynamical power spectrum.
            Must be larger than the frequency resolution of the old dynamical
            power spectrum!

        method: {"sum" | "mean" | "average"}, optional, default "average"
            This keyword argument sets whether the powers in the new bins
            should be summed or averaged.
        """
        new_dynspec_object = copy.deepcopy(self)
        freq_new, dynspec_new, _, step = rebin_data(
            self.freq, np.asanyarray(self.dyn_ps).T, dx_new=df_new, method=method
        )

        new_dynspec_object.freq = freq_new
        new_dynspec_object.dyn_ps = dynspec_new.T
        new_dynspec_object.df = df_new
        new_dynspec_object.m = int(step) * self.m

        return new_dynspec_object

    def rebin_time(self, dt_new, method="average"):
        """
        Rebin the Dynamic Power Spectrum to a new time resolution.

        Note: this is *not* changing the time resolution of the input light
        curve! ``dt`` is the integration time of each line of the dynamical power
        spectrum (typically, an integer multiple of ``segment_size``).

        While the new resolution does not need to be an integer of the previous time
        resolution, be aware that if this is the case, the last time bin will be cut
        off by the fraction left over by the integer division

        If there are gaps in the data, the binning starts again after each gap, and the
        incomplete bin before the gap is dropped. This way, all new bins average the same
        number of spectra, and there are no bins inside the gaps. Stretches of data shorter
        than ``dt_new`` are lost: to combine them, use :meth:`rebin_by_n_intervals`.

        Parameters
        ----------
        dt_new: float
            The new time resolution of the dynamical power spectrum.
            Must be larger than the time resolution of the old dynamical power
            spectrum, and not longer than the longest stretch of data without gaps!

        method: {"sum" | "mean" | "average"}, optional, default "average"
            This keyword argument sets whether the powers in the new bins
            should be summed or averaged.

        Returns
        -------
        new_dynspec_object: :class:`DynamicalCrossspectrum` or :class:`DynamicalPowerspectrum`
            A new object, rebinned to the new time resolution.
        """
        if dt_new < self.dt:
            raise ValueError("New time resolution must be larger than old time resolution!")

        # Uninterrupted stretches of data, at least as long as the new bins.
        # Time is measured in segments, so that all stretches have the same exact bin size.
        segments_per_bin = np.round(dt_new / self.dt, 9)
        gaps = np.flatnonzero(np.diff(self.time) > 1.01 * self.dt) + 1
        stretches = np.split(np.arange(len(self.time)), gaps)
        stretches = [s for s in stretches if s.size >= segments_per_bin]
        if len(stretches) == 0:
            raise ValueError(
                "No stretch of data without gaps is as long as the new time resolution!"
            )

        def rebin(data, method):
            """Rebin each stretch by itself. Return bin centers, new data, segments per bin."""
            data = np.asanyarray(data)
            results = [
                rebin_data(s, data[..., s], segments_per_bin, method=method, dx=1)
                for s in stretches
            ]
            centers, values, _, steps = zip(*results)
            return centers, np.concatenate(values, axis=-1), steps[0]

        new_dynspec_object = copy.deepcopy(self)
        centers, new_dynspec_object.dyn_ps, step = rebin(self.dyn_ps, method)
        new_dynspec_object.time = np.concatenate(
            [self.time[s[0]] + (c - s[0]) * self.dt for c, s in zip(centers, stretches)]
        )
        new_dynspec_object.dt = dt_new
        new_dynspec_object.m = int(step) * self.m
        if np.size(getattr(self, "unnorm_conversion", 1)) > 1:
            new_dynspec_object.unnorm_conversion = rebin(self.unnorm_conversion, "average")[1]
        if self.nphots_all is not None:
            new_dynspec_object.nphots_all = rebin(self.nphots_all, "average")[1]
        if getattr(self, "poisson_power", None) is not None:
            new_dynspec_object.poisson_power = rebin(self.poisson_power, method)[1]
        return new_dynspec_object

    def rebin_by_n_intervals(self, n, method="average"):
        """
        Rebin the Dynamic Power Spectrum to a new time resolution, by summing contiguous intervals.

        This is different from :meth:`rebin_time` in that it averages ``n`` consecutive
        intervals regardless of their distance in time, so it also combines intervals on
        opposite sides of a gap. The time of each new bin is the mean time of its intervals,
        which can fall inside a gap, and ``dt`` is the total duration of the ``n`` intervals,
        without the gap. ``rebin_time`` never combines data across gaps.

        Parameters
        ----------
        n: int
            The number of intervals to be combined into one.

        method: {"sum" | "mean" | "average"}, optional, default "average"
            This keyword argument sets whether the powers in the new bins
            should be summed or averaged.

        Returns
        -------
        new_dynspec_object: :class:`DynamicalCrossspectrum` or :class:`DynamicalPowerspectrum`
            A new object, rebinned to the new time resolution.
        """
        if not np.issubdtype(type(n), np.integer):
            warnings.warn("n must be an integer. Casting to int")

            n = int(n)

        if n == 1:
            return copy.deepcopy(self)
        if n < 1:
            raise ValueError("n must be >= 1")

        new_dynspec_object = copy.deepcopy(self)

        dynspec_new = []
        time_new = []
        for i, data in enumerate(self.dyn_ps.T):
            if i % n == 0:
                count = 1
                bin_counts = data.copy()
                bin_times = self.time[i]
            else:
                count += 1
                bin_counts += data
                bin_times += self.time[i]
            if count == n:
                if method in ["mean", "average"]:
                    bin_counts /= n
                dynspec_new.append(bin_counts)
                bin_times /= n
                time_new.append(bin_times)

        new_dynspec_object.time = np.array(time_new)
        new_dynspec_object.dyn_ps = np.array(dynspec_new).T
        new_dynspec_object.dt *= n
        new_dynspec_object.m = n * self.m
        if np.size(getattr(self, "unnorm_conversion", 1)) > 1:
            conv = np.asanyarray(self.unnorm_conversion)
            nkeep = (conv.size // n) * n
            new_dynspec_object.unnorm_conversion = conv[:nkeep].reshape(-1, n).mean(axis=1)
        if self.nphots_all is not None:
            nphots_all = np.asanyarray(self.nphots_all)
            nkeep = (nphots_all.size // n) * n
            new_dynspec_object.nphots_all = nphots_all[:nkeep].reshape(-1, n).mean(axis=1)
        if getattr(self, "poisson_power", None) is not None:
            level = np.asanyarray(self.poisson_power)
            nkeep = (level.size // n) * n
            level = level[:nkeep].reshape(-1, n).sum(axis=1)
            if method in ["mean", "average"]:
                level /= n
            new_dynspec_object.poisson_power = level

        return new_dynspec_object

    def trace_maximum(
        self,
        min_freq=None,
        max_freq=None,
        smooth_bins=None,
        interpolate=False,
        track=False,
        max_drift=None,
        jump_penalty=8.0,
        continuum=None,
    ):
        """
        Return the indices of the maximum powers in each segment
        :class:`~stingray.Powerspectrum` between specified frequencies.

        For cross spectra, the real part of the power is used. NaN powers are ignored.

        Parameters
        ----------
        min_freq: float, default ``None``
            The lower frequency bound.

        max_freq: float, default ``None``
            The upper frequency bound.

        Other Parameters
        ----------------
        smooth_bins: int, default ``None``
            Before looking for the maximum, average the powers of each segment over
            this many neighbouring frequency bins. A width close to that of the QPO
            makes a broad QPO stand out against single-bin noise peaks, which
            otherwise are often picked when the signal is weak.

        interpolate: bool, default ``False``
            Refine each maximum to a fraction of a bin by drawing a parabola through
            the peak bin and its two neighbours. The returned indices are then
            floats; the frequency is ``freq[0] + index * df``.

        track: bool, default ``False``
            Instead of taking each segment on its own, find the single track through
            all segments that collects the most power, with a cost for moving between
            segments. This follows a QPO that is too weak to find in single segments.
            Each segment's (smoothed) powers are first expressed in units of their
            scatter around the median, so ``min_freq`` and ``max_freq`` should leave
            out any steep red-noise continuum, which would otherwise attract the track.

        max_drift: float, default ``None``
            Only with ``track``. Typical change of the QPO frequency, in Hz, between
            segments ``dt`` apart. Moving by ``d`` costs ``0.5 * (d / max_drift)**2``;
            across a gap of ``n * dt``, ``max_drift`` is multiplied by ``n``, so
            the QPO can move further while no data were taken. By default, it is
            estimated from the data, from how far the per-segment maximum moves
            between consecutive segments without gaps: these moves are separated
            into small moves of the QPO and large hops between unrelated noise peaks,
            and the scatter of the small moves is used (at least one bin). This
            works even when most per-segment maxima are noise.

        jump_penalty: float, default 8
            Only with ``track``. Cost of a jump, in units of the power scatter. A move
            that would cost more than this (with the default, more than four times
            ``max_drift``) counts as a jump. The track jumps only if the power
            gained at the new frequency over the next segments exceeds this cost, so
            real jumps of the QPO are followed while single noise peaks are not.

        continuum: ``None``, ``"median"`` or array, default ``None``
            Remove a continuum (e.g. red noise) before looking for the maximum.
            Otherwise, a continuum that rises towards low frequencies attracts the
            maximum to ``min_freq``. With ``"median"``, the continuum is the median
            power over time at each frequency; an array (with the shape of ``dyn_ps``,
            or one value per frequency) is used as the continuum model instead. The
            continuum is subtracted, and the result divided by its scatter over time
            at each frequency, which works for any normalization and also for
            cospectra, whose powers scatter around zero. This costs some sensitivity
            to weak QPOs, especially if they stay at the same frequency for long,
            so use it only when there is a continuum to remove.

        Warns
        -----
        UserWarning
            If the maximum sits at the edge of the band (within one smoothing width
            of ``min_freq`` or ``max_freq``) in more than half of the segments, which
            usually means that it follows a continuum rather than a QPO.
        UserWarning
            With ``track=True``, if the track is barely better than chance. Tracks are
            also fitted through copies of the data in which each segment is shifted
            in frequency by a random amount, so that no continuous track exists; if
            the median power along the real track exceeds that along these copies by
            less than once the noise scatter (a gain below 1), the track probably follows
            noise in a good fraction of the segments.

            Neither check is done in bands narrower than ten smoothing widths, where
            there is too little noise to compare with.

        Returns
        -------
        max_positions : np.array
            The array of indices (into ``freq``) of the maximum power in each segment
            having frequency between ``min_freq`` and ``max_freq``.

        Examples
        --------
        >>> dps = DynamicalCrossspectrum()
        >>> dps.freq = np.arange(5) * 1.0
        >>> dps.dyn_ps = np.array([[1, 4, 4, 1, 1], [1, 1, 4, 3, 1]]).T
        >>> assert np.array_equal(dps.trace_maximum(), [1, 2])
        >>> assert np.allclose(dps.trace_maximum(interpolate=True), [1.5, 2.25])
        """
        from .fourier import (
            _best_track,
            _drift_from_peaks,
            _parabolic_peak,
            _peak_scores,
            _smooth_along_frequency,
            _standardize_over_time,
            _track_gain,
        )

        freq = np.asarray(self.freq)
        if min_freq is None:
            min_freq = np.min(freq)
        if max_freq is None:
            max_freq = np.max(freq)

        band = np.flatnonzero((freq >= min_freq) & (freq <= max_freq))
        power = np.real(np.asarray(self.dyn_ps)[band]).astype(float)
        if isinstance(continuum, str):
            if continuum != "median":
                raise ValueError(f"Unknown continuum option '{continuum}': use 'median'")
            if power.shape[1] < 3:
                raise ValueError("continuum='median' needs at least 3 segments")
            power = _standardize_over_time(power)
        elif continuum is not None:
            power = _standardize_over_time(power, np.real(np.asarray(continuum))[band])
        power, weight = _smooth_along_frequency(power, smooth_bins)
        finite = np.isfinite(power)
        score = np.where(finite, _peak_scores(power) * weight, np.nan)

        # The warnings below need a band much wider than the smoothing window
        edge = max(int(smooth_bins or 1), 1)
        nband = band.size
        wide_band = nband >= 10 * edge

        if track:
            df = freq[1] - freq[0]
            steps = np.ones(power.shape[1] - 1)
            time, dt = getattr(self, "time", None), getattr(self, "dt", None)
            if time is not None and dt is not None:
                steps = np.maximum(np.diff(np.asarray(time, dtype=float)) / dt, 1.0)
            if max_drift is None:
                max_drift = _drift_from_peaks(score, steps < 1.5) * df
            sigma = max_drift / df * steps
            score = np.nan_to_num(score)
            max_idx = _best_track(score, sigma, float(jump_penalty))
            gain, null_scatter = _track_gain(score, max_idx, sigma) if wide_band else (np.inf, 0)
            if gain < 1:
                noise = ", consistent with noise" if gain < 3 * null_scatter else ""
                warnings.warn(
                    f"The track may not follow a QPO: its gain over chance is only {gain:.2f}{noise}. "
                    "The gain is the power along the track minus that along tracks through "
                    "scrambled data, in units of the noise scatter; below 1, the track often "
                    "follows noise. Average more "
                    "spectra per segment (e.g. rebin_time() or a longer segment_size: n times "
                    "more multiply the gain by about sqrt(n) or more), increase smooth_bins up to "
                    "about the QPO width, or try continuum='median' if there is red noise. If "
                    "the band is narrower than about ten QPO widths, widen it.",
                    UserWarning,
                )
        else:
            if not np.all(np.any(finite, axis=0)):
                raise ValueError("Some segments have no finite power between min_freq and max_freq")
            max_idx = np.argmax(np.where(finite, score, -np.inf), axis=0)

        if wide_band:
            at_edge = np.mean((max_idx < edge) | (max_idx >= nband - edge))
            if at_edge > 0.5:
                warnings.warn(
                    f"The maximum is within {edge} bin(s) of the band edge (min_freq or "
                    f"max_freq) in {at_edge:.0%} of the segments: it is probably following a "
                    "continuum, such as red noise, rather than a QPO. Try continuum='median', "
                    "or move min_freq and max_freq away from the continuum. If the QPO is "
                    "really at the edge, widen the band.",
                    UserWarning,
                )

        if interpolate:
            return band[0] + _parabolic_peak(power, max_idx)
        return band[max_idx]

    def shift_and_add(self, f0_list, nbins=100, output_obj_type=AveragedCrossspectrum, rebin=None):
        """Shift and add the dynamical cross spectrum.

        This is the basic operation for the shift-and-add operation used to track
        kHz QPOs in X-ray binaries (e.g. Méndez et al. 1998, ApJ, 494, 65).

        Parameters
        ----------
        f0_list : list of float
            List of central frequencies

        Other parameters
        ----------------
        nbins : int, default 100
            Number of bins to extract
        rebin : int, default None
            Rebin the final spectrum by this factor. At the moment, the rebinning
            is linear.
        output_obj_type : class, default :class:`AveragedCrossspectrum`
            The type of the output object. Can be, e.g. :class:`AveragedCrossspectrum` or
            :class:`~stingray.AveragedPowerspectrum`.

        Returns
        -------
        output: :class:`~stingray.AveragedPowerspectrum` or :class:`AveragedCrossspectrum`
            The final averaged power spectrum.

        Examples
        --------
        >>> power_list = [[2, 5, 2, 2, 2], [1, 1, 5, 1, 1], [3, 3, 3, 5, 3]]
        >>> power_list = np.array(power_list).T
        >>> freqs = np.arange(5) * 0.1
        >>> f0_list = [0.1, 0.2, 0.3, 0.4]
        >>> dps = DynamicalCrossspectrum()
        >>> dps.dyn_ps = power_list
        >>> dps.freq = freqs
        >>> dps.df = 0.1
        >>> dps.m = 1
        >>> output = dps.shift_and_add(f0_list, nbins=5)
        >>> assert np.array_equal(output.m, [2, 3, 3, 3, 2])
        >>> assert np.array_equal(output.power, [2. , 2. , 5. , 2. , 1.5])
        >>> assert np.allclose(output.freq, [0.05, 0.15, 0.25, 0.35, 0.45])
        """
        from .fourier import shift_and_add

        final_freqs, final_powers, count = shift_and_add(
            self.freq, self.dyn_ps.T, f0_list, nbins=nbins, M=self.m, df=self.df, rebin=rebin
        )

        output = output_obj_type()
        good = ~np.isnan(final_powers)

        output.freq = final_freqs[good]
        output.power = final_powers[good]
        output.m = count[good]
        output.df = self.df if rebin is None else self.df * rebin
        output.norm = self.norm
        output.gti = self.gti
        output.segment_size = self.segment_size

        return output

    def power_colors(
        self,
        freq_edges=[1 / 256, 1 / 32, 0.25, 2.0, 16.0],
        freqs_to_exclude=None,
        poisson_power=0,
    ):
        """
        Compute the power colors of the dynamical power spectrum.

        See Heil et al. 2015, MNRAS, 448, 3348

        Parameters
        ----------
        freq_edges: iterable
            The edges of the frequency bins to be used for the power colors.

        freqs_to_exclude : 1-d or 2-d iterable, optional, default None
            The ranges of frequencies to exclude from the calculation of the power color.
            For example, the frequencies containing strong QPOs.
            A 1-d iterable should contain two values for the edges of a single range. (E.g.
            ``[0.1, 0.2]``). ``[[0.1, 0.2], [3, 4]]`` will exclude the ranges 0.1-0.2 Hz and
            3-4 Hz.

        poisson_power : float or iterable, optional, default 0
            The Poisson noise level of the power spectrum. If iterable, it should have the same
            length as ``freq``. (This might apply to the case of a power spectrum with a
            strong dead time distortion). If 2-D, it should have the same shape as ``dyn_ps``,
            and each column is used as the Poisson level of the corresponding spectrum.

        Returns
        -------
        pc0: np.ndarray
        pc0_err: np.ndarray
        pc1: np.ndarray
        pc1_err: np.ndarray
            The power colors for each spectrum and their respective errors
        """
        power_colors = []
        if np.iscomplexobj(self.dyn_ps):
            warnings.warn("When using power_colors, complex powers will be cast to real.")

        per_column = np.ndim(poisson_power) == 2
        for i, ps in enumerate(self.dyn_ps.T):
            power_colors.append(
                power_color(
                    self.freq,
                    ps.real,
                    freq_edges=freq_edges,
                    freqs_to_exclude=freqs_to_exclude,
                    df=self.df,
                    poisson_power=poisson_power[:, i] if per_column else poisson_power,
                    m=self.m,
                )
            )

        pc0, pc0_err, pc1, pc1_err = np.array(power_colors).T
        return pc0, pc0_err, pc1, pc1_err

    def compute_rms(self, min_freq, max_freq, poisson_noise_level=0):
        """
        Compute the fractional rms amplitude in the power spectrum
        between two frequencies.

        Parameters
        ----------
        min_freq: float
            The lower frequency bound for the calculation.

        max_freq: float
            The upper frequency bound for the calculation.

        Other parameters
        ----------------
        poisson_noise_level : float or iterable, default 0
            This is the Poisson noise level of the PDS with same
            normalization as the PDS. If iterable, it should contain one level
            per spectrum, e.g. ``poisson_power`` of a ``DynamicalPowerspectrum``
            with ``use_common_mean=False``.

        Returns
        -------
        rms: float
            The fractional rms amplitude contained between ``min_freq`` and
            ``max_freq``. If ``use_common_mean`` is ``True``, it is relative to the
            mean count rate of the whole observation, otherwise to the mean count
            rate of each segment.

        rms_err: float
            The error on the fractional rms amplitude.

        """
        nspec = self.dyn_ps.shape[1]
        conversion = np.broadcast_to(self.unnorm_conversion, nspec)
        noise_levels = np.broadcast_to(poisson_noise_level, nspec)
        dyn_ps_unnorm = self.dyn_ps / self.unnorm_conversion
        if not self.use_common_mean:
            nphots = self.nphots_all
        elif not hasattr(self, "nphots"):
            nphots = (self.nphots1 * self.nphots2) ** 0.5
        else:
            nphots = self.nphots
        nphots = np.broadcast_to(nphots, nspec)

        good = (self.freq >= min_freq) & (self.freq <= max_freq)

        M_freq = self.m
        if isinstance(self.m, Iterable):
            M_freq = self.m[good]

        rmss = []
        rms_errs = []

        for i, unnorm_powers in enumerate(dyn_ps_unnorm.T):
            # With ``use_common_mean=False`` the conversion factor, the Poisson
            # level and the number of photons differ from segment to segment.
            poisson_noise_unnorm = noise_levels[i] / conversion[i]
            r, re = get_rms_from_unnorm_periodogram(
                unnorm_powers[good],
                nphots[i],
                self.df,
                M=M_freq,
                poisson_noise_unnorm=poisson_noise_unnorm,
                segment_size=self.segment_size,
                kind="frac",
            )

            rmss.append(r)
            rms_errs.append(re)
        return rmss, rms_errs


def crossspectrum_from_time_array(
    times1,
    times2,
    dt,
    segment_size=None,
    gti=None,
    norm="none",
    power_type="all",
    silent=False,
    fullspec=False,
    use_common_mean=True,
    save_all=False,
    channels_overlap=False,
    ft_method="fft",
):
    """Calculate AveragedCrossspectrum from two arrays of event times.

    Parameters
    ----------
    times1 : ``np.array``
        Event arrival times of channel 1
    times2 : ``np.array``
        Event arrival times of channel 2
    dt : float
        The time resolution of the intermediate light curves
        (sets the Nyquist frequency)

    Other parameters
    ----------------
    segment_size : float
        The length, in seconds, of the light curve segments that will be averaged
    gti: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
        Good Time intervals. Defaults to the common GTIs from the two input
        objects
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
    channels_overlap: bool, default False
        If True, the reference band contains all the photons of the subject band.
        This happens, for example, when calculating covariance spectra (see, e.g.,
        the docs for ``CovarianceSpectrum``). This will generally be false in a
        single cross spectrum.
    ft_method : str, default "fft"
        How to Fourier-transform each segment. "fft" bins the events and uses
        the FFT; "nufft" uses the non-uniform FFT of the unbinned events, which
        requires the optional ``finufft`` package.

    Returns
    -------
    spec : :class:`~stingray.AveragedCrossspectrum` or :class:`~stingray.Crossspectrum`
        The output cross spectrum.
    """
    force_averaged = segment_size is not None
    # Suppress progress bar for single periodogram
    silent = silent or (segment_size is None)
    results = avg_cs_from_timeseries(
        times1,
        times2,
        gti,
        segment_size,
        dt,
        norm=norm,
        use_common_mean=use_common_mean,
        fullspec=fullspec,
        silent=silent,
        power_type=power_type,
        return_auxil=True,
        return_subcs=save_all,
        ft_method=ft_method,
    )

    return _create_crossspectrum_from_result_table(
        results, force_averaged=force_averaged, channels_overlap=channels_overlap
    )


def crossspectrum_from_events(
    events1,
    events2,
    dt,
    segment_size=None,
    norm="none",
    power_type="all",
    silent=False,
    fullspec=False,
    use_common_mean=True,
    gti=None,
    save_all=False,
    channels_overlap=False,
    ft_method="fft",
):
    """Calculate AveragedCrossspectrum from two event lists

    Parameters
    ----------
    events1 : :class:`~stingray.events.EventList`
        Events from channel 1
    events2 : :class:`~stingray.events.EventList`
        Events from channel 2
    dt : float
        The time resolution of the intermediate light curves
        (sets the Nyquist frequency)

    Other parameters
    ----------------
    segment_size : float, default None
        The length, in seconds, of the light curve segments that will be averaged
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
    gti: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
        Good Time intervals. Defaults to the common GTIs from the two input
        objects
    channels_overlap: bool, default False
        If True, the reference band contains all the photons of the subject band.
        This happens, for example, when calculating covariance spectra (see, e.g.,
        the docs for ``CovarianceSpectrum``). This will generally be false in a
        single cross spectrum.
    ft_method : str, default "fft"
        How to Fourier-transform each segment. "fft" bins the events and uses
        the FFT; "nufft" uses the non-uniform FFT of the unbinned events, which
        requires the optional ``finufft`` package.

    Returns
    -------
    spec : :class:`~stingray.AveragedCrossspectrum` or :class:`~stingray.Crossspectrum`
        The output cross spectrum.
    """
    _check_events_not_empty("cross spectrum", events1, events2)

    if gti is None:
        gti = cross_two_gtis(events1.gti, events2.gti)

    dt = events1.suggest_compatible_dt(dt)

    return crossspectrum_from_time_array(
        events1.time,
        events2.time,
        dt,
        segment_size,
        gti,
        norm=norm,
        power_type=power_type,
        silent=silent,
        fullspec=fullspec,
        use_common_mean=use_common_mean,
        save_all=save_all,
        channels_overlap=channels_overlap,
        ft_method=ft_method,
    )


def crossspectrum_from_lightcurve(
    lc1,
    lc2,
    segment_size=None,
    norm="none",
    power_type="all",
    silent=False,
    fullspec=False,
    use_common_mean=True,
    gti=None,
    save_all=False,
    channels_overlap=False,
):
    """Calculate AveragedCrossspectrum from two light curves

    Parameters
    ----------
    lc1 : `stingray.Lightcurve`
        Light curve from channel 1
    lc2 : `stingray.Lightcurve`
        Light curve from channel 2

    Other parameters
    ----------------
    segment_size : float, default None
        The length, in seconds, of the light curve segments that will be averaged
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
    gti: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
        Good Time intervals. Defaults to the common GTIs from the two input
        objects
    save_all : bool, default False
        Save all intermediate spectra used for the final average. Use with care.
        This is likely to fill up your RAM on medium-sized datasets, and to
        slow down the computation when rebinning.
    channels_overlap: bool, default False
        If True, the reference band contains all the photons of the subject band.
        This happens, for example, when calculating covariance spectra (see, e.g.,
        the docs for ``CovarianceSpectrum``). This will generally be false in a
        single cross spectrum.

    Returns
    -------
    spec : :class:`~stingray.AveragedCrossspectrum` or :class:`~stingray.Crossspectrum`
        The output cross spectrum.
    """
    force_averaged = segment_size is not None
    # Suppress progress bar for single periodogram
    silent = silent or (segment_size is None)
    if gti is None:
        gti = cross_two_gtis(lc1.gti, lc2.gti)

    results = avg_cs_from_timeseries(
        lc1.time,
        lc2.time,
        gti,
        segment_size,
        lc1.dt,
        norm=norm,
        use_common_mean=use_common_mean,
        fullspec=fullspec,
        silent=silent,
        power_type=power_type,
        fluxes1=lc1.counts,
        fluxes2=lc2.counts,
        errors1=lc1._gaussian_counts_err(),
        errors2=lc2._gaussian_counts_err(),
        return_auxil=True,
        return_subcs=save_all,
    )

    return _create_crossspectrum_from_result_table(
        results, force_averaged=force_averaged, channels_overlap=channels_overlap
    )


def crossspectrum_from_timeseries(
    ts1,
    ts2,
    flux_attr,
    error_flux_attr=None,
    segment_size=None,
    norm="none",
    power_type="all",
    silent=False,
    fullspec=False,
    use_common_mean=True,
    gti=None,
    save_all=False,
    channels_overlap=False,
):
    """Calculate AveragedCrossspectrum from two time series

    Parameters
    ----------
    ts1 : `stingray.StingrayTimeseries`
        Time series from channel 1
    ts2 : `stingray.StingrayTimeseries`
        Time series from channel 2
    flux_attr : `str`
        What attribute of the time series will be used.

    Other parameters
    ----------------
    error_flux_attr : `str`
        What attribute of the time series will be used as error bar.
    segment_size : float, default None
        The length, in seconds, of the light curve segments that will be averaged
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
    gti: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
        Good Time intervals. Defaults to the common GTIs from the two input
        objects
    save_all : bool, default False
        Save all intermediate spectra used for the final average. Use with care.
        This is likely to fill up your RAM on medium-sized datasets, and to
        slow down the computation when rebinning.
    channels_overlap: bool, default False
        If True, the reference band contains all the photons of the subject band.
        This happens, for example, when calculating covariance spectra (see, e.g.,
        the docs for ``CovarianceSpectrum``). This will generally be false in a
        single cross spectrum.

    Returns
    -------
    spec : :class:`~stingray.AveragedCrossspectrum` or :class:`~stingray.Crossspectrum`
        The output cross spectrum.
    """
    force_averaged = segment_size is not None
    # Suppress progress bar for single periodogram
    silent = silent or (segment_size is None)
    if gti is None:
        gti = cross_two_gtis(ts1.gti, ts2.gti)

    err1 = err2 = None
    if error_flux_attr is not None:
        err1 = getattr(ts1, error_flux_attr)
        err2 = getattr(ts2, error_flux_attr)

    results = avg_cs_from_timeseries(
        ts1.time,
        ts2.time,
        gti,
        segment_size,
        ts1.dt,
        norm=norm,
        use_common_mean=use_common_mean,
        fullspec=fullspec,
        silent=silent,
        power_type=power_type,
        fluxes1=getattr(ts1, flux_attr),
        fluxes2=getattr(ts2, flux_attr),
        errors1=err1,
        errors2=err2,
        return_auxil=True,
        return_subcs=save_all,
    )

    return _create_crossspectrum_from_result_table(
        results, force_averaged=force_averaged, channels_overlap=channels_overlap
    )


def crossspectrum_from_lc_iterable(
    iter_lc1,
    iter_lc2,
    dt,
    segment_size,
    norm="none",
    power_type="all",
    silent=False,
    fullspec=False,
    use_common_mean=True,
    gti=None,
    save_all=False,
    channels_overlap=False,
):
    """Calculate AveragedCrossspectrum from two light curves

    Parameters
    ----------
    iter_lc1 : iterable of `stingray.Lightcurve` objects or ``np.array``
        Light curves from channel 1. If arrays, use them as counts
    iter_lc1 : iterable of `stingray.Lightcurve` objects or ``np.array``
        Light curves from channel 2. If arrays, use them as counts
    dt : float
        The time resolution of the light curves
        (sets the Nyquist frequency)
    segment_size : float
        The length, in seconds, of the light curve segments that will be averaged

    Other parameters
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
    gti: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
        Good Time intervals. The GTIs of the input light curves are
        intersected with these.
    channels_overlap: bool, default False
        If True, the reference band contains all the photons of the subject band.
        This happens, for example, when calculating covariance spectra (see, e.g.,
        the docs for ``CovarianceSpectrum``). This will generally be false in a
        single cross spectrum.

    Returns
    -------
    spec : :class:`~stingray.AveragedCrossspectrum` or :class:`~stingray.Crossspectrum`
        The output cross spectrum.
    """

    force_averaged = segment_size is not None
    # Suppress progress bar for single periodogram
    silent = silent or (segment_size is None)

    common_gti = gti

    def iterate_lc_counts(iter_lc):
        for lc in iter_lc:
            if hasattr(lc, "counts"):
                n_bin = np.rint(segment_size / lc.dt).astype(int)

                gti = lc.gti
                if common_gti is not None:
                    gti = cross_two_gtis(common_gti, lc.gti)

                err = lc._gaussian_counts_err()

                flux_iterable = get_flux_iterable_from_segments(
                    lc.time, gti, segment_size, n_bin, fluxes=lc.counts, errors=err
                )
                for out in flux_iterable:
                    yield out
            else:
                yield lc

    results = avg_cs_from_iterables(
        iterate_lc_counts(iter_lc1),
        iterate_lc_counts(iter_lc2),
        dt,
        norm=norm,
        use_common_mean=use_common_mean,
        silent=silent,
        fullspec=fullspec,
        power_type=power_type,
        return_auxil=True,
        return_subcs=save_all,
    )
    return _create_crossspectrum_from_result_table(
        results, force_averaged=force_averaged, channels_overlap=channels_overlap
    )


def _create_crossspectrum_from_result_table(table, force_averaged=False, channels_overlap=False):
    """Copy the columns and metadata from the results of
    ``stingray.fourier.avg_cs_from_XX`` functions into
    :class:`~stingray.AveragedCrossspectrum` or :class:`~stingray.Crossspectrum` objects.

    By default, allocates a Crossspectrum object if the number of
    averaged spectra is 1, otherwise an AveragedCrossspectrum.
    If the user specifies ``force_averaged=True``, it always allocates
    an AveragedCrossspectrum.

    Parameters
    ----------
    table : `astropy.table.Table`
        results of `avg_cs_from_iterables` or `avg_cs_from_iterables_quick`

    Other parameters
    ----------------
    force_averaged : bool, default False

    channels_overlap: bool, default False
        If True, the reference band contains all the photons of the subject band.
        This happens, for example, when calculating covariance spectra (see, e.g.,
        the docs for ``CovarianceSpectrum``). This will generally be false in a
        single cross spectrum.

    Returns
    -------
    spec : :class:`~stingray.AveragedCrossspectrum` or :class:`~stingray.Crossspectrum`
        The output cross spectrum.
    """
    if table is None:
        raise ValueError(
            "No usable segments were found to compute the cross spectrum: "
            "the input data are empty or have zero counts."
        )
    if table.meta["m"] > 1 or force_averaged:
        cs = AveragedCrossspectrum()
        cs.pds1 = AveragedCrossspectrum()
        cs.pds2 = AveragedCrossspectrum()
    else:
        cs = Crossspectrum()
        cs.pds1 = Crossspectrum()
        cs.pds2 = Crossspectrum()

    cs.freq = cs.pds1.freq = cs.pds2.freq = np.array(table["freq"])
    cs.norm = cs.pds1.norm = cs.pds2.norm = table.meta["norm"]

    cs.power = np.array(table["power"])
    cs.pds1.power = np.array(table["pds1"])
    cs.pds2.power = np.array(table["pds2"])
    cs.unnorm_power = np.array(table["unnorm_power"])
    cs.pds1.unnorm_power = np.array(table["unnorm_pds1"])
    cs.pds2.unnorm_power = np.array(table["unnorm_pds2"])

    cs.pds1.type = cs.pds2.type = "powerspectrum"

    if "subcs" in table.meta:
        cs.cs_all = np.array(table.meta["subcs"])
        cs.unnorm_cs_all = np.array(table.meta["unnorm_subcs"])
        cs.nphots_all = np.array(table.meta["nphots_subcs"])

    for attr, val in table.meta.items():
        if not attr.endswith("subcs"):
            setattr(cs, attr, val)
            setattr(cs.pds1, attr, val)
            setattr(cs.pds2, attr, val)

    cs.err_dist = "poisson"
    if cs.variance is not None:
        cs.err_dist = cs.pds1.err_dist = cs.pds2.err_dist = "gauss"

    # Transform nphods1 in nphots for pds1, etc.
    for attr, val in table.meta.items():
        if attr.endswith("1"):
            setattr(cs.pds1, attr[:-1], val)
        if attr.endswith("2"):
            setattr(cs.pds2, attr[:-1], val)

    mean = table.meta["mean"]
    nph = table.meta["nphots"]
    cs.mean = mean
    cs.channels_overlap = channels_overlap

    cs.nph = nph
    cs._calculate_errors()
    return cs
