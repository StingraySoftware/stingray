import copy
import warnings
from collections.abc import Generator, Iterable

import numpy as np
import scipy

from stingray.crossspectrum import AveragedCrossspectrum, Crossspectrum, DynamicalCrossspectrum
from stingray.stats import pds_probability, amplitude_upper_limit, pds_detection_level

from .events import EventList, _check_events_not_empty
from .gti import cross_two_gtis, time_intervals_from_gtis, create_gti_mask

from .lightcurve import Lightcurve
from .fourier import avg_pds_from_iterable, unnormalize_periodograms, normalize_periodograms
from .fourier import avg_pds_from_timeseries, FT_METHODS
from .fourier import get_flux_iterable_from_segments
from .fourier import poisson_level, _unnormalized_noise_level
from .fourier import get_rms_from_unnorm_periodogram


__all__ = [
    "Powerspectrum",
    "AveragedPowerspectrum",
    "DynamicalPowerspectrum",
    "GtiCorrPowerspectrum",
    "powerspectrum_from_time_array",
    "powerspectrum_from_events",
    "powerspectrum_from_lightcurve",
    "powerspectrum_from_timeseries",
    "powerspectrum_from_lc_iterable",
]


class Powerspectrum(Crossspectrum):
    """
    Make a :class:`~stingray.Powerspectrum` (also called periodogram) from a (binned)
    light curve. Periodograms can be normalized by either Leahy normalization,
    fractional rms normalization, absolute rms normalization, or not at all.

    You can also make an empty :class:`~stingray.Powerspectrum` object to populate with
    your own fourier-transformed data (this can sometimes be useful when making
    binned power spectra).

    Parameters
    ----------
    data: :class:`stingray.Lightcurve` object, optional, default ``None``
        The light curve data to be Fourier-transformed.

    norm: {"leahy" | "frac" | "abs" | "none" }, optional, default "frac"
        The normaliation of the power spectrum to be used. Options are
        "leahy", "frac", "abs" and "none", default is "frac".

    Other Parameters
    ----------------
    gti: 2-d float array
        ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]`` -- Good Time intervals.
        This choice overrides the GTIs in the single light curves. Use with
        care, especially if these GTIs have overlaps with the input
        object GTIs! If you're getting errors regarding your GTIs, don't
        use this and only give GTIs to the input object before making
        the power spectrum.

    skip_checks: bool
        Skip initial checks, for speed or other reasons (you need to trust your
        inputs!).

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
    norm: {"leahy" | "frac" | "abs" | "none" }
        The normalization of the power spectrum.

    freq: numpy.ndarray
        The array of mid-bin frequencies that the Fourier transform samples.

    power: numpy.ndarray
        The array of normalized squared absolute values of Fourier
        amplitudes.

    power_err: numpy.ndarray
        The uncertainties of ``power``.
        An approximation for each bin given by ``power_err= power/sqrt(m)``.
        Where ``m`` is the number of power averaged in each bin (by frequency
        binning, or averaging power spectra of segments of a light curve).
        Note that for a single realization (``m=1``) the error is equal to the
        power.

    unnorm_power: numpy.ndarray
        The array of unnormalized powers

    unnorm_power_err: numpy.ndarray
        The uncertainties of ``unnorm_power``.

    df: float
        The frequency resolution.

    m: int
        The number of averaged powers in each bin.

    n: int
        The number of data points in the light curve.

    nphots: float
        The total number of photons in the light curve.

    ft_method: str
        How the spectrum was calculated: "fft" if the events were binned (or
        the input was a light curve), "nufft" if they were not.

    """

    type = "powerspectrum"

    def __init__(
        self,
        data=None,
        norm="frac",
        gti=None,
        dt=None,
        *,
        skip_checks=False,
        ft_method="fft",
    ):
        self._type = None
        good_input = data is not None
        if good_input and not skip_checks:
            good_input = self.initial_checks(data1=data, data2=data, norm=norm, gti=gti, dt=dt)

        norm = norm.lower()
        self.norm = norm
        self.dt = dt

        if not good_input:
            return self._initialize_empty()

        return self._initialize_from_any_input(data, dt=dt, norm=norm, ft_method=ft_method)

    def rebin(self, df=None, f=None, method="mean"):
        """
        Rebin the power spectrum.

        Parameters
        ----------
        df: float
            The new frequency resolution.

        Other Parameters
        ----------------
        f: float
            The rebin factor. If specified, it substitutes ``df`` with
            ``f*self.df``, so ``f>1`` is recommended.

        Returns
        -------
        bin_cs = :class:`~stingray.Powerspectrum` object
            The newly binned power spectrum.
        """
        bin_ps = Crossspectrum.rebin(self, df=df, f=f, method=method)
        bin_ps.nphots = bin_ps.nphots1

        return bin_ps

    def compute_rms(self, min_freq, max_freq, poisson_noise_level=None):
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
        poisson_noise_level : float, default is None
            This is the white noise level of the PDS with same
            normalization as the PDS. If ``poisson_noise_level`` is None,
            the noise is calculated in the ideal case: from the number of
            photons for Poisson light curves (e.g. 2./<countrate> for
            fractional rms normalisation), and from the mean of the squared
            error bars for Gaussian light curves.
            Dead time and other instrumental effects can alter it.
            The user can fit the Poisson noise level outside
            this function using the same normalisation of the PDS
            and it will get subtracted from powers here.

        Returns
        -------
        rms: float
            The fractional rms amplitude contained between ``min_freq`` and
            ``max_freq``.

        rms_err: float
            The error on the fractional rms amplitude.

        """

        good = (self.freq >= min_freq) & (self.freq <= max_freq)

        M_freq = self.m
        K_freq = self.k

        if isinstance(self.k, Iterable):
            K_freq = self.k[good]

        if isinstance(self.m, Iterable):
            M_freq = self.m[good]

        variance = getattr(self, "variance", None)
        if poisson_noise_level is None:
            poisson_noise_unnorm = _unnormalized_noise_level(self.nphots, self.n, variance)
        else:
            poisson_noise_unnorm = unnormalize_periodograms(
                poisson_noise_level,
                self.dt,
                self.n,
                self.nphots,
                variance=variance,
                norm=self.norm,
            )

        rms, rmse = get_rms_from_unnorm_periodogram(
            self.unnorm_power[good],
            self.nphots,
            self.df * K_freq,
            M=M_freq,
            poisson_noise_unnorm=poisson_noise_unnorm,
            segment_size=self.segment_size,
            kind="frac",
        )

        return rms, rmse

    def _rms_error(self, powers):
        r"""
        Compute the error on the fractional rms amplitude using error
        propagation.
        Note: this uses the actual measured powers, which is not
        strictly correct. We should be using the underlying power spectrum,
        but in the absence of an estimate of that, this will have to do.

        .. math::

           r = \sqrt{P}

        .. math::

           \delta r = \\frac{1}{2 * \sqrt{P}} \delta P

        Parameters
        ----------
        powers: iterable
            The list of powers used to compute the fractional rms amplitude.

        Returns
        -------
        delta_rms: float
            The error on the fractional rms amplitude.
        """
        import scipy.stats

        nphots = self.nphots
        p_err = scipy.stats.chi2(2.0 * self.m).var() * powers / self.m / nphots

        rms = np.sum(powers) / nphots
        pow = np.sqrt(rms)

        drms_dp = 1 / (2 * pow)

        sq_sum_err = np.sqrt(np.sum(p_err**2))
        delta_rms = sq_sum_err * drms_dp
        return delta_rms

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
           periodic signal to be determined with this method. This is
           important! If there are other sources of (aperiodic) variability in
           the data, this method will *not* produce correct results, but
           instead produce a large number of spurious false positive
           detections!
        3. There are no significant instrumental effects changing the
           statistical distribution of the powers (e.g. pile-up or dead time)

        By default, the method produces ``(index,p-values)`` for all powers in
        the power spectrum, where index is the numerical index of the power in
        question. If a ``threshold`` is set, then only powers with p-values
        *below* that threshold with their respective indices. If
        ``trial_correction`` is set to ``True``, then the threshold will be
        corrected for the number of trials (frequencies) in the power spectrum
        before being used.

        Parameters
        ----------
        threshold : float, optional, default ``1``
            The threshold to be used when reporting p-values of potentially
            significant powers. Must be between 0 and 1.
            Default is ``1`` (all p-values will be reported).

        trial_correction : bool, optional, default ``False``
            A Boolean flag that sets whether the ``threshold`` will be
            corrected by the number of frequencies before being applied. This
            decreases the ``threshold`` (p-values need to be lower to count as
            significant). Default is ``False`` (report all powers) though for
            any application where ``threshold`` is set to something meaningful,
            this should also be applied!

        Returns
        -------
        pvals : iterable
            A list of ``(p-value, index)`` tuples for all powers that have
            p-values lower than the threshold specified in ``threshold``.

        """
        if not self.norm == "leahy":
            raise ValueError("This method only works on Leahy-normalized power spectra!")

        if trial_correction:
            ntrial = self.power.shape[0]
        else:
            ntrial = 1

        if np.size(self.m) == 1:
            # calculate p-values for all powers
            # leave out zeroth power since it just encodes the number of
            # photons!
            pv = pds_probability(self.power, n_summed_spectra=self.m, ntrial=ntrial)
        else:
            pv = np.array(
                [
                    pds_probability(power, n_summed_spectra=m, ntrial=ntrial)
                    for power, m in zip(self.power, self.m)
                ]
            )

        # need to add 1 to the indices to make up for the fact that
        # we left out the first power above!
        indices = np.where(pv < threshold)[0]

        pvals = np.vstack([pv[indices], indices])

        return pvals

    def modulation_upper_limit(self, fmin=None, fmax=None, c=0.95):
        r"""
        Upper limit on a sinusoidal modulation.

        To understand the meaning of this amplitude: if the modulation is
        described by:

        ..math:: p = \overline{p} (1 + a * \sin(x))

        this function returns a.

        If it is a sum of sinusoidal harmonics instead
        ..math:: p = \overline{p} (1 + \sum_l a_l * \sin(lx))
        a is equivalent to :math:`\sqrt(\sum_l a_l^2)`.

        See `stingray.stats.power_upper_limit`,
        `stingray.stats.amplitude_upper_limit`
        for more information.

        The formula used to calculate the upper limit assumes the Leahy
        normalization.
        If the periodogram is in another normalization, we will internally
        convert it to Leahy before calculating the upper limit.

        Parameters
        ----------
        fmin: float
            The minimum frequency to search (defaults to the first nonzero bin)

        fmax: float
            The maximum frequency to search (defaults to the Nyquist frequency)

        Other Parameters
        ----------------
        c: float
            The confidence value for the upper limit (e.g. 0.95 = 95%)

        Returns
        -------
        a: float
            The modulation amplitude that could produce P>pmeas with 1 - c
            probability.

        Examples
        --------
        >>> pds = Powerspectrum()
        >>> pds.norm = "leahy"
        >>> pds.freq = np.arange(0., 5.)
        >>> # Note: this pds has 40 as maximum value between 2 and 5 Hz
        >>> pds.power = np.array([100000, 1, 1, 40, 1])
        >>> pds.m = 1
        >>> pds.nphots = 30000
        >>> assert np.isclose(
        ...     pds.modulation_upper_limit(fmin=2, fmax=5, c=0.99),
        ...     0.10164,
        ...     atol=0.0001)
        """

        pds = self
        if self.norm != "leahy":
            pds = self.to_norm("leahy")

        freq = pds.freq
        fnyq = np.max(freq)
        power = pds.power
        freq_mask = freq > 0
        if fmin is not None or fmax is not None:
            if fmin is not None:
                freq_mask[freq < fmin] = 0
            if fmax is not None:
                freq_mask[freq > fmax] = 0
        freq = freq[freq_mask]
        power = power[freq_mask]

        maximum_val = np.argmax(power)
        nyq_ratio = freq[maximum_val] / fnyq

        nphots = pds.nphots
        variance = getattr(pds, "variance", None)
        if variance is not None:
            # The number of photons that would give the same signal-to-noise ratio
            nphots = nphots**2 / _unnormalized_noise_level(nphots, pds.n, variance)

        # Since we have averaged powerspectra of segments, we need to set summed_flag to False.
        # Check power_upper_limit/amplitude_upper_limit functions for more details.
        return amplitude_upper_limit(
            power[maximum_val],
            nphots,
            n=pds.m,
            c=c,
            nyq_ratio=nyq_ratio,
            fft_corr=True,
            summed_flag=False,
        )

    @staticmethod
    def from_time_array(
        times,
        dt,
        segment_size=None,
        gti=None,
        norm="frac",
        silent=False,
        use_common_mean=True,
        ft_method="fft",
    ):
        """
        Calculate an average power spectrum from an array of event times.

        Parameters
        ----------
        times : ``np.array``
            Event arrival times.
        dt : float
            The time resolution of the intermediate light curves
            (sets the Nyquist frequency).

        Other parameters
        ----------------
        segment_size : float
            The length, in seconds, of the light curve segments that will be
            averaged. Only relevant (and required) for
            ``AveragedPowerspectrum``.
        gti: ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]``
            Additional, optional Good Time intervals that get intersected with
            the GTIs of the input object. Can cause errors if there are
            overlaps between these GTIs and the input object GTIs. If that
            happens, assign the desired GTIs to the input object.
        norm : str, default "frac"
            The normalization of the periodogram. ``abs`` is absolute rms, ``frac``
            is fractional rms, ``leahy`` is Leahy+83 normalization, and ``none`` is
            the unnormalized periodogram.
        use_common_mean : bool, default True
            The mean of the light curve can be estimated in each interval, or
            on the full light curve. This gives different results
            (Alston+2013). By default, we assume the mean is calculated on the
            full light curve, but the user can set ``use_common_mean`` to False
            to calculate it on a per-segment basis.
        silent : bool, default False
            Silence the progress bars.
        ft_method : str, default "fft"
            How to Fourier-transform each segment. "fft" bins the events and uses
            the FFT; "nufft" uses the non-uniform FFT of the unbinned events, which
            requires the optional ``finufft`` package.
        """

        return powerspectrum_from_time_array(
            times,
            dt,
            segment_size=segment_size,
            gti=gti,
            norm=norm,
            silent=silent,
            use_common_mean=use_common_mean,
            ft_method=ft_method,
        )

    @staticmethod
    def from_events(
        events,
        dt,
        segment_size=None,
        gti=None,
        norm="frac",
        silent=False,
        use_common_mean=True,
        save_all=False,
        ft_method="fft",
    ):
        """
        Calculate an average power spectrum from an event list.

        Parameters
        ----------
        events : :class:`~stingray.events.EventList`
            Event list to be analyzed.
        dt : float
            The time resolution of the intermediate light curves
            (sets the Nyquist frequency).

        Other parameters
        ----------------
        segment_size : float
            The length, in seconds, of the light curve segments that will be
            averaged. Only relevant (and required) for
            ``AveragedPowerspectrum``.
        gti: ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]``
            Additional, optional Good Time intervals that get intersected with
            the GTIs of the input object. Can cause errors if there are
            overlaps between these GTIs and the input object GTIs. If that
            happens, assign the desired GTIs to the input object.
        norm : str, default "frac"
            The normalization of the periodogram. ``abs`` is absolute rms, ``frac``
            is fractional rms, ``leahy`` is Leahy+83 normalization, and ``none`` is
            the unnormalized periodogram.
        use_common_mean : bool, default True
            The mean of the light curve can be estimated in each interval, or
            on the full light curve. This gives different results
            (Alston+2013). By default, we assume the mean is calculated on the
            full light curve, but the user can set ``use_common_mean`` to False
            to calculate it on a per-segment basis.
        silent : bool, default False
            Silence the progress bars.
        save_all : bool, default False
            Save all intermediate PDSs used for the final average.
        ft_method : str, default "fft"
            How to Fourier-transform each segment. "fft" bins the events and uses
            the FFT; "nufft" uses the non-uniform FFT of the unbinned events, which
            requires the optional ``finufft`` package.
        """
        if gti is None:
            gti = events.gti
        return powerspectrum_from_events(
            events,
            dt,
            segment_size=segment_size,
            gti=gti,
            norm=norm,
            silent=silent,
            use_common_mean=use_common_mean,
            save_all=save_all,
            ft_method=ft_method,
        )

    @staticmethod
    def from_stingray_timeseries(
        ts,
        flux_attr,
        error_flux_attr=None,
        segment_size=None,
        norm="none",
        silent=False,
        use_common_mean=True,
        gti=None,
        save_all=False,
    ):
        """Calculate AveragedPowerspectrum from a time series.

        Parameters
        ----------
        ts : :class:`~stingray.base.StingrayTimeseries`
            Input Time Series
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
        silent : bool, default False
            Silence the progress bars
        gti: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
            Good Time intervals. Defaults to the common GTIs from the two input
            objects. Could throw errors if these GTIs have overlaps with the
            input object GTIs! If you're getting errors regarding your GTIs,
            don't  use this and only give GTIs to the input objects before
            making the cross spectrum.
        save_all : bool, default False
            Save all intermediate PDSs used for the final average.
        """
        return powerspectrum_from_timeseries(
            ts,
            flux_attr=flux_attr,
            error_flux_attr=error_flux_attr,
            segment_size=segment_size,
            norm=norm,
            silent=silent,
            use_common_mean=use_common_mean,
            gti=gti,
            save_all=save_all,
        )

    @staticmethod
    def from_lightcurve(
        lc,
        segment_size=None,
        gti=None,
        norm="frac",
        silent=False,
        use_common_mean=True,
        save_all=False,
    ):
        """
        Calculate a power spectrum from a light curve.

        Parameters
        ----------
        lc : `stingray.Lightcurve`
            Light curve to be analyzed.

        Other parameters
        ----------------
        segment_size : float
            The length, in seconds, of the light curve segments that will be
            averaged. Only relevant (and required) for
            ``AveragedPowerspectrum``.
        gti: ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]``
            Additional, optional Good Time intervals that get intersected with
            the GTIs of the input object. Can cause errors if there are
            overlaps between these GTIs and the input object GTIs. If that
            happens, assign the desired GTIs to the input object.
        norm : str, default "frac"
            The normalization of the periodogram. ``abs`` is absolute rms, ``frac``
            is fractional rms, ``leahy`` is Leahy+83 normalization, and ``none`` is
            the unnormalized periodogram.
        use_common_mean : bool, default True
            The mean of the light curve can be estimated in each interval, or
            on the full light curve. This gives different results
            (Alston+2013). By default, we assume the mean is calculated on the
            full light curve, but the user can set ``use_common_mean`` to False
            to calculate it on a per-segment basis.
        silent : bool, default False
            Silence the progress bars.
        save_all : bool, default False
            Save all intermediate PDSs used for the final average.
        """
        if gti is None:
            gti = lc.gti
        return powerspectrum_from_lightcurve(
            lc,
            segment_size=segment_size,
            gti=gti,
            norm=norm,
            silent=silent,
            use_common_mean=use_common_mean,
            save_all=save_all,
        )

    @staticmethod
    def from_lc_iterable(
        iter_lc,
        dt,
        segment_size=None,
        gti=None,
        norm="frac",
        silent=False,
        use_common_mean=True,
        save_all=False,
    ):
        """
        Calculate the average power spectrum of an iterable collection of
        light curves.

        Parameters
        ----------
        iter_lc : iterable of `stingray.Lightcurve` objects or ``np.array``
            Light curves. If arrays, use them as counts.
        dt : float
            The time resolution of the light curves
            (sets the Nyquist frequency)

        Other parameters
        ----------------
        segment_size : float
            The length, in seconds, of the light curve segments that will be
            averaged. Only relevant (and required) for
            ``AveragedPowerspectrum``.
        gti: ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]``
            Additional, optional Good Time intervals that get intersected with
            the GTIs of the input object. Can cause errors if there are
            overlaps between these GTIs and the input object GTIs. If that
            happens, assign the desired GTIs to the input object.
        norm : str, default "frac"
            The normalization of the periodogram. ``abs`` is absolute rms, ``frac``
            is fractional rms, ``leahy`` is Leahy+83 normalization, and ``none`` is
            the unnormalized periodogram.
        use_common_mean : bool, default True
            The mean of the light curve can be estimated in each interval, or
            on the full light curve. This gives different results
            (Alston+2013). By default, we assume the mean is calculated on the
            full light curve, but the user can set ``use_common_mean`` to False
            to calculate it on a per-segment basis.
        silent : bool, default False
            Silence the progress bars.
        save_all : bool, default False
            Save all intermediate PDSs used for the final average.
        """

        return powerspectrum_from_lc_iterable(
            iter_lc,
            dt,
            segment_size=segment_size,
            gti=gti,
            norm=norm,
            silent=silent,
            use_common_mean=use_common_mean,
            save_all=save_all,
        )

    def _initialize_from_any_input(
        self,
        data,
        dt=None,
        segment_size=None,
        gti=None,
        norm="frac",
        silent=False,
        use_common_mean=True,
        save_all=False,
        ft_method="fft",
    ):
        """
        Initialize the class, trying to understand the input types.

        The input arguments are the same as ``__init__()``. Based on the type
        of ``data``, this method will call the appropriate
        ``powerspectrum_from_XXXX`` function, and initialize ``self`` with
        the correct attributes.
        """
        # ft_method is checked here, because the light curve routes do not pass it on
        if ft_method not in FT_METHODS:
            raise ValueError(f"Unknown ft_method: {ft_method}. Use one of {FT_METHODS}")
        if ft_method == "nufft" and not isinstance(data, EventList):
            raise ValueError("ft_method='nufft' is only available for event data")
        if isinstance(data, EventList):
            spec = powerspectrum_from_events(
                data,
                dt,
                segment_size,
                norm=norm.lower(),
                silent=silent,
                use_common_mean=use_common_mean,
                gti=gti,
                save_all=save_all,
                ft_method=ft_method,
            )
        elif isinstance(data, Lightcurve):
            spec = powerspectrum_from_lightcurve(
                data,
                segment_size,
                norm=norm,
                silent=silent,
                use_common_mean=use_common_mean,
                gti=gti,
                save_all=save_all,
            )
            spec.lc1 = data
        elif isinstance(data, (tuple, list)):
            if not isinstance(data[0], Lightcurve):  # pragma: no cover
                raise TypeError(f"Bad inputs to Powerspectrum: {type(data[0])}")
            dt = data[0].dt
            # This is a list of light curves.
            spec = powerspectrum_from_lc_iterable(
                data,
                dt,
                segment_size,
                norm=norm,
                silent=silent,
                use_common_mean=use_common_mean,
                gti=gti,
                save_all=save_all,
            )
        else:  # pragma: no cover
            raise TypeError(f"Bad inputs to Powerspectrum: {type(data)}")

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
        self.m = 1
        self.n = None
        self.k = 1
        self.ft_method = "fft"
        return


class AveragedPowerspectrum(AveragedCrossspectrum, Powerspectrum):
    """
    Make an averaged periodogram from a light curve by segmenting the light
    curve, Fourier-transforming each segment and then averaging the
    resulting periodograms.

    Parameters
    ----------
    data: :class:`stingray.Lightcurve`object OR iterable of :class:`stingray.Lightcurve` objects OR :class:`~stingray.events.EventList` object
        The light curve data to be Fourier-transformed.

    segment_size: float
        The size of each segment to average. Note that if the total
        duration of each :class:`Lightcurve` object in lc is not an integer
        multiple of the ``segment_size``, then any fraction left-over at the
        end of the time series will be lost.

    norm: {"leahy" | "frac" | "abs" | "none" }, optional, default "frac"
        The normalization of the periodogram to be used.

    Other Parameters
    ----------------
    gti: 2-d float array
        ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]`` -- Good Time intervals.
        This choice overrides the GTIs in the single light curves. Use with
        care, especially if these GTIs have overlaps with the input
        object GTIs! If you're getting errors regarding your GTIs, don't
        use this and only give GTIs to the input object before making
        the power spectrum.

    silent : bool, default False
         Do not show a progress bar when generating an averaged cross spectrum.
         Useful for the batch execution of many spectra.

    dt: float
        The time resolution of the light curve. Only needed when constructing
        light curves in the case where data is of :class:`~stingray.events.EventList`.

    save_all : bool, default False
        Save all intermediate PDSs used for the final average. Use with care.
        This is likely to fill up your RAM on medium-sized datasets, and to
        slow down the computation when rebinning.

    skip_checks: bool
        Skip initial checks, for speed or other reasons (you need to trust your
        inputs!).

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
    norm: {``leahy`` | ``frac`` | ``abs`` | ``none`` }
        The normalization of the periodogram.

    freq: numpy.ndarray
        The array of mid-bin frequencies that the Fourier transform samples.

    power: numpy.ndarray
        The array of normalized powers

    power_err: numpy.ndarray
        The uncertainties of ``power``.
        An approximation for each bin given by ``power_err= power/sqrt(m)``.
        Where ``m`` is the number of power averaged in each bin (by frequency
        binning, or averaging power spectra of segments of a light curve).
        Note that for a single realization (``m=1``) the error is equal to the
        power.

    unnorm_power: numpy.ndarray
        The array of unnormalized powers

    unnorm_power_err: numpy.ndarray
        The uncertainties of ``unnorm_power``.

    df: float
        The frequency resolution.

    m: int
        The number of averaged periodograms.

    n: int
        The number of data points in the light curve.

    nphots: float
        The total number of photons in the light curve.

    cs_all: list of :class:`~stingray.Powerspectrum` objects
        The list of all periodograms used to calculate the average periodogram.

    ft_method: str
        How the spectrum was calculated: "fft" if the events were binned (or
        the input was a light curve), "nufft" if they were not.
    """

    type = "powerspectrum"

    def __init__(
        self,
        data=None,
        segment_size=None,
        norm="frac",
        gti=None,
        silent=False,
        dt=None,
        *,
        large_data=False,
        save_all=False,
        skip_checks=False,
        use_common_mean=True,
        ft_method="fft",
    ):
        self._type = None
        good_input = data is not None
        if good_input and not skip_checks:
            good_input = self.initial_checks(
                data1=data,
                data2=data,
                norm=norm,
                gti=gti,
                dt=dt,
                segment_size=segment_size,
            )

        norm = norm.lower()
        self.norm = norm
        self.dt = dt
        self.save_all = save_all
        self.segment_size = segment_size
        self.show_progress = not silent
        self.k = 1

        if not good_input:
            return self._initialize_empty()

        if isinstance(data, Generator):
            warnings.warn(
                "The averaged power spectrum from a generator of "
                "light curves pre-allocates the full list of light "
                "curves, losing all advantage of lazy loading. If it "
                "is important for you, use the "
                "AveragedPowerspectrum.from_lc_iterable static "
                "method, specifying the sampling time `dt`."
            )
            data = list(data)

        return self._initialize_from_any_input(
            data,
            dt=dt,
            segment_size=segment_size,
            norm=norm,
            silent=silent,
            use_common_mean=use_common_mean,
            save_all=save_all,
            ft_method=ft_method,
        )

    def initial_checks(self, *args, **kwargs):
        return AveragedCrossspectrum.initial_checks(self, *args, **kwargs)


class DynamicalPowerspectrum(DynamicalCrossspectrum):
    """
    Create a dynamical power spectrum, also often called a *spectrogram*.

    This class will divide a :class:`Lightcurve` object into segments of
    length ``segment_size``, create a power spectrum for each segment and store
    all powers in a matrix as a function of both time (using the mid-point of
    each segment) and frequency.

    This is often used to trace changes in period of a (quasi-)periodic signal
    over time.

    Parameters
    ----------
    lc : :class:`stingray.Lightcurve` or :class:`~stingray.events.EventList` object
        The time series or event list of which the dynamical power spectrum is
        to be calculated. If :class:`~stingray.events.EventList`, ``dt`` must be specified as well.

    segment_size : float, default 1
         Length of the segment of light curve, default value is 1 (in whatever
         units the ``time`` array in the :class:`~stingray.Lightcurve` object uses).

    norm: {"leahy" | "frac" | "abs" | "none" }, optional, default "frac"
        The normalization of the periodogram to be used. The mean count rate that
        enters the normalization is selected with ``use_common_mean``.

    Other Parameters
    ----------------
    gti: 2-d float array
        ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]`` -- Good Time intervals.
        This choice overrides the GTIs in the single light curves. Use with
        care, especially if these GTIs have overlaps with the input
        object GTIs! If you're getting errors regarding your GTIs, don't
        use this and only give GTIs to the input object before making
        the power spectrum.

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
        rate, so a single noise level no longer applies to the whole matrix. The
        level of each segment is stored in ``poisson_power``, while ``meanrate``
        remains the mean over the whole observation. ``compute_rms`` returns the
        fractional rms of each segment relative to its own mean count rate.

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
        The number of averaged cross spectra.

    use_common_mean: bool
        Whether the normalization uses the mean count rate of the whole
        observation (``True``) or of each segment (``False``).

    poisson_power: numpy.ndarray or None
        The Poisson noise level of each segment, in the normalization of
        ``dyn_ps``, if ``use_common_mean`` is ``False`` or if the light curve has
        Gaussian error bars. ``None`` otherwise.

    nphots_all: numpy.ndarray
        The number of photons in each segment.
    """

    type = "powerspectrum"

    def __init__(
        self,
        lc=None,
        segment_size=None,
        norm="frac",
        gti=None,
        sample_time=None,
        use_common_mean=True,
    ):
        self.segment_size = segment_size
        self.sample_time = sample_time
        self.gti = gti
        self.norm = norm
        self.use_common_mean = use_common_mean
        self.nphots_all = None
        self.poisson_power = None

        if segment_size is None and lc is None:
            self._initialize_empty()
            self.dyn_ps = None
            return

        if segment_size is None or lc is None:
            raise TypeError("lc and segment_size must all be specified")

        if isinstance(lc, EventList) and sample_time is None:
            raise ValueError("To pass an input event lists, please specify sample_time")
        elif isinstance(lc, Lightcurve):
            sample_time = lc.dt
            if segment_size > lc.tseg:
                raise ValueError(
                    "Length of the segment is too long to create any segments of the light curve!"
                )
        if segment_size < 2 * sample_time:
            raise ValueError("Length of the segment is too short to form a light curve!")

        self._make_matrix(lc)

    def shift_and_add(self, f0_list, nbins=100, rebin=None):
        """Shift-and-add the dynamical power spectrum.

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

        Returns
        -------
        output: :class:`~stingray.AveragedPowerspectrum`
            The final averaged power spectrum.

        Examples
        --------
        >>> power_list = [[2, 5, 2, 2, 2], [1, 1, 5, 1, 1], [3, 3, 3, 5, 3]]
        >>> power_list = np.array(power_list).T
        >>> freqs = np.arange(5) * 0.1
        >>> f0_list = [0.1, 0.2, 0.3, 0.4]
        >>> dps = DynamicalPowerspectrum()
        >>> dps.dyn_ps = power_list
        >>> dps.freq = freqs
        >>> dps.df = 0.1
        >>> dps.m = 1
        >>> output = dps.shift_and_add(f0_list, nbins=5)
        >>> assert isinstance(output, AveragedPowerspectrum)
        >>> assert np.array_equal(output.m, [2, 3, 3, 3, 2])
        >>> assert np.array_equal(output.power, [2. , 2. , 5. , 2. , 1.5])
        >>> assert np.allclose(output.freq, [0.05, 0.15, 0.25, 0.35, 0.45])
        """
        return super().shift_and_add(
            f0_list, nbins=nbins, output_obj_type=AveragedPowerspectrum, rebin=rebin
        )

    def _make_matrix(self, lc):
        """
        Create a matrix of powers for each time step and each frequency step.

        Time increases with row index, frequency with column index.

        Parameters
        ----------
        lc : :class:`Lightcurve` object
            The :class:`Lightcurve` object from which to generate the dynamical
            power spectrum.
        """
        avg = AveragedPowerspectrum(
            lc,
            dt=self.sample_time,
            segment_size=self.segment_size,
            norm=self.norm,
            gti=self.gti,
            use_common_mean=self.use_common_mean,
            save_all=True,
        )
        conv = np.asanyarray(avg.cs_all) / np.asanyarray(avg.unnorm_cs_all)
        if self.use_common_mean:
            self.unnorm_conversion = np.nanmean(conv)
        else:
            self.unnorm_conversion = np.nanmean(conv, axis=1)
        self.dyn_ps = np.array(avg.cs_all).T
        self.freq = avg.freq
        current_gti = avg.gti

        tstart, _ = time_intervals_from_gtis(current_gti, self.segment_size)

        self.time = tstart + 0.5 * self.segment_size
        self.df = avg.df
        self.dt = self.segment_size
        self.meanrate = avg.nphots / avg.n / avg.dt
        self.nphots = avg.nphots
        self.nphots_all = avg.nphots_all
        self.m = 1
        if avg.variance is not None:
            # Gaussian light curve: the noise depends on the error bars of each segment.
            self.poisson_power = (
                _unnormalized_noise_level(avg.nphots_all, avg.n, avg.variance_all)
                * self.unnorm_conversion
            )
        elif not self.use_common_mean:
            # Each column is normalized by its own mean, so each has its own Poisson level.
            self.poisson_power = np.array(
                [
                    poisson_level(norm=self.norm, meanrate=n_ph / avg.n / avg.dt, n_ph=n_ph)
                    for n_ph in avg.nphots_all
                ]
            )

    def power_colors(
        self,
        freq_edges=[1 / 256, 1 / 32, 0.25, 2.0, 16.0],
        freqs_to_exclude=None,
        poisson_power=None,
    ):
        """
        Return the power colors of the dynamical power spectrum.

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

        poisson_power : float or iterable, optional
            Defaults to the theoretical Poisson noise level (e.g. 2 for Leahy normalization),
            calculated for each segment if ``use_common_mean`` is ``False``, or to the noise
            level given by the error bars of each segment if the light curve is Gaussian.
            The Poisson noise level of the power spectrum. If iterable, it should have the same
            length as ``frequency``. (This might apply to the case of a power spectrum with a
            strong dead time distortion). If 2-D, it should have the same shape as ``dyn_ps``.

        Returns
        -------
        pc0: np.ndarray
        pc0_err: np.ndarray
        pc1: np.ndarray
        pc1_err: np.ndarray
            The power colors for each spectrum and their respective errors
        """
        if poisson_power is None:
            if self.poisson_power is not None:
                poisson_power = np.broadcast_to(self.poisson_power, self.dyn_ps.shape)
            else:
                poisson_power = poisson_level(
                    norm=self.norm,
                    meanrate=self.meanrate,
                    n_ph=self.nphots,
                )
        elif not self.use_common_mean and np.ndim(poisson_power) < 2:
            warnings.warn(
                "With use_common_mean=False each segment has its own Poisson level, "
                "but a single level was given for all of them. Pass a 2-D poisson_power "
                "with the shape of dyn_ps, or leave it as None to use the levels of "
                "each segment.",
                UserWarning,
            )

        return super().power_colors(
            freq_edges=freq_edges,
            freqs_to_exclude=freqs_to_exclude,
            poisson_power=poisson_power,
        )


class GtiCorrPowerspectrum(Powerspectrum):
    """Power spectrum of a whole light curve with gaps, following El Byad et al. 2025.

    Observations from low-Earth orbits have regular gaps (Earth occultations, passages
    through the South Atlantic Anomaly). The periodogram of the whole light curve then
    contains many spurious peaks at the orbital frequency and its harmonics, produced by
    the gaps rather than by the source. This class reduces them in three steps:

    1. It fills the bad time intervals (BTIs) with the mean counts per bin in the good
       time intervals (GTIs), so that the gaps produce almost no jumps in the light curve.
    2. It multiplies the periodogram by ``n_tot / n_gti``, the total number of bins over
       the number of bins in GTIs. Only the bins in GTIs contain noise and variability,
       so without this factor the noise level and the rms would be too low.
    3. On request (:meth:`clean_gti_features`), it removes ("notch filters") the
       frequencies where the gaps are expected to add the most power: those where the
       periodogram of the observing window, scaled by the measured variability of the
       source, would look like a significant signal.

    The method is described in Appendix A of
    `El Byad et al. 2025 <https://arxiv.org/pdf/2505.16921>`__. The threshold of the notch
    filter differs from the paper's: there, the observing window was scaled by the mean
    count rate, which is appropriate for gaps filled with zeros. With gaps filled with the
    mean, it is scaled by the fractional rms of the source instead (see
    :meth:`clean_gti_features`), which removes far fewer frequencies.

    After the correction, the white noise level is the one expected from the count rate
    in GTIs, and the rms of broad features (red noise, QPOs wider than about
    ``1 / gti_length``) is measured correctly, also with :meth:`compute_rms`.
    Be aware of these limitations:

    * The powers of a coherent signal (e.g. a pulsation) are spread over its frequency
      and over sidebands at the orbital frequency and its harmonics. In the central bin,
      its rms is still lower by a factor ``sqrt(n_tot / n_gti)``.
    * Nearby powers are not independent: powers separated by the orbital frequency
      are correlated. After rebinning over frequency intervals much wider than the
      orbital frequency, the scatter of the powers is larger than expected from ``m``,
      by up to a factor ``sqrt(n_tot / n_gti)``. Uncertainties on fitted parameters
      are underestimated by a similar factor.
    * The gaps move power between frequencies separated by the orbital frequency and its
      harmonics. This cancels out where the power spectrum is flat, but if it rises
      toward low frequencies, the power below the orbital frequency is underestimated
      (by about 40% in simulations with power :math:`\\propto \\nu^{-0.7}` or steeper)
      and some of it appears at higher frequencies. For red noise as steep as
      :math:`\\nu^{-2}`, or steeper, irregular gaps (e.g. passages through the South
      Atlantic Anomaly) spread this excess over all frequencies above the orbital one,
      and the notch filter cannot remove it.

    Parameters
    ----------
    data : :class:`stingray.Lightcurve` or :class:`stingray.EventList`, optional
        The input data, with its GTIs. The time bins of a light curve must be evenly
        spaced, including those outside GTIs (do not use ``apply_gtis()`` first).
    norm : str, default "frac"
        The normalization of the periodogram: ``"leahy"``, ``"frac"``, ``"abs"`` or
        ``"none"``.
    gti : ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]``, optional
        Additional good time intervals, intersected with those of ``data``.
    dt : float, optional
        The time resolution of the light curve. Required if ``data`` is an event list.

    Other Parameters
    ----------------
    fill_lc : bool, default ``True``
        If True, fill the BTIs of the light curve with the mean counts per bin in GTIs.
        Recommended. If False, the BTIs are filled with zeros, which leaves much stronger
        window features in the periodogram.
    sigma_threshold : float, default ``3``
        Used by :meth:`clean_gti_features`: a frequency is removed when the (scaled) power
        of the observing window is above the single-trial detection level of white noise
        with this significance, in Gaussian sigmas.
    skip_checks : bool, default False
        Skip the checks on the input data.
    ft_method : str, default "fft"
        Only ``"fft"`` is supported for this class.

    Attributes
    ----------
    freq: numpy.ndarray
        The array of mid-bin frequencies that the Fourier transform samples

    power: numpy.ndarray
        The array of power values, corrected for the missing data

    power_err: numpy.ndarray
        The uncertainties of ``power``.
        An approximation for each bin given by ``power_err= power/sqrt(m)``.
        Where ``m`` is the number of powers averaged in each bin (by frequency
        binning). Note that for a single realization (``m=1``) the error is equal
        to the power, and that ``m`` does not account for the correlation between
        powers introduced by the gaps (see above).

    unnorm_power: numpy.ndarray
        The unnormalized powers, corrected for the missing data like ``power``

    df: float
        The frequency resolution

    m: int or numpy.ndarray
        The number of powers averaged in each bin.

    n: int
        The number of time bins in the light curve, including those outside GTIs.

    k: array of int
        The rebinning scheme if the object has been rebinned otherwise is set to 1.

    nphots: float
        The number of photons the light curve would contain if the source were observed
        at the mean GTI count rate during the whole light curve, gaps included. This
        is the photon count used for the normalization.

    lc: :class:`stingray.Lightcurve`
        The light curve after filling the BTIs.

    mask: numpy.ndarray of bool
        False for the frequencies removed by :meth:`clean_gti_features`, after it is
        called.

    fvar: float
        The fractional rms of the variability in GTIs, slower than ``fvar_bin_time``,
        measured by :meth:`clean_gti_features`.

    Examples
    --------
    >>> import numpy as np
    >>> from stingray import Lightcurve
    >>> time = np.arange(20000) + 0.5
    >>> gti = [[0, 3100], [5800, 8900], [11600, 14700], [17400, 20000]]
    >>> flux = 20 * (1 + 0.2 * np.sin(2 * np.pi * time / 20000))  # 20 ct/s, slowly varying
    >>> counts = np.random.default_rng(0).poisson(flux)
    >>> lc = Lightcurve(time, counts, dt=1, gti=gti, skip_checks=True)
    >>> pds = GtiCorrPowerspectrum(lc, norm="frac")

    The white noise level is the one expected for 20 counts/s, ``2 / 20``.

    >>> bool(np.isclose(np.mean(pds.power[pds.freq > 0.1]), 2 / 20, rtol=0.05))
    True

    Remove the frequencies most affected by the gaps, then rebin. The threshold scales
    with the fractional rms of the variability, here about 0.2 / sqrt(2).

    >>> clean = pds.clean_gti_features()
    >>> clean.freq.size < pds.freq.size
    True
    >>> bool(np.isclose(pds.fvar, 0.2 / np.sqrt(2), rtol=0.1))
    True
    >>> clean_reb = clean.rebin_log(0.05)
    """

    main_array_attr = "freq"
    type = "powerspectrum"

    def __init__(
        self,
        data=None,
        norm="frac",
        gti=None,
        dt=None,
        *,
        fill_lc=True,
        sigma_threshold=3,
        skip_checks=False,
        ft_method="fft",
    ):
        self.lc = None
        self.mask = None
        self.fill_lc = fill_lc
        self.sigma_threshold = sigma_threshold

        if data is None:
            super().__init__(None, norm=norm, dt=dt)
            return

        if isinstance(data, EventList):
            if dt is None:
                raise ValueError("dt is needed to bin the events into a light curve")
            self.lc = data.to_lc(dt)
        elif isinstance(data, Lightcurve):
            self.lc = copy.deepcopy(data)
            if dt is None:
                dt = self.lc.dt
        else:
            raise TypeError(
                f"GtiCorrPowerspectrum accepts a single Lightcurve or EventList, not {type(data)}"
            )

        if gti is not None:
            self.lc.gti = cross_two_gtis(self.lc.gti, gti)

        if not skip_checks:
            self.initial_checks()

        good = create_gti_mask(self.lc.time, self.lc.gti, dt=self.lc.dt)
        if fill_lc:
            self.fill_lc_with_mean()
        else:
            self.lc.counts = self.lc.counts.astype(float)
            self.lc.counts[~good] = 0

        super().__init__(self.lc, norm=norm, dt=dt, skip_checks=True, ft_method=ft_method)

        self.mjdref = getattr(self.lc, "mjdref", None)
        self._correct_for_missing_data(good)
        self.mask = np.ones(self.power.size, dtype=bool)

    def _correct_for_missing_data(self, good):
        """Correct the powers for the bins outside GTIs, which contain no variance.

        The unnormalized powers are multiplied by ``n_tot / n_gti``, and ``nphots`` is set
        to the number of photons of a light curve at the mean GTI rate over its whole
        length. The normalized powers are then recalculated from the unnormalized ones,
        so that all power attributes, and the conversions with ``to_norm``, agree.

        Parameters
        ----------
        good : numpy.ndarray of bool
            True for the light curve bins inside GTIs.
        """
        n_good = np.count_nonzero(good)
        if n_good == good.size:
            return
        ratio = good.size / n_good

        if getattr(self, "variance", None) is not None:
            # The error bars outside GTIs do not describe the noise
            self.variance = np.mean(self.lc.counts_err[good] ** 2)
        self.nphots = np.sum(self.lc.counts[good]) * ratio
        for attr in ["nphots1", "nphots2"]:
            if hasattr(self, attr):
                setattr(self, attr, self.nphots)

        for attr in ["power", "power_err"]:
            unnorm_attr = "unnorm_" + attr
            unnorm = getattr(self, unnorm_attr, None)
            if unnorm is None:
                continue
            unnorm = unnorm * ratio
            setattr(self, unnorm_attr, unnorm)
            power = normalize_periodograms(
                unnorm,
                self.dt,
                self.n,
                self.nphots / self.n,
                n_ph=self.nphots,
                variance=getattr(self, "variance", None),
                norm=self.norm,
            )
            setattr(self, attr, power)

    def initial_checks(self, *args, **kwargs):
        """Check that the time bins of the light curve are evenly spaced."""
        if self.lc is not None and not np.allclose(np.diff(self.lc.time), self.lc.dt):
            raise ValueError(
                "The time array in the light curve is not evenly spaced. "
                "This is not supported by GtiCorrPowerspectrum."
            )

    def fill_lc_with_mean(self):
        """Fill the light curve bins outside GTIs with the mean counts per bin in GTIs."""
        if self.lc is None:
            return

        mask = create_gti_mask(self.lc.time, self.lc.gti, dt=self.lc.dt)
        self.lc.counts = self.lc.counts.astype(float)
        self.lc.counts[~mask] = np.mean(self.lc.counts[mask])

    def clean_gti_features(self, plot=False, figname="gti_features", fvar_bin_time=10):
        """Remove the frequencies most affected by the gaps (notch filtering).

        This method creates a "visibility" light curve, equal to the mean counts per bin
        of the data inside GTIs and zero outside, and calculates its Leahy-normalized
        periodogram. This periodogram has no noise, only the peaks produced by the gaps,
        at the orbital frequency and its harmonics.

        If the gaps were filled with zeros (``fill_lc=False``), the light curve jumps by
        the mean level at every gap, and the visibility periodogram is the expected
        contribution of the gaps. If the gaps were filled with the mean (the default),
        the jumps are only as large as the variations of the source around its mean.
        The visibility periodogram is then multiplied by :math:`F_{\\rm var}^2`, the
        squared fractional rms of the source variability (Vaughan et al. 2003),
        measured inside GTIs on bins of ``fvar_bin_time``. A constant source has no
        jumps, and nothing is removed.

        Frequencies where the (scaled) visibility periodogram exceeds the detection level
        of white noise at ``sigma_threshold`` sigma (single trial) are removed from the
        power spectrum. Brighter and more variable sources lose more frequencies.

        Call this method before rebinning. Rebin with :meth:`rebin_log` or :meth:`rebin`
        afterwards: both average only the frequencies that are left.

        Other Parameters
        ----------------
        plot : bool, default False
            If True, save a plot of the visibility periodogram and of the threshold.
        figname : str, default "gti_features"
            The name of the figure file, without the ``.jpg`` extension.
        fvar_bin_time : float, default 10
            The bin time, in seconds, of the light curve used to measure
            :math:`F_{\\rm var}`. Only variability slower than this is counted. The default
            also catches changes of the count rate along each orbit (e.g. from the
            background near Earth occultations), which add power at the same frequencies
            as the gaps. Bin times as long as the GTIs measure only the variations from one
            GTI to the next, and remove fewer frequencies. Ignored if ``fill_lc=False``.

        Returns
        -------
        new_ps : :class:`GtiCorrPowerspectrum`
            A new power spectrum, without the removed frequencies. The ``mask`` attribute
            of the original object marks them as False, and its ``fvar`` attribute
            contains the measured :math:`F_{\\rm var}`.
        """
        import scipy.stats

        if self.lc is None:
            raise ValueError(
                "This power spectrum does not contain the light curve it was calculated from."
            )
        lc = self.lc
        good = create_gti_mask(lc.time, lc.gti, dt=lc.dt)
        self.exposure = np.sum(lc.gti[:, 1] - lc.gti[:, 0])

        visibility = Lightcurve(
            lc.time,
            np.where(good, np.mean(lc.counts[good]), 0.0),
            dt=lc.dt,
            gti=[[lc.tstart, lc.tstart + lc.tseg]],
            skip_checks=True,
        )
        ps_gti = Powerspectrum(visibility, norm="leahy")
        self.fvar = self._gti_fvar(fvar_bin_time)
        if self.fill_lc:
            ps_gti.power = ps_gti.power * self.fvar**2

        thresh = pds_detection_level(scipy.stats.norm.sf(self.sigma_threshold))
        bad = ps_gti.power > thresh
        if plot:
            self._plot_gti_features(ps_gti, thresh, figname)

        # Index of each frequency in the grid of the original periodogram
        idx = np.rint(self.freq / ps_gti.df).astype(int)
        if not (
            np.isclose(self.df, ps_gti.df)
            and np.allclose(self.freq / ps_gti.df, idx)
            and idx.min() >= 1
            and idx.max() <= bad.size
        ):
            raise ValueError("clean_gti_features must be called before rebinning.")
        keep = ~bad[idx - 1]

        self.mask = self.mask & keep
        new_ps = self.apply_mask(keep)
        for attr in ["lc", "sigma_threshold", "fill_lc", "exposure", "mjdref", "fvar"]:
            setattr(new_ps, attr, getattr(self, attr))
        new_ps.mask = np.ones(new_ps.freq.size, dtype=bool)
        return new_ps

    def _gti_fvar(self, bin_time):
        """Fractional rms of the variability in GTIs, on bins of ``bin_time`` seconds.

        Each stretch of consecutive light curve bins inside GTIs is cut in groups of
        ``bin_time / dt`` bins, which are summed. The excess variance of these sums gives
        :math:`F_{\\rm var}` (see :func:`stingray.utils.excess_variance`). Negative excess
        variances, expected for a constant source, give zero.

        Parameters
        ----------
        bin_time : float
            The bin time, in seconds.

        Returns
        -------
        fvar : float
            The fractional rms of the variability slower than ``bin_time``.
        """
        from .utils import excess_variance

        lc = self.lc
        n_bin = int(np.rint(bin_time / lc.dt))
        if n_bin < 1:
            raise ValueError("fvar_bin_time must be at least as long as the light curve bins.")
        good = create_gti_mask(lc.time, lc.gti, dt=lc.dt)
        # Start and end of each stretch of consecutive good bins
        edges = np.diff(np.concatenate([[0], good.astype(int), [0]]))
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        counts, errs = [], []
        for start, stop in zip(starts, stops):
            n = (stop - start) // n_bin
            if n == 0:
                continue
            sel = slice(start, start + n * n_bin)
            counts.append(lc.counts[sel].reshape(n, n_bin).sum(1))
            errs.append(np.sqrt((lc.counts_err[sel] ** 2).reshape(n, n_bin).sum(1)))
        if len(counts) == 0 or np.concatenate(counts).size < 2:
            raise ValueError("fvar_bin_time is longer than the GTIs.")
        counts = np.concatenate(counts)
        binned = Lightcurve(
            np.arange(counts.size) * bin_time,
            counts,
            err=np.concatenate(errs),
            dt=bin_time,
            err_dist=lc.err_dist,
            skip_checks=True,
        )
        norm_xs, _ = excess_variance(binned, normalization="norm_xs")
        return np.sqrt(max(norm_xs, 0))

    def _plot_gti_features(self, ps_gti, thresh, figname):
        """Plot the features in the power spectrum of the GTI-corrected light curve.

        This method generates a log-log plot of the power spectrum and saves it as a JPEG file.

        Parameters
        ----------
        ps_gti : Powerspectrum
            The power spectrum of the synthetic light curve having the mean counts inside GTIs
            and 0 outside, multiplied by Fvar squared if the gaps were filled with the mean.
        thresh : float
            The threshold value for the power spectrum, above which features are considered significant.
        figname : str
            The name of the figure file to be saved (without extension).
        """
        import matplotlib.pyplot as plt

        fig = plt.figure(figname)
        positive = ps_gti.power > 0
        plt.plot(ps_gti.freq[positive], ps_gti.power[positive])
        plt.axhline(thresh)
        if np.any(positive):  # A constant source has Fvar = 0: nothing to show on log axes
            plt.xscale("log")
            plt.yscale("log")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel(f"Power {ps_gti.norm}")
        plt.savefig(figname + ".jpg")
        plt.close(fig)

    def rebin(self, df=None, f=None, method="mean"):
        """Rebin the power spectrum linearly, also after notch filtering.

        If frequencies were removed by :meth:`clean_gti_features`, only the remaining
        ones are averaged, and ``m`` counts them. New bins left empty are dropped.

        Parameters
        ----------
        df: float
            The new frequency resolution.

        Other Parameters
        ----------------
        f: float
            The rebin factor. If specified, it substitutes ``df`` with
            ``f*self.df``, so ``f>1`` is recommended.
        method: {"mean" | "sum"}, default "mean"
            Average or sum the powers in each new bin.

        Returns
        -------
        bin_ps : :class:`GtiCorrPowerspectrum`
            The newly binned power spectrum.
        """
        if f is None and df is None:
            raise ValueError("You need to specify at least one between f and df")
        if df is None:
            df = f * self.df
        if np.allclose(np.diff(self.freq), self.df):
            return super().rebin(df=df, method=method)
        if df < self.df:
            raise ValueError("New frequency resolution must be larger than old one.")

        # New bins start where the first bin of the full frequency grid starts
        start = self.df / 2
        bin_idx = np.floor((self.freq - start) / df).astype(int)
        new_bins, inverse, counts = np.unique(bin_idx, return_inverse=True, return_counts=True)
        divisor = counts if method == "mean" else 1

        def _bin(values):
            return np.bincount(inverse, weights=values) / divisor

        def _bin_err(values):
            return np.sqrt(np.bincount(inverse, weights=values**2)) / divisor

        bin_ps = copy.copy(self)
        bin_ps.freq = start + (new_bins + 0.5) * df
        bin_ps.df = df
        for attr in ["power", "unnorm_power"]:
            if getattr(self, attr, None) is not None:
                setattr(bin_ps, attr, _bin(getattr(self, attr)))
            err_attr = attr + "_err"
            if getattr(self, err_attr, None) is not None:
                setattr(bin_ps, err_attr, _bin_err(getattr(self, err_attr)))
        m = np.broadcast_to(self.m, self.freq.shape)
        bin_ps.m = np.bincount(inverse, weights=m).astype(int)
        bin_ps.k = counts
        bin_ps.mask = None
        return bin_ps

    def rebin_log(self, *args, **kwargs):
        """Rebin the power spectrum logarithmically and filter out NaN values.

        This method overrides the parent class's `rebin_log` method by applying a mask
        to remove any bins where the rebinned power is NaN.

        Parameters
        ----------
        *args : tuple
            Positional arguments passed to the parent class's `rebin_log` method.
        **kwargs : dict
            Keyword arguments passed to the parent class's `rebin_log` method.

        Returns
        -------
        GtiCorrPowerspectrum
            A new power spectrum object with rebinned frequencies and powers,
            with NaN values filtered out.
        """
        new_ps = Powerspectrum.rebin_log(self, *args, **kwargs)
        mask = ~np.isnan(new_ps.power)
        return new_ps.apply_mask(mask)


def powerspectrum_from_time_array(
    times,
    dt,
    segment_size=None,
    gti=None,
    norm="frac",
    silent=False,
    use_common_mean=True,
    save_all=False,
    ft_method="fft",
):
    """
    Calculate a power spectrum from an array of event times.

    Parameters
    ----------
    times : ``np.array``
        Event arrival times.
    dt : float
        The time resolution of the intermediate light curves
        (sets the Nyquist frequency).

    Other parameters
    ----------------
    segment_size : float
        The length, in seconds, of the light curve segments that will be
        averaged. Only required (and used) for ``AveragedPowerspectrum``.
    gti : ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]``
        Additional, optional Good Time intervals that get intersected with
        the GTIs of the input object. Can cause errors if there are
        overlaps between these GTIs and the input object GTIs. If that
        happens, assign the desired GTIs to the input object.
    norm : str, default "frac"
        The normalization of the periodogram. ``abs`` is absolute rms, ``frac``
        is fractional rms, ``leahy`` is Leahy+83 normalization, and ``none`` is
        the unnormalized periodogram.
    use_common_mean : bool, default True
        The mean of the light curve can be estimated in each interval, or
        on the full light curve. This gives different results
        (Alston+2013). By default, we assume the mean is calculated on the
        full light curve, but the user can set ``use_common_mean`` to False
        to calculate it on a per-segment basis.
    silent : bool, default False
        Silence the progress bars.
    save_all : bool, default False
        Save all intermediate PDSs used for the final average. Use with care.
        This is likely to fill up your RAM on medium-sized datasets, and to
        slow down the computation when rebinning.
    ft_method : str, default "fft"
        How to Fourier-transform each segment. "fft" bins the events and uses
        the FFT; "nufft" uses the non-uniform FFT of the unbinned events, which
        requires the optional ``finufft`` package.

    Returns
    -------
    spec : :class:`~stingray.AveragedPowerspectrum` or :class:`~stingray.Powerspectrum`
        The output periodogram.
    """
    force_averaged = segment_size is not None
    # Suppress progress bar for single periodogram
    silent = silent or (segment_size is None)
    table = avg_pds_from_timeseries(
        times,
        gti,
        segment_size,
        dt,
        norm=norm,
        use_common_mean=use_common_mean,
        silent=silent,
        return_subcs=save_all,
        ft_method=ft_method,
    )

    return _create_powerspectrum_from_result_table(table, force_averaged=force_averaged)


def powerspectrum_from_events(
    events,
    dt,
    segment_size=None,
    gti=None,
    norm="frac",
    silent=False,
    use_common_mean=True,
    save_all=False,
    ft_method="fft",
):
    """
    Calculate a power spectrum from an event list.

    Parameters
    ----------
    events : :class:`~stingray.events.EventList`
        Event list to be analyzed.
    dt : float
        The time resolution of the intermediate light curves
        (sets the Nyquist frequency)

    Other parameters
    ----------------
    segment_size : float
        The length, in seconds, of the light curve segments that will be
        averaged. Only required (and used) for ``AveragedPowerspectrum``.
    gti : ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]``
        Additional, optional Good Time intervals that get intersected with
        the GTIs of the input object. Can cause errors if there are
        overlaps between these GTIs and the input object GTIs. If that
        happens, assign the desired GTIs to the input object.
    norm : str, default "frac"
        The normalization of the periodogram. ``abs`` is absolute rms, ``frac``
        is fractional rms, ``leahy`` is Leahy+83 normalization, and ``none`` is
        the unnormalized periodogram.
    use_common_mean : bool, default True
        The mean of the light curve can be estimated in each interval, or
        on the full light curve. This gives different results
        (Alston+2013). By default, we assume the mean is calculated on the
        full light curve, but the user can set ``use_common_mean`` to False
        to calculate it on a per-segment basis.
    silent : bool, default False
        Silence the progress bars.
    save_all : bool, default False
        Save all intermediate PDSs used for the final average. Use with care.
        This is likely to fill up your RAM on medium-sized datasets, and to
        slow down the computation when rebinning.
    ft_method : str, default "fft"
        How to Fourier-transform each segment. "fft" bins the events and uses
        the FFT; "nufft" uses the non-uniform FFT of the unbinned events, which
        requires the optional ``finufft`` package.

    Returns
    -------
    spec : :class:`~stingray.AveragedPowerspectrum` or :class:`~stingray.Powerspectrum`
        The output periodogram.
    """
    _check_events_not_empty("power spectrum", events)

    if gti is None:
        gti = events.gti

    dt = events.suggest_compatible_dt(dt)

    return powerspectrum_from_time_array(
        events.time,
        dt,
        segment_size,
        gti,
        norm=norm,
        silent=silent,
        use_common_mean=use_common_mean,
        save_all=save_all,
        ft_method=ft_method,
    )


def powerspectrum_from_lightcurve(
    lc, segment_size=None, gti=None, norm="frac", silent=False, use_common_mean=True, save_all=False
):
    """
    Calculate a power spectrum from a light curve

    Parameters
    ----------
    lc : `stingray.Lightcurve`
        Light curve to be analyzed.

    Other parameters
    ----------------
    segment_size : float
        The length, in seconds, of the light curve segments that will be
        averaged. Only required (and used) for ``AveragedPowerspectrum``.
    gti : ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]``
        Additional, optional Good Time intervals that get intersected with
        the GTIs of the input object. Can cause errors if there are
        overlaps between these GTIs and the input object GTIs. If that
        happens, assign the desired GTIs to the input object.
    norm : str, default "frac"
        The normalization of the periodogram. ``abs`` is absolute rms, ``frac``
        is fractional rms, ``leahy`` is Leahy+83 normalization, and ``none`` is
        the unnormalized periodogram.
    use_common_mean : bool, default True
        The mean of the light curve can be estimated in each interval, or
        on the full light curve. This gives different results
        (Alston+2013). By default, we assume the mean is calculated on the
        full light curve, but the user can set ``use_common_mean`` to False
        to calculate it on a per-segment basis.
    silent : bool, default False
        Silence the progress bars.
    save_all : bool, default False
        Save all intermediate PDSs used for the final average. Use with care.
        This is likely to fill up your RAM on medium-sized datasets, and to
        slow down the computation when rebinning.

    Returns
    -------
    spec : :class:`~stingray.AveragedPowerspectrum` or :class:`~stingray.Powerspectrum`
        The output periodogram.
    """
    force_averaged = segment_size is not None
    # Suppress progress bar for single periodogram
    silent = silent or (segment_size is None)
    err = None
    if lc.err_dist == "gauss":
        err = lc.counts_err
    if gti is None:
        gti = lc.gti

    table = avg_pds_from_timeseries(
        lc.time,
        gti,
        segment_size,
        lc.dt,
        norm=norm,
        use_common_mean=use_common_mean,
        silent=silent,
        fluxes=lc.counts,
        errors=err,
        return_subcs=save_all,
    )

    return _create_powerspectrum_from_result_table(table, force_averaged=force_averaged)


def powerspectrum_from_timeseries(
    ts,
    flux_attr,
    error_flux_attr=None,
    segment_size=None,
    norm="none",
    silent=False,
    use_common_mean=True,
    gti=None,
    save_all=False,
):
    """Calculate power spectrum from a time series

    Parameters
    ----------
    ts : `stingray.StingrayTimeseries`
        Input time series
    flux_attr : `str`
        What attribute of the time series will be used.

    Other parameters
    ----------------
    error_flux_attr : `str`
        What attribute of the time series will be used as error bar.
    segment_size : float
        The length, in seconds, of the light curve segments that will be
        averaged. Only required (and used) for ``AveragedPowerspectrum``.
    gti : ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]``
        Additional, optional Good Time intervals that get intersected with
        the GTIs of the input object. Can cause errors if there are
        overlaps between these GTIs and the input object GTIs. If that
        happens, assign the desired GTIs to the input object.
    norm : str, default "frac"
        The normalization of the periodogram. ``abs`` is absolute rms, ``frac``
        is fractional rms, ``leahy`` is Leahy+83 normalization, and ``none`` is
        the unnormalized periodogram.
    use_common_mean : bool, default True
        The mean of the light curve can be estimated in each interval, or
        on the full light curve. This gives different results
        (Alston+2013). By default, we assume the mean is calculated on the
        full light curve, but the user can set ``use_common_mean`` to False
        to calculate it on a per-segment basis.
    silent : bool, default False
        Silence the progress bars.
    save_all : bool, default False
        Save all intermediate PDSs used for the final average. Use with care.
        This is likely to fill up your RAM on medium-sized datasets, and to
        slow down the computation when rebinning.

    Returns
    -------
    spec : :class:`~stingray.AveragedCrossspectrum` or :class:`~stingray.Crossspectrum`
        The output cross spectrum.
    """
    force_averaged = segment_size is not None
    # Suppress progress bar for single periodogram
    silent = silent or (segment_size is None)
    if gti is None:
        gti = ts.gti

    err = None
    if error_flux_attr is not None:
        err = getattr(ts, error_flux_attr)

    results = avg_pds_from_timeseries(
        ts.time,
        gti,
        segment_size,
        ts.dt,
        norm=norm,
        use_common_mean=use_common_mean,
        silent=silent,
        fluxes=getattr(ts, flux_attr),
        errors=err,
        return_subcs=save_all,
    )

    return _create_powerspectrum_from_result_table(results, force_averaged=force_averaged)


def powerspectrum_from_lc_iterable(
    iter_lc,
    dt,
    segment_size=None,
    gti=None,
    norm="frac",
    silent=False,
    use_common_mean=True,
    save_all=False,
):
    """
    Calculate an average power spectrum from an iterable collection of light
    curves.

    Parameters
    ----------
    iter_lc : iterable of `stingray.Lightcurve` objects or ``np.array``
        Light curves. If arrays, use them as counts.
    dt : float
        The time resolution of the light curves
        (sets the Nyquist frequency).

    Other parameters
    ----------------
    segment_size : float, default None
        The length, in seconds, of the light curve segments that will be
        averaged. If not ``None``, it will be used to check the segment size of
        the output.
    gti : ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]``
        Additional, optional Good Time intervals that get intersected with
        the GTIs of the input object. Can cause errors if there are
        overlaps between these GTIs and the input object GTIs. If that
        happens, assign the desired GTIs to the input object.
    norm : str, default "frac"
        The normalization of the periodogram. ``abs`` is absolute rms, ``frac``
        is fractional rms, ``leahy`` is Leahy+83 normalization, and ``none`` is
        the unnormalized periodogram.
    use_common_mean : bool, default True
        The mean of the light curve can be estimated in each interval, or
        on the full light curve. This gives different results
        (Alston+2013). By default, we assume the mean is calculated on the
        full light curve, but the user can set ``use_common_mean`` to False
        to calculate it on a per-segment basis.
    silent : bool, default False
        Silence the progress bars.
    save_all : bool, default False
        Save all intermediate PDSs used for the final average. Use with care.

    Returns
    -------
    spec : :class:`~stingray.AveragedPowerspectrum` or :class:`~stingray.Powerspectrum`
        The output periodogram.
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
                err = None
                if lc.err_dist == "gauss":
                    err = lc.counts_err

                flux_iterable = get_flux_iterable_from_segments(
                    lc.time, gti, segment_size, n_bin, fluxes=lc.counts, errors=err
                )
                for out in flux_iterable:
                    yield out
            elif isinstance(lc, Iterable):
                yield lc
            else:
                raise TypeError(
                    "The inputs to `powerspectrum_from_lc_iterable`"
                    " must be Lightcurve objects or arrays"
                )

    table = avg_pds_from_iterable(
        iterate_lc_counts(iter_lc),
        dt,
        norm=norm,
        use_common_mean=use_common_mean,
        silent=silent,
        return_subcs=save_all,
    )
    return _create_powerspectrum_from_result_table(table, force_averaged=force_averaged)


def _create_powerspectrum_from_result_table(table, force_averaged=False):
    """
    Copy the columns and metadata from the results of
    ``stingray.fourier.avg_pds_from_XX`` functions into
    :class:`~stingray.AveragedPowerspectrum` or :class:`~stingray.Powerspectrum` objects.

    By default, allocates a Powerspectrum object if the number of
    averaged spectra is 1, otherwise an AveragedPowerspectrum.
    If the user specifies ``force_averaged=True``, it always allocates
    an AveragedPowerspectrum.

    Parameters
    ----------
    table : `astropy.table.Table`
        results of `avg_cs_from_iterables` or `avg_cs_from_iterables_quick`

    Other parameters
    ----------------
    force_averaged : bool, default False

    Returns
    -------
    spec : :class:`~stingray.AveragedPowerspectrum` or :class:`~stingray.Powerspectrum`
        The output periodogram.
    """
    if table is None:
        raise ValueError(
            "No usable segments were found to compute the power spectrum: "
            "the input data are empty or have zero counts."
        )
    if table.meta["m"] > 1 or force_averaged:
        cs = AveragedPowerspectrum()
    else:
        cs = Powerspectrum()

    cs.freq = np.array(table["freq"])
    cs.power = np.array(table["power"])
    cs.unnorm_power = np.array(table["unnorm_power"])

    for attr, val in table.meta.items():
        setattr(cs, attr, val)

    if "subcs" in table.meta:
        cs.cs_all = np.array(table.meta["subcs"])
        cs.unnorm_cs_all = np.array(table.meta["unnorm_subcs"])
        cs.nphots_all = np.array(table.meta["nphots_subcs"])
        cs.variance_all = table.meta.get("variance_subcs")

    cs.err_dist = "poisson"
    if hasattr(cs, "variance") and cs.variance is not None:
        cs.err_dist = "gauss"

    cs.power_err = cs.power / np.sqrt(cs.m)
    cs.unnorm_power_err = cs.unnorm_power / np.sqrt(cs.m)
    cs.nphots1 = cs.nphots
    return cs
