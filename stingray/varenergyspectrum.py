import copy
from collections import namedtuple
from collections.abc import Iterable
import numpy as np
import warnings
from stingray.base import StingrayObject
from stingray.gti import check_separate, create_gti_mask, cross_gtis, cross_two_gtis

from stingray.lightcurve import Lightcurve
from stingray.utils import (
    assign_value_if_none,
    excess_variance,
    fix_segment_size_to_integer_samples,
    show_progress,
    simon,
)

from stingray.fourier import (
    avg_cs_from_timeseries,
    avg_pds_from_timeseries,
    bias_term,
    fftfreq,
    get_average_ctrate,
)
from stingray.fourier import poisson_level, error_on_averaged_cross_spectrum, cross_to_covariance
from abc import ABCMeta, abstractmethod


__all__ = [
    "VarEnergySpectrum",
    "RmsEnergySpectrum",
    "RmsSpectrum",
    "LagEnergySpectrum",
    "LagSpectrum",
    "ExcessVarianceSpectrum",
    "CovarianceSpectrum",
    "ComplexCovarianceSpectrum",
    "CountSpectrum",
    "get_non_overlapping_ref_band",
]

# The data in one energy band. For events, ``time`` contains the arrival times, and the other
# fields are None. For light curves, ``counts`` is the flux in each time bin and ``variance`` the
# square of its error bar.
_BandData = namedtuple("_BandData", ["time", "counts", "variance"], defaults=[None, None])


def _as_lightcurve_list(data):
    """Return a list if the input is a light curve or a list of them, None otherwise."""
    if isinstance(data, Lightcurve):
        return [data]
    if isinstance(data, (list, tuple)) and all(isinstance(lc, Lightcurve) for lc in data):
        return list(data)
    return None


def _errors_between_energy_bands(cross, sub_power, ref_power, n_ave, sub_noise, ref_noise):
    """Errors on the cross spectra between many energy bands and the same reference band.

    These are equations 18 and 19 from Ingram 2019. They describe the scatter between energy bands,
    and are valid whether or not the reference band contains the photons of the subject band. They
    leave out the uncertainty from the reference band, because it is the same for all energies.

    Equation 18 contains the difference between two powers, that can be too small, or negative, when
    the reference band is much fainter than the subject band. Its true value is at least the noise
    of the subject band, so we use this as a lower limit.

    Parameters
    ----------
    cross : complex
        Cross spectrum, without the noise of the photons in common
    sub_power, ref_power : float
        Power in the subject and in the reference band
    n_ave : int
        Number of averaged powers
    sub_noise, ref_noise : float
        Noise level in the subject and in the reference band

    Returns
    -------
    phase_err : float
        Error on the phase lag. Infinite if the cross spectrum is not detected.
    modulus_err : float
        Error on the modulus, and on the real and imaginary parts, of the cross spectrum
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        _, _, _, modulus_err = error_on_averaged_cross_spectrum(
            cross, sub_power, ref_power, n_ave, sub_noise, ref_noise, common_ref=True
        )
        # Unlike np.maximum, np.fmax ignores NaNs
        modulus_err = np.fmax(modulus_err, np.sqrt(ref_power * sub_noise / (2 * n_ave)))
        # Equation 19 is equation 18 divided by the modulus, corrected for the bias
        bias = bias_term(sub_power, ref_power, sub_noise, ref_noise, n_ave)
        phase_err = modulus_err / np.sqrt(np.maximum(np.abs(cross) ** 2 - bias, 0))
    return phase_err, modulus_err


def get_non_overlapping_ref_band(channel_band, ref_band):
    """
    Ensures that the ``channel_band`` (i.e. the band of interest) is
    not contained within the ``ref_band`` (i.e. the reference band)

    Parameters
    ----------
    channel_band : iterable of type ``[elow, ehigh]``
        The lower/upper limits of the energies to be contained in the band
        of interest

    ref_band : iterable
        The lower/upper limits of the energies in the reference band

    Returns
    -------
    ref_intervals : iterable
        The channels that are both in the reference band in not in the
        bands of interest

    Examples
    --------
    >>> channel_band = [2, 3]
    >>> ref_band = [[0, 10]]
    >>> new_ref = get_non_overlapping_ref_band(channel_band, ref_band)
    >>> assert np.allclose(new_ref, [[0, 2], [3, 10]])

    Test this also works with a 1-D ref. band
    >>> new_ref = get_non_overlapping_ref_band(channel_band, [0, 10])
    >>> assert np.allclose(new_ref, [[0, 2], [3, 10]])
    >>> new_ref = get_non_overlapping_ref_band([0, 1], [[2, 3]])
    >>> assert np.allclose(new_ref, [[2, 3]])
    """
    channel_band = np.asanyarray(channel_band)
    ref_band = np.asanyarray(ref_band)
    if len(ref_band.shape) <= 1:
        ref_band = np.asanyarray([ref_band])
    if check_separate(ref_band, [channel_band]):
        return np.asanyarray(ref_band)
    not_channel_band = [
        [0, channel_band[0]],
        [channel_band[1], np.max([np.max(ref_band), channel_band[1] + 1])],
    ]

    return cross_two_gtis(ref_band, not_channel_band)


def _decode_energy_specification(energy_spec):
    """Decode the energy specification tuple.

    Parameters
    ----------
    energy_spec : iterable
        list containing the energy specification
        Must have the following structure:
            * energy_spec[0]: lower edge of (log) energy space
            * energy_spec[1]: upper edge of (log) energy space
            * energy_spec[2] +1 : energy bin edges (hence the +1)
            * {`lin` | `log`} flat deciding whether the energy space is linear
              or logarithmic

    Returns
    -------
    energies : numpy.ndarray
        An array of lower/upper bin edges for the energy array

    Examples
    --------
    >>> _decode_energy_specification([0, 2, 2, 'lin'])
    Traceback (most recent call last):
     ...
    ValueError: Energy specification must be a tuple
    >>> a = _decode_energy_specification((0, 2, 2, 'lin'))
    >>> assert np.allclose(a, [0, 1, 2])
    >>> a = _decode_energy_specification((1, 4, 2, 'log'))
    >>> assert np.allclose(a, [1, 2, 4])
    """
    if not isinstance(energy_spec, tuple):
        raise ValueError("Energy specification must be a tuple")

    if energy_spec[-1].lower() not in ["lin", "log"]:
        raise ValueError("Incorrect energy specification")

    log_distr = True if energy_spec[-1].lower() == "log" else False

    if log_distr:
        energies = np.logspace(
            np.log10(energy_spec[0]), np.log10(energy_spec[1]), energy_spec[2] + 1
        )
    else:
        energies = np.linspace(energy_spec[0], energy_spec[1], energy_spec[2] + 1)

    return energies


class VarEnergySpectrum(StingrayObject, metaclass=ABCMeta):
    """
    Base class for variability-energy spectrum.

    This class is only a base for the various variability spectra, and it's
    not to be instantiated by itself.

    The input data can be an event list or, if the photons are not available, a list of
    light curves, one for each energy band. In this case:

    * all light curves must have the same time bins (``bin_time`` is ignored);
    * ``energy_spec`` gives the edges of the energy bands of the light curves, in order;
    * the reference band is the sum of the light curves whose energies are inside ``ref_band``;
    * the noise of the light curves with ``err_dist="poisson"`` is calculated from their
      counts, otherwise from their error bars (see :doc:`/error_bars`).

    Parameters
    ----------
    events : :class:`stingray.events.EventList` object, or list of :class:`stingray.Lightcurve`
        event list, or one light curve per energy band

    freq_interval : ``[f0, f1]``, floats
        the frequency range over which calculating the variability quantity

    energy_spec : list or tuple ``(emin, emax, N, type)``
        if a ``list`` is specified, this is interpreted as a list of bin edges;
        if a ``tuple`` is provided, this will encode the minimum and maximum
        energies, the number of intervals, and ``lin`` or ``log``.

    Other Parameters
    ----------------
    ref_band : ``[emin, emax``], floats; default ``None``
        minimum and maximum energy of the reference band. If ``None``, the
        full band is used.

    bin_time : float, default 1
        Time resolution, in seconds, of the light curves created from the events.

    use_pi : bool, default ``False``
        Use channel instead of energy

    segment_size : float
        Length, in seconds, of the segments of data used for the averaged periodograms.

    events2 : :class:`stingray.events.EventList` object, or (list of) :class:`stingray.Lightcurve`
        Data for the second channel, if not the same. Useful if the
        reference band has to be taken from another detector. A list needs one light curve per
        energy band; a single light curve is used as reference for all energy bands. The noise
        of these data must be independent of that of ``events``.

    return_complex: bool, default False
        In spectra that produce complex values, return the whole spectrum.
        Otherwise, the absolute value will be returned.

    Attributes
    ----------
    events1 : array-like
        list of events used to produce the spectrum

    events2 : array-like
        if the spectrum requires it, second list of events

    freq_interval : array-like
        interval of frequencies used to calculate the spectrum

    energy_intervals : ``[[e00, e01], [e10, e11], ...]``
        energy intervals used for the spectrum

    spectrum : array-like
        the spectral values, corresponding to each energy interval

    spectrum_error : array-like
        the error bars corresponding to spectrum

    energy : array-like
        The centers of energy intervals
    """

    main_array_attr = "energy"

    # Whether the input data are light curves, and if they all contain photon counts.
    _use_lightcurves = False
    _is_poisson = True

    def __init__(
        self,
        events=None,
        freq_interval=None,
        energy_spec=None,
        ref_band=None,
        bin_time=1,
        use_pi=False,
        segment_size=None,
        events2=None,
        return_complex=False,
        min_phot_per_segment=10,
    ):
        if isinstance(energy_spec, tuple):
            energies = _decode_energy_specification(energy_spec)
        elif isinstance(energy_spec, Iterable) and not isinstance(energy_spec, str):
            energies = np.asanyarray(energy_spec)
        elif events is not None:
            raise ValueError(
                f"Energy specification must be a tuple or a list (input: {energy_spec})"
            )

        # This will be set to True in ComplexCovariance
        self.return_complex = return_complex
        self.freq_interval = freq_interval
        self.use_pi = use_pi
        # Store as float64: a longdouble bin time shifts the frequency grid by a rounding error,
        # which moves the bins at the edges of freq_interval (see issue 1147).
        self.bin_time = float(bin_time)
        self.min_phot_per_segment = min_phot_per_segment
        if energy_spec is not None:
            self.energy_intervals = list(zip(energies[0:-1], energies[1:]))
        else:
            self.energy_intervals = None
        self.ref_band = np.asanyarray(assign_value_if_none(ref_band, [0, np.inf]))
        if len(self.ref_band.shape) <= 1:
            self.ref_band = np.asanyarray([self.ref_band])

        self.segment_size = self.delta_nu = None

        if events is None:
            self.events1 = self.events2 = None
            # This will be set to True in ComplexCovariance
            return

        self.energy_intervals = list(zip(energies[0:-1], energies[1:]))

        self.events1 = events
        self.events2 = assign_value_if_none(events2, events)
        self._analyze_inputs()

        self.ref_band = np.asanyarray(assign_value_if_none(ref_band, [0, np.inf]))

        if len(self.ref_band.shape) <= 1:
            self.ref_band = np.asanyarray([self.ref_band])

        self.segment_size = self.delta_nu = None
        if segment_size is not None:
            # Round the segment to whole bins for event lists too, as fourier.py does, so that
            # the frequency mask in _get_good_frequency_bins has the same length as the spectrum.
            segment_size, _ = fix_segment_size_to_integer_samples(segment_size, self.bin_time)
            self.segment_size = segment_size
            self.delta_nu = 1 / self.segment_size

        self._create_empty_spectrum()

        if not self._use_lightcurves and (events.time is None or len(events.time) == 0):
            simon("There are no events in your event list! Can't make a spectrum!")
        else:
            self._spectrum_function()

    @property
    def energy(self):
        """Give the centers of the energy intervals."""
        if not hasattr(self, "_energy") or self._energy is None:
            if self.energy_intervals is None or len(self.energy_intervals) == 0:
                self._energy = []
            else:
                self._energy = np.sum(self.energy_intervals, axis=1) / 2
        return self._energy

    @energy.setter
    def energy(self, value):
        self._energy = value

    def _analyze_inputs(self):
        """Make some checks on the inputs and set some internal variable.

        If the object of events1 is the same as events2, set `same_events` to True.
        This will, for example, tell the methods to use events1 for the subject bands
        and events2 for the reference band (useful in deadtime-affected data).

        Also, if the event lists are distinct, calculate common GTIs.
        """
        lcs1, lcs2 = _as_lightcurve_list(self.events1), _as_lightcurve_list(self.events2)
        if (lcs1 is None) != (lcs2 is None):
            raise TypeError("events and events2 must both be event lists or both light curves")
        if lcs1 is not None:
            self._analyze_lightcurves(lcs1, lcs2)
            return

        events1 = self.events1
        events2 = self.events2
        common_gti = events1.gti
        if events2 is None or events2 is events1:
            self.events2 = self.events1
            self.same_events = True
        else:
            common_gti = cross_two_gtis(events1.gti, events2.gti)
            self.same_events = False
        self.gti = common_gti

    def _analyze_lightcurves(self, lcs1, lcs2):
        """Check that the light curves are compatible, and set the same variables as for events."""
        self._use_lightcurves = True
        self.same_events = self.events2 is self.events1
        # A single light curve, not in a list, is the reference for all energy bands.
        self._single_reference = not self.same_events and isinstance(self.events2, Lightcurve)

        n_bands = len(self.energy_intervals)
        if len(lcs1) != n_bands or not (self._single_reference or len(lcs2) == n_bands):
            raise ValueError(
                f"energy_spec defines {n_bands} energy bands: "
                "please provide one light curve per energy band"
            )

        first = lcs1[0]
        for lc in lcs1 + lcs2:
            if (
                lc.n != first.n
                or not np.isclose(lc.dt, first.dt)
                or lc.mjdref != first.mjdref
                or np.max(np.abs(lc.time - first.time)) > 0.01 * first.dt
            ):
                raise ValueError("All light curves must have the same time bins and MJDREF")

        if self.bin_time != 1 and not np.isclose(self.bin_time, first.dt):
            warnings.warn("bin_time is ignored: the time resolution is that of the light curves")

        # Use object arrays: StingrayObject would try to save a list as a column of the spectrum.
        self.events1 = np.empty(len(lcs1), dtype=object)
        self.events1[:] = lcs1
        self.events2 = self.events1
        if not self.same_events:
            self.events2 = np.empty(len(lcs2), dtype=object)
            self.events2[:] = lcs2
        self.bin_time = float(first.dt)
        self.gti = cross_gtis([lc.gti for lc in lcs1 + lcs2])
        self._is_poisson = all(lc._gaussian_counts_err() is None for lc in lcs1 + lcs2)

    def _create_empty_spectrum(self):
        """Allocate the arrays of the output spectrum.

        Default value is NaN. This is because most spectral timing products are
        prone to numerical errors, and it's more informative to have a default invalid
        value rather than something like, e.g., 0 or 1
        """
        if self.return_complex:
            dtype = complex
        else:
            dtype = float

        self.spectrum = np.zeros(len(self.energy_intervals), dtype=dtype) + np.nan
        self.spectrum_error = np.zeros_like(self.spectrum, dtype=dtype) + np.nan

    def _get_times_from_energy_range(self, events, erange):
        """Get event times from the wanted energy range.

        Parameters
        ----------
        events : :class:`~stingray.events.EventList`
            Input event list
        erange : [e0, e1] or [[e0, e1], [e2, e3], ...]
            Energy range(s) in keV, or PI channel range(s) if ``self.use_pi`` is True

        Returns
        -------
        out_ev : :class:`~stingray.events.EventList`
            The filtered event list.
        """
        return events.time[self._get_energy_mask(events, erange)]

    def _get_band_data(self, data, erange):
        """Get the data in the wanted energy range(s).

        Parameters
        ----------
        data : ``self.events1`` or ``self.events2``
            Event list, or list of light curves
        erange : [e0, e1] or [[e0, e1], [e2, e3], ...]
            Energy range(s) in keV, or PI channel range(s) if ``self.use_pi`` is True

        Returns
        -------
        band : ``_BandData``
            The arrival times of the events, or the sum of the light curves.
        """
        if not self._use_lightcurves:
            return _BandData(self._get_times_from_energy_range(data, erange))

        if data is self.events2 and self._single_reference:
            lcs = data
        else:
            lcs = [lc for lc, good in zip(data, self._get_lightcurve_mask(erange)) if good]
        if len(lcs) == 0:
            raise ValueError(f"No light curves in the energy range {erange}")

        counts = np.sum([lc.counts for lc in lcs], axis=0)
        # The variance expected from Poisson statistics is the number of counts
        errors = [lc._gaussian_counts_err(silent=True) for lc in lcs]
        variance = np.sum(
            [lc.counts if err is None else err**2 for lc, err in zip(lcs, errors)], axis=0
        )
        return _BandData(lcs[0].time, counts, variance)

    def _get_lightcurve_mask(self, erange):
        """Select the light curves whose energy band is inside one of the energy ranges."""
        mask = np.zeros(len(self.energy_intervals), dtype=bool)
        for i, (elow, ehigh) in enumerate(self.energy_intervals):
            for emin, emax in np.atleast_2d(erange):
                if emin <= elow and ehigh <= emax:
                    mask[i] = True
                elif emin < ehigh and elow < emax:
                    raise ValueError(
                        f"The limits of the energy range {emin:g}-{emax:g} must be edges of the "
                        "energy bands of the light curves"
                    )
        return mask

    def _get_noise_rate(self, band):
        """Count rate of a Poisson process with the same noise as the data in this energy band.

        For events, this is just the count rate. For light curves, it is the variance in each
        bin divided by the bin time.
        """
        return get_average_ctrate(band.time, self.gti, self.segment_size, counts=band.variance)

    def _average_pds(self, band, norm):
        """Averaged periodogram in one energy band."""
        return avg_pds_from_timeseries(
            band.time,
            self.gti,
            self.segment_size,
            self.bin_time,
            silent=True,
            norm=norm,
            fluxes=band.counts,
        )

    def _average_reference_pds(self, ref_band, norm):
        """Averaged periodogram in the reference band. Raise an error if it has no data."""
        results = self._average_pds(ref_band, norm=norm)
        if results is None:
            raise ValueError(
                "No usable segments were found in the reference band: there are no data "
                "inside the GTIs, or all segments have zero counts."
            )
        return results

    def _average_cs(self, band1, band2, norm):
        """Averaged cross spectrum between two energy bands."""
        return avg_cs_from_timeseries(
            band1.time,
            band2.time,
            self.gti,
            self.segment_size,
            self.bin_time,
            silent=True,
            norm=norm,
            fluxes1=band1.counts,
            fluxes2=band2.counts,
        )

    def _get_energy_mask(self, events, erange):
        """Select the events in one or more energy (or PI channel) ranges."""
        energies = events.pi if self.use_pi else events.energy
        mask = np.zeros(len(energies), dtype=bool)
        for emin, emax in np.atleast_2d(erange):
            mask |= (energies >= emin) & (energies < emax)
        return mask

    def _get_shared_count_rate(self, erange):
        """Count rate of the photons that are both in the subject and in the reference band.

        The Poisson noise of these photons is the same in the two bands, so that it does
        not average out in the cross spectrum. For light curves, see ``_get_noise_rate``.
        """
        if not self.same_events:
            return 0.0
        if self._use_lightcurves:
            shared = self._get_lightcurve_mask(erange) & self._get_lightcurve_mask(self.ref_band)
            if not np.any(shared):
                return 0.0
            return self._get_noise_rate(self._get_band_data(self.events1, erange))
        mask = self._get_energy_mask(self.events1, erange)
        mask &= self._get_energy_mask(self.events1, self.ref_band)
        if not np.any(mask):
            return 0.0
        return get_average_ctrate(self.events1.time[mask], self.gti, self.segment_size)

    def _get_good_frequency_bins(self, freq=None):
        """Get frequency mask corresponding to the wanted frequency interval

        Parameters
        ----------
        freq : ``np.array``, default None
            The frequency array. If None, it will get calculated from the number
            of spectral bins using `np.fft.fftfreq`

        Returns
        -------
        freq_mask : ``np.array`` of bool
            The frequency mask.
        """
        if freq is None:
            n_bin = np.rint(self.segment_size / self.bin_time)
            freq = fftfreq(int(n_bin), self.bin_time)
            freq = freq[freq > 0]
        good = (freq >= self.freq_interval[0]) & (freq < self.freq_interval[1])
        return good

    def _construct_lightcurves(
        self, channel_band, tstart=None, tstop=None, exclude=True, only_base=False
    ):
        """
        Construct light curves from event data, for each band of interest.

        Parameters
        ----------
        channel_band : iterable of type ``[elow, ehigh]``
            The lower/upper limits of the energies to be contained in the band
            of interest

        tstart : float, optional, default ``None``
            A common start time (if start of observation is different from
            the first recorded event)

        tstop : float, optional, default ``None``
            A common stop time (if start of observation is different from
            the first recorded event)

        exclude : bool, optional, default ``True``
            if ``True``, exclude the band of interest from the reference band

        only_base : bool, optional, default ``False``
            if ``True``, only return the light curve of the channel of interest, not
            that of the reference band

        Returns
        -------
        base_lc : :class:`Lightcurve` object
            The light curve of the channels of interest

        ref_lc : :class:`Lightcurve` object (only returned if ``only_base`` is ``False``)
            The reference light curve for comparison with ``base_lc``
        """
        if self.use_pi:
            energies1 = self.events1.pi
            energies2 = self.events2.pi
        else:
            energies2 = self.events2.energy
            energies1 = self.events1.energy

        gti = cross_two_gtis(self.events1.gti, self.events2.gti)

        tstart = assign_value_if_none(tstart, gti[0, 0])
        tstop = assign_value_if_none(tstop, gti[-1, -1])

        good = (energies1 >= channel_band[0]) & (energies1 < channel_band[1])
        base_lc = Lightcurve.make_lightcurve(
            self.events1.time[good],
            self.bin_time,
            tstart=tstart,
            tseg=tstop - tstart,
            gti=gti,
            mjdref=self.events1.mjdref,
        )

        if only_base:
            return base_lc

        if exclude:
            ref_intervals = get_non_overlapping_ref_band(channel_band, self.ref_band)
        else:
            ref_intervals = self.ref_band

        ref_lc = Lightcurve(
            base_lc.time,
            np.zeros_like(base_lc.counts),
            gti=base_lc.gti,
            mjdref=base_lc.mjdref,
            dt=base_lc.dt,
            err_dist=base_lc.err_dist,
            skip_checks=True,
        )

        for i in ref_intervals:
            good = (energies2 >= i[0]) & (energies2 < i[1])
            new_lc = Lightcurve.make_lightcurve(
                self.events2.time[good],
                self.bin_time,
                tstart=tstart,
                tseg=tstop - tstart,
                gti=base_lc.gti,
                mjdref=self.events2.mjdref,
            )
            ref_lc = ref_lc + new_lc

        ref_lc.err_dist = base_lc.err_dist
        return base_lc, ref_lc

    @abstractmethod
    def _spectrum_function(self):
        pass

    def check_phot_per_segment(self, phot_per_segment, eint):
        """Check if the number of photons per segment is enough.

        Parameters
        ----------
        phot_per_segment: float or int
            Number of photons in the segment
        eint: iterable
            Energy interval
        """
        if not self._is_poisson:
            # The units of the flux are arbitrary, there are no photons to count.
            return True
        if phot_per_segment < self.min_phot_per_segment:
            streint = [f"{x:g}" for x in eint]
            warnings.warn(
                f"Low count rate in the {streint[0]}-{streint[1]} subject band: "
                f"{phot_per_segment:g} ct/segment (<{self.min_phot_per_segment:g}). Skipping. "
                "If you know what you're doing, you can set the `min_phot_per_segment` "
                "parameter to a lower value, but in general, we recommend to use fewer "
                "subject bands",
            )
            return False
        return True

    @property
    def _is_integrated_over_bins(self):
        """Whether the values are totals in each energy bin, like counts or absolute rms."""
        return getattr(self, "norm", "frac") != "frac"

    def save_as_xspec(self, outroot, header_keywords=None):
        """Save the spectrum in a format that can be read by XSPEC.

        XSPEC works with the total in each energy bin. Counts, and rms and covariance
        in absolute units, are already totals and are saved unchanged. Fractional
        quantities and lags are multiplied by the bin width: XSPEC divides by it when
        plotting, so that the plot shows the original values.

        The response file is flat: it contains no effective area or energy resolution.
        This is a good approximation for fractional quantities and lags, where the
        effective area cancels out. For counts and absolute units, it means that a fit
        describes the *detected* counts, not the spectrum emitted by the source.

        For real-valued spectra, the method will produce three files using
        ``outroot`` as the base name:

        * ``outroot.txt``: a plain-text file containing the energy edges, the
          spectrum and its error, used as input to create the XSPEC files.
        * ``outroot.pha``: the spectral file.
        * ``outroot.rsp``: the corresponding response file.

        For complex spectra, the method will produce six files, corresponding to the
        real and imaginary parts of the spectrum:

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
        RuntimeError
            If the underlying XSPEC/HEASOFT tools needed to create the XSPEC
            files are not available. This is raised by :func:`stingray.io.save_as_xspec`.
        """
        from .io import save_as_xspec

        eints = self.energy_intervals
        energies = np.sum(eints, axis=1) / 2
        de = np.diff(eints, axis=1).flatten()

        spectrum, spectrum_error = self.spectrum, self.spectrum_error
        if self._is_integrated_over_bins:
            # `stingray.io.save_as_xspec` expects densities, and multiplies them by the bin width
            spectrum, spectrum_error = spectrum / de, spectrum_error / de
            warnings.warn(
                "Counts and absolute-norm spectra are saved with a flat response, without the "
                "effective area and energy resolution of the instrument. Fits in XSPEC will "
                "describe the detected counts, not the spectrum of the source."
            )

        simon(
            "The XSPEC-compatible files created by the mission pipelines often include "
            "corrections that we cannot reproduce here. When comparing or simultaneously "
            "fitting these spectra with those produced by the pipelines, make sure to "
            "take this into account. Some corrections can be introduced by providing the "
            "necessary keywords using the `header_keywords` keyword argument if needed. "
        )

        if "complex" not in str(spectrum.dtype):
            save_as_xspec(
                energies,
                de,
                spectrum,
                spectrum_error,
                outroot,
                header_keywords=header_keywords,
            )
        else:
            save_as_xspec(
                energies,
                de,
                spectrum.real,
                spectrum_error.real,
                outroot + "_real",
                header_keywords=header_keywords,
            )
            save_as_xspec(
                energies,
                de,
                spectrum.imag,
                spectrum_error.imag,
                outroot + "_imag",
                header_keywords=header_keywords,
            )


class RmsSpectrum(VarEnergySpectrum):
    """Calculate the rms-Energy spectrum.

    For each energy interval, calculate the power density spectrum in
    absolute or fractional r.m.s. normalization, and integrate it in the
    given frequency range to obtain the rms. If ``events2`` is specified,
    the cospectrum is used instead of the PDS.

    We assume absolute r.m.s. normalization. To get the fractional r.m.s.
    we just divide by the mean count rate.

    Parameters
    ----------
    events : :class:`stingray.events.EventList` object, or list of :class:`stingray.Lightcurve`
        event list, or one light curve per energy band (see :class:`VarEnergySpectrum`)

    freq_interval : ``[f0, f1]``, list of float
        the frequency range over which calculating the variability quantity

    energy_spec : list or tuple ``(emin, emax, N, type)``
        if a ``list`` is specified, this is interpreted as a list of bin edges;
        if a ``tuple`` is provided, this will encode the minimum and maximum
        energies, the number of intervals, and ``lin`` or ``log``.

    Other Parameters
    ----------------
    ref_band : ``[emin, emax]``, float; default ``None``
        minimum and maximum energy of the reference band. If ``None``, the
        full band is used.

    use_pi : bool, default ``False``
        Use channel instead of energy

    events2 : :class:`stingray.events.EventList` object, or (list of) :class:`stingray.Lightcurve`
        event list or light curves for the second channel, if not the same. Useful if the
        reference band has to be taken from another detector.

    norm : str, one of ["abs", "frac"]
        The normalization of the rms, whether absolute or fractional.

    Attributes
    ----------
    events1 : array-like
        list of events used to produce the spectrum

    events2 : array-like
        if the spectrum requires it, second list of events

    freq_interval : array-like
        interval of frequencies used to calculate the spectrum

    energy_intervals : ``[[e00, e01], [e10, e11], ...]``
        energy intervals used for the spectrum

    spectrum : array-like
        the spectral values, corresponding to each energy interval

    spectrum_error : array-like
        the errorbars corresponding to spectrum
    """

    def __init__(
        self,
        events=None,
        energy_spec=None,
        ref_band=None,
        freq_interval=[0, 1],
        bin_time=1,
        use_pi=False,
        segment_size=None,
        events2=None,
        norm="frac",
    ):
        self.norm = norm
        VarEnergySpectrum.__init__(
            self,
            events,
            freq_interval=freq_interval,
            energy_spec=energy_spec,
            bin_time=bin_time,
            use_pi=use_pi,
            ref_band=ref_band,
            segment_size=segment_size,
            events2=events2,
        )

    def _spectrum_function(self):
        if self._use_lightcurves and self._single_reference and len(self.energy_intervals) > 1:
            raise ValueError("events2 must contain one light curve per energy band")

        # Get the frequency bins to be averaged in the final results.
        good = self._get_good_frequency_bins()
        n_ave_bin = np.count_nonzero(good)

        # Get the frequency resolution of the final spectrum.
        delta_nu_after_mean = self.delta_nu * n_ave_bin

        for i, eint in enumerate(show_progress(self.energy_intervals)):
            # Extract events from the subject band and calculate the count rate
            # and Poisson noise level.
            sub_band = self._get_band_data(self.events1, eint)
            countrate_sub = self._get_noise_rate(sub_band)
            if not self.check_phot_per_segment(countrate_sub * self.segment_size, eint):
                continue

            # Calculate the PDS
            results = self._average_pds(sub_band, norm="abs")
            if results is None:
                continue
            mean_sub_power = np.mean(results["power"][good])

            # If we provided the `events2` array, calculate the rms from the
            # cospectrum, otherwise from the PDS
            if not self.same_events:
                # Extract events from the subject band in the other array, and
                # calculate the count rate and the PDS.
                sub_band2 = self._get_band_data(self.events2, eint)
                countrate_sub2 = self._get_noise_rate(sub_band2)
                if not self.check_phot_per_segment(countrate_sub2 * self.segment_size, eint):
                    continue
                results2 = self._average_pds(sub_band2, norm="abs")
                if results2 is None:
                    continue
                mean_sub_power2 = np.mean(results2["power"][good])

                # Calculate the cross spectrum
                results = self._average_cs(sub_band, sub_band2, norm="abs")
                if results is None:
                    continue
                # The noise of the two detectors is independent, and it is not in the cospectrum
                signal_power = np.abs(np.mean(results["power"][good]))
                # Variance of the cospectrum, before averaging (Ingram 2019, eq. 13)
                power_var = (mean_sub_power * mean_sub_power2 + signal_power**2) / 2
            else:
                power_noise = poisson_level(norm="abs", meanrate=countrate_sub)
                signal_power = np.abs(mean_sub_power - power_noise)
                # The standard deviation of the power is the power itself, noise included
                # (Ingram 2019, eq. 20 with zero coherence. Note that eq. 22, for the rms, has a
                # misprint: the last term should be 2 * rms**2 * rms_noise**2)
                power_var = mean_sub_power**2

            m_ave, mean = [results.meta[key] for key in ["m", "mean"]]
            meanrate = mean / self.bin_time

            rms = np.sqrt(signal_power * delta_nu_after_mean)

            # Propagate the error of the averaged power to the rms
            power_err = np.sqrt(power_var / (m_ave * n_ave_bin))
            rms_err = power_err * delta_nu_after_mean / (2 * rms)
            if self.norm == "frac":
                rms, rms_err = rms / meanrate, rms_err / meanrate

            self.spectrum[i] = rms
            self.spectrum_error[i] = rms_err


RmsEnergySpectrum = RmsSpectrum


class ExcessVarianceSpectrum(VarEnergySpectrum):
    """Calculate the Excess Variance spectrum.

    For each energy interval, calculate the excess variance in the specified
    frequency range.

    Parameters
    ----------
    events : :class:`stingray.events.EventList` object, or list of :class:`stingray.Lightcurve`
        event list, or one light curve per energy band (see :class:`VarEnergySpectrum`)

    freq_interval : ``[f0, f1]``, list of float
        the frequency range over which calculating the variability quantity

    energy_spec : list or tuple ``(emin, emax, N, type)``
        if a list is specified, this is interpreted as a list of bin edges;
        if a tuple is provided, this will encode the minimum and maximum
        energies, the number of intervals, and ``lin`` or ``log``.

    Other Parameters
    ----------------
    use_pi : bool, default ``False``
        Use channel instead of energy

    Attributes
    ----------
    events1 : array-like
        list of events used to produce the spectrum

    freq_interval : array-like
        interval of frequencies used to calculate the spectrum

    energy_intervals : ``[[e00, e01], [e10, e11], ...]``
        energy intervals used for the spectrum

    spectrum : array-like
        the spectral values, corresponding to each energy interval

    spectrum_error : array-like
        the errorbars corresponding to spectrum
    """

    def __init__(
        self,
        events,
        freq_interval,
        energy_spec,
        bin_time=1,
        use_pi=False,
        segment_size=None,
        normalization="fvar",
    ):
        self.normalization = normalization
        accepted_normalizations = ["fvar", "none"]
        if normalization not in accepted_normalizations:
            raise ValueError(
                "The normalization of excess variance must be one of {}".format(
                    accepted_normalizations
                )
            )

        VarEnergySpectrum.__init__(
            self,
            events,
            freq_interval,
            energy_spec,
            bin_time=bin_time,
            use_pi=use_pi,
            segment_size=segment_size,
        )

    def _spectrum_function(self):
        for i, eint in enumerate(self.energy_intervals):
            if self._use_lightcurves:
                lc = copy.deepcopy(self.events1[i])
                lc.gti = self.gti
                if lc._gaussian_counts_err(silent=True) is None:
                    lc.err_dist = "poisson"
            else:
                lc = self._construct_lightcurves(eint, exclude=False, only_base=True)
            # The bins outside GTIs are empty: they would look like variability.
            lc = lc.apply_gtis(inplace=False)

            self.spectrum[i], self.spectrum_error[i] = excess_variance(lc, self.normalization)


class CountSpectrum(VarEnergySpectrum):
    """Calculate the energy spectrum.

    For each energy interval, compute the counts inside the good time intervals.

    Parameters
    ----------
    events : :class:`stingray.events.EventList` object, or list of :class:`stingray.Lightcurve`
        event list, or one light curve per energy band (see :class:`VarEnergySpectrum`)

    energy_spec : list or tuple ``(emin, emax, N, type)``
        if a ``list`` is specified, this is interpreted as a list of bin edges;
        if a ``tuple`` is provided, this will encode the minimum and maximum
        energies, the number of intervals, and ``lin`` or ``log``.

    Other Parameters
    ----------------
    use_pi : bool, default ``False``
        Use channel instead of energy

    Attributes
    ----------
    events1 : array-like
        list of events used to produce the spectrum

    energy_intervals : ``[[e00, e01], [e10, e11], ...]``
        energy intervals used for the spectrum

    spectrum : array-like
        the spectral values, corresponding to each energy interval

    spectrum_error : array-like
        the errorbars corresponding to spectrum
    """

    _is_integrated_over_bins = True

    def __init__(self, events, energy_spec, use_pi=False):
        VarEnergySpectrum.__init__(
            self,
            events,
            None,
            energy_spec,
            use_pi=use_pi,
        )

    def _spectrum_function(self):
        for i, eint in show_progress(enumerate(self.energy_intervals)):
            sub_band = self._get_band_data(self.events1, eint)

            if self._use_lightcurves:
                good = create_gti_mask(sub_band.time, self.gti, dt=self.bin_time)
                self.spectrum[i] = np.sum(sub_band.counts[good])
                self.spectrum_error[i] = np.sqrt(np.sum(sub_band.variance[good]))
                continue

            times = sub_band.time
            if times.size > 0:
                times = times[create_gti_mask(times, self.gti, dt=0)]

            sp = times.size
            self.spectrum[i] = sp
            self.spectrum_error[i] = np.sqrt(sp)


class LagSpectrum(VarEnergySpectrum):
    """Calculate the lag-energy spectrum.

    For each energy interval, calculate the lag between two bands.
    If ``events2`` is specified, the reference band is chosen from this second
    event list, while the energy bands from ``events``.

    The phase lag is converted to a time lag using the mean frequency of the signal in
    ``freq_interval``, weighted with the cross spectrum. This frequency is different for each energy
    band, and is stored in ``mean_freq``: to get the phase lags in radians, multiply ``spectrum``
    and ``spectrum_error`` by ``2 * np.pi * mean_freq``. See :doc:`/lag_energy` for the details, the
    changes between versions, and why the values can differ from published ones.

    The error bars describe the scatter between energy bands, as needed to compare the lags at
    different energies or to fit a model to them (Ingram 2019, MNRAS, 489, 3927). They do not
    include the uncertainty from the noise of the reference band, which is the same for all
    energies. For the error on the lag between two bands only, use
    :meth:`stingray.AveragedCrossspectrum.time_lag`.

    Parameters
    ----------
    events : :class:`stingray.events.EventList` object, or list of :class:`stingray.Lightcurve`
        event list, or one light curve per energy band (see :class:`VarEnergySpectrum`)

    freq_interval : ``[f0, f1]``, list of float
        the frequency range over which calculating the variability quantity

    energy_spec : list or tuple ``(emin, emax, N, type)``
        if a ``list`` is specified, this is interpreted as a list of bin edges;
        if a ``tuple`` is provided, this will encode the minimum and maximum
        energies, the number of intervals, and ``lin`` or ``log``.

    Other Parameters
    ----------------
    ref_band : ``[emin, emax]`` or ``[[emin0, emax0], [emin1, emax1], ...]``; default ``None``
        minimum and maximum energy of the reference band, that can be split in more
        intervals. If ``None``, the full band is used. It can contain the energy bands,
        or parts of them: the noise of the photons in common is subtracted.

    use_pi : bool, default ``False``
        Use channel instead of energy

    events2 : :class:`stingray.events.EventList` object, or (list of) :class:`stingray.Lightcurve`
        event list or light curves for the second channel, if not the same. Useful if the
        reference band has to be taken from another detector.

    Attributes
    ----------
    events1 : array-like
        list of events used to produce the spectrum

    events2 : array-like
        if the spectrum requires it, second list of events

    freq_interval : array-like
        interval of frequencies used to calculate the spectrum

    energy_intervals : ``[[e00, e01], [e10, e11], ...]``
        energy intervals used for the spectrum

    spectrum : array-like
        the lag values, corresponding to each energy interval

    spectrum_error : array-like
        the errorbars corresponding to spectrum

    mean_freq : array-like
        the mean frequency of the signal in each energy interval, used to convert the phase lags
        to time lags
    """

    # events, freq_interval, energy_spec, ref_band = None
    def __init__(
        self,
        events=None,
        freq_interval=None,
        energy_spec=None,
        ref_band=None,
        bin_time=1,
        use_pi=False,
        segment_size=None,
        events2=None,
    ):
        VarEnergySpectrum.__init__(
            self,
            events,
            freq_interval,
            energy_spec=energy_spec,
            bin_time=bin_time,
            use_pi=use_pi,
            ref_band=ref_band,
            segment_size=segment_size,
            events2=events2,
        )

    def _create_empty_spectrum(self):
        super()._create_empty_spectrum()
        self.mean_freq = np.full_like(self.spectrum, np.nan)

    def _spectrum_function(self):
        # Extract the photon arrival times from the reference band
        ref_band = self._get_band_data(self.events2, self.ref_band)

        # Calculate the PDS in the reference band. Needed to calculate errors.
        results = self._average_reference_pds(ref_band, norm="none")

        # Nph per interval, only from the data in the intervals that are analyzed
        ref_power_noise = poisson_level(
            norm="none", n_ph=self._get_noise_rate(ref_band) * self.segment_size
        )
        freq = results["freq"]
        ref_power = results["power"]
        m_ave = results.meta["m"]

        # Get the frequency bins to be averaged in the final results.
        good = self._get_good_frequency_bins(freq)
        mean_ref_power = np.mean(ref_power[good])
        n_ave_bin = np.count_nonzero(good)

        m_tot = n_ave_bin * m_ave

        f = (self.freq_interval[0] + self.freq_interval[1]) / 2
        for i, eint in enumerate(show_progress(self.energy_intervals)):
            # Extract the photon arrival times from the subject band
            sub_band = self._get_band_data(self.events1, eint)

            results_cross = self._average_cs(sub_band, ref_band, norm="none")

            results_ps = self._average_pds(sub_band, norm="none")

            if results_cross is None or results_ps is None:
                continue

            # Nph per interval, only from the data in the intervals that are analyzed
            sub_power_noise = poisson_level(
                norm="none", n_ph=self._get_noise_rate(sub_band) * self.segment_size
            )

            cross = results_cross["power"]
            sub_power = results_ps["power"]

            # Do the subject and the reference band share photons? If so, subtract their noise
            # (equation 6 from Ingram 2019).
            shared_rate = self._get_shared_count_rate(eint)
            if shared_rate > 0:
                cross = cross - poisson_level(norm="none", n_ph=shared_rate * self.segment_size)

            Cmean = np.mean(cross[good])

            mean_sub_power = np.mean(sub_power[good])

            phi_e, _ = _errors_between_energy_bands(
                Cmean,
                mean_sub_power,
                mean_ref_power,
                m_tot,
                sub_power_noise,
                ref_power_noise,
            )

            # The frequency of these lags is measured from the *weighted* mean of the frequencies
            # in the cross spectrum. The weight is the component of the CS along its mean, where
            # the noise averages to zero (it does not in the absolute value).
            weights = np.real(cross[good] * np.conj(Cmean)) / np.abs(Cmean)
            fmean = np.sum(freq[good] * weights) / np.sum(weights)
            # If the signal is very weak, the noise can bring the mean out of the interval
            fmin, fmax = self.freq_interval
            fmean = np.clip(fmean, max(fmin, freq[0]), min(fmax, freq[-1]))
            lag = np.angle(Cmean) / (2 * np.pi * fmean)

            lag_e = phi_e / (2 * np.pi * fmean)
            self.spectrum[i] = lag
            self.spectrum_error[i] = lag_e
            self.mean_freq[i] = fmean


LagEnergySpectrum = LagSpectrum


class ComplexCovarianceSpectrum(VarEnergySpectrum):
    """Calculate the complex covariance spectrum.

    For each energy interval, calculate the covariance between two bands.
    If ``events2`` is specified, the reference band is chosen from this second
    event list, while the energy bands from ``events``.

    Mastroserio et al. 2018, MNRAS, 475, 4027

    We assume absolute r.m.s. normalization. To get the fractional r.m.s.
    we just divide by the mean count rate.

    The error bars describe the scatter between energy bands, as needed to compare different
    energies or to fit a model to them (Ingram 2019, MNRAS, 489, 3927). They do not include the
    uncertainty on the overall normalization, which is the same for all energies.

    Parameters
    ----------
    events : :class:`stingray.events.EventList` object, or list of :class:`stingray.Lightcurve`
        event list, or one light curve per energy band (see :class:`VarEnergySpectrum`)

    freq_interval : ``[f0, f1]``, list of float
        the frequency range over which calculating the variability quantity

    energy_spec : list or tuple ``(emin, emax, N, type)``
        if a ``list`` is specified, this is interpreted as a list of bin edges;
        if a ``tuple`` is provided, this will encode the minimum and maximum
        energies, the number of intervals, and ``lin`` or ``log``.

    Other Parameters
    ----------------
    ref_band : ``[emin, emax]`` or ``[[emin0, emax0], [emin1, emax1], ...]``; default ``None``
        minimum and maximum energy of the reference band, that can be split in more
        intervals. If ``None``, the full band is used. It can contain the energy bands,
        or parts of them: the noise of the photons in common is subtracted.

    use_pi : bool, default ``False``
        Use channel instead of energy

    events2 : :class:`stingray.events.EventList` object, or (list of) :class:`stingray.Lightcurve`
        event list or light curves for the second channel, if not the same. Useful if the
        reference band has to be taken from another detector.

    norm : str, one of ["abs", "frac"]
        The normalization of the covariance, whether absolute or fractional.

    Attributes
    ----------
    events1 : array-like
        list of events used to produce the spectrum

    events2 : array-like
        if the spectrum requires it, second list of events

    freq_interval : array-like
        interval of frequencies used to calculate the spectrum

    energy_intervals : ``[[e00, e01], [e10, e11], ...]``
        energy intervals used for the spectrum

    spectrum : array-like
        the spectral values, corresponding to each energy interval

    spectrum_error : array-like
        the errorbars corresponding to spectrum. The real and imaginary parts are the
        errors on the real and imaginary parts of the spectrum
    """

    def __init__(
        self,
        events=None,
        energy_spec=None,
        ref_band=None,
        freq_interval=[0, 1],
        bin_time=1,
        use_pi=False,
        segment_size=None,
        events2=None,
        norm="frac",
        return_complex=True,
        min_phot_per_segment=10,
    ):
        self.norm = norm
        VarEnergySpectrum.__init__(
            self,
            events,
            freq_interval=freq_interval,
            energy_spec=energy_spec,
            bin_time=bin_time,
            use_pi=use_pi,
            ref_band=ref_band,
            segment_size=segment_size,
            events2=events2,
            return_complex=return_complex,
            min_phot_per_segment=min_phot_per_segment,
        )

    def _spectrum_function(self):
        # Extract events from the reference band and calculate the PDS and
        # the Poisson noise level.
        ref_band = self._get_band_data(self.events2, self.ref_band)
        countrate_ref = self._get_noise_rate(ref_band)
        ref_power_noise = poisson_level(norm="abs", meanrate=countrate_ref)

        results = self._average_reference_pds(ref_band, norm="abs")
        freq = results["freq"]
        ref_power = results["power"]
        m_ave = results.meta["m"]

        # Select the frequency range to be averaged for the measurement.
        good = (freq >= self.freq_interval[0]) & (freq < self.freq_interval[1])
        n_ave_bin = np.count_nonzero(good)
        mean_ref_power = np.mean(ref_power[good])

        m_tot = m_ave * n_ave_bin
        # Frequency resolution
        delta_nu = n_ave_bin * self.delta_nu

        for i, eint in enumerate(show_progress(self.energy_intervals)):
            # Extract events from the subject band
            sub_band = self._get_band_data(self.events1, eint)
            countrate_sub = self._get_noise_rate(sub_band)
            phot_per_segment = countrate_sub * self.segment_size
            if not self.check_phot_per_segment(phot_per_segment, eint):
                continue

            sub_power_noise = poisson_level(norm="abs", meanrate=countrate_sub)

            results_cross = self._average_cs(sub_band, ref_band, norm="abs")

            results_ps = self._average_pds(sub_band, norm="abs")

            if results_cross is None or results_ps is None:
                continue

            cross = results_cross["power"]
            sub_power = results_ps["power"]
            mean = results_ps.meta["mean"]

            # Do the subject and the reference band share photons? If so, subtract their noise
            # (equation 6 from Ingram 2019).
            shared_rate = self._get_shared_count_rate(eint)
            Cmean = np.mean(cross[good])
            if shared_rate > 0:
                Cmean -= poisson_level(norm="abs", meanrate=shared_rate)

            Cmean_real = np.abs(Cmean)

            mean_sub_power = np.mean(sub_power[good])

            _, Ce = _errors_between_energy_bands(
                Cmean,
                mean_sub_power,
                mean_ref_power,
                m_tot,
                sub_power_noise,
                ref_power_noise,
            )
            if not self.return_complex:
                Cmean = Cmean_real

            # Convert the cross spectrum to a covariance.
            cov, cov_e = cross_to_covariance(
                np.asanyarray([Cmean, Ce]), mean_ref_power, ref_power_noise, delta_nu
            )

            if self.return_complex:
                # The error is the same on the real and on the imaginary part
                cov_e = cov_e * (1 + 1j)

            meanrate = mean / self.bin_time

            if self.norm == "frac":
                cov, cov_e = cov / meanrate, cov_e / meanrate

            self.spectrum[i] = cov
            self.spectrum_error[i] = cov_e


class CovarianceSpectrum(ComplexCovarianceSpectrum):
    """Calculate the covariance spectrum.

    This is just the absolute value of the complex covariance
    spectrum. Refer to that documentation for details.

    For the original formulation of the covariance spectrum,
    see:
    Wilkinson & Uttley 2009, MNRAS, 397, 666

    Parameters
    ----------
    events : :class:`stingray.events.EventList` object, or list of :class:`stingray.Lightcurve`
        event list, or one light curve per energy band (see :class:`VarEnergySpectrum`)

    freq_interval : ``[f0, f1]``, list of float
        the frequency range over which calculating the variability quantity

    energy_spec : list or tuple ``(emin, emax, N, type)``
        if a ``list`` is specified, this is interpreted as a list of bin edges;
        if a ``tuple`` is provided, this will encode the minimum and maximum
        energies, the number of intervals, and ``lin`` or ``log``.

    Other Parameters
    ----------------
    ref_band : ``[emin, emax]`` or ``[[emin0, emax0], [emin1, emax1], ...]``; default ``None``
        minimum and maximum energy of the reference band, that can be split in more
        intervals. If ``None``, the full band is used. It can contain the energy bands,
        or parts of them: the noise of the photons in common is subtracted.

    use_pi : bool, default ``False``
        Use channel instead of energy

    events2 : :class:`stingray.events.EventList` object, or (list of) :class:`stingray.Lightcurve`
        event list or light curves for the second channel, if not the same. Useful if the
        reference band has to be taken from another detector.

    norm : str, one of ["abs", "frac"]
        The normalization of the covariance, whether absolute or fractional.

    Attributes
    ----------
    events1 : array-like
        list of events used to produce the spectrum

    events2 : array-like
        if the spectrum requires it, second list of events

    freq_interval : array-like
        interval of frequencies used to calculate the spectrum

    energy_intervals : ``[[e00, e01], [e10, e11], ...]``
        energy intervals used for the spectrum

    spectrum : array-like
        the spectral values, corresponding to each energy interval

    spectrum_error : array-like
        the errorbars corresponding to spectrum
    """

    def __init__(
        self,
        events=None,
        energy_spec=None,
        ref_band=None,
        freq_interval=[0, 1],
        bin_time=1,
        use_pi=False,
        segment_size=None,
        events2=None,
        norm="abs",
    ):
        ComplexCovarianceSpectrum.__init__(
            self,
            events,
            freq_interval=freq_interval,
            energy_spec=energy_spec,
            bin_time=bin_time,
            use_pi=use_pi,
            norm=norm,
            ref_band=ref_band,
            return_complex=False,
            segment_size=segment_size,
            events2=events2,
        )
