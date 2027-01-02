"""
Definition of :class::class:`Lightcurve`.

:class::class:`Lightcurve` is used to create light curves out of photon counting data
or to save existing light curves in a class that's easy to use.
"""

import copy
import os
import logging
import warnings
from collections.abc import Iterable

import numpy as np
from astropy.time import TimeDelta, Time
from astropy import units as u

from stingray.base import StingrayTimeseries, reduce_precision_if_extended
import stingray.utils as utils
from stingray.exceptions import StingrayError
from stingray.gti import (
    _check_gtis_without_data,
    _gti_from_bins,
    check_gtis,
    create_gti_mask,
    cross_two_gtis,
    join_gtis,
)
from stingray.utils import (
    baseline_als,
    poisson_symmetrical_errors,
    simon,
    is_sorted,
    check_isallfinite,
)
from stingray.io import lcurve_from_fits
from stingray import bexvar
from stingray.base import interpret_times
from stingray.loggingconfig import setup_logger

__all__ = ["Lightcurve"]

valid_statistics = ["poisson", "gauss", "none"]


def _errors_to_combine(lightcurves, keep_poisson):
    """Errors of light curves that are being combined, and statistics of the result.

    Parameters
    ----------
    lightcurves : list of :class:`Lightcurve` objects
        The light curves to combine
    keep_poisson : bool
        Whether the combination of Poisson light curves is still Poisson

    Returns
    -------
    err_dist : str
        The statistics of the combined light curve
    errors : list of numpy.ndarray
        The error bars of each light curve. They are all zero if ``err_dist`` is not
        the same in all light curves, and the errors of some of them are unknown.
    """
    err_dists = {lc.err_dist.lower() for lc in lightcurves}
    if not err_dists.issubset(valid_statistics):
        raise StingrayError(
            "Statistics not recognized. Please use one of these: {}".format(valid_statistics)
        )

    if len(err_dists) == 1 and (err_dists != {"poisson"} or keep_poisson):
        return err_dists.pop(), [lc.counts_err for lc in lightcurves]

    variances = [lc._variance_per_bin() for lc in lightcurves]
    if any(variance is None for variance in variances):
        simon(
            "Lightcurves have different statistics, and one has no error bars! "
            "We are setting the errors to zero to avoid complications."
        )
        return "none", [np.zeros(np.shape(lc.counts)) for lc in lightcurves]

    return "gauss", [np.sqrt(variance) for variance in variances]


logger = setup_logger()


class Lightcurve(StingrayTimeseries):
    """
    Make a light curve object from an array of time stamps and an
    array of counts.

    Parameters
    ----------
    time: Iterable, :class:`~astropy.time.Time`, or :class:`~astropy.units.Quantity` object
        A list or array of time stamps for a light curve. Must be a type that
        can be cast to ``np.array`` or ``list`` of floats, or that
        has a ``value`` attribute that does (e.g., a
        :class:`~astropy.units.Quantity` or :class:`~astropy.time.Time` object).

    counts: iterable, optional, default ``None``
        A list or array of the counts in each bin corresponding to the
        bins defined in `time` (note: use ``input_counts=False`` to
        input the count range, i.e. counts/second, otherwise use
        counts/bin).

    err: iterable, optional, default ``None``
        A list or array of the uncertainties in each bin corresponding to
        the bins defined in ``time`` (note: use ``input_counts=False`` to
        input the count range, i.e. counts/second, otherwise, use
        counts/bin). If ``None`` and ``err_dist`` is ``"poisson"``, we calculate
        the error from the average of the lower and upper 1-sigma confidence
        intervals for the Poissonian distribution with mean equal to ``counts``.
        If ``None`` and ``err_dist`` is not ``"poisson"``, the error bars are zero.

    input_counts: bool, optional, default True
        If True, the code assumes that the input data in ``counts``
        is in units of counts/bin. If False, it assumes the data
        in ``counts`` is in counts/second.

    gti: 2-d float array, default ``None``
        ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]``
        Good Time Intervals. They are *not* applied to the data by default.
        They will be used by other methods to have an indication of the
        "safe" time intervals to use during analysis.

    err_dist: str, optional, default ``None``
        Statistical distribution used to calculate the
        uncertainties and other statistical values appropriately. If ``"poisson"``,
        the noise level of the spectra is calculated from the counts. If ``"gauss"``,
        or if ``"none"`` and there are error bars, it is calculated from the error bars. If
        ``"none"`` and there are no error bars, the noise is assumed to be Poisson, with a
        warning. See :doc:`/error_bars`.
        Default is ``"poisson"`` if ``input_counts`` is True, and ``"none"`` otherwise.

    bg_counts: iterable,``numpy.array`` or ``list`` of floats, optional, default ``None``
        A list or array of background counts detected in the background extraction region
        in each bin corresponding to the bins defined in `time`.

    bg_ratio: iterable, ``numpy.array`` or ``list`` of floats, optional, default ``None``
        A list or array of source region area to background region area ratio in each bin. These are
        factors by which the ``bg_counts`` should be scaled to estimate background counts within the
        source aperture.

    frac_exp: iterable, ``numpy.array`` or ``list`` of floats, optional, default ``None``
        A list or array of fractional exposers in each bin.

    mjdref: float
        MJD reference (useful in most high-energy mission data)

    dt: float or array of floats. Default median(diff(time))
        Time resolution of the light curve. Can be an array of the same dimension
        as ``time`` specifying the width of each bin.

    skip_checks: bool
        If True, the user specifies that the data are already sorted and contain no
        infinite or nan points. Use at your own risk

    low_memory: bool
        If True, all the lazily evaluated attributes (e.g., countrate and
        countrate_err if input_counts is True) will _not_ be stored in memory,
        but calculated every time they are requested.

    mission : str
        Mission that recorded the data (e.g., NICER)

    instr : str
        Instrument onboard the mission

    header : str
        The full header of the original FITS file, if relevant

    **other_kw :
        Used internally. Any other keyword arguments will be ignored

    Attributes
    ----------
    time: numpy.ndarray
        The array of midpoints of time bins.

    bin_lo: numpy.ndarray
        The array of lower time stamps of time bins.

    bin_hi: numpy.ndarray
        The array of higher time stamps of time bins.

    counts: numpy.ndarray
        The counts per bin corresponding to the bins in ``time``.

    counts_err: numpy.ndarray
        The uncertainties corresponding to ``counts``

    bg_counts: numpy.ndarray
        The background counts corresponding to the bins in `time`.

    bg_ratio: numpy.ndarray
        The ratio of source region area to background region area corresponding to each bin.

    frac_exp: numpy.ndarray
        The fractional exposers in each bin.

    countrate: numpy.ndarray
        The counts per second in each of the bins defined in ``time``.

    countrate_err: numpy.ndarray
        The uncertainties corresponding to ``countrate``

    meanrate: float
        The mean count rate of the light curve.

    meancounts: float
        The mean counts of the light curve.

    n: int
        The number of data points in the light curve.

    dt: float or array of floats
        The time resolution of the light curve.

    mjdref: float
        MJD reference date (``tstart`` / 86400 gives the date in MJD at the
        start of the observation)

    tseg: float
        The time between the start of the first bin and the end of the last bin, including any
        gaps. Calculated from ``time`` and ``dt``, read-only. For the good time, use ``exposure``.

    tstart: float
        The start time of the first bin, regardless of the GTIs. Calculated from ``time`` and
        ``dt``, read-only.

    gti: 2-d float array
        ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]``
        Good Time Intervals. They indicate the "safe" time intervals
        to be used during the analysis of the light curve.

    err_dist: string
        Statistics of the Lightcurve, it is used to calculate the
        uncertainties and other statistical values appropriately.
        It propagates to Spectrum classes.

    mission : str
        Mission that recorded the data (e.g., NICER)

    instr : str
        Instrument onboard the mission

    detector_id : iterable
        The detector that recoded each photon, if relevant (e.g., XMM, Chandra)

    header : str
        The full header of the original FITS file, if relevant

    """

    main_array_attr = "time"

    def __init__(
        self,
        time=None,
        counts=None,
        err=None,
        input_counts=True,
        gti=None,
        err_dist=None,
        bg_counts=None,
        bg_ratio=None,
        frac_exp=None,
        mjdref=0,
        dt=None,
        skip_checks=False,
        low_memory=False,
        mission=None,
        instr=None,
        header=None,
        **other_kw,
    ):
        self._time = None
        self._mask = None
        self._counts = None
        self._counts_err = None
        self._countrate = None
        self._countrate_err = None
        self._meanrate = None
        self._meancounts = None
        self._bin_lo = None
        self._bin_hi = None
        self._n = None
        StingrayTimeseries.__init__(self)

        if other_kw != {}:
            warnings.warn(f"Unrecognized keywords: {list(other_kw.keys())}")

        self.mission = mission
        self.instr = instr
        self.header = header
        self.dt = dt

        self.input_counts = input_counts
        self.low_memory = low_memory

        self.mjdref = mjdref

        if time is None or len(time) == 0:
            return

        if counts is None or np.size(time) != np.size(counts):
            raise StingrayError(
                "Empty or invalid counts array. Time and counts array should have the same length."
                "If you are providing event data, please use Lightcurve.make_lightcurve()"
            )

        time, mjdref = interpret_times(time, mjdref=mjdref)
        self.mjdref = mjdref

        time = np.asanyarray(time)
        counts = np.asanyarray(counts)

        if err is not None:
            err = np.asanyarray(err)

        if not skip_checks:
            time, counts, err = self.initial_optional_checks(time, counts, err, gti=gti)

        if err_dist is None and input_counts:
            err_dist = "poisson"
        elif err_dist is None:
            err_dist = "none"

        if err_dist.lower() not in valid_statistics:
            # err_dist set can be increased with other statistics
            raise StingrayError(
                "Statistic not recognized.Please select one of these: ",
                "{}".format(valid_statistics),
            )
        elif err_dist.lower() == "gauss" and err is None:
            simon(
                "The light curve has err_dist='gauss' and no error bars: assuming that the data "
                "have no noise. Please set the error bars with the err parameter (all zeros, if "
                "there is really no noise)."
            )

        self._time = time

        if dt is None and time.size > 1:
            logger.info(
                "Computing the bin time ``dt``. This can take "
                "time. If you know the bin time, please specify it"
                " at light curve creation"
            )
            dt = np.median(np.diff(self._time))
        elif dt is None and time.size == 1:
            warnings.warn(
                "Only one time bin and no dt specified. Setting dt=1. "
                "Please specify dt if you want to use a different value"
            )
            dt = 1.0

        self.dt = dt

        if isinstance(dt, Iterable):
            warnings.warn(
                "Some functionalities of Stingray Lightcurve will not work when `dt` is Iterable"
            )

        self.err_dist = err_dist

        self._gti = None
        if gti is not None:
            self._gti = np.asanyarray(gti)

        if os.name == "nt":
            warnings.warn(
                "On Windows, the size of an integer is 32 bits. "
                "To avoid integer overflow, I'm converting the input array to float"
            )
            counts = counts.astype(float)

        if input_counts:
            self._counts = np.asanyarray(counts)
            self._counts_err = err
        else:
            self._countrate = np.asanyarray(counts)
            self._countrate_err = err

        if bg_counts is not None:
            self.bg_counts = np.asanyarray(bg_counts)
        else:
            self.bg_counts = None
        if bg_ratio is not None:
            self.bg_ratio = np.asanyarray(bg_ratio)
        else:
            self.bg_ratio = None
        if frac_exp is not None:
            self.frac_exp = np.asanyarray(frac_exp)
        else:
            self.frac_exp = None

        if not skip_checks:
            self.check_lightcurve()

    @property
    def time(self):
        return self._time

    @time.setter
    def time(self, value):
        value = self._validate_and_format(value, "time", "time")
        if value is None:
            for attr in self.internal_array_attrs():
                setattr(self, attr, None)
        self._time = value
        self._bin_lo = None
        self._bin_hi = None

    def dict(self):
        """Return a dictionary representation of the object, including ``tstart`` and ``tseg``."""
        results = super().dict()
        if self.tstart is not None:
            results.update(tstart=self.tstart, tseg=self.tseg)
        return results

    def _first_and_last_bin(self):
        """Centers and widths of the first and the last bin, also if times are in reverse order."""
        dt_first, dt_last = (self.dt[0], self.dt[-1]) if np.ndim(self.dt) else (self.dt, self.dt)
        first, last = (self._time[0], dt_first), (self._time[-1], dt_last)
        return (first, last) if first[0] <= last[0] else (last, first)

    @property
    def tstart(self):
        """Start time of the first bin of the light curve."""
        if self._time is None or np.size(self._time) == 0:
            return None
        (time, dt), _ = self._first_and_last_bin()
        return time - 0.5 * dt

    @property
    def tseg(self):
        """Time between the start of the first bin and the end of the last bin."""
        if self._time is None or np.size(self._time) == 0:
            return None
        (time_first, dt_first), (time_last, dt_last) = self._first_and_last_bin()
        return time_last - time_first + 0.5 * (dt_first + dt_last)

    @StingrayTimeseries.gti.setter
    def gti(self, value):
        StingrayTimeseries.gti.fset(self, value)
        if value is None:
            # The base setter returns before clearing the mask on reset.
            self._mask = None
        self._meancounts = None
        self._meanrate = None

    @property
    def meanrate(self):
        if self._meanrate is None:
            self._meanrate = np.mean(self.countrate[self.mask])
        return self._meanrate

    @property
    def meancounts(self):
        if self._meancounts is None:
            self._meancounts = np.mean(self.counts[self.mask])
        return self._meancounts

    @property
    def counts(self):
        counts = self._counts
        if self._counts is None and self._countrate is not None:
            counts = self._countrate * self.dt
            # If not in low-memory regime, cache the values
            if not self.low_memory or self.input_counts:
                self._counts = counts

        return counts

    @counts.setter
    def counts(self, value):
        value = self._validate_and_format(value, "counts", "time")
        self._counts = value
        self._countrate = None
        self._meancounts = None
        self._meanrate = None
        self.input_counts = True

    @property
    def counts_err(self):
        counts_err = self._counts_err
        if counts_err is None and self._countrate_err is not None:
            counts_err = self._countrate_err * self.dt
        elif counts_err is None:
            if self.err_dist.lower() == "poisson":
                counts_err = poisson_symmetrical_errors(self.counts)
            else:
                counts_err = np.zeros_like(self.counts)

        # If not in low-memory regime, cache the values ONLY if they have
        # been changed!
        if self._counts_err is not counts_err:
            if not self.low_memory or self.input_counts:
                self._counts_err = counts_err

        return counts_err

    @counts_err.setter
    def counts_err(self, value):
        value = self._validate_and_format(value, "counts_err", "counts")

        self._counts_err = value
        self._countrate_err = None

    def _gaussian_counts_err(self, silent=False):
        """Error bars to be used for the noise level, or None if the noise is Poisson.

        Error bars are used if ``err_dist`` is ``"gauss"``, or if it is ``"none"`` and
        they are not all zero. Otherwise, the noise is assumed to be Poisson. If
        ``err_dist`` is ``"none"``, this gives a warning, unless ``silent`` is True.
        """
        err_dist = self.err_dist.lower()
        if err_dist == "gauss" or (err_dist == "none" and np.any(self.counts_err)):
            return self.counts_err
        if err_dist == "none" and not silent:
            simon(
                "The light curve has err_dist='none' and no error bars: assuming Poisson noise. "
                "If this is correct, please use err_dist='poisson'. Otherwise, please use "
                "err_dist='gauss' and set the error bars."
            )
        return None

    @property
    def countrate(self):
        countrate = self._countrate
        if countrate is None and self._counts is not None:
            countrate = self._counts / self.dt
            # If not in low-memory regime, cache the values
            if not self.low_memory or not self.input_counts:
                self._countrate = countrate

        return countrate

    @countrate.setter
    def countrate(self, value):
        value = self._validate_and_format(value, "countrate", "time")

        self._countrate = value
        self._counts = None
        self._meancounts = None
        self._meanrate = None
        self.input_counts = False

    @property
    def countrate_err(self):
        countrate_err = self._countrate_err
        if countrate_err is None and self._counts_err is not None:
            countrate_err = self._counts_err / self.dt
        elif countrate_err is None:
            if self.err_dist.lower() == "poisson":
                countrate_err = poisson_symmetrical_errors(self.counts) / self.dt
            else:
                countrate_err = np.zeros_like(self.counts)
        # If not in low-memory regime, cache the values ONLY if they have
        # been changed!
        if countrate_err is not self._countrate_err:
            if not self.low_memory or not self.input_counts:
                self._countrate_err = countrate_err

        return countrate_err

    @countrate_err.setter
    def countrate_err(self, value):
        value = self._validate_and_format(value, "countrate_err", "countrate")

        self._countrate_err = value
        self._counts_err = None

    @property
    def bin_lo(self):
        if self._bin_lo is None:
            self._bin_lo = self.time - 0.5 * self.dt
        return self._bin_lo

    @property
    def bin_hi(self):
        if self._bin_hi is None:
            self._bin_hi = self.time + 0.5 * self.dt
        return self._bin_hi

    def initial_optional_checks(self, time, counts, err, gti=None):
        logger.info(
            "Checking if light curve is well behaved. This "
            "can take time, so if you are sure it is already "
            "sorted, specify skip_checks=True at light curve "
            "creation."
        )

        mask = None
        if gti is not None:
            mask = create_gti_mask(time, gti, dt=0)
        # Check if there are non-finite values in the light curve
        # This will result in a warning if GTIs are defined and non-finite points
        # are outside the GTIs, otherwise an error.
        # To do this, we use this ``nonfinite_flag`` variable and a ``nonfinite`` list.
        # This list will contain all arrays with non-finite points inside GTIs.
        # If the nonfinite_flag is True but the nonfinite list is empty, then there are no non-finite
        # points in the GTIs.
        nonfinite_flag = False
        nonfinite = []

        for arr, name in zip([time, counts, err], ["time", "counts", "err"]):
            if arr is None:
                continue
            if not check_isallfinite(arr):
                nonfinite_flag = True
                if mask is None or (not check_isallfinite(arr[mask])):
                    nonfinite.append(name)

        if len(nonfinite) > 0:
            label = ", ".join(nonfinite)
            raise ValueError(f"Nonfinite values inside GTIs in {label}")

        if nonfinite_flag:
            warnings.warn("There are non-finite points in the data, but they are outside GTIs. ")

        logger.info("Checking if light curve is sorted.")
        unsorted = not is_sorted(time)

        if unsorted:
            logger.warning("The light curve is unsorted.")
        return time, counts, err

    def check_lightcurve(self):
        """Make various checks on the lightcurve.

        It can be slow, use it if you are not sure about your
        input data.
        """
        # Issue a warning if the input time iterable isn't regularly spaced,
        # i.e. the bin sizes aren't equal throughout.

        check_gtis(self.gti)

        idxs = np.searchsorted(self.time, self.gti)
        uneven = isinstance(self.dt, Iterable)

        if not uneven:
            for idx in range(idxs.shape[0]):
                istart, istop = idxs[idx, 0], min(idxs[idx, 1], self.time.size - 1)

                local_diff = np.diff(self.time[istart:istop])
                if np.any(~np.isclose(local_diff, self.dt)):
                    uneven = True

                    break
        if uneven:
            simon(
                "Bin sizes in input time array aren't equal throughout! "
                "This could cause problems with Fourier transforms. "
                "Please make the input time evenly sampled."
                "Only use with LombScargleCrossspectrum, LombScarglePowerspectrum and QPO using GPResult"
            )

    def _variance_per_bin(self):
        """Variance of the noise in each bin, or None if it is unknown.

        For Poisson light curves, this is the number of counts. The symmetrical Poisson
        error bars are not used, because their squares have a different mean.
        """
        if self.err_dist.lower() == "poisson":
            return np.abs(self.counts)
        err = self._gaussian_counts_err(silent=True)
        return None if err is None else err**2

    def _has_default_poisson_errors(self):
        """Whether the error bars are calculated from the counts, and not given by the user."""
        if self.err_dist.lower() != "poisson" or not np.all(self.counts >= 0):
            return False
        # The default errors are always larger than this. Checking it first avoids creating
        # a large lookup table when the user gives the errors of very bright light curves.
        if np.any(self.counts_err <= np.sqrt(np.floor(self.counts))):
            return False
        return np.allclose(self.counts_err, poisson_symmetrical_errors(self.counts))

    def _operation_with_other_obj(
        self,
        other,
        operation,
        operated_attrs=None,
        error_attrs=None,
        error_operation=None,
        inplace=False,
    ):
        """
        Helper method to codify an operation of one light curve with another (e.g., add, subtract, ...).
        Takes into account the GTIs correctly, and returns a new :class:`Lightcurve` object.

        Parameters
        ----------
        other : :class:`Lightcurve` object
            A second light curve object

        operation : function
            An operation between the :class:`Lightcurve` object calling this method, and ``other``,
            operating on the ``counts`` attribute in each :class:`Lightcurve` object

        Other parameters
        ----------------
        operated_attrs, error_attrs, error_operation : None
            Not supported: only the counts are operated on, and their errors depend on
            ``err_dist``.

        inplace : bool
            If True, overwrite the data of the current light curve, keeping information such as
            the mission and the instrument. Otherwise, return a new one.

        Returns
        -------
        lc_new : Lightcurve object
            The new light curve calculated in ``operation``
        """
        # ``add`` and ``sub`` pass ``sqsum`` by default
        if not (operated_attrs is error_attrs is None and error_operation in (None, utils.sqsum)):
            raise ValueError(
                "operated_attrs, error_attrs and error_operation are not supported by Lightcurve."
            )

        if self.mjdref != other.mjdref:
            warnings.warn("MJDref is different in the two light curves")
            other = other.change_mjdref(self.mjdref)

        common_gti = cross_two_gtis(self.gti, other.gti)
        if not np.array_equal(self.gti, common_gti):
            warnings.warn(
                "The good time intervals in the two time series are different. Data outside the "
                "common GTIs will be discarded."
            )
        mask_self = create_gti_mask(self.time, common_gti, dt=self.dt)
        mask_other = create_gti_mask(other.time, common_gti, dt=other.dt)

        # ValueError is raised by Numpy while asserting np.equal over arrays
        # with different dimensions.
        try:
            diff = np.abs((self.time[mask_self] - other.time[mask_other]))
            assert np.all(diff < self.dt / 100)
        except (ValueError, AssertionError):
            raise ValueError(
                "GTI-filtered time arrays of both light curves must be of same dimension and equal."
            )

        new_time = self.time[mask_self]
        new_counts = operation(self.counts[mask_self], other.counts[mask_other])

        # Only the sum of Poisson light curves is still Poisson
        err_dist, (err_self, err_other) = _errors_to_combine(
            [self, other], keep_poisson=operation is np.add
        )
        # Adding the squares of symmetrical Poisson errors overestimates the error bars.
        if (
            operation is np.add
            and err_dist == "poisson"
            and self._has_default_poisson_errors()
            and other._has_default_poisson_errors()
        ):
            new_counts_err = None
        else:
            new_counts_err = utils.sqsum(err_self[mask_self], err_other[mask_other])

        lc_new = Lightcurve(
            new_time,
            new_counts,
            err=new_counts_err,
            gti=common_gti,
            mjdref=self.mjdref,
            skip_checks=True,
            dt=self.dt,
            err_dist=err_dist,
        )

        if not inplace:
            return lc_new

        # Arrays that are not operated on (e.g. the background) are discarded, as in ``lc_new``
        for attr in self.array_attrs():
            setattr(self, attr, None)
        # The new arrays might have a different length
        self.time = None
        for attr in ["time", "counts", "counts_err", "gti", "dt", "err_dist"]:
            setattr(self, attr, getattr(lc_new, attr))
        return self

    def __add__(self, other):
        """
        Add the counts of two light curves element by element, assuming the light curves
        have the same time array.

        This magic method adds two :class:`Lightcurve` objects having the same time
        array such that the corresponding counts arrays get summed up.

        GTIs are crossed, so that only common intervals are saved.

        Examples
        --------
        >>> time = [5, 10, 15]
        >>> count1 = [300, 100, 400]
        >>> count2 = [600, 1200, 800]
        >>> gti1 = [[0, 20]]
        >>> gti2 = [[0, 25]]
        >>> lc1 = Lightcurve(time, count1, gti=gti1, dt=5)
        >>> lc2 = Lightcurve(time, count2, gti=gti2, dt=5)
        >>> lc = lc1 + lc2
        >>> assert np.allclose(lc.counts, [ 900, 1300, 1200])
        """

        return self._operation_with_other_obj(other, np.add)

    def __sub__(self, other):
        """
        Subtract the counts/flux of one light curve from the counts/flux of another
        light curve element by element, assuming the ``time`` arrays of the light curves
        match exactly.

        This magic method takes two :class:`Lightcurve` objects having the same
        ``time`` array and subtracts the ``counts`` of one :class:`Lightcurve` with
        that of another, while also updating ``countrate``, ``counts_err`` and ``countrate_err``
        correctly.

        The difference of two Poisson light curves is not Poisson: its variance is the
        sum, not the difference, of the counts. Therefore, the result has
        ``err_dist="gauss"``, and error bars equal to the square root of the summed counts.

        GTIs are crossed, so that only common intervals are saved.

        Examples
        --------
        >>> time = [10, 20, 30]
        >>> count1 = [600, 1200, 800]
        >>> count2 = [300, 100, 400]
        >>> gti1 = [[0, 35]]
        >>> gti2 = [[0, 35]]
        >>> lc1 = Lightcurve(time, count1, gti=gti1, dt=10)
        >>> lc2 = Lightcurve(time, count2, gti=gti2, dt=10)
        >>> lc = lc1 - lc2
        >>> assert np.allclose(lc.counts, [ 300, 1100,  400])
        """

        return self._operation_with_other_obj(other, np.subtract)

    def __neg__(self):
        """
        Implement the behavior of negation of the light curve objects.

        The negation operator ``-`` is supposed to invert the sign of the count
        values of a light curve object.

        Examples
        --------
        >>> time = [1, 2, 3]
        >>> count1 = [100, 200, 300]
        >>> count2 = [200, 300, 400]
        >>> lc1 = Lightcurve(time, count1)
        >>> lc2 = Lightcurve(time, count2)
        >>> lc_new = -lc1 + lc2
        >>> assert np.allclose(lc_new.counts, [100, 100, 100])
        """
        err, err_dist = self.counts_err, self.err_dist
        if err_dist.lower() == "poisson":
            # Negative counts are not Poisson
            err, err_dist = np.sqrt(self._variance_per_bin()), "gauss"

        lc_new = Lightcurve(
            self.time,
            -1 * self.counts,
            err=err,
            gti=self.gti,
            mjdref=self.mjdref,
            skip_checks=True,
            dt=self.dt,
            err_dist=err_dist,
        )

        return lc_new

    def __getitem__(self, index):
        """
        Return the corresponding count value at the index or a new :class:`Lightcurve`
        object upon slicing.

        This method adds functionality to retrieve the count value at
        a particular index. This also can be used for slicing and generating
        a new :class:`Lightcurve` object. GTIs are recalculated based on the new light
        curve segment

        If the slice object is of kind ``start:stop:step``, GTIs are also sliced,
        and rewritten as ``zip(time - self.dt /2, time + self.dt / 2)``

        Parameters
        ----------
        index : int or slice instance
            Index value of the time array or a slice object.

        Examples
        --------
        >>> time = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        >>> count = [11, 22, 33, 44, 55, 66, 77, 88, 99]
        >>> lc = Lightcurve(time, count, dt=1)
        >>> assert np.isclose(lc[2], 33)
        >>> assert np.allclose(lc[:2].counts, [11, 22])
        """
        if isinstance(index, (int, np.integer)):
            return self.counts[index]
        elif isinstance(index, slice):
            start, stop, step = index.indices(len(self.counts))

            new_counts = self.counts[start:stop:step]
            new_time = self.time[start:stop:step]

            new_dt = self.dt[start:stop:step] if np.ndim(self.dt) > 0 else self.dt

            new_gti = None
            if len(new_time) > 0:
                new_gti = _gti_from_bins(new_time, new_dt)
                if step > 1:
                    new_gt1 = np.array(list(zip(new_time - new_dt / 2, new_time + new_dt / 2)))
                    new_gti = cross_two_gtis(new_gti, new_gt1)
                new_gti = cross_two_gtis(self.gti, new_gti)

            new_err = None
            # The default Poisson errors are only calculated when needed.
            if (
                self.err_dist.lower() != "poisson"
                or self._counts_err is not None
                or self._countrate_err is not None
            ):
                new_err = self.counts_err[start:stop:step]

            return Lightcurve(
                new_time,
                new_counts,
                err=new_err,
                mjdref=self.mjdref,
                gti=new_gti,
                dt=new_dt,
                skip_checks=True,
                err_dist=self.err_dist,
            )
        else:
            raise IndexError("The index must be either an integer or a slice object!")

    def baseline(self, lam, p, niter=10, offset_correction=False):
        """Calculate the baseline of the light curve, accounting for GTIs.

        Parameters
        ----------
        lam : float
            "smoothness" parameter. Larger values make the baseline stiffer
            Typically ``1e2 < lam < 1e9``
        p : float
            "asymmetry" parameter. Smaller values make the baseline more
            "horizontal". Typically ``0.001 < p < 0.1``, but not necessary.

        Other parameters
        ----------------
        offset_correction : bool, default False
            by default, this method does not align to the running mean of the
            light curve, but it goes below the light curve. Setting align to
            True, an additional step is done to shift the baseline so that it
            is shifted to the middle of the light curve noise distribution.


        Returns
        -------
        baseline : numpy.ndarray
            An array with the baseline of the light curve
        """
        baseline = np.zeros_like(self.time)
        no_data = np.zeros(len(self.gti), dtype=bool)
        for i, g in enumerate(self.gti):
            good = create_gti_mask(self.time, [g], dt=self.dt)
            if not np.any(good):
                no_data[i] = True
                continue
            _, baseline[good] = baseline_als(
                self.time[good],
                self.counts[good],
                lam,
                p,
                niter,
                offset_correction=offset_correction,
                return_baseline=True,
            )

        _check_gtis_without_data(self.gti, no_data)
        return baseline

    @staticmethod
    def make_lightcurve(toa, dt, tseg=None, tstart=None, gti=None, mjdref=0, use_hist=False):
        """
        Make a light curve out of photon arrival times, with a given time resolution ``dt``.
        Note that ``dt`` should be larger than the native time resolution of the instrument
        that has taken the data, and possibly a multiple!

        Parameters
        ----------
        toa: iterable
            list of photon arrival times

        dt: float
            time resolution of the light curve (the bin width)

        tseg: float, optional, default ``None``
            The total duration of the light curve.
            If this is ``None``, then the total duration of the light curve will
            be the interval between the arrival between either the first and the last
            gti boundary or, if gti is not set, the first and the last photon in ``toa``.

                **Note**: If ``tseg`` is not divisible by ``dt`` (i.e. if ``tseg``/``dt`` is
                not an integer number), then the last fractional bin will be
                dropped!

        tstart: float, optional, default ``None``
            The start time of the light curve.
            If this is ``None``, either the first gti boundary or, if not available,
            the arrival time of the first photon will be used
            as the start time of the light curve.

        gti: 2-d float array
            ``[[gti0_0, gti0_1], [gti1_0, gti1_1], ...]``
            Good Time Intervals

        use_hist : bool
            Use ``np.histogram`` instead of ``np.bincounts``. Might be advantageous
            for very short datasets.

        Returns
        -------
        lc: :class:`Lightcurve` object
            A :class:`Lightcurve` object with the binned light curve
        """
        toa, mjdref = interpret_times(toa, mjdref=mjdref)

        toa = np.sort(np.asanyarray(toa))
        # tstart is an optional parameter to set a starting time for
        # the light curve in case this does not coincide with the first photon
        if tstart is None:
            # if tstart is not set, assume light curve starts with first photon
            # or the first gti if is set
            tstart = toa[0]
            if gti is not None:
                tstart = np.min(gti)

        # compute the number of bins in the light curve
        # for cases where tseg/dt is not integer.
        # TODO: check that this is always consistent and that we
        # are not throwing away good events.
        if tseg is None:
            tseg = toa[-1] - tstart
            if gti is not None:
                tseg = np.max(gti) - tstart

        logger.info("make_lightcurve: tseg: " + str(tseg))

        timebin = int(tseg / dt)
        # If we are missing the next bin by just 1%, let's round up:
        if tseg / dt - timebin >= 0.99:
            timebin += 1

        logger.info("make_lightcurve: timebin:  " + str(timebin))

        tend = tstart + timebin * dt
        good = (tstart <= toa) & (toa < tend)
        if not use_hist:
            binned_toas = ((toa[good] - tstart) // dt).astype(np.int64)
            counts = np.bincount(binned_toas, minlength=timebin)
            time = tstart + np.arange(0.5, 0.5 + len(counts)) * dt
        else:
            histbins = np.arange(tstart, tend + dt, dt)
            counts, histbins = np.histogram(toa[good], bins=histbins)
            time = histbins[:-1] + 0.5 * dt

        return Lightcurve(
            time, counts, gti=gti, mjdref=mjdref, dt=dt, skip_checks=True, err_dist="poisson"
        )

    def rebin(self, dt_new=None, f=None, method="sum", *, fracexp_limit=1.0):
        """
        Rebin the light curve to a new time resolution. While the new
        resolution need not be an integer multiple of the previous time
        resolution, be aware that if it is not, the last bin will be cut
        off by the fraction left over by the integer division.

        Parameters
        ----------
        dt_new: float
            The new time resolution of the light curve. Must be larger than
            the time resolution of the old light curve!

        method: {``sum`` | ``mean`` | ``average``}, optional, default ``sum``
            This keyword argument sets whether the counts in the new bins
            should be summed or averaged.

        Other Parameters
        ----------------
        f: float
            the rebin factor. If specified, it substitutes ``dt_new`` with
            ``f*self.dt``

        fracexp_limit: float, optional, default ``1.0``
            Minimum fraction of a new bin covered by good time intervals and
            available input bins. A value of ``1.0`` preserves the default
            per-GTI rebinning. Smaller values use a single grid starting at
            the first input bin edge. Without ``frac_exp``, counts are assumed
            to cover the full input ``dt`` uniformly and are prorated by GTI
            overlap. For counts already filtered to good time, supply
            ``frac_exp``: it sets each input bin's exposure, and counts are
            distributed in proportion to good-time overlap without reducing
            them again. This assumes uniform count rate during good time.
            Bins with zero exposure are always omitted.

        Returns
        -------
        lc_new: :class:`Lightcurve` object
            The :class:`Lightcurve` object with the new, binned light curve.
            When ``fracexp_limit < 1``, ``frac_exp`` records the live exposure
            divided by ``dt_new``, and ``err_dist`` is ``"gauss"`` because
            prorated counts are no longer Poisson. For ``method="sum"``, the
            exposure-corrected rate is ``counts / (frac_exp * dt)``; the
            ``countrate`` property still divides by the nominal bin width.
        """

        if f is None and dt_new is None:
            raise ValueError("You need to specify at least one between f and dt_new")
        elif f is not None:
            dt_new = f * self.dt

        if dt_new < self.dt:
            raise ValueError("New time resolution must be larger than old time resolution!")

        if not 0 <= fracexp_limit <= 1:
            raise ValueError("fracexp_limit must be between 0 and 1")
        if fracexp_limit < 1:
            return self._rebin_with_partial_exposure(dt_new, method, fracexp_limit)

        bin_time, bin_counts, bin_err = [], [], []
        gti_new = []
        no_data = np.zeros(len(self.gti), dtype=bool)

        # The squares of the symmetrical Poisson errors are larger than the variance, and adding
        # them would overestimate the errors. The variance of Poisson counts is the counts.
        default_errors = self._has_default_poisson_errors()
        counts_err = np.sqrt(self.counts) if default_errors else self.counts_err

        for i, g in enumerate(self.gti):
            if g[1] - g[0] < dt_new:
                continue
            else:
                # find start and end of GTI segment in data
                start_ind = self.time.searchsorted(g[0])
                end_ind = self.time.searchsorted(g[1])
                if start_ind == end_ind:
                    no_data[i] = True
                    continue

                t_temp = self.time[start_ind:end_ind]
                c_temp = self.counts[start_ind:end_ind]

                e_temp = counts_err[start_ind:end_ind]

                bin_t, bin_c, bin_e, step_size = utils.rebin_data(
                    t_temp, c_temp, dt_new, yerr=e_temp, method=method
                )
                if default_errors:
                    n_samples = 1 if method == "sum" else step_size
                    variance = (bin_e * n_samples) ** 2
                    bin_e = poisson_symmetrical_errors(np.rint(variance)) / n_samples

                bin_time.extend(bin_t)
                bin_counts.extend(bin_c)
                bin_err.extend(bin_e)
                if len(bin_t) > 0:
                    gti_new.extend(cross_two_gtis([g], _gti_from_bins(bin_t, dt_new)))

        _check_gtis_without_data(self.gti, no_data)
        if len(gti_new) == 0:
            raise ValueError("No valid GTIs after rebin.")

        lc_new = Lightcurve(
            bin_time,
            bin_counts,
            err=bin_err,
            mjdref=self.mjdref,
            dt=dt_new,
            gti=gti_new,
            skip_checks=True,
            err_dist=self.err_dist,
        )
        return lc_new

    def _rebin_with_partial_exposure(self, dt_new, method, fracexp_limit):
        gtis = self.gti
        if self.time is None or not self.time.size or gtis is None or not len(gtis):
            raise ValueError("No valid GTIs after rebin.")
        check_gtis(gtis)
        starts, ends = gtis.T
        elapsed = np.concatenate(([0], np.cumsum(ends - starts)))

        def exposure_at(time):
            # Integrate the GTIs up to each time so differences give live exposure.
            interval = np.searchsorted(ends, time, side="right")
            start = np.append(starts, np.inf)[interval]
            return elapsed[interval] + np.maximum(time - start, 0)

        origin = self.bin_lo[0]
        bin_index = np.floor((self.bin_lo - origin) / dt_new).astype(np.intp)
        split = np.clip(origin + (bin_index + 1) * dt_new, self.bin_lo, self.bin_hi)

        # Each input bin can contribute to at most two adjacent output bins.
        exposure_at_split = exposure_at(split)
        exposure = np.concatenate(
            (
                exposure_at_split - exposure_at(self.bin_lo),
                exposure_at(self.bin_hi) - exposure_at_split,
            )
        )
        fractions = exposure / self.dt
        if self.frac_exp is not None:
            # Counts already cover good time; only split them between output bins.
            input_gti_exposure = np.tile(exposure.reshape(2, -1).sum(axis=0), 2)
            fractions = np.divide(
                exposure,
                input_gti_exposure,
                out=np.zeros_like(exposure),
                where=input_gti_exposure > 0,
            )
            exposure = fractions * np.tile(self.frac_exp * self.dt, 2)
        has_exposure = exposure > 0
        exposure = exposure[has_exposure]
        fractions = fractions[has_exposure]
        bins, indices = np.unique(
            np.concatenate((bin_index, bin_index + 1))[has_exposure], return_inverse=True
        )
        default_errors = self._has_default_poisson_errors()
        input_errors = np.sqrt(self.counts) if default_errors else self.counts_err
        total_exposure = np.zeros(bins.size, dtype=exposure.dtype)
        counts = np.zeros(bins.size, dtype=np.result_type(self.counts, exposure))
        variance = np.zeros(bins.size, dtype=np.result_type(input_errors, exposure))
        np.add.at(total_exposure, indices, exposure)
        np.add.at(counts, indices, np.tile(self.counts, 2)[has_exposure] * fractions)
        np.add.at(variance, indices, (np.tile(input_errors, 2)[has_exposure] * fractions) ** 2)

        minimum = fracexp_limit * dt_new
        good = (total_exposure >= minimum) | np.isclose(total_exposure, minimum, atol=0)
        if not np.any(good):
            raise ValueError("No valid GTIs after rebin.")

        counts = counts[good]
        if default_errors:
            errors = poisson_symmetrical_errors(np.rint(variance[good]))
        else:
            errors = np.sqrt(variance[good])
        if method in ("mean", "avg", "average", "arithmetic mean"):
            samples = total_exposure[good] / self.dt
            counts /= samples
            errors /= samples
        elif method != "sum":
            raise ValueError(
                "Method for summing or averaging not recognized. Please enter either 'sum' or 'mean'."
            )

        kept_bins = bins[good]
        left = origin + kept_bins * dt_new
        right = origin + (kept_bins + 1) * dt_new
        return Lightcurve(
            left + dt_new / 2,
            counts,
            err=errors,
            err_dist="gauss",
            frac_exp=total_exposure[good] / dt_new,
            mjdref=self.mjdref,
            dt=dt_new,
            gti=cross_two_gtis(gtis, np.column_stack((left, right))),
            skip_checks=True,
        )

    def concatenate(self, other, check_gti=True):
        """
        Concatenate two or more :class:`Lightcurve` objects along the time axis.

        GTIs are recalculated by merging all the GTIs together. GTIs should not overlap at
        any point.

        If Poisson and Gaussian light curves are concatenated, the result has
        ``err_dist="gauss"``. The variance is the number of counts in Poisson bins, and the
        squared error bar in Gaussian ones.

        Parameters
        ----------
        other : :class:`Lightcurve` object or list of :class:`Lightcurve` objects
            A second light curve, or a list of light curves to be concatenated

        Other parameters
        ----------------
        check_gti : bool
            Check if the GTIs are overlapping or not. Default: True
            If this is True and GTIs overlap, an error is raised.

        Returns
        -------
        lc_new : :class:`Lightcurve` object
            The resulting :class:`Lightcurve` object.

        Examples
        --------
        >>> lc1 = Lightcurve([5, 10, 15], [300, 100, 400], dt=5)
        >>> lc2 = Lightcurve([20, 25, 30], [600, 1200, 800], dt=5)
        >>> lc = lc1.concatenate(lc2)
        >>> assert np.allclose(lc.counts, [300, 100, 400, 600, 1200, 800])
        """
        lcs = [self, *other] if isinstance(other, (list, tuple)) else [self, other]

        # Invalid and empty light curves are treated by the parent class.
        valid = [i for i, lc in enumerate(lcs) if isinstance(lc, Lightcurve) and lc.n > 0]
        if len(valid) < 2:
            return super().concatenate(lcs[1:], check_gti=check_gti)

        err_dist, errors = _errors_to_combine([lcs[i] for i in valid], keep_poisson=True)

        # Some light curves might have stored counts, others count rates or no errors. Here we make
        # sure that all of them have the same arrays, without changing the original objects.
        for i, err in zip(valid, errors):
            counts = lcs[i].counts
            lcs[i] = copy.copy(lcs[i])
            lcs[i]._bin_lo = lcs[i]._bin_hi = None
            lcs[i].counts = counts
            lcs[i].counts_err = err
            lcs[i].err_dist = err_dist

        return super(Lightcurve, lcs[0]).concatenate(lcs[1:], check_gti=check_gti)

    def join(self, other, skip_checks=False):
        """
        Join two lightcurves into a single object.

        The new :class:`Lightcurve` object will contain time stamps from both the
        objects. The ``counts`` and ``countrate`` attributes in the resulting object
        will contain the union of the non-overlapping parts of the two individual objects,
        or the average in case of overlapping ``time`` arrays of both :class:`Lightcurve` objects.

        If two Poisson light curves overlap, or one is Poisson and the other Gaussian, the result
        has ``err_dist="gauss"``. The variance is the number of counts in Poisson bins, the squared
        error bar in Gaussian ones, and a quarter of the summed variances in averaged bins.

        Good Time Intervals are also joined.

        Note : Ideally, the ``time`` array of both lightcurves should not overlap.

        Parameters
        ----------
        other : :class:`Lightcurve` object
            The other :class:`Lightcurve` object which is supposed to be joined with.
        skip_checks: bool
            If True, the user specifies that data are already sorted and
            contain no infinite or nan points. Use at your own risk.

        Returns
        -------
        lc_new : :class:`Lightcurve` object
            The resulting :class:`Lightcurve` object.

        Examples
        --------
        >>> time1 = [5, 10, 15]
        >>> count1 = [300, 100, 400]
        >>> time2 = [20, 25, 30]
        >>> count2 = [600, 1200, 800]
        >>> lc1 = Lightcurve(time1, count1, dt=5)
        >>> lc2 = Lightcurve(time2, count2, dt=5)
        >>> lc = lc1.join(lc2)
        >>> lc.time
        array([ 5, 10, 15, 20, 25, 30])
        >>> assert np.allclose(lc.counts, [ 300,  100,  400,  600, 1200,  800])
        """
        if self.mjdref != other.mjdref:
            warnings.warn("MJDref is different in the two light curves")
            other = other.change_mjdref(self.mjdref)

        if self.dt != other.dt:
            utils.simon("The two light curves have different bin widths.")

        if self.tstart < other.tstart:
            first_lc = self
            second_lc = other
        else:
            first_lc = other
            second_lc = self

        overlapping = len(np.intersect1d(self.time, other.time)) > 0
        # The average of Poisson light curves is not Poisson
        err_dist, (first_err, second_err) = _errors_to_combine(
            [first_lc, second_lc], keep_poisson=not overlapping
        )

        if overlapping:
            utils.simon(
                "The two light curves have overlapping time ranges. "
                "In the common time range, the resulting count will "
                "be the average of the counts in the two light "
                "curves. If you wish to sum, use `lc_sum = lc1 + "
                "lc2`."
            )

            from collections import Counter

            counts = Counter()
            counts_err = Counter()

            for i, time in enumerate(first_lc.time):
                counts[time] = first_lc.counts[i]
                counts_err[time] = first_err[i]

            for i, time in enumerate(second_lc.time):
                if counts.get(time) is not None:  # Common time
                    counts[time] = (counts[time] + second_lc.counts[i]) / 2
                    counts_err[time] = utils.sqsum(counts_err[time], second_err[i]) / 2

                else:
                    counts[time] = second_lc.counts[i]
                    counts_err[time] = second_err[i]

            new_time = list(counts.keys())
            new_counts = list(counts.values())
            new_counts_err = list(counts_err.values())

            del [counts, counts_err]

        else:
            new_time = np.concatenate([first_lc.time, second_lc.time])
            new_counts = np.concatenate([first_lc.counts, second_lc.counts])
            new_counts_err = np.concatenate([first_err, second_err])

        new_time = np.asanyarray(new_time)
        # One of the light curves might fall in a gap of the other
        order = np.argsort(new_time, kind="stable")
        new_time = new_time[order]
        new_counts = np.asanyarray(new_counts)[order]
        new_counts_err = np.asanyarray(new_counts_err)[order]
        gti = join_gtis(self.gti, other.gti)

        lc_new = Lightcurve(
            new_time,
            new_counts,
            err=new_counts_err,
            gti=gti,
            mjdref=self.mjdref,
            dt=self.dt,
            skip_checks=skip_checks,
            err_dist=err_dist,
        )

        return lc_new

    def truncate(self, start=0, stop=None, method="index"):
        """
        Truncate a :class:`Lightcurve` object.

        This method takes a ``start`` and a ``stop`` point (either as indices,
        or as times in the same unit as those in the ``time`` attribute, and truncates
        all bins before ``start`` and after ``stop``, then returns a new :class:`Lightcurve`
        object with the truncated light curve.

        Parameters
        ----------
        start : int, default 0
            Index (or time stamp) of the starting point of the truncation. If no value is set
            for the start point, then all points from the first element in the ``time`` array
            are taken into account.

        stop : int, default ``None``
            Index (or time stamp) of the ending point (exclusive) of the truncation. If no
            value of stop is set, then points including the last point in
            the counts array are taken in count.

        method : {``index`` | ``time``}, optional, default ``index``
            Type of the start and stop values. If set to ``index`` then
            the values are treated as indices of the counts array, or
            if set to ``time``, the values are treated as actual time values.

        Returns
        -------
        lc_new: :class:`Lightcurve` object
            The :class:`Lightcurve` object with truncated time and counts
            arrays.

        Examples
        --------
        >>> time = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        >>> count = [10, 20, 30, 40, 50, 60, 70, 80, 90]
        >>> lc = Lightcurve(time, count, dt=1)
        >>> lc_new = lc.truncate(start=2, stop=8)
        >>> assert np.allclose(lc_new.counts, [30, 40, 50, 60, 70, 80])
        >>> lc_new.time
        array([3, 4, 5, 6, 7, 8])
        >>> # Truncation can also be done by time values
        >>> lc_new = lc.truncate(start=6, method='time')
        >>> lc_new.time
        array([6, 7, 8, 9])
        >>> assert np.allclose(lc_new.counts, [60, 70, 80, 90])
        """

        return super().truncate(start=start, stop=stop, method=method)

    def split(self, min_gap, min_points=1):
        """
        For data with gaps, it can sometimes be useful to be able to split
        the light curve into separate, evenly sampled objects along those
        data gaps. This method allows to do this: it finds data gaps of a
        specified minimum size, and produces a list of new :class:`~stingray.Lightcurve`
        objects for each contiguous segment.

        Parameters
        ----------
        min_gap : float
            The length of a data gap, in the same units as the `time` attribute
            of the :class:`~stingray.Lightcurve` object. Any smaller gaps will be ignored, any
            larger gaps will be identified and used to split the light curve.

        min_points : int, default 1
            The minimum number of data points in each light curve. Light
            curves with fewer data points will be ignored.

        Returns
        -------
        lc_split : iterable of :class:`~stingray.Lightcurve` objects
            The list of all contiguous light curves

        Examples
        --------
        >>> time = np.array([1, 2, 3, 6, 7, 8, 11, 12, 13])
        >>> counts = np.random.rand(time.shape[0])
        >>> lc = Lightcurve(time, counts, dt=1, skip_checks=True)
        >>> split_lc = lc.split(1.5)

        """

        if self.time is None or len(self.time) == 0:
            return []

        # find all distances between time bins that are larger than `min_gap`
        gap_idx = np.where(np.diff(self.time) >= min_gap)[0]

        # The new GTIs go from the start of the first bin after a gap to the end of the last bin
        # before the next one
        gti_start = (self.time - self.dt / 2)[np.append(0, gap_idx + 1)]
        gti_stop = (self.time + self.dt / 2)[np.append(gap_idx, -1)]

        gti = np.vstack([gti_start, gti_stop]).T
        if hasattr(self, "gti") and self.gti is not None:
            gti = cross_two_gtis(self.gti, gti)

        lc_split = self.split_by_gti(gti, min_points=min_points)
        return lc_split

    def sort(self, reverse=False, inplace=False):
        """
        Sort a Lightcurve object by time.

        A Lightcurve can be sorted in either increasing or decreasing order
        using this method. The time array gets sorted and the counts array is
        changed accordingly.

        Parameters
        ----------
        reverse : boolean, default False
            If True then the object is sorted in reverse order.
        inplace : bool
            If True, overwrite the current light curve. Otherwise, return a new one.

        Examples
        --------
        >>> time = [2, 1, 3]
        >>> count = [200, 100, 300]
        >>> lc = Lightcurve(time, count, dt=1, skip_checks=True)
        >>> lc_new = lc.sort()
        >>> lc_new.time
        array([1, 2, 3])
        >>> assert np.allclose(lc_new.counts, [100, 200, 300])

        Returns
        -------
        lc_new: :class:`Lightcurve` object
            The :class:`Lightcurve` object with sorted time and counts
            arrays.
        """

        mask = np.argsort(self.time)
        if reverse:
            mask = mask[::-1]
        return self.apply_mask(mask, inplace=inplace)

    def sort_counts(self, reverse=False, inplace=False):
        """
        Sort a :class:`Lightcurve` object in accordance with its counts array.

        A :class:`Lightcurve` can be sorted in either increasing or decreasing order
        using this method. The counts array gets sorted and the time array is
        changed accordingly.

        Parameters
        ----------
        reverse : boolean, default ``False``
            If ``True`` then the object is sorted in reverse order.
        inplace : bool
            If True, overwrite the current light curve. Otherwise, return a new one.

        Returns
        -------
        lc_new: :class:`Lightcurve` object
            The :class:`Lightcurve` object with sorted ``time`` and ``counts``
            arrays.

        Examples
        --------
        >>> time = [1, 2, 3]
        >>> count = [200, 100, 300]
        >>> lc = Lightcurve(time, count, dt=1, skip_checks=True)
        >>> lc_new = lc.sort_counts()
        >>> lc_new.time
        array([2, 1, 3])
        >>> assert np.allclose(lc_new.counts, [100, 200, 300])
        """

        mask = np.argsort(self.counts)
        if reverse:
            mask = mask[::-1]
        return self.apply_mask(mask, inplace=inplace)

    def estimate_segment_size(self, min_counts=100, min_samples=100, even_sampling=None):
        """Estimate a reasonable segment length for segment-by-segment analysis.

        The user has to specify a criterion based on a minimum number of counts (if
        the time series has a ``counts`` attribute) or a minimum number of time samples.
        At least one between ``min_counts`` and ``min_samples`` must be specified.

        Other Parameters
        ----------------
        min_counts : int
            Minimum number of counts for each chunk. Optional (but needs ``min_samples``
            if left unspecified). Only makes sense if the series has a ``counts`` attribute and
            it is evenly sampled.
        min_samples : int
            Minimum number of time bins. Optional (but needs ``min_counts`` if left unspecified).
        even_sampling : bool
            Force the treatment of the data as evenly sampled or not. If None, the data are
            considered evenly sampled if ``self.dt`` is larger than zero and the median
            separation between subsequent times is within 1% of ``self.dt``.

        Returns
        -------
        segment_size : float
            The length of the light curve chunks that satisfies the conditions

        Examples
        --------
        >>> import numpy as np
        >>> time = np.arange(150)
        >>> count = np.zeros_like(time) + 3
        >>> lc = Lightcurve(time, count, dt=1)
        >>> assert np.isclose(
        ...     lc.estimate_segment_size(min_counts=10, min_samples=3), 4)
        >>> assert np.isclose(lc.estimate_segment_size(min_counts=10, min_samples=5), 5)
        >>> count[2:4] = 1
        >>> lc = Lightcurve(time, count, dt=1)
        >>> assert np.isclose(lc.estimate_segment_size(min_counts=3, min_samples=1), 3)
        >>> # A slightly more complex example
        >>> dt=0.2
        >>> time = np.arange(0, 1000, dt)
        >>> counts = np.random.poisson(100, size=len(time))
        >>> lc = Lightcurve(time, counts, dt=dt)
        >>> assert np.isclose(lc.estimate_segment_size(100, 2), 0.4)
        >>> min_total_bins = 40
        >>> assert np.isclose(lc.estimate_segment_size(100, 40), 8.0)
        """
        return super().estimate_segment_size(min_counts, min_samples, even_sampling=even_sampling)

    def to_lightkurve(self):
        """
        Returns a ``lightkurve.LightCurve`` object.
        This feature requires ``Lightkurve`` to be installed
        (e.g., ``pip install lightkurve``).  An `ImportError` will
        be raised if this package is not available.

        The flux is the count rate (counts per second, i.e. counts divided by
        the bin time ``dt``), without units, so that
        :meth:`from_lightkurve` reads it back as the same light curve.

        Returns
        -------
        lightcurve : ``lightkurve.LightCurve``
            A lightkurve LightCurve object.
        """
        try:
            from lightkurve import LightCurve as lk
        except ImportError:
            raise ImportError(
                "You need to install Lightkurve to use the Lightcurve.to_lightkurve() method."
            )
        time = Time(self.time / 86400 + self.mjdref, format="mjd", scale="utc")
        flux_err = None if self.counts_err is None else self.counts_err / self.dt
        return lk(time=time, flux=self.countrate, flux_err=flux_err)

    @staticmethod
    def from_lightkurve(lk, skip_checks=True):
        """
        Creates a new :class:`~stingray.Lightcurve` from a ``lightkurve.LightCurve``.

        Parameters
        ----------
        lk : ``lightkurve.LightCurve``
            A lightkurve LightCurve object
        skip_checks: bool
            If True, the user specifies that data are already sorted and contain no
            infinite or nan points. Use at your own risk.
        """

        return Lightcurve(
            time=lk.time,
            counts=lk.flux,
            err=lk.flux_err,
            input_counts=False,
            skip_checks=skip_checks,
        )

    def to_astropy_timeseries(self, **kwargs):
        """Save the light curve to an :class:`astropy.timeseries.TimeSeries` object.

        The time array and all the array attributes become columns. The meta attributes become
        metadata of the :class:`astropy.timeseries.TimeSeries` object.
        The time array is saved as a TimeDelta object.

        Other Parameters
        ----------------
        no_longdouble : bool, default False
            If True, the data are converted to double precision before being saved.
            This is useful, e.g., for saving to FITS files, which do not support long double precision.
        """
        return self._to_astropy_object(kind="timeseries", **kwargs)

    def to_astropy_table(self, **kwargs):
        """Save the light curve to an :class:`astropy.table.Table` object.

        The time array and all the array attributes become columns. The meta attributes become
        metadata of the :class:`astropy.table.Table` object.

        Other Parameters
        ----------------
        no_longdouble : bool, default False
            If True, the data are converted to double precision before being saved.
            This is useful, e.g., for saving to FITS files, which do not support long double precision.
        """
        return self._to_astropy_object(kind="table", **kwargs)

    def _to_astropy_object(self, kind="table", no_longdouble=False):
        """Save the light curve to an :class:`astropy.table.Table` or :class:`astropy.timeseries.TimeSeries` object.

        If ``kind`` is ``timeseries``, the time array and all the array attributes become columns.

        Other Parameters
        ----------------
        kind : str, default ``table``
            The type of object to return. Accepted values are ``table`` or ``timeseries``.
        no_longdouble : bool, default False
            If True, the data are converted to double precision before being saved.
            This is useful, e.g., for saving to FITS files, which do not support long double precision.
        """
        from astropy.table import Table

        data = {}

        for attr in [
            "_counts",
            "_counts_err",
            "_countrate",
            "_countrate_err",
            "_bin_lo",
            "_bin_hi",
        ]:
            if hasattr(self, attr) and getattr(self, attr) is not None:
                vals = np.asanyarray(getattr(self, attr))
                if no_longdouble:
                    vals = reduce_precision_if_extended(vals)
                data[attr.lstrip("_")] = vals

        time_array = self.time
        if no_longdouble:
            time_array = reduce_precision_if_extended(time_array)

        if kind.lower() == "table":
            data["time"] = time_array
            ts = Table(data)
        elif kind.lower() == "timeseries":
            from astropy.timeseries import TimeSeries

            ts = TimeSeries(data=data, time=TimeDelta(time_array * u.s))
        else:  # pragma: no cover
            raise ValueError("Invalid kind (accepted: table or timeseries)")

        for attr in [
            "_gti",
            "mjdref",
            "_meancounts",
            "_meanrate",
            "instr",
            "mission",
            "dt",
            "err_dist",
        ]:
            if hasattr(self, attr) and getattr(self, attr) is not None:
                vals = getattr(self, attr)
                rep = repr(vals)
                # Work around issue with Numpy 2.0 and Yaml serializer.
                if rep.startswith("np.float"):
                    vals = float(vals)
                if no_longdouble:
                    vals = reduce_precision_if_extended(vals)
                ts.meta[attr.lstrip("_")] = vals

        return ts

    @staticmethod
    def from_astropy_timeseries(ts, **kwargs):
        return Lightcurve._from_astropy_object(ts, **kwargs)

    @staticmethod
    def from_astropy_table(ts, **kwargs):
        return Lightcurve._from_astropy_object(ts, **kwargs)

    @staticmethod
    def _from_astropy_object(ts, err_dist="poisson", skip_checks=True):
        if hasattr(ts, "time"):
            time = ts.time
        else:
            time = ts["time"]

        kwargs = ts.meta
        err = None
        input_counts = True

        if "counts_err" in ts.colnames:
            err = ts["counts_err"]
        elif "countrate_err" in ts.colnames:
            err = ts["countrate_err"]

        if "counts" in ts.colnames:
            counts = ts["counts"]
        elif "countrate" in ts.colnames:
            counts = ts["countrate"]
            input_counts = False
        else:
            raise ValueError(
                "Input timeseries must contain at least a `counts` or a `countrate` column"
            )

        kwargs.update(
            {
                "time": time,
                "counts": counts,
                "err": err,
                "input_counts": input_counts,
                "skip_checks": skip_checks,
            }
        )
        if "err_dist" not in kwargs:
            kwargs["err_dist"] = err_dist

        lc = Lightcurve(**kwargs)

        return lc

    def plot(
        self,
        witherrors=False,
        labels=None,
        ax=None,
        title=None,
        marker="-",
        save=False,
        filename=None,
        axis_limits=None,
        plot_btis=True,
        attr=None,
    ):
        """
        Plot the light curve using ``matplotlib``.

        Plot the light curve object on a graph ``self.time`` on x-axis and
        ``self.counts`` on y-axis with ``self.counts_err`` optionally
        as error bars.

        Parameters
        ----------
        witherrors: boolean, default False
            Whether to plot the Lightcurve with errorbars or not

        labels : iterable, default ``None``
            A list of tuple with ``xlabel`` and ``ylabel`` as strings.

        axis_limits : list, tuple, string, default ``None``
            Parameter to set axis properties of the ``matplotlib`` figure. For example
            it can be a list like ``[xmin, xmax, ymin, ymax]`` or any other
            acceptable argument for the``matplotlib.pyplot.axis()`` method.

        title : str, default ``None``
            The title of the plot.

        marker : str, default '-'
            Line style and color of the plot. Line styles and colors are
            combined in a single format string, as in ``'bo'`` for blue
            circles. The curve is black if ``marker`` contains no color.
            See ``matplotlib.pyplot.plot`` for more options.

        save : boolean, optional, default ``False``
            If ``True``, save the figure with specified filename.

        filename : str
            File name of the image to save. Depends on the boolean ``save``.

        ax : ``matplotlib.pyplot.axis`` object
            Axis to be used for plotting. Defaults to creating a new one.

        plot_btis : bool
            Plot the bad time intervals as red areas on the plot

        attr : str
            The attribute to plot on the y-axis. By default, it is ``counts`` if
            ``input_counts`` is True, and ``countrate`` otherwise. It can be set
            to any other array attribute of the light curve by passing its name
            as a string.
        """
        if attr is not None:
            flux_attr = attr
        else:
            flux_attr = "counts"
            if not self.input_counts:
                flux_attr = "countrate"

        getattr(self, flux_attr)  # Check that the attribute exists
        if witherrors:
            err_attr = flux_attr + "_err"
            getattr(self, err_attr, None)  # Check that the error attribute exists

        return super().plot(
            flux_attr,
            witherrors=witherrors,
            labels=labels,
            ax=ax,
            title=title,
            marker=marker,
            save=save,
            filename=filename,
            plot_btis=plot_btis,
            axis_limits=axis_limits,
        )

    @classmethod
    def read(
        cls, filename, fmt=None, format_=None, err_dist=None, skip_checks=False, **fits_kwargs
    ):
        """
        Read a :class:`Lightcurve` object from file.

        Currently supported formats are

        * pickle (not recommended for long-term storage)
        * hea : FITS Light curves from HEASARC-supported missions.
        * any other formats compatible with the writers in
          :class:`astropy.table.Table` (ascii.ecsv, hdf5, etc.)

        Files that need the :class:`astropy.table.Table` interface MUST contain
        at least a ``time`` column and a ``counts`` or ``countrate`` column.
        The default ascii format is enhanced CSV (ECSV). Data formats
        supporting the serialization of metadata (such as ECSV and HDF5) can
        contain all lightcurve attributes such as ``dt``, ``gti``, etc with
        no significant loss of information. Other file formats might lose part
        of the metadata, so must be used with care.

        Parameters
        ----------
        filename: str
            Path and file name for the file to be read.

        fmt: str
            Available options are 'pickle', 'hea', and any :class:`~astropy.table.Table`-supported
            format such as 'hdf5', 'ascii.ecsv', etc.

        Other parameters
        ----------------

        err_dist: str, default None
            Error distribution to use if it is not specified in the file (e.g., for
            ASCII files). If None, it is ``"gauss"`` if the file contains error bars.
            Otherwise, it is ``"none"`` for 'hea' files (with a warning), and the default of
            :class:`Lightcurve` for the others.
        skip_checks : bool
            See :class:`Lightcurve` documentation
        **fits_kwargs : additional keyword arguments
            Any other arguments to be passed to :func:`~stingray.io.lcurve_from_fits` (only relevant
            for hea/ogip formats)

        Returns
        -------
        lc : :class:`Lightcurve` object
        """

        if fmt is not None and fmt.lower() in ("hea", "ogip"):
            data = lcurve_from_fits(filename, **fits_kwargs)
            if err_dist is None and data["err"] is None:
                simon(
                    "There are no error bars in the file: setting err_dist='none'. Poisson noise "
                    "will be assumed when needed. If the light curve contains photon counts, use "
                    "err_dist='poisson' to avoid this warning."
                )
                err_dist = "none"
            data.update({"err_dist": err_dist or "gauss", "skip_checks": skip_checks})
            return Lightcurve(**data)

        if fmt is not None and fmt.lower() == "pickle":
            return super().read(filename=filename, fmt=fmt)

        ts = cls._read_astropy_table(filename, fmt)
        if err_dist is None and ("counts_err" in ts.colnames or "countrate_err" in ts.colnames):
            err_dist = "gauss"
        return cls.from_astropy_table(ts, err_dist=err_dist)

    def apply_gtis(self, inplace=True):
        """
        Apply GTIs to a light curve. Filters the ``time``, ``counts``,
        ``countrate``, ``counts_err`` and ``countrate_err`` arrays for all bins
        that fall into Good Time Intervals and recalculates mean countrate
        and the number of bins.

        Parameters
        ----------
        inplace : bool
            If True, overwrite the current light curve. Otherwise, return a new one.

        """

        check_gtis(self.gti)

        good = self.mask
        return self.apply_mask(good, inplace=inplace)

    def bexvar(self):
        """
        Finds posterior samples of Bayesian excess variance (bexvar) for the light curve.
        It requires source counts in ``counts`` and time intervals for each bin.
        If the ``dt`` is an array then uses its elements as time intervals
        for each bin. If ``dt`` is float, it calculates the time intervals by assuming
        all intervals to be equal to ``dt``.

        The method assumes that ``counts`` are photon counts with Poisson statistics, and
        ignores the error bars. If ``err_dist`` is not ``"poisson"``, it gives a warning.

        Returns
        -------
        lc_bexvar : iterable, ``numpy.array`` of floats
            An array of posterior samples of Bayesian excess variance (bexvar).
        """

        if self.err_dist.lower() != "poisson":
            simon("bexvar assumes Poisson counts, and ignores the error bars of the light curve.")

        # calculate time intervals for each bin if not provided by user
        # assumes that time intervals in each bin are equal to ``dt``
        if not isinstance(self.dt, Iterable):
            time_del = self.dt * np.ones(shape=self.n)
        else:
            time_del = self.dt

        lc_bexvar = bexvar.bexvar(
            time=self._time,
            time_del=time_del,
            src_counts=self.counts,
            bg_counts=self.bg_counts,
            bg_ratio=self.bg_ratio,
            frac_exp=self.frac_exp,
        )

        return lc_bexvar
