import math
import copy
import importlib.util
import os
import sys
import traceback
import shutil
import warnings
import subprocess as sp
from collections.abc import Iterable

import numpy as np
from astropy.logger import AstropyUserWarning
from astropy.io import fits as pf
from astropy import units as u

import stingray.utils as utils
from stingray.loggingconfig import setup_logger
from stingray.utils import fits_open_including_remote


from .utils import (
    assign_value_if_none,
    is_string,
    order_list_of_arrays,
    is_sorted,
    make_dictionary_lowercase,
)
from .gti import (
    get_gti_from_all_extensions,
    load_gtis,
    get_total_gti_length,
    split_gtis_by_exposure,
    cross_two_gtis,
)

# Some of these are not used here, but other packages import them from this module.
from .mission_support import (
    get_instrument_info_from_header,
    get_key_from_mission_info,
    read_mission_info,
    rough_calibration,
    get_rough_conversion_function,
    mission_specific_event_interpretation,
)
from .mission_support.instruments import get_own_record

# Python 3
import pickle

# h5py is only needed to choose the default format, so check that it is
# installed without importing it.
_H5PY_INSTALLED = importlib.util.find_spec("h5py") is not None
DEFAULT_FORMAT = "hdf5" if _H5PY_INSTALLED else "pickle"


# Name of the table inside HDF5 files. Astropy warns if the table is written to its default
# name, ``__astropy_table__``, even when that name is given explicitly.
HDF5_TABLE_PATH = "stingray"


def _table_write_kwargs(filename: str, fmt: str = None) -> dict:
    """Extra arguments for ``astropy.table.Table.write``, depending on the format.

    HDF5 files get the table name ``HDF5_TABLE_PATH``. Other formats do not accept a
    ``path`` argument. If ``fmt`` is None, the format is guessed from the file extension.

    Parameters
    ----------
    filename : str
        The name of the file to be written
    fmt : str, optional
        The format passed to ``Table.write``

    Returns
    -------
    kwargs : dict
        ``{"path": HDF5_TABLE_PATH}`` for HDF5 files, an empty dict otherwise
    """
    if fmt is None:
        is_hdf5 = os.path.splitext(filename)[1].lower() in (".hdf5", ".h5")
    else:
        is_hdf5 = fmt.lower() == "hdf5"
    return {"path": HDF5_TABLE_PATH} if is_hdf5 else {}


__all__ = [
    "EventReadOutput",
    "FITSTimeseriesReader",
    "from_portable_table",
    "lcurve_from_fits",
    "load_events_and_gtis",
    "pi_to_energy",
    "read_rmf",
    "run_flx2xsp",
    "save_as_xspec",
    "savefig",
    "to_portable_table",
    "MissionNotFoundError",
]

logger = setup_logger()


# Attributes holding absolute times. Files store them as float64 offsets from
# one reference time, ``mean_time``, written as decimal text in the metadata.
TIME_LIKE_ATTRS = ("time", "gti", "tstart", "bin_lo", "bin_hi")


def _is_extended(value) -> bool:
    """Whether ``value`` is a float, or complex, with more precision than double."""
    dtype = np.asarray(value).dtype
    return (dtype.kind == "f" and dtype.itemsize > 8) or (dtype.kind == "c" and dtype.itemsize > 16)


def _reduce_to_double(value):
    """Reduce extended-precision values to double precision, also inside lists and dicts."""
    if isinstance(value, dict):
        return {key: _reduce_to_double(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_reduce_to_double(val) for val in value)
    if not _is_extended(value):
        return value
    reduced = np.asarray(value).astype(np.complex128 if np.iscomplexobj(value) else np.float64)
    return reduced if reduced.ndim else reduced[()].item()


def _times_to_offsets(ts):
    """Store times as float64 offsets from ``mean_time``.

    ``mean_time`` is the midpoint of the times, rounded to the second, when some of
    them are in extended precision; 0 otherwise (float64 times are then stored as they
    are). Offsets are exact for spans up to ~3 days of times ~1e9 s; beyond that the
    error is ~1e-16 times the span.
    """

    def _get(attr):
        return ts[attr] if attr in ts.colnames else ts.meta[attr]

    attrs = [
        attr
        for attr in TIME_LIKE_ATTRS
        if (attr in ts.colnames or ts.meta.get(attr) is not None)
        and np.asarray(_get(attr)).dtype.kind == "f"
        and np.size(_get(attr)) > 0
    ]
    if not attrs:
        return ts

    values = [np.asarray(_get(attr)) for attr in attrs]
    ref = np.longdouble(0)
    if any(_is_extended(v) for v in values):
        tmin = min(v.min() for v in values)
        tmax = max(v.max() for v in values)
        ref = np.round((np.longdouble(tmin) + np.longdouble(tmax)) / 2)

    for attr, value in zip(attrs, values):
        offset = (np.asarray(value, dtype=np.longdouble) - ref).astype(np.float64)
        if attr in ts.colnames:
            ts[attr] = offset
        else:
            ts.meta[attr] = offset if offset.ndim else float(offset)

    ts.meta["mean_time"] = np.format_float_positional(ref, unique=True, trim="-")
    ts.meta["mean_time_attrs"] = ",".join(attrs)
    return ts


def _offsets_to_times(ts):
    """Add ``mean_time`` back to the offsets written by ``_times_to_offsets``."""
    if "mean_time" not in ts.meta:
        return ts
    ref = np.longdouble(str(ts.meta.pop("mean_time")))
    attrs = str(ts.meta.pop("mean_time_attrs", ",".join(TIME_LIKE_ATTRS)))
    # Without extended precision, np.longdouble is a distinct type with float64's
    # precision, which some compiled code (e.g. in SciPy) rejects
    dtype = np.longdouble if _is_extended(ref) else np.float64
    ref = ref.astype(dtype)

    def add_ref(stored):
        if ref == 0:
            # Times stored in double precision stay so. Copy them anyway: arrays
            # read from the metadata are read-only
            return np.array(stored)
        return ref + np.asarray(stored, dtype=dtype)

    for attr in filter(None, attrs.split(",")):
        if attr in ts.colnames:
            ts[attr] = add_ref(ts[attr])
        elif ts.meta.get(attr) is not None:
            value = add_ref(ts.meta[attr])
            ts.meta[attr] = value if value.ndim else value[()]
    return ts


def to_portable_table(ts):
    """Prepare a table for writing, so that any machine can read the file.

    Times (``time``, ``gti``, ``tstart``, ``bin_lo``, ``bin_hi``) become double-precision
    offsets from a reference time, stored as decimal text in the ``mean_time``
    metadata keyword: the midpoint of the times, rounded to the second, or 0 if all
    times are already in double precision. An extended-precision ``mjdref`` is stored exactly, as decimal
    text. Every other extended-precision ("long double") value is reduced to double
    precision. :func:`from_portable_table` undoes this.

    Offsets are exact for observations up to ~3 days long; beyond that, the rounding
    error is about 1e-16 times the observation length (~1 ns after a year).

    Parameters
    ----------
    ts : :class:`astropy.table.Table`
        The table, e.g. from ``to_astropy_table``. It is modified in place.

    Returns
    -------
    ts : :class:`astropy.table.Table`
        The same table, ready to be written to a file

    Examples
    --------
    >>> from astropy.table import Table
    >>> time = np.longdouble(3e8) + np.arange(3) / 3
    >>> ts = to_portable_table(Table({"time": time}, meta={"gti": [[time[0], time[-1]]]}))
    >>> ts["time"].dtype
    dtype('float64')
    >>> back = from_portable_table(ts)
    >>> np.array_equal(back["time"], time)
    True
    >>> "mean_time" in back.meta
    False
    """
    ts = _times_to_offsets(ts)
    if _is_extended(ts.meta.get("mjdref")) and np.ndim(ts.meta["mjdref"]) == 0:
        ts.meta["mjdref"] = np.format_float_positional(ts.meta["mjdref"], unique=True)
    for col in ts.colnames:
        if _is_extended(ts[col]):
            ts[col] = _reduce_to_double(np.asarray(ts[col]))
    for key, value in ts.meta.items():
        ts.meta[key] = _reduce_to_double(value)
    return ts


def from_portable_table(ts):
    """Undo :func:`to_portable_table` on a table read from a file.

    Files without ``mean_time`` (e.g. written before it was introduced) are
    returned unchanged.

    Parameters
    ----------
    ts : :class:`astropy.table.Table`
        The table read from the file. It is modified in place.

    Returns
    -------
    ts : :class:`astropy.table.Table`
        The same table, with times in extended precision where available
    """
    ts = _offsets_to_times(ts)
    if isinstance(ts.meta.get("mjdref"), str):
        ts.meta["mjdref"] = np.longdouble(ts.meta["mjdref"])
    return ts


def read_rmf(rmf_file, extension="EBOUNDS"):
    """Load RMF info.

    .. note:: Preliminary: only EBOUNDS are read.

    Parameters
    ----------
    rmf_file : str
        The rmf file used to read the calibration.

    Other Parameters
    ----------------
    extension : str, default "EBOUNDS"
        The extension with the energies of the channels.

    Returns
    -------
    pis : array-like
        the PI channels
    e_mins : array-like
        the lower energy bound of each PI channel
    e_maxs : array-like
        the upper energy bound of each PI channel
    """

    with pf.open(rmf_file, checksum=True, memmap=False) as lchdulist:
        lchdulist.verify("warn")
        lctable = lchdulist[extension].data
        pis = np.array(lctable.field("CHANNEL"))
        e_mins = np.array(lctable.field("E_MIN"))
        e_maxs = np.array(lctable.field("E_MAX"))

    return pis, e_mins, e_maxs


def pi_to_energy(pis, rmf_file, mission=None, instrument=None, mode=None):
    """Read the energy channels corresponding to the given PI channels.

    Channels that are not in the response get zero energy.

    Parameters
    ----------
    pis : array-like
        The channels to lookup in the rmf
    rmf_file : str
        The rmf file used to read the calibration.

    Other Parameters
    ----------------
    mission : str
        Mission name. For some missions, like XMM-Newton, the channels of the response are wider
        than those of the events. If the mission is known, this is taken into account, and a
        response that cannot be used with the events raises a ``ValueError``.
    instrument : str
        Instrument onboard the mission
    mode : str
        Observing mode of the instrument

    Returns
    -------
    energies : array-like
        The energy at the center of each channel, in keV
    """
    calp, cal_emin, cal_emax = read_rmf(rmf_file)
    pis = np.asarray(pis)
    es = np.zeros(len(pis), dtype=float)
    if len(calp) == 0:
        return es

    record = {} if mission is None else get_own_record(mission, instrument, mode)
    n_channels = record.get("n_channels")
    if n_channels is not None and len(calp) != n_channels:
        raise ValueError(
            f"{rmf_file} has {len(calp)} channels, but the events of {mission} {instrument} "
            f"have {n_channels}. It is probably the response of another observing mode."
        )
    width = record.get("kev_per_channel")
    if width is not None:
        rmf_width = np.median(cal_emax - cal_emin)
        ratio = rmf_width / width
        # The width in our records can be approximate
        if ratio < 0.9 or abs(ratio - np.round(ratio)) > 0.1:
            raise ValueError(
                f"The channels of {mission} events are {width:g} keV wide. Those in {rmf_file} "
                f"are {rmf_width:g} keV wide, which is not a multiple."
            )
        n_joined = int(np.round(ratio))
        if n_joined > 1:
            # Match by channel number and not by energy: the energies in the response are more
            # precise than ours, and can differ from them by a few channels. The standard XMM
            # spectra join 5 channels of 1 eV, starting from 0 (evselect, spectralbinsize=5), and
            # rmfgen makes the response for those channels. Sources and checks are in
            # docs/instruments.rst, "Where the numbers come from".
            # The number of the first channel does not tell if other channels were removed before it,
            # but its energy does: it is then higher by at least one channel of the response. The
            # responses made by rmfgen start exactly from the energy in our records.
            first_energy = record.get("energy_offset_kev", width / 2) - width / 2
            if abs(cal_emin.min() - first_energy) > rmf_width / 2:
                raise ValueError(
                    f"The channels of {rmf_file} are {n_joined} times wider than those of "
                    f"{mission} events, but the file does not start from the first channel."
                )
            pis = (pis - record.get("first_channel", 0)) // n_joined + calp.min()

    return _find_channel_energies(pis, calp, cal_emin, cal_emax)


def _find_channel_energies(pis, calp, cal_emin, cal_emax):
    """Find the central energy of each event in a table of channels. It is 0 if not found."""
    es = np.zeros(len(pis), dtype=float)
    # Sort the RMF channels once. The sort is stable, so repeated channels keep their RMF order.
    order = np.argsort(calp, kind="stable")
    channels = calp[order]
    energies = (cal_emin[order] + cal_emax[order]) / 2

    # One binary search per event: the last RMF channel that is <= each PI.
    # side="right" makes a repeated channel pick its last RMF entry, as the old loop did.
    positions = np.searchsorted(channels, pis, side="right") - 1
    safe_positions = np.maximum(positions, 0)
    found = (positions >= 0) & (channels[safe_positions] == pis)
    es[found] = energies[safe_positions[found]]

    return es


def get_file_extension(fname):
    """Get the extension from the file name.

    If g-zipped, add '.gz' to extension.

    Examples
    --------
    >>> get_file_extension('ciao.tar')
    '.tar'
    >>> get_file_extension('ciao.tar.gz')
    '.tar.gz'
    >>> get_file_extension('ciao.evt.gz')
    '.evt.gz'
    >>> get_file_extension('ciao.a.tutti.evt.gz')
    '.evt.gz'
    """
    fname_root = fname.replace(".gz", "")
    fname_root = os.path.splitext(fname_root)[0]

    return fname.replace(fname_root, "")


def high_precision_keyword_read(hdr, keyword):
    """Read FITS header keywords, also if split in two.

    In the case where the keyword is split in two, like

        MJDREF = MJDREFI + MJDREFF

    in some missions, this function returns the summed value. Otherwise, the
    content of the single keyword

    Parameters
    ----------
    hdr : dict_like
        The FITS header structure, or a dictionary

    keyword : str
        The key to read in the header

    Returns
    -------
    value : long double
        The value of the key, or ``None`` if something went wrong

    """
    try:
        value = np.longdouble(hdr[keyword])
        return value
    except KeyError:
        pass
    try:
        if len(keyword) == 8:
            keyword = keyword[:7]
        value = np.longdouble(hdr[keyword + "I"])
        value += np.longdouble(hdr[keyword + "F"])
        return value
    except KeyError:
        return None


def _case_insensitive_search_in_list(string, list_of_strings):
    """Search for a string in a list of strings, in a case-insensitive way.

    Example
    -------
    >>> _case_insensitive_search_in_list("a", ["A", "b"])
    'A'
    >>> assert _case_insensitive_search_in_list("a", ["c", "b"]) is None
    """
    for s in list_of_strings:
        if string.lower() == s.lower():
            return s
    return None


def _get_additional_data(lctable, additional_columns, warn_if_missing=True):
    """Get additional data from a FITS data table.

    Parameters
    ----------
    lctable: `astropy.io.fits.fitsrec.FITS_rec`
        Data table
    additional_columns: list of str
        List of column names to retrieve from the table

    Other parameters
    ----------------
    warn_if_missing: bool, default True
        Warn if a column is not found

    Returns
    -------
    additional_data: dict
        Dictionary associating to each additional column the content of the
        table.
    """
    additional_data = {}
    if additional_columns is not None:
        for a in additional_columns:
            key = _case_insensitive_search_in_list(a, lctable._coldefs.names)
            if key is not None:
                conversion = 1
                if (
                    key.lower() == "energy"
                    and hasattr(lctable.columns[key], "unit")
                    and (unit := lctable.columns[key].unit) is not None
                ):
                    conversion = (1 * u.Unit(unit)).to(u.keV).value
                additional_data[a] = np.array(lctable.field(key)) * conversion
            else:
                if warn_if_missing:
                    warnings.warn("Column " + a + " not found")
                additional_data[a] = np.zeros(len(lctable))

    return additional_data


def lcurve_from_fits(
    fits_file,
    gtistring="GTI",
    timecolumn="TIME",
    ratecolumn=None,
    ratehdu=1,
    fracexp_limit=0.3,
    outfile=None,
    noclobber=False,
    outdir=None,
):
    """Load a lightcurve from a fits file.

    .. note ::
        FITS light curve handling is still under testing.
        Absolute times might be incorrect depending on the light curve format.

    Parameters
    ----------
    fits_file : str
        File name of the input light curve in FITS format

    Returns
    -------
    data : dict
        Dictionary containing all information needed to create a
        :class:`stingray.Lightcurve` object. ``err`` is None if the file has no error bars.

    Other Parameters
    ----------------
    gtistring : str
        Name of the GTI extension in the FITS file
    timecolumn : str
        Name of the column containing times in the FITS file
    ratecolumn : str
        Name of the column containing rates in the FITS file
    ratehdu : str or int
        Name or index of the FITS extension containing the light curve
    fracexp_limit : float
        Minimum fraction of the duration of a bin that has to be exposed. The bins below this
        limit keep their value and error bar, but they are excluded from the GTIs.
    noclobber : bool
        If True, do not overwrite existing files
    """
    warnings.warn(
        """WARNING! FITS light curve handling is still under testing.
        Absolute times might be incorrect."""
    )
    # TODO:
    # treat consistently TDB, UTC, TAI, etc. This requires some documentation
    # reading. For now, we assume TDB
    from astropy.io import fits as pf
    from astropy.time import Time
    import numpy as np
    from stingray.gti import create_gti_from_condition, cross_gtis, get_btis

    lchdulist = pf.open(fits_file)
    lctable = lchdulist[ratehdu].data

    # Units of header keywords
    tunit = lchdulist[ratehdu].header["TIMEUNIT"]

    try:
        mjdref = high_precision_keyword_read(lchdulist[ratehdu].header, "MJDREF")
        mjdref = Time(mjdref, scale="tdb", format="mjd")
    except Exception:
        mjdref = None

    try:
        instr = lchdulist[ratehdu].header["INSTRUME"]
    except Exception:
        instr = "EXTERN"

    # ----------------------------------------------------------------
    # Trying to comply with all different formats of fits light curves.
    # It's a madness...
    try:
        tstart = high_precision_keyword_read(lchdulist[ratehdu].header, "TSTART")
        tstop = high_precision_keyword_read(lchdulist[ratehdu].header, "TSTOP")
    except Exception:  # pragma: no cover
        raise (Exception("TSTART and TSTOP need to be specified"))

    # For nulccorr lcs this would work

    timezero = high_precision_keyword_read(lchdulist[ratehdu].header, "TIMEZERO")
    # Sometimes timezero is "from tstart", sometimes it's an absolute time.
    # This tries to detect which case is this, and always consider it
    # referred to tstart
    timezero = assign_value_if_none(timezero, 0)

    time = np.array(lctable.field(timecolumn), dtype=np.longdouble)

    # The unit of the time column can be different from the one of the header keywords. If it is
    # missing, it is TIMEUNIT. See "Light curves: finding the start time" in docs/instruments.rst.
    column_unit = lctable.columns[timecolumn].unit or tunit
    if column_unit == "d":
        time *= 86400

    if tunit == "d" and column_unit == "d":
        # Standard FITS: days from MJDREF (e.g. INTEGRAL, Ginga)
        timezero, tstart, tstop = timezero * 86400, tstart * 86400, tstop * 86400
    elif tunit == "d":
        # Light curves from the FTOOL lcurve: keywords in days, time column in seconds.
        # TODO:
        # Check this. For now, I assume TD (JD - 2440000.5).
        # This is likely wrong
        timezero = Time(2440000.5 + timezero, scale="tdb", format="jd")
        tstart = Time(2440000.5 + tstart, scale="tdb", format="jd")
        tstop = Time(2440000.5 + tstop, scale="tdb", format="jd")
        # if None, use NuSTAR default MJDREF
        mjdref = assign_value_if_none(
            mjdref,
            Time(np.longdouble("55197.00076601852"), scale="tdb", format="mjd"),
        )

        timezero = (timezero - mjdref).to("s").value
        tstart = (tstart - mjdref).to("s").value
        tstop = (tstop - mjdref).to("s").value

    # A clock correction is a few seconds. A start time is close to TSTART, but it can also be
    # slightly smaller (e.g. in some BeppoSAX light curves).
    if timezero > tstart / 2:
        timezero -= tstart

    if time[-1] < tstart:
        time += timezero + tstart
    else:
        time += timezero

    try:
        dt = high_precision_keyword_read(lchdulist[ratehdu].header, "TIMEDEL")
        if tunit == "d":
            dt *= 86400
    except Exception:
        warnings.warn(
            "Assuming that TIMEDEL is the median difference between the light curve times",
            AstropyUserWarning,
        )
        # Avoid NaNs
        good = time == time
        dt = np.median(np.diff(time[good]))

    # ----------------------------------------------------------------
    if ratecolumn is None:
        for name in ["RATE", "RATE1", "COUNTS"]:
            if name in lctable.names:
                ratecolumn = name
                break
        else:  # pragma: no cover
            raise ValueError("None of the accepted rate columns were found in the file")

    rate = np.array(lctable.field(ratecolumn), dtype=float)

    errorcolumn = "ERROR"
    if ratecolumn == "RATE1":
        errorcolumn = "ERROR1"

    try:
        rate_e = np.array(lctable.field(errorcolumn), dtype=np.longdouble)
    except KeyError:
        rate_e = None

    if "RATE" in ratecolumn:
        rate *= dt
        if rate_e is not None:
            rate_e *= dt

    try:
        fracexp = np.array(lctable.field("FRACEXP"), dtype=np.longdouble)
    except Exception:
        fracexp = np.ones_like(rate)

    # RATE is already corrected for the exposure of the bin, COUNTS is not.
    # See "Light curves: bins with low exposure" in docs/instruments.rst.
    if "RATE" not in ratecolumn:
        exposed = fracexp > 0
        rate[exposed] /= fracexp[exposed]
        if rate_e is not None:
            rate_e[exposed] /= fracexp[exposed]

    good_intervals = np.isfinite(rate) & (fracexp >= fracexp_limit)
    rate[~np.isfinite(rate)] = 0

    if not np.any(good_intervals):
        warnings.warn(
            f"No bin of the light curve is valid and exposed for at least {fracexp_limit:.0%} of its "
            "duration, so there are no good time intervals. Try a lower fracexp_limit."
        )

    try:
        gti_hdu = lchdulist[gtistring]
        gtitable = gti_hdu.data
        gti_list = np.array(
            [[a, b] for a, b in zip(gtitable.field("START"), gtitable.field("STOP"))],
            dtype=np.longdouble,
        )
        gti_timezero = high_precision_keyword_read(gti_hdu.header, "TIMEZERO")
        if gti_timezero is not None:
            gti_list += gti_timezero
    except Exception:
        gti_list = create_gti_from_condition(time, good_intervals, dt=dt)
    else:
        if len(gti_list) > 0 and not np.all(good_intervals):
            # Remove the bad bins from the GTIs in the file
            bad_bins = create_gti_from_condition(time, ~good_intervals, dt=dt)
            start = min(gti_list[0, 0], bad_bins[0, 0]) - dt
            stop = max(gti_list[-1, 1], bad_bins[-1, 1]) + dt
            gti_list = np.asanyarray(cross_gtis([gti_list, get_btis(bad_bins, start, stop)]))

    lchdulist.close()

    res = {
        "time": time,
        "counts": rate,
        "err": rate_e,
        "gti": gti_list,
        "mjdref": mjdref.mjd,
        "dt": dt,
        "instr": instr,
        "header": lchdulist[ratehdu].header.tostring(),
    }
    return res


def _rough_energies(channels, detector_id, mission, instrument, mode, epoch, fname):
    """Calculate approximate energies, or return ``None`` if it is not possible."""
    extension = get_own_record(mission, instrument, mode).get("energy_extension")
    if extension is not None:
        with fits_open_including_remote(fname) as hdulist:
            if extension in hdulist and len(hdulist[extension].data) > 0:
                table = hdulist[extension].data
                bounds = [np.array(table[col]) for col in ("CHANNEL", "E_MIN", "E_MAX")]
                return _find_channel_energies(np.asarray(channels), *bounds)
        warnings.warn(
            "The energies of the events were not calculated. "
            f"The {extension} extension, with the energies of the channels, is missing or empty."
        )
        return None
    try:
        func = get_rough_conversion_function(mission, instrument, epoch, mode)
    except ValueError:
        return None
    try:
        return func(channels, detector_id=detector_id)
    except ValueError as e:
        warnings.warn(f"The energies of the events were not calculated. {e}")
        return None


def _ephemeris_name(value):
    """Get the name of the JPL ephemeris from the ``PLEPHEM`` keyword of a FITS file.

    In rare cases, the keyword only contains the number of the ephemeris.

    Examples
    --------
    >>> _ephemeris_name("JPL-DE200")
    'de200'
    >>> _ephemeris_name("DE405 ")
    'de405'
    >>> _ephemeris_name(421)
    'de421'
    >>> _ephemeris_name("JPL-421")
    'de421'
    """
    name = str(value).strip().lower().removeprefix("jpl-")
    if name.isdigit():
        name = "de" + name
    return name


def load_events_and_gtis(
    fits_file,
    additional_columns=None,
    gtistring=None,
    gti_file=None,
    hduname=None,
    column=None,
):
    """Load event lists and GTIs from one or more files.

    Loads event list from HDU EVENTS of file fits_file, with Good Time
    intervals. Optionally, returns additional columns of data from the same
    HDU of the events.

    Parameters
    ----------
    fits_file : str

    Other parameters
    ----------------
    additional_columns: list of str, optional
        A list of keys corresponding to the additional columns to extract from
        the event HDU (ex.: ['PI', 'X'])
    gtistring : str
        Comma-separated list of accepted GTI extensions (default GTI,STDGTI),
        with or without appended integer number denoting the detector
    gti_file : str, default None
        External GTI file
    hduname : str or int, default 1
        Name of the HDU containing the event list
    column : str, default None
        The column containing the time values. If None, we use the name
        specified in the mission database, and if there is nothing there,
        "TIME"
    return_limits: bool, optional
        Return the TSTART and TSTOP keyword values

    Returns
    -------
    retvals : Object with the following attributes:
        ev_list : array-like
            Event times in Mission Epoch Time
        gti_list: [[gti0_0, gti0_1], [gti1_0, gti1_1], ...]
            GTIs in Mission Epoch Time
        additional_data: dict
            A dictionary, where each key is the one specified in additional_colums.
            The data are an array with the values of the specified column in the
            fits file.
        t_start : float
            Start time in Mission Epoch Time
        t_stop : float
            Stop time in Mission Epoch Time
        pi_list : array-like
            Raw Instrument energy channels
        cal_pi_list : array-like
            Calibrated PI channels (those that can be easily converted to energy
            values, regardless of the instrument setup.)
        energy_list : array-like
            Energy of each photon in keV (only for NuSTAR, NICER, XMM)
        instr : str
            Name of the instrument (e.g. EPIC-pn or FPMA)
        mission : str
            Name of the instrument (e.g. XMM or NuSTAR)
        mjdref : float
            MJD reference time for the mission
        header : str
            Full header of the FITS file, for debugging purposes
        detector_id : array-like, int
            Detector id for each photon (e.g. each of the CCDs composing XMM's or
            Chandra's instruments)
    """
    from astropy.io import fits as pf

    hdulist = pf.open(fits_file)
    probe_header = hdulist[0].header
    # Let's look for TELESCOP here. This is the most common keyword to be
    # found in well-behaved headers. If it is not in header 0, I take this key
    # and the remaining information from header 1.
    if "TELESCOP" not in probe_header:
        probe_header = hdulist[1].header
    info, mission, instr, mode = get_instrument_info_from_header(probe_header)

    mission_specific_processing = mission_specific_event_interpretation(mission, instr, mode)
    original_hdulist = hdulist
    if mission_specific_processing is not None:
        hdulist = mission_specific_processing(hdulist)

    if gtistring is None:
        gtistring = info.gti_extensions
    if hduname is None:
        hduname = info.events_extension

    if hduname not in hdulist:
        warnings.warn(f"HDU {hduname} not found. Trying first extension")
        hduname = 1

    datatable = hdulist[hduname].data
    header = hdulist[hduname].header

    ephem = timeref = timesys = None

    if "PLEPHEM" in header:
        ephem = _ephemeris_name(header["PLEPHEM"])
    if "TIMEREF" in header:
        timeref = header["TIMEREF"].strip().lower()
    if "TIMESYS" in header:
        timesys = header["TIMESYS"].strip().lower()

    if column is None:
        column = info.time_column
    ev_list = np.array(datatable.field(column), dtype=np.longdouble)

    detector_id = None
    ckey = info.detector_column
    if ckey != "NONE" and ckey in datatable.columns.names:
        detector_id = datatable.field(ckey)

    det_number = None if detector_id is None else list(set(detector_id))

    timedel = np.longdouble(0.0)
    if "TIMEDEL" in header:
        timedel = np.longdouble(header["TIMEDEL"])
    # TIMEZERO is a clock correction, and has to be added to all times, including the GTIs. See
    # "Where the numbers come from" in docs/instruments.rst.
    timezero = np.longdouble(0.0)
    if "TIMEZERO" in header:
        timezero = np.longdouble(header["TIMEZERO"])

    event_offset = timezero
    if "TIMEPIXR" in header:
        event_offset += (0.5 - np.longdouble(header["TIMEPIXR"])) * timedel

    ev_list += event_offset

    t_start = t_stop = np.longdouble(0.0)
    if len(ev_list) > 0:
        t_start = ev_list[0]
        t_stop = ev_list[-1]
    if "TSTART" in header:
        t_start = np.longdouble(header["TSTART"]) + timezero
    if "TSTOP" in header:
        t_stop = np.longdouble(header["TSTOP"]) + timezero

    mjdref = np.longdouble(high_precision_keyword_read(header, "MJDREF"))

    # Read and handle GTI extension
    accepted_gtistrings = gtistring.split(",")

    if gti_file is None:
        # Select first GTI with accepted name
        try:
            gti_list = get_gti_from_all_extensions(
                hdulist,
                accepted_gtistrings=accepted_gtistrings,
                det_numbers=det_number,
            )
            gti_list = gti_list + timezero
        except Exception as e:  # pragma: no cover
            warnings.warn(
                (
                    f"No valid GTI extensions found. \nError: {str(e)}\n"
                    "GTIs will be set to the entire time series."
                ),
                AstropyUserWarning,
            )
            gti_list = np.array([[t_start, t_stop]], dtype=np.longdouble)
    else:
        gti_list = load_gtis(gti_file, gtistring) + timezero

    pi_col = info.channel_column
    if additional_columns is None:
        additional_columns = [pi_col]
    if pi_col not in additional_columns:
        additional_columns.append(pi_col)
    # If data were already calibrated, use this!
    additional_data = _get_additional_data(datatable, additional_columns)
    if "energy" not in additional_columns:
        additional_data.update(_get_additional_data(datatable, ["energy"], warn_if_missing=False))
    del additional_columns

    original_hdulist.close()
    # Sort event list
    if not is_sorted(ev_list):
        warnings.warn("Warning: input data are not sorted. Sorting them for you.")
        order = np.argsort(ev_list)
        ev_list = ev_list[order]
        if detector_id is not None:
            detector_id = detector_id[order]

        additional_data = order_list_of_arrays(additional_data, order)

    pi = additional_data[pi_col].astype(np.float32)
    cal_pi = pi

    # EventReadOutput() is an empty class. We will assign a number of attributes to
    # it, like the arrival times of photons, the energies, and some information
    # from the header.
    returns = EventReadOutput()

    returns.ev_list = ev_list
    returns.gti_list = gti_list
    returns.pi_list = pi
    returns.cal_pi_list = cal_pi

    if "energy" in additional_data and np.any(additional_data["energy"] > 0.0):
        returns.energy_list = additional_data["energy"]
    else:
        returns.energy_list = _rough_energies(
            cal_pi, detector_id, mission, instr, mode, t_start / 86400 + mjdref, fits_file
        )
        if returns.energy_list is not None:
            logger.info(
                f"A default calibration was applied to the {mission} data. "
                "See io.rough_calibration for details. "
                "Use the `rmf_file` argument in `EventList.read`, or calibrate with "
                "`EventList.convert_pi_to_energy(rmf_file)`, if you want to apply a specific "
                "response matrix"
            )
    returns.instr = instr.lower()
    returns.mission = mission.lower()
    returns.mjdref = mjdref
    returns.header = header.tostring()
    returns.additional_data = additional_data
    returns.t_start = t_start
    returns.t_stop = t_stop
    returns.detector_id = detector_id
    returns.ephem = ephem
    returns.timeref = timeref
    returns.timesys = timesys

    return returns


class EventReadOutput:
    """Container for what :func:`load_events_and_gtis` reads out of a FITS file.

    It starts out empty: that function assigns the attributes it finds, such as the
    photon arrival times, the energies, and a few header keywords.
    """

    def __init__(self):
        pass


class MissionNotFoundError(ValueError):
    """No header of a FITS file contains the name of the mission."""


class FITSTimeseriesReader(object):
    """Read a FITS table of event times without loading the data into memory.

    Only the header and the GTIs are read when the object is created; the data stay
    on disk until they are asked for. A file too large to fit in memory can then be
    handed out in pieces -- by number of samples, by time interval, or by GTI list --
    each piece either written to a file of its own or returned as an ``output_class``
    object.
    """

    main_array_attr = "time"

    def __init__(
        self,
        fname,
        output_class=None,
        force_hduname=None,
        gti_file=None,
        gtistring=None,
        additional_columns=None,
        data_kind="events",
    ):
        self.fname = fname
        self._meta_attrs = []
        self.gtistring = gtistring
        self.output_class = output_class
        self.additional_columns = additional_columns
        if "EventList" in str(output_class) or data_kind.lower() in ["events", "times"]:
            self._initialize_header_events(fname, force_hduname=force_hduname)
        else:
            raise NotImplementedError(
                "Only events are supported by FITSTimeseriesReader at the moment. "
                f"{data_kind} is an unknown data kind."
            )
        self.data_kind = data_kind
        if additional_columns is None and self.detector_key != "NONE":
            additional_columns = [self.detector_key]
        elif self.detector_key != "NONE":
            additional_columns.append(self.detector_key)
        self.data_hdu = self.data_hdus[self.hduname]
        self.gti_file = gti_file
        self._read_gtis(self.gti_file)

    @property
    def time(self):
        return self[:].time

    def meta_attrs(self):
        return self._meta_attrs

    def _add_meta_attr(self, name, value):
        """Add a meta attribute to the object."""
        if name not in self._meta_attrs:
            self._meta_attrs.append(name)
        setattr(self, name, value)

    @property
    def exposure(self):
        """
        Return the total exposure of the time series, i.e. the sum of the GTIs.

        Returns
        -------
        total_exposure : float
            The total exposure of the time series, in seconds.
        """

        return get_total_gti_length(self.gti)

    def __getitem__(self, index):
        """Return an element or a slice of the object, e.g. ``ts[1]`` or ``ts[1:2]."""

        data = self.data_hdu.data[index]

        return self.transform_slice(data)

    def transform_slice(self, data):
        # Here there will be some logic to understand whether transfomring to events or something else

        if self.data_kind == "times":
            return data[self.time_column][:] + self.timezero
        if self.output_class is None:
            return data
        if self.data_kind == "events":
            return self._transform_slice_into_events(data)

    def _transform_slice_into_events(self, data):
        """Take a slice of data from a FITS event file and make it a StingrayTimeseries.

        Data taken from a FITS file will typically be a Numpy record array. This method
        tries to interpret the information contained in the record array based on what
        we know of the mission and the instrument. For sure, there will be a TIME column
        that will become the ``time`` array of the timeseries object. If there is a PI/PHA
        column, it will become the ``pi`` array, and if we know the conversion law for the mission,
        this will also be converted to energy. If there is an ENERGY column, it will directly
        be loaded into the energy column.
        Additional meta (e.g. GTIs, MJDREF, etc.) information will also be added to the object.

        Parameters
        ----------
        data : np.recarray
            The slice of data to transform

        Returns
        -------
        new_ts : any StingrayTimeseries subclass
            The transformed timeseries object. It will typically be an ``EventList`` object,
            but the user can change this by specifying the ``output_class`` parameter in the
            constructor of the reader.

        """
        columns = [self.time_column]
        for col in self.pi_column, self.energy_column:
            if col is not None:
                columns.append(col)
        new_ts = self.output_class()
        if self._mission_specific_processing is not None:
            data = self._mission_specific_processing(data, header=self.header, hduname=self.hduname)

        # Set the times
        setattr(
            new_ts,
            self.main_array_attr,
            data[self.time_column][:] + self.timezero,
        )
        # In some instruments, the energy depends on the detector
        detector_id = None
        if self.detector_key is not None and self.detector_key in data.dtype.names:
            detector_id = data[self.detector_key]

        has_pi = self.pi_column is not None and self.pi_column.lower() in [
            col.lower() for col in data.dtype.names
        ]
        if has_pi:
            new_ts.pi = data[self.pi_column]

        if self.energy_column in data.dtype.names:
            conversion = 1
            if (
                hasattr(data.columns[self.energy_column], "unit")
                and (unit := data.columns[self.energy_column].unit) is not None
            ):
                conversion = (1 * u.Unit(unit)).to(u.keV).value
            new_ts.energy = data[self.energy_column] * conversion
        elif has_pi:
            new_ts.energy = _rough_energies(
                new_ts.pi,
                detector_id,
                self.mission,
                self.instr,
                self.mode,
                None if self.t_start is None else self.t_start / 86400 + self.mjdref,
                self.fname,
            )

        det_numbers = None
        if detector_id is not None:
            new_ts.detector_id = detector_id
            det_numbers = list(set(new_ts.detector_id))
            self._read_gtis(self.gti_file, det_numbers=det_numbers)

        if self.additional_columns is not None:
            for col in self.additional_columns:
                if col == self.detector_key:
                    continue
                if col in data.dtype.names:
                    setattr(new_ts, col.replace(".", "_").lower(), data[col])

        for attr in self.meta_attrs():
            # Copy, or changing the GTIs of a slice would change those of the reader
            setattr(new_ts, attr, copy.copy(getattr(self, attr)))

        return new_ts

    def _initialize_header_events(self, fname, force_hduname=None):
        """Read the header of the FITS file and set the relevant attributes.

        When possibile, some mission-specific information is read from the keywords and
        extension names found in ``xselect.mdb``.

        Parameters
        ----------
        fname : str
            The name of the FITS file to read

        Other parameters
        ----------------
        force_hduname : str or int, default None
            If not None, the name of the HDU to read. If None, an extension called
            EVENTS or the first extension.
        """
        hdulist = fits_open_including_remote(fname)
        self.data_hdus = hdulist
        hdus = [hdulist[force_hduname]] if force_hduname else hdulist
        for hdu in hdus:
            if "TELESCOP" in hdu.header or "MISSION" in hdu.header:
                probe_header = hdu.header
                break
        else:
            hdulist.close()
            raise MissionNotFoundError(
                f"{fname} does not contain the name of the mission (keywords TELESCOP or MISSION)."
            )

        # We need the minimal information to read the mission database.
        # That is, the name of the mission/telescope, the instrument and,
        # if available, the observing mode.
        info, mission, instr, mode = get_instrument_info_from_header(probe_header)
        self._add_meta_attr("mission", mission)
        self._add_meta_attr(
            "_mission_specific_processing",
            mission_specific_event_interpretation(mission, instr, mode),
        )
        self._add_meta_attr("instr", instr)
        self._add_meta_attr("mode", mode)

        gtistring = self.gtistring

        if self.gtistring is None:
            gtistring = info.gti_extensions
        self._add_meta_attr("gtistring", gtistring)

        if force_hduname is None:
            hduname = info.events_extension
        else:
            hduname = force_hduname

        # If the EVENT/``force_hduname`` extension is not found, try the first extension
        # which is usually the one containing the data
        if hduname not in hdulist:
            warnings.warn(f"HDU {hduname} not found. Trying first extension")
            hduname = 1
        self._add_meta_attr("hduname", hduname)

        header = hdulist[hduname].header
        if "OBS_ID" in header:
            self._add_meta_attr("obsid", header["OBS_ID"])

        timedel = np.longdouble(0.0)
        if "TIMEDEL" in header:
            timedel = np.longdouble(header["TIMEDEL"])

        self._add_meta_attr("dt", timedel)

        # self.header has to be a string, for backwards compatibility and... for convenience!
        # No need to cope with dicts working badly with Netcdf, for example. The header
        # can be saved back and forth to files and be interpreted through
        # fits.Header.fromstring(self.header) when needed.
        self._add_meta_attr("header", hdulist[self.hduname].header.tostring())
        self._add_meta_attr("nphot", header["NAXIS2"])

        # These are the important keywords for timing.
        ephem = timeref = timesys = None
        if "PLEPHEM" in header:
            ephem = _ephemeris_name(header["PLEPHEM"])
        if "TIMEREF" in header:
            timeref = header["TIMEREF"].strip().lower()
        if "TIMESYS" in header:
            timesys = header["TIMESYS"].strip().lower()
        self._add_meta_attr("ephem", ephem)
        self._add_meta_attr("timeref", timeref)
        self._add_meta_attr("timesys", timesys)

        # TIMEZERO corrects event times, GTI boundaries, and observation start and stop times.
        # TIMEPIXR centers only event timestamps. See "The TIMEZERO clock correction"
        # in docs/instruments.rst.
        clock_offset = np.longdouble(0.0)
        if "TIMEZERO" in header:
            clock_offset = np.longdouble(header["TIMEZERO"])

        event_offset = clock_offset
        if "TIMEPIXR" in header:
            event_offset += (0.5 - np.longdouble(header["TIMEPIXR"])) * timedel

        t_start = t_stop = None
        if "TSTART" in header:
            t_start = np.longdouble(header["TSTART"]) + clock_offset
        if "TSTOP" in header:
            t_stop = np.longdouble(header["TSTOP"]) + clock_offset

        self._clock_offset = clock_offset
        self._add_meta_attr("timezero", event_offset)

        self._add_meta_attr("t_start", t_start)
        self._add_meta_attr("t_stop", t_stop)

        self._add_meta_attr("time_column", info.time_column)

        self._add_meta_attr("detector_key", info.detector_column)

        self._add_meta_attr("mjdref", np.longdouble(high_precision_keyword_read(header, "MJDREF")))

        # Try to get the information needed to calculate the event energy. We start from the
        # PI column
        default_pi_column = info.channel_column
        if isinstance(default_pi_column, str):
            default_pi_column = _case_insensitive_search_in_list(
                default_pi_column, hdulist[self.hduname].data.columns.names
            )

        self._add_meta_attr("pi_column", default_pi_column)

        # If a column named "energy" is found, we read it and assume the energy conversion
        # is already done.
        energy_column = _case_insensitive_search_in_list(
            "energy", hdulist[self.hduname].data.columns.names
        )
        self._add_meta_attr("energy_column", energy_column)

    def _read_gtis(self, gti_file=None, det_numbers=None):
        """Read GTIs from the FITS file."""
        # This is ugly, but if, e.g., we are reading XMM data, we *need* the
        # detector number to access GTIs.
        # So, here I'm reading a bunch of rows hoping that they represent the
        # detector number population
        if self.detector_key is not None:
            hdul = self.data_hdus
            data = hdul[self.hduname].data
            if self.detector_key in data.dtype.names:
                probe_vals = data[:100][self.detector_key]
                det_numbers = list(set(probe_vals))
            del hdul

        accepted_gtistrings = self.gtistring.split(",")
        gti_list = None

        if gti_file is not None:
            self._add_meta_attr("gti", load_gtis(gti_file, self.gtistring) + self._clock_offset)
            return

        # Select first GTI with accepted name
        try:
            gti_list = get_gti_from_all_extensions(
                self.fname,
                accepted_gtistrings=accepted_gtistrings,
                det_numbers=det_numbers,
            )
            gti_list = gti_list + self._clock_offset
        except Exception as e:  # pragma: no cover
            warnings.warn(
                (
                    f"No valid GTI extensions found. \nError: {str(e)}\n"
                    "GTIs will be set to the entire time series."
                ),
            )

        self._add_meta_attr("gti", gti_list)

    def _get_idx_from_time_range(self, start, stop):
        """Get the index of the times in the event list that fall within the given time range.

        Instead of reading all the data from the file and doing ``np.searchsorted``, which could
        easily fill up the memory, this function does a two-step procedure. It first uses
        ``self._trace_nphots_in_file`` to get a grid of times and their corresponding
        indices in the file. Then, it reads only the data that strictly include the requested time
        range, and on those data it performs a searchsorted operation. The final indices will be
        summed to the lower index of the data that was read.

        Parameters
        ----------
        start : float
            Start time of the interval
        stop : float
            Stop time of the interval

        Returns
        -------
        lower_edge : int
            Index of the first photon in the requested time range
        upper_edge : int
            Index of the last photon in the requested time range
        """
        time_edges, idx_edges = self._trace_nphots_in_file(
            nedges=int(self.exposure // (stop - start)) + 2
        )

        raw_min_idx = np.searchsorted(time_edges, start, side="left")
        raw_max_idx = np.searchsorted(time_edges, stop, side="right")

        raw_min_idx = max(0, raw_min_idx - 2)
        raw_max_idx = min(time_edges.size - 1, raw_max_idx + 2)

        raw_lower_edge = idx_edges[raw_min_idx]
        raw_upper_edge = idx_edges[raw_max_idx]

        assert start - time_edges[raw_min_idx] >= 0, (
            f"Start: {start}; {start - time_edges[raw_min_idx]} > 0"
        )
        assert time_edges[raw_max_idx] - stop >= 0, (
            f"Stop: {stop}; {time_edges[raw_max_idx] - stop} < 0"
        )

        with fits_open_including_remote(self.fname) as hdulist:
            filtered_times = hdulist[self.hduname].data[self.time_column][
                raw_lower_edge : raw_upper_edge + 1
            ]
            filtered_times = filtered_times + self.timezero
            # lower_edge = np.searchsorted(filtered_times, [start, stop])
            lower_edge, upper_edge = np.searchsorted(filtered_times, [start, stop])
            # Searchsorted will find the first number above stop. We want the last number below stop!
            upper_edge -= 1

        return lower_edge + raw_lower_edge, upper_edge + raw_lower_edge

    def apply_gti_lists(self, new_gti_lists, root_file_name=None, fmt=DEFAULT_FORMAT):
        """Split the event list into different files, each with a different GTI.

        Parameters
        ----------
        new_gti_lists : list of lists
            A list of lists of GTIs. Each sublist should contain a list of GTIs
            for a new file.

        Other Parameters
        ----------------
        root_file_name : str, default None
            The root name of the output files. The file name will be appended with
            "_00", "_01", etc.
            If None, a generator is returned instead of writing the files.
        fmt : str
            The format of the output files. Default is 'hdf5'.

        Returns
        -------
        output_files : list of str
            A list of the output file names.

        """

        if len(new_gti_lists[0]) == len(self.gti) and np.all(
            np.abs(np.asanyarray(new_gti_lists[0]).flatten() - self.gti.flatten()) < 1e-3
        ):
            ev = self[:]
            if root_file_name is None:
                yield ev
            else:
                output_file = root_file_name + f"_00." + fmt.lstrip(".")
                ev.write(output_file, fmt=fmt)
                yield output_file

        else:
            for i, gti in enumerate(new_gti_lists):
                if len(gti) == 0:
                    continue
                gti = np.asarray(gti)
                lower_edge, upper_edge = self._get_idx_from_time_range(gti[0, 0], gti[-1, 1])

                ev = self[lower_edge : upper_edge + 1]
                if hasattr(ev, "gti"):
                    ev.gti = gti

                if root_file_name is not None:
                    new_file = root_file_name + f"_{i:002d}." + fmt.lstrip(".")
                    logger.info(f"Writing {new_file}")
                    ev.write(new_file, fmt=fmt)
                    yield new_file
                else:
                    yield ev

    def _trace_nphots_in_file(self, nedges=1001):
        """Trace the number of photons as time advances in the file.

        This function traces the number of photons as time advances in the file.
        This is a way to quickly map the distribution of photons in time, without
        reading the entire file. This map can be useful to then access the wanted
        data without loading all the file in memory.

        Other Parameters
        ----------------
        nedges : int
            The number of time edges to trace. Default is 1001.

        Returns
        -------
        time_edges : np.ndarray
            The time edges
        idx_edges : np.ndarray
            The index edges
        """

        if hasattr(self, "_time_edges") and len(self._time_edges) >= nedges:
            return self._time_edges, self._idx_edges

        fname = self.fname

        with fits_open_including_remote(fname) as hdul:
            events = hdul[self.hduname]
            size = events.header["NAXIS2"]
            nedges = min(nedges, size // 10 + 2)

            time_edges = np.zeros(nedges, dtype=np.longdouble)
            idx_edges = np.zeros(nedges, dtype=int)
            for i, edge_idx in enumerate(np.linspace(0, size - 1, nedges).astype(int)):
                idx_edges[i] = edge_idx
                time_edges[i] = events.data[self.time_column][edge_idx] + self.timezero

            mingti, maxgti = np.min(self.gti), np.max(self.gti)
            if time_edges[0] > mingti:
                time_edges[0] = mingti
            if time_edges[-1] < maxgti:
                time_edges[-1] = maxgti

        self._time_edges, self._idx_edges = time_edges, idx_edges

        return time_edges, idx_edges

    def split_by_number_of_samples(self, nsamples, root_file_name=None, fmt=DEFAULT_FORMAT):
        """Split the event list into different files, each with approx. the given no. of photons.

        Parameters
        ----------
        nsamples : int
            The number of photons in each output file.

        Other Parameters
        ----------------
        root_file_name : str, default None
            The root name of the output files. The file name will be appended with
            "_00", "_01", etc.
            If None, a generator is returned instead of writing the files.
        fmt : str
            The format of the output files. Default is 'hdf5'.

        Returns
        -------
        output_files : list of str
            A list of the output file names.
        """
        n_intervals = int(np.rint(self.nphot / nsamples))
        exposure_per_interval = self.exposure / n_intervals
        new_gti_lists = split_gtis_by_exposure(self.gti, exposure_per_interval)

        return self.apply_gti_lists(new_gti_lists, root_file_name=root_file_name, fmt=fmt)

    def filter_at_time_intervals(
        self, time_intervals, root_file_name=None, fmt=DEFAULT_FORMAT, check_gtis=True
    ):
        """Filter the event list at the given time intervals.

        Parameters
        ----------
        time_intervals : 2-d float array
            List of time intervals of the form ``[[time0_0, time0_1], [time1_0, time1_1], ...]``
            Like all the times given by the reader, they include the ``TIMEZERO`` correction.

        Other Parameters
        ----------------
        root_file_name : str, default None
            The root name of the output files. The file name will be appended with
            "_00", "_01", etc.
            If None, a generator is returned instead of writing the files.
        fmt : str
            The format of the output files. Default is 'hdf5'.

        Returns
        -------
        output_files : list of str
            A list of the output file names.
        """
        if len(np.shape(time_intervals)) == 1:
            time_intervals = [time_intervals]
        if check_gtis:
            new_gti = [cross_two_gtis(self.gti, [t_int]) for t_int in time_intervals]
        else:
            new_gti = [np.asarray([t_int]) for t_int in time_intervals]
        return self.apply_gti_lists(new_gti, root_file_name=root_file_name, fmt=fmt)


def mkdir_p(path):  # pragma: no cover
    """Safe ``mkdir`` function

    Parameters
    ----------
    path : str
        The absolute path to the directory to be created
    """
    import os

    os.makedirs(path, exist_ok=True)


def read_header_key(fits_file, key, hdu=1):
    """Read the header key key from HDU hdu of the file ``fits_file``.

    Parameters
    ----------
    fits_file: str
        The file name and absolute path to the event file.

    key: str
        The keyword to be read

    Other Parameters
    ----------------
    hdu : int
        Index of the HDU extension from which the header key to be read.

    Returns
    -------
    value : object
        The value stored under ``key`` in ``fits_file``
    """

    hdulist = fits_open_including_remote(fits_file, ignore_missing_end=True)
    try:
        value = hdulist[hdu].header[key]
    except KeyError:  # pragma: no cover
        value = ""
    hdulist.close()
    return value


def ref_mjd(fits_file, hdu=1):
    """Read ``MJDREFF``, ``MJDREFI`` or, if failed, ``MJDREF``, from the FITS header.

    Parameters
    ----------
    fits_file : str
        The file name and absolute path to the event file.

    Other Parameters
    ----------------
    hdu : int
        Index of the HDU extension from which the header key to be read.

    Returns
    -------
    mjdref : numpy.longdouble
        the reference MJD
    """

    if isinstance(fits_file, Iterable) and not is_string(fits_file):  # pragma: no cover
        fits_file = fits_file[0]
        logger.info("opening %s" % fits_file)

    hdulist = fits_open_including_remote(fits_file, ignore_missing_end=True)

    ref_mjd_val = high_precision_keyword_read(hdulist[hdu].header, "MJDREF")

    hdulist.close()
    return ref_mjd_val


def common_name(str1, str2, default="common"):
    """Strip two strings of the letters not in common.

    Filenames must be of same length and only differ by a few letters.

    Parameters
    ----------
    str1 : str
    str2 : str

    Other Parameters
    ----------------
    default : str
        The string to return if ``common_str`` is empty

    Returns
    -------
    common_str : str
        A string containing the parts of the two names in common

    """
    if not len(str1) == len(str2):
        return default
    common_str = ""
    # Extract the MP root of the name (in case they're event files)

    for i, letter in enumerate(str1):
        if str2[i] == letter:
            common_str += letter
    # Remove leading and trailing underscores and dashes
    common_str = common_str.rstrip("_").rstrip("-")
    common_str = common_str.lstrip("_").lstrip("-")
    if common_str == "":
        common_str = default
    logger.debug("common_name: %s %s -> %s" % (str1, str2, common_str))
    return common_str


def split_numbers(number, shift=0):
    """
    Split high precision number(s) into doubles.

    You can specify the number of shifts to move the decimal point.

    Parameters
    ----------
    number: long double
        The input high precision number which is to be split

    Other parameters
    ----------------
    shift: integer
        Move the cut by ``shift`` decimal points to the right (left if negative)

    Returns
    -------
    number_I: double
        First part of high precision number

    number_F: double
        Second part of high precision number

    Examples
    --------
    >>> n = 12.34
    >>> i, f = split_numbers(n)
    >>> assert i == 12
    >>> assert np.isclose(f, 0.34)
    >>> assert np.allclose(split_numbers(n, 2), (12.34, 0.0))
    >>> assert np.allclose(split_numbers(n, -1), (10.0, 2.34))
    """
    if isinstance(number, Iterable):
        number = np.asanyarray(number)
        number *= 10**shift
        mods = [math.modf(n) for n in number]
        number_F = [f for f, _ in mods]
        number_I = [i for _, i in mods]
    else:
        number *= 10**shift
        number_F, number_I = math.modf(number)

    return np.double(number_I) / 10**shift, np.double(number_F) / 10**shift


def savefig(filename, **kwargs):
    """
    Save a figure plotted by ``matplotlib``.

    Note : This function is supposed to be used after the ``plot``
    function. Otherwise it will save a blank image with no plot.

    Parameters
    ----------
    filename : str
        The name of the image file. Extension must be specified in the
        file name. For example filename with ``.png`` extension will give a
        rasterized image while ``.pdf`` extension will give a vectorized
        output.

    kwargs : keyword arguments
        Keyword arguments to be passed to ``savefig`` function of
        ``matplotlib.pyplot``. For example use ``bbox_inches='tight'`` to
        remove the undesirable whitespace around the image.
    """
    import matplotlib.pyplot as plt

    if not plt.fignum_exists(1):
        utils.simon(
            "use ``plot`` function to plot the image first and "
            "then use ``savefig`` to save the figure."
        )

    plt.savefig(filename, **kwargs)


def _can_serialize_meta(probe_file: str, fmt: str) -> bool:
    """
    Try to save a table with meta to be serialized, and if it doesn't work, catch the exception.
    If the exception is related to serialization, return False (otherwise just raise it, this
    would mean there are larger problems that need to be solved). In this case, also warn that
    probably part of the data will not be saved.

    If no exception is raised, return True.

    Parameters
    ----------
    probe_file : str
        The name of the file to be used for probing
    fmt : str
        The format to be used for probing, in the ``format`` argument of ``Table.write``

    Returns
    -------
    yes_it_can : bool
        Whether the format can serialize the metadata
    """
    from astropy.table import Table

    try:
        Table({"a": [3]}).write(
            probe_file,
            overwrite=True,
            format=fmt,
            serialize_meta=True,
            **_table_write_kwargs(probe_file, fmt),
        )

        os.unlink(probe_file)
        yes_it_can = True
    except TypeError as e:
        if "serialize_meta" not in str(e):  # pragma: no cover
            raise
        warnings.warn(
            f"{fmt} output does not serialize the metadata at the moment. "
            "Some attributes will be lost."
        )
        yes_it_can = False
    return yes_it_can


def run_flx2xsp(infile, outroot):
    """Wrapper around the HEASOFT tool ``ftflx2xsp``.

    Converts a spectrum in text format to Xspec format.

    Parameters
    ----------
    infile: str
        The name of the input file, containing the spectrum in text format. The file should have
        four columns: the lower energy of the bin, the higher energy of the bin, the power in the bin and the error on the power in the bin.
    outroot: str
        The root name of the output files. The file name will be appended with
        ".pha" and ".rsp" for the different files that will be created. The output files will be in Xspec format.

    Raises
    ------
    RuntimeError
        If the ``ftflx2xsp`` tool is not found in the system PATH.
    """
    if shutil.which("ftflx2xsp") is None:
        raise RuntimeError("You need to install and initialize HEASOFT to save in Xspec format")

    sp.check_call(f"ftflx2xsp {infile} {outroot}.pha {outroot}.rsp".split())


def save_as_xspec(x, dx, y, yerr, outroot, header_keywords=None):
    """Save generic spectra in a format readable to FTOOLS and Xspec.

    Parameters
    ----------
    x: float array
        The energies/frequencies of the spectrum
    dx: float or float array
        The width of the energy/frequency bins. If a scalar is given,
        it is interpreted as a constant bin width for all values in ``x``.
    y: float array
        The flux/power density (i.e. per unit energy/frequency) in each bin. It is multiplied
        by ``dx`` before saving, because XSPEC works with the total in each bin.
    yerr: float array
        The error on the flux/power density in each bin
    outroot: str
        The root name of the output files. The file name will be appended with
        ".txt", ".pha" and ".rsp" for the different files that will be created
    header_keywords: dict, optional
        A dictionary of header keywords to be added to the PHA file.

    Notes
    -----
    Uses method described by Ingram and Done in Appendix A of
    `this paper <https://arxiv.org/pdf/1108.0789>`__

    Raises
    ------
    RuntimeError
        If the ``ftflx2xsp`` tool is not found in the system PATH (HEASOFT not
        installed or not initialized).
    """

    flo = x - dx / 2
    fhi = x + dx / 2
    power = y * dx
    power_err = yerr * dx
    outname = outroot + ".txt"

    logger.info(f"Saving spectrum in {outname}")
    np.savetxt(outname, np.transpose([flo, fhi, power, power_err]))
    logger.info(f"Converting {outname} to Xspec format")
    run_flx2xsp(outname, outroot)
    if header_keywords is not None:
        with fits_open_including_remote(outroot + ".pha", mode="update") as hdul:
            for key, value in header_keywords.items():
                hdul[1].header[key] = value
            hdul.flush()
