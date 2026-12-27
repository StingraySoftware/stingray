"""This module contains functions to interpret data from different missions.

The key functions are:

- `get_instrument_info`: Get all that is needed to read the events of an instrument.
- `read_mission_info`: Search the relevant information about a mission in xselect.mdb.
- `get_rough_conversion_function`: Get a rough PI-Energy conversion function for a mission.
- `mission_specific_event_interpretation`: Get the mission-specific FITS interpretation
  function. This function will take a FITS :class:`astropy.io.fits.HDUList` object and
  return a modified copy that is easier to read into Stingray.
- `rough_calibration` (obsolete): Make a rough conversion between PI channel and energy.

Whenever a given mission needs complicate processing, its functions can be made available
for specific missions in their own separate modules. For example, the RXTE mission has its
own module, ``rxte.py``, which contains functions to interpret RXTE data.

The facts about each instrument (columns, channel width, special functions...) are in
``stingray/datasets/instruments.toml``; see :mod:`stingray.mission_support.instruments`.
"""

import os
import warnings

from ..utils import make_dictionary_lowercase
from .instruments import (
    ENERGY_KEYS,
    LINEAR_KEYS,
    InstrumentInfo,
    add_records_to_xselect,
    get_own_record,
    get_recorded_missions,
    import_function,
    resolve_alias,
)

__all__ = [
    "get_instrument_info",
    "get_instrument_info_from_header",
    "get_key_from_mission_info",
    "rough_calibration",
    "read_mission_info",
    "get_rough_conversion_function",
    "mission_specific_event_interpretation",
]


def rough_calibration(pis, mission):
    """Make a rough conversion between PI channel and energy of its center.

    Only works for the missions whose energy is proportional to the channel, plus a constant.

    Parameters
    ----------
    pis: float or array of floats
        PI channels in data
    mission: str
        Mission name

    Returns
    -------
    energies : float or array of floats
        Energy values

    Examples
    --------
    >>> rough_calibration(0, 'nustar')
    1.62
    >>> rough_calibration(0.0, 'ixpe')
    0.02
    >>> # It's case-insensitive
    >>> rough_calibration(1200, 'XMm')
    1.2005
    >>> rough_calibration(10, 'asDf')
    Traceback (most recent call last):
        ...
    ValueError: Mission asdf not recognized
    >>> rough_calibration(100, 'nicer')
    1.005
    """
    info = InstrumentInfo(mission=mission.lower(), **_energy_settings(mission))
    if info.kev_per_channel is None:
        raise ValueError(f"Mission {mission.lower()} not recognized")
    return info.get_energy_converter()(pis)


def _energy_settings(mission, instrument=None, mode=None):
    """Get the part of our record that describes the energy conversion."""
    keys = (*LINEAR_KEYS, *ENERGY_KEYS)
    record = get_own_record(mission, instrument, mode)
    return {key: record[key] for key in keys if key in record}


def read_mission_info(mission=None):
    """Search the relevant information about a mission in xselect.mdb.

    The records in our configuration files are added to those of the HEASARC database.

    Parameters
    ----------
    mission : str
        Mission name, in upper or lower case. If ``None``, read all missions.

    Returns
    -------
    info : dict
        Nested dictionary, to be read with :func:`get_key_from_mission_info`. It is empty if
        the mission is unknown.
    """
    curdir = os.path.abspath(os.path.dirname(__file__))
    fname = os.path.join(curdir, "..", "datasets", "xselect.mdb")

    # If HEADAS is defined, search for the most up-to-date version of the
    # mission database
    if os.getenv("HEADAS"):
        hea_fname = os.path.join(os.getenv("HEADAS"), "bin", "xselect.mdb")
        if os.path.exists(hea_fname):
            fname = hea_fname
    if mission is not None:
        mission = resolve_alias(mission)

    db = {}
    with open(fname) as fobj:
        for line in fobj.readlines():
            line = line.strip()
            if line.startswith("!") or line == "":
                continue
            allvals = line.split()
            string = allvals[0]
            value = allvals[1:]
            if len(value) == 1:
                value = value[0]

            data = string.split(":")[:]
            if mission is None:
                if data[0] not in db:
                    db[data[0]] = {}
                previous_db_step = db[data[0]]
            elif data[0].lower() != mission:
                continue
            else:
                previous_db_step = db
            data = data[1:]
            for key in data[:-1]:
                if key not in previous_db_step:
                    previous_db_step[key] = {}
                previous_db_step = previous_db_step[key]
            previous_db_step[data[-1]] = value
    if mission is not None:
        return add_records_to_xselect(db, mission)
    for name in get_recorded_missions() - {resolve_alias(name) for name in db}:
        db[name.upper()] = {}
    for name, info in db.items():
        add_records_to_xselect(info, name)
    return db


def get_key_from_mission_info(info, key, default, inst=None, mode=None):
    """Get the name of a header key or table column from the mission database.

    Many entries in the mission database have default values that can be
    altered for specific instruments or observing modes. Here, if there is a
    definition for a given instrument and mode, we take that, otherwise we use
    the default).

    Parameters
    ----------
    info : dict
        Nested dictionary containing all the information for a given mission.
        It can be nested, e.g. contain some info for a given instrument, and
        for each observing mode of that instrument.
    key : str
        The key to read from the info dictionary
    default : object
        The default value. It can be of any type, depending on the expected
        type for the entry.

    Other parameters
    ----------------
    inst : str
        Instrument
    mode : str
        Observing mode

    Returns
    -------
    retval : object
        The wanted entry from the info dictionary

    Examples
    --------
    >>> info = {'ecol': 'PI', "A": {"ecol": "BLA"}, "C": {"M1": {"ecol": "X"}}}
    >>> get_key_from_mission_info(info, "ecol", "BU", inst="A", mode=None)
    'BLA'
    >>> get_key_from_mission_info(info, "ecol", "BU", inst="B", mode=None)
    'PI'
    >>> get_key_from_mission_info(info, "ecol", "BU", inst="A", mode="M1")
    'BLA'
    >>> get_key_from_mission_info(info, "ecol", "BU", inst="C", mode="M1")
    'X'
    >>> get_key_from_mission_info(info, "ghghg", "BU", inst="C", mode="M1")
    'BU'
    """
    filt_info = make_dictionary_lowercase(info, recursive=True)
    key = key.lower()
    if inst is not None:
        inst = inst.lower()
        if inst in filt_info:
            filt_info.update(filt_info[inst])
            filt_info.pop(inst)
    if mode is not None:
        mode = mode.lower()
        if mode in filt_info:
            filt_info.update(filt_info[mode])
            filt_info.pop(mode)

    if key in filt_info:
        return filt_info[key]
    return default


def get_instrument_info(mission, instrument=None, mode=None):
    """Get all that is needed to read the events of an instrument.

    The information comes from our configuration files and from the HEASARC database
    (``xselect.mdb``). The most specific entry wins: first the observing mode, then the
    instrument, then the mission. If both sources have it, ours wins.

    Parameters
    ----------
    mission : str
        Mission name, in upper or lower case

    Other parameters
    ----------------
    instrument : str
        Instrument
    mode : str
        Observing mode

    Returns
    -------
    info : :class:`stingray.mission_support.instruments.InstrumentInfo`
        The description of the instrument

    Examples
    --------
    >>> info = get_instrument_info("NuSTAR", "FPMA")
    >>> info.channel_column
    'PI'
    >>> info.get_energy_converter()(0)
    1.62
    """
    return _get_instrument_info(read_mission_info(mission), mission, instrument, mode)


def _get_instrument_info(db, mission, instrument, mode):
    """Do the job of :func:`get_instrument_info`, with the output of :func:`read_mission_info`."""
    settings = _energy_settings(mission, instrument, mode)
    if not db and not settings:
        warnings.warn(
            f"Mission {mission} is unknown: using standard names for columns and extensions, "
            "and no energy conversion. You can describe it in a file, see "
            "`stingray.mission_support.load_instrument_file`."
        )

    def get(key, default):
        return get_key_from_mission_info(db, key, default, instrument, mode)

    return InstrumentInfo(
        mission=resolve_alias(mission),
        instrument=None if instrument is None else instrument.lower(),
        mode=None if mode is None else mode.lower(),
        known=bool(db or settings),
        time_column=get("time", "TIME"),
        events_extension=get("events", "EVENTS"),
        gti_extensions=get("gti", "GTI,STDGTI"),
        channel_column=get("ecol", "PI"),
        detector_column=get("ccol", "NONE"),
        **settings,
    )


def get_instrument_info_from_header(header):
    """Find mission, instrument and mode in a FITS header, and get their description.

    Parameters
    ----------
    header : :class:`astropy.io.fits.Header`
        Header containing the keyword ``MISSION`` or ``TELESCOP``

    Returns
    -------
    info : :class:`stingray.mission_support.instruments.InstrumentInfo`
        The description of the instrument
    mission, instrument, mode : str
        The names as written in the header, with the mission in lower case. Instrument and mode
        are ``None`` if they are not in the header.
    """
    mission_key = "MISSION" if "MISSION" in header else "TELESCOP"
    mission = header[mission_key].lower()

    # The keywords containing the instrument and the mode depend on the mission
    db = read_mission_info(mission)
    instrument = mode = None
    instkey = get_key_from_mission_info(db, "instkey", "INSTRUME")
    if instkey in header:
        instrument = header[instkey].strip()
    modekey = get_key_from_mission_info(db, "dmodekey", None, instrument)
    if modekey is not None and modekey in header:
        mode = header[modekey].strip()

    return _get_instrument_info(db, mission, instrument, mode), mission, instrument, mode


def get_rough_conversion_function(mission, instrument=None, epoch=None, mode=None):
    """Get a rough PI-Energy conversion function for a mission.

    The function should accept a PI channel and return the energy of its center.
    Additional keyword arguments (e.g. epoch, detector) can be passed to the function.

    Parameters
    ----------
    mission : str
        Mission name
    instrument : str
        Instrument onboard the mission
    epoch : float
        Epoch of the observation in MJD (important for missions updating their calibration).
    mode : str
        Observing mode of the instrument

    Returns
    -------
    function
        Conversion function
    """
    settings = _energy_settings(mission, instrument, mode)
    if not settings:
        raise ValueError(f"Mission {mission.lower()} not recognized")
    info = InstrumentInfo(mission=mission.lower(), instrument=instrument, **settings)
    return info.get_energy_converter(epoch)


def mission_specific_event_interpretation(mission, instrument=None, mode=None):
    """Get the mission-specific FITS interpretation function.

    This function will read a file name or a FITS :class:`astropy.io.fits.HDUList`
    object and return a modified copy (see, e.g., :func:`~stingray.mission_support.rxte.rxte_pca_event_file_interpretation` for an
    example)

    Parameters
    ----------
    mission : str
        Mission name
    instrument : str
        Instrument onboard the mission
    mode : str
        Observing mode of the instrument

    Returns
    -------
    function
        Interpretation function, or ``None`` if the files need none
    """

    name = get_own_record(mission, instrument, mode).get("event_function")
    return None if name is None else import_function(name)
