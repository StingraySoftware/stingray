"""Records describing missions and instruments, read from configuration files.

The records shipped with Stingray are in ``stingray/datasets/instruments.toml``. Users can
add their own, or change the existing ones, with :func:`load_instrument_file` or by listing
their files in the environment variable ``STINGRAY_INSTRUMENTS``.
"""

import copy
import difflib
import importlib
import os
import tomllib
from collections.abc import Callable
from dataclasses import dataclass

from ..loggingconfig import setup_logger

__all__ = ["InstrumentInfo", "load_instrument_file", "reset_instrument_records"]

logger = setup_logger()

BUILTIN_FILE = os.path.join(os.path.dirname(__file__), "..", "datasets", "instruments.toml")
ENVIRONMENT_VARIABLE = "STINGRAY_INSTRUMENTS"

# Names used in the records, and the corresponding names in ``xselect.mdb``
XSELECT_KEYS = {
    "time_column": "time",
    "events_extension": "events",
    "gti_extensions": "gti",
    "channel_column": "ecol",
    "detector_column": "ccol",
    "instrument_keyword": "instkey",
    "mode_keyword": "dmodekey",
}
NUMBER_KEYS = ("n_channels",)
LINEAR_KEYS = ("kev_per_channel", "energy_offset_kev", "first_channel")
FUNCTION_KEYS = ("energy_function", "event_function")
# Alternative ways to calculate the energy: only one can be used
ENERGY_KEYS = ("kev_per_channel", "energy_function", "energy_extension")
LIST_KEYS = ("aliases", "gti_extensions")
ALL_KEYS = (
    "aliases",
    *XSELECT_KEYS,
    *NUMBER_KEYS,
    *LINEAR_KEYS,
    *FUNCTION_KEYS,
    "energy_extension",
)

# Filled the first time that a record is needed
_records = None
_aliases = None


@dataclass(frozen=True)
class InstrumentInfo:
    """What is needed to read the events of an instrument.

    Attributes
    ----------
    mission, instrument, mode : str
        Names, in lower case. Instrument and mode can be ``None``.
    known : bool
        Whether the mission is in our records or in the HEASARC database.
    time_column, channel_column, detector_column : str
        Columns with the times, the energy channels and the detector numbers.
        ``detector_column`` is ``"NONE"`` if there is no such column.
    events_extension : str
        Extension of the FITS file containing the events.
    gti_extensions : str
        Extensions that can contain the good time intervals, separated by commas.
    kev_per_channel, energy_offset_kev, first_channel : float
        The energy in keV is
        ``energy_offset_kev + kev_per_channel * (channel - first_channel)``, the center of the
        channel. If ``energy_offset_kev`` is ``None``, the first channel starts at 0 keV, and
        so its center is at half the width of a channel.
        ``kev_per_channel`` is ``None`` if there is no such relation.
    energy_function : str
        For more complicated conversions, a function written as ``"module:function"``.
    energy_extension : str
        If the energies of the channels are in the event file, the extension containing them.
    """

    mission: str
    instrument: str | None = None
    mode: str | None = None
    known: bool = True
    time_column: str = "TIME"
    events_extension: str = "EVENTS"
    gti_extensions: str = "GTI,STDGTI"
    channel_column: str = "PI"
    detector_column: str = "NONE"
    kev_per_channel: float | None = None
    energy_offset_kev: float | None = None
    first_channel: float = 0
    energy_function: str | None = None
    energy_extension: str | None = None

    def get_energy_converter(self, epoch=None) -> Callable:
        """Get the function that converts channels to the energies of their centers, in keV.

        Parameters
        ----------
        epoch : float
            Date of the observation (MJD), for the instruments whose conversion changes in time.

        Returns
        -------
        func : function
            Function of the channel. It also accepts keyword arguments such as ``detector_id``,
            that are ignored if the conversion does not need them.
        """
        if self.energy_function is not None:
            return import_function(self.energy_function)(self.instrument, epoch)
        if self.energy_extension is not None:
            raise ValueError(
                f"The energies of {self.mission} channels are in the {self.energy_extension} "
                "extension of each event file"
            )
        if self.kev_per_channel is None:
            raise ValueError(f"No energy conversion is known for mission {self.mission}")

        offset = self.energy_offset_kev
        if offset is None:
            offset = self.kev_per_channel / 2

        def convert(channel, **kwargs):
            if self.first_channel != 0:
                channel = channel - self.first_channel
            return channel * self.kev_per_channel + offset

        return convert


def import_function(name):
    """Import a function from its name, written as ``"module:function"``.

    Examples
    --------
    >>> import_function("math:sqrt")(4)
    2.0
    """
    module, function = name.split(":")
    return getattr(importlib.import_module(module), function)


def _check_value(key, value, where):
    """Raise an error if the value of a key is not of the right kind."""
    if key not in ALL_KEYS:
        message = f"Unknown key {key!r} in {where}."
        close = difflib.get_close_matches(key, ALL_KEYS, n=1)
        if close:
            message += f" Did you mean {close[0]!r}?"
        else:
            message += f" The valid keys are: {', '.join(ALL_KEYS)}"
        raise ValueError(message)
    if key in (*NUMBER_KEYS, *LINEAR_KEYS):
        valid, kind = isinstance(value, (int, float)) and not isinstance(value, bool), "a number"
    elif key in LIST_KEYS:
        valid = isinstance(value, list) and value and all(isinstance(v, str) for v in value)
        kind = "a list of names"
    elif key in FUNCTION_KEYS:
        valid = isinstance(value, str) and len(value.split(":")) == 2 and all(value.split(":"))
        kind = "text like 'module:function'"
    else:
        valid, kind = isinstance(value, str), "text"
    if not valid:
        raise ValueError(f"{key!r} in {where} should be {kind}, not {value!r}")


def _check_table(table, names, fname):
    """Check a table of a configuration file, and return it with lower-case names."""
    where = f"[{'.'.join(names)}] of {fname}"
    if not isinstance(table, dict):
        raise ValueError(f"{names[-1]!r} in {fname} should be a table, like [{names[-1]}]")
    if len(names) > 3:
        raise ValueError(f"Too many levels in {where}: use [mission.instrument.mode] at most")
    checked = {}
    for key, value in table.items():
        if isinstance(value, dict):
            checked[key.lower()] = _check_table(value, [*names, key], fname)
            continue
        _check_value(key, value, where)
        if key == "aliases" and len(names) > 1:
            raise ValueError(f"'aliases' in {where} is only allowed in the table of a mission")
        checked[key] = value
    linear = [key for key in LINEAR_KEYS if key in table][:1]
    used = linear + [key for key in ("energy_function", "energy_extension") if key in table]
    if len(used) > 1:
        raise ValueError(f"{where} has both {used[0]!r} and {used[1]!r}: choose one")
    return checked


def _merge(old, new):
    """Update a table with another one, in place.

    The keys giving the energy are replaced together, because an offset makes no sense with
    the channel width of another conversion.

    Examples
    --------
    >>> old = {"kev_per_channel": 2, "energy_offset_kev": 1, "time_column": "T"}
    >>> _merge(old, {"kev_per_channel": 3})
    {'time_column': 'T', 'kev_per_channel': 3}
    """
    if any(key in new for key in ENERGY_KEYS):
        for key in (*LINEAR_KEYS, *ENERGY_KEYS):
            old.pop(key, None)
    for key, value in new.items():
        if isinstance(value, dict):
            _merge(old.setdefault(key, {}), value)
        else:
            old[key] = value
    return old


def _add_file(fname, records, aliases):
    """Add the content of a configuration file to ``records`` and ``aliases``."""
    with open(fname, "rb") as fobj:
        try:
            content = tomllib.load(fobj)
        except tomllib.TOMLDecodeError as e:
            raise ValueError(f"{fname} is not a valid TOML file: {e}") from e
    for name, table in content.items():
        table = _check_table(table, [name], fname)
        mission = aliases.get(name.lower(), name.lower())
        for alias in table.pop("aliases", []):
            aliases[alias.lower()] = mission
        _merge(records.setdefault(mission, {}), table)


def _get_records():
    """Get all records and aliases, reading the files the first time."""
    global _records, _aliases
    if _records is None:
        records, aliases = {}, {}
        user_files = os.getenv(ENVIRONMENT_VARIABLE, "").split(os.pathsep)
        for fname in [BUILTIN_FILE, *filter(None, user_files)]:
            _add_file(os.path.expanduser(fname), records, aliases)
        _records, _aliases = records, aliases
    return _records, _aliases


def load_instrument_file(fname):
    """Add missions and instruments from a configuration file, or change the known ones.

    The file only needs to contain what is new. It is valid until Python is closed. To load a
    file every time, write its name in the environment variable ``STINGRAY_INSTRUMENTS``.

    Parameters
    ----------
    fname : str
        Name of the file, in TOML format. The valid keys are described in the documentation.

    Examples
    --------
    >>> import os, tempfile
    >>> from stingray.mission_support import get_rough_conversion_function
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     fname = os.path.join(folder, "my_missions.toml")
    ...     with open(fname, "w") as fobj:
    ...         _ = fobj.write("[mymission]\\nkev_per_channel = 0.5")
    ...     load_instrument_file(fname)
    >>> get_rough_conversion_function("MyMission")(4)
    2.25
    >>> reset_instrument_records()
    """
    global _records, _aliases
    # Work on copies, so that a mistake in the file leaves everything as it was.
    records, aliases = copy.deepcopy(_get_records())
    _add_file(fname, records, aliases)
    _records, _aliases = records, aliases
    logger.info(f"Loaded instrument records from {fname}")


def reset_instrument_records():
    """Forget the files loaded with :func:`load_instrument_file`."""
    global _records, _aliases
    _records = _aliases = None


def resolve_alias(mission):
    """Get the main name of a mission, in lower case.

    Examples
    --------
    >>> resolve_alias("Chandra")
    'axaf'
    """
    return _get_records()[1].get(mission.lower(), mission.lower())


def get_recorded_missions():
    """Get the main names of all missions in our records, in lower case."""
    return set(_get_records()[0])


def get_own_record(mission, instrument=None, mode=None):
    """Get our record, joining the tables of the mission, the instrument and the mode."""
    table = _get_records()[0].get(resolve_alias(mission), {})
    record = {}
    for name in (instrument, mode, None):
        _merge(record, {k: v for k, v in table.items() if not isinstance(v, dict)})
        if name is None:
            break
        table = table.get(name.lower(), {})
    return record


def add_records_to_xselect(info, mission):
    """Add our record of a mission to its entry in the HEASARC database, in place."""

    def add(entry, table):
        names = {name.lower(): name for name in entry}
        for key, value in table.items():
            if isinstance(value, dict):
                add(entry.setdefault(names.get(key, key.upper()), {}), value)
            elif key in XSELECT_KEYS:
                entry[XSELECT_KEYS[key]] = ",".join(value) if isinstance(value, list) else value

    add(info, _get_records()[0].get(resolve_alias(mission), {}))
    return info
