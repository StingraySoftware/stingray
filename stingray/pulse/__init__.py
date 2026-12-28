# Licensed under MIT license - see LICENSE.rst

from stingray.pulse.pulsar import *
from stingray.pulse.search import *
from stingray.pulse.modeling import *


# PINT takes about one second to import, and only a few functions need it. So, these
# names are created the first time that some code asks for one of them.
_PINT_NAMES = ("HAS_PINT", "get_model", "toa")


def __getattr__(name):
    """Import PINT the first time that one of ``_PINT_NAMES`` is requested.

    Python calls this function only for names that are not in the module yet.
    """
    if name not in _PINT_NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    # A real import, not just a search for the package: the package for physical
    # units called Pint is also imported as ``pint``.
    try:
        import pint.toa as toa
        from pint.models import get_model

        has_pint = True
    except ImportError:
        has_pint = False
        get_model = toa = None

    globals().update(HAS_PINT=has_pint, get_model=get_model, toa=toa)
    return globals()[name]
