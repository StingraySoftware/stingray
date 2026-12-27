"""Functions for the Chandra mission."""

__all__ = ["hrc_calibration_func"]


def hrc_calibration_func(instrument, epoch):
    """Refuse to calculate the energies of Chandra/HRC events.

    The energy resolution of the HRC is so poor that its channels do not measure the energy of the
    photons (Chandra Proposers' Observatory Guide, section 7.7,
    https://cxc.cfa.harvard.edu/proposer/POG/html/chap7.html). See "Where the numbers come from" in
    ``docs/instruments.rst``.

    Parameters
    ----------
    instrument : str
        The name of the instrument. It is not used.
    epoch : float
        The date of the observation (MJD). It is not used.

    Returns
    -------
    func : function
        A function that always raises a ``ValueError``, so that events are loaded without energies.
    """

    def func(channel, **kwargs):
        raise ValueError("The channels of Chandra/HRC do not measure the energy of the photons.")

    return func
