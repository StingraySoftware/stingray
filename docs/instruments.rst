.. _instruments:

Using data from other missions
******************************

An event file is a table with one row per photon. To read it, Stingray has to know which
column contains the arrival times, which one contains the energy *channel* (an integer number
measured by the detector, that grows with the energy of the photon), and how to transform the
channel into an energy in keV.

For most X-ray missions the names of the columns come from a database maintained by HEASARC, the
NASA archive for high-energy astrophysics. For some, Stingray also knows how to calculate the
energy. If your mission is missing, you can describe it in a small text file.

Describing a mission
====================

Let us say that the satellite *ObscureX* has two cameras, and that this is ``my_missions.toml``:

.. code-block:: toml

    [obscurex]
    time_column = "T"
    events_extension = "PHOTONS"
    gti_extensions = ["GOODT", "GTI"]
    channel_column = "CHAN"
    instrument_keyword = "CAMERA"
    kev_per_channel = 0.5
    energy_offset_kev = 1.0

    # The second camera has narrower channels, and they start from 1
    [obscurex.cam2]
    kev_per_channel = 0.25
    first_channel = 1

The name between square brackets is the one written in the ``MISSION`` keyword of the file or,
if that is missing, in ``TELESCOP``. Upper and lower case are the same. Names containing spaces
or dots need quotes, as in ``["my mission"]``. The format is called `TOML <https://toml.io>`__.

Load the file before reading the data:

.. code-block:: python

    from stingray import EventList
    from stingray.mission_support import load_instrument_file

    load_instrument_file("my_missions.toml")
    events = EventList.read("obscurex_events.fits", fmt="hea")

To have it always loaded, write its name in the environment variable ``STINGRAY_INSTRUMENTS``,
for example in the file that configures your terminal. More files can be separated by ``:``
(``;`` on Windows):

.. code-block:: bash

    export STINGRAY_INSTRUMENTS=~/my_missions.toml

Use the environment variable also if your program runs on many processors with
``multiprocessing``: the other processes might not see what you loaded with
``load_instrument_file``.

To check what Stingray knows about an instrument:

.. code-block:: python

    from stingray.mission_support import get_instrument_info

    print(get_instrument_info("obscurex", "cam2"))

What you can write
==================

Everything is optional. What you leave out comes from the HEASARC database or, if the mission is
not there, from the default.

=======================  ==================================================  ======================
Name                     Meaning                                             Default
=======================  ==================================================  ======================
``aliases``              List of other names of the mission                  none
``time_column``          Column with the arrival times                       ``"TIME"``
``channel_column``       Column with the energy channels                     ``"PI"``
``detector_column``      Column with the detector number                     none
``events_extension``     Part of the FITS file containing the photons        ``"EVENTS"``
``gti_extensions``       Parts of the file that can contain the good time    ``["GTI", "STDGTI"]``
                         intervals, when the instrument was observing
``instrument_keyword``   Header keyword with the name of the instrument      ``"INSTRUME"``
``mode_keyword``         Header keyword with the observing mode              none
``kev_per_channel``      Width of a channel in keV                           no energies
``energy_offset_kev``    Energy in keV of the center of the first channel    half a channel
``first_channel``        Number of the first channel                         0
``n_channels``           Number of channels of the instrument. A response    not checked
                         matrix with another number is refused
``energy_function``      Python function for more complicated conversions    none
``energy_extension``     Part of the event file with the energies of the     none
                         channels (``CHANNEL``, ``E_MIN``, ``E_MAX``)
``event_function``       Python function that prepares the data              none
=======================  ==================================================  ======================

The energy is calculated as

.. math::

    E = E_\mathrm{offset} + \Delta E \times (\mathrm{channel} - \mathrm{first\ channel}),

where :math:`\Delta E` is ``kev_per_channel``. This has to be the energy of the *center* of the
channel. If you do not write ``energy_offset_kev``, Stingray assumes that the first channel starts at 0
keV, and so its center is at :math:`\Delta E / 2`. If the file already has a column called ``ENERGY``,
Stingray uses that one.

Which value is used
===================

A table can describe a mission, ``[mission]``, one of its instruments,
``[mission.instrument]``, or an observing mode, ``[mission.instrument.mode]``. The most specific
one wins. At the same level, your file wins over the records shipped with Stingray, which win over
the HEASARC database. If you load more files, the last one wins.

So, you can also change a mission that Stingray already knows, writing only what is different.
The energy conversion is the exception: ``kev_per_channel`` or ``energy_function`` replace
*all* of the previous conversion. If you change the width of the channels, write the offset and the
first channel again, unless the default is right for you.

When a straight line is not enough
==================================

``energy_function`` is the name of a function of yours, written as ``"module:function"``. Python
must be able to import the module. The function receives the name of the instrument and the date
of the observation (MJD, or ``None`` if the file does not have it), and returns *another* function,
which transforms channels into the energies of their centers:

.. code-block:: python

    # In my_calibration.py. In the TOML file:
    # energy_function = "my_calibration:obscurex_energy"
    def obscurex_energy(instrument, epoch):
        gain = 0.5 if epoch is None or epoch < 58000 else 0.52

        def convert(channel, **kwargs):
            return gain * channel + 1e-4 * channel**2

        return convert

Raise a ``ValueError`` in ``obscurex_energy`` if the energy cannot be calculated: the events will be
loaded without energies. ``kwargs`` is there because Stingray also passes the detector number, as
``detector_id`` (``None`` if it is not in the file).

``event_function`` is for files that need to be decoded before they can be used. It receives the
content of the file, and has to return a decoded copy. See
:func:`stingray.mission_support.rxte.rxte_pca_event_file_interpretation` for an example.

These conversions are approximate. For a precise calibration use the response matrix of your
observation, with the ``rmf_file`` option of :meth:`stingray.events.EventList.read`. If its channels
are wider than those of the events, as in XMM-Newton, ``kev_per_channel`` tells Stingray which events
fall in each of them. If the widths cannot be reconciled, you get an error.

If you describe a mission that could be useful to others, please consider contributing it: the
records shipped with Stingray are in ``stingray/datasets/instruments.toml``, and have the same
format. Above each record, a comment has the link to the document containing its values. Please add it
to yours.

Where the numbers come from
===========================

This section explains the choices that are not obvious from the code, with their sources.

Energies are the centers of the channels
----------------------------------------

A channel collects all events in a small range of energies. As the energy of an event, Stingray always
gives the center of this range, with and without a response matrix. Before version 3.0, the
approximate energies calculated without a response were at the center for NuSTAR, at the lower edge for
NICER, IXPE, XMM-Newton and Chandra/ACIS, and at the upper edge for RXTE. So, now they are higher by 5
eV in NICER, 20 eV in IXPE, 0.5 eV in XMM-Newton and 7.3 eV in ACIS, and lower in RXTE, by
0.1-0.2 keV in most channels below 15 keV and by up to 3 keV in the last ones. In December 2026 we compared the new values with the channels in
official responses of NICER, IXPE and ACIS, and the centers are the same (RXTE is described below). If the file already contains
the energy of each event, nothing changes.

XMM-Newton events and response matrices
---------------------------------------

The ``PI`` column of XMM-Newton events is in steps of 1 eV, but the channels of the response
matrices are usually 5 eV wide. So, the number in ``PI`` is *not* the channel number of the
response: ``PI = 975`` is in channel 975 / 5 = 195. Before version 3.0, Stingray looked for channel 975
instead, and found an energy about five times too high.

* The official recipes to extract spectra join the channels five by five, starting from 0
  (``spectralbinsize=5 specchannelmin=0``), with ``PI`` up to 20479 for
  `EPIC-pn <https://www.cosmos.esa.int/web/xmm-newton/sas-thread-pn-spectrum>`__ and up to 11999 for
  `EPIC-MOS <https://www.cosmos.esa.int/web/xmm-newton/sas-thread-mos-spectrum>`__. This gives
  4096 and 2400 channels.
* The program that creates the response, ``rmfgen``, `joins the channels in the same way as in the
  spectrum <https://xmm-tools.cosmos.esa.int/external/sas/current/doc/rmfgen/node6.html>`__, and only
  accepts spectra `whose first channel is 0
  <https://xmm-tools.cosmos.esa.int/external/sas/current/doc/rmfgen/node7.html>`__. Stingray obtains the
  number of joined channels from the width of those in the response, so that it also works if they
  are not five.

* The channels are counted from the first one, so the response has to contain it. If the energy where
  the response starts is wrong by more than half of its channels, Stingray gives an error. In
  the responses made by ``rmfgen`` that we checked (EPIC-pn, MOS1 and MOS2), it is exactly 0.

Stingray first finds the *number* of the channel, and then reads its energy from the response. It
would be wrong to look for the channel whose energy is ``PI`` / 1000 keV, because the response can
contain a more precise energy scale. We checked this in December 2026 with files created by ``rmfgen``
2.8.7. For EPIC-MOS, channel :math:`n` starts exactly at :math:`5n` eV. For EPIC-pn, the difference
reaches 28 eV: channel 200 is centered on 1.024 keV, and not on 1.0025 keV. The matrix in the same
file confirms that the numbers are right: photons of 1 keV are most often detected in channel 195,
whose energy in the file is 0.9997 keV.

We do not know of a document explaining why the energies of EPIC-pn are shifted. The help of
``rmfgen`` only says that they come from the calibration files.

RXTE energies and detectors
---------------------------

The Proportional Counter Array (PCA) of RXTE had five detectors, called PCU 0 to PCU 4. The energy
of each channel comes from the `table published by HEASARC
<https://heasarc.gsfc.nasa.gov/docs/xte/e-c_table.html>`__, which has different columns for different
periods of the mission. Until May 2000, all detectors share the same column. On 12 May 2000, `PCU 0
lost its propane layer <https://heasarc.gsfc.nasa.gov/docs/xte/pca_news.html>`__, a volume of gas in
front of the main detector. From the next day, the table has a column for PCU 0 and one for the
other four. For example, channel 50 is 22.09 keV in PCU 0 and 21.04 keV in the others.

So, from that date the energy can only be calculated if we know which detector recorded the event.
Before version 3.0, :meth:`stingray.events.EventList.read` used the column of PCU 0 for all
detectors. The energies of the other four were wrong: about 5% too high at 20 keV, and up to 9 keV
too high in the last channels. Now, if the detector is not in the file, Stingray gives a warning and
does not calculate the energies.

Some warnings:

* the table is approximate. We compared it with the response matrices of two observations, from 1997 and
  2009: the energies agree within about 2% between 5 and 60 keV, but above 60 keV they can be 10% too
  high, and below 5 keV, 6%. If you need precise energies, create the response matrix of your
  observation;
* the table contains the *upper* edge of each channel, and Stingray calculates the center. Some rows
  join more channels: Stingray divides their energy range in equal parts;
* many observing modes join more channels, and Stingray uses the one in the middle. If their number is
  even, there is no channel in the middle, and the energy is half a channel too low (about 0.2 keV);
* PCU 1 also lost its propane, on 25 December 2006, but the table has no separate column for it.
  Stingray treats it as PCUs 2 to 4. We have not checked how large the error is.

The ``TIMEZERO`` clock correction
---------------------------------

The header of an event file can contain the keyword ``TIMEZERO``, a number of seconds that has to be
added to the times in the file. In RXTE it `corrects the clock of the satellite
<https://heasarc.gsfc.nasa.gov/docs/xte/abc/time.html>`__, by about 3.4 s. Many other missions do not
use it, or set it to zero.

If the clock was wrong when it recorded the events, it was also wrong when it recorded the good time
intervals (GTIs), and the start and the end of the observation. So, Stingray adds ``TIMEZERO`` to all
of them. The `FITS standard <https://fits.gsfc.nasa.gov/fits_standard.html>`__ (version 4.0, section
9.4.1) has the same rule for the more recent keyword ``TIMEOFFS``: it applies to the start and stop
times (``TSTART``, ``TSTOP``) and to the times in the tables. In December 2026 we looked at 502 RXTE
files: ``TIMEZERO`` was not zero in 177 of them, and it was always the same for the events and the
GTIs.

Before version 3.0, :func:`stingray.io.load_events_and_gtis` only corrected the events. The same
happened when :class:`stingray.io.FITSTimeseriesReader` divided a file in pieces. Now, all the times
given by the reader are corrected, including ``reader.gti``, and the time intervals that you ask for
have to be corrected times as well. If you use a separate file for the GTIs, Stingray adds to them
the ``TIMEZERO`` of the event file.

When an event file specifies ``TIMEPIXR``, Stingray uses it with ``TIMEDEL`` to
center the event timestamps in their time bins. GTI boundaries and the observation
start and stop times receive only the ``TIMEZERO`` clock correction.

For FITS light curves, :func:`stingray.io.lcurve_from_fits` applies the GTI
extension's own ``TIMEZERO``, when present, to the GTI start and stop times.

Light curves: finding the start time
------------------------------------

Missions write the times of their light curves in different ways, and
:func:`stingray.io.lcurve_from_fits` has to understand which one was used. The result is always in
seconds from ``MJDREF``.

* **Times from zero, or absolute times.** In many files (e.g. NICER, Suzaku, XRISM and BeppoSAX) the
  ``TIME`` column starts from zero, and ``TIMEZERO`` is the time of the first bin. In others (e.g.
  XMM-Newton, RXTE and INTEGRAL) the column already contains the full time. If the last time in the
  column is smaller than ``TSTART``, Stingray concludes that the times start from zero.
* **Two meanings of** ``TIMEZERO``. It can be the start time, or a clock correction of a few seconds.
  Stingray takes it as a start time if it is larger than half of ``TSTART``. It cannot just check that
  it is larger than ``TSTART``: in the PDS light curve of the BeppoSAX observation 00000000,
  ``TIMEZERO`` is 0.015 s *smaller*. Before version 3.0, the start time of this file was added twice.
* **Seconds or days.** INTEGRAL and Ginga use days, both in the header and in the ``TIME`` column.
  The light curves made by the FTOOL ``lcurve`` have days in the header but seconds in the column. So,
  Stingray looks at the unit of the column first, and uses the keyword ``TIMEUNIT`` if there is none.
  Before version 3.0, days in the column were used as if they were seconds.

We checked these rules in December 2026 with about 100 light curves from the `HEASARC
<https://heasarc.gsfc.nasa.gov/>`__, `XMM-Newton <https://nxsa.esac.esa.int/>`__ and `INTEGRAL
<https://isla.esac.esa.int/>`__ archives.

Light curves: bins with low exposure
------------------------------------

The column ``FRACEXP`` contains the fraction of each time bin in which the instrument was observing. If
it is 0.5 in a bin of 10 s, the photons were collected in 5 s.

* **Rates are already corrected.** The ``RATE`` column is the number of photons divided by the time in
  which they were collected (5 s in the example). We verified it in December 2026 with files from NICER,
  Suzaku, XRISM, XMM-Newton and INTEGRAL/JEM-X. In the first four, the error bars agree with the number
  of photons only if the rate is already corrected. In the last, the rate of a bright source does not
  depend on ``FRACEXP``. So, :func:`stingray.io.lcurve_from_fits` uses the rate as it is. Before version
  3.0 it was divided by ``FRACEXP`` again, and it was up to 11% too high.
* **Counts are not.** If the file has a ``COUNTS`` column instead, Stingray divides it by ``FRACEXP``.
* **Bins with low exposure are not good time.** With few photons, the rate is very uncertain. The bins
  that were exposed for less than 30% of their duration keep their rate and error bar, but Stingray
  leaves them out of the good time intervals (GTIs), also when the GTIs come from the file. Before
  version 3.0 they were set to zero, and with the GTIs from the file they could be used as if the
  source had disappeared.

You can change the limit with ``fracexp_limit``. If all bins are below it, there is a warning. Before
version 3.0 the limit was 90%, which is too strict for some instruments: in some light curves from
XMM-Newton/EPIC-pn, INTEGRAL/JEM-X and RXTE/HEXTE, no bin was exposed for that long. With 30% exposure,
a bin has fewer photons, and its error bar is about 1.8 times larger (:math:`1/\sqrt{0.3}`).

Chandra energies: ACIS and HRC
------------------------------

Chandra has two cameras. In ACIS, `PI = energy / 14.6 eV + 1
<https://cxc.cfa.harvard.edu/ciao/dictionary/pi.html>`__, and Stingray uses the inverse of this formula.
Usually it is not needed, because ACIS files already contain the energy of each event, and Stingray
reads it. Before version 3.0, in this case :meth:`stingray.events.EventList.read` ignored the ``PI``
column, and calculating the energies again with a response matrix was impossible.

The HRC also has a ``PI`` column, but it does *not* measure the energy of the photons. The energy
resolution is as large as the energy itself at 1 keV, and the `guide for the observers
<https://cxc.cfa.harvard.edu/proposer/POG/html/chap7.html>`__ (section 7.7) says that the analysis has
to be done in channels. Before version 3.0, Stingray used the formula of ACIS for the HRC as well, and
the energies were meaningless: in two public observations (1505 and 172), the median was about 2.3
keV. Now, Stingray reads the channels of HRC events, gives a warning, and does not calculate the
energies.

Fermi/GBM energies
------------------

The Gamma-ray Burst Monitor (GBM) has fourteen detectors, and each event is assigned to one of 128
energy channels (`Meegan et al. 2009 <https://arxiv.org/abs/0908.0450>`__). The channels have different
widths, and the energies depend on the detector, so there is no formula. Instead, every file with
time-tagged events contains a table called ``EBOUNDS`` with the limits of its channels. Stingray reads
the channel from the column ``PHA``, and uses the center of the channel as the energy. In December 2026
we checked this on the files of two detectors for GRB 170817A.

Two things to know when using these energies:

* the highest few channels are "overflow channels": they collect all photons above about 1 MeV in the
  twelve NaI detectors, and above about 45 MeV in the two BGO detectors (section 5 of the paper).
  Their energies are only lower limits. In the two files that we checked, the last channel alone
  contained about 8% of the events. You can leave them out with
  :meth:`stingray.events.EventList.filter_energy_range`;
* these are the energies measured by the detector. Many gamma rays leave only a part of their energy in
  it, so an event at 100 keV can come from a photon with much more energy. A proper spectral analysis
  needs the response matrix of the burst.
