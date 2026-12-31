What's new in Stingray 3.0 and how to migrate
*********************************************

This page lists what you need to know if you used Stingray 2.5 or older. The complete list of
changes is in the :doc:`changelog <history>`.

**Do I need to change my scripts?** Yes, if they stop with an error. The most common reasons are
that a function must now be imported from its module, or that an old name was removed. See
`Changes that break old scripts`_. One change does *not* give an error: check your script if
you use the bispectrum.

**Do I need to check my old results?** Yes, if you used one of these:

* good time intervals (GTIs) in power spectra or bispectra, or the ``gti`` argument;
* the energies of photons from RXTE, XMM-Newton (with a response matrix) or Chandra/HRC or, to a lesser
  extent, energies calculated without a response matrix for other missions;
* the intrinsic coherence;
* time lags of faint sources, or the error bars of lag and covariance spectra;
* light curves with Gaussian error bars, or read from text files;
* simulated light curves, or impulse responses;
* power colors and hues: see `Power colors`_;
* the phases of the harmonics of a QPO (quasi-periodic oscillation), or its waveform: see `QPO waveforms`_;
* the dead-time model at very high count rates;
* error bars on the power or the amplitude of a pulsation, if you calculated them with
  ``power_confidence_limits``: see `Error bars and upper limits on pulsations`_;
* upper limits from ``power_upper_limit``, ``amplitude_upper_limit`` or ``pf_upper_limit``, if you used a
  two-sided confidence level (for example, ``c=0.9973`` for 3 sigma): see the same section.

See `Changes that alter the numbers`_. Power spectra, cross spectra and pulsation searches
of the same photons, without GTIs, are the same as in version 2.5.

If your version is older than 2.5, look also at the :doc:`changelog <history>` of versions 2.4 and
2.5, that corrected other results. For example, the powers of :class:`~stingray.multitaper.Multitaper` were
twice as large as they should be before version 2.5.

Files saved with version 2.5 can be read with version 3.0.

Changes that break old scripts
==============================

Python 3.12 and NumPy 2
-----------------------

Stingray 3.0 needs at least these versions:

==========  ============  ============
Package     Stingray 2.5  Stingray 3.0
==========  ============  ============
Python      3.11          3.12
NumPy       1.24          2.0
SciPy       1.10          1.13
Astropy     5.3           6.1
Matplotlib  3.7           3.8.4
==========  ============  ============

If you cannot update Python, keep using version 2.5::

    $ pip install "stingray<3"

Functions must be imported from their modules
---------------------------------------------

``import stingray`` now gives direct access only to the main classes, such as ``EventList``,
``Lightcurve``, ``AveragedPowerspectrum`` or ``LagSpectrum``. Import the functions from the modules
where they are defined:

.. code-block:: python

    # Before
    from stingray import pds_probability, rebin_data

    # After
    from stingray.stats import pds_probability
    from stingray.utils import rebin_data

Almost all these functions are in ``stingray.stats`` (probabilities, detection levels and upper
limits) or ``stingray.utils`` (everything else). To find a function, use the search box of this
documentation, or see the :doc:`api`.

Old names were removed
----------------------

These names were deprecated (that is, they still worked, but with a warning) since version 2.0 or
earlier. Now they give an error:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Before
     - After
   * - ``Powerspectrum(lc=...)``, also in ``AveragedPowerspectrum`` and ``Multitaper``
     - ``Powerspectrum(data=...)``
   * - ``Crossspectrum(lc1=..., lc2=...)``, also in ``AveragedCrossspectrum``
     - ``Crossspectrum(data1=..., data2=...)``
   * - ``stingray.coherence(lc1, lc2)``, ``stingray.time_lag(lc1, lc2)``
     - The methods ``coherence()`` and ``time_lag()`` of ``AveragedCrossspectrum``
   * - ``normalize_crossspectrum``, ``normalize_crossspectrum_gauss``
     - The ``norm`` argument of the cross spectrum, or the functions in ``stingray.fourier``
   * - ``stingray.stats.classical_pvalue``
     - ``stingray.stats.pds_probability``
   * - ``stingray.gti.gti_len``
     - ``get_total_gti_length`` in ``stingray.gti``
   * - ``stingray.fourier.rms_calculation``
     - ``get_rms_from_unnorm_periodogram`` in ``stingray.fourier``
   * - ``avg_pds_from_events``, ``avg_cs_from_events`` in ``stingray.fourier``
     - ``avg_pds_from_timeseries``, ``avg_cs_from_timeseries``
   * - ``lc.estimate_chunk_length()``
     - ``lc.estimate_segment_size()``
   * - ``lc.analyze_lc_chunks(segment_size, func)``
     - ``lc.analyze_segments(func, segment_size)`` (the order is different!)
   * - ``lc.plot(axis=...)``
     - ``lc.plot(axis_limits=...)``
   * - ``z_n(phases, n, norm=profile)``
     - ``z_n(profile, n, datatype="binned")``
   * - ``EventList(..., ncounts=...)``, ``simulate_times(..., bin_time=...)``
     - Remove the argument: it did nothing
   * - ``sample(..., threads=...)`` in ``stingray.modeling``
     - ``sample(..., pool=...)``

Some arguments can now only be passed by name. For example, only the first two arguments of
``EventList``, ``time`` and ``energy``, can be passed without a name:

.. code-block:: python

    # Before
    events = EventList(times, energies, None, 55000)

    # After
    events = EventList(times, energies, mjdref=55000)

``Covariancespectrum`` was removed
----------------------------------

``Covariancespectrum`` and ``AveragedCovariancespectrum`` do not exist anymore. Use
:class:`~stingray.varenergyspectrum.CovarianceSpectrum` (with a capital S):

.. code-block:: python

    # Before
    from stingray import AveragedCovariancespectrum

    old = AveragedCovariancespectrum(
        events, segment_size=64, dt=0.1,
        band_interest=[[1, 3], [3, 5], [5, 7], [7, 9]])
    covariance, error = old.covar, old.covar_error

    # After
    from stingray.varenergyspectrum import CovarianceSpectrum

    new = CovarianceSpectrum(
        events, segment_size=64, bin_time=0.1,
        energy_spec=[1, 3, 5, 7, 9], freq_interval=[1 / 64, 5])
    covariance, error = new.spectrum, new.spectrum_error

There are three differences:

* You choose the interval of frequencies. The old classes used all of them: from
  ``1 / segment_size`` to ``0.5 / dt``, as in the example.
* The new values are in counts *per second*, the old ones were in counts *per bin*. Multiply the
  new ones by ``bin_time`` to compare them. In a simulation of a source with the same variability
  at all energies, the two then agree within 1%.
* By default, the reference band contains all the photons, and the noise of the photons in common
  is subtracted. The old classes excluded each energy band from its reference band.

Both classes accept a list of light curves, one per energy band, instead of the event list.

``tstart`` and ``tseg`` of light curves are read-only
-----------------------------------------------------

The start time and the duration of a :class:`~stingray.Lightcurve` are now always calculated from
its time bins. If you try to change them, you get an ``AttributeError``. To move a light curve in
time, use ``shift``:

.. code-block:: python

    # Before
    lc.time = lc.time + 100
    lc.tstart = lc.tstart + 100

    # After
    lc = lc.shift(100)

The values can also be different from before. In version 2.5, ``truncate`` calculated them from the
good time intervals (GTIs), and ``apply_mask`` did not update them. If you want to know how long the
source was observed, without the gaps, use ``lc.exposure`` instead of ``lc.tseg``.

Lomb-Scargle time lags have error bars
--------------------------------------

``time_lag()`` and ``phase_lag()`` of :class:`~stingray.LombScargleCrossspectrum` now return two
arrays, the lags and their errors, like those of :class:`~stingray.AveragedCrossspectrum`:

.. code-block:: python

    # Before
    lag = cs.time_lag()

    # After
    lag, lag_error = cs.time_lag()

The lags are the same. The errors are only meaningful after averaging nearby frequencies with
``rebin`` or ``rebin_log``: see :doc:`lombscargle_lags`.

The bispectrum is calculated in a different way
-----------------------------------------------

:class:`~stingray.bispectrum.Bispectrum` tells if the variability at two frequencies is related to
the variability at their sum. It now multiplies the Fourier transforms of the light curve at the
three frequencies. Before, it used a correlation between three points of the light curve (the
"third-order cumulant"). The new values are on a different scale, and at different frequencies.
To get the old ones, choose the old method:

.. code-block:: python

    # Before
    bs = Bispectrum(lc, maxlag=10)

    # After
    bs = Bispectrum(lc, method="cumulant", maxlag=10)

.. warning::

   Without ``method="cumulant"``, the old options ``maxlag``, ``window`` and ``scale`` are
   *ignored*, with no error. ``Bispectrum(lc, 10)`` does not give an error either, but 10 is now
   the time resolution, not ``maxlag``. The only sign is a general warning on the new
   interface, the first time that you calculate a bispectrum.

With the new method, the attributes ``lags`` and ``cum3`` are ``None``. The option ``axis`` of
``plot_mag``, ``plot_phase`` and ``plot_cum3``, with the limits of the plot, was replaced by ``ax``,
the Matplotlib axes to draw on. The new method is explained in the :doc:`Bispectrum tutorial
<notebooks/Bispectrum/bispectrum_tutorial>`.

Changes that alter the numbers
==============================

With these changes, the same script runs without errors but gives different results. The new ones
are the correct ones: we corrected errors in the former versions. The numbers below come from
simulations, where the right answer is known.

Good time intervals in power spectra
------------------------------------

**Who is affected:** those who passed ``gti`` to :class:`~stingray.Powerspectrum`,
:class:`~stingray.AveragedPowerspectrum` or :class:`~stingray.powerspectrum.DynamicalPowerspectrum`,
or to :class:`~stingray.Crossspectrum` (with event lists, only if they had their own GTIs); and
those who used :class:`~stingray.Powerspectrum` or :class:`~stingray.bispectrum.Bispectrum` with a
light curve that has GTIs.

The argument was ignored, without any warning: the spectra used all the data. Now they only use the
data in the intervals:

.. code-block:: python

    # A light curve of 100 s. We only want the data between 20 and 60 s
    pds = AveragedPowerspectrum(lc, segment_size=10, gti=[[20, 60]])
    print(pds.m)  # The number of segments: 10 before, 4 now

If the data already have GTIs, the ``gti`` argument replaces them. In version 2.5,
:class:`~stingray.Crossspectrum` of event lists dropped the photons outside the original GTIs, and
treated that time as if no photons had arrived. If the original GTIs did not cover all of ``gti``,
this gave far too much power at low frequencies.

The GTIs saved *inside* the event list or the light curve were already used, with two exceptions:
:class:`~stingray.Powerspectrum` and :class:`~stingray.bispectrum.Bispectrum` of a light curve (not
of an event list) used also the bins before the first GTI and after the last one, unless you called
``lc.apply_gtis()`` first. This is now corrected.

Energies of the photons
-----------------------

**Who is affected:** those who used the energies calculated by Stingray, for example to select photons
or for lag and rms spectra as a function of energy. Nothing changes for NuSTAR, or if the file already
contains the energy of each photon, as in most Chandra/ACIS files.

* **XMM-Newton with a response matrix** (``rmf_file``). The energies were about five times too high, or
  zero. Now they are right. If the response cannot be used with those events, you get an error.
* **RXTE/PCA after 12 May 2000.** On that day, one of the five detectors (PCU 0) was damaged, and its
  energies became different from the others. ``EventList.read`` used the values of PCU 0 for all
  detectors: for the other four, the energies were about 5% too high at 20 keV, and up to 9 keV too high
  in the last channels. If the file does not say which detector recorded each photon, now there is a
  warning, and no energies.
* **Chandra/HRC.** This camera cannot measure energies, and the values that Stingray gave were
  meaningless. Now there is a warning, and no energies.
* **Energies without a response matrix.** Each energy channel collects photons in a small range
  of energies. Now we always use the center of this range. Before, it depended on the mission:

  ==============  ==============  =============================================
  Mission         Stingray 2.5    Change in Stingray 3.0
  ==============  ==============  =============================================
  NICER           lower edge      +5 eV
  IXPE            lower edge      +20 eV
  XMM-Newton      lower edge      +0.5 eV
  Chandra/ACIS    lower edge      +7.3 eV
  RXTE/PCA        upper edge      -0.1 to -0.2 keV in most channels below 15
                                  keV, up to -3 keV in the last ones
  NuSTAR          center          none
  ==============  ==============  =============================================

So, if you select photons between two energies, some photons close to the limits can change. With RXTE
the difference can be large: in one of our test files, from 2009, 78% of the energies change by more
than 0.5 keV.

Two other changes when reading event files:

* The name of the file does not matter anymore. Before, with no ``fmt``, files such as ``events.ds`` were
  loaded without the mission, the energies and the GTIs. Now this only happens if the file does
  not say which mission it comes from, and there is a warning.
* :func:`~stingray.io.load_events_and_gtis` applies the clock correction ``TIMEZERO`` also to the GTIs,
  and not only to the photons. In RXTE the difference is about 3.4 s. ``EventList.read`` already did it.

The page :doc:`instruments` explains the reasons for these choices, with the sources.

Light curves read from FITS files
---------------------------------

**Who is affected:** those who used :func:`~stingray.io.lcurve_from_fits`, or
:meth:`Lightcurve.read <stingray.Lightcurve.read>` with ``fmt="hea"`` or ``fmt="ogip"``.

* **Rates were up to 11% too high** in the bins where the instrument was observing for only a part of the
  time. If the file has a column ``RATE``, the rates are already corrected for this, but Stingray
  corrected them again.
* **Bins with low exposure** were set to zero, and they could stay inside the GTIs, as if the source had
  disappeared. Now they keep their value and error bar, but they are left out of the GTIs.
* **More bins are used.** A bin is now good if the instrument was observing for at least 30% of its
  duration, instead of 90%. With the old limit, some light curves from XMM-Newton/EPIC-pn and RXTE/HEXTE
  had no good bins at all. To keep the old limit, use ``fracexp_limit=0.9``.
* **Times were wrong** in files with times in days, such as those of INTEGRAL and Ginga, and in some files of
  BeppoSAX. Also, if the table of the GTIs has its own clock correction ``TIMEZERO``, it is now used.

The rules are in :doc:`instruments`.

Intrinsic coherence
-------------------

**Who is affected:** those who used :func:`~stingray.fourier.intrinsic_coherence` or
:meth:`AveragedCrossspectrum.intrinsic_coherence
<stingray.AveragedCrossspectrum.intrinsic_coherence>`. The method ``coherence()`` did not change.

* **The error bars change a lot.** For a bright source, they were about 9 times too large when the
  coherence was 0.1, and about 1.5 times too small when it was 0.95. Now the true value is inside the
  error bars about 68% of the times, as it should be.
* **The values change little for bright sources**: on average, by about 0.03 or less when
  averaging 30 spectra, and 0.01 or less with 100 spectra.
* **For faint sources**, the result was often 0 or NaN ("not a number"). Now it can be negative, or
  larger than 1. This is normal: the noise moves a measurement in both directions. Do not remove
  the negative values before averaging, or the mean will be too large.

"Bright" means here that the power of the source is 10 times that of the noise. The options
``adjust_bias`` and ``atol`` have no effect anymore, and give a warning. See :doc:`coherence`.

Time lags and covariance as a function of energy
------------------------------------------------

**Who is affected:** those who used :class:`~stingray.varenergyspectrum.LagSpectrum` or
:class:`~stingray.varenergyspectrum.CovarianceSpectrum`.

* **Time lags of faint sources.** They were too small or too large, depending on the frequency of the
  signal: in simulations with 5-10 photons per second in each band, from 0.4 to 1.25 times the true
  value. For bright sources the change is usually negligible. The page :doc:`lag_energy` explains
  why, and compares all versions.
* **Error bars with a separate reference band**, with no photons in common with the energy bands.
  They were too large: if the two bands are equally bright, by 20-30% for the lags and by 2 to 4 times
  for the covariance; if the energy band is 10 times brighter, by about 3 and 11 times. By
  default the reference band contains all the photons, and this does not apply.
* **Error bars of the lags when some GTIs are not used**, for example because they are shorter than
  ``segment_size``. They were wrong, or NaN.

Light curves with Gaussian error bars
-------------------------------------

**Who is affected:** those who used light curves that are not photon counts, such as fluxes or
background-subtracted light curves (``err_dist="gauss"``), and those who read light curves from
files.

To study the variability of a source, we need to know how much of it is only noise. In many
calculations, Stingray assumed that the noise was that of photon counts, even with
``err_dist="gauss"``. Now it calculates the noise from the error bars. This changes the rms (the
amplitude of the variability), the coherence, the errors on the lags, the upper limits on
pulsations and the power colors. It also changes the powers in Leahy normalization, if
the error bars are not all equal.

The results could be completely wrong. For example, a flux of 5 that oscillates by 10%, with
error bars of 0.5, has an rms of 0.07. Version 2.5 gave 0.

**Reading files.** :meth:`Lightcurve.read <stingray.Lightcurve.read>` ignored ``err_dist`` for text
files, and considered them all as photon counts (``"poisson"``). Now, if the file has error bars
and does not specify ``err_dist``, the light curve is ``"gauss"``. If you have photon counts, say
it:

.. code-block:: python

    # Before
    lc = Lightcurve.read("counts.csv", fmt="ascii.csv")

    # After, if the file contains photon counts
    lc = Lightcurve.read(
        "counts.csv", fmt="ascii.csv", err_dist="poisson")

Light curves in the HEASARC format (``fmt="hea"``) without error bars were considered as having no
noise at all. Now Stingray assumes the noise of photon counts, and gives a warning.

**Subtracting light curves.** The difference of two light curves with photon counts now has
``err_dist="gauss"`` and the right error bars. Before, it was still considered as photon counts. If
the source has 50 counts per bin and the background 40, the noise level in Leahy normalization was
5.2 instead of 2.

See :doc:`error_bars` to choose the right ``err_dist``.

Power colors
------------

**Who is affected:** everyone who used ``power_color``, or the ``power_colors`` method of the dynamical
power spectra and cross spectra, with any version from 2.0 to 2.5, or with the release candidates of 3.0.

Power colors describe the shape of a power spectrum with two ratios between the variability at different
frequencies. The first one was upside down with respect to its definition in
`Heil et al. 2015 <https://ui.adsabs.harvard.edu/abs/2015MNRAS.448.3339H/abstract>`__. It is now the variance between
0.25 and 2 Hz divided by that between 1/256 and 1/32 Hz. The second color was right.

The hue (the angle that tells the state of the source) is calculated from both colors, so it was also
wrong. For example, a black hole binary in the hard state could look close to the soft state.

You do not need the data to correct old results: replace the first color with its inverse (or change the sign of
its logarithm), and calculate the hue again. The *relative* error of the color does not change. If your script
already inverts the color, remove that step.

QPO waveforms
-------------

**Who is affected:** everyone who used ``get_mean_phase_difference``, ``get_phase_lag`` or ``get_parameters``
from ``stingray.spectroscopy``, with any version up to 2.5, or with the release candidates of 3.0.

These functions measure the phase difference ``psi`` between the first two harmonics of a QPO, which gives the
shape of its waveform. Please repeat the analysis with the new version, because there were many problems:

* The sign of the phases was the opposite of the one used by ``waveform``, so the waveform was mirrored in
  time: a fast rise with a slow decay became a slow rise with a fast decay.
* For about half of the QPO frequencies, ``psi`` was wrong by ``pi / 2``, which turns the peaks of the second
  harmonic into troughs. The second harmonic was not always measured at exactly twice the frequency of the first.
* If the light curve had gaps or empty segments, or its length was not a multiple of the segment length, the
  phases were not measured in the same segments as the cross spectrum.
* If the phases of the segments were widely spread, the mean could be slightly wrong.
* The error on ``psi`` was the mean divided by the number of segments, which is not an error. Now it comes
  from the scatter of the segments, by averaging many random samples of them (bootstrap).

The new errors can be 2 or 3 times larger than those in the literature. The usual formula gives errors that are too
small if the phases of the segments are widely spread, because phases are only known modulo ``pi``. To compare
with published errors, use ``get_mean_phase_difference(cs, model, n_bootstrap=0)``.

If your script already corrects the sign, remove that step.

Simulated light curves
----------------------

**Who is affected:** those who used :class:`~stingray.simulator.simulator.Simulator`, in particular
to calculate the significance of a signal.

* **The rms is now an average.** Before, all simulated light curves had exactly the rms that you
  asked for. Real light curves do not behave like this: each one is a bit different. For a power
  spectrum :math:`\propto 1/f`, 1024 bins and ``rms=0.2``, the values now go from 0.16 to 0.27. The old
  choice also linked the powers at different frequencies to each other. The scatter of the
  powers was too small: for a spectrum :math:`\propto 1/f^2`, by a factor of 2 at the lowest
  frequency.
* **With** ``red_noise`` **larger than 1, the rms was too small.** For a spectrum
  :math:`\propto 1/f^2` and ``rms=0.2``, we got 0.14 with ``red_noise=4`` and 0.08 with
  ``red_noise=16``. Now it is 0.2 on average. The mean of the light curves now changes from one
  simulation to the next, as in short observations of a source with slow variations.
* **The power at the highest frequency** was half of what it should be.
* **With the same** ``random_state``, you now always get the same light curve. It is not the one
  that version 2.5 gave.

If you pass your own power spectrum and use ``red_noise``, the spectrum must now have
``N * red_noise // 2`` values, or you get an error:

.. code-block:: python

    sim = Simulator(N=1024, mean=100, dt=1, rms=0.2, red_noise=4)

    # Before
    freq = np.fft.rfftfreq(1024, d=1)[1:]
    lc = sim.simulate(1 / freq)

    # After
    freq = np.fft.rfftfreq(1024 * 4, d=1)[1:]
    lc = sim.simulate(1 / freq)

Impulse responses
-----------------

**Who is affected:** those who used ``simple_ir`` or ``relativistic_ir``, from
:class:`~stingray.simulator.simulator.Simulator` or ``stingray.simulator.transfer``.

An impulse response describes how a short flash of light is delayed and spread in time, for example
when it is reflected by an accretion disk. Its sum tells how much light comes back. Before, this sum
depended on the time resolution ``dt``. Now it is equal to ``intensity``, for any ``dt``.

* ``simple_ir``: the sum was ``intensity * width / dt``. With ``width=2`` and ``dt=0.125``, the
  simulated light curves were 16 times too bright. To get the old response, multiply
  ``intensity`` by ``width / dt``:

  .. code-block:: python

      # Before
      response = sim.simple_ir(start=5, width=2, intensity=0.5)

      # After, to get the same response as before
      response = sim.simple_ir(
          start=5, width=2, intensity=0.5 * 2 / sim.dt)

* ``relativistic_ir``: the sum was 20 with the default options and ``dt=0.125``, and now it is 1. Use
  the new option ``intensity`` to change it. The options ``rise`` and ``decay`` were per time bin, and
  now they are per second: divide the old values by ``dt``.
  The decay now starts at ``t2``, and not always at 4 seconds.

  .. code-block:: python

      # Before
      response = sim.relativistic_ir(rise=0.6, decay=0.1)

      # After
      response = sim.relativistic_ir(
          rise=0.6 / sim.dt, decay=0.1 / sim.dt)

Other corrections
-----------------

* **Dead time.** The model of the noise level with dead time (``deadtime_correct`` and
  :func:`~stingray.deadtime.model.non_paralyzable_dead_time_model`) was wrong at very high count
  rates and short bin times. With a dead time of 2.5 ms and 350 *detected* counts per second, the error
  was up to 37% with ``dt=1/4096``, below 1000 Hz. With 300 counts per second and ``dt=1/2048``, there is no change.
* :class:`~stingray.CrossCorrelation` with ``norm="variance"`` was wrong for light curves with few
  counts per bin. The peak, that should be about 1 for two light curves with the same signal, could be
  too low or too high, depending on the signal. For a sine wave with 5 counts per bin on average, it
  was 0.3 if the amplitude was 20% of the mean, and 3.2 if it was 50%. Now it is between 1 and 1.2.
* **Rebinning spectra where the number of averaged powers,** ``m``, **changes with frequency**, for example those
  from ``shift_and_add``. ``rebin_log`` stopped with an error, and ``rebin`` returned the wrong ``m``, so the
  significance of the powers was also wrong. Now ``m`` is right, and bins with a larger ``m`` count more in the
  average. This also changes the powers from ``shift_and_add`` with the ``rebin`` option, and from
  ``GtiCorrPowerspectrum.rebin``, if ``m`` is not the same in all bins.
* ``ExcessVarianceSpectrum`` always gave NaN. Now it gives the results.
* :meth:`EventList.get_intensity_evolution <stingray.events.EventList.get_intensity_evolution>` now includes the
  segments with 0 or 1 photons. Before, it skipped them, so faint sources looked too bright.
* The error bars of :meth:`EventList.get_color_evolution <stingray.events.EventList.get_color_evolution>` were
  too large, by a factor of 1.4 if the two energy bands have the same number of photons.
* ``lc.to_lightkurve()`` now writes counts per second, not counts per bin.
* The default planetary ephemeris (the table with the positions of the planets) in
  :func:`~stingray.pulse.get_orbital_correction_from_ephemeris_file` is now ``DE421``. For the
  old one, use ``ephem="DE405"``.
* The orbital correction from :func:`~stingray.pulse.get_orbital_correction_from_ephemeris_file` was not
  precise in observations longer than a few days. With an orbit of 60 hours and 22 light-seconds, the
  error was 2 ms in 12 days, and 0.2 s in 116 days. Now it is about 0.1 microseconds.
* **Pulse arrival times.** The errors on the phase and amplitude from :func:`~stingray.pulse.fftfit`, and on
  the times from :func:`~stingray.pulse.get_TOA`, were from several times to almost a hundred times too
  large. The phases and the times themselves were right. If your profile is not made of photon counts, for
  example because you normalized it or corrected it for the exposure, give its errors with the option
  ``sigma``. The option ``use_bootstrap`` never had any effect, and is deprecated.
  If there is no significant pulse (amplitude below 3 times its error), the phase, the time and their
  errors are now NaN, with a warning. Before, they were random, with small errors.
* **Accelerated pulsars.** :func:`~stingray.pulse.accelsearch.accelsearch` lost up to about 40% of the power of
  signals whose frequency *increases* during the observation. Weak signals could be missed: if you
  looked for pulsars that spin up, or in a binary system, it is worth repeating the search.
  Also, there are fewer false candidates at low frequencies, and photons outside the good time intervals no
  longer make the power of all signals too low.
* :class:`~stingray.CrossCorrelation` **from a cross spectrum** gave about half of the true delay,
  unless you created the cross spectrum with ``fullspec=True``. Also, anticorrelated signals looked
  correlated. Rebinned cross spectra now raise an error, because they cannot give the right delay.
  **The sign of the delay is now the opposite**, to agree with the delay from two light curves and with all the
  other lags in Stingray: it is positive if the first light curve comes after the second. If your script
  changes this sign by itself, remove that step.
* :meth:`analyze_segments <stingray.StingrayTimeseries.analyze_segments>` returned the times of all
  segments, also those skipped because they had too few data. Times and results could have different lengths.
* **The FAD dead-time correction** (:func:`~stingray.deadtime.fad.FAD`) gave too much power with short segments
  or a small ``smoothing_length``, and a small false signal in the cospectrum, also from pure noise. With segments
  of 4 s, the power of a weak signal was about 30% too high, and time lags were about 5% too small. With 32 s, the
  powers were about 5% too high. Now each frequency bin is left out of its own noise estimate, and this does not happen.

Error bars and upper limits on pulsations
-----------------------------------------

When you detect a pulsation, the power that you measure contains the signal, but also some noise. The new
function :func:`~stingray.stats.signal_power_interval` gives the interval of signal powers that are compatible
with the measured one, for power spectra, :math:`Z^2_n` searches and epoch folding:

.. code-block:: python

    from stingray.stats import a_from_ssig, signal_power_interval

    # Z^2_2 = 40, with 30000 photons
    low, high = signal_power_interval(40, n=2, c=0.6827)  # 1 sigma
    best, _ = signal_power_interval(40, n=2, c=0)  # best value
    # The amplitude of the pulsation: 0.050, between 0.041 and 0.058
    amplitude = a_from_ssig(best, 30000)

Before, it was easy to use :func:`~stingray.stats.power_confidence_limits` for this. That function did not
change, but it answers the opposite question: which powers can we measure, if we already know the signal? With
one harmonic the result is similar. With many, it is very wrong: with 10 harmonics and a signal power of 40,
the 1-sigma interval contained the true value 1% of the times, instead of 68%.

The upper end of a 3-sigma interval is also the 3-sigma upper limit. An upper limit is *one-sided*: with
:func:`~stingray.stats.power_upper_limit`, use ``c=0.99865`` for 3 sigma. With the two-sided
value, ``c=0.9973``, the limit is only a 2.8-sigma one, and it is too low. Detection levels and significances
were already one-sided, and did not change.

Main new features
=================

* **Bispectra** between different light curves, and as a function of time, with new plots and
  normalizations: see :class:`~stingray.bispectrum.CrossBispectrum`,
  :class:`~stingray.bispectrum.DynamicalBispectrum`, and the :doc:`tutorial
  <notebooks/Bispectrum/bispectrum_tutorial>`.
* **Power and cross spectra of events without binning them** in a light curve, with
  ``ft_method="nufft"`` (it needs the ``finufft`` package): see :doc:`ft_method`. Also the dead-time correction can use it:
  see :doc:`deadtime`.
* **Coherence between two detectors**, with no need to know the noise level: see
  :func:`~stingray.crossspectrum.cross_detector_spectral_matrix` and the page on
  :doc:`coherence`.
* **Lag, covariance and rms spectra from light curves**, one per energy band, and not only from
  event lists: see :class:`~stingray.varenergyspectrum.VarEnergySpectrum`.
* **Pulsation searches with weighted photons**, where each photon counts according to its
  probability of coming from the source: see :func:`~stingray.pulse.z_n` and
  :func:`~stingray.pulse.htest`. There are also functions for the significance of the H-test,
  such as :func:`~stingray.stats.htest_probability`.
* **Following a quasi-periodic oscillation** that moves in frequency, also across gaps, with
  :meth:`DynamicalPowerspectrum.trace_maximum
  <stingray.DynamicalPowerspectrum.trace_maximum>`.
* **Data from more missions**: Stingray reads the photons of Fermi/GBM with their energies, and you can
  describe other missions in a small text file: see :doc:`instruments`.
* **Speed**: ``import stingray`` is about 3.5 times faster, and so are, by different amounts,
  ``import stingray.pulse``, the fits in ``stingray.modeling``, the dead-time models and the
  pulsation searches with weights.
