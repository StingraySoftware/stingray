Time lags as a function of energy
*********************************

:class:`~stingray.varenergyspectrum.LagSpectrum` measures how much the variability in each
energy band is delayed with respect to a reference band, in a given interval of frequencies.
This page explains how the lags are calculated, what changed between versions of Stingray, and
why the values can differ from published ones.

How the lags are calculated
===========================

For each energy band:

1. We calculate the cross spectrum :math:`C(\nu)` between the band and the reference band,
   averaged over many segments of the observation. If the two bands have photons in common, we
   subtract their noise. This noise is the same in both bands, so it looks like a signal with
   no delay, and it would make the lags too small (Ingram 2019; see `The reference
   band`_ below).
2. We average :math:`C(\nu)` over all the frequencies in ``freq_interval``. The result,
   :math:`\bar{C}`, is a complex number. Its angle is the **phase lag** :math:`\phi`: the delay
   as a fraction of a cycle, times :math:`2\pi`.
3. We convert the phase lag to a **time lag**, dividing by the mean frequency of the signal:

   .. math::

       \tau = \frac{\phi}{2\pi\bar{\nu}}

A positive lag means that the energy band is *delayed* with respect to the reference band.

The mean frequency :math:`\bar{\nu}` is weighted, because the frequencies where the signal is
strong contribute more to :math:`\bar{C}` than the others:

.. math::

    \bar{\nu} = \frac{\sum_k w_k \nu_k}{\sum_k w_k}, \qquad
    w_k = \frac{{\rm Re}\left[C(\nu_k)\,\bar{C}^*\right]}{|\bar{C}|}

The weight :math:`w_k` is how much the frequency :math:`\nu_k` contributes to the length of
:math:`\bar{C}`. The noise can make it positive or negative, so on average it cancels out. If the
signal is so weak that :math:`\bar{\nu}` falls out of ``freq_interval``, we use the closest limit
of the interval.

The mean frequency is different in each energy band, and it is stored in the attribute
``mean_freq``. To go back to the phase lags, in radians:

.. code-block:: python

    phase_lag = lags.spectrum * 2 * np.pi * lags.mean_freq
    phase_lag_error = lags.spectrum_error * 2 * np.pi * lags.mean_freq

Why the lags can differ from published ones
===========================================

**The frequency used for the conversion.** The phase lag does not depend on this
choice, but the time lag does, even by a factor of two or more. When the frequency interval is wide, there
is no single right value: it is a convention, and the most common one is the *center* of the
interval (Uttley et al. 2014, A&ARv, 22, 72, section 2.1.2). The variability of accreting sources
is usually stronger at low frequencies, so the mean frequency of the signal is lower than the
center, and the time lags from Stingray are *longer*. For example, in the black hole of the
:doc:`Spectral Timing tutorial <notebooks/Spectral Timing/Spectral Timing Exploration>`, between 3
and 30 Hz the center is 16.5 Hz, but the mean frequency of the signal is between 6.3 and 7.9 Hz,
depending on the energy: the time lags are 2.1 to 2.6 times longer than those calculated with the
center. To compare with a paper that uses the center:

.. code-block:: python

    center = np.mean(lags.freq_interval)
    lags_with_center = lags.spectrum * lags.mean_freq / center
    errors_with_center = lags.spectrum_error * lags.mean_freq / center

It is safer to compare the phase lags, or to use narrow frequency intervals, where all choices
give similar values.

.. _The reference band:

**The reference band.** Many papers remove the photons of each energy band from the reference
band, so that they do not have noise in common (e.g. Uttley et al. 2014, section 2.2.2). The
reference band is then slightly different for each energy. This is not necessary: Stingray always
uses the same reference band, and corrects the cross spectrum with the formulas by `Ingram (2019,
MNRAS, 489, 3927) <https://scixplorer.org/abs/2019MNRAS.489.3927I/abstract>`_. If :math:`S` and
:math:`R` are the Fourier transforms of the energy band and of the reference band, and
:math:`\langle\,\rangle` is the average over the segments, the corrected cross spectrum is
(equation 6 of the paper)

.. math::

    C(\nu) = \langle S^*(\nu) R(\nu) \rangle - N

where :math:`N` is the noise power of the photons in common. With only Poisson noise, and powers in
absolute rms normalization, :math:`N = 2\mu`, where :math:`\mu` is the count rate of these photons
(equation 10). If there are no photons in common, :math:`N = 0`.

A different reference band also shifts all the lags by about the same amount: only the differences
between energies are easy to compare.

**The sign.** Check how the paper defines a positive lag: the opposite convention is also possible.

**The error bars.** Those of ``LagSpectrum`` describe the scatter between energy bands
(equation 19 of Ingram 2019). They do not include the uncertainty from the noise of the reference band, that moves all
the points together. Other formulas include it, and give larger errors.

The method :meth:`~stingray.AveragedCrossspectrum.time_lag` of the averaged cross spectrum, used
to plot the lags as a function of *frequency*, divides instead by the frequency of each bin. After
rebinning, this is the simple average of the frequencies in the bin.

What changed between versions
=============================

The time lags of the same data can change with the version of Stingray:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Version
     - Calculation of the lags
   * - up to 1.0
     - Average of the time lags measured at each frequency. All frequencies counted the same, also
       those with only noise. The sign was the opposite of today's.
   * - 1.1 to 2.3
     - Phase of the averaged cross spectrum, divided by a mean frequency weighted with the absolute
       value of the cross spectrum, :math:`|C(\nu)|`. The noise of the photons in common with the
       reference band was not subtracted, so the lags were too small when the reference band
       contained the energy band (as it does by default).
   * - 2.4 and 2.5
     - The noise of the photons in common is subtracted.
   * - 3.0
     - The mean frequency uses the weights described above. The absolute value used before is always
       positive, so the noise did not cancel out, and moved the mean frequency towards the center of
       the interval. This biased the time lags (*not* the phase lags) of faint sources. The noise is
       now measured only from the data in the segments, and the error bars always describe the
       scatter between energy bands.

In the example above, the time lags between 3 and 30 Hz are 1 to 21% longer in version 3.0 than
in version 2.5. The change is largest above 7 keV, where there are few photons. Between 0.1 and
1 Hz, where the signal is much stronger than the noise, it is at most 0.2%.

The mean frequency is only stored since version 3.0. With former versions, the phase lags cannot be
obtained exactly from a ``LagSpectrum``; multiplying the time lags by the center of the interval
gives wrong values.
