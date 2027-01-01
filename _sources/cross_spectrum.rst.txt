Cross spectrum and lags
***********************

What does a cross spectrum do?
==============================

Take the light curves of the same source in two energy bands, for example low-energy ("soft") and
high-energy ("hard") X-rays. If the light in one band is produced later than in the other, or travels a
longer way, the same variability appears in the two bands with a delay, called *lag*. The cross spectrum
measures this delay, separately for slow and for fast variations.

The Fourier transform divides each light curve into waves of different frequencies. At each frequency, the
cross spectrum compares the waves of the two bands:

* the **phase lag** is the distance between their peaks, as a fraction of a cycle. We measure it as an
  angle: a full cycle is 360°, or :math:`2\pi` radians;
* the **time lag** is the same distance in seconds: the phase lag (in cycles), divided by the frequency.

The noise also has waves, with random phases: in a single segment, the distance between the peaks can be
very different from the real lag. So, we divide the light curve into many segments. Each segment gives an
arrow, whose angle is the phase lag. If we put the arrows one after the other, the noise cancels out, and
their sum points in the direction of the real lag.

.. _animation-cross-spectrum:

Select a frequency, with the slider or with a click on the plots of the lags, and see how the two waves
move. Then change the delay, and try the other signals.

.. raw:: html

   <link rel="stylesheet" href="_static/animations/animations.css">
   <div class="stingray-animation" data-animation="cross_spectrum">
     <img src="_static/animations/cross_spectrum.png"
          alt="The light curves of a source in two energy bands, one of them delayed; the arrows of all the
               segments, that point in about the same direction; and the phase and time lags as a function
               of frequency. The phase lag grows with frequency, the time lag is constant">
   </div>
   <script defer src="_static/animations/common.js"></script>
   <script defer src="_static/animations/two_bands.js"></script>
   <script defer src="_static/animations/cross_spectrum.js"></script>

Things to notice (the grey lines are the lags used in the simulation):

* if the delay is the same at all frequencies, the time lag is constant, and the phase lag grows with the
  frequency: the same delay is a larger fraction of a shorter cycle;
* if the phase lag is the same at all frequencies, the time lag decreases as :math:`1/f`;
* slow and fast variations can have opposite lags. This is common in accreting black holes: different
  physical processes dominate at different frequencies, and the light curves alone do not show it;
* if the delay is longer than half a cycle, the phase lag jumps by 360° and the time lag is wrong: try a
  delay of 0.4 s. The arrow only knows the closest peak, not how many cycles have passed;
* if the two bands are independent, we still measure a lag at each frequency, but it is random, and
  sometimes its error bar is small by chance. Before trusting a lag, check that the two bands are related,
  with the :doc:`coherence`;
* the error bars become smaller as we add segments.

Next animation: :ref:`what does the coherence measure? <animation-coherence>` (:doc:`see them all <basics>`).

In Stingray
===========

If :math:`X_1` and :math:`X_2` are the Fourier transforms of the two light curves, the cross spectrum is the
average over the segments

.. math::

    C(f) = \langle X_1^{*}(f)\, X_2(f) \rangle

(the asterisk is the complex conjugate, that changes the sign of the phase). The phase lag :math:`\phi` is
the angle of :math:`C`, and the time lag is :math:`\tau = \phi / (2\pi f)`. To calculate them:

.. code-block:: python

    from stingray import AveragedCrossspectrum

    cs = AveragedCrossspectrum(lc_hard, lc_soft, segment_size=4, norm="frac")
    phase_lag, phase_lag_err = cs.phase_lag()  # In radians
    time_lag, time_lag_err = cs.time_lag()  # In seconds

**A positive lag means that the first light curve is delayed** with respect to the second one, that is the
reference. Here, a positive lag is a delay of the hard band, or *hard lag*. Some papers use the opposite
sign. All the lags in Stingray follow this convention, also those from
:class:`~stingray.CrossCorrelation`.

The length of :math:`C` tells how strong the variability is in common between the two bands, and is used to
calculate the :doc:`coherence`. For the lags as a function of energy, see :doc:`lag_energy`. The
:doc:`cross spectrum tutorial <notebooks/Crossspectrum/Crossspectrum_tutorial>` shows all of this in
practice.
