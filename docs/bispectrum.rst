Bispectrum and bicoherence
**************************

What does a bispectrum do?
==========================

The power spectrum tells how strong the variability is at each frequency, but not if the waves at different
frequencies are *linked*. For example, three independent waves at 2, 3 and 5 Hz have the same power
spectrum as three waves produced by the same process, that always keep the same relation between their
phases (the phase is the point of the cycle where a wave is at a given time).

The bispectrum looks for these links. It takes two frequencies :math:`f_1` and :math:`f_2`, and compares
their waves with the one at the sum of the two frequencies, :math:`f_1 + f_2`. This is where a link
appears if, for example, the wave at :math:`f_1` changes the strength of the wave at :math:`f_2`, or if a
periodic signal is not a simple wave.

We divide the light curve into many segments. In each of them, the phases of the three waves give an arrow:
its direction is the phase at :math:`f_1`, plus the phase at :math:`f_2`, minus the phase at
:math:`f_1 + f_2`. If the waves are linked, this direction is always the same, even if the single phases
change from one segment to the next. So, if we put the arrows one after the other, they go far. If the waves
are independent, the arrows have random directions, and they cancel out.

Press "Add segments" to see the arrows, and compare the first two signals. Then select other pairs of
frequencies, with a click on the map or with the sliders.

.. raw:: html

   <link rel="stylesheet" href="_static/animations/animations.css">
   <div class="stingray-animation" data-animation="bispectrum">
     <img src="_static/animations/bispectrum.png"
          alt="A light curve made of three waves with linked phases, its power spectrum with three peaks, the
               arrows of all the segments, that are aligned, and a map of the bicoherence, high only for the
               pair of linked frequencies">
   </div>
   <script defer src="_static/animations/common.js"></script>
   <script defer src="_static/animations/bispectrum.js"></script>

Things to notice:

* the first two signals have the same power spectrum, but only the first one has a high *bicoherence*;
* the bicoherence is the length of the sum of the arrows, divided by the length that it would have if they
  were all aligned. It goes from 0 (random phases) to 1 (linked phases);
* with one segment, the bicoherence is always 1. We need to average many segments;
* the map is symmetric: the pair (2, 3) Hz is the same as (3, 2) Hz;
* the harmonics of a periodic signal are linked: a pulse has a high bicoherence for many pairs of
  frequencies;
* the direction of the sum, called *biphase*, tells the shape of the light curve: about 0° for high and
  narrow peaks, 180° for deep and narrow valleys, and 90° or -90° when the light curve does not rise and
  decay at the same speed.

In formulas
===========

If :math:`X_i(f)` is the Fourier transform of the segment :math:`i`, each arrow is a complex number

.. math::

    T_i(f_1, f_2) = X_i(f_1)\, X_i(f_2)\, X_i^{*}(f_1 + f_2)

(the asterisk is the complex conjugate, that changes the sign of the phase). The bispectrum is the mean of
the :math:`T_i`, and the bicoherence in the animation is

.. math::

    b = \frac{\left|\sum_i T_i\right|}{\sum_i |T_i|}.

In Stingray, this is :class:`~stingray.bispectrum.AveragedBispectrum` with
``bicoherence_norm="hagihira"`` (Hagihira 2001). The default, ``"kim_powers"`` (Kim & Powers 1979), is a
*squared* bicoherence, with lower values: if the three amplitudes are the same in all the segments, it is
exactly :math:`b^2`.

The noise of the animation is the same at all times. The noise of real photons is stronger when the source
is brighter, so that it is linked to the signal, and it adds a bias to the bispectrum. For photon counts,
use the option ``poisson_subtract=True``.

The :doc:`bispectrum tutorial <notebooks/Bispectrum/bispectrum_tutorial>` shows how to use all of this.
