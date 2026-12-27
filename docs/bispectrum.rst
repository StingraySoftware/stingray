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

.. _animation-bispectrum:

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

Patterns in quasi-periodic oscillations
=======================================

Accreting black holes often show a *quasi-periodic oscillation* (QPO), a wave that is almost periodic,
together with noise at all frequencies. The bicoherence tells if the two are linked. Its maps have patterns
with their own names (`Maccarone et al. 2011 <https://doi.org/10.1111/j.1365-2966.2011.18273.x>`__), that you
can see with the last signals of the animation. There, the QPO is at 4 Hz:

* **cross**: the bicoherence is high when :math:`f_1` or :math:`f_2` is the frequency of the QPO;
* **hypotenuse**: it is high when :math:`f_1 + f_2` is the frequency of the QPO. The line makes a triangle
  with the two axes, hence the name;
* **web**: the cross and the hypotenuse together;
* **diagonal**: it is high when :math:`f_1` and :math:`f_2` are about the same. This happens when the QPO has
  a *harmonic* (a second wave, at twice its frequency) and its frequency changes during the observation. If
  the frequency does not change, there is only one point, at (4, 4) Hz.

Why does a link give these lines? If the noise changes the strength of the QPO, the light curve contains the
product of their waves. The product of two waves is the sum of two other waves:

.. math::

    \cos A \cos B = \frac{1}{2}\cos(A + B) + \frac{1}{2}\cos(A - B).

So, noise at 1 Hz that changes the strength of a QPO at 4 Hz gives new waves at 5 Hz and 3 Hz, with phases
that depend on those of the noise and of the QPO. The first is linked at the pair (1, 4) Hz, whose sum is
5 Hz: this is a point of the cross. The second is linked at the pair (1, 3) Hz, whose sum is 4 Hz: this is
a point of the hypotenuse. The noise at the other frequencies gives the other points of the two lines.

The simplest link between noise and QPO, then, gives a web. To show the cross and the hypotenuse alone, the
animation keeps only one of the two new waves. This shows what the patterns mean, but not how a black hole
produces them, which is still under study: see for example `Arur & Maccarone (2020)
<https://doi.org/10.1093/mnras/stz2784>`__.

In the light curves of real sources, the link is much weaker than here: the *squared* bicoherence of these
patterns is often between 0.01 and 0.1, and it takes many segments to see them.

This is the last of the :doc:`animations on the basics <basics>`.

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
