Time lags from Lomb-Scargle cross spectra
*****************************************

The Lomb-Scargle cross spectrum (:class:`~stingray.lombscargle.LombScargleCrossspectrum`)
measures the time lag between two light curves that have gaps, at frequencies too low for
the averaged cross spectrum. This page explains how the phases are calculated, and how
the lag errors are estimated.

Phases
======

The Lomb-Scargle transform of each light curve is calculated with times shifted by an
offset :math:`\tau`, which depends on the frequency and on the sampling times (Scargle
1989, ApJ 343, 874). After the sums, the transform is rotated back, so that its phase is
measured from a reference time :math:`t_{\rm ref}`, the same for both light curves. Then, the
phase of the cross spectrum gives the lag even if the light curves are sampled at different
times (different good time intervals, or time bins offset from each other).

How many independent powers?
============================

A single cross spectrum gives no information on the phase error: as for the coherence
(see :doc:`coherence`), we need to average :math:`M` independent estimates. For the
Lomb-Scargle cross spectrum, we average neighbouring frequencies with ``rebin`` or
``rebin_log``.

Neighbouring frequencies are independent only if their distance is larger than
:math:`1/T`, where :math:`T` is the time during which we have data. With gaps, the
frequencies are spaced by :math:`\delta f = 1/T_{\rm span}`, where :math:`T_{\rm span}` is
the time from the first to the last point, but the light curve only contains
:math:`T_{\rm GTI} < T_{\rm span}` seconds of data. So, a bin with ``m`` frequencies only
contains

.. math::

    M = m \, \delta f \, T_{\rm GTI}

independent powers (and at most ``m``). For an observation in low Earth orbit,
:math:`T_{\rm GTI}/T_{\rm span}` is about 0.6, and using ``m`` instead of :math:`M`
would underestimate the errors by about 30%.

The error formula, and where it stops working
=============================================

The phase error is the usual one (Bendat & Piersol 2010, *Random Data*):

.. math::

    \Delta\phi = \sqrt{\frac{1 - \gamma^2}{2 \gamma^2 M}},

where :math:`\gamma^2` is the raw coherence, with the bias from Poisson noise removed
(:func:`~stingray.fourier.raw_coherence`). This formula assumes that :math:`\gamma^2 M`
is large. When noise dominates, the phase becomes almost uniformly distributed between
:math:`-\pi` and :math:`\pi`, and the formula fails in a dangerous way: whenever the noise
makes the measured coherence larger than the true one, the error bar comes out much too
small.

To check this, we simulated pairs of light curves of red noise (a zero-centred Lorentzian
with half width 0.05 Hz and 30% rms), 100 counts/s, delayed by 0.5 s, with gaps like those
of a satellite in low Earth orbit (200 simulations). Grouping all lags by the error that the
formula predicts:

==================  ========================  =================================
Predicted error     68% of the true errors    True lag within the error bar
==================  ========================  =================================
< 0.2 rad           same as predicted         69% of the times
0.4 - 0.7 rad       1.5 rad                   36% of the times
0.7 - 1 rad         1.8 rad                   39% of the times
==================  ========================  =================================

Grouping instead by the measured :math:`\gamma^2 M`, the error bars are right (the true lag
falls within them 63-69% of the times) when :math:`\gamma^2 M \geq 6`, and too small below.
Pure noise gives :math:`\gamma^2 M \geq 6` only about 0.25% of the times. So,
``phase_lag`` and ``time_lag`` return an error of :math:`\pi` (half a period, for the time
lag) where the measured :math:`\gamma^2 M < 6`: there, the phase is unconstrained. This is
always the case before rebinning.

Different good time intervals
=============================

The same simulations give correct errors also when the time bins of the two light curves
are offset by half a bin. If the good time intervals differ (in our test, those of the
second light curve started 300 s later, so that ~10% of the exposure was not shared), the
error bars are about 30% *larger* than the true scatter. When possible, use the same good
time intervals for both light curves, for example with :func:`~stingray.gti.cross_two_gtis`.
