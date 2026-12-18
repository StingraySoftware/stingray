Dealing with dead time
**********************

Stingray implements a few features to deal with instrumental dead time.
This is particularly useful in missions with long dead time, such as NuSTAR or IXPE.
In this tutorial, we will show the effects of dead time on X-ray observations, and explain how Stingray can help model it and, under some conditions, even correct for it.

.. toctree::
   :maxdepth: 2

   notebooks/Deadtime/Dead time model in Stingray.ipynb
   notebooks/Deadtime/FAD correction in Stingray.ipynb

Dead time and unbinned events (NUFFT)
=====================================

After each detected event, a non-paralyzable detector is blind for a fixed dead time
:math:`t_d`. This changes the white-noise level of the power spectrum: it is
:math:`2 f_\mathrm{live}^2` at low frequency (in Leahy normalization, where pure
Poisson noise gives 2, and with :math:`f_\mathrm{live}` the fraction of time the
detector is live), and it oscillates around 2 with a period of :math:`1/t_d` in
frequency.

How this looks in a power spectrum depends on whether the events were binned first.

* With ``ft_method="fft"``, the events are binned into a light curve of bin time
  ``dt``. Binning *folds* the noise above the Nyquist frequency :math:`1/(2\,dt)` back
  onto the frequencies below it (this is called aliasing). The result is the model of
  Zhang et al. 1995, :func:`stingray.deadtime.model.non_paralyzable_dead_time_model`.
* With ``ft_method="nufft"``, the Fourier transform is calculated directly from the
  arrival times, with no binning and no folding; ``dt`` only sets the highest
  frequency. The noise is then the unbinned model of Vikhlinin et al. 1994,
  :func:`stingray.deadtime.model.vikhlinin_dead_time_model` called without
  ``bin_time``. For a constant source this model is exact.

The two models are almost equal when ``dt`` is much shorter than the dead time, and
very different otherwise. For example, with :math:`t_d = 2.5` ms, 200 detected
counts/s and ``dt`` = 1/512 s, the NUFFT noise level at 160 Hz is 40% below the FFT
one. :meth:`~stingray.AveragedPowerspectrum.deadtime_correct` reads ``ft_method``
from the spectrum and picks the right model for you::

    pds = AveragedPowerspectrum.from_events(
        events, dt=1 / 512, segment_size=8, norm="leahy", ft_method="nufft")
    corrected = pds.deadtime_correct(dead_time=2.5e-3, rate=detected_rate)

The correction divides the whole spectrum by the noise model divided by 2. Simulations
show that, with the NUFFT, this also recovers the fractional rms of a real signal at
all frequencies, up to Nyquist. With the FFT it is accurate only well below Nyquist.
Near Nyquist the signal comes out too weak, because the binned model corrects for
folded noise, while a signal below the Nyquist frequency is not folded at all. This
comes on top of the usual loss of power from binning. In the example above, a
sinusoid at 156 Hz keeps only half of its power after the FFT correction. If you
need the power of a signal near the Nyquist frequency and the dead time is long
compared with ``dt``, use ``ft_method="nufft"``.
