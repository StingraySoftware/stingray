Poisson noise, Gaussian noise and error bars
********************************************

Every measured light curve contains noise: even if the source is perfectly constant, the
points scatter around the mean. To study the variability of the source, Stingray needs to
know how much of the scatter is noise. There are two common cases:

* **Poisson noise.** The detector counts photons. If we expect :math:`N` photons in a time
  bin, the measured number has a variance (the square of the typical scatter) of :math:`N`.
  The counts alone are enough to know the noise.
* **Gaussian noise.** The light curve is a flux, a magnitude, a background-subtracted count
  rate... The variance is not equal to the value of each point anymore, and the only way to
  know the noise is from the error bars.

You choose between the two with the ``err_dist`` parameter of :class:`~stingray.Lightcurve`.

Which ``err_dist`` should I use?
================================

================  ===============  =====================================================
``err_dist``      Error bars       Noise used by Stingray
================  ===============  =====================================================
``"poisson"``     Yes or no        Calculated from the counts. The error bars are ignored
``"gauss"``       Yes              Calculated from the error bars
``"gauss"``       No               Zero, with a warning
``"none"``        Yes              Calculated from the error bars
``"none"``        No               Poisson noise, with a warning (see below for exceptions)
================  ===============  =====================================================

If you do not specify ``err_dist``, it is ``"poisson"`` when the light curve contains
counts (the default), and ``"none"`` when it contains count rates (``input_counts=False``).

:meth:`Lightcurve.read <stingray.Lightcurve.read>` uses the ``err_dist`` saved in the file,
if there is one. Files written by Stingray usually have it, plain text files do not. In this
case, the light curve will be ``"gauss"`` if the file contains error bars. If they are photon
counts, use ``Lightcurve.read(filename, fmt="ascii.csv", err_dist="poisson")``. Light curves
in the HEASARC format (``fmt="hea"``) with no error bars are read as ``"none"``, with a warning.

.. warning::

   Use ``"poisson"`` only if ``counts`` contains the number of photons *detected* in each
   bin, with no scaling and no background subtraction. If you multiply the photon counts by
   100, their variance becomes 10000 times larger, not 100 times, and the calculated noise
   will be wrong.

With Gaussian noise, the light curve can be in any unit. Here is a source with a flux of 5,
that oscillates by 10% every 10 seconds, measured with error bars of 0.5:

    >>> import numpy as np
    >>> from stingray import Lightcurve, AveragedPowerspectrum
    >>> rng = np.random.default_rng(1)
    >>> time = np.arange(0.5, 4096)
    >>> flux = 5 * (1 + 0.1 * np.sin(2 * np.pi * 0.1 * time))
    >>> err = np.full(time.size, 0.5)
    >>> lc = Lightcurve(time, rng.normal(flux, err), err=err, err_dist="gauss", dt=1)
    >>> pds = AveragedPowerspectrum(lc, segment_size=128, norm="leahy", silent=True)

In the Leahy normalization, noise has an average power of 2, for photon counts and for
Gaussian data alike. We can verify it at high frequencies, far from the oscillation:

    >>> assert np.isclose(np.mean(pds.power[pds.freq > 0.2]), 2, rtol=0.05)

The fractional rms of the oscillation, after the noise is subtracted, is the one we expect
from a sinusoid with an amplitude of 10%, :math:`0.1 / \sqrt{2} \approx 0.07`:

    >>> rms, rms_err = pds.compute_rms(0.08, 0.12)
    >>> assert np.abs(rms - 0.1 / np.sqrt(2)) < 3 * rms_err

How the noise is calculated
===========================

In a spectrum with no normalization, the average power of the noise is

* the number of photons :math:`N_{\mathrm{ph}}`, for Poisson noise;
* :math:`N_{\mathrm{bin}} \langle\sigma^2\rangle`, for Gaussian noise, where :math:`N_{\mathrm{bin}}`
  is the number of bins and :math:`\langle\sigma^2\rangle` is the mean of the squared error
  bars.

For photon counts with error bars :math:`\sigma=\sqrt{N}` the two are the same. This noise
level is used for the Leahy normalization, and to calculate the fractional rms, the
coherence, the errors on time lags, the upper limits on pulsations and the power colors.
Power and cross spectra, Lomb-Scargle spectra, :class:`~stingray.Multitaper`,
:class:`~stingray.CrossCorrelation` and the spectra in ``stingray.varenergyspectrum``
all follow these rules. In a cross spectrum, one light curve can be Poisson and the other
Gaussian.

The result is only as good as the error bars. If they are overestimated by 10%, the noise
level will be overestimated by about 20%. It is a good habit to plot the spectrum in the
Leahy normalization: if at high frequency, where the source does not vary, the power is
not 2, the error bars are probably wrong. The formula also assumes that the noise in each
bin is independent of the others: this is not true, for example, in a smoothed light curve.

Adding and subtracting light curves
===================================

The sum of two Poisson light curves is still Poisson. The *difference* is not: subtracting
the background reduces the counts, but the noise of the background adds up to that of the
source. Stingray does this for you: if you subtract two light curves, the result has
``err_dist="gauss"`` and the right error bars.

    >>> total = Lightcurve(time, rng.poisson(90, time.size), dt=1)
    >>> background = Lightcurve(time, rng.poisson(40, time.size), dt=1)
    >>> source = total - background
    >>> source.err_dist
    'gauss'
    >>> pds = AveragedPowerspectrum(source, segment_size=128, norm="leahy", silent=True)
    >>> assert np.isclose(np.mean(pds.power), 2, rtol=0.05)

If you subtract the arrays yourself, and create a Poisson light curve with the result, the
noise level is wrong, in this case 5.2 instead of 2.

What if there is no noise?
==========================

Simulated light curves can have no noise at all. In this case, say it explicitly, by setting
all error bars to zero. This is what :class:`~stingray.simulator.simulator.Simulator` does if
``poisson=False``. The Leahy normalization is not defined for these light curves, because it
compares the power with the noise. Use ``"frac"`` or ``"abs"`` instead.

Methods that treat noise in a different way
===========================================

* :meth:`Lightcurve.bexvar <stingray.Lightcurve.bexvar>` (Bayesian excess variance) only
  works with photon counts. It ignores the error bars, and gives a warning if ``err_dist``
  is not ``"poisson"``.
* The option ``poisson_subtract=True`` of the bispectrum classes is only valid for photon
  counts, and gives a warning otherwise. Gaussian noise does not change the average
  bispectrum, so there is nothing to subtract.
* :func:`~stingray.utils.excess_variance` and :class:`~stingray.CrossCorrelation` with
  ``norm="variance"`` do *not* assume Poisson noise if ``err_dist`` is ``"none"`` and there
  are no error bars. They do not subtract any noise, and give a warning.
