Data with gaps
**************

Many satellites cannot observe a source without interruptions, for example because the Earth hides it at
each orbit. The usual power spectrum needs data without gaps, so it cannot measure variability slower than
the longest uninterrupted interval. These tutorials show the methods that can.

.. toctree::
   :maxdepth: 1

   notebooks/GappyObservations/Treating gappy observations with Lomb-Scargle and GtiCorrPowerspectrum.ipynb
   notebooks/LombScargle/LombScarglePowerspectrum_tutorial.ipynb
   notebooks/LombScargle/LombScargleCrossspectrum_tutorial.ipynb

**Related pages:** :doc:`lombscargle_lags` explains how time lags and their error bars are calculated from
the Lomb-Scargle cross spectrum.
