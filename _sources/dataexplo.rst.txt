More Data Exploration
*********************

These notebook tutorials show some ways to explore data with
Stingray.


A quick look at a NuSTAR observation
====================================

Stingray transparently loads datasets from many HEASOFT-supported missions.
In this Tutorial, we will show an example quicklook of a NuSTAR observation.

.. toctree::
   :maxdepth: 2

   notebooks/DataQuickLook/Quicklook NuSTAR data with Stingray.ipynb

A quick look of LAXPC data analysis
===================================

Stingray now can also read event files and GTI from AstroSat LAXPC mission.
Here is a tutorial on how to load a test observation of Crab pulsar and work 
with various aspects of LAXPC observation (e.g. energy dependent analysis, 
layer dependent extraction, etc.)

.. toctree::
   :maxdepth: 2

   notebooks/LAXPC analysis/laxpc_analysis.ipynb


Treating gappy observations: Lomb-Scargle and GtiCorrPowerspectrum
==================================================================

In this Tutorial, we will show how to study very slow variability in a light curve
with frequent gaps, using the Lomb-Scargle periodogram and cross spectrum, and the
``GtiCorrPowerspectrum``.

.. toctree::
   :maxdepth: 2

   notebooks/GappyObservations/Treating gappy observations with Lomb-Scargle and GtiCorrPowerspectrum.ipynb

