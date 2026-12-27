*****************************************
Stingray: Next-Generation Spectral Timing
*****************************************

.. image:: images/stingray_logo.png
   :width: 700
   :scale: 40%
   :alt: Stingray logo, outline of a stingray on top of a graph of the power spectrum of an X-ray binary
   :align: center

.. csv-table::
   :header: "Usage", "Release", "Development", "Community"
   :widths: auto
   :align: center

   |Python version|, |GitHub release|, |Build Status Master|, |Slack|
   |Docs|, |joss|, |Repo status|,  |pyOpenSci Peer-Reviewed|
   |License|, |doi|, |Coverage Status Master|, " "


Stingray is a Python library designed to perform time series analysis and related tasks on astronomical light curves.
It supports a range of commonly-used Fourier analysis techniques, as well as extensions for analyzing pulsar data, simulating data sets, and statistical modeling.
Stingray is designed to be easy to extend, and easy to incorporate into data analysis workflows and pipelines.

.. important::

   If you use Stingray for work presented in a publication or talk, please help the project by providing a proper :doc:`citation <citing>`.

.. note::

   Are you upgrading from Stingray 2? Some scripts need small changes, and some results are
   different: see :doc:`whats_new_3.0`.

Installation
============

Install Stingray with ``pip`` or ``conda``::

    $ pip install stingray

or::

    $ conda install -c conda-forge stingray

The :doc:`installation page <install>` lists the optional packages that make Stingray faster or
add features, and explains how to test your installation.

Where to start
==============

* **New to these methods?** The :doc:`animations on the basics <basics>` show what Fourier transforms,
  cross spectra and bispectra do, without any code.
* **New to Stingray?** The :doc:`first tutorial
  <notebooks/Spectral Timing/Spectral Timing Exploration>` goes through the analysis of a
  black hole binary observed with NICER, from the event file to power spectra, time lags and
  covariance spectra.
* **Looking for how to do something?** Each page of the :ref:`tutorials` covers a type of data
  or of analysis, with examples that you can copy.
* **Want to know where the numbers come from?** The pages under :ref:`methods` explain how
  Stingray calculates noise levels, error bars, coherence and time lags, and how far you can
  trust them.
* **Looking for a function or a class?** See the :doc:`api`.

All tutorials are Jupyter notebooks. To run them on your computer, clone the `notebooks repository
<https://github.com/StingraySoftware/notebooks>`_.

Features
========

**Data handling and simulation**

* loading event lists from FITS files of many X-ray missions (e.g. RXTE/PCA, NuSTAR/FPM, XMM-Newton/EPIC, NICER/XTI), and from :doc:`missions that you describe <instruments>`
* constructing light curves and time series from event data
* various operations on time series (e.g. addition, subtraction, joining, and truncation)
* Good Time Interval operations
* filling gaps in light curves with statistically sound fake data
* simulating a light curve with a given power spectrum
* simulating a light curve from another light curve and a 1-d (time) or 2-d (time-energy) impulse response
* simulating an event list from a given light curve *and* with a given energy spectrum

**Fourier methods**

* power spectra and cross spectra, also averaged, in Leahy, fractional rms, absolute rms and no normalization
* dynamical power spectra and cross spectra
* Lomb-Scargle power spectra and cross spectra, for data with gaps
* multitaper periodograms, that have less noise
* coherence, time lags and phase lags
* variability as a function of energy: rms, covariance and lag spectra
* bispectra and bicoherence
* power colors
* maximum likelihood and Bayesian fitting of power spectra, and searches for quasi-periodic oscillations
* corrections for dead time

**Other time series methods**

* pulsar searches with epoch folding, phase dispersion minimization, the :math:`Z^2_n` test and the :math:`H` test
* Gaussian Processes for QPO studies
* cross-correlation and autocorrelation functions
* Bayesian excess variance

**Future plans**

* phase-resolved spectroscopy of quasi-periodic oscillations
* Fourier-frequency-resolved spectroscopy
* full HEASARC-compatible mission support
* binary pulsar searches

We welcome feature requests: if you need a particular tool that's currently not available or have a new method you think might be usefully implemented in Stingray, please :doc:`get in touch <contributing>`!

Getting started
===============

.. toctree::
   :maxdepth: 1

   install
   basics
   notebooks/Spectral Timing/Spectral Timing Exploration.ipynb
   whats_new_3.0

.. _tutorials:

Tutorials
=========

.. toctree::
   :maxdepth: 2

   timeseries
   core
   gaps
   modeling
   pulsar
   simulator
   dataexplo

.. _methods:

Methods explained
=================

.. toctree::
   :maxdepth: 1

   ft_method
   error_bars
   cross_spectrum
   coherence
   lag_energy
   bispectrum
   lombscargle_lags
   deadtime
   instruments

Reference
=========

.. toctree::
   :maxdepth: 1

   api
   history

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

The project
===========

.. toctree::
   :maxdepth: 1

   contributing
   development
   ai_policy
   citing
   acknowledgements

.. |Python version| image:: https://img.shields.io/python/required-version-toml?tomlFilePath=https://raw.githubusercontent.com/stingraysoftware/stingray/main/pyproject.toml
   :alt: Python Version from PEP 621 TOML
.. |Build Status Master| image:: https://github.com/StingraySoftware/stingray/workflows/CI%20Tests/badge.svg
   :target: https://github.com/StingraySoftware/stingray/actions/
.. |Docs| image:: https://img.shields.io/badge/docs-latest-brightgreen.svg?style=flat
   :target: https://docs.stingray.science/
.. |Slack| image:: https://img.shields.io/badge/Join%20Our%20Community-Slack-blue
   :target: https://join.slack.com/t/stingraysoftware/shared_invite/zt-49kv4kba-mD1Y~s~rlrOOmvqM7mZugQ
.. |Coverage Status Master| image:: https://codecov.io/gh/StingraySoftware/stingray/branch/master/graph/badge.svg?token=FjWeFfhU9F
   :target: https://codecov.io/gh/StingraySoftware/stingray
.. |GitHub release| image:: https://img.shields.io/github/v/release/StingraySoftware/stingray
   :target: https://github.com/StingraySoftware/stingray/releases/latest
.. |joss| image:: https://joss.theoj.org/papers/10.21105/joss.07389/status.svg
   :target: https://doi.org/10.21105/joss.07389
.. |doi| image:: https://zenodo.org/badge/DOI/10.5281/zenodo.1490116.svg
   :target: https://doi.org/10.5281/zenodo.1490116
.. |Repo status| image:: https://www.repostatus.org/badges/latest/active.svg
   :alt: Project Status: Active – The project has reached a stable, usable state and is being actively developed.
   :target: https://www.repostatus.org/#active
.. |License| image:: https://img.shields.io/badge/License-MIT-yellow.svg
   :target: https://opensource.org/licenses/MIT
.. |pyOpenSci Peer-Reviewed| image:: https://pyopensci.org/badges/peer-reviewed.svg
   :target: https://github.com/pyOpenSci/software-submission/issues/201
