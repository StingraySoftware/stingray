.. _api:

Stingray API
************

Library of Time Series Methods For Astronomical X-ray Data.

Base Class
==========
Most ``stingray`` classes are subclasses of a single class, :class:`stingray.StingrayObject`, which
implements most of the I/O functionality and common behavior (e.g. strategies to combine data and
make operations such as the sum, difference, or negation). This class is not intended to be
instantiated directly, but rather to be used as a base class for other classes. Any class wanting
to inherit from :class:`stingray.StingrayObject` should define a ``main_array_attr`` attribute, which
defines the name of the attribute that will be used to store the "independent variable" main data array.
For example, for all time series-like objects, the main array is the time array, while for the
periodograms the main array is the frequency array.
All arrays sharing the length (not the shape: they might be multi-dimensional!) of the main array are called
"array attributes" and are accessible through the ``array_attrs`` method.
When applying a mask or any other selection to a :class:`stingray.StingrayObject`,
all array attributes are filtered in the same way. Some array-like attributes might have the same length
by chance, in this case the user or the developer should add these to the ``not_array_attr`` attribute.
For example, :class:`stingray.StingrayTimeseries` has ``gti`` among the not_array_attrs, since it is an
array but not related 1-to-1 to the main array, even if in some cases it might happen to have the same numbers
of elements of the main array, which is ``time``.

StingrayObject
--------------

.. autoclass:: stingray.StingrayObject
   :members:

----

Data Classes
============

These classes define basic functionality related to common data types and typical methods
that apply to these data types, including basic read/write functionality. Currently
implemented are :class:`stingray.StingrayTimeseries`, :class:`stingray.Lightcurve` and
:class:`stingray.events.EventList`.

All time series-like data classes inherit from :class:`stingray.StingrayTimeseries`, which
implements most of the common functionality. The main data array is stored in the ``time``
attribute.
Good Time Intervals (GTIs) are stored in the ``gti`` attribute, which is a list of 2-tuples or 2-lists
containing the start and stop times of each GTI. The ``gti`` attribute is not an array attribute, since
it is not related 1-to-1 to the main array, even if in some cases it might happen to have the same number
of elements of the main array. It is by default added to the ``not_array_attr`` attribute.


StingrayTimeseries
------------------

.. autoclass:: stingray.StingrayTimeseries
   :members:

----

Lightcurve
----------

.. autoclass:: stingray.Lightcurve
   :members:

----

EventList
---------

.. autoclass:: stingray.events.EventList
   :members:

----


Event list functions
--------------------

.. autofunction:: stingray.events.simple_events_from_lc

----


Fourier Products
================

These classes implement commonly used Fourier analysis products, most importantly :class:`~stingray.Crossspectrum` and
:class:`~stingray.Powerspectrum`, along with the variants for averaged cross/power spectra.

Crossspectrum
-------------

.. autoclass:: stingray.Crossspectrum
   :members:

----

Cross-detector spectral matrix
------------------------------

The cross-spectral matrix of two energy bands, built by crossing two detectors so that no
Poisson noise level has to be subtracted. Its coherence is given by
:func:`stingray.fourier.cross_detector_coherence`.

.. autofunction:: stingray.crossspectrum.cross_detector_spectral_matrix

.. autoclass:: stingray.crossspectrum.CrossDetectorSpectralMatrix

----

Powerspectrum
-------------

.. autoclass:: stingray.Powerspectrum
   :members:
   :private-members:
   :inherited-members:

----

AveragedCrossspectrum
---------------------

.. autoclass:: stingray.AveragedCrossspectrum
   :members:
   :inherited-members:

----


AveragedPowerspectrum
---------------------

.. autoclass:: stingray.AveragedPowerspectrum
   :members:
   :inherited-members:

----

Dynamical Crossspectrum
-----------------------

.. autoclass:: stingray.DynamicalCrossspectrum
   :members:
   :inherited-members:

----

Dynamical Powerspectrum
-----------------------

.. autoclass:: stingray.DynamicalPowerspectrum
   :members:
   :inherited-members:

----

GtiCorrPowerspectrum
--------------------

.. autoclass:: stingray.GtiCorrPowerspectrum
   :members:
   :inherited-members:

----

Multitaper
----------

.. autoclass:: stingray.multitaper.Multitaper
   :members:
   :inherited-members:

----

Lomb-Scargle Crossspectrum
--------------------------

.. autoclass:: stingray.LombScargleCrossspectrum
   :members:
   :inherited-members:

----

Lomb-Scargle Powerspectrum
--------------------------

.. autoclass:: stingray.LombScarglePowerspectrum
   :members:
   :inherited-members:

----

CrossCorrelation
----------------

.. autoclass:: stingray.CrossCorrelation
   :members:

----

AutoCorrelation
---------------

.. autoclass:: stingray.AutoCorrelation
   :members:
   :inherited-members:

----

Spectrum constructor functions
------------------------------

These build cross and power spectra directly from the various input containers, without
going through the class constructors.

.. autofunction:: stingray.crossspectrum.crossspectrum_from_time_array
.. autofunction:: stingray.crossspectrum.crossspectrum_from_events
.. autofunction:: stingray.crossspectrum.crossspectrum_from_lightcurve
.. autofunction:: stingray.crossspectrum.crossspectrum_from_timeseries
.. autofunction:: stingray.crossspectrum.crossspectrum_from_lc_iterable
.. autofunction:: stingray.powerspectrum.powerspectrum_from_time_array
.. autofunction:: stingray.powerspectrum.powerspectrum_from_events
.. autofunction:: stingray.powerspectrum.powerspectrum_from_lightcurve
.. autofunction:: stingray.powerspectrum.powerspectrum_from_timeseries
.. autofunction:: stingray.powerspectrum.powerspectrum_from_lc_iterable
.. autofunction:: stingray.lombscargle.lscrossspectrum_from_lightcurve

----

Cross spectrum functions
------------------------

The public functions of ``stingray.crossspectrum`` that are not constructors: the
single-trial p-value of a cospectrum power, and the flux generator that the averaged
spectra are built from.

.. autofunction:: stingray.crossspectrum.cospectra_pvalue
.. autofunction:: stingray.crossspectrum.get_flux_generator

----

Dead-Time Corrections
---------------------

.. automodule:: stingray.deadtime.fad
   :members:
   :imported-members:

.. automodule:: stingray.deadtime.crosstalk
   :members:
   :imported-members:

.. automodule:: stingray.deadtime.model
   :members:
   :imported-members:

----


Higher-Order Fourier and Spectral Timing Products
=================================================

These classes implement higher-order Fourier analysis products (e.g. :class:`~stingray.bispectrum.Bispectrum`) and
Spectral Timing related methods taking advantage of both temporal and spectral information in
modern data sets.

Bispectrum
----------

.. autoclass:: stingray.bispectrum.Bispectrum
   :members:

----

AveragedBispectrum
------------------

.. autoclass:: stingray.bispectrum.AveragedBispectrum
   :members:
   :inherited-members:

----

CrossBispectrum
---------------

.. autoclass:: stingray.bispectrum.CrossBispectrum
   :members:

----

AveragedCrossBispectrum
-----------------------

.. autoclass:: stingray.bispectrum.AveragedCrossBispectrum
   :members:
   :inherited-members:

----

Dynamical Bispectrum
--------------------

.. autoclass:: stingray.bispectrum.DynamicalBispectrum
   :members:
   :inherited-members:

----

Dynamical CrossBispectrum
-------------------------

.. autoclass:: stingray.bispectrum.DynamicalCrossBispectrum
   :members:
   :inherited-members:

----


VarEnergySpectrum
-----------------
Abstract base class for spectral timing products including
both variability and spectral information.

.. autoclass:: stingray.varenergyspectrum.VarEnergySpectrum
   :members:

----

RmsEnergySpectrum
-----------------

.. autoclass:: stingray.varenergyspectrum.RmsEnergySpectrum
   :members:
   :inherited-members:

----

LagEnergySpectrum
-----------------

.. autoclass:: stingray.varenergyspectrum.LagEnergySpectrum
   :members:
   :inherited-members:

----

ExcessVarianceSpectrum
----------------------

.. autoclass:: stingray.varenergyspectrum.ExcessVarianceSpectrum
   :members:
   :inherited-members:

----

CountSpectrum
-------------

.. autoclass:: stingray.varenergyspectrum.CountSpectrum
   :members:
   :inherited-members:

----

RmsSpectrum
-----------

.. autoclass:: stingray.varenergyspectrum.RmsSpectrum
   :members:
   :inherited-members:

----

LagSpectrum
-----------

.. autoclass:: stingray.varenergyspectrum.LagSpectrum
   :members:
   :inherited-members:

----

CovarianceSpectrum
------------------

.. autoclass:: stingray.varenergyspectrum.CovarianceSpectrum
   :members:
   :inherited-members:

----

ComplexCovarianceSpectrum
-------------------------

.. autoclass:: stingray.varenergyspectrum.ComplexCovarianceSpectrum
   :members:
   :inherited-members:

----

Bispectrum constructor functions
--------------------------------

These build bispectra and cross bispectra directly from the various input containers,
without going through the class constructors.

.. autofunction:: stingray.bispectrum.bispectrum_from_time_array
.. autofunction:: stingray.bispectrum.bispectrum_from_events
.. autofunction:: stingray.bispectrum.bispectrum_from_lightcurve
.. autofunction:: stingray.bispectrum.bispectrum_from_stingray_timeseries
.. autofunction:: stingray.bispectrum.bispectrum_from_lc_iterable
.. autofunction:: stingray.bispectrum.crossbispectrum_from_time_array
.. autofunction:: stingray.bispectrum.crossbispectrum_from_events
.. autofunction:: stingray.bispectrum.crossbispectrum_from_lightcurve
.. autofunction:: stingray.bispectrum.crossbispectrum_from_stingray_timeseries
.. autofunction:: stingray.bispectrum.crossbispectrum_from_lc_iterable

----

Variability-energy spectrum functions
-------------------------------------

.. autofunction:: stingray.varenergyspectrum.get_non_overlapping_ref_band

----

Phase-resolved spectroscopy of QPOs
-----------------------------------

These functions reconstruct the waveform of quasi-periodic oscillations (QPOs) in different energy
bands, with the method of `Ingram & van der Klis (2015) <https://doi.org/10.1093/mnras/stu2373>`_ and
`Ingram et al. (2016) <https://arxiv.org/abs/1607.02866>`_. See the example in
:func:`~stingray.spectroscopy.get_phase_lag`.

.. automodule:: stingray.spectroscopy
   :members:

----


Utilities
=========

Commonly used utility functionality, including Good Time Interval operations and input/output
helper methods.

Base Fourier methods
--------------------

.. automodule:: stingray.fourier
   :members:
   :imported-members:

Statistical Functions
---------------------

.. automodule:: stingray.stats
   :members:
   :imported-members:

GTI Functionality
-----------------
.. automodule:: stingray.gti
   :members:
   :imported-members:

Filter Functionality
--------------------

.. automodule:: stingray.filters
   :members:

I/O Functionality
-----------------

.. automodule:: stingray.io
   :members:

Mission-specific I/O
--------------------

.. automodule:: stingray.mission_support.missions
   :members:

.. automodule:: stingray.mission_support.instruments
   :members:

.. automodule:: stingray.mission_support.rxte
   :members:

.. automodule:: stingray.mission_support.chandra
   :members:


Other Utility Functions
-----------------------

.. automodule:: stingray.utils
   :members:
   :imported-members:

Modeling
========

This subpackage defines classes and functions related to parametric modelling of various types of
data sets. Currently, most functionality is focused on modelling Fourier products (especially
power spectra and averaged power spectra), but rudimentary functionality exists for modelling
e.g. light curves.


.. _loglikelihoods:

Log-Likelihood Classes
----------------------

These classes define basic log-likelihoods for modelling time series and power spectra.
:class:`stingray.modeling.LogLikelihood` is an abstract base class, i.e. a template for creating
user-defined log-likelihoods and should not be instantiated itself. Based on this base class
are several definitions for a :class:`stingray.modeling.GaussianLogLikelihood`, appropriate for
data with normally distributed uncertainties, a :class:`stingray.modeling.PoissonLogLikelihood`
appropriate for photon counting data, and a :class:`stingray.modeling.PSDLogLikelihood`
appropriate for (averaged) power spectra.

.. autoclass:: stingray.modeling.LogLikelihood
   :members:
   :inherited-members:

.. autoclass:: stingray.modeling.GaussianLogLikelihood
   :members:
   :inherited-members:

.. autoclass:: stingray.modeling.PoissonLogLikelihood
   :members:
   :inherited-members:

.. autoclass:: stingray.modeling.PSDLogLikelihood
   :members:
   :inherited-members:

.. autoclass:: stingray.modeling.LaplaceLogLikelihood
   :members:
   :inherited-members:

----

Posterior Classes
-----------------

These classes define basic posteriors for parametric modelling of time series and power spectra, based on
the log-likelihood classes defined in :ref:`loglikelihoods`. :class:`stingray.modeling.Posterior` is an
abstract base class laying out a basic template for defining posteriors. As with the log-likelihood classes
above, several posterior classes are defined for a variety of data types.

Note that priors are **not** pre-defined in these classes, since they are problem dependent and should be
set by the user. The convenience function :func:`stingray.modeling.set_logprior` can be useful to help set
priors for these posterior classes.

.. autoclass:: stingray.modeling.Posterior
   :members:
   :inherited-members:

.. autoclass:: stingray.modeling.GaussianPosterior
   :members:
   :inherited-members:

.. autoclass:: stingray.modeling.PoissonPosterior
   :members:
   :inherited-members:

.. autoclass:: stingray.modeling.PSDPosterior
   :members:
   :inherited-members:

.. autoclass:: stingray.modeling.LaplacePosterior
   :members:
   :inherited-members:

----

Parameter Estimation Classes
----------------------------

These classes implement functionality related to parameter estimation. They define basic ``fit`` and
``sample`` methods using ``scipy.optimize`` and ``emcee``, respectively, for optimization and Markov Chain Monte
Carlo sampling. :class:`stingray.modeling.PSDParEst` implements some more advanced functionality for modelling
power spectra, including both frequentist and Bayesian searches for (quasi-)periodic signals.

.. autoclass:: stingray.modeling.ParameterEstimation
   :members:

.. autoclass:: stingray.modeling.PSDParEst
   :members:
   :inherited-members:

----

Auxiliary Classes
-----------------

These are helper classes instantiated by :class:`stingray.modeling.ParameterEstimation` and its subclasses to
organize the results of model fitting and sampling in a more meaningful, easily accessible way.

.. autoclass:: stingray.modeling.OptimizationResults
   :members:
   :private-members:

.. autoclass:: stingray.modeling.SamplingResults
   :members:
   :private-members:

----

Convenience Functions
---------------------

These functions are designed to help the user perform common tasks related to modelling and parameter
estimation. In particular, the function :func:`stingray.modeling.set_logprior` is designed to
help users set priors in their :class:`stingray.modeling.Posterior` subclass objects.

.. autofunction:: stingray.modeling.set_logprior

.. automodule:: stingray.modeling.scripts
   :members:
   :imported-members:

----

Gaussian Process Modeling
-------------------------

.. automodule:: stingray.modeling.gpmodeling
   :members:

----

Pulsar
======

This submodule broadly defines functionality related to (X-ray) pulsar data analysis, especially
periodicity searches.

.. automodule:: stingray.pulse
   :members:
   :imported-members:

.. automodule:: stingray.pulse.accelsearch
   :members:

Simulator
=========

This submodule defines extensive functionality related to simulating spectral-timing data sets,
including transfer and window functions, simulating light curves from power spectra for a range
of stochastic processes.


.. autoclass:: stingray.simulator.simulator.Simulator
   :members:
   :undoc-members:

.. automodule:: stingray.simulator.transfer
   :members:

Exceptions
==========

Some basic Stingray-related errors and exceptions.

.. autoclass:: stingray.exceptions.StingrayError
   :members:
   :undoc-members:

.. autoclass:: stingray.exceptions.StingrayWarning
   :members:

.. autoclass:: stingray.modeling.posterior.PriorUndefinedError
   :members:

.. autoclass:: stingray.modeling.posterior.LikelihoodUndefinedError
   :members:

.. autoclass:: stingray.modeling.posterior.IncorrectParameterError
   :members:
