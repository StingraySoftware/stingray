Simulations
***********

Simulated light curves are useful to test a method, or to know how uncertain a result is: simulate many
observations of the same source, analyze them all in the same way, and see how much the results change.
``stingray.simulator`` creates light curves and event lists from a power spectrum, or from the response of
the source to another signal (*impulse response*).

.. toctree::
   :maxdepth: 1

   notebooks/Simulator/Simulator Tutorial.ipynb
   notebooks/Simulator/Power Spectral Models.ipynb
   notebooks/Simulator/Lag Analysis.ipynb
   notebooks/Transfer Functions/TransferFunction Tutorial.ipynb
   notebooks/Transfer Functions/Data Preparation.ipynb

These notebooks explain step by step how the simulator works:

.. toctree::
   :maxdepth: 1

   notebooks/Simulator/Concepts/PowerLaw Spectrum.ipynb
   notebooks/Simulator/Concepts/Simulator.ipynb
   notebooks/Simulator/Concepts/Inverse Transform Sampling.ipynb
   notebooks/Simulator/Concepts/Simulate Event Lists With Inverse CDF.ipynb

.. rubric:: Choosing the rms and the red noise

To simulate a light curve with a power-law power spectrum of index 2::

    >>> from stingray.simulator import simulator
    >>> sim = simulator.Simulator(N=1024, mean=0.5, dt=0.125, rms=1.0)
    >>> lc = sim.simulate(2) # doctest: +IGNORE_WARNINGS

Here, ``N`` is the number of bins of the light curve, ``mean`` its mean value, ``dt`` the time
resolution, and ``rms`` the fractional rms amplitude, defined as the ratio of the standard deviation to
the mean. The rms is an *expected* value: like real light curves, each simulated one has its own random
variance, and the requested rms is recovered on average over many simulations.

By default, the simulated light curve is periodic, with no variability slower than the
light curve itself. A real observation is a short piece of a much longer signal, whose
slow variations appear in it as trends and leak into its power spectrum (red noise
leakage). To include them, use ``red_noise``: the simulator produces a light curve
``red_noise`` times longer and extracts a random piece of length ``N``, whose mean now
varies from one simulation to the next. A user-defined power spectrum must then be given
at the frequencies ``np.fft.rfftfreq(N * red_noise, d=dt)[1:]``. For steep spectra,
these variations of the mean can be large: for a power law with index 2 and
``red_noise=50``, they are as large as the mean itself.
