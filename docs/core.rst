Fourier analysis
****************

The Fourier transform separates the fast variability of a source from the slow one. These tutorials show
how to calculate the power spectrum of a light curve or an event list, how to compare the variability in
two energy bands with the cross spectrum, and how to follow the variability when it changes with time.
The last ones cover methods that are often used together with Fourier analysis, or instead of it.

.. rubric:: What does a Fourier transform do?

It winds the light curve around a circle, at a given number of turns per second (the *frequency*). If the
signal repeats at that frequency, its high points always fall on the same side of the circle, and the
centre of the wound curve moves away from the middle. If not, they fall on all sides and cancel out. The
power spectrum shows, for each frequency, the square of the distance of the centre from the middle.

.. _animation-fourier:

Press "Wind the light curve" to see how the curve is made, and "Try all frequencies" to build the power
spectrum: the grey line is the whole power spectrum, and the frequencies that you have tried are in orange.
Then move the frequency yourself, and try the other signals.

.. raw:: html

   <link rel="stylesheet" href="_static/animations/animations.css">
   <div class="stingray-animation" data-animation="fourier_transform">
     <img src="_static/animations/fourier_transform.png"
          alt="A light curve, the same light curve wound around a circle at the frequency of the signal,
               and its power spectrum, with a peak at that frequency">
   </div>
   <script defer src="_static/animations/common.js"></script>
   <script defer src="_static/animations/fourier_transform.js"></script>

Things to notice:

* a wave gives a single peak at its frequency, and two waves give two peaks;
* pulses that repeat once per second give peaks at 1 Hz, but also at 2, 3... Hz: these are the *harmonics*,
  that appear whenever a periodic signal is not a simple wave;
* in the last signal, the wave is hard to see in the light curve because of the photon noise, but its peak
  is clear in the power spectrum.

The dots are the frequencies at which Stingray calculates the power spectrum: multiples of :math:`1/T`,
where :math:`T` = 4 s is the length of the light curve. The peaks are about :math:`1/T` wide: with a longer
observation, they become narrower.

Next animation: :ref:`what is a pulsar? <animation-pulsar>` (:doc:`see them all <basics>`).

.. rubric:: Tutorials

.. toctree::
   :maxdepth: 1

   notebooks/Powerspectrum/Powerspectrum_tutorial.ipynb
   notebooks/Crossspectrum/Crossspectrum_tutorial.ipynb
   notebooks/DynamicalPowerspectrum/DynamicalPowerspectrum_tutorial_[fake_data].ipynb
   notebooks/DynamicalPowerspectrum/DynamicalPowerspectrum_tutorial_[real_data].ipynb
   notebooks/Bispectrum/bispectrum_tutorial.ipynb
   notebooks/Multitaper/multitaper_example.ipynb
   notebooks/Window Functions/window_functions.ipynb
   notebooks/CrossCorrelation/cross_correlation_notebook.ipynb
   notebooks/Bexvar/Bexvar tutorial.ipynb

**Related pages:**

* :doc:`ft_method`: for event data, you can choose between two ways to calculate the Fourier transform;
* :doc:`error_bars`: how the noise level of the power spectrum is calculated;
* :doc:`cross_spectrum`: what phase lags and time lags are, and how to calculate them;
* :doc:`coherence` and :doc:`lag_energy`: how these quantities and their error bars are calculated from the
  cross spectrum;
* :doc:`bispectrum`: how to find links between the variability at different frequencies;
* :doc:`deadtime`: what happens to the power spectrum of bright sources, and how to correct it;
* :doc:`gaps`: what to do when the observation is interrupted too often.
