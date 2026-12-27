Fourier analysis
****************

The Fourier transform separates the fast variability of a source from the slow one. These tutorials show
how to calculate the power spectrum of a light curve or an event list, how to compare the variability in
two energy bands with the cross spectrum, and how to follow the variability when it changes with time.
The last ones cover methods that are often used together with Fourier analysis, or instead of it.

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
* :doc:`coherence` and :doc:`lag_energy`: how these quantities and their error bars are calculated from the
  cross spectrum;
* :doc:`deadtime`: what happens to the power spectrum of bright sources, and how to correct it;
* :doc:`gaps`: what to do when the observation is interrupted too often.
