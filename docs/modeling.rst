Modeling
********

Stingray can fit models to power spectra and cross spectra, with maximum likelihood or Bayesian methods. The
fitting interface is built on top of `scipy <https://scipy.org/>`_ and `emcee
<https://emcee.readthedocs.io/>`_, and you can extend it with your own models. It can also model the light
curve directly, without calculating a power spectrum, with Gaussian Processes.

.. toctree::
   :maxdepth: 1

   notebooks/Modeling/ModelingExamples.ipynb
   notebooks/Modeling/GP_Modeling/GP_modeling_tutorial.ipynb

Gaussian Processes need some additional packages: see the :doc:`installation page <install>`.
