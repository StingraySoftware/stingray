Event lists, light curves and time series
*****************************************

X-ray telescopes record *events*: the arrival time and the energy of each photon. The tutorials below
start from there, and show how to load events, select the good time intervals, make light curves, and
work with any other quantity measured as a function of time.

.. toctree::
   :maxdepth: 1

   notebooks/EventList/EventList Tutorial.ipynb
   notebooks/Lightcurve/Lightcurve tutorial.ipynb
   notebooks/Lightcurve/Analyze light curves chunk by chunk - an example.ipynb
   notebooks/StingrayTimeseries/StingrayTimeseries Tutorial.ipynb
   notebooks/StingrayTimeseries/Working with weights and polarization.ipynb
   notebooks/Performance/Dealing with large data files.ipynb

**Related pages:** :doc:`error_bars` explains how to tell Stingray which kind of noise your light curve
has, and :doc:`instruments` how to read the event files of a mission that Stingray does not know.
