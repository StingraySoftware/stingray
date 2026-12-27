The basics, with animations
***************************

These animations explain what the main methods of Stingray do. You need no installation and no code: press the
buttons, move the sliders, and see what changes. If these methods are new to you, follow the order of the list:
the last animations use ideas from the first ones.

.. list-table::
   :widths: 45 55

   * - .. image:: _static/animations/fourier_transform.png
          :target: core.html#animation-fourier
          :alt: Animation of the Fourier transform
     - :ref:`What does a Fourier transform do? <animation-fourier>`

       It finds which frequencies are present in a light curve. Wind the light curve around a circle, and build
       its power spectrum one frequency at a time.
   * - .. image:: _static/animations/pulsar.png
          :target: pulsar.html#animation-pulsar
          :alt: Animation of a pulsar
     - :ref:`What is a pulsar? <animation-pulsar>`

       It is a star that works like a lighthouse. Rotate it, collect its photons, and fold them to see the
       pulses.
   * - .. image:: _static/animations/cross_spectrum.png
          :target: cross_spectrum.html#animation-cross-spectrum
          :alt: Animation of the cross spectrum
     - :ref:`What does a cross spectrum do? <animation-cross-spectrum>`

       It measures the delay between two light curves, for example in two energy bands, separately for slow
       and fast variations. Change the delay, and see the phase lag and the time lag.
   * - .. image:: _static/animations/coherence.png
          :target: coherence.html#animation-coherence
          :alt: Animation of the coherence
     - :ref:`What does the coherence measure? <animation-coherence>`

       It tells how much of the variability in one energy band can be predicted from the other. Add noise, or
       a second component, and see how the coherence changes.
   * - .. image:: _static/animations/bispectrum.png
          :target: bispectrum.html#animation-bispectrum
          :alt: Animation of the bispectrum
     - :ref:`What does a bispectrum do? <animation-bispectrum>`

       It finds links between waves at different frequencies, that the power spectrum cannot see. Compare
       signals with the same power spectrum, and discover the patterns of quasi-periodic oscillations.

All the data are simulated in your browser, and the calculations are the same as in Stingray. To do them with
your own data, continue with the :ref:`tutorials`.
