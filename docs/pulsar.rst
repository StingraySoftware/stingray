Pulsars
*******

The subpackage ``stingray.pulse`` contains tools to analyze (X-ray) pulsar data, in particular to search for
periodic signals. Many of these methods work with any strictly periodic signal (whose frequency can also
change slowly with time) in the presence of noise from the instrument.

.. rubric:: What is a pulsar?

A pulsar is a rotating neutron star, the very dense remnant of a massive star. Its magnetic axis is usually
tilted with respect to the rotation axis, and most of the radiation we detect comes from close to the
magnetic poles, or in beams above them. So, the star does not really pulsate: it works like a lighthouse,
and we see a pulse each time that a beam points close to the Earth. The fastest known pulsars make more
than 700 turns per second; others need several minutes for a single turn.

In X-rays, we often detect only a few photons in each turn, or less than one, and the single pulses are
invisible. But if we know the rotation period, we can divide the observation into pieces as long as one
turn, and sum them all: this is called *folding*, and the result is the *pulse profile*.

.. _animation-pulsar:

Press "Rotate" to start the star. Then add more photons, and change the tilt of the beams and the period
used for folding. The star makes one turn in 2 s: "Use the real period" goes back to this value.

.. raw:: html

   <link rel="stylesheet" href="_static/animations/animations.css">
   <div class="stingray-animation" data-animation="pulsar">
     <img src="_static/animations/pulsar.png"
          alt="A rotating star with two opposite beams, the arrival times of its photons, and the pulse
               profile, with one strong pulse per turn">
   </div>
   <script defer src="_static/animations/common.js"></script>
   <script defer src="_static/animations/pulsar.js"></script>

Things to notice:

* it is difficult to recognize the pulses from the arrival times of the photons, but the pulse profile shows
  them clearly;
* if the beams are aligned with the rotation axis (tilt of 0°), there are no pulses, even if the star rotates;
* with a tilt of 90°, we see both poles, and there are two equal pulses per turn. From these data alone, we
  could think that the period is half of the real one;
* a small error in the folding period makes the pulse wider, or cancels it. The longer the observation, the
  smaller the error needs to be: add some hundreds of seconds, and try again.

When we do not know the period, we try many of them and look for the profile that is least flat: this is a
*pulsation search*, and the first tutorial below shows how to do it.

This is a simplified pulsar: the gravity of a real neutron star bends the light, and makes the two poles
visible for a longer part of each turn.

Next animation: :ref:`what does a cross spectrum do? <animation-cross-spectrum>` (:doc:`see them all <basics>`).

.. rubric:: Tutorials

.. toctree::
   :maxdepth: 1

   notebooks/Pulsar/Pulsar search with epoch folding and Z squared.ipynb
   notebooks/Pulsar/Phase Dispersion Minimization.ipynb

For an example with real data, see the tutorial on the :doc:`Crab pulsar <notebooks/LAXPC
analysis/laxpc_analysis>`.
