Choosing the Fourier transform method for event data
****************************************************

By default, event data are binned into a light curve with time resolution
``dt``, and the power spectrum is calculated from its fast Fourier transform
(FFT). For event data, the power spectra and cross spectra (and the functions
that calculate them) also accept ``ft_method="nufft"``, which uses the
non-uniform FFT (NUFFT) of the unbinned event times instead. This requires the optional
``finufft`` package (we recommend installing from conda-forge [#omp]_:
``conda install -c conda-forge finufft``). The dynamical spectra and the
variability spectra (e.g. ``LagSpectrum``, ``RmsSpectrum``) do not accept
``ft_method`` yet, and always bin the events. The NUFFT is calculated at the
same frequencies as the FFT, i.e. ``dt`` still sets the Nyquist frequency,
:math:`1 / (2\,dt)`. However, the event times are not rounded to the bins, which
makes a difference near and above the Nyquist frequency.

First: the power is not suppressed by binning. Binning for the light curve ends up
with the signal averaged over a bin time interval, which multiplies the power at
frequency :math:`f` by :math:`\mathrm{sinc}^2(\pi f\,dt)`.
For example, the FFT of a signal at 0.8 times the Nyquist frequency retains only
57 percent of its power (76 percent of its rms),
whereas the NUFFT recovers the full power at all frequencies.

Second: the power above the Nyquist frequency is not aliased. When binning, a
signal at a frequency :math:`f` above the Nyquist frequency appears at its
mirror below it, i.e. at :math:`1/dt - f`. For example, a signal at 1.2
times the Nyquist frequency appears in the FFT at 0.8 times the Nyquist
frequency, with 25 percent of its power (50 percent of its rms). Using NUFFT,
the signal alias below the Nyquist frequency does not appear.

The NUFFT is faster than the FFT when the light curve is sparse,
i.e. when the number of bins (per segment) would be much larger than the
number of events (in the segments).

.. code-block:: python

    from stingray import AveragedPowerspectrum

    pds = AveragedPowerspectrum.from_events(
        events, dt=0.001, segment_size=16, norm="leahy", ft_method="nufft"
    )

.. rubric:: Footnotes

.. [#omp] The ``pip`` wheel of ``finufft`` ships with its own OpenMP runtime,
   which can make the first NUFFT call hang or abort with "OMP: Error #15" if ``numba`` parallel code
   has already been run in the session.
