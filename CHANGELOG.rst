v2.5.0 (2026-12-24)
-------------------

Deprecations
^^^^^^^^^^^^

- ``Covariancespectrum`` and ``AveragedCovariancespectrum`` are deprecated and will be removed in Stingray 3.0: use ``stingray.varenergyspectrum.CovarianceSpectrum`` instead. (`#1141 <https://github.com/StingraySoftware/stingray/pull/1141>`__)


New Features
^^^^^^^^^^^^

- Model parameters can be passed to likelihoods, posteriors, and fitting functions in ``stingray.modeling`` as a dictionary, ``{"parameter name": value}``, without keeping track of which ones are frozen or tied. (`#1122 <https://github.com/StingraySoftware/stingray/pull/1122>`__)


Bug Fixes
^^^^^^^^^

- ``Crossspectrum`` and ``AveragedCrossspectrum`` are no longer zero for light curves created with ``input_counts=False``. (`#978 <https://github.com/StingraySoftware/stingray/pull/978>`__)
- ``Lightcurve.rebin()``, ``join()`` and arithmetic between light curves keep ``err_dist``, which previously reset Gaussian light curves to Poisson and broke the normalization of their power spectra. (`#1079 <https://github.com/StingraySoftware/stingray/pull/1079>`__)
- ``estimate_segment_size()`` no longer fails when only ``min_counts`` is given. (`#1081 <https://github.com/StingraySoftware/stingray/pull/1081>`__)
- fill_bad_time_intervals no longer fails with "Empty GTIs" when every gap is longer than max_length; it returns a copy of the data, as when there are no gaps. (`#1092 <https://github.com/StingraySoftware/stingray/pull/1092>`__)
- ``unnormalize_periodograms()`` now uses ``n_bin`` instead of ``n_ph`` for Leahy normalization with ``variance``, matching ``normalize_leahy_from_variance()``. (`#1118 <https://github.com/StingraySoftware/stingray/pull/1118>`__)
- Fits of averaged or rebinned power spectra (``m > 1``) with ``PSDLogLikelihood`` and ``PSDPosterior`` used twice the correct log-likelihood: error bars were underestimated by a factor of about 1.4, and likelihood ratios overestimated by a factor of 2. (`#1121 <https://github.com/StingraySoftware/stingray/pull/1121>`__)
- Tied parameters are no longer counted as free by Gaussian and Poisson likelihoods, posteriors, and priors. (`#1122 <https://github.com/StingraySoftware/stingray/pull/1122>`__)
- MCMC walkers that start outside the prior can no longer drift away and contaminate the results of ``ParameterEstimation.sample()``. (`#1123 <https://github.com/StingraySoftware/stingray/pull/1123>`__)
- Fits in ``stingray.modeling`` report correct error bars with all fitting methods, respect the parameter bounds, and raise an error if they fail; failed simulations no longer count in the p-values of ``calibrate_lrt()`` and ``calibrate_highest_outlier()``. (`#1124 <https://github.com/StingraySoftware/stingray/pull/1124>`__)
- The Akaike and Bayesian information criteria (``aic`` and ``bic``) of fits in ``stingray.modeling`` now follow their definitions, instead of using half of the ``-2 log(likelihood)`` term. (`#1125 <https://github.com/StingraySoftware/stingray/pull/1125>`__)
- The Gelman-Rubin convergence statistic (``rhat``) of ``SamplingResults`` follows its definition, being close to 1 when the chains have converged, and ``nwalkers`` and ``niter`` are no longer swapped. (`#1126 <https://github.com/StingraySoftware/stingray/pull/1126>`__)
- ``fit_crossspectrum()`` fits the real part of the cross spectrum instead of its modulus, and no longer underestimates the amplitude of the signal when averaging few cross spectra. (`#1127 <https://github.com/StingraySoftware/stingray/pull/1127>`__)
- Fits in ``stingray.modeling`` find the best fit whatever the units of the power spectrum. Before, ``L-BFGS-B`` in particular could stop far from it if the powers were very small or very large. (`#1130 <https://github.com/StingraySoftware/stingray/pull/1130>`__)
- ``EventList.simulate_times()`` and ``simulator.base.simulate_times()`` no longer stretch the photon times, which slightly changed the frequency of pulsations, when good time intervals do not start and end at the edges of the light curve bins or some bins are missing. (`#1131 <https://github.com/StingraySoftware/stingray/pull/1131>`__)
- Fits warn that errors are not reliable also when the data cannot constrain all the parameters but numerical noise gives them a finite error, as in a power law with ``x_0`` free. (`#1137 <https://github.com/StingraySoftware/stingray/pull/1137>`__)
- ``Multitaper`` with ``lombscargle=True`` no longer overestimates the powers when the data have gaps. (`#1140 <https://github.com/StingraySoftware/stingray/pull/1140>`__)
- The ``multitaper_norm_power`` attribute of ``Multitaper`` has the same units with ``lombscargle=True`` as without it. (`#1140 <https://github.com/StingraySoftware/stingray/pull/1140>`__)
- ``Multitaper`` powers are no longer twice as large as those of ``Powerspectrum``, in all normalizations; for example, the Poisson noise level in Leahy normalization is now 2 instead of 4. (`#1140 <https://github.com/StingraySoftware/stingray/pull/1140>`__)
- ``AveragedCovariancespectrum`` now averages all the segments instead of using only the first one, and accepts a single light curve as reference band. (`#1141 <https://github.com/StingraySoftware/stingray/pull/1141>`__)
- ``Covariancespectrum`` and ``AveragedCovariancespectrum`` now build correct light curves from event lists, respect the ``ref_band_interest`` energy range, and exclude the upper edge of each energy band. (`#1141 <https://github.com/StingraySoftware/stingray/pull/1141>`__)
- ``Covariancespectrum.covar_error`` was typically 2 to 4 times too small; it now matches the scatter due to noise, also when the band of interest is as bright as the reference band. (`#1141 <https://github.com/StingraySoftware/stingray/pull/1141>`__)
- Printing a Stingray object no longer changes the NumPy print options for the rest of the Python session, so NumPy arrays print in full again. (`#1163 <https://github.com/StingraySoftware/stingray/pull/1163>`__)
- The fit summary and the MCMC summary now print their numbers correctly, instead of appending stray text such as ``.3f`` after deviance, figure of merit, summed residuals and acceptance fraction. (`#1164 <https://github.com/StingraySoftware/stingray/pull/1164>`__)
- ``histogram3d()`` no longer counts events whose third coordinate lies outside the given range, which previously could place them in a wrong bin. (`#1166 <https://github.com/StingraySoftware/stingray/pull/1166>`__)
- ``fit_sinc()`` now finds the position of the peak: a wrong derivative made the fit stay close to the starting value of the mean. (`#1167 <https://github.com/StingraySoftware/stingray/pull/1167>`__)
- ``Lightcurve.plot()`` and ``StingrayTimeseries.plot()`` now draw the curve and its error bars in the color given in ``marker`` (e.g. ``"r--"``), and in black when ``marker`` has no color. (`#1168 <https://github.com/StingraySoftware/stingray/pull/1168>`__)
- ``raw_coherence()``, ``bias_term()``, ``check_powers_for_intrinsic_coherence()`` and ``extract_pds_slice_around_freq()`` no longer crash on extended-precision (``np.longdouble``) inputs, which made ``CovarianceSpectrum`` fail on Linux and Intel machines. (`#1169 <https://github.com/StingraySoftware/stingray/pull/1169>`__)
- ``fit_sinc()`` no longer keeps the width fixed after an earlier call with ``obs_length``, and no longer changes the ``fixed`` dictionary passed by the user. (`#1178 <https://github.com/StingraySoftware/stingray/pull/1178>`__)


Internal Changes
^^^^^^^^^^^^^^^^

- Maintainers can backport a merged pull request to a maintenance branch by adding the label ``backport <branch>``, e.g. ``backport v2.4.x``. (`#1113 <https://github.com/StingraySoftware/stingray/pull/1113>`__)


v2.4.0 (2026-12-21)
-------------------

Breaking Changes
^^^^^^^^^^^^^^^^

- Stingray now requires Python 3.11 or later. The versions of NumPy, SciPy, Astropy and
  Matplotlib that Stingray is tested against no longer support Python 3.10, which itself
  reaches end of life in October 2026. ``pip`` reads this requirement, so users still on
  Python 3.10 keep being offered the last compatible release instead of a broken install.

  The declared minimum versions of the core dependencies are raised to NumPy 1.24,
  Astropy 5.3, SciPy 1.10 and Matplotlib 3.7. The previous floors (NumPy 1.17, Astropy
  4.0, SciPy 1.1, Matplotlib 3.0) predated Python 3.11 and so could never have been
  installed alongside it; nothing had tested them for years. The new floors are the
  oldest releases of each that support Python 3.11, and a ``py311-test-oldestdeps`` job
  now installs exactly those versions in CI, so the claim is checked rather than assumed.

  The ``stingray._astropy_init`` module is gone, and with it the ``__version__``
  attribute it added to each subpackage. It was a remnant of the Astropy package
  template, which regenerated the file and therefore asked that nothing else be kept in
  it; the template itself left with ``setup.py``. Its only remaining content was the
  import that defines ``stingray.__version__``, which now sits directly in
  ``stingray/__init__.py``. ``stingray.__version__`` is unchanged, but
  ``stingray.pulse.__version__``, and the same attribute on ``deadtime``, ``modeling``
  and ``simulator``, no longer exist. They were copies of the top-level value that
  nothing in the package or its documentation ever read. (`#1000 <https://github.com/StingraySoftware/stingray/pull/1000>`__)
- The packages for Gaussian-process modelling (``jax``, ``tinygp``, ``jaxns``, ``tfp-nightly``) moved from ``stingray[all]`` to a new ``stingray[gp]`` extra, so ``pip install stingray[all]`` no longer installs a nightly build of TensorFlow Probability. Install them with ``pip install "stingray[gp]"``. (`#1020 <https://github.com/StingraySoftware/stingray/pull/1020>`__)


Deprecations
^^^^^^^^^^^^

- Uniformize the keywords of ``stingray.utils.rebin_data_log`` with those of ``rebin_data`` (`#1047 <https://github.com/StingraySoftware/stingray/pull/1047>`__)


New Features
^^^^^^^^^^^^

- Enhanced phase-dispersion-minimisation search by enabling weighted events. (`#944 <https://github.com/StingraySoftware/stingray/pull/944>`__)
- Importing Stingray is faster (about 1.5 s less), because the Numba-accelerated functions of
  ``stingray.stats`` and ``stingray.fourier`` are now compiled the first time they are used, and
  cached on disk, instead of being compiled at every import. The new decorator
  ``stingray.utils.lazy_vectorize`` does the same for any ``numba.vectorize`` function with
  signatures. (`#985 <https://github.com/StingraySoftware/stingray/pull/985>`__)
- ``DynamicalPowerspectrum`` and ``DynamicalCrossspectrum`` now accept ``use_common_mean``,
  the option that ``AveragedPowerspectrum`` and ``AveragedCrossspectrum`` already had. With
  the default, ``True``, every segment is normalized by the mean count rate of the whole
  observation, exactly as before. With ``False``, each segment is normalized by its own mean
  count rate, which removes the effect of a changing count rate at constant fractional rms
  and makes the columns of the matrix directly comparable with each other.
  In that case the Poisson noise level of each segment is stored in
  ``DynamicalPowerspectrum.poisson_power`` and used by default in ``power_colors``. To
  support this, the averaged power spectrum now keeps the number of photons in each
  segment (``nphots_all``) when ``save_all=True``.
  ``compute_rms`` then returns the fractional rms of each segment relative to its own mean
  count rate, and accepts one Poisson level per segment. The averaged cross spectrum also
  keeps the number of photons in each segment when ``save_all=True``. (`#987 <https://github.com/StingraySoftware/stingray/pull/987>`__)
- Stingray's "SIMON says" warnings are now raised as ``StingrayWarning`` rather than as
  plain ``UserWarning``, so they can be silenced on their own::

      import warnings
      from stingray.exceptions import StingrayWarning

      warnings.filterwarnings("ignore", category=StingrayWarning)

  ``StingrayWarning`` subclasses ``UserWarning``, so existing filters and
  ``pytest.warns`` calls written against ``UserWarning`` keep matching. Note that this
  covers the warnings raised through ``simon()``; the other warnings Stingray raises
  directly through ``warnings.warn`` are still plain ``UserWarning`` for now. (`#1000 <https://github.com/StingraySoftware/stingray/pull/1000>`__)
- Putting p-values on a whole periodogram is 80-110x faster. ``chi2_logp`` was wrapped in
  ``np.vectorize``, a Python-level loop, so every element paid a separate call to
  ``scipy.stats.chi2.logsf``; it now evaluates whole arrays. ``pds_logprobability`` on a
  one-million-bin power spectrum takes 0.4 s instead of 47 s, and ``z2_n_logprobability`` on a
  million trial frequencies 0.6 s instead of 47 s. The results are unchanged to the last bit.

  ``chi2_logp`` now returns a scalar for scalar arguments, as the other statistics do, instead of a
  zero-dimensional array. (`#1006 <https://github.com/StingraySoftware/stingray/pull/1006>`__)
- ``Lightcurve.rebin()`` can retain partially exposed bins through the optional
  ``fracexp_limit`` argument, using input ``frac_exp`` when supplied and recording
  output exposure fractions with propagated Gaussian errors. (`#1029 <https://github.com/StingraySoftware/stingray/pull/1029>`__)


Bug Fixes
^^^^^^^^^

- ``Simulator.simple_ir`` now produces one impulse bin when the requested width is shorter than the time resolution. (`#896 <https://github.com/StingraySoftware/stingray/pull/896>`__)
- Fix ligthcurve breaking when err_dist=None and changed default err_dist to None to match docs (`#909 <https://github.com/StingraySoftware/stingray/pull/909>`__)
- The ``shift()`` method on ``Lightcurve`` and other ``StingrayTimeseries`` objects updates the ``tstart`` attribute correctly. (`#971 <https://github.com/StingraySoftware/stingray/pull/971>`__)
- The tests `test_get_mean_gaussian` and `test_get_mean_skew_gaussian` used exact floating-point equality (`==`) to compare results, which broke in JAX 0.10.x due to a 1-ULP change in how XLA compiles broadcast array division; replaced with `np.testing.assert_allclose`. (`#976 <https://github.com/StingraySoftware/stingray/pull/976>`__)
- Fix an issue with the z values in accelsearch, making z=0 always present in the list and dealing with non-integer multiples of delta_z (`#984 <https://github.com/StingraySoftware/stingray/pull/984>`__)
- The multi-trial probabilities in ``stingray.stats`` (e.g. ``z2_n_logprobability``) no longer raise
  ``OverflowError`` when the number of trials is a Python integer above 2**31. Single-precision inputs
  to these statistics, and to ``raw_coherence``, are now computed in double precision, also when Numba
  is not installed. Without Numba, these functions now return a scalar for scalar arguments, as the
  Numba-compiled versions do, instead of a zero-dimensional array.

  The lazily compiled functions of ``stingray.stats`` and ``stingray.fourier`` are safe to call from
  multiple threads: the first call no longer risks a ``RuntimeError``, or the compilation of only
  some of the signatures, when two threads reach it at the same time. (`#985 <https://github.com/StingraySoftware/stingray/pull/985>`__)
- Fixed incorrect results from the Lomb-Scargle fast Fourier transform
  (``lsft_fast``):

  * The sine and cosine sums from ``trig_sum`` were combined in the wrong
    order, putting every bin's phase ~π off. They are now bound as
    ``(S, C)``, matching ``lsft_slow`` and Astropy.
  * The normalization constant and the ``scos2``/``ssin2`` denominators used
    the number of frequencies ``len(freqs)`` where the observation count
    ``len(y)`` is required.
  * Bins with a degenerate sine basis (e.g. the exact Nyquist frequency on
    evenly sampled data) no longer return NaN: the imaginary part is set to
    zero where numerator and denominator both vanish, and recomputed from the
    direct sum elsewhere.
  * The default oversampling factor is now 10 instead of 5, improving
    accuracy at some extra computational cost. (`#990 <https://github.com/StingraySoftware/stingray/pull/990>`__)
- Fixed ``from stingray.gti import *`` failing because ``__all__`` listed a misspelled function name, and ``get_btis`` now accepts GTIs given as a plain list. (`#991 <https://github.com/StingraySoftware/stingray/pull/991>`__)
- Fixed ``_folding_search`` losing the last data point when the data length is a multiple of ``segment_size`` 
  (including the default ``segment_size=np.inf``). This affected ``epoch_folding_search``, ``z_n_search`` (slow path),
  and ``phase_dispersion_search``. (`#997 <https://github.com/StingraySoftware/stingray/pull/997>`__)
- Fixed vertical hue lines in power-color plots (hues of 45 and 225 degrees with the default reference angle), and state labels in ``plot_power_colors`` now follow a custom ``ref_angle``. (`#999 <https://github.com/StingraySoftware/stingray/pull/999>`__)
- ``stingray.utils.mad`` no longer behaves differently depending on whether the optional
  ``statsmodels`` package happens to be installed. It was imported from ``statsmodels``
  when available and otherwise fell back to a local copy that defaulted to ``axis=None``
  instead of the documented ``axis=0``, and that rounded the normalization constant to
  ``0.6745``. There is now a single implementation, built on
  ``scipy.stats.median_abs_deviation``, which returns exactly what ``statsmodels`` did.
  The medians are taken in at least double precision, as statsmodels took them: left in
  single precision the MAD of float32 samples around 1e8 comes out half as large again.
  Input carrying *more* than double precision now keeps it, which is a genuine
  improvement rather than a restoration -- statsmodels reduced float128 input to float64,
  discarding the precision such a caller has deliberately asked for.
  As a side effect ``import stingray`` no longer pulls in ``statsmodels``, which it was
  doing only for this one function, and is about half a second faster.

  The baseline fitting in ``stingray.utils.baseline_als`` now builds its sparse matrices
  with SciPy's sparse *array* classes rather than the ``spmatrix`` classes SciPy is
  retiring. The old spelling raised a ``DeprecationWarning`` on development versions of
  SciPy, which the test suite escalates to an error. The replacement was checked to give
  bit-for-bit identical baselines on flat, sloped, noisy and spiky input, and on series
  too short for the offset correction. (`#1000 <https://github.com/StingraySoftware/stingray/pull/1000>`__)
- ``z2_n_logprobability`` and ``p_multitrial_from_single_trial`` now return a result with the same
  shape as their input on every supported version of NumPy. They converted their input with
  ``np.double`` and ``np.longdouble``, which collapse a size-1 array to a scalar on NumPy 1.24 but
  not on NumPy 2. (`#1004 <https://github.com/StingraySoftware/stingray/pull/1004>`__)
- Rebinning integer counts (e.g. with ``Lightcurve.rebin``) by a factor that is not an integer no longer truncates the fractions of the old bins that each new bin covers. (`#1007 <https://github.com/StingraySoftware/stingray/pull/1007>`__)
- ``integrate_power_in_frequency_range`` weights each bin by the fraction of it inside the frequency range, so ranges that fall inside a single bin or extend past the first or last bin give the right power. (`#1012 <https://github.com/StingraySoftware/stingray/pull/1012>`__)
- ``Lightcurve.apply_gtis()`` keeps ``tstart`` a scalar instead of turning it into a per-bin array, which previously broke ``join()`` after applying GTIs. (`#1016 <https://github.com/StingraySoftware/stingray/pull/1016>`__)
- ``GtiCorrPowerspectrum`` no longer modifies the input ``Lightcurve`` in place when filling bad time intervals; it works on a copy, so the caller's light curve is left unchanged. (`#1017 <https://github.com/StingraySoftware/stingray/pull/1017>`__)
- ``stingray.modeling.gpmodeling`` works again with current releases of jax and jaxns 2.6, and its tests run instead of being marked as expected failures. (`#1020 <https://github.com/StingraySoftware/stingray/pull/1020>`__)
- Fix ``nearest_power_of_two`` returning the geometrically rather than arithmetically nearest power of two (e.g. 10 gave 16 instead of 8). (`#1030 <https://github.com/StingraySoftware/stingray/pull/1030>`__)
- Fix ``shift_and_add`` reading past the end of the spectra when ``nbins`` is wider than them, which added spurious powers and counts to the output. (`#1031 <https://github.com/StingraySoftware/stingray/pull/1031>`__)
- ``create_gti_from_condition`` now accepts ``dt`` as a float, and treats it as the bin width as documented, instead of widening each GTI by a full bin on each side. (`#1032 <https://github.com/StingraySoftware/stingray/pull/1032>`__)
- ``p_to_f`` no longer truncates the frequencies to integers when the periods are given as integers. (`#1033 <https://github.com/StingraySoftware/stingray/pull/1033>`__)
- ``split_gtis_by_exposure`` with ``new_interval_if_gti_sep`` no longer raises ``IndexError`` when no gap between GTIs is longer than it, and ``split_gtis_at_indices`` accepts an empty index list. (`#1034 <https://github.com/StingraySoftware/stingray/pull/1034>`__)
- Fix silent data loss in ``StingrayTimeseries.split_by_gti()`` when splitting gappy time series, correctly update segment ``tstart`` and ``tseg`` metadata, and handle single-point and empty light curves without reduction warnings. (`#1036 <https://github.com/StingraySoftware/stingray/pull/1036>`__)
- Average auxiliary PDS arrays pds1 and pds2 by the number of segments in avg_cs_from_iterables when use_common_mean=False. (`#1040 <https://github.com/StingraySoftware/stingray/pull/1040>`__)
- The paralyzable dead time filter no longer ends a long dead time early when a later event has a shorter one, which could happen with a variable dead time (``dt_sigma``). (`#1041 <https://github.com/StingraySoftware/stingray/pull/1041>`__)
- ``get_random_state`` now uses a seed of 0 instead of falling back to the global NumPy random state, so ``Simulator(random_state=0)`` and ``fill_bad_time_intervals(seed=0)`` give reproducible results. (`#1043 <https://github.com/StingraySoftware/stingray/pull/1043>`__)
- Fixed ``create_gti_mask`` and ``create_gti_mask_jit`` when skipping empty GTIs, applying ``min_length`` with ``safe_interval`` or array ``dt``, and returning filtered GTIs. (`#1045 <https://github.com/StingraySoftware/stingray/pull/1045>`__)
- ``power_color()`` no longer mutates the input ``power`` array or raises ``IndexError`` when ``freqs_to_exclude`` reaches the spectrum frequency boundaries. (`#1053 <https://github.com/StingraySoftware/stingray/pull/1053>`__)
- ``Lightcurve`` slicing now clips slice bounds that fall outside the light curve, as NumPy does, instead of raising ``IndexError``. (`#1055 <https://github.com/StingraySoftware/stingray/pull/1055>`__)
- ``ts[i]`` on a ``StingrayTimeseries`` or ``EventList`` now accepts negative integer indices, such as ``ts[-1]``, and raises ``IndexError`` for indices outside the data, instead of failing with ``TypeError``. (`#1057 <https://github.com/StingraySoftware/stingray/pull/1057>`__)
- ``spectroscopy.get_phase_lag()`` uses the reference band's harmonic phase difference and no longer leaks the fundamental phase lag into the reconstructed second harmonic. (`#1058 <https://github.com/StingraySoftware/stingray/pull/1058>`__)
- ``fold_events`` no longer raises an ``IndexError`` when given a single event. (`#1060 <https://github.com/StingraySoftware/stingray/pull/1060>`__)
- Fix ``phase_exposure`` for negative times, which gave wrong exposure corrections in ``fold_events`` when ``ref_time`` was after the start of the data (`#1061 <https://github.com/StingraySoftware/stingray/pull/1061>`__)
- Fix ``create_window`` returning an untapered Parzen window for three points, asymmetric Parzen and triangular windows for even lengths, and NaN for single point windows. (`#1062 <https://github.com/StingraySoftware/stingray/pull/1062>`__)
- ``excess_variance`` and ``Covariancespectrum`` now use the 1/(N-1) sample variance (as in Vaughan et al. 2003) instead of 1/N, so their results change slightly, most for short light curves. (`#1063 <https://github.com/StingraySoftware/stingray/pull/1063>`__)
- Fixed ``Lightcurve.meanrate`` returning a stale cached value after updating ``counts`` or ``countrate`` and corrected the ``_meanrate`` metadata key in ``Lightcurve._to_astropy_object``. (`#1065 <https://github.com/StingraySoftware/stingray/pull/1065>`__)
- ``non_paralyzable_dead_time_model`` no longer returns a level 25% too high when evaluated on a restricted range of frequencies. (`#1068 <https://github.com/StingraySoftware/stingray/pull/1068>`__)
- Emit a ``UserWarning`` whenever reading a pickle file via ``StingrayObject.read``, ``Simulator.read``, or ``TransferFunction.read``, advising users to only read pickle files they produced themselves with Stingray. (`#1071 <https://github.com/StingraySoftware/stingray/pull/1071>`__)
- ``epoch_folding_search`` and ``z_n_search`` with ``expocorr=True`` now work on event times that do not start at zero, such as mission times, where they returned NaN, raised an error or gave wrong statistics. (`#1072 <https://github.com/StingraySoftware/stingray/pull/1072>`__)
- Fixed ``create_gti_mask_complete`` halving the default ``dt`` when ``dt`` is ``None``. (`#1074 <https://github.com/StingraySoftware/stingray/pull/1074>`__)
- ``LombScargleCrossspectrum`` and ``LombScarglePowerspectrum`` now preserve ``df``, ``dt``, and ``unnorm_power`` (for ``power_type="real"`` or ``"absolute"``), allowing ``compute_rms()`` to work as expected. (`#1083 <https://github.com/StingraySoftware/stingray/pull/1083>`__)
- ``spectroscopy.get_mean_phase_difference()`` and ``get_phase_lag()`` return the correct phase difference between harmonics: they read the phases at the wrong frequency, and could not measure differences above ``pi/2``. (`#1087 <https://github.com/StingraySoftware/stingray/pull/1087>`__)
- Good time intervals calculated by Stingray now always start and end at the edges of the first and last bins, when truncating, slicing, splitting, rebinning or analyzing segments, also if ``dt`` is an array; ``split_by_gti()`` and ``apply_gtis()`` no longer lose bins in that case. (`#1090 <https://github.com/StingraySoftware/stingray/pull/1090>`__)
- Rebinning light curves and spectra with ``rebin()``, ``rebin_frequency()`` or ``rebin_data()`` no longer adds, loses or double-counts bins because of rounding errors, for example with 0.1-s bins, and is much faster. (`#1094 <https://github.com/StingraySoftware/stingray/pull/1094>`__)
- ``rebin_time()`` of dynamical power and cross spectra no longer creates fake spectra in the gaps between good time intervals, and ``rebin_by_n_intervals()`` no longer modifies the original object. (`#1095 <https://github.com/StingraySoftware/stingray/pull/1095>`__)
- ``cross_gtis()`` and ``cross_two_gtis()`` no longer return false common intervals when a good time interval starts exactly where one in the other list ends. (`#1097 <https://github.com/StingraySoftware/stingray/pull/1097>`__)
- ``save_as_xspec()`` no longer multiplies ``CountSpectrum`` and absolute-norm rms and covariance spectra by the energy bin width, which changed their slope in XSPEC when the bins had different widths (please repeat any fits to these files), and warns that they are saved without an instrument response. (`#1098 <https://github.com/StingraySoftware/stingray/pull/1098>`__)
- ``RmsSpectrum``, ``LagSpectrum``, ``CovarianceSpectrum`` and ``ComplexCovarianceSpectrum`` now use PI channels when ``use_pi=True``; previously, they compared the channel numbers with the photon energies, giving wrong or invalid results. (`#1099 <https://github.com/StingraySoftware/stingray/pull/1099>`__)
- The errors of ``RmsSpectrum`` are now correct when the signal and the Poisson noise are comparable, with one or two detectors. (`#1101 <https://github.com/StingraySoftware/stingray/pull/1101>`__)
- ``LagSpectrum`` no longer underestimates lags when the reference band contains the subject band (as it does by default), and lag and covariance spectra now support reference bands that are split or only partially overlap the subject band. (`#1102 <https://github.com/StingraySoftware/stingray/pull/1102>`__)
- ``excess_variance`` uses the mean counts per bin as the Poisson noise variance, and no longer returns biased, often negative, values for light curves with few counts per bin, or NaN errors on ``norm_xs`` when the excess is negative. (`#1105 <https://github.com/StingraySoftware/stingray/pull/1105>`__)
- ``GtiCorrPowerspectrum`` now applies the gap correction to all powers, so ``compute_rms()``, ``to_norm()`` and ``power_err`` are correct; ``clean_gti_features()`` scales its threshold by the source's fractional rms (new ``fvar_bin_time`` argument), so it no longer removes unaffected frequencies when the gaps are filled with the mean; it also rebins linearly after notching, uses the ``gti`` argument, and zeroes the data outside GTIs when ``fill_lc=False``. (`#1106 <https://github.com/StingraySoftware/stingray/pull/1106>`__)
- - ``LombScargleCrossspectrum`` gives correct phase and time lags also when the two light curves are sampled at different times (different GTIs or time bins); ``lsft_fast`` and ``lsft_slow`` return phases referenced to ``t_ref`` (new optional argument, default the first time).
  - ``LombScarglePowerspectrum`` and ``LombScargleCrossspectrum`` (fast method) no longer show excess power between half and the full Nyquist frequency. (`#1107 <https://github.com/StingraySoftware/stingray/pull/1107>`__)


Documentation
^^^^^^^^^^^^^

- Document how to install and verify the Pandoc executable required to build the notebook tutorials. (`#895 <https://github.com/StingraySoftware/stingray/pull/895>`__)
- Fix docstrings throughout the package (`#1048 <https://github.com/StingraySoftware/stingray/pull/1048>`__)
- Updated the minimum Python version stated in the contributing guide to 3.12, matching the package requirements. (`#1051 <https://github.com/StingraySoftware/stingray/pull/1051>`__)


Internal Changes
^^^^^^^^^^^^^^^^

- Coverage reports are now sent to Codecov by a separate workflow, triggered once the
  test workflow has finished, so that pull requests opened from a fork can upload with
  the repository token instead of falling back to a rate-limited anonymous upload. (`#993 <https://github.com/StingraySoftware/stingray/pull/993>`__)
- Infrastructure maintenance:

  - The test matrix now covers Python 3.11 to 3.14. The Python 3.12 job is required rather
    than advisory, and only the newest Python is allowed to fail, since it is the release
    that dependencies publish wheels for last.
  - The dev-versions job moved to a Python the nightly wheels are actually built for.
    On Python 3.11 there were none, so pip silently fell back to the latest regular
    release and the job tested nothing new.
  - Every workflow action moved off the deprecated Node 20 runtime and up to its
    current major release, and Dependabot now keeps them current. The artifact upload
    and download actions were bumped together, since they are two halves of one
    exchange.
  - ``linkcheck`` runs only on the weekly schedule, so link rot on external sites no
    longer marks every pull request as unstable.
  - The license is declared as an SPDX expression, which setuptools will require from
    February 2027.
  - ``setup.py`` is gone, along with the version template it installed. That template
    ran a ``setuptools_scm`` import and a ``git describe`` on every ``import stingray``,
    costing about a third of a second; the version now comes from the ``stingray/_version.py``
    that ``setuptools_scm`` already writes at build time, as astropy does. In a development
    checkout ``stingray.__version__`` therefore reports the version as of the last install
    rather than the current commit. ``MANIFEST.in`` no longer lists files that were removed
    years ago, which were producing warnings on every build.
  - The ``_ASTROPY_SETUP_`` flag is gone. It was set on ``builtins``, so every import of
    stingray added a name to the interpreter's builtins, and the guards that read it were
    always taken. It existed only so the old ``setup.py`` could import the package.
  - Seven dead pytest warning filters are gone. Three suppressed warnings stingray no
    longer emits, two were already covered by a broader entry, one suppressed an astropy
    deprecation removed long ago, and one suppressed a Python warning that cannot occur
    on Python 3.10 or later. Which filters were still doing work was determined by
    recording every warning a full test run raises and matching the filters against it.
    The two deliberately broad entries that remain now say why they are broad.
  - Three problems a linter found are fixed. Two test methods shared a name with another
    method in the same class, so the first of each pair had never run: one passes and is
    now live, and the other turned out to be checking something its fixture could not
    produce, so it now exercises the inverse-Hessian branch of ``_compute_covariance``
    that nothing else covered. A vertical hue line in ``power_colors`` was built from a
    variable that did not exist yet, which would have raised ``NameError`` had the branch
    been reachable. Six imports that appeared twice in the same file were deduplicated.
  - Code style is now checked with ruff, in place of black 23.1 and a ``[tool.flake8]``
    section that flake8 never read, since flake8 does not parse ``pyproject.toml``. The
    ``black`` tox environment is replaced by ``codestyle``, and pre-commit runs ruff's
    linter and formatter over the package. The linter's rule selection is pinned to the
    rules that catch mistakes rather than style; the hundreds of findings from the noisier
    rule families are deliberately left for their own pull request. Reformatting with
    ruff instead of black 23.1 changed 25 files, none of them behaviourally.
  - The Codecov upload workflow now opts in explicitly to checking out the commit under
    test, which recent versions of ``actions/checkout`` refuse by default for pull
    requests opened from a fork. The workflow never executes anything from that commit;
    it only needs the list of file names that Codecov matches the reports against.
  - The coverage configuration no longer excludes ``_astropy_init``, ``setup_package``
    and ``extern``, none of which exist in the package any more. (`#1000 <https://github.com/StingraySoftware/stingray/pull/1000>`__)
- Releases are uploaded to PyPI by a GitHub workflow using trusted publishing, instead of by hand from a maintainer's computer.
  The same workflow compiles the changelog with ``towncrier``, so every release carries it, and then opens a pull request that brings it to ``main`` and, for a release from a maintenance branch, to that branch too. (`#1018 <https://github.com/StingraySoftware/stingray/pull/1018>`__)


v2.3.2 (2026-03-13)
-------------------

Internal Changes
^^^^^^^^^^^^^^^^

- Compatible with Numpy 2.5 and new Astropy (`#972 <https://github.com/StingraySoftware/stingray/pull/972>`__)


v2.3.1 (2026-03-02)
-------------------

Bug Fixes
^^^^^^^^^

- Fix bug in intrinsic coherence functions that made Numba unavailable (`#970 <https://github.com/StingraySoftware/stingray/pull/970>`__)


v2.3 (2026-02-27)
-----------------

New Features
^^^^^^^^^^^^

- Added ``summed_flag`` to ``power_confidence_limits``, to make it work with averaged powers too. (`#952 <https://github.com/StingraySoftware/stingray/pull/952>`__)
- Add function to save spectra in Xspec-compatible format (`#957 <https://github.com/StingraySoftware/stingray/pull/957>`__)
- Add possibility to save to Xspec format for covariance/variability spectra (`#963 <https://github.com/StingraySoftware/stingray/pull/963>`__)
- Improve treatment of coherence (`#965 <https://github.com/StingraySoftware/stingray/pull/965>`__)


Bug Fixes
^^^^^^^^^

- Fixed EventList.read to properly pass ``**kwargs.`` (`#950 <https://github.com/StingraySoftware/stingray/pull/950>`__)
- Fixed an error in ``power_confidence_limits`` that led to systematically narrower confidence intervals. (`#951 <https://github.com/StingraySoftware/stingray/pull/951>`__)
- Fixed uncertainty propogation error in ``Lightcurve.rebin()`` (`#953 <https://github.com/StingraySoftware/stingray/pull/953>`__)
- Fixed convergence issues in ``power_upper_limit`` for summed powers and low count rates by replacing ``minimize`` with ``brentq``. (`#954 <https://github.com/StingraySoftware/stingray/pull/954>`__)
- Fix initialization of ``countrate_err`` if errors are Poisson (`#958 <https://github.com/StingraySoftware/stingray/pull/958>`__)
- Fix array_attrs property of ``Lightcurve`` (`#959 <https://github.com/StingraySoftware/stingray/pull/959>`__)
- Speedup and improve robustness of ``fill_bad_time_intervals`` (`#968 <https://github.com/StingraySoftware/stingray/pull/968>`__)


v2.2.10 (2025-10-24)
--------------------

New Features
^^^^^^^^^^^^

- Update database of missions from NASA (`#939 <https://github.com/StingraySoftware/stingray/pull/939>`__)
- use the power of fits.open to load remote datasets (`#940 <https://github.com/StingraySoftware/stingray/pull/940>`__)
- Added a flag to switch between summed and averaged power to determine the upper limit. The default is still summed power to keep backward compatibility

Bug Fixes
^^^^^^^^^

- Fix issue with float128 in recent Numba versions (`#947 <https://github.com/StingraySoftware/stingray/pull/947>`__)
- Fixed a bug in the `stingray.stats.power_upper_limit` function where the current minimizing method did not lead to convergence in some cases.


v2.2.9 (2025-08-18)
-------------------

Deprecations
^^^^^^^^^^^^

- The use of ``astropy.tests.runner.TestRunner``  is now deprecated. (`#888 <https://github.com/StingraySoftware/stingray/pull/888>`__)


New Features
^^^^^^^^^^^^

- Better support for Chandra event files (`#877 <https://github.com/StingraySoftware/stingray/pull/877>`__)
- Added functionality to read LAXPC observations. (`#929 <https://github.com/StingraySoftware/stingray/pull/929>`__)
- GtiCorrPowerspectrum is a new class to calculate long-term power spectra from gappy data (`#933 <https://github.com/StingraySoftware/stingray/pull/933>`__)


Bug Fixes
^^^^^^^^^

- Fixed issue with counting ``0`` bin occupancy in ``fold_events`` with ``mode='pdm'`` (`#872 <https://github.com/StingraySoftware/stingray/pull/872>`__)
- Fixed power upper limit in ``stingray.stats`` for n =/= 1 (`#922 <https://github.com/StingraySoftware/stingray/pull/922>`__)
- Account for the TIMEPIXR and TIMEDEL keywords when calculating times (`#937 <https://github.com/StingraySoftware/stingray/pull/937>`__)


Documentation
^^^^^^^^^^^^^

- Sidebar in documentation now scrolls independently of the main content and wraps long text to next line instead of cropping it. (`#918 <https://github.com/StingraySoftware/stingray/pull/918>`__)
- Added `stingray.varenergyspectrum.CountSpectrum` to docs. (`#884 <https://github.com/StingraySoftware/stingray/pull/884>`__)


Internal Changes
^^^^^^^^^^^^^^^^

- Bump jinja2 version to 3.1.5 (`#878 <https://github.com/StingraySoftware/stingray/pull/878>`__)
- Added a test to check ``profile``, when ``fold_events`` method called with ``mode= "pdm"`` after the bug fix #872. (`#880 <https://github.com/StingraySoftware/stingray/pull/880>`__)
- Suppressed deprecation warnings related to ``numpy.core.einsumfunc`` as it is causing test failure described in (https://github.com/StingraySoftware/stingray/issues/882) (`#886 <https://github.com/StingraySoftware/stingray/pull/886>`__)


v2.2.7 (2025-04-08)
-------------------

New Features
^^^^^^^^^^^^

- Read the OBS_ID keyword from the FITS file if present (`#863 <https://github.com/StingraySoftware/stingray/pull/863>`__)
- Use the formulas from Ingram+2019 consistently when calculating cross spectral errors, including lags (`#865 <https://github.com/StingraySoftware/stingray/pull/865>`__)
- Implement filter by time interval in stingraytimeseries objects (`#866 <https://github.com/StingraySoftware/stingray/pull/866>`__)

Bug Fixes
^^^^^^^^^
- Fix issue with FITS headers, especially for RXTE data (`#853 <https://github.com/StingraySoftware/stingray/pull/853>`__)
- Fix issue when passing a single GTI to FitsTimeseriesReader.apply_gti_lists() (`#858 <https://github.com/StingraySoftware/stingray/pull/858>`__)
- Fix scipy futurewarning about the inputs to the Toeplitz matrix in bispectrum (`#861 <https://github.com/StingraySoftware/stingray/pull/861>`__)
- Fix problem with data types fed to scipy special functions (`#870 <https://github.com/StingraySoftware/stingray/pull/870>`__)
- Set a lower limit to the number of photons in a segment of data used for certain ``VarEnergySpectrum`` subclasses. This avoids, e.g., spurious high covariance measurements in low-count data sets. (`#874 <https://github.com/StingraySoftware/stingray/pull/874>`__)

Docs
^^^^

- Add newly-accepted JOSS paper to docs, update citation information, and fresh new badges (`#829 <https://github.com/StingraySoftware/stingray/pull/829>`__)


v2.2 (2024-10-22)
-----------------

New Features
^^^^^^^^^^^^

- Add a compute_rms function to LombScarglePowerspectrum (`#828 <https://github.com/StingraySoftware/stingray/pull/828>`__)
- Introduced FITSReader class for lazy-loading of event lists (`#834 <https://github.com/StingraySoftware/stingray/pull/834>`__)
- implementation of the shift-and-add technique for QPOs and other varying power spectral features (`#849 <https://github.com/StingraySoftware/stingray/pull/849>`__)


Bug Fixes
^^^^^^^^^

- The ``fold_events`` function now checks if the keyword arguments (``kwargs``) are in the list of optional parameters.
  If any unidentified keys are present, it raises a `ValueError`.
  This fix ensures that the function only accepts valid optional parameters and provides a clear error message for unsupported keys. (`#837 <https://github.com/StingraySoftware/stingray/pull/837>`__)


Internal Changes
^^^^^^^^^^^^^^^^

- Eliminated runtime dependency on setuptools (`#852 <https://github.com/StingraySoftware/stingray/pull/852>`__)
- Moved configuration to pyproject.toml as recommended by PEP 621 (`#842 <https://github.com/StingraySoftware/stingray/pull/842>`__)
- Added pre-commit hooks in ``pre-commit-config.yaml`` (`#847 <https://github.com/StingraySoftware/stingray/pull/847>`__)
- Improved main page of the documentation (`#748 <https://github.com/StingraySoftware/stingray/pull/748>`__)


v2.1 (2024-05-29)
-----------------

New Features
^^^^^^^^^^^^

- Add function to calibrate event lists based on RMF file (`#804 <https://github.com/StingraySoftware/stingray/pull/804>`__)
- Speed up computation of pds for large arrays (`#808 <https://github.com/StingraySoftware/stingray/pull/808>`__)
- Add support for XTE science event data (`#816 <https://github.com/StingraySoftware/stingray/pull/816>`__)
- A friendlier API for the non-paralyzable dead time model model (`#800 <https://github.com/StingraySoftware/stingray/pull/800>`__)

Bug Fixes
^^^^^^^^^

- Fix issue when setting a property from a FITS file read (`#814 <https://github.com/StingraySoftware/stingray/pull/814>`__)
- Fix case when analyze_segments has an invalid segment (`#822 <https://github.com/StingraySoftware/stingray/pull/822>`__)
- Substitute np.asarray with np.asanyarray everywhere, to avoid copying memory maps into memory if possible (`#824 <https://github.com/StingraySoftware/stingray/pull/824>`__)


Internal Changes
^^^^^^^^^^^^^^^^

- Dead time model fixes: more stable computations, better plotting of check_A and check_B (`#800 <https://github.com/StingraySoftware/stingray/pull/800>`__)
- Bumped jinja version to 3.1.4 (`#825 <https://github.com/StingraySoftware/stingray/pull/825>`__)


v2.0 (2024-03-13)
-----------------

New Features
^^^^^^^^^^^^
- Power colors à la Heil et al. 2015 (`#780 <https://github.com/StingraySoftware/stingray/pull/780>`__)
- Calculate colors and intensities on a segment-by-segment basis in event lists (`#781 <https://github.com/StingraySoftware/stingray/pull/781>`__)
- A function to randomize data in small bad time intervals (`#782 <https://github.com/StingraySoftware/stingray/pull/782>`__)
- The Lomb Scargle Fourier Transform (fast and slow versions) and the corresponding :class:`~stingray.LombScargleCrossspectrum` and :class:`~stingray.LombScarglePowerspectrum` (`#737 <https://github.com/StingraySoftware/stingray/pull/737>`__)
- A JAX implementation of the Gaussian Process tool by `Hubener et al <https://arxiv.org/abs/2205.12716>`_
  for QPO detection and parameter analysis. (`#739 <https://github.com/StingraySoftware/stingray/pull/739>`__)
- Extend join operation for events to arbitrary array attributes, not just pi and energy (`#742 <https://github.com/StingraySoftware/stingray/pull/742>`__)
- Allow the creation of empty light curves. (`#745 <https://github.com/StingraySoftware/stingray/pull/745>`__)
- Make StingrayTimeseries into a generalized light curve, with a less strict naming but implementing much of the underlying computing useful for Lightcurve as well. (`#754 <https://github.com/StingraySoftware/stingray/pull/754>`__)
- Our fast implementation of histograms is now safer (failing safely to the equivalent numpy histogram functions), more consistent (ranges moved to range, for consistency with numpy), and accept complex weights as well! (`#764 <https://github.com/StingraySoftware/stingray/pull/764>`__)

Bug Fixes
^^^^^^^^^

- When the rms is low, the calculation in compute_rms often gave ``NaN``. We now check for this situation and give 0 with an uncertainty as a result. (`#736 <https://github.com/StingraySoftware/stingray/pull/736>`__)
- Eliminates deprecated call to ``enable_deprecations_as_warnings``, and contextually, changes the code to be much more robust in catching harmful warnings. (`#738 <https://github.com/StingraySoftware/stingray/pull/738>`__)
- Changes Crossspectrum.plot() function to plot the actual real and imaginary parts instead of their absolute values. (`#747 <https://github.com/StingraySoftware/stingray/pull/747>`__)
- Make commits marked as [docs only] skip all CI but the docs build (`#749 <https://github.com/StingraySoftware/stingray/pull/749>`__)
- Update tstart and tseg when using Lightcurve.truncate() (`#753 <https://github.com/StingraySoftware/stingray/pull/753>`__)
- Changed list comprehension to generator expression to reduce memory usage. (`#756 <https://github.com/StingraySoftware/stingray/pull/756>`__)
- Fix a bug with segment sizes not exact multiples of dt when dealing with light curves (`#760 <https://github.com/StingraySoftware/stingray/pull/760>`__)
- Fix a bug when light curve segments contain complex values (`#760 <https://github.com/StingraySoftware/stingray/pull/760>`__)
- Crossspectrum had "real" as default value. This meant that, for example, lags could not be calculated. Now the default value is "all", as it should be. (`#762 <https://github.com/StingraySoftware/stingray/pull/762>`__)
- Fix plotting of spectra, avoiding the plot of imaginary parts of real numbers (`#763 <https://github.com/StingraySoftware/stingray/pull/763>`__)
- Various bugfixes in ``gti.py``, and a new function to interpret the mix of multiple GTIs. (`#774 <https://github.com/StingraySoftware/stingray/pull/774>`__)
- Fixed subcs duplication by adding a check in the for loop that copies the attributes from table's meta items. (`#776 <https://github.com/StingraySoftware/stingray/pull/776>`__)
- Various bug fixes in DynamicalPowerspectrum, on event loading and time rebinning (`#779 <https://github.com/StingraySoftware/stingray/pull/779>`__)
- Fix issue with the Poisson noise calculation in lag spectra, that produced NaN errors under some conditions (`#789 <https://github.com/StingraySoftware/stingray/pull/789>`__)
- Fix rms computation and error bars (`#792 <https://github.com/StingraySoftware/stingray/pull/792>`__)
- Fix issue with ``Powerspectrum`` of a single light curve (`#663 <https://github.com/StingraySoftware/stingray/pull/663>`__)
- Fix nphots estimate in accelsearch, that lead to an underestimation of the power of candidates (`#807 <https://github.com/StingraySoftware/stingray/pull/807>`__)

Breaking Changes
^^^^^^^^^^^^^^^^

- Eliminate deprecated ``format_`` keyword from read and write methods. (`#729 <https://github.com/StingraySoftware/stingray/pull/729>`__)
- Remove legacy interface and obsolete large data machinery. (`#755 <https://github.com/StingraySoftware/stingray/pull/755>`__)
- Eliminate deprecated ``white_noise_level`` keyword from ``compute_rms``. (`#792 <https://github.com/StingraySoftware/stingray/pull/792>`__)


Internal Changes
^^^^^^^^^^^^^^^^

- Speedup creation of events in ``EventList.from_lc`` (`#757 <https://github.com/StingraySoftware/stingray/pull/757>`__)
- Separate slow tests from quick ones (`#758 <https://github.com/StingraySoftware/stingray/pull/758>`__)
- Use Readthedocs for documentation building (`#769 <https://github.com/StingraySoftware/stingray/pull/769>`__)
- More informative GTI messages (`#787 <https://github.com/StingraySoftware/stingray/pull/787>`__)
- Eliminated the usage of astropy logging (`#799 <https://github.com/StingraySoftware/stingray/pull/799>`__)


v1.1.2 (2023-05-25)
-------------------

New Features
^^^^^^^^^^^^

- Phase Dispersion Minimization as a method to search for periodic signals
  in data is now implemented in the ``stingray.pulse`` submodule. To use it,
  you can use the ``phase_dispersion_search`` function in
  ``stingray.pulse.search``. The accompanying statistical tests are located
  in the ``stingray.stats`` module, under ``phase_dispersion_probability``,
  ``phase_dispersion_logprobability`` and ``phase_dispersion_detection_level``. (`#716 <https://github.com/StingraySoftware/stingray/pull/716>`__)
- Add is_sorted function, to test if an array is sorted. (`#723 <https://github.com/StingraySoftware/stingray/pull/723>`__)
- Check if invalid data are inside GTIs, and warn or raise exception accordingly (`#730 <https://github.com/StingraySoftware/stingray/pull/730>`__)


Bug Fixes
^^^^^^^^^

- The method apply_gtis of the class Lightcurve is applied to all the attributes of the class Lightcurve.
  This works for both inplace=True and inplace=False (`#712 <https://github.com/StingraySoftware/stingray/pull/712>`__)
- Avoid allocation of an unneeded square matrix to improve memory management in ``_als`` (fix Issue 724) (`#725 <https://github.com/StingraySoftware/stingray/pull/725>`__)
- Fix Issue #726 -- Loading events without fmt keyword crashes (`#727 <https://github.com/StingraySoftware/stingray/pull/727>`__)


Documentation
^^^^^^^^^^^^^

- Reordered information about contributions with new ``black`` and ``towncrier`` procedures (`#721 <https://github.com/StingraySoftware/stingray/pull/721>`__)


Internal Changes
^^^^^^^^^^^^^^^^

- Using `towncrier <https://github.com/hawkowl/towncrier>`__ to generate the changelogs. (`#697 <https://github.com/StingraySoftware/stingray/pull/697>`__)
- Added stingray's logo in the documentation's favicon and top bar. (`#707 <https://github.com/StingraySoftware/stingray/pull/707>`__)
- Improved contributing workflow by appending ``black`` codestyle configuration to ``pyproject.toml`` and ignoring PEP-8 non-compliant ``E203``, ``W503`` in ``flake8``. (`#715 <https://github.com/StingraySoftware/stingray/pull/715>`__)
- Added a scrollbar to sidebarwrapper (`#718 <https://github.com/StingraySoftware/stingray/pull/718>`__)
- Simplify numba mocking code, and possibly improve code coverage estimate (`#731 <https://github.com/StingraySoftware/stingray/pull/731>`__)


v1.1.1 (2022-10-10)
-------------------
Bug fixes
^^^^^^^^^
- Fixed ``white_noise_offset`` in ``compute_rms`` to 2.0, as it should be
- Fixed a bug that produced a crash when calculating the rms in spectra corrected through the FAD technique
- Fixed a bug that eliminated the imaginary part from cross spectra corrected with the FAD
- Fixed a bug that considered contiguous GTIs as non-continuous (due to very small differences between stop and start of the next GTI) by allowing a small tolerance

`Full list of changes`__

__ https://github.com/StingraySoftware/stingray/compare/v1.1...v1.1.1


v1.1 (2022-10-02)
-----------------
Bug fixes
^^^^^^^^^
- IMPORTANT: Fixed sign of time lags, which were calculated using the interest band as the reference.
- Fixed an issue when the fractional exposure in FITS light curves is slightly >1 (as sometimes happens in NICER data)

New
^^^
- Implemented the ``bexvar`` variability estimation method for light curves.

Improvements
^^^^^^^^^^^^
- A less confusing default value of segment_size in Z searches

`Full list of changes`__

__ https://github.com/StingraySoftware/stingray/compare/v1.0...v1.1

v1.0 (2022-03-29)
---------------------
TL,DR: these things will break your code with v1.0:

- Python version < 3.8
- The ``gtis`` keyword in ``pulse/pulsar.py`` (it is now ``gti``, without the 's')

New
^^^
- Dropped support to Python < 3.8
- Multi-taper periodogram, including a Lomb-Scargle implementation for non-uniformly sampled data
- Create count-rate spectrum when calculating spectral-timing products
- Make modlation upper limit in ``(Averaged)Powerspectrum`` work with any normalization (internally converts to Leahy for the calculation)
- Implement Gardner-Done normalization (1 for perfect correlation, -1 for perfect anticorrelation) for ``Auto/Crosscorrelation``
- New infrastructure for converting ``EventList`` and ``LightCurve`` objects into Astropy ``TimeSeries``
- New infrastructure for converting most Stingray classes into Astropy ``Table`` objects, Xarray and Pandas data frames.
- Save and load of most Stingray classes to/from many different file formats (``pickle``, ``ECSV``, ``HDF5``, ``FITS``, and all formats compatible with Astropy Table)
- Accept input ``EventList`` in ``DynamicalPowerSpectrum``
- New ``stingray.fourier`` module containing the basic timing products, usable on ``numpy`` arrays, and centralizes fft import
- New methods in ``Crossspectrum`` and ``Powerspectrum`` to load data from specific inputs: ``from_events``, ``from_lightcurve``, ``from_time_array``, ``from_lc_list`` (``from_time_array`` was also tested using memory-mapped event lists as inputs: useful in very large datasets)
- New and improved spectral timing methods: ``ComplexCovarianceSpectrum``, ``CovarianceSpectrum``, ``LagSpectrum``, ``RmsSpectrum``
- Some deprecated features are now removed
- ``PSDLogLikelihood`` now also works with a log-rebinned PDS

Improvements
^^^^^^^^^^^^
- Performance on large data sets is VASTLY improved
- Lots of performance improvements in the ``AveragedCrossspectrum`` and ``AveragedPowerspectrum`` classes
- Standardized use of new fast psd/cs algorithm, with ``legacy`` still available as an alternative option to specify
- Reading calibrated photon energy from event files by default
- In ``pulse/pulsar.py``, methods use the keyword ``gti`` instead of ``gtis`` (for consistency with the rest of Stingray)
- Moved ``CovarianceSpectrum` to ``VarEnergySpectrum`` and reuse part of the machinery
- Improved error bars on cross-spectral and spectral timing methods
- Measure absolute rms in ``RmsEnergySpectrum``
- Friendlier ``pyfftw`` warnings
- Streamline PDS/CrossSp production, adding ``from_events``, ``from_lc``, ``from_lc_iterable``, and ``from_time_array`` (to input a numpy array) methods
- PDS/CrossSp initially store the unnormalized power, and convert it on the fly when requested, to any normalization

Bug fixes
^^^^^^^^^
- Fixed error bars and ``err_dist`` for sliced (iterated) light curves and power spectra
- Fixed a bug in how the start time when applying GTIs (now using the minimum value of the GTI array, instead of half a time bin below the minimum value)
- Fixed a bug in which all simulator errors were incorrectly non-zero
- Fixed coherence uncertainty
- Documented a Windows-specific issue when large count rate light curves are defined as integer arrays (Windows users should use ``float`` or specify ``int-64``)
- If the variance of the lightcurve is zero, the code will fail to implement Leahy normalization
- The value of the ``PLEPHEM`` header keyword is forced to be a string, in the rare cases that it's a number
- and more!

`Full list of changes`__

__ https://github.com/StingraySoftware/stingray/compare/v0.3...v1.0

v1.0beta was released on 2022-02-25.

v0.3 (2021-05-31)
-----------------

- Lots of performance improvements
- Faster simulations
- Averaged Power spectra and Cross spectra now handle Gaussian light curves correctly
- Fixes in rebin functions
- New statistical functions for signal detection in power spectra and pulsar search periodograms
- Much improved FTOOL-compatible mission support
- New implementation of the FFTFIT method to calculate pulsar times of arrival
- H-test for pulsar searches
- Z^2_n search adapted to binned and normally distribute pulse profiles
- Large data processing (e.g. from NICER) allowed
- Rebinning function now accepts unevenly sampled data
- New saving and loading from/to Astropy Tables and Timeseries
- Improved I/O to ascii, hdf5 and other formats
- Rehaul of documentation

`Full list of changes`__

__ https://github.com/StingraySoftware/stingray/compare/v0.2...v0.3

v0.2 (2020-06-17)
-----------------

- Added Citation info
- Fixed various normalization bugs in Powerspectrum
- Speedup of lightcurve creation and handling
- Made code compatible with Python 3.6, and dropped support to Python 2.7
- Test speedups
- Dead time models and Fourier Amplitude Difference correction
- Roundtrip of LightCurve to lightkurve objects
- Fourier-domain accelerated search for pulsars
- Adapt package to APE-17
- Periodograms now also accept event lists (instead of just light curves)
- Allow transparent MJDREF change in event lists and light curves

`Full list of changes`__

__ https://github.com/StingraySoftware/stingray/compare/v0.1.3...v0.2

v0.1.3 (2019-06-11)
-------------------

- Bug fixes

v0.1.2
------

- Bug fixes

v0.1.1
------

- Bug fixes

v0.1 (2019-05-29)
-----------------

- Initial release.
