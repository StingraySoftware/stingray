import warnings

import numpy as np
from astropy.modeling import models
from scipy.ndimage import uniform_filter1d

from stingray.modeling import PSDParEst, PSDPosterior, PSDLogLikelihood
from stingray.modeling import GaussianPosterior, GaussianLogLikelihood
from stingray.modeling.parameterestimation import UNRELIABLE_ERRORS
from stingray.modeling.posterior import _free_parameter_values
from stingray import Powerspectrum

__all__ = ["fit_powerspectrum", "fit_crossspectrum", "fit_lorentzians"]


def fit_powerspectrum(
    ps, model, starting_pars=None, max_post=False, priors=None, fitmethod="L-BFGS-B"
):
    """
    Fit a number of Lorentzians to a power spectrum, possibly including white
    noise. Each Lorentzian has three parameters (amplitude, centroid position,
    full-width at half maximum), plus one extra parameter if the white noise
    level should be fit as well. Priors for each parameter can be included in
    case ``max_post = True``, in which case the function will attempt a
    Maximum-A-Posteriori fit. Priors must be specified as a dictionary with one
    entry for each parameter.
    The parameter names are ``(amplitude_i, x_0_i, fwhm_i)`` for each ``i`` out of
    a total of ``N`` Lorentzians. The white noise level has a parameter
    ``amplitude_(N+1)``. For example, a model with two Lorentzians and a
    white noise level would have parameters:
    [amplitude_0, x_0_0, fwhm_0, amplitude_1, x_0_1, fwhm_1, amplitude_2].

    Parameters
    ----------
    ps : Powerspectrum
        A Powerspectrum object with the data to be fit

    model: astropy.modeling.models class instance
        The parametric model supposed to represent the data. For details
        see the astropy.modeling documentation

    starting_pars : iterable or dict, optional, default None
        The starting guesses for the optimizer: either the list of free parameters
        (not frozen, not tied), ordered as explained above, or a dictionary,
        ``{"parameter name": value}``. Free parameters missing from the dictionary,
        or all of them if this is not provided, start from their value in ``model``.

    max_post : bool, optional, default False
        If True, perform a Maximum-A-Posteriori fit of the data rather than a
        Maximum Likelihood fit. Note that this requires priors to be specified,
        otherwise this will cause an exception!

    priors : {dict | None}, optional, default None
        Dictionary with priors for the MAP fit. This should be of the form
        {"parameter name": probability distribution, ...}

    fitmethod : string, optional, default "L-BFGS-B"
        Specifies an optimization algorithm to use. Supply any valid option for
        `scipy.optimize.minimize`.

    Returns
    -------
    parest : PSDParEst object
        A PSDParEst object for further analysis

    res : OptimizationResults object
        The OptimizationResults object storing useful results and quantities
        relating to the fit

    Examples
    --------

    We start by making an example power spectrum with three Lorentzians
    >>> m = 1
    >>> nfreq = 100000
    >>> freq = np.linspace(1, 1000, nfreq)

    >>> np.random.seed(100)  # set the seed for the random number generator
    >>> noise = np.random.exponential(size=nfreq)

    >>> model = models.PowerLaw1D() + models.Const1D()
    >>> model.x_0_0.fixed = True

    >>> alpha_0 = 2.0
    >>> amplitude_0 = 100.0
    >>> amplitude_1 = 2.0

    >>> model.alpha_0 = alpha_0
    >>> model.amplitude_0 = amplitude_0
    >>> model.amplitude_1 = amplitude_1

    >>> p = model(freq)
    >>> power = noise * p

    >>> ps = Powerspectrum()
    >>> ps.freq = freq
    >>> ps.power = power
    >>> ps.m = m
    >>> ps.df = freq[1] - freq[0]
    >>> ps.norm = "leahy"

    Now we have to guess starting parameters, in the order of the model: the
    amplitude and the index of the power law (its ``x_0`` will be frozen), and
    the white noise level.
    >>> t0 = [80, 1.5, 2.5]

    Let's also make a model to test:
    >>> model_to_test = models.PowerLaw1D() + models.Const1D()
    >>> model_to_test.x_0_0.fixed = True

    We're ready for doing the fit:
    >>> parest, res = fit_powerspectrum(ps, model_to_test, t0)

    Instead of keeping track of which parameters are frozen, and of their order, we
    can name the ones we want to set. The others start from their value in the model
    (after a fit, this is the best-fit value):
    >>> t0 = {"amplitude_0": 80, "alpha_0": 1.5}
    >>> parest, res = fit_powerspectrum(ps, model_to_test, t0)

    ``res`` contains a whole array of useful information about the fit, for
    example the parameters at the optimum:
    >>> p_opt = res.p_opt

    """
    if starting_pars is None:
        starting_pars = {}

    if priors:
        lpost = PSDPosterior(ps.freq, ps.power, model, priors=priors, m=ps.m)
    else:
        lpost = PSDLogLikelihood(ps.freq, ps.power, model, m=ps.m)

    parest = PSDParEst(ps, fitmethod=fitmethod, max_post=max_post)
    res = parest.fit(lpost, starting_pars, neg=True)

    return parest, res


def _variance_from_model(variance, mean_model):
    """
    Describe a noisy variance as a parabola in the model of the data.

    Parameters
    ----------
    variance : numpy.ndarray
        The variance measured in each bin

    mean_model : numpy.ndarray
        The model of the data in each bin

    Returns
    -------
    model_variance : numpy.ndarray
        The parabola that best describes ``variance``. It is never lower than the 5th
        percentile of ``variance``, so that it is always positive.
    """
    peak = np.max(np.abs(mean_model))
    scaled_model = mean_model / peak if peak > 0 else mean_model
    powers = np.vander(scaled_model, 3)
    # The scatter of the variance is proportional to its mean value
    weights = 1 / uniform_filter1d(variance, 21, mode="nearest")
    coeffs = np.linalg.lstsq(powers * weights[:, None], variance * weights, rcond=None)[0]
    return np.maximum(powers @ coeffs, np.percentile(variance, 5))


def fit_crossspectrum(
    cs, model, starting_pars=None, max_post=False, priors=None, fitmethod="L-BFGS-B"
):
    """
    Fit a model to the real part of a cross spectrum (the cospectrum), averaged over
    many segments and/or frequencies. Priors for each parameter can be included in
    case ``max_post = True``, in which case the function will attempt a
    Maximum-A-Posteriori fit. Priors must be specified as a dictionary with one
    entry for each parameter.

    Notes
    -----
    If the signal in one channel lags the other by a phase :math:`\\phi`, its real part is
    multiplied by :math:`\\cos\\phi`: the best-fit amplitude is lower than the amplitude of the
    signal, and negative for lags above a quarter of a cycle. The imaginary part is not used.

    The error of each bin, ``cs.power_err``, is calculated from the power in the same bin. Bins
    that are low by chance have smaller errors, and they would pull the fit down (by about 20%
    with 10 averages). For this reason, the fit is repeated with errors that vary smoothly with
    the best-fit model: they are a parabola in the model, fitted to ``cs.power_err**2``. To use
    other errors, fit a :class:`stingray.modeling.GaussianLogLikelihood` with
    :class:`stingray.modeling.PSDParEst`.

    Parameters
    ----------
    cs : Crossspectrum
        A Crossspectrum object with the data to be fit, including ``power_err``

    model: astropy.modeling.models class instance
        The parametric model supposed to represent the data. For details
        see the astropy.modeling documentation

    starting_pars : iterable or dict, optional, default None
        The starting guesses for the optimizer: either the list of free parameters
        (not frozen, not tied), ordered as explained above, or a dictionary,
        ``{"parameter name": value}``. Free parameters missing from the dictionary,
        or all of them if this is not provided, start from their value in ``model``.

    max_post : bool, optional, default False
        If True, perform a Maximum-A-Posteriori fit of the data rather than a
        Maximum Likelihood fit. Note that this requires priors to be specified,
        otherwise this will cause an exception!

    priors : {dict | None}, optional, default None
        Dictionary with priors for the MAP fit. This should be of the form
        {"parameter name": probability distribution, ...}

    fitmethod : string, optional, default "L-BFGS-B"
        Specifies an optimization algorithm to use. Supply any valid option for
        `scipy.optimize.minimize`.

    Returns
    -------
    parest : PSDParEst object
        A PSDParEst object for further analysis

    res : OptimizationResults object
        The OptimizationResults object storing useful results and quantities
        relating to the fit
    """
    if starting_pars is None:
        starting_pars = {}
    power = np.real(cs.power)
    m = np.ones(power.size) * (1 if cs.m is None else cs.m)
    # Variance of a single, non-averaged cross spectrum
    variance = np.real(cs.power_err) ** 2 * m

    parest = PSDParEst(cs, fitmethod=fitmethod, max_post=max_post)

    def fit(variance, starting_pars):
        yerr = np.sqrt(variance / m)
        if priors:
            lgauss = GaussianPosterior(cs.freq, power, yerr, model, priors)
        else:
            lgauss = GaussianLogLikelihood(cs.freq, power, model=model, yerr=yerr)
        # Fits change the values in the model: all of them have to start from the same ones
        starting_pars = _free_parameter_values(lgauss, starting_pars, use_model_values=True)
        return parest.fit(lgauss, starting_pars, neg=True), starting_pars

    with warnings.catch_warnings():
        # The errors of the parameters are only needed in the last fit
        warnings.filterwarnings("ignore", message=UNRELIABLE_ERRORS)
        res, starting_pars = fit(variance, starting_pars)
        for _ in range(2):
            res, _ = fit(_variance_from_model(variance, res.mfit), starting_pars)

    res, _ = fit(_variance_from_model(variance, res.mfit), starting_pars)

    return parest, res


def fit_lorentzians(
    ps, nlor, starting_pars, fit_whitenoise=True, max_post=False, priors=None, fitmethod="L-BFGS-B"
):
    """
    Fit a number of Lorentzians to a power spectrum, possibly including white
    noise. Each Lorentzian has three parameters (amplitude, centroid position,
    full-width at half maximum), plus one extra parameter if the white noise
    level should be fit as well. Priors for each parameter can be included in
    case ``max_post = True``, in which case the function will attempt a
    Maximum-A-Posteriori fit. Priors must be specified as a dictionary with one
    entry for each parameter.
    The parameter names are ``(amplitude_i, x_0_i, fwhm_i)`` for each ``i`` out of
    a total of ``N`` Lorentzians. The white noise level has a parameter
    ``amplitude_(N+1)``. For example, a model with two Lorentzians and a
    white noise level would have parameters:
    [amplitude_0, x_0_0, fwhm_0, amplitude_1, x_0_1, fwhm_1, amplitude_2].

    Parameters
    ----------
    ps : Powerspectrum
        A Powerspectrum object with the data to be fit

    nlor : int
        The number of Lorentzians to fit

    starting_pars : iterable or dict
        The starting guesses for the optimizer: either the full list, ordered as
        explained above, or a dictionary, ``{"parameter name": value}``.

    fit_whitenoise : bool, optional, default True
        If True, the code will attempt to fit a white noise level along with
        the Lorentzians. Be sure to include a starting parameter for the
        optimizer in ``starting_pars``!

    max_post : bool, optional, default False
        If True, perform a Maximum-A-Posteriori fit of the data rather than a
        Maximum Likelihood fit. Note that this requires priors to be specified,
        otherwise this will cause an exception!

    priors : {dict | None}, optional, default None
        Dictionary with priors for the MAP fit. This should be of the form
        {"parameter name": probability distribution, ...}

    fitmethod : string, optional, default "L-BFGS-B"
        Specifies an optimization algorithm to use. Supply any valid option for
        `scipy.optimize.minimize`.

    Returns
    -------
    parest : PSDParEst object
        A PSDParEst object for further analysis

    res : OptimizationResults object
        The OptimizationResults object storing useful results and quantities
        relating to the fit

    Examples
    --------

    We start by making an example power spectrum with three Lorentzians
    >>> np.random.seed(400)
    >>> nlor = 3

    >>> x_0_0 = 0.5
    >>> x_0_1 = 2.0
    >>> x_0_2 = 7.5

    >>> amplitude_0 = 150.0
    >>> amplitude_1 = 50.0
    >>> amplitude_2 = 15.0

    >>> fwhm_0 = 0.1
    >>> fwhm_1 = 1.0
    >>> fwhm_2 = 0.5

    We will also include a white noise level:
    >>> whitenoise = 2.0

    >>> model = (models.Lorentz1D(amplitude_0, x_0_0, fwhm_0) +
    ...          models.Lorentz1D(amplitude_1, x_0_1, fwhm_1) +
    ...          models.Lorentz1D(amplitude_2, x_0_2, fwhm_2) +
    ...          models.Const1D(whitenoise))

    >>> freq = np.linspace(0.01, 10.0, 1000)
    >>> p = model(freq)
    >>> noise = np.random.exponential(size=len(freq))

    >>> power = p*noise
    >>> ps = Powerspectrum()
    >>> ps.freq = freq
    >>> ps.power = power
    >>> ps.df = ps.freq[1] - ps.freq[0]
    >>> ps.m = 1

    Now we have to guess starting parameters. For each Lorentzian, we have
    amplitude, centroid position and fwhm, and this pattern repeats for each
    Lorentzian in the fit. The white noise level is the last parameter.
    >>> t0 = [150, 0.4, 0.2, 50, 2.3, 0.6, 20, 8.0, 0.4, 2.1]

    We're ready for doing the fit:
    >>> parest, res = fit_lorentzians(ps, nlor, t0)

    ``res`` contains a whole array of useful information about the fit, for
    example the parameters at the optimum:
    >>> p_opt = res.p_opt

    """

    model = models.Lorentz1D()

    if nlor > 1:
        for i in range(nlor - 1):
            model += models.Lorentz1D()

    if fit_whitenoise:
        model += models.Const1D()

    return fit_powerspectrum(
        ps, model, starting_pars, max_post=max_post, priors=priors, fitmethod=fitmethod
    )
