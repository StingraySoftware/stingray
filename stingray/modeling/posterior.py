import abc
import warnings

import numpy as np
from collections.abc import Iterable, Mapping

np.seterr("warn")

from scipy.special import gamma as scipy_gamma
from scipy.special import gammaln as scipy_gammaln

try:
    from astropy.modeling.fitting import fitter_to_model_params
except ImportError:
    from astropy.modeling.fitting import _fitter_to_model_params as fitter_to_model_params

from astropy.modeling import models

from stingray import Lightcurve, Powerspectrum
from stingray.utils import assign_if_not_finite


# TODO: Add checks and balances to code

# from stingray.modeling.parametricmodels import logmin

__all__ = [
    "set_logprior",
    "Posterior",
    "PSDPosterior",
    "LogLikelihood",
    "PoissonLogLikelihood",
    "PSDLogLikelihood",
    "GaussianLogLikelihood",
    "LaplaceLogLikelihood",
    "PoissonPosterior",
    "GaussianPosterior",
    "LaplacePosterior",
    "PriorUndefinedError",
    "LikelihoodUndefinedError",
    "IncorrectParameterError",
]

logmin = -10000000000000000.0


class PriorUndefinedError(Exception):
    """Raised when a :class:`Posterior` object has no ``logprior`` method."""


class LikelihoodUndefinedError(Exception):
    """Raised when a :class:`Posterior` object has no ``loglikelihood`` method."""


class IncorrectParameterError(Exception):
    """Raised when the parameters passed in do not match those of the model."""


def _free_parameter_names(model):
    """List the parameters of ``model`` that are neither frozen nor tied, in model order."""
    return [name for name in model.param_names if not (model.fixed[name] or model.tied[name])]


def _set_free_parameters(model, pars):
    """
    Set the free parameters of ``model``, in model order.

    This runs at each evaluation of the likelihood, and ``astropy`` can take longer to do it than
    to calculate the model. If there are no tied parameters or bounds, we can just write the
    values in the model. Otherwise, ``astropy`` takes care of them.
    """
    free = []
    for i, name in enumerate(model.param_names):
        par = getattr(model, name)
        if par.tied or par.bounds != (None, None) or par.size != 1:
            fitter_to_model_params(model, pars)
            return
        if not par.fixed:
            free.append(i)

    parameters = np.array(model.parameters, dtype=float)
    parameters[free] = pars
    model.parameters = parameters


def _free_parameter_values(lpost, pars, use_model_values=False):
    """
    Turn a dictionary of parameters into the array of free parameters of ``lpost.model``.

    Tied parameters in the dictionary are ignored, because their value follows from the others.

    Parameters
    ----------
    lpost : :class:`LogLikelihood` or :class:`Posterior` object
        The object whose ``model`` the parameters refer to

    pars : dict of form ``{"parameter name": value}``, or iterable
        The parameters. Anything that is not a dictionary is returned unchanged.

    use_model_values : bool, optional, default ``False``
        If ``True``, free parameters missing from ``pars`` take their current value in
        ``model``. Otherwise, missing parameters raise an error.

    Returns
    -------
    values : numpy.ndarray
        The values of the free parameters, in model order
    """
    if not isinstance(pars, Mapping):
        return pars

    model = lpost.model
    for name, value in pars.items():
        if name not in model.param_names:
            raise IncorrectParameterError(
                f"The model has no parameter {name!r}. Its parameters are: "
                f"{', '.join(model.param_names)}"
            )
        frozen_value = getattr(model, name).value
        if model.fixed[name] and not np.isclose(value, frozen_value):
            raise IncorrectParameterError(
                f"{name} is frozen at {frozen_value}, but the value passed is {value}. "
                f"Change it in the model, or thaw it with ``model.{name}.fixed = False``"
            )

    free = _free_parameter_names(model)
    missing = [name for name in free if name not in pars]
    if missing and not use_model_values:
        raise IncorrectParameterError(f"Missing free parameters: {', '.join(missing)}")

    return np.array([pars[n] if n in pars else getattr(model, n).value for n in free], dtype=float)


def set_logprior(lpost, priors):
    """
    This function constructs the ``logprior`` method required to successfully
    use a :class:`Posterior` object.

    All instances of class :class:`Posterior` and its subclasses require to implement a
    ``logprior`` methods. However, priors are strongly problem-dependent and
    therefore usually user-defined.

    This function allows for setting the ``logprior`` method on any instance
    of class :class:`Posterior` efficiently by allowing the user to pass a
    dictionary of priors and an instance of class :class:`Posterior`.

    Parameters
    ----------
    lpost : :class:`Posterior` object
        An instance of class :class:`Posterior` or any of its subclasses

    priors : dict
        A dictionary containing the prior definitions. Keys are parameter
        names as defined by the ``astropy.models.FittableModel`` instance supplied
        to the ``model`` parameter in :class:`Posterior`. Items are functions
        that take a parameter as input and return the log-prior probability
        of that parameter.

    Returns
    -------
        logprior : function
            The function definition for the prior

    Examples
    --------
    Make a light curve and power spectrum

    >>> photon_arrivals = np.sort(np.random.uniform(0,1000, size=10000))
    >>> lc = Lightcurve.make_lightcurve(photon_arrivals, dt=1.0)
    >>> ps = Powerspectrum(lc, norm="frac")

    Define the model

    >>> pl = models.PowerLaw1D()
    >>> pl.x_0.fixed = True

    Instantiate the posterior:

    >>> lpost = PSDPosterior(ps.freq, ps.power, pl, m=ps.m)

    Define the priors:

    >>> p_alpha = lambda alpha: ((-1. <= alpha) & (alpha <= 5.))
    >>> p_amplitude = lambda amplitude: ((-10 <= np.log(amplitude)) &
    ...                                 ((np.log(amplitude) <= 10.0)))
    >>> priors = {"alpha":p_alpha, "amplitude":p_amplitude}

    Set the logprior method in the lpost object:

    >>> lpost.logprior = set_logprior(lpost, priors)
    """

    # the parameters that need a prior: neither frozen nor tied
    free_params = _free_parameter_names(lpost.model)

    # define the logprior
    def logprior(t0, neg=False):
        """
        The logarithm of the prior distribution for the
        model defined in self.model.

        Parameters
        ----------
        t0 : {list | numpy.ndarray | dict}
            The free parameters of the model, as a list or as ``{"parameter name": value}``

        Returns
        -------
        logp : float
            The logarithm of the prior distribution for the model and
            parameters given.
        """

        t0 = _free_parameter_values(lpost, t0)
        if len(t0) != len(free_params):
            raise IncorrectParameterError(
                "The number of parameters passed into "
                "the prior does not match the number "
                "of parameters in the model."
            )

        logp = 0.0  # initialize log-prior
        ii = 0  # counter for the variable parameter

        # loop through all parameter names, but only compute
        # prior for those that are neither frozen nor tied
        # Note: need to do it this way to preserve order of parameters
        # correctly!
        for pname in lpost.model.param_names:
            if pname in free_params:
                with warnings.catch_warnings(record=True) as out:
                    logp += np.log(priors[pname](t0[ii]))
                    if len(out) > 0:
                        if isinstance(out[0].message, RuntimeWarning):
                            logp = np.nan

                ii += 1

        logp = assign_if_not_finite(logp, logmin)

        if neg:
            return -logp
        else:
            return logp

    return logprior


class LogLikelihood(object, metaclass=abc.ABCMeta):
    """

    Abstract Base Class defining the structure of a :class:`LogLikelihood` object.
    This class cannot be called itself, since each statistical distribution
    has its own definition for the likelihood, which should occur in subclasses.

    Parameters
    ----------
    x : iterable
        x-coordinate of the data. Could be multi-dimensional.

    y : iterable
        y-coordinate of the data. Could be multi-dimensional.

    model : an ``astropy.modeling.FittableModel`` instance
        Your model

    kwargs :
        keyword arguments specific to the individual sub-classes. For
        details, see the respective docstrings for each subclass

    """

    def __init__(self, x, y, model, **kwargs):
        self.x = x
        self.y = y

        self.model = model

    @abc.abstractmethod
    def evaluate(self, parameters):
        """
        This is where you define your log-likelihood. Do this, but do it in a subclass!

        """
        pass

    def __call__(self, parameters, neg=False):
        """
        Evaluate the log-likelihood. See ``evaluate`` for details.

        ``parameters`` can also be a dictionary, ``{"parameter name": value}``, with all the
        free parameters of the model.
        """
        return self.evaluate(_free_parameter_values(self, parameters), neg)


class GaussianLogLikelihood(LogLikelihood):
    """
    Likelihood for data with Gaussian uncertainties.
    Astronomers also call this likelihood *Chi-Squared*, but be aware
    that this has *nothing* to do with the likelihood based on the
    Chi-square distribution, which is also defined as in of
    :class:`PSDLogLikelihood` in this module!

    Use this class here whenever your data has Gaussian uncertainties.

    Parameters
    ----------
    x : iterable
        x-coordinate of the data

    y : iterable
        y-coordinte of the data

    yerr : iterable
        the uncertainty on the data, as standard deviation

    model : an ``astropy.modeling.FittableModel`` instance
        The model to use in the likelihood.

    Attributes
    ----------
    x : iterable
        x-coordinate of the data

    y : iterable
        y-coordinte of the data

    yerr : iterable
        the uncertainty on the data, as standard deviation

    model : an Astropy Model instance
        The model to use in the likelihood.

    npar : int
        The number of free parameters in the model
    """

    def __init__(self, x, y, yerr, model):
        self.x = x
        self.y = y
        self.yerr = yerr
        self.model = model

        self.npar = len(_free_parameter_names(self.model))

    def evaluate(self, pars, neg=False):
        """
        Evaluate the Gaussian log-likelihood for a given set of parameters.

        Parameters
        ----------
        pars : numpy.ndarray
            An array of parameters at which to evaluate the model
            and subsequently the log-likelihood. Note that the
            length of this array must match the free parameters in
            ``model``, i.e. ``npar``

        neg : bool, optional, default ``False``
            If ``True``, return the *negative* log-likelihood, i.e.
            ``-loglike``, rather than ``loglike``. This is useful e.g.
            for optimization routines, which generally minimize
            functions.

        Returns
        -------
        loglike : float
            The log(likelihood) value for the data and model.

        """
        if np.size(pars) != self.npar:
            raise IncorrectParameterError("Input parameters must" + " match model parameters!")

        _set_free_parameters(self.model, pars)

        mean_model = self.model(self.x)

        loglike = np.sum(
            -0.5 * np.log(2.0 * np.pi)
            - np.log(self.yerr)
            - (self.y - mean_model) ** 2 / (2.0 * self.yerr**2)
        )

        loglike = assign_if_not_finite(loglike, logmin)

        if neg:
            return -loglike
        else:
            return loglike


class PoissonLogLikelihood(LogLikelihood):
    """
    Likelihood for data with uncertainties following a Poisson distribution.
    This is useful e.g. for (binned) photon count data.

    Parameters
    ----------
    x : iterable
        x-coordinate of the data

    y : iterable
        y-coordinte of the data

    model : an ``astropy.modeling.FittableModel`` instance
        The model to use in the likelihood.

    Attributes
    ----------
    x : iterable
        x-coordinate of the data

    y : iterable
        y-coordinte of the data

    yerr : iterable
        the uncertainty on the data, as standard deviation

    model : an ``astropy.modeling.FittableModel`` instance
        The model to use in the likelihood.

    npar : int
        The number of free parameters in the model
    """

    def __init__(self, x, y, model):
        self.x = x
        self.y = y
        self.model = model
        self.npar = len(_free_parameter_names(self.model))

    def evaluate(self, pars, neg=False):
        """
        Evaluate the log-likelihood for a given set of parameters.

        Parameters
        ----------
        pars : numpy.ndarray
            An array of parameters at which to evaluate the model
            and subsequently the log-likelihood. Note that the
            length of this array must match the free parameters in
            ``model``, i.e. ``npar``

        neg : bool, optional, default ``False``
            If ``True``, return the *negative* log-likelihood, i.e.
            ``-loglike``, rather than ``loglike``. This is useful e.g.
            for optimization routines, which generally minimize
            functions.

        Returns
        -------
        loglike : float
            The log(likelihood) value for the data and model.

        """
        if np.size(pars) != self.npar:
            raise IncorrectParameterError("Input parameters must" + " match model parameters!")

        _set_free_parameters(self.model, pars)

        mean_model = self.model(self.x)

        loglike = np.sum(-mean_model + self.y * np.log(mean_model) - scipy_gammaln(self.y + 1.0))

        loglike = assign_if_not_finite(loglike, logmin)

        if neg:
            return -loglike
        else:
            return loglike


class PSDLogLikelihood(LogLikelihood):
    """
    A likelihood based on the Chi-square distribution, appropriate for modelling
    (averaged) power spectra. Note that this is *not* the same as the statistic
    astronomers commonly call *Chi-Square*, which is a fit statistic derived from
    the Gaussian log-likelihood, defined elsewhere in this module.

    Parameters
    ----------
    freq : iterable
        Array with frequencies

    power : iterable
        Array with (averaged/singular) powers corresponding to the
        frequencies in ``freq``

    model : an ``astropy.modeling.FittableModel`` instance
        The model to use in the likelihood.

    m : int
        1/2 of the degrees of freedom

    Attributes
    ----------
    x : iterable
        x-coordinate of the data

    y : iterable
        y-coordinte of the data

    yerr : iterable
        the uncertainty on the data, as standard deviation

    model : an ``astropy.modeling.FittableModel`` instance
        The model to use in the likelihood.

    npar : int
        The number of free parameters in the model
    """

    def __init__(self, freq, power, model, m=1):
        LogLikelihood.__init__(self, freq, power, model)

        self.m = m
        self.npar = len(_free_parameter_names(self.model))

    def evaluate(self, pars, neg=False):
        """
        Evaluate the log-likelihood for a given set of parameters.

        Parameters
        ----------
        pars : numpy.ndarray
            An array of parameters at which to evaluate the model
            and subsequently the log-likelihood. Note that the
            length of this array must match the free parameters in
            ``model``, i.e. ``npar``

        neg : bool, optional, default ``False``
            If ``True``, return the *negative* log-likelihood, i.e.
            ``-loglike``, rather than ``loglike``. This is useful e.g.
            for optimization routines, which generally minimize
            functions.

        Returns
        -------
        loglike : float
            The log(likelihood) value for the data and model.

        """
        if np.size(pars) != self.npar:
            raise IncorrectParameterError("Input parameters must" + " match model parameters!")

        _set_free_parameters(self.model, pars)

        mean_model = self.model(self.x)

        with warnings.catch_warnings(record=True) as out:
            if not isinstance(self.m, Iterable) and self.m == 1:
                loglike = -np.sum(np.log(mean_model)) - np.sum(self.y / mean_model)

            else:
                # Eq. A1 of Barret & Vaughan (2012) gives -2 log(L): this is half of it.
                # Terms that only depend on m are left out.
                loglike = -(
                    np.sum(self.m * np.log(mean_model))
                    + np.sum(self.m * self.y / mean_model)
                    + np.sum((1.0 - self.m) * np.log(self.y))
                )

        loglike = assign_if_not_finite(loglike, logmin)

        if neg:
            return -loglike
        else:
            return loglike


class LaplaceLogLikelihood(LogLikelihood):
    """
    A Laplace likelihood for the cospectrum.

    The Laplace distribution describes the cospectrum of pure noise, calculated from a single
    segment, with no averaging or rebinning. In the presence of a signal, the distribution is
    different, and the best-fit model is too low (by 30-40% in simulations). For averaged
    cospectra, use :class:`GaussianLogLikelihood` instead.

    Parameters
    ----------
    x : iterable
        Array with independent variable

    y : iterable
        Array with dependent variable

    model : an ``astropy.modeling.FittableModel`` instance
        The model to use in the likelihood.

    yerr : iterable
        The scale of the Laplace distribution of each point of ``y``, i.e. its standard
        deviation divided by the square root of 2

    Attributes
    ----------
    x : iterable
        x-coordinate of the data

    y : iterable
        y-coordinte of the data

    yerr : iterable
        the scale of the Laplace distribution, i.e. the standard deviation divided by the
        square root of 2

    model : an ``astropy.modeling.FittableModel`` instance
        The model to use in the likelihood.

    npar : int
        The number of free parameters in the model
    """

    def __init__(self, x, y, yerr, model):
        LogLikelihood.__init__(self, x, y, model)
        self.yerr = yerr

        self.npar = len(_free_parameter_names(self.model))

    def evaluate(self, pars, neg=False):
        """
        Evaluate the log-likelihood for a given set of parameters.

        Parameters
        ----------
        pars : numpy.ndarray
            An array of parameters at which to evaluate the model
            and subsequently the log-likelihood. Note that the
            length of this array must match the free parameters in
            ``model``, i.e. ``npar``

        neg : bool, optional, default ``False``
            If ``True``, return the *negative* log-likelihood, i.e.
            ``-loglike``, rather than ``loglike``. This is useful e.g.
            for optimization routines, which generally minimize
            functions.

        Returns
        -------
        loglike : float
            The log(likelihood) value for the data and model.
        """

        if np.size(pars) != self.npar:
            raise IncorrectParameterError("Input parameters must" + " match model parameters!")

        _set_free_parameters(self.model, pars)

        mean_model = self.model(self.x)

        with warnings.catch_warnings(record=True) as out:
            loglike = np.sum(-np.log(2.0 * self.yerr) - (np.abs(self.y - mean_model) / self.yerr))

        loglike = assign_if_not_finite(loglike, logmin)

        if neg:
            return -loglike
        else:
            return loglike


class Posterior(object):
    """
    Define a :class:`Posterior` object.

    The :class:`Posterior` describes the Bayesian probability distribution of
    a set of parameters :math:`\\theta` given some observed data :math:`D` and
    some prior assumptions :math:`I`.

    It is defined as

    .. math::

        p(\\theta | D, I) = p(D | \\theta, I) p(\\theta | I)/p(D| I)

    where :math:`p(D | \\theta, I)` describes the likelihood, i.e. the
    sampling distribution of the data and the (parametric) model, and
    :math:`p(\\theta | I)` describes the prior distribution, i.e. our information
    about the parameters :math:`\\theta` before we gathered the data.
    The marginal likelihood :math:`p(D| I)` describes the probability of
    observing the data given the model assumptions, integrated over the
    space of all parameters.

    Parameters
    ----------
    x : iterable
        The abscissa or independent variable of the data. This could
        in principle be a multi-dimensional array.

    y : iterable
        The ordinate or dependent variable of the data.

    model : ``astropy.modeling.models`` instance
        The parametric model supposed to represent the data. For details
        see the ``astropy.modeling`` documentation

    kwargs :
        keyword arguments related to the subclasses of :class:`Posterior`. For
        details, see the documentation of the individual subclasses

    References
    ----------
    * Sivia, D. S., and J. Skilling. "Data Analysis: \
        A Bayesian Tutorial. 2006."
    * Gelman, Andrew, et al. Bayesian data analysis. Vol. 2. Boca Raton, \
        FL, USA: Chapman & Hall/CRC, 2014.
    * von Toussaint, Udo. "Bayesian inference in physics." \
        Reviews of Modern Physics 83.3 (2011): 943.
    * Hogg, David W. "Probability Calculus for inference". \
        arxiv: 1205.4446

    """

    def __init__(self, x, y, model, **kwargs):
        self.x = x
        self.y = y

        self.model = model

        self.npar = len(_free_parameter_names(self.model))

    def logposterior(self, t0, neg=False):
        """
        Definition of the log-posterior.
        Requires methods ``loglikelihood`` and ``logprior`` to both
        be defined.

        Note that ``loglikelihood`` is set in the subclass of :class:`Posterior`
        appropriate for your problem at hand, as is ``logprior``.

        Parameters
        ----------
        t0 : {numpy.ndarray | dict}
            The parameters at which to evaluate the model
            and subsequently the log-posterior. If an array, its
            length must match the free parameters in
            ``model``, i.e. ``npar``. If a dictionary of form
            ``{"parameter name": value}``, it must have all free parameters.

        neg : bool, optional, default ``False``
            If ``True``, return the *negative* log-posterior, i.e.
            ``-lpost``, rather than ``lpost``. This is useful e.g.
            for optimization routines, which generally minimize
            functions.

        Returns
        -------
        lpost : float
            The value of the log-posterior for the given parameters ``t0``
        """

        if not hasattr(self, "logprior"):
            raise PriorUndefinedError(
                "There is no prior implemented. " + "Cannot calculate posterior!"
            )

        if not hasattr(self, "loglikelihood"):
            raise LikelihoodUndefinedError(
                "There is no likelihood implemented. " + "Cannot calculate posterior!"
            )

        t0 = _free_parameter_values(self, t0)
        logpr = self.logprior(t0)
        loglike = self.loglikelihood(t0)

        if np.isclose(logpr, logmin):
            lpost = logmin
        else:
            lpost = logpr + loglike

        if neg is True:
            return -lpost
        else:
            return lpost

    def __call__(self, t0, neg=False):
        return self.logposterior(t0, neg=neg)


class PSDPosterior(Posterior):
    """
    :class:`Posterior` distribution for power spectra.
    Uses an exponential distribution for the errors in the likelihood,
    or a :math:`\\chi^2` distribution with :math:`2M` degrees of freedom, where
    :math:`M` is the number of frequency bins or power spectra averaged in each bin.


    Parameters
    ----------
    freq : iterable
        Array with frequencies

    power : iterable
        Array with (averaged/singular) powers corresponding to the
        frequencies in ``freq``

    model : instance of any subclass of ``astropy.modeling.FittableModel``
        The model for the power spectrum.

    priors : dict of form ``{"parameter name": function}``, optional
        A dictionary with the definitions for the prior probabilities.
        For each parameter in ``model``, there must be a prior defined with
        a key of the exact same name as stored in ``model.param_names``.
        The item for each key is a function definition defining the prior
        (e.g. a lambda function or a ``scipy.stats.distribution.pdf``.
        If ``priors = None``, then no prior is set. This means priors need
        to be added by hand using the :func:`set_logprior` function defined in
        this module. Note that it is impossible to call a :class:`Posterior` object
        itself or the ``self.logposterior`` method without defining a prior.

    m : int, default ``1``
        The number of averaged periodograms or frequency bins in ``ps``.
        Useful for binned/averaged periodograms, since the value of
        m will change the likelihood function!

    Attributes
    ----------
    ps : {:class:`stingray.Powerspectrum` | :class:`stingray.AveragedPowerspectrum`} instance
        the :class:`stingray.Powerspectrum` object containing the data

    x : numpy.ndarray
        The independent variable (list of frequencies) stored in ``ps.freq``

    y : numpy.ndarray
        The dependent variable (list of powers) stored in ``ps.power``

    model : instance of any subclass of ``astropy.modeling.FittableModel``
        The model for the power spectrum.

    """

    def __init__(self, freq, power, model, priors=None, m=1):
        self.loglikelihood = PSDLogLikelihood(freq, power, model, m=m)

        self.m = m
        Posterior.__init__(self, freq, power, model)

        if not priors is None:
            self.logprior = set_logprior(self, priors)


class PoissonPosterior(Posterior):
    """
    :class:`Posterior` for Poisson light curve data. Primary intended use is for
    modelling X-ray light curves, but alternative uses are conceivable.

    Parameters
    ----------
    x : numpy.ndarray
        The independent variable (e.g. time stamps of a light curve)

    y : numpy.ndarray
        The dependent variable (e.g. counts per bin of a light curve)

    model : instance of any subclass of ``astropy.modeling.FittableModel``
        The model for the power spectrum.

    priors : dict of form ``{"parameter name": function}``, optional
        A dictionary with the definitions for the prior probabilities.
        For each parameter in ``model``, there must be a prior defined with
        a key of the exact same name as stored in ``model.param_names``.
        The item for each key is a function definition defining the prior
        (e.g. a lambda function or a ``scipy.stats.distribution.pdf``.
        If ``priors = None``, then no prior is set. This means priors need
        to be added by hand using the :func:`set_logprior` function defined in
        this module. Note that it is impossible to call a :class:`Posterior` object
        itself or the ``self.logposterior`` method without defining a prior.

    Attributes
    ----------
    x : numpy.ndarray
        The independent variable (list of frequencies) stored in ps.freq

    y : numpy.ndarray
        The dependent variable (list of powers) stored in ps.power

    model : instance of any subclass of ``astropy.modeling.FittableModel``
        The model for the power spectrum.

    """

    def __init__(self, x, y, model, priors=None):
        self.x = x
        self.y = y

        self.loglikelihood = PoissonLogLikelihood(self.x, self.y, model)

        Posterior.__init__(self, self.x, self.y, model)

        if not priors is None:
            self.logprior = set_logprior(self, priors)


class GaussianPosterior(Posterior):
    """
    A general class for two-dimensional data following a Gaussian
    sampling distribution.

    Parameters
    ----------
    x : numpy.ndarray
        independent variable

    y : numpy.ndarray
        dependent variable

    yerr : numpy.ndarray
        measurement uncertainties for y

    model : instance of any subclass of ``astropy.modeling.FittableModel``
        The model for the power spectrum.

    priors : dict of form ``{"parameter name": function}``, optional
        A dictionary with the definitions for the prior probabilities.
        For each parameter in ``model``, there must be a prior defined with
        a key of the exact same name as stored in ``model.param_names``.
        The item for each key is a function definition defining the prior
        (e.g. a lambda function or a ``scipy.stats.distribution.pdf``.
        If ``priors = None``, then no prior is set. This means priors need
        to be added by hand using the :func:`set_logprior` function defined in
        this module. Note that it is impossible to call a :class:`Posterior` object
        itself or the ``self.logposterior`` method without defining a prior.

    """

    def __init__(self, x, y, yerr, model, priors=None):
        self.loglikelihood = GaussianLogLikelihood(x, y, yerr, model)

        Posterior.__init__(self, x, y, model)

        self.yerr = yerr

        if not priors is None:
            self.logprior = set_logprior(self, priors)


class LaplacePosterior(Posterior):
    """
    A posterior for data following a Laplace distribution, such as the cospectrum of pure noise
    without any averaging. See :class:`LaplaceLogLikelihood` for its limits.

    Parameters
    ----------
    x : numpy.ndarray
        independent variable

    y : numpy.ndarray
        dependent variable

    yerr : numpy.ndarray
        The scale of the Laplace distribution of each point of ``y``, i.e. its standard
        deviation divided by the square root of 2

    model : instance of any subclass of ``astropy.modeling.FittableModel``
        The model for the power spectrum.

    priors : dict of form ``{"parameter name": function}``, optional
        A dictionary with the definitions for the prior probabilities.
        For each parameter in ``model``, there must be a prior defined with
        a key of the exact same name as stored in ``model.param_names``.
        The item for each key is a function definition defining the prior
        (e.g. a lambda function or a ``scipy.stats.distribution.pdf``.
        If ``priors = None``, then no prior is set. This means priors need
        to be added by hand using the :func:`set_logprior` function defined in
        this module. Note that it is impossible to call a :class:`Posterior` object
        itself or the ``self.logposterior`` method without defining a prior.

    """

    def __init__(self, x, y, yerr, model, priors=None):
        self.loglikelihood = LaplaceLogLikelihood(x, y, yerr, model)

        Posterior.__init__(self, x, y, model)

        self.yerr = yerr

        if not priors is None:
            self.logprior = set_logprior(self, priors)
