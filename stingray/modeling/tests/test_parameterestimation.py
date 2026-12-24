import numpy as np
import scipy.stats
import os
import re
import warnings
import logging

import pytest
from astropy.modeling import models

from stingray import Powerspectrum, AveragedPowerspectrum
from stingray.modeling import ParameterEstimation, PSDParEst, OptimizationResults, SamplingResults
from stingray.modeling import PSDPosterior, set_logprior, PSDLogLikelihood, LogLikelihood
from stingray.modeling import GaussianLogLikelihood, PoissonLogLikelihood, LaplaceLogLikelihood
from stingray.modeling.posterior import fitter_to_model_params
from stingray.loggingconfig import CustomFormatter

try:
    import emcee

    can_sample = True
except ImportError:
    can_sample = False

import matplotlib.pyplot as plt

pytestmark = pytest.mark.slow


class LogLikelihoodDummy(LogLikelihood):
    def __init__(self, x, y, model):
        LogLikelihood.__init__(self, x, y, model)

    def evaluate(self, parse, neg=False):
        return np.nan


class OptimizationResultsSubclassDummy(OptimizationResults):
    def __init__(self, lpost, res, neg, log=None):
        if log is None:
            self.log = logging.getLogger("Fitting summary")
            self.log.setLevel(logging.DEBUG)
            if not self.log.handlers:
                ch = logging.StreamHandler()
                formatter = CustomFormatter()
                ch.setFormatter(formatter)
                ch.setLevel(logging.DEBUG)
                self.log.addHandler(ch)

        self.neg = neg
        if res is not None:
            self.result = res.fun
            self.p_opt = res.x
        else:
            self.result = None
            self.p_opt = None
        self.model = lpost.model


class TestParameterEstimation(object):
    @classmethod
    def setup_class(cls):
        np.random.seed(100)
        m = 1
        nfreq = 100
        freq = np.arange(nfreq)
        noise = np.random.exponential(size=nfreq)
        power = noise * 2.0

        ps = Powerspectrum()
        ps.freq = freq
        ps.power = power
        ps.m = m
        ps.df = freq[1] - freq[0]
        ps.norm = "leahy"

        cls.ps = ps
        cls.a_mean, cls.a_var = 2.0, 1.0

        cls.model = models.Const1D()

        p_amplitude = lambda amplitude: scipy.stats.norm(loc=cls.a_mean, scale=cls.a_var).pdf(
            amplitude
        )

        cls.priors = {"amplitude": p_amplitude}
        cls.lpost = PSDPosterior(cls.ps.freq, cls.ps.power, cls.model, m=cls.ps.m)
        cls.lpost.logprior = set_logprior(cls.lpost, cls.priors)

    def test_par_est_initializes(self):
        pe = ParameterEstimation()

    def test_parest_stores_max_post_correctly(self):
        """
        Make sure the keyword for Maximum A Posteriori fits is stored correctly
        as a default.
        """
        pe = ParameterEstimation()

        assert pe.max_post is True, "max_post should be set to True as a default."

    def test_object_works_with_loglikelihood_object(self):
        llike = PSDLogLikelihood(self.ps.freq, self.ps.power, self.model, m=self.ps.m)
        pe = ParameterEstimation()
        res = pe.fit(llike, [2.0])
        assert isinstance(res, OptimizationResults), "res must be of type OptimizationResults"

    def test_fit_fails_when_object_is_not_posterior_or_likelihood(self):
        x = np.ones(10)
        y = np.ones(10)
        pe = ParameterEstimation()
        with pytest.raises(TypeError):
            res = pe.fit(x, y)

    def test_fit_fails_without_lpost_or_t0(self):
        pe = ParameterEstimation()
        with pytest.raises(TypeError):
            res = pe.fit()

    def test_fit_fails_without_t0(self):
        pe = ParameterEstimation()
        with pytest.raises(TypeError):
            res = pe.fit(np.ones(10))

    def test_fit_fails_with_incorrect_number_of_parameters(self):
        pe = ParameterEstimation()
        t0 = [1, 2]
        with pytest.raises(ValueError):
            res = pe.fit(self.lpost, t0)

    def test_fit_method_works_with_correct_parameter(self):
        pe = ParameterEstimation()
        t0 = [2.0]
        res = pe.fit(self.lpost, t0)

    def test_fit_method_fails_with_too_many_tries(self):
        lpost = LogLikelihoodDummy(self.ps.freq, self.ps.power, self.model)
        pe = ParameterEstimation()
        t0 = [2.0]

        with pytest.raises(Exception):
            res = pe.fit(lpost, t0, neg=True)

    def test_compute_lrt_fails_when_garbage_goes_in(self):
        pe = ParameterEstimation()
        t0 = [2.0]

        with pytest.raises(TypeError):
            pe.compute_lrt(self.lpost, t0, None, t0)

        with pytest.raises(ValueError):
            pe.compute_lrt(self.lpost, t0[:-1], self.lpost, t0)

    def test_compute_lrt_sets_max_post_to_false(self):
        t0 = [2.0]
        pe = ParameterEstimation(max_post=True)

        assert pe.max_post is True
        delta_deviance, opt1, opt2 = pe.compute_lrt(self.lpost, t0, self.lpost, t0)

        assert pe.max_post is False
        assert delta_deviance < 1e-7

    @pytest.mark.skipif("not can_sample")
    def test_sampler_runs(self):
        pe = ParameterEstimation()
        if os.path.exists("test_corner.pdf"):
            os.unlink("test_corner.pdf")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            sample_res = pe.sample(
                self.lpost, [2.0], nwalkers=50, niter=10, burnin=50, print_results=True, plot=True
            )

        assert os.path.exists("test_corner.pdf")
        assert sample_res.acceptance > 0.25
        assert isinstance(sample_res, SamplingResults)

    # TODO: Fix pooling with the current setup of logprior
    #    @pytest.mark.skipif("not can_sample")
    #    def test_sampler_pooling(self):
    #        pe = ParameterEstimation()
    #        if os.path.exists("test_corner.pdf"):
    #            os.unlink("test_corner.pdf")
    #        with pytest.warns(RuntimeWarning):
    #            sample_res = pe.sample(self.lpost, [2.0], nwalkers=50, niter=10,
    #                                   burnin=50, print_results=True, plot=True,
    #                                   pool=True)

    @pytest.mark.skipif("not can_sample")
    def test_walkers_stay_inside_the_prior(self):
        """When the best fit is close to the edge of the prior, many walkers are drawn outside.
        None of the final samples can be there, where the posterior probability is zero."""
        rng = np.random.default_rng(12)
        power = 2.0 * rng.exponential(size=100)
        priors = {"amplitude": lambda a: scipy.stats.uniform(2.0, 3.0).pdf(a)}
        lpost = PSDPosterior(np.arange(1, 101), power, models.Const1D(2.0), priors=priors, m=1)

        np.random.seed(12)
        res = ParameterEstimation().sample(
            lpost, [2.05], cov=[[0.04]], nwalkers=30, niter=50, burnin=50, print_results=False
        )
        assert np.all((res.samples >= 2.0) & (res.samples <= 5.0))

    @pytest.mark.skipif("not can_sample")
    def test_sampling_fails_if_all_walkers_are_outside_the_prior(self):
        """Starting far from the region allowed by the prior gives a clear error."""
        priors = {"amplitude": lambda a: scipy.stats.uniform(2.0, 3.0).pdf(a)}
        lpost = PSDPosterior(np.arange(1, 11), np.ones(10), models.Const1D(), priors=priors, m=1)
        with pytest.raises(ValueError, match="outside the prior"):
            ParameterEstimation().sample(lpost, [100.0], cov=[[0.01]], nwalkers=10, niter=5)

    @pytest.mark.skipif("can_sample")
    def test_sample_raises_error_without_emcee(self):
        pe = ParameterEstimation()

        with pytest.raises(ImportError):
            sample_res = pe.sample(self.lpost, [2.0])

    def test_simulate_lrt_fails_in_superclass(self):
        pe = ParameterEstimation()
        with pytest.raises(NotImplementedError):
            pe.simulate_lrts(None, None, None, None, None)


class TestOptimizationResults(object):
    @classmethod
    def setup_class(cls):
        np.random.seed(1000)
        m = 1
        nfreq = 100
        freq = np.arange(nfreq)
        noise = np.random.exponential(size=nfreq)
        power = noise * 2.0

        ps = Powerspectrum()
        ps.freq = freq
        ps.power = power
        ps.m = m
        ps.n = freq.shape[0]
        ps.df = freq[1] - freq[0]
        ps.norm = "leahy"

        cls.ps = ps
        cls.a_mean, cls.a_var = 2.0, 1.0

        cls.model = models.Const1D()

        p_amplitude = lambda amplitude: scipy.stats.norm(loc=cls.a_mean, scale=cls.a_var).pdf(
            amplitude
        )

        cls.priors = {"amplitude": p_amplitude}
        cls.lpost = PSDPosterior(cls.ps.freq, cls.ps.power, cls.model, m=cls.ps.m)
        cls.lpost.logprior = set_logprior(cls.lpost, cls.priors)

        cls.fitmethod = "powell"
        cls.max_post = True
        cls.t0 = np.array([2.0])
        cls.neg = True

        cls.opt = scipy.optimize.minimize(
            cls.lpost, cls.t0, method=cls.fitmethod, args=cls.neg, tol=1.0e-10
        )

        cls.opt.x = np.atleast_1d(cls.opt.x)
        cls.optres = OptimizationResultsSubclassDummy(cls.lpost, cls.opt, neg=True)

    def test_object_initializes_correctly(self):
        res = OptimizationResults(self.lpost, self.opt, neg=self.neg)
        assert hasattr(res, "p_opt")
        assert hasattr(res, "result")
        assert hasattr(res, "deviance")
        assert hasattr(res, "aic")
        assert hasattr(res, "bic")
        assert hasattr(res, "model")
        assert isinstance(res.model, models.Const1D)
        assert res.p_opt == self.opt.x, "res.p_opt must be the same as opt.x!"
        assert np.isclose(res.p_opt[0], 2.0, atol=0.1, rtol=0.1)
        assert res.model == self.lpost.model
        assert res.result == self.opt.fun

        mean_model = np.ones_like(self.lpost.x) * self.opt.x[0]
        assert np.allclose(res.mfit, mean_model), (
            "res.model should be exactly the model for the data."
        )

    def test_compute_criteria_works_correctly(self):
        res = OptimizationResults(self.lpost, self.opt, neg=self.neg)

        test_deviance = -2 * self.lpost.loglikelihood(res.p_opt, neg=False)
        test_aic = test_deviance + 2.0 * res.p_opt.shape[0]
        test_bic = test_deviance + res.p_opt.shape[0] * np.log(self.lpost.x.shape[0])

        assert np.isclose(res.aic, test_aic, atol=0.1, rtol=0.1)
        assert np.isclose(res.bic, test_bic, atol=0.1, rtol=0.1)
        assert np.isclose(res.deviance, test_deviance, atol=0.1, rtol=0.1)

    def test_merit_calculated_correctly(self):
        res = OptimizationResults(self.lpost, self.opt, neg=self.neg)

        test_merit = np.sum(((self.ps.power - 2.0) / 2.0) ** 2.0)
        assert np.isclose(res.merit, test_merit, rtol=0.2)

    def test_compute_statistics_computes_mfit(self):
        assert hasattr(self.optres, "mfit") is False
        self.optres._compute_statistics(self.lpost)

        assert hasattr(self.optres, "mfit")

    def test_compute_model(self):
        self.optres._compute_model(self.lpost)

        assert hasattr(self.optres, "mfit"), (
            "OptimizationResult object should have mfit attribute at this point!"
        )

        fitter_to_model_params(self.model, self.opt.x)
        mfit_test = self.model(self.lpost.x)

        assert np.allclose(self.optres.mfit, mfit_test)

    def test_compute_statistics_computes_all_statistics(self):
        self.optres._compute_statistics(self.lpost)

        assert hasattr(self.optres, "merit")
        assert hasattr(self.optres, "dof")
        assert hasattr(self.optres, "sexp")
        assert hasattr(self.optres, "ssd")
        assert hasattr(self.optres, "sobs")

        test_merit = np.sum(((self.ps.power - 2.0) / 2.0) ** 2.0)
        test_dof = self.ps.n - self.lpost.npar
        test_sexp = 2.0 * self.lpost.x.shape[0] * len(self.optres.p_opt)
        test_ssd = np.sqrt(2.0 * test_sexp)
        test_sobs = np.sum(self.ps.power - self.optres.p_opt[0])

        assert np.isclose(test_merit, self.optres.merit, rtol=0.2)
        assert test_dof == self.optres.dof
        assert test_sexp == self.optres.sexp
        assert test_ssd == self.optres.ssd
        assert np.isclose(test_sobs, self.optres.sobs, atol=0.01, rtol=0.01)

    def test_compute_criteria_returns_correct_attributes(self):
        """Deviance, AIC and BIC follow their definitions."""
        self.optres._compute_criteria(self.lpost)

        assert hasattr(self.optres, "aic")
        assert hasattr(self.optres, "bic")
        assert hasattr(self.optres, "deviance")

        npar = self.optres.p_opt.shape[0]

        # From the definitions: they contain the likelihood only, even if the fit used priors
        test_deviance = -2 * self.lpost.loglikelihood(self.optres.p_opt, neg=False)
        test_aic = test_deviance + 2.0 * npar
        test_bic = test_deviance + npar * np.log(self.ps.freq.shape[0])

        assert np.isclose(test_aic, self.optres.aic)
        assert np.isclose(test_bic, self.optres.bic)
        assert np.isclose(test_deviance, self.optres.deviance)

    def test_print_summary_works(self, logger, caplog):
        self.optres._compute_covariance(self.lpost, None)
        self.optres.print_summary(self.lpost)

        assert "Parameter amplitude" in caplog.text
        assert "Fitting statistics" in caplog.text
        assert "number of data points" in caplog.text
        assert "Deviance [-2 log L] D =" in caplog.text
        assert "The Akaike Information Criterion of the model is" in caplog.text
        assert "The Bayesian Information Criterion of the model is" in caplog.text
        assert "The figure-of-merit function for this model" in caplog.text
        assert "Summed Residuals S =" in caplog.text
        assert "Expected S" in caplog.text
        assert "merit function" in caplog.text

    def test_print_summary_numbers_have_the_intended_decimals(self, caplog):
        """Each number in the fit summary is printed with 3 or 5 decimals, with no stray text."""
        self.optres._compute_covariance(self.lpost, None)
        self.optres.print_summary(self.lpost)

        num = r"-?\d+\.\d{%d}"
        patterns = [
            r"Deviance \[-2 log L\] D = " + num % 3 + r"$",
            r"is: " + num % 5 + r" and the fit for \d+ dof is " + num % 3 + r"$",
            r"Summed Residuals S = " + num % 5 + r"$",
            r"Expected S ~ " + num % 5 + r" \+/- " + num % 5 + r"$",
        ]
        for pattern in patterns:
            assert re.search(pattern, caplog.text, flags=re.MULTILINE), pattern


if can_sample:

    class SamplingResultsDummy(SamplingResults):
        def __init__(self, sampler, ci_min=0.05, ci_max=0.95, log=None):
            if log is None:
                self.log = logging.getLogger("Fitting summary")
                self.log.setLevel(logging.DEBUG)
                if not self.log.handlers:
                    ch = logging.StreamHandler()
                    ch.setLevel(logging.DEBUG)
                    self.log.addHandler(ch)

            # store all the samples
            self.samples = sampler.get_chain(flat=True)

            chain_ndims = sampler.get_chain().shape
            self.niter = float(chain_ndims[0])
            self.nwalkers = float(chain_ndims[1])

            # store number of dimensions
            self.ndim = chain_ndims[2]

            # compute and store acceptance fraction
            self.acceptance = np.nanmean(sampler.acceptance_fraction)
            self.L = self.acceptance * self.samples.shape[0]

    class TestSamplingResults(object):
        @classmethod
        def setup_class(cls):
            m = 1
            nfreq = 100
            freq = np.arange(nfreq)
            noise = np.random.default_rng(200).exponential(size=nfreq)
            # The mean of the data is exactly 2
            power = 2.0 * noise / np.mean(noise)

            ps = Powerspectrum()
            ps.freq = freq
            ps.power = power
            ps.m = m
            ps.df = freq[1] - freq[0]
            ps.norm = "leahy"

            cls.ps = ps
            cls.a_mean, cls.a_var = 2.0, 1.0

            cls.model = models.Const1D()

            p_amplitude = lambda amplitude: scipy.stats.norm(loc=cls.a_mean, scale=cls.a_var).pdf(
                amplitude
            )

            cls.priors = {"amplitude": p_amplitude}
            cls.lpost = PSDPosterior(cls.ps.freq, cls.ps.power, cls.model, m=cls.ps.m)
            cls.lpost.logprior = set_logprior(cls.lpost, cls.priors)

            cls.fitmethod = "BFGS"
            cls.max_post = True
            cls.t0 = [2.0]
            cls.neg = True

            pe = ParameterEstimation()
            res = pe.fit(cls.lpost, cls.t0)

            cls.nwalkers = 50
            cls.niter = 100

            np.random.seed(200)
            p0 = np.array(
                [np.random.multivariate_normal(res.p_opt, res.cov) for i in range(cls.nwalkers)]
            )

            cls.sampler = emcee.EnsembleSampler(
                cls.nwalkers, len(res.p_opt), cls.lpost, args=[False]
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                _, _, _ = cls.sampler.run_mcmc(p0, cls.niter)

        def test_can_sample_is_true(self):
            assert can_sample

        def test_sample_results_object_initializes(self):
            s = SamplingResults(self.sampler)

            assert s.samples.shape[0] == self.nwalkers * self.niter
            assert s.acceptance > 0.25
            assert np.isclose(s.L, s.acceptance * self.nwalkers * self.niter)

        def test_numbers_of_walkers_and_steps(self):
            """The numbers of walkers and steps are not swapped."""
            s = SamplingResults(self.sampler)
            assert (s.nwalkers, s.niter) == (self.nwalkers, self.niter)

        def test_rhat_is_large_without_convergence(self):
            """If walkers are stuck around two different values, R_hat is far from 1, whatever the
            units of the parameter."""
            for scale in [1.0, 1e-3]:
                sampler = emcee.EnsembleSampler(
                    20, 1, lambda p: -((abs(p[0]) - 100 * scale) ** 2) / (2 * scale**2)
                )
                start = np.repeat([-100.0, 100.0], 10) + np.random.default_rng(1).normal(size=20)
                sampler.run_mcmc(start[:, None] * scale, 200)
                assert SamplingResults(sampler).rhat[0] > 10

        def test_check_convergence_works(self):
            s = SamplingResultsDummy(self.sampler)
            s._check_convergence(self.sampler)
            assert hasattr(s, "rhat")

            # Close to 1, for chains that have converged
            assert 1.0 < s.rhat[0] < 1.3

            s._infer()
            assert hasattr(s, "mean")
            assert hasattr(s, "std")
            assert hasattr(s, "ci")

            test_mean = 2.0
            test_std = 0.2

            assert np.isclose(test_mean, s.mean[0], rtol=0.1)
            assert np.isclose(test_std, s.std[0], atol=0.01, rtol=0.01)
            assert s.ci.size == 2

        def test_infer_computes_correct_values(self):
            s = SamplingResults(self.sampler)

        def test_print_results_acceptance_fraction_has_five_decimals(self, caplog):
            """The acceptance fraction in the MCMC summary is printed with 5 decimals."""
            res = SamplingResults(self.sampler)
            res.print_results()

            assert re.search(r"acceptance fraction is: -?\d+\.\d{5}$", caplog.text, re.MULTILINE)


@pytest.fixture()
def logger():
    logger = logging.getLogger("Some.Logger")
    logger.setLevel(logging.INFO)

    return logger


class TestPSDParEst(object):
    @classmethod
    def setup_class(cls):
        m = 1
        nfreq = 100
        freq = np.linspace(0, 10.0, nfreq + 1)[1:]

        rng = np.random.RandomState(100)  # set the seed for the random number generator
        noise = rng.exponential(size=nfreq)

        cls.model = models.Lorentz1D() + models.Const1D()

        cls.x_0_0 = 2.0
        cls.fwhm_0 = 0.05
        cls.amplitude_0 = 1000.0

        cls.amplitude_1 = 2.0
        cls.model.x_0_0 = cls.x_0_0
        cls.model.fwhm_0 = cls.fwhm_0
        cls.model.amplitude_0 = cls.amplitude_0
        cls.model.amplitude_1 = cls.amplitude_1

        p = cls.model(freq)

        np.random.seed(400)
        power = noise * p

        ps = Powerspectrum()
        ps.freq = freq
        ps.power = power
        ps.m = m
        ps.df = freq[1] - freq[0]
        ps.norm = "leahy"

        cls.ps = ps
        cls.a_mean, cls.a_var = 2.0, 1.0
        cls.a2_mean, cls.a2_var = 100.0, 10.0

        p_amplitude_1 = lambda amplitude: scipy.stats.norm(loc=cls.a_mean, scale=cls.a_var).pdf(
            amplitude
        )

        p_x_0_0 = lambda alpha: scipy.stats.uniform(0.0, 5.0).pdf(alpha)

        p_fwhm_0 = lambda alpha: scipy.stats.uniform(0.0, 0.5).pdf(alpha)

        p_amplitude_0 = lambda amplitude: scipy.stats.norm(loc=cls.a2_mean, scale=cls.a2_var).pdf(
            amplitude
        )

        cls.priors = {
            "amplitude_1": p_amplitude_1,
            "amplitude_0": p_amplitude_0,
            "x_0_0": p_x_0_0,
            "fwhm_0": p_fwhm_0,
        }

        cls.lpost = PSDPosterior(cls.ps.freq, cls.ps.power, cls.model, m=cls.ps.m)
        cls.lpost.logprior = set_logprior(cls.lpost, cls.priors)

        cls.fitmethod = "powell"
        cls.max_post = True
        cls.t0 = [cls.x_0_0, cls.fwhm_0, cls.amplitude_0, cls.amplitude_1]
        cls.neg = True

    @pytest.mark.parametrize("rebin", [0, 0.01])
    # The parameters are degenerate in these data
    @pytest.mark.filterwarnings("ignore:The errors of the fit are not reliable")
    def test_fitting_with_ties_and_bounds(self, capsys, rebin):
        double_f = lambda model: model.x_0_0 * 2
        model = self.model.copy()
        model += models.Lorentz1D(
            amplitude=model.amplitude_0, x_0=model.x_0_0 * 2, fwhm=model.fwhm_0
        )
        model.x_0_0 = self.model.x_0_0
        model.amplitude_0 = self.model.amplitude_0
        model.amplitude_1 = self.model.amplitude_1
        model.fwhm_0 = self.model.fwhm_0
        model.x_0_2.tied = double_f
        model.fwhm_0.bounds = [0, 10]
        model.amplitude_0.fixed = True

        p = model(self.ps.freq)

        noise = np.random.exponential(size=len(p))
        power = noise * p

        ps = Powerspectrum()
        ps.freq = self.ps.freq
        ps.power = power
        ps.m = self.ps.m
        ps.df = self.ps.df
        ps.norm = "leahy"

        if rebin != 0:
            ps = ps.rebin_log(rebin)

        pe = PSDParEst(ps, fitmethod="TNC")
        llike = PSDLogLikelihood(ps.freq, ps.power, model)

        true_pars = [
            self.x_0_0,
            self.fwhm_0,
            self.amplitude_1,
            model.amplitude_2.value,
            model.fwhm_2.value,
        ]

        res = pe.fit(llike, true_pars, neg=True)

        compare_pars = [
            self.x_0_0,
            self.fwhm_0,
            self.amplitude_1,
            model.amplitude_2.value,
            model.fwhm_2.value,
        ]

        assert np.allclose(compare_pars, res.p_opt, rtol=0.5)

    def test_par_est_initializes(self):
        pe = PSDParEst(self.ps)
        assert pe.max_post is True, "max_post should be set to True as a default."

    def test_fit_fails_when_object_is_not_posterior_or_likelihood(self):
        x = np.ones(10)
        y = np.ones(10)
        pe = PSDParEst(self.ps)
        with pytest.raises(TypeError):
            res = pe.fit(x, y)

    def test_fit_fails_without_lpost_or_t0(self):
        pe = PSDParEst(self.ps)
        with pytest.raises(TypeError):
            res = pe.fit()

    def test_fit_fails_without_t0(self):
        pe = PSDParEst(self.ps)
        with pytest.raises(TypeError):
            res = pe.fit(np.ones(10))

    def test_fit_fails_with_incorrect_number_of_parameters(self):
        pe = PSDParEst(self.ps)
        t0 = [1, 2]
        with pytest.raises(ValueError):
            res = pe.fit(self.lpost, t0)

    def test_fit_method_works_with_correct_parameter(self):
        pe = PSDParEst(self.ps)
        lpost = PSDPosterior(self.ps.freq, self.ps.power, self.model, self.priors, m=self.ps.m)
        t0 = [self.a2_mean, self.x_0_0, self.fwhm_0, self.amplitude_1]
        res = pe.fit(lpost, t0)
        assert isinstance(res, OptimizationResults), "res must be of type OptimizationResults"

        pe.plotfits(res, save_plot=True)

        assert os.path.exists("test_ps_fit.png")
        os.unlink("test_ps_fit.png")

        pe.plotfits(res, save_plot=True, log=True)
        assert os.path.exists("test_ps_fit.png")
        os.unlink("test_ps_fit.png")

        pe.plotfits(res, res2=res, save_plot=True)
        assert os.path.exists("test_ps_fit.png")
        os.unlink("test_ps_fit.png")

        pe.plotfits(res, res2=res, log=True, save_plot=True)
        assert os.path.exists("test_ps_fit.png")
        os.unlink("test_ps_fit.png")

    def test_compute_lrt_fails_when_garbage_goes_in(self):
        pe = PSDParEst(self.ps)
        t0 = [2.0, 1, 1, 1]

        with pytest.raises(TypeError):
            pe.compute_lrt(self.lpost, t0, None, t0)

        with pytest.raises(ValueError):
            pe.compute_lrt(self.lpost, t0[:-1], self.lpost, t0)

    def test_compute_lrt_works(self):
        t0 = [2.0, 1, 1, 1]
        pe = PSDParEst(self.ps, max_post=True)

        assert pe.max_post is True
        delta_deviance, _, _ = pe.compute_lrt(self.lpost, t0, self.lpost, t0)

        assert pe.max_post is False
        assert np.absolute(delta_deviance) < 1.5e-4

    # The parameters are degenerate in these data
    @pytest.mark.filterwarnings("ignore:The errors of the fit are not reliable")
    def test_simulate_lrts_works(self):
        m = 1
        nfreq = 100
        freq = np.linspace(1, 10, nfreq)
        rng = np.random.RandomState(100)
        noise = rng.exponential(size=nfreq)
        model = models.Const1D()
        model.amplitude = 2.0
        p = model(freq)
        power = noise * p

        ps = Powerspectrum()
        ps.freq = freq
        ps.power = power
        ps.m = m
        ps.df = freq[1] - freq[0]
        ps.norm = "leahy"

        loglike = PSDLogLikelihood(ps.freq, ps.power, model, m=1)

        s_all = np.atleast_2d(np.ones(5) * 2.0).T

        model2 = models.PowerLaw1D() + models.Const1D()
        model2.x_0_0.fixed = True
        loglike2 = PSDLogLikelihood(ps.freq, ps.power, model2, 1)

        pe = PSDParEst(ps)

        lrt_obs, res1, res2 = pe.compute_lrt(loglike, [2.0], loglike2, [2.0, 1.0, 2.0], neg=True)
        lrt_sim = pe.simulate_lrts(s_all, loglike, [2.0], loglike2, [2.0, 1.0, 2.0], seed=100)

        assert (lrt_obs > 0.4) and (lrt_obs < 0.6)
        assert np.all(lrt_sim < 10.0) and np.all(lrt_sim > 0.01)

    def test_compute_lrt_fails_with_wrong_input(self):
        pe = PSDParEst(self.ps)
        with pytest.raises(AssertionError):
            lrt_sim = pe.simulate_lrts(
                np.arange(5), self.lpost, [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]
            )

    def test_generate_model_data(self):
        pe = PSDParEst(self.ps)

        m = self.model
        fitter_to_model_params(m, self.t0)

        model = m(self.ps.freq)

        pe_model = pe._generate_model(
            self.lpost, [self.x_0_0, self.fwhm_0, self.amplitude_0, self.amplitude_1]
        )

        assert np.allclose(model, pe_model)

    def generate_data_rng_object_works(self):
        pe = PSDParEst(self.ps)

        sim_data1 = pe._generate_data(
            self.lpost, [self.x_0_0, self.fwhm_0, self.amplitude_0, self.amplitude_1], seed=1
        )
        sim_data2 = pe._generate_data(
            self.lpost, [self.x_0_0, self.fwhm_0, self.amplitude_0, self.amplitude_1], seed=1
        )

        assert np.allclose(sim_data1.power, sim_data2.power)

    def test_generate_data_produces_correct_distribution(self):
        model = models.Const1D()

        model.amplitude = 2.0

        p = model(self.ps.freq)

        seed = 100
        rng = np.random.RandomState(seed)

        noise = rng.exponential(size=len(p))
        power = noise * p

        ps = Powerspectrum()
        ps.freq = self.ps.freq
        ps.power = power
        ps.m = 1
        ps.df = self.ps.freq[1] - self.ps.freq[0]
        ps.norm = "leahy"

        lpost = PSDLogLikelihood(ps.freq, ps.power, model, m=1)

        pe = PSDParEst(ps)

        rng2 = np.random.RandomState(seed)
        sim_data = pe._generate_data(lpost, [2.0], rng2)

        assert np.allclose(ps.power, sim_data.power)

    def test_generate_model_breaks_with_wrong_input(self):
        pe = PSDParEst(self.ps)

        with pytest.raises(AssertionError):
            pe_model = pe._generate_model([1, 2, 3, 4], [1, 2, 3, 4])

    def test_generate_model_breaks_for_wrong_number_of_parameters(self):
        pe = PSDParEst(self.ps)

        with pytest.raises(AssertionError):
            pe_model = pe._generate_model(self.lpost, [1, 2, 3])

    def test_pvalue_calculated_correctly(self):
        a = [1, 1, 1, 2]
        obs_val = 1.5

        pe = PSDParEst(self.ps)
        pval = pe._compute_pvalue(obs_val, a)

        assert np.isclose(pval, 1.0 / len(a))

    def test_calibrate_lrt_fails_without_lpost_objects(self):
        pe = PSDParEst(self.ps)

        with pytest.raises(TypeError):
            pval = pe.calibrate_lrt(self.lpost, [1, 2, 3, 4], np.arange(10), np.arange(4))

    def test_calibrate_lrt_fails_with_wrong_parameters(self):
        pe = PSDParEst(self.ps)

        with pytest.raises(ValueError):
            pval = pe.calibrate_lrt(self.lpost, [1, 2, 3, 4], self.lpost, [1, 2, 3])

    # The parameters are degenerate in these data
    @pytest.mark.filterwarnings("ignore:The errors of the fit are not reliable")
    def test_calibrate_lrt_works_as_expected(self):
        m = 1
        df = 0.01
        freq = np.arange(df, 5 + df, df)
        nfreq = freq.size
        rng = np.random.RandomState(100)
        noise = rng.exponential(size=nfreq)
        model = models.Const1D()
        model.amplitude = 2.0
        p = model(freq)
        power = noise * p

        ps = Powerspectrum()
        ps.freq = freq
        ps.power = power
        ps.m = m
        ps.df = df
        ps.norm = "leahy"

        loglike = PSDLogLikelihood(ps.freq, ps.power, model, m=1)

        s_all = np.atleast_2d(np.ones(10) * 2.0).T

        model2 = models.PowerLaw1D() + models.Const1D()
        model2.x_0_0.fixed = True
        loglike2 = PSDLogLikelihood(ps.freq, ps.power, model2, m=1)

        pe = PSDParEst(ps)

        pval = pe.calibrate_lrt(
            loglike,
            [2.0],
            loglike2,
            [2.0, 1.0, 2.0],
            sample=s_all,
            max_post=False,
            nsim=5,
            seed=100,
        )

        assert pval > 0.001

    @pytest.mark.skipif("not can_sample")
    # The parameters are degenerate in these data
    @pytest.mark.filterwarnings("ignore:The errors of the fit are not reliable")
    def test_calibrate_lrt_works_with_sampling(self):
        m = 1
        nfreq = 100
        freq = np.linspace(1, 10, nfreq)
        rng = np.random.RandomState(100)
        noise = rng.exponential(size=nfreq)
        model = models.Const1D()
        model.amplitude = 2.0
        p = model(freq)
        power = noise * p

        ps = Powerspectrum()
        ps.freq = freq
        ps.power = power
        ps.m = m
        ps.df = freq[1] - freq[0]
        ps.norm = "leahy"

        lpost = PSDPosterior(ps.freq, ps.power, model, m=1)

        p_amplitude_1 = lambda amplitude: scipy.stats.norm(loc=2.0, scale=1.0).pdf(amplitude)

        p_alpha_0 = lambda alpha: scipy.stats.uniform(0.0, 5.0).pdf(alpha)

        p_amplitude_0 = lambda amplitude: scipy.stats.norm(loc=self.a2_mean, scale=self.a2_var).pdf(
            amplitude
        )

        priors = {"amplitude": p_amplitude_1}

        priors2 = {"amplitude_1": p_amplitude_1, "amplitude_0": p_amplitude_0, "alpha_0": p_alpha_0}

        lpost.logprior = set_logprior(lpost, priors)

        model2 = models.PowerLaw1D() + models.Const1D()
        model2.x_0_0.fixed = True
        lpost2 = PSDPosterior(ps.freq, ps.power, model2, 1)
        lpost2.logprior = set_logprior(lpost2, priors2)

        pe = PSDParEst(ps)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            pval = pe.calibrate_lrt(
                lpost,
                [2.0],
                lpost2,
                [2.0, 1.0, 2.0],
                sample=None,
                max_post=True,
                nsim=10,
                nwalkers=10,
                burnin=10,
                niter=10,
                seed=100,
            )

        assert pval > 0.001

    def test_find_highest_outlier_works_as_expected(self):
        mp_ind = 5
        max_power = 1000.0

        ps = Powerspectrum()
        ps.freq = np.arange(10)
        ps.power = np.ones_like(ps.freq)
        ps.power[mp_ind] = max_power
        ps.m = 1
        ps.df = ps.freq[1] - ps.freq[0]
        ps.norm = "leahy"

        pe = PSDParEst(ps)

        max_x, max_ind = pe._find_outlier(ps.freq, ps.power, max_power)

        assert np.isclose(max_x, ps.freq[mp_ind])
        assert max_ind == mp_ind

    def test_compute_highest_outlier_works(self):
        mp_ind = 5
        max_power = 1000.0

        ps = Powerspectrum()
        ps.freq = np.arange(10)
        ps.power = np.ones_like(ps.freq)
        ps.power[mp_ind] = max_power
        ps.m = 1
        ps.df = ps.freq[1] - ps.freq[0]
        ps.norm = "leahy"

        model = models.Const1D()
        p_amplitude = lambda amplitude: scipy.stats.norm(loc=1.0, scale=1.0).pdf(amplitude)

        priors = {"amplitude": p_amplitude}

        lpost = PSDPosterior(ps.freq, ps.power, model, 1)
        lpost.logprior = set_logprior(lpost, priors)

        pe = PSDParEst(ps)

        res = pe.fit(lpost, [1.0])

        res.mfit = np.ones_like(ps.freq)

        max_y, max_x, max_ind = pe._compute_highest_outlier(lpost, res)

        assert np.isclose(max_y[0], 2 * max_power)
        assert np.isclose(max_x[0], ps.freq[mp_ind])
        assert max_ind == mp_ind

    def test_simulate_highest_outlier_works(self):
        m = 1
        nfreq = 100
        seed = 100
        freq = np.linspace(1, 10, nfreq)
        rng = np.random.RandomState(seed)
        noise = rng.exponential(size=nfreq)
        model = models.Const1D()
        model.amplitude = 2.0
        p = model(freq)
        power = noise * p

        ps = Powerspectrum()
        ps.freq = freq
        ps.power = power
        ps.m = m
        ps.df = freq[1] - freq[0]
        ps.norm = "leahy"

        nsim = 5

        loglike = PSDLogLikelihood(ps.freq, ps.power, model, m=1)

        s_all = np.atleast_2d(np.ones(nsim) * 2.0).T

        pe = PSDParEst(ps)

        maxpow_sim = pe.simulate_highest_outlier(s_all, loglike, [2.0], max_post=False, seed=seed)

        assert maxpow_sim.shape[0] == nsim
        assert np.all(maxpow_sim > 9.00) and np.all(maxpow_sim < 31.0)

    def test_calibrate_highest_outlier_works(self):
        m = 1
        nfreq = 100
        seed = 100
        freq = np.linspace(1, 10, nfreq)
        rng = np.random.RandomState(seed)
        noise = rng.exponential(size=nfreq)
        model = models.Const1D()
        model.amplitude = 2.0
        p = model(freq)
        power = noise * p

        ps = Powerspectrum()
        ps.freq = freq
        ps.power = power
        ps.m = m
        ps.df = freq[1] - freq[0]
        ps.norm = "leahy"

        nsim = 5

        loglike = PSDLogLikelihood(ps.freq, ps.power, model, m=1)

        s_all = np.atleast_2d(np.ones(nsim) * 2.0).T

        pe = PSDParEst(ps)

        pval = pe.calibrate_highest_outlier(loglike, [2.0], sample=s_all, max_post=False, seed=seed)

        assert pval > 0.001

    @pytest.mark.skipif("not can_sample")
    def test_calibrate_highest_outlier_works_with_sampling(self):
        m = 1
        nfreq = 100
        seed = 100
        freq = np.linspace(1, 10, nfreq)
        rng = np.random.RandomState(seed)
        noise = rng.exponential(size=nfreq)
        model = models.Const1D()
        model.amplitude = 2.0
        p = model(freq)
        power = noise * p

        ps = Powerspectrum()
        ps.freq = freq
        ps.power = power
        ps.m = m
        ps.df = freq[1] - freq[0]
        ps.norm = "leahy"

        nsim = 5

        lpost = PSDPosterior(ps.freq, ps.power, model, m=1)
        p_amplitude = lambda amplitude: scipy.stats.norm(loc=1.0, scale=1.0).pdf(amplitude)

        priors = {"amplitude": p_amplitude}
        lpost.logprior = set_logprior(lpost, priors)

        pe = PSDParEst(ps)

        pval = pe.calibrate_highest_outlier(
            lpost,
            [2.0],
            sample=None,
            max_post=True,
            seed=seed,
            nsim=nsim,
            niter=10,
            nwalkers=20,
            burnin=10,
        )

        assert pval > 0.001


class TestFitErrors(object):
    """The best fit of a constant model, and its error, can be calculated by hand."""

    @classmethod
    def setup_class(cls):
        cls.x = np.arange(1, 201) * 0.1
        rng = np.random.default_rng(76)
        cls.y = 2.0 * rng.chisquare(200, 200) / 200
        cls.err = np.mean(cls.y) / np.sqrt(200 * 100)

    @pytest.mark.parametrize(
        "method,scale",
        [("BFGS", 1.0), ("L-BFGS-B", 1.0), ("Nelder-Mead", 1.0), ("BFGS", 1e-6)],
    )
    def test_errors_of_averaged_power_spectra(self, method, scale):
        """All fitting methods report the correct error, also for very small powers."""
        lpost = PSDLogLikelihood(self.x, self.y * scale, models.Const1D(2.0 * scale), m=100)
        pe = ParameterEstimation(method, max_post=False)
        res = pe.fit(lpost, [2.0 * scale])
        assert np.allclose(res.err, self.err * scale, rtol=0.01, atol=0)
        assert np.allclose(res.cov, res.err**2, atol=0)

    @pytest.mark.parametrize("method", ["BFGS", "L-BFGS-B", "Nelder-Mead"])
    @pytest.mark.parametrize("scale", [1e-6, 1e3])
    def test_best_fit_does_not_depend_on_units(self, method, scale):
        """Multiplying the powers by a constant multiplies the best-fit amplitudes, and nothing
        else. The narrow, bright peak is a difficult case for optimizers."""
        truth = np.array([500.0, 5.0, 0.5, 2.0])
        model = models.Lorentz1D(*truth[:3]) + models.Const1D(truth[3])
        power = model(self.x) * np.random.default_rng(8).chisquare(100, self.x.size) / 100
        pe = ParameterEstimation(method, max_post=False)

        res = pe.fit(PSDLogLikelihood(self.x, power, model.copy(), m=50), truth * 1.1)
        units = np.array([scale, 1, 1, scale])
        lpost = PSDLogLikelihood(self.x, power * scale, model.copy(), m=50)
        res_scaled = pe.fit(lpost, truth * 1.1 * units)

        difference = (res_scaled.p_opt / units - res.p_opt) / res.err
        assert np.all(np.abs(difference) < 0.01)
        assert np.allclose(res_scaled.err / units, res.err, rtol=0.01)

    @pytest.mark.parametrize("method", ["BFGS", "L-BFGS-B"])
    def test_best_fit_from_a_distant_start(self, method):
        """A starting frequency that is off by 1.2 line widths leads to the same best fit as the
        correct one. The likelihood has no curvature there, so its scale is not reliable."""
        x = np.arange(1, 301) * 0.05
        truth = np.array([4.0, 4.0, 4.0, 5.0, 0.5, 0.0])
        model = models.Lorentz1D(4.0, 0.0, 4.0, fixed={"x_0": True})
        model = model + models.Lorentz1D(*truth[2:5]) + models.Const1D(0.0)
        yerr = (model(x) + 2) / 6
        pe = ParameterEstimation(method, max_post=False)
        start = truth * 1.1
        start[3] = 5.6
        np.random.seed(1)  # fit() shifts the starting point randomly
        for seed in range(6):
            y = np.random.default_rng(seed).normal(model(x), yerr)
            lpost = GaussianLogLikelihood(x, y, yerr, model.copy())
            result = pe.fit(lpost, truth).result
            assert np.isclose(pe.fit(lpost, start).result, result, atol=0.1, rtol=0)

    @pytest.mark.parametrize("method", ["BFGS", "L-BFGS-B"])
    def test_best_fit_of_a_parameter_that_starts_close_to_zero(self, method):
        """An additional component whose amplitude starts close to zero reaches the best fit, even
        if the power spectrum is bright. Otherwise, likelihood ratios would miss it."""
        x = np.arange(1, 301) * 0.05
        truth = np.array([100.0, 1.5, 2.0, 0.0])
        model = models.PowerLaw1D(100.0, 1.0, 1.5, fixed={"x_0": True}) + models.Const1D(2.0)
        fixed = {"mean": True, "stddev": True}
        model = model + models.Gaussian1D(0.0, 5.0, 0.5, fixed=fixed)
        pe = ParameterEstimation(method, max_post=False)
        np.random.seed(1)  # fit() shifts the starting point randomly
        for seed in range(6):
            y = model(x) * np.random.default_rng(seed).chisquare(200, x.size) / 200
            lpost = PSDLogLikelihood(x, y, model.copy(), m=100)
            result = pe.fit(lpost, truth + [0, 0, 0, 1.0]).result
            res = pe.fit(lpost, truth + [0, 0, 0, 1e-3])
            assert np.isclose(res.result, result, atol=0.1, rtol=0)

    def test_custom_derivatives_are_in_the_original_units(self):
        """Functions of the parameters passed to ``scipy`` receive them in their own units."""
        lpost = PSDLogLikelihood(self.x, self.y * 1e-3, models.Const1D(2e-3), m=100)

        def jac(pars, neg):
            return np.atleast_1d(100 * np.sum(1 / pars[0] - lpost.y / pars[0] ** 2))

        pe = ParameterEstimation("BFGS", max_post=False)
        res = pe.fit(lpost, [2.1e-3], scipy_optimize_options={"jac": jac})
        assert np.isclose(res.p_opt[0], np.mean(lpost.y), rtol=1e-4, atol=0)

    @pytest.mark.parametrize("max_post", [True, False])
    def test_errors_include_the_prior_only_in_map_fits(self, max_post):
        """A Gaussian prior as narrow as the error from the data makes it sqrt(2) times smaller,
        but only if the prior is used in the fit."""
        priors = {"amplitude": scipy.stats.norm(np.mean(self.y), self.err).pdf}
        lpost = PSDPosterior(self.x, self.y, models.Const1D(2.0), priors=priors, m=100)
        res = ParameterEstimation("BFGS", max_post=max_post).fit(lpost, [2.0])
        expected = self.err / np.sqrt(2) if max_post else self.err
        assert np.allclose(res.err, expected, rtol=0.01)

    def test_errors_with_laplace_likelihood(self):
        """The Laplace likelihood has a kink at the best fit, so its curvature cannot be used.
        The error on the median of N points is the Laplace scale divided by sqrt(N)."""
        y = np.random.default_rng(3).laplace(5.0, 0.5, 200)
        lpost = LaplaceLogLikelihood(self.x, y, np.full(200, 0.5), models.Const1D(5.0))
        res = ParameterEstimation("Nelder-Mead", max_post=False).fit(lpost, [5.0])
        assert np.allclose(res.err, 0.5 / np.sqrt(200), rtol=0.01)

    def test_warns_when_errors_are_not_defined(self):
        """The data cannot tell apart two constants: the fit says that errors are not reliable."""
        lpost = PSDLogLikelihood(self.x, self.y, models.Const1D() + models.Const1D(), m=100)
        with pytest.warns(UserWarning, match="errors of the fit are not reliable"):
            ParameterEstimation("BFGS", max_post=False).fit(lpost, [1.0, 1.0])

    @pytest.mark.parametrize("method", ["BFGS", "L-BFGS-B"])
    def test_warns_when_errors_are_numerical_noise(self, method):
        """The amplitude of a power law and ``x_0`` cannot be measured together. The fit says so,
        even if numerical noise gives them a finite error."""
        model = models.PowerLaw1D(2.0, 1.0, 1.0)
        lpost = PSDLogLikelihood(self.x, self.y / self.x, model, m=100)
        for seed in range(5):
            np.random.seed(seed)
            with pytest.warns(UserWarning, match="errors of the fit are not reliable"):
                ParameterEstimation(method, max_post=False).fit(lpost, [2.0, 1.0, 1.0])

    @pytest.mark.parametrize("method", ["BFGS", "L-BFGS-B"])
    def test_errors_of_correlated_parameters(self, method):
        """Far from ``x_0``, the amplitude and the index of a power law are strongly correlated,
        but the error on the index is the same as with ``x_0`` inside the data, and reliable."""
        x = np.linspace(700, 1000, 200)
        y = self.y * (x / 850) ** -2
        errors = []
        for x_0 in (1.0, 850.0):
            start = [2 * (850 / x_0) ** 2, 2.0]
            model = models.PowerLaw1D(start[0], x_0, start[1], fixed={"x_0": True})
            lpost = PSDLogLikelihood(x, y, model, m=100)
            with warnings.catch_warnings():
                warnings.simplefilter("error", category=UserWarning)
                res = ParameterEstimation(method, max_post=False).fit(lpost, start)
            errors.append(res.err[1])
        assert np.isclose(errors[0], errors[1], rtol=0.1)

    @pytest.mark.parametrize("method", ["BFGS", "L-BFGS-B"])
    def test_best_fit_is_inside_the_bounds(self, method):
        """The reported parameters respect the bounds, and come with a warning on the errors if
        the best fit is at the edge."""
        model = models.Const1D(1.2, bounds={"amplitude": (0, 1.5)})
        lpost = PSDLogLikelihood(self.x, self.y, model, m=100)
        with pytest.warns(UserWarning, match="errors of the fit are not reliable"):
            res = ParameterEstimation(method, max_post=False).fit(lpost, [1.2])
        assert np.allclose(res.p_opt, 1.5)

    def test_failed_fits_are_not_returned_as_good(self):
        """A fit that never leaves the region where the model is not valid raises an error."""
        lpost = PoissonLogLikelihood(self.x, np.ones(200), models.Const1D(-5.0))
        with pytest.raises(RuntimeError, match="unsuccessful"):
            ParameterEstimation("BFGS", max_post=False).fit(lpost, [-5.0])

    def test_failed_simulations_do_not_count_in_pvalues(self):
        """Simulations whose fit failed are left out of p-values, instead of counting as zero."""
        ps = Powerspectrum()
        ps.freq, ps.power, ps.m, ps.df = self.x, self.y, 100, 0.1
        pe = PSDParEst(ps, max_post=False)
        lpost = PSDLogLikelihood(self.x, self.y, models.Const1D(2.0), m=100)
        bad_start, s_all = [-5.0], np.full((2, 1), 2.0)
        assert np.all(np.isnan(pe.simulate_lrts(s_all, lpost, bad_start, lpost, bad_start)))
        sim = pe.simulate_highest_outlier(s_all, lpost, bad_start, max_post=False)
        assert np.all(np.isnan(sim))

        assert pe._compute_pvalue(2.0, [1.0, 3.0, np.nan, np.nan]) == 0.5
        with pytest.raises(RuntimeError, match="All simulated fits failed"):
            pe._compute_pvalue(2.0, sim)

    def test_simulations_do_not_calculate_errors(self):
        """The errors of simulated spectra are never used: those fits do not calculate them (here,
        this would give a warning, because the data cannot tell apart two constants)."""
        ps = Powerspectrum()
        ps.freq, ps.power, ps.m, ps.df = self.x, self.y, 100, 0.1
        pe = PSDParEst(ps, fitmethod="L-BFGS-B", max_post=False)
        lpost = PSDLogLikelihood(self.x, self.y, models.Const1D() + models.Const1D(), m=100)
        start, s_all = [1.0, 1.0], np.ones((2, 2))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert np.all(np.isfinite(pe.simulate_lrts(s_all, lpost, start, lpost, start)))
            sim = pe.simulate_highest_outlier(s_all, lpost, start, max_post=False)
        assert np.all(np.isfinite(sim))

    def test_fit_without_errors(self):
        """Skipping the errors does not change the best fit, and the summary can be printed."""
        lpost = PSDLogLikelihood(self.x, self.y, models.Const1D(2.0), m=100)
        pe = ParameterEstimation("BFGS", max_post=False)
        np.random.seed(1)
        with_errors = pe.fit(lpost, [2.0])
        pe._compute_errors = False
        np.random.seed(1)
        res = pe.fit(lpost, [2.0])
        assert np.array_equal(res.p_opt, with_errors.p_opt)
        assert res.err is None and res.cov is None
        res.print_summary(lpost)
