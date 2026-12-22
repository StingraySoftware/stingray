import numpy as np
import pytest

from astropy.modeling import models

from stingray import Powerspectrum, Crossspectrum

from stingray.modeling import PSDLogLikelihood, PSDParEst
from stingray.modeling.scripts import fit_lorentzians
from stingray.modeling.scripts import fit_powerspectrum, fit_crossspectrum


class TestFitLorentzians(object):
    @classmethod
    def setup_class(cls):
        np.random.seed(150)
        cls.nlor = 3

        cls.x_0_0 = 0.5
        cls.x_0_1 = 2.0
        cls.x_0_2 = 7.5

        cls.amplitude_0 = 200.0
        cls.amplitude_1 = 100.0
        cls.amplitude_2 = 50.0

        cls.fwhm_0 = 0.1
        cls.fwhm_1 = 1.0
        cls.fwhm_2 = 0.5

        cls.whitenoise = 2.0

        cls.priors = {
            "x_0_0": cls.x_0_0,
            "x_0_1": cls.x_0_1,
            "x_0_2": cls.x_0_2,
            "amplitude_0": cls.amplitude_0,
            "amplitude_1": cls.amplitude_1,
            "amplitude_2": cls.amplitude_2,
            "fwhm_0": cls.fwhm_0,
            "fwhm_1": cls.fwhm_1,
            "fwhm_2": cls.fwhm_2,
            "whitenoise": cls.whitenoise,
        }

        cls.model = (
            models.Lorentz1D(cls.amplitude_0, cls.x_0_0, cls.fwhm_0)
            + models.Lorentz1D(cls.amplitude_1, cls.x_0_1, cls.fwhm_1)
            + models.Lorentz1D(cls.amplitude_2, cls.x_0_2, cls.fwhm_2)
            + models.Const1D(cls.whitenoise)
        )

        freq = np.linspace(0.01, 10.0, 1000)
        p = cls.model(freq)
        noise = np.random.exponential(size=len(freq))

        power = p * noise
        cls.ps = Powerspectrum()
        cls.ps.freq = freq
        cls.ps.power = power
        cls.ps.power_err = p
        cls.ps.df = cls.ps.freq[1] - cls.ps.freq[0]
        cls.ps.m = 1

        cls.cs = Crossspectrum()
        cls.cs.freq = freq
        # Average of 100 cross spectra
        cls.cs.power = p * np.random.default_rng(15).normal(1, 0.1, size=len(freq))
        cls.cs.power_err = p / 10
        cls.cs.df = cls.cs.freq[1] - cls.cs.freq[0]
        cls.cs.m = 100

        cls.t0 = np.asanyarray([200.0, 0.5, 0.1, 100.0, 2.0, 1.0, 50.0, 7.5, 0.5, 2.0])

        cls.parest, cls.res = fit_lorentzians(cls.ps, cls.nlor, cls.t0)

    def test_function_creates_right_number_of_lorentians(self):
        assert (len(self.parest.lpost.model.parameters) - 1) / 3 == self.nlor

    def test_correct_parameters_without_whitenoise(self):
        parest, res = fit_lorentzians(self.ps, self.nlor, self.t0[:-1], fit_whitenoise=False)

        assert len(parest.lpost.model.parameters) / 3 == self.nlor

    def test_parameters_in_right_ballpark(self):
        true_pars = [
            self.amplitude_0,
            self.x_0_0,
            self.fwhm_0,
            self.amplitude_1,
            self.x_0_1,
            self.fwhm_1,
            self.amplitude_2,
            self.x_0_2,
            self.fwhm_2,
            self.whitenoise,
        ]

        assert np.all(np.isclose(true_pars, self.res.p_opt, rtol=0.5))

    def test_fitting_with_tied_pars(self):
        double_f = lambda model: model.x_0_0 * 4
        triple_f = lambda model: model.x_0_0 * 15
        model = self.model.copy()
        model.x_0_1.tied = double_f
        model.x_0_2.tied = triple_f
        model.amplitude_0 = self.t0[0]
        # model.bounds = {}

        t0 = np.array(
            [
                self.amplitude_0,
                self.x_0_0,
                self.fwhm_0,
                self.amplitude_1,
                self.fwhm_1,
                self.amplitude_2,
                self.fwhm_2,
                self.whitenoise,
            ]
        )

        parest, res = fit_powerspectrum(self.ps, model, np.random.normal(t0, t0 / 10))

        true_pars = [
            self.amplitude_0,
            self.x_0_0,
            self.fwhm_0,
            self.amplitude_1,
            self.fwhm_1,
            self.amplitude_2,
            self.fwhm_2,
            self.whitenoise,
        ]

        assert np.all(np.isclose(true_pars, res.p_opt, rtol=0.5))

    def test_fitting_with_fixed_pars(self):
        model = self.model.copy()
        model.amplitude_0 = self.t0[0]
        model.amplitude_0.fixed = True
        # model.bounds = {}

        t0 = np.array(
            [
                self.x_0_0,
                self.fwhm_0,
                self.amplitude_1,
                self.x_0_1,
                self.fwhm_1,
                self.amplitude_2,
                self.x_0_2,
                self.fwhm_2,
                self.whitenoise,
            ]
        )

        parest, res = fit_powerspectrum(self.ps, model, np.random.normal(t0, t0 / 10))

        true_pars = [
            self.x_0_0,
            self.fwhm_0,
            self.amplitude_1,
            self.x_0_1,
            self.fwhm_1,
            self.amplitude_2,
            self.x_0_2,
            self.fwhm_2,
            self.whitenoise,
        ]

        assert np.all(np.isclose(true_pars, res.p_opt, rtol=0.5))

    def test_fit_crossspectrum(self):
        model = self.model.copy()

        t0 = model.parameters
        _, res1 = fit_crossspectrum(self.cs, model)
        _, res2 = fit_crossspectrum(self.cs, model, t0)
        _, res3 = fit_crossspectrum(self.cs, model, t0, priors=self.priors)

        assert np.all(np.isclose(t0, res1.p_opt, rtol=0.5, atol=0.5))
        assert np.all(np.isclose(t0, res2.p_opt, rtol=0.5, atol=0.5))
        assert np.all(np.isclose(t0, res3.p_opt, rtol=0.5, atol=0.5))

    def test_fit_crossspectrum_uses_the_real_part(self):
        """Lags as large as pi give a negative cross spectrum, and the imaginary part is ignored."""
        cs = Crossspectrum()
        cs.freq = np.arange(1, 101) * 0.1
        cs.power = np.random.default_rng(3).normal(-3, 0.1, size=100) + 5j
        cs.power_err = np.full(100, 0.1 + 0.2j)
        cs.m = 100
        _, res = fit_crossspectrum(cs, models.Const1D(-2.0))
        assert np.isclose(res.p_opt[0], np.mean(cs.power.real), atol=1e-3)
        assert np.isclose(res.err[0], 0.01, rtol=0.01)

    def test_fit_crossspectrum_with_few_averages(self):
        """The errors of each bin are larger where the power is larger by chance. This does not
        make the best-fit amplitude too low, even with few averages and uneven rebinning."""
        rng = np.random.default_rng(22)
        m = np.repeat([10, 20], 1000)
        power, pow1, pow2 = np.zeros(m.size, dtype=complex), np.zeros(m.size), np.zeros(m.size)
        for i in range(m.max()):
            signal, noise1, noise2 = rng.normal(size=(3, m.size, 2)) @ [1, 1j]
            chan1, chan2 = (i < m) * (signal + noise1), (i < m) * (signal + noise2)
            power += chan1 * chan2.conj() / m
            pow1 += np.abs(chan1) ** 2 / m
            pow2 += np.abs(chan2) ** 2 / m

        cs = Crossspectrum()
        cs.freq, cs.power, cs.m = np.arange(1, m.size + 1) * 0.01, power, m
        cs.power_err = np.sqrt((pow1 * pow2 + power.real**2 - power.imag**2) / 2 / m)
        _, res = fit_crossspectrum(cs, models.Const1D(1.0))
        # Expected from the true variance, (4 * 4 + 2 * 2) / 2 / m
        assert np.isclose(res.err[0], np.sqrt(10 / np.sum(m)), rtol=0.05)
        assert np.abs(res.p_opt[0] - 2) < 3 * res.err[0]

    def test_fit_powerspectrum(self):
        model = self.model.copy()

        t0 = model.parameters
        _, res1 = fit_powerspectrum(self.ps, model)
        _, res2 = fit_powerspectrum(self.ps, model, t0)
        _, res3 = fit_powerspectrum(self.ps, model, t0, priors=self.priors)

        assert np.all(np.isclose(t0, res1.p_opt, rtol=0.5, atol=0.5))
        assert np.all(np.isclose(t0, res2.p_opt, rtol=0.5, atol=0.5))
        assert np.all(np.isclose(t0, res3.p_opt, rtol=0.5, atol=0.5))


class TestStartingParameterDictionaries(object):
    @classmethod
    def setup_class(cls):
        cls.model = models.PowerLaw1D(5.0, 1.0, 1.5) + models.Const1D(2.0)
        cls.model.x_0_0.fixed = True
        cls.ps = Powerspectrum()
        cls.ps.freq = np.linspace(0.1, 10, 100)
        rng = np.random.default_rng(42)
        cls.ps.power = cls.model(cls.ps.freq) * rng.chisquare(200, 100) / 200
        cls.ps.power_err = cls.ps.power / 10
        cls.ps.df = 0.1
        cls.ps.m = 100

    @pytest.mark.parametrize("fit", [fit_powerspectrum, fit_crossspectrum])
    @pytest.mark.parametrize(
        "start", [None, {}, {"alpha_0": 1.4}, {"amplitude_1": 2.1, "amplitude_0": 4.0}]
    )
    def test_same_fit_as_with_array(self, fit, start):
        """Named, partial or absent starting parameters lead to the same best fit as an array,
        with a frozen parameter in the model."""
        _, expected = fit(self.ps, self.model.copy(), [5.0, 1.5, 2.0])
        _, res = fit(self.ps, self.model.copy(), start)
        assert np.allclose(res.p_opt, expected.p_opt, rtol=0.01)

    def test_calibration_functions_accept_dictionaries(self):
        """With the same seeds, simulations started from a dictionary and from an array agree."""
        pvals = []
        for t1, t2 in (([2.0], [2.0, 0.1]), ({"amplitude": 2.0}, {"c0": 2.0, "c1": 0.1})):
            like1 = PSDLogLikelihood(self.ps.freq, self.ps.power, models.Const1D(), m=100)
            like2 = PSDLogLikelihood(self.ps.freq, self.ps.power, models.Polynomial1D(1), m=100)
            pe = PSDParEst(self.ps, max_post=False)
            np.random.seed(1)
            pvals.append(
                (
                    pe.calibrate_lrt(like1, t1, like2, t2, nsim=5, seed=1),
                    pe.calibrate_highest_outlier(like1, t1, nsim=5, seed=1),
                )
            )
        assert pvals[0] == pvals[1]
