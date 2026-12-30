import pytest
import numpy as np
from stingray.power_colors import (
    power_color,
    hue_from_power_color,
    plot_hues,
    plot_power_colors,
    DEFAULT_COLOR_CONFIGURATION,
)

rng = np.random.RandomState(1259723)


class TestPowerColor(object):
    @classmethod
    def setup_class(cls):
        cls.freq = np.arange(0.0001, 17, 0.00001)
        cls.power = 1 / cls.freq
        cls.pc0, cls.pc0e, cls.pc1, cls.pc1e = power_color(cls.freq, cls.power)
        cls.lpc0, _, cls.lpc1, _ = power_color(cls.freq, cls.power, return_log=True)
        cls.rms, cls.rmse = 0.1, 0.01
        cls.configuration = DEFAULT_COLOR_CONFIGURATION
        cls.configuration["state_definitions"]["HSS"]["hue_limits"] = [300, 370]

    def test_power_color(self):
        # The colors calculated with these frequency edges on a 1/f spectrum should be 1
        assert np.isclose(self.pc0, 1)
        assert np.isclose(self.pc1, 1)

    def test_power_color_order_of_bands(self):
        """The bands are divided as in Heil et al. 2015, MNRAS 448, 3339, section 3.1."""
        pc0, _, pc1, _ = power_color(self.freq, np.ones_like(self.freq))
        # With constant power, the variance in a band is proportional to its width
        assert np.isclose(pc0, (2 - 1 / 4) / (1 / 32 - 1 / 256), rtol=0.001)
        assert np.isclose(pc1, (1 / 4 - 1 / 32) / (16 - 2), rtol=0.001)

    def test_return_log(self):
        # The colors calculated with these frequency edges on a 1/f spectrum should be 1
        assert np.isclose(self.lpc0, 0, atol=0.001)
        assert np.isclose(self.lpc1, 0, atol=0.001)

    def test_return_log_errors(self):
        """The errors on log10 colors are the linear errors divided by (color * ln(10))."""
        power = self.power * (1 + self.freq)
        pc0, pc0e, pc1, pc1e = power_color(self.freq, power)
        lpc0, lpc0e, lpc1, lpc1e = power_color(self.freq, power, return_log=True)
        assert np.isclose(lpc0, np.log10(pc0))
        assert np.isclose(lpc1, np.log10(pc1))
        assert np.isclose(lpc0e, pc0e / (pc0 * np.log(10)))
        assert np.isclose(lpc1e, pc1e / (pc1 * np.log(10)))

    def test_bad_edges(self):
        good = self.freq > 1 / 255  # the smallest frequency is 1/256
        with pytest.raises(ValueError, match="The minimum frequency is larger "):
            power_color(self.freq[good], self.power[good])

        good = self.freq < 15  # the smallest frequency is 1/256
        with pytest.raises(ValueError, match="The maximum frequency is lower "):
            power_color(self.freq[good], self.power[good])

        with pytest.raises(ValueError, match="freq_edges must have 5 elements"):
            power_color(self.freq, self.power, freq_edges=[1])
        with pytest.raises(ValueError, match="freq_edges must have 5 elements"):
            power_color(self.freq, self.power, freq_edges=[1, 2, 3, 4, 5, 6])

    def test_bad_excluded_interval(self):
        for fte in ([1, 1.1, 3.0], [4], [[1, 1.1, 3.0]], 0, [[[1, 3]]]):
            with pytest.raises(ValueError, match="freqs_to_exclude must be of "):
                power_color(self.freq, self.power, freqs_to_exclude=fte)

    def test_excluded_frequencies(self):
        pc0, _, pc1, _ = power_color(self.freq, self.power, freqs_to_exclude=[1, 1.1])
        # The colors calculated with these frequency edges on a 1/f spectrum should be 1
        # The excluded frequency interval is small enough that the approximation should work
        assert np.isclose(pc0, 1, atol=0.001)
        assert np.isclose(pc1, 1, atol=0.001)

    def test_with_power_err(self):
        pc0, pc0_err, pc1, pc1_err = power_color(
            self.freq,
            self.power,
            power_err=self.power / 2,
        )
        pc0e, pc0e_err, pc1e, pc1e_err = power_color(
            self.freq,
            self.power,
            power_err=self.power,
        )
        assert np.isclose(pc0, 1, atol=0.001)
        assert np.isclose(pc1, 1, atol=0.001)
        assert np.isclose(pc0e, 1, atol=0.001)
        assert np.isclose(pc1e, 1, atol=0.001)
        assert np.isclose(pc0e_err / pc0_err, 2, atol=0.001)
        assert np.isclose(pc1e_err / pc1_err, 2, atol=0.001)

    def test_hue(self):
        center = (4.51920, 0.453724)
        log_center = np.log10(np.asanyarray(center))
        for angle in np.radians(np.arange(0, 380, 20)):
            factor = rng.uniform(0.1, 10)
            x = factor * np.cos(3 / 4 * np.pi - angle) + log_center[0]
            y = factor * np.sin(3 / 4 * np.pi - angle) + log_center[1]
            hue = hue_from_power_color(10**x, 10**y, center)
            # Compare the angles in a safe way
            c2 = (np.sin(hue) - np.sin(angle)) ** 2 + (np.cos(hue) - np.cos(angle)) ** 2
            angle_diff = np.arccos((2.0 - c2) / 2.0)
            assert np.isclose(angle_diff, 0, atol=0.001)

    @pytest.mark.parametrize("plot_spans", [True, False])
    def test_plot_color(self, plot_spans):
        plot_power_colors(
            self.pc0,
            self.pc0e,
            self.pc1,
            self.pc1e,
            plot_spans=plot_spans,
            configuration=self.configuration,
        )

    @pytest.mark.parametrize("plot_spans", [True, False])
    @pytest.mark.parametrize("polar", [True, False])
    def test_hues(self, plot_spans, polar):
        plot_hues(
            self.rms,
            self.rmse,
            self.pc0,
            self.pc1,
            plot_spans=plot_spans,
            configuration=self.configuration,
            polar=polar,
        )


@pytest.mark.parametrize("hue, direction", [(45, 1), (225, -1)])
def test_hue_line_data_vertical(hue, direction):
    # With the default ref_angle, hues of 45 and 225 deg give vertical lines
    from stingray.power_colors import _hue_line_data

    center = [1.0, 2.0]
    x, y = _hue_line_data(center, np.radians(hue))
    assert np.allclose(x, center[0])
    assert np.isclose(y[0], center[1])
    assert np.isclose(y[-1], center[1] + 4 * direction)


def test_trace_states_labels_follow_ref_angle():
    import matplotlib.pyplot as plt
    from stingray.power_colors import _trace_states

    configuration = DEFAULT_COLOR_CONFIGURATION.copy()
    configuration["ref_angle"] = 0.0
    fig, ax = plt.subplots()
    _trace_states(ax, configuration=configuration)
    center = [np.log10(c) for c in configuration["center"]]
    for txt in ax.texts:
        hue0, hue1 = configuration["state_definitions"][txt.get_text()]["hue_limits"]
        angle = -np.radians((hue0 + hue1) / 2)
        x, y = txt.get_position()
        assert np.isclose(x, center[0] + 1.4 * np.cos(angle))
        assert np.isclose(y, center[1] + 1.4 * np.sin(angle))
    plt.close(fig)


def test_power_color_exclude_does_not_mutate_input():
    """Check that power_color does not mutate the input power array when excluding frequencies."""
    from stingray.power_colors import power_color

    frequency = np.linspace(0.004, 16.0, 200)
    power = frequency.copy()
    power_orig = power.copy()

    power_color(frequency, power, freqs_to_exclude=[1.0, 2.0])

    assert np.array_equal(power, power_orig)


@pytest.mark.parametrize("exclude_range", [[10.0, 20.0], [0.0, 0.02], [20.0, 25.0]])
def test_power_color_exclude_at_frequency_boundaries(exclude_range):
    """Check that freqs_to_exclude reaching or exceeding frequency bounds does not raise IndexError."""
    from stingray.power_colors import power_color

    frequency = np.linspace(0.004, 16.0, 200)
    power = np.ones_like(frequency)

    pc0, pc0_err, pc1, pc1_err = power_color(frequency, power, freqs_to_exclude=exclude_range)

    assert np.all(np.isfinite([pc0, pc0_err, pc1, pc1_err]))
