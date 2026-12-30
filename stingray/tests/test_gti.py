import numpy as np
import pytest
import os

from stingray.gti import cross_gtis, append_gtis, load_gtis, get_btis, join_gtis
from stingray.gti import check_separate, create_gti_mask, check_gtis, merge_gtis
from stingray.gti import create_gti_from_condition, gti_border_bins
from stingray.gti import (
    bin_intervals_from_gtis,
    calculate_segment_bin_start,
    time_intervals_from_gtis,
)
from stingray.gti import create_gti_mask_complete, join_equal_gti_boundaries
from stingray.gti import split_gtis_at_indices, split_gtis_by_exposure
from stingray.gti import generate_indices_of_segment_boundaries_binned
from stingray import StingrayError
from stingray import EventList, Lightcurve, StingrayTimeseries
from stingray.deadtime.fad import FAD
from stingray.lombscargle import LombScarglePowerspectrum
from stingray.varenergyspectrum import CovarianceSpectrum, LagSpectrum

curdir = os.path.abspath(os.path.dirname(__file__))
datadir = os.path.join(curdir, "data")


class TestGTI(object):
    """Real unit tests."""

    def test_crossgti1(self):
        """Test the basic working of the intersection of GTIs."""
        gti1 = np.array([[1, 4]])
        gti2 = np.array([[2, 5]])
        newgti = cross_gtis([gti1, gti2])

        assert np.allclose(newgti, [[2, 4]]), "GTIs do not coincide!"

    def test_crossgti2(self):
        """A more complicated example of intersection of GTIs."""
        gti1 = np.array([[1, 2], [4, 5], [7, 10], [11, 11.2], [12.2, 13.2]])
        gti2 = np.array([[2, 5], [6, 9], [11.4, 14]])
        newgti = cross_gtis([gti1, gti2])

        assert np.allclose(newgti, [[4.0, 5.0], [7.0, 9.0], [12.2, 13.2]]), "GTIs do not coincide!"

    def test_crossgti3(self):
        """A more complicated example of intersection of GTIs."""
        gti1 = np.array([[1, 2], [4, 5], [7, 10]])
        newgti = cross_gtis([gti1])

        assert np.allclose(newgti, gti1), "GTIs do not coincide!"

    def test_crossgti4(self):
        """A more complicated example of intersection of GTIs."""
        gti1 = np.array([[2, 3]])
        gti2 = np.array([[3, 4]])
        newgti = cross_gtis([gti1, gti2])
        gti3 = np.array([[3, 5]])
        assert len(newgti) == 0

        newgti = cross_gtis([gti1, gti2, gti3])
        assert len(newgti) == 0

    def test_crossgti5(self):
        """A more complicated example of intersection of GTIs."""
        gti1 = np.array([[1, 2], [4, 5], [7, 10], [11, 11.2], [12.2, 13.2]])
        gti2 = np.array([[0.5, 14]])
        newgti0 = cross_gtis([gti1, gti2])
        newgti1 = cross_gtis([gti2, gti1])

        assert np.allclose(gti1, np.array([[1, 2], [4, 5], [7, 10], [11, 11.2], [12.2, 13.2]]))
        assert np.allclose(gti2, np.array([[0.5, 14]]))
        for newgti in [newgti0, newgti1]:
            assert np.allclose(newgti, gti1)

    def test_crossgti6(self):
        """A more complicated example of intersection of GTIs."""
        gti1 = np.array([[1.5, 12.5]])
        gti2 = np.array([[1, 2], [4, 5], [7, 10], [11, 11.2], [12.2, 13.2]])
        newgti0 = cross_gtis([gti1, gti2])
        newgti1 = cross_gtis([gti2, gti1])

        for newgti in [newgti0, newgti1]:
            assert np.allclose(
                newgti, np.array([[1.5, 2], [4, 5], [7, 10], [11, 11.2], [12.2, 12.5]])
            )

    def test_crossgti7(self):
        """A more complicated example of intersection of GTIs."""
        gti1 = np.array([[1, 2], [4, 5], [7, 10], [11, 11.2], [12.2, 13.2]])
        gti2 = np.array([[0.5, 3], [4.5, 4.7], [10, 14]])
        newgti0 = cross_gtis([gti1, gti2])
        newgti1 = cross_gtis([gti2, gti1])

        assert np.allclose(gti1, np.array([[1, 2], [4, 5], [7, 10], [11, 11.2], [12.2, 13.2]]))
        assert np.allclose(gti2, np.array([[0.5, 3], [4.5, 4.7], [10, 14]]))
        for newgti in [newgti0, newgti1]:
            assert np.allclose(newgti, np.array([[1, 2], [4.5, 4.7], [11, 11.2], [12.2, 13.2]]))

    def test_bti(self):
        """Test the inversion of GTIs."""
        gti = np.array([[1, 2], [4, 5], [7, 10], [11, 11.2], [12.2, 13.2]])
        bti = get_btis(gti)

        assert np.allclose(bti, [[2, 4], [5, 7], [10, 11], [11.2, 12.2]]), (
            "BTI is wrong!, %s" % repr(bti)
        )

    def test_bti_start_and_stop(self):
        """Test the inversion of GTIs."""
        gti = np.array([[1, 2], [4, 5], [7, 10], [11, 11.2], [12.2, 13.2]])
        bti = get_btis(gti, start_time=0, stop_time=14)

        assert np.all(bti == [[0, 1], [2, 4], [5, 7], [10, 11], [11.2, 12.2], [13.2, 14]])

    def test_bti_list_input(self):
        """GTIs given as a plain list of lists are accepted."""
        bti = get_btis([[1, 2], [4, 5], [7, 10]], start_time=0, stop_time=12)
        assert np.allclose(bti, [[0, 1], [2, 4], [5, 7], [10, 12]])

    def test_star_import(self):
        """Every name in ``stingray.gti.__all__`` exists, so ``import *`` works."""
        import stingray.gti

        for name in stingray.gti.__all__:
            assert hasattr(stingray.gti, name), name

    def test_bti_empty_valid(self):
        gti = np.array([])

        bti = get_btis(gti, start_time=0, stop_time=1)
        assert np.allclose(bti, np.asanyarray([[0, 1]]))

    def test_bti_fail(self):
        gti = np.array([])

        with pytest.raises(ValueError) as excinfo:
            _ = get_btis(gti)
        assert "Empty GTI" in str(excinfo.value)

    @pytest.mark.parametrize(
        "gti1,gti2,expected",
        [
            ([[10, 20]], [[0, 10], [20, 30]], []),
            ([[0, 10], [20, 30]], [[10, 20], [30, 40]], []),
            ([[10, 19]], [[0, 10], [20, 30]], []),
            ([[10, 20], [22, 25]], [[0, 10], [20, 30]], [[22, 25]]),
        ],
    )
    def test_crossgti_touching_intervals(self, gti1, gti2, expected):
        """Intervals that only touch have no time in common, whatever the order of the lists."""
        for gtis in ([gti1, gti2], [gti2, gti1]):
            assert np.array_equal(
                np.reshape(cross_gtis(gtis), (-1, 2)), np.reshape(expected, (-1, 2))
            )

    def test_gti_mask(self):
        arr = np.array([0, 1, 2, 3, 4, 5, 6])
        gti = np.array([[0, 2.1], [3.9, 5]])
        mask, new_gtis = create_gti_mask(arr, gti, return_new_gtis=True)
        # NOTE: the time bin has to be fully inside the GTI. That is why the
        # bin at times 0, 2, 4 and 5 are not in.
        assert np.allclose(mask, np.array([0, 1, 0, 0, 0, 0, 0], dtype=bool))

    def test_gti_mask_minlen(self):
        arr = np.array([0, 1, 2, 3, 4, 5, 6])
        gti = np.array([[0, 2.1], [3.9, 5]])
        mask, new_gtis = create_gti_mask(arr, gti, return_new_gtis=True, min_length=2)
        # NOTE: the time bin has to be fully inside the GTI. That is why the
        # bin at times 0, 2, 4 and 5 are not in.
        assert np.allclose(mask, np.array([0, 1, 0, 0, 0, 0, 0], dtype=bool))
        assert np.allclose(new_gtis, np.array([[0, 2.1]]))

    def test_gti_mask_none_longer_than_minlen(self):
        arr = np.array([0, 1, 2, 3, 4, 5, 6])
        gti = np.array([[0, 2.1], [3.9, 5]])
        with pytest.warns(UserWarning) as record:
            mask = create_gti_mask(arr, gti, min_length=10)
        assert np.any(["No GTIs longer than" in r.message.args[0] for r in record])
        assert np.all(~mask)

    def test_gti_mask_fails_empty_time(self):
        arr = np.array([])
        gti = np.array([[0, 2.1], [3.9, 5]])
        with pytest.raises(ValueError) as excinfo:
            create_gti_mask(arr, gti, return_new_gtis=True)
        assert "empty time array" in str(excinfo.value)

    def test_gti_mask_fails_empty_gti(self):
        arr = np.array([0, 1, 2, 3, 4, 5, 6])
        gti = np.array([])
        with pytest.raises(ValueError) as excinfo:
            create_gti_mask(arr, gti, return_new_gtis=True)
        assert "empty GTI array" in str(excinfo.value)

    def test_gti_mask_complete(self):
        arr = np.array([0, 1, 2, 3, 4, 5, 6])
        gti = np.array([[0, 2.1], [3.9, 5]])
        mask, new_gtis = create_gti_mask_complete(arr, gti, return_new_gtis=True)
        # NOTE: the time bin has to be fully inside the GTI. That is why the
        # bin at times 0, 2, 4 and 5 are not in.
        assert np.allclose(mask, np.array([0, 1, 0, 0, 0, 0, 0], dtype=bool))

    def test_gti_mask_compare(self):
        arr = np.array([0.5, 1.5, 2.5, 3.5])
        gti = np.array([[0, 4]])
        mask_c, new_gtis_c = create_gti_mask_complete(
            arr, gti, return_new_gtis=True, safe_interval=1
        )
        mask, new_gtis = create_gti_mask(arr, gti, return_new_gtis=True, safe_interval=1)
        assert np.allclose(mask, mask_c)
        assert np.allclose(new_gtis, new_gtis_c)

    def test_gti_mask_compare2(self):
        arr = np.array([0.5, 1.5, 2.5, 3.5])
        gti = np.array([[0, 4]])
        mask_c, new_gtis_c = create_gti_mask_complete(
            arr, gti, return_new_gtis=True, safe_interval=[1, 1]
        )
        mask, new_gtis = create_gti_mask(arr, gti, return_new_gtis=True, safe_interval=[1, 1])
        assert np.allclose(mask, mask_c)
        assert np.allclose(new_gtis, new_gtis_c)

    def test_gti_from_condition1(self):
        t = np.array([0, 1, 2, 3, 4, 5, 6])
        condition = np.array([1, 1, 0, 0, 1, 0, 0], dtype=bool)
        gti = create_gti_from_condition(t, condition)
        assert np.allclose(gti, np.array([[-0.5, 1.5], [3.5, 4.5]]))

    def test_gti_from_condition2(self):
        t = np.array([0, 1, 2, 3, 4, 5, 6])
        condition = np.array([1, 1, 1, 1, 0, 1, 0], dtype=bool)
        gti = create_gti_from_condition(t, condition, safe_interval=1)
        assert np.allclose(gti, np.array([[0.5, 2.5]]))

    def test_gti_from_condition_dt(self):
        # dt is the bin width, as a float or one value per bin
        t = np.array([0, 1, 2, 3, 4, 5, 6])
        condition = np.array([1, 1, 0, 0, 1, 0, 0], dtype=bool)
        gti = create_gti_from_condition(t, condition, dt=1)
        assert np.allclose(gti, np.array([[-0.5, 1.5], [3.5, 4.5]]))

        t = np.array([0, 1, 2, 4, 6])
        condition = np.array([1, 1, 0, 1, 0], dtype=bool)
        gti = create_gti_from_condition(t, condition, dt=np.array([1, 1, 1, 2, 2]))
        assert np.allclose(gti, np.array([[-0.5, 1.5], [3, 5]]))

    def test_gti_from_condition_fail(self):
        t = np.array([0, 1, 2, 3])
        condition = np.array([1, 1, 1], dtype=bool)
        with pytest.raises(StingrayError) as excinfo:
            _ = create_gti_from_condition(t, condition, safe_interval=1)
        assert "The length of the" in str(excinfo.value)

    def test_load_gtis(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "monol_testA.evt")
        load_gtis(fname, gtistring="GTI")

    def test_check_separate_overlapping_case(self):
        """Test if intersection between two GTIs can be detected."""
        gti1 = np.array([[1, 2], [4, 5], [7, 10], [11, 11.2], [12.2, 13.2]])
        gti2 = np.array([[2, 5], [6, 9], [11.4, 14]])
        assert check_separate(gti1, gti2) == False

    def test_check_separate_nonoverlapping_case(self):
        """Test if two non-overlapping GTIs can be detected."""
        gti1 = np.array([[1, 2], [4, 5]])
        gti2 = np.array([[6, 7], [8, 9]])
        assert check_separate(gti1, gti2) == True

    def test_check_separate_empty_case(self):
        """Test if intersection between two GTIs can be detected."""
        gti1 = np.array([[1, 2], [4, 5], [7, 10], [11, 11.2], [12.2, 13.2]])
        gti2 = np.array([])
        assert check_separate(gti1, gti2) == True

    @pytest.mark.parametrize("end, separate", [(6, True), (6.1, False)])
    def test_check_separate_touching_on_both_sides(self, end, separate):
        """A GTI that fills exactly the gap between two others does not overlap with them, but it
        does if it is only slightly longer than the gap."""
        gti1 = [[0, 3], [6, 9]]
        gti2 = [[3, end]]
        assert check_separate(gti1, gti2) == separate
        assert check_separate(gti2, gti1) == separate

    def test_append_gtis_touching_on_both_sides(self):
        """A GTI that fills exactly the gap between two others is joined to them."""
        assert np.array_equal(append_gtis([[0, 3], [6, 9]], [[3, 6]]), [[0, 9]])

    def test_append_gtis(self):
        """Test if two non-overlapping GTIs can be appended."""
        gti1 = np.array([[1, 2], [4, 5]])
        gti2 = np.array([[6, 7], [8, 9]])
        assert np.allclose(append_gtis(gti1, gti2), [[1, 2], [4, 5], [6, 7], [8, 9]])

    def test_append_overlapping_gtis(self):
        """Test if exception is raised in event of overlapping gtis."""
        gti1 = np.array([[1, 2], [4, 5]])
        gti2 = np.array([[3, 4.5], [8, 9]])

        with pytest.raises(ValueError):
            append_gtis(gti1, gti2)

    def test_join_gtis_nonoverlapping(self):
        gti0 = [[0, 1], [2, 3]]
        gti1 = [[10, 11], [12, 13]]
        assert np.all(join_gtis(gti0, gti1) == np.array([[0, 1], [2, 3], [10, 11], [12, 13]]))

    def test_join_gtis_overlapping(self):
        gti0 = [[0, 1], [2, 3], [4, 8]]
        gti1 = [[7, 8], [10, 11], [12, 13]]
        assert np.all(
            join_gtis(gti0, gti1) == np.array([[0, 1], [2, 3], [4, 8], [10, 11], [12, 13]])
        )

    def test_join_gtis_in_middle(self):
        gti0 = [[0, 1], [2, 3], [4, 8]]
        gti1 = [[1, 2], [3, 4]]
        assert np.all(join_gtis(gti0, gti1) == np.array([[0, 8]]))

    def test_time_intervals_from_gtis(self):
        """Test the division of start and end times to calculate spectra."""
        start_times, stop_times = time_intervals_from_gtis(
            [[0, 400], [1022, 1200], [1210, 1220]], 128
        )
        assert np.allclose(start_times, np.array([0, 128, 256, 1022]))
        assert np.allclose(stop_times, np.array([0, 128, 256, 1022]) + 128)

    def test_time_intervals_from_gtis_frac(self):
        """Test the division of start and end times to calculate spectra."""
        start_times, stop_times = time_intervals_from_gtis(
            [[0, 400], [1022, 1200], [1210, 1220]], 128, fraction_step=0.5
        )
        assert np.allclose(start_times, np.array([0, 64, 128, 192, 256, 1022]))
        assert np.allclose(stop_times, start_times + 128)

    def test_bin_intervals_from_gtis(self):
        """Test the division of start and end times to calculate spectra."""
        times = np.arange(0.5, 13.5)
        start_bins, stop_bins = bin_intervals_from_gtis([[0, 5], [6, 8]], 2, times)

        assert np.allclose(start_bins, np.array([0, 2, 6]))
        assert np.allclose(stop_bins, np.array([2, 4, 8]))

    def test_bin_intervals_from_gtis_2(self):
        dt = 0.1
        tstart = 0
        tstop = 100
        times = np.arange(tstart, tstop, dt)
        gti = np.array([[tstart - dt / 2, tstop - dt / 2]])
        # Simulate something *clearly* non-constant
        counts = np.random.poisson(10000 + 2000 * np.sin(2 * np.pi * times))
        # TODO: `counts` isn't actually used here.
        start_bins, stop_bins = bin_intervals_from_gtis(gti, 20, times)
        assert np.allclose(start_bins, [0, 200, 400, 600, 800])

    def test_bin_intervals_from_gtis_frac(self):
        """Test the division of start and end times to calculate spectra."""
        times = np.arange(0.5, 13.5)
        start_bins, stop_bins = bin_intervals_from_gtis(
            [[0, 5], [6, 8]], 2, times, fraction_step=0.5
        )

        assert np.allclose(start_bins, np.array([0, 1, 2, 3, 6]))
        assert np.allclose(stop_bins, np.array([2, 3, 4, 5, 8]))

    def test_gti_after_the_last_time_stamp(self):
        """A GTI that starts after the last time stamp gives a warning and no bins."""
        times = np.arange(0.5, 10)
        gtis = [[0, 4], [6, 10], [12, 16]]

        with pytest.warns(UserWarning, match="1 of 3 GTIs start after the last time stamp"):
            start_bins, stop_bins = gti_border_bins(gtis, times)
        assert np.array_equal(stop_bins - start_bins, [4, 4, 0])

        with pytest.warns(UserWarning, match="1 of 3 GTIs start after the last time stamp"):
            start_bins, stop_bins = bin_intervals_from_gtis(gtis, 2, times)
        assert np.array_equal(start_bins, [0, 2, 6, 8])
        assert np.array_equal(stop_bins, [2, 4, 8, 10])

    @pytest.mark.parametrize("fraction_step", [0.5, 0.25, 0.1])
    def test_calculate_segment_bin_start_overlap(self, fraction_step):
        """Ensure overlapping segments never extend beyond stopbin."""
        st = calculate_segment_bin_start(0, 100, 30, fraction_step=fraction_step)
        assert st.size > 0
        assert np.all(st + 30 <= 100)
        assert st[-1] + int(30 * fraction_step) + 30 > 100

    def test_calculate_segment_bin_start_no_segment_fits(self):
        """Ensure an empty integer array is returned when no segment fits."""
        short = calculate_segment_bin_start(0, 20, 30, fraction_step=0.5)
        empty = calculate_segment_bin_start(10, 10, 5, fraction_step=0.5)
        assert short.size == 0
        assert empty.size == 0
        assert np.issubdtype(short.dtype, np.integer)
        assert np.issubdtype(empty.dtype, np.integer)

    def test_bin_intervals_from_gtis_overlap_within_gtis(self):
        """Ensure overlapping bin intervals stay inside each GTI boundary."""
        times = np.arange(0.5, 200)
        gti = [[0, 100], [120, 195]]
        start_bins, stop_bins = bin_intervals_from_gtis(gti, 30, times, fraction_step=0.25)
        assert start_bins.size > 0
        assert np.all(stop_bins <= times.size)
        first_gti_stops = stop_bins[start_bins < 100]
        second_gti_stops = stop_bins[start_bins >= 120]
        assert first_gti_stops.size > 0
        assert second_gti_stops.size > 0
        assert np.all(first_gti_stops <= 100)
        assert np.all(second_gti_stops <= 195)

    def test_gti_border_bins(self):
        times = np.arange(0.5, 2.5)

        start_bins, stop_bins = gti_border_bins([[0, 2]], times)
        assert start_bins == [0]
        assert stop_bins == [2]

    def test_gti_border_bins_many_bins(self):
        times = np.arange(0, 2, 0.0001) + 0.00005

        start_bins, stop_bins = gti_border_bins([[0, 2]], times)
        assert start_bins == [0]
        assert stop_bins == [len(times)]

    def test_decide_spectrum_lc_intervals_invalid(self):
        with pytest.raises(ValueError):
            a, b = bin_intervals_from_gtis([[0, 400]], 128, [500, 501])
        with pytest.raises(ValueError):
            a, b = bin_intervals_from_gtis([[1000, 1400]], 128, [500, 501])

    def test_check_gtis_shape(self):
        with pytest.raises(TypeError):
            check_gtis([0, 1])

        with pytest.raises(TypeError):
            check_gtis([[0, 1], [0]])

        with pytest.raises(TypeError):
            check_gtis([[0, 1], [[0], [3]]])

        with pytest.raises(TypeError):
            check_gtis([[0, 1, 4], [0, 3, 4]])

    def test_check_gtis_values(self):
        with pytest.raises(ValueError):
            check_gtis([[0, 2], [1, 3]])

        with pytest.raises(ValueError):
            check_gtis([[1, 0]])

    def test_check_gti_fails_empty(self):
        with pytest.raises(ValueError) as excinfo:
            check_gtis([])
        assert "Empty" in str(excinfo.value)

    def test_join_boundaries(self):
        gti = np.array(
            [
                [1.16703354e08, 1.16703386e08],
                [1.16703386e08, 1.16703418e08],
                [1.16703418e08, 1.16703450e08],
                [1.16703450e08, 1.16703482e08],
                [1.16703482e08, 1.16703514e08],
            ]
        )
        newg = join_equal_gti_boundaries(gti)
        assert np.allclose(newg, np.array([[1.16703354e08, 1.16703514e08]]))

    def test_split_gtis_by_exposure_min_gti_sep(self):
        gtis = [[0, 30], [86450, 86460]]
        new_gtis = split_gtis_by_exposure(gtis, 400, new_interval_if_gti_sep=86400)
        assert np.allclose(new_gtis[0], [[0, 30]])
        assert np.allclose(new_gtis[1], [[86450, 86460]])

    def test_split_gtis_by_exposure_no_min_gti_sep(self):
        gtis = [[0, 30], [86440, 86470], [86490, 86520], [86530, 86560]]
        new_gtis = split_gtis_by_exposure(gtis, 60, new_interval_if_gti_sep=None)
        assert np.allclose(new_gtis[0], [[0, 30], [86440, 86470]])
        assert np.allclose(new_gtis[1], [[86490, 86520], [86530, 86560]])

    def test_split_gtis_by_exposure_min_gti_sep_no_large_gap(self):
        # No gap is larger than new_interval_if_gti_sep: same as not passing it
        gtis = [[0, 100], [110, 200], [210, 300]]
        new_gtis = split_gtis_by_exposure(gtis, 100, new_interval_if_gti_sep=1000)
        expected = split_gtis_by_exposure(gtis, 100)
        assert len(new_gtis) == len(expected) == 3
        for g, e in zip(new_gtis, expected):
            assert np.allclose(g, e)

    def test_split_gtis_by_exposure_small_exp(self):
        gtis = [[0, 30], [86440, 86470], [86490, 86495], [86500, 86505]]
        new_gtis = split_gtis_by_exposure(gtis, 15, new_interval_if_gti_sep=None)
        assert np.allclose(
            new_gtis[:4],
            [
                [[0, 15]],
                [[15, 30]],
                [[86440, 86455]],
                [[86455, 86470]],
            ],
        )
        assert np.allclose(new_gtis[4], [[86490, 86495], [86500, 86505]])

    @pytest.mark.parametrize("index_list", [[], [0], 0])
    def test_split_gtis_at_indices_no_split(self, index_list):
        gtis = [[0, 30], [50, 60], [80, 90]]
        new_gtis = split_gtis_at_indices(gtis, index_list)
        assert len(new_gtis) == 1
        assert np.allclose(new_gtis[0], gtis)

    def test_split_gtis_at_indices(self):
        gtis = [[0, 30], [50, 60], [80, 90]]
        new_gtis = split_gtis_at_indices(gtis, 1)
        assert np.allclose(new_gtis[0], [[0, 30]])
        assert np.allclose(new_gtis[1], [[50, 60], [80, 90]])


_ALL_METHODS = ["intersection", "union", "infer", "append"]


class TestMergeGTIs(object):
    @classmethod
    def setup_class(cls):
        cls.gti1 = np.array([[1, 2], [3, 4], [5, 6]])
        cls.gti2 = np.array([[1, 2]])
        cls.gti3 = np.array([[2, 3]])
        cls.gti4 = np.array([[4, 5]])

    @pytest.mark.parametrize("method", _ALL_METHODS)
    def test_merge_gti_empty(self, method):
        assert merge_gtis([], method) is None
        assert merge_gtis([None], method) is None
        assert merge_gtis([None, []], method) is None
        assert merge_gtis([[]], method) is None

    @pytest.mark.parametrize("method", _ALL_METHODS)
    def test_merge_gti_single(self, method):
        # all methods but `none` should just return the unaltered GTI
        assert np.array_equal(merge_gtis([self.gti1], method), self.gti1)

    def test_merge_gti_none(self):
        assert np.array_equal(merge_gtis([self.gti1], "none"), [[1, 6]])
        assert np.array_equal(merge_gtis([self.gti1, self.gti2], "none"), [[1, 6]])

    def test_merge_gti_intersection(self):
        gti = merge_gtis([self.gti1, self.gti2], "intersection")
        assert np.array_equal(gti, [[1, 2]])
        assert merge_gtis([self.gti1, self.gti2, self.gti3], "intersection") is None
        assert merge_gtis([self.gti2, self.gti3], "intersection") is None

    def test_merge_gti_union(self):
        assert np.array_equal(merge_gtis([self.gti1, self.gti2], "union"), self.gti1)
        assert np.array_equal(merge_gtis([self.gti1, self.gti3], "union"), [[1, 4], [5, 6]])

    def test_merge_gti_append(self):
        assert np.array_equal(merge_gtis([self.gti2, self.gti4], "append"), [[1, 2], [4, 5]])
        assert np.array_equal(merge_gtis([self.gti2, self.gti3], "append"), [[1, 3]])
        assert np.array_equal(merge_gtis([self.gti1, self.gti3], "append"), [[1, 4], [5, 6]])
        with pytest.raises(ValueError, match="In order to append, GTIs must be mutually"):
            merge_gtis([self.gti1, self.gti2], "append")

    def test_merge_gti_infer(self):
        gti = merge_gtis([self.gti1, self.gti2], "infer")
        assert np.array_equal(gti, [[1, 2]])

        gti = merge_gtis([self.gti2, self.gti4], "infer")
        assert np.array_equal(gti, [[1, 2], [4, 5]])


@pytest.mark.parametrize(
    ("time", "gtis", "safe_interval", "min_length"),
    [
        pytest.param(
            np.array([0.5, 6.5]),
            np.array([[1.0, 2.0], [3.0, 4.0], [6.0, 8.0]]),
            None,
            0,
            id="empty_gtis_before_valid",
        ),
        pytest.param(
            np.array([0.5, 1.5, 2.5, 3.5, 4.5]),
            np.array([[0.0, 5.0], [10.0, 13.0]]),
            1.0,
            2.5,
            id="safe_interval_and_min_length_with_trailing_gti",
        ),
        pytest.param(
            np.array([0.5, 1.5, 2.5]),
            np.array([[0.0, 3.0]]),
            1.0,
            2.0,
            id="no_gti_survives",
        ),
    ],
)
def test_create_gti_mask_matches_complete(time, gtis, safe_interval, min_length):
    """Check that create_gti_mask matches create_gti_mask_complete across GTI edge cases."""
    from contextlib import nullcontext

    ctx = (
        pytest.warns(UserWarning, match="No GTIs longer than")
        if min_length == 2.0
        else nullcontext()
    )
    with ctx:
        mask, new_gtis = create_gti_mask(
            time,
            gtis,
            safe_interval=safe_interval,
            min_length=min_length,
            return_new_gtis=True,
            dt=1.0,
        )
    exp_mask, exp_gtis = create_gti_mask_complete(
        time,
        gtis,
        safe_interval=safe_interval,
        min_length=min_length,
        return_new_gtis=True,
        dt=1.0,
    )
    assert np.array_equal(mask, exp_mask)
    assert np.allclose(new_gtis, exp_gtis)


@pytest.mark.parametrize("dt", [0.5, np.full(6, 0.5)])
def test_create_gti_mask_min_length_with_dt(dt):
    """Check that create_gti_mask handles min_length > 0 with scalar and array dt."""
    time = np.arange(0.25, 3.25, 0.5)
    gtis = np.array([[0.0, 1.0], [1.5, 4.0]])

    mask, new_gtis = create_gti_mask(time, gtis, min_length=2.0, return_new_gtis=True, dt=dt)
    assert np.array_equal(mask, np.array([False, False, False, True, True, True]))
    assert np.allclose(new_gtis, np.array([[1.5, 4.0]]))


def test_create_gti_mask_complete_default_dt():
    """Check that create_gti_mask_complete uses full median bin spacing when dt is None."""
    time = np.array([0.5, 1.5, 2.5, 3.5])
    gtis = np.array([[0.0, 2.8]])

    mask_complete = create_gti_mask_complete(time, gtis)
    mask_fast = create_gti_mask(time, gtis)
    assert np.array_equal(mask_complete, np.array([True, True, False, False]))
    assert np.array_equal(mask_complete, mask_fast)


@pytest.mark.parametrize(
    "gti, good", [([0, 7], [0, 1, 2]), ([1, 12], [1, 2, 3]), ([1, 11], [1, 2])]
)
def test_gti_limits_with_array_dt(gti, good):
    """Bins of different widths are good only if completely inside the GTI."""
    edges = np.array([0, 1, 4, 7, 12, 13, 16.0])
    time, dt = (edges[1:] + edges[:-1]) / 2, np.diff(edges)
    gtis = np.array([gti], dtype=float)
    assert np.array_equal(np.flatnonzero(create_gti_mask(time, gtis, dt=dt)), good)
    assert np.array_equal(np.flatnonzero(create_gti_mask_complete(time, gtis, dt=dt)), good)
    start, stop = gti_border_bins(gtis, time, dt=dt)
    assert np.array_equal(np.arange(start[0], stop[0]), good)


def test_binned_segments_end_at_last_bin():
    """Segments end at the edge of their last bin, also before a gap and at the end of the data."""
    time = np.array([0.5, 1.5, 2.5, 3.5, 10.5, 11.5])
    segments = generate_indices_of_segment_boundaries_binned(time, [[0, 4], [10, 12]], 2, dt=1)
    assert np.allclose([s[:2] for s in segments], [[0, 2], [2, 4], [10, 12]])


class TestGTIsWithoutData(object):
    """GTIs that do not match the data, which go from 0 to 30 s."""

    @staticmethod
    def _light_curve(gti):
        times = np.arange(0.5, 30)
        return Lightcurve(times, 100 + times, dt=1, gti=gti, skip_checks=True)

    @staticmethod
    def _time_series(gti):
        times = np.arange(0.5, 30)
        return StingrayTimeseries(times, array_attrs={"flux": times}, dt=1, gti=np.array(gti))

    @staticmethod
    def _events(gti):
        times = np.arange(0.005, 30, 0.01)
        energy = np.tile([1.0, 5.0], times.size // 2)
        return EventList(times, energy=energy, gti=np.array(gti))

    @pytest.mark.parametrize(
        "gti, good_gti",
        [
            ([[0, 10], [20, 30], [40, 50]], [[0, 10], [20, 30]]),
            ([[-50, -40], [0, 30]], [[0, 30]]),
        ],
    )
    @pytest.mark.parametrize(
        "func",
        [
            lambda self, gti: self._light_curve(gti).rebin(2).counts,
            lambda self, gti: self._light_curve(gti).rebin(2).gti,
            lambda self, gti: self._time_series(gti).rebin(2).flux,
            lambda self, gti: self._time_series(gti).rebin(2).gti,
            lambda self, gti: self._light_curve(gti).baseline(1e3, 0.01),
        ],
    )
    def test_some_gtis_contain_no_data(self, func, gti, good_gti):
        """GTIs without data give a warning and do not change the results."""
        with pytest.warns(UserWarning, match=f"1 of {len(gti)} GTIs contain no data"):
            result = func(self, gti)
        assert np.array_equal(result, func(self, good_gti))

    @pytest.mark.parametrize("gti", [[[40, 50]], [[-50, -40]]])
    @pytest.mark.parametrize(
        "func",
        [
            lambda self, gti: self._light_curve(gti).rebin(2),
            lambda self, gti: self._time_series(gti).rebin(2),
            lambda self, gti: self._light_curve(gti).baseline(1e3, 0.01),
            lambda self, gti: LombScarglePowerspectrum(self._light_curve(gti)),
            lambda self, gti: self._events(gti).get_color_evolution([[0, 2], [2, 10]]),
            lambda self, gti: LagSpectrum(
                self._events(gti), [0.2, 4], [0, 2, 10], bin_time=0.1, segment_size=5
            ),
            lambda self, gti: CovarianceSpectrum(
                self._events(gti), [0, 2, 10], freq_interval=[0.2, 4], bin_time=0.1, segment_size=5
            ),
            lambda self, gti: FAD(self._events(gti), self._events(gti), 5, 0.1),
        ],
    )
    @pytest.mark.filterwarnings("ignore:.*one data point or less:UserWarning")
    def test_no_gti_contains_data(self, func, gti):
        """If no GTI contains data, the error says so."""
        with pytest.raises(ValueError, match="no data inside the GTIs"):
            func(self, gti)
