import os
import subprocess
import sys

import pytest
import numpy as np
from astropy.io import fits
from stingray.events import EventList
from stingray.io import FITSTimeseriesReader, load_events_and_gtis
from stingray.mission_support.rxte import (
    pca_calibration_func,
    rxte_pca_event_file_interpretation,
)
from stingray.mission_support import (
    get_instrument_info,
    get_rough_conversion_function,
    load_instrument_file,
    read_mission_info,
    reset_instrument_records,
)

curdir = os.path.abspath(os.path.dirname(__file__))
datadir = os.path.join(curdir, "..", "..", "tests", "data")


class TestAll(object):
    def test_wrong_mission_raises(self):
        with pytest.raises(ValueError, match="Mission blah not recognized"):
            get_rough_conversion_function("blah")

    @pytest.mark.parametrize(
        "mission,instrument,match",
        [("glast", "gbm", "EBOUNDS"), ("astrosat", None, "No energy conversion")],
    )
    def test_missing_conversion_is_explained(self, mission, instrument, match):
        """If the channels cannot be converted to energies, the error says why."""
        with pytest.raises(ValueError, match=match):
            get_instrument_info(mission, instrument).get_energy_converter()


class TestXTE(object):
    @classmethod
    def setup_class(cls):
        cls.wrongfile = os.path.join(datadir, "monol_testA.evt")

    def test_wrong_file_raises(self):
        with pytest.raises(ValueError, match="No XTE_SE extension found."):
            rxte_pca_event_file_interpretation(fits.open(self.wrongfile))

    def test_rxte_pca_event_file_interpretation(self):
        filename = os.path.join(datadir, "xte_test.evt.gz")
        unchanged_hdulist = fits.open(filename)
        assert np.min(unchanged_hdulist["XTE_SE"].data["PHA"]) == 0
        assert np.max(unchanged_hdulist["XTE_SE"].data["PHA"]) == 60

        first_new_hdulist = rxte_pca_event_file_interpretation(filename)

        second_new_hdulist = rxte_pca_event_file_interpretation(fits.open(filename))

        new_hdu = rxte_pca_event_file_interpretation(fits.open(filename)["XTE_SE"])
        new_data = rxte_pca_event_file_interpretation(
            fits.open(filename)["XTE_SE"].data, header=fits.open(filename)["XTE_SE"].header
        )
        new_data_hdr_str = rxte_pca_event_file_interpretation(
            fits.open(filename)["XTE_SE"].data,
            header=fits.open(filename)["XTE_SE"].header.tostring(),
        )

        for data in (
            new_data,
            new_data_hdr_str,
            new_hdu.data,
            first_new_hdulist["XTE_SE"].data,
            second_new_hdulist["XTE_SE"].data,
        ):
            assert np.min(data["PHA"]) == 2
            assert np.max(data["PHA"]) == 221

    def test_interpretation_does_not_change_input(self):
        """The channels are decoded in a copy: decoding the same input again gives the same."""
        with fits.open(os.path.join(datadir, "xte_test.evt.gz")) as hdulist:
            original = hdulist["XTE_SE"].data["PHA"].copy()
            for _ in range(2):
                new_hdulist = rxte_pca_event_file_interpretation(hdulist)
                assert np.max(new_hdulist["XTE_SE"].data["PHA"]) == 221
            assert np.array_equal(hdulist["XTE_SE"].data["PHA"], original)

    def test_read_twice(self):
        """Reading again from the same reader gives the same events."""
        fname = os.path.join(datadir, "xte_test.evt.gz")
        reader = FITSTimeseriesReader(fname, output_class=EventList)
        first, second = reader[:], reader[:]
        assert np.max(first.pi) == 221
        assert np.array_equal(first.pi, second.pi)

    def test_energies_depend_on_detector_after_may_2000(self):
        """PCU 0 lost its propane in May 2000, and has its own energies from then on."""
        before, after = pca_calibration_func(51600), pca_calibration_func(51700)
        assert np.isclose(before(25), 10.72)
        assert before(25) == before(25, detector_id=0) == before(25, detector_id=3)
        assert np.allclose(after([25, 25], detector_id=[0, 3]), [10.81, 10.425])
        with pytest.raises(ValueError, match="number of the detector"):
            after(25)

    def test_energies_are_channel_centers(self):
        """The table has upper edges, some for a few channels together: we want single centers."""
        energies = pca_calibration_func(50082)(np.arange(256))
        # In the table, channels 98-99 end at 26.84 keV and channels 100-101 at 27.40 keV
        assert np.allclose(energies[[100, 101]], [26.98, 27.26])
        # Channels 0-4 end at 1.51 keV, channel 5 at 1.76 keV
        assert np.allclose(energies[[0, 4, 5]], [0.385, 1.385, 1.635])
        assert np.all(np.diff(energies) > 0)

    def _modified_file(self, tmp_path, n_events=None, drop_detector=False):
        """Copy the test file, from 2008, with fewer events or columns, and events from PCU 0."""
        with fits.open(os.path.join(datadir, "xte_test.evt.gz")) as hdulist:
            hdu = hdulist["XTE_SE"]
            columns = [c for c in hdu.columns if not (drop_detector and c.name == "PCUID")]
            new = fits.BinTableHDU.from_columns(columns, header=hdu.header, name="XTE_SE")
            if not drop_detector:
                new.data["PCUID"][::3] = 0
            new.data = new.data[:n_events]
            fname = str(tmp_path / "xte_modified.evt")
            fits.HDUList([fits.PrimaryHDU(), new, hdulist["GTI"]]).writeto(fname)
        return fname

    @pytest.mark.filterwarnings("ignore:.*sorted:UserWarning")
    def test_loaders_use_the_detector(self, tmp_path):
        """Both loaders give each event the energy of its own detector."""
        fname = self._modified_file(tmp_path)
        ev = EventList.read(fname, fmt="hea")
        assert 0 in ev.detector_id and np.any(ev.detector_id > 0)
        func = pca_calibration_func(54478)
        expected = [func(p, detector_id=d) for p, d in zip(ev.pi, ev.detector_id)]
        assert np.array_equal(ev.energy, expected)
        assert np.array_equal(load_events_and_gtis(fname).energy_list, expected)

    @pytest.mark.filterwarnings("ignore:.*sorted:UserWarning")
    def test_no_energies_without_detector(self, tmp_path):
        """If the detector is needed but it is not in the file, there are no energies."""
        fname = self._modified_file(tmp_path, drop_detector=True)
        with pytest.warns(UserWarning, match="number of the detector"):
            assert EventList.read(fname, fmt="hea").energy is None
        with pytest.warns(UserWarning, match="number of the detector"):
            assert load_events_and_gtis(fname).energy_list is None

    def test_file_without_events(self, tmp_path):
        """A file with no events is read as an empty list, with its good time intervals."""
        fname = self._modified_file(tmp_path, n_events=0)
        ev = EventList.read(fname, fmt="hea")
        assert ev.ncounts == len(ev.energy) == 0
        data = load_events_and_gtis(fname)
        assert len(data.ev_list) == len(data.energy_list) == 0
        assert len(ev.gti) == len(data.gti_list) == 1


OBSCURE = """
[obscurex]
aliases = ["obx-1"]
time_column = "T"
events_extension = "PHOTONS"
gti_extensions = ["GOODT", "GTI"]
channel_column = "CHAN"
instrument_keyword = "CAMERA"
mode_keyword = "OBSMODE"
kev_per_channel = 0.5
energy_offset_kev = 1.0

[obscurex.cam1.fast]
kev_per_channel = 0.25

[obscurex.cam1.coded]
event_function = "stingray.mission_support.tests.test_mission_support:decode_channels"

[obscurex.cam2]
first_channel = 1
kev_per_channel = 0.25

[obscurex.cam3]
energy_function = "stingray.mission_support.rxte:rxte_calibration_func"
"""


def decode_channels(data, header=None, hduname=None):
    """An ``event_function`` that adds 2 to the channels, in a whole file or in a table."""
    table = data["PHOTONS"].data if isinstance(data, fits.HDUList) else data
    table["CHAN"] += 2
    return data


@pytest.fixture()
def obscure_file(tmp_path):
    """A configuration file describing a mission that Stingray does not know."""
    fname = tmp_path / "obscure.toml"
    fname.write_text(OBSCURE)
    return fname


@pytest.fixture(autouse=True)
def forget_user_files():
    """Leave no records from a test to the next ones."""
    yield
    reset_instrument_records()


class TestInstrumentRecords(object):
    @pytest.mark.parametrize(
        "mission,instrument,channel,energy",
        [
            ("nustar", "FPMA", 100, 5.62),
            ("nicer", "XTI", 100, 1.005),
            ("xmm", "EPN", 1000, 1.0005),
            ("ixpe", "DU1", 25, 1.02),
            ("axaf", "ACIS", 101, 1.4673),
        ],
    )
    def test_builtin_linear_energies(self, mission, instrument, channel, energy):
        """The records shipped with Stingray give the center of one known channel per mission."""
        func = get_rough_conversion_function(mission, instrument=instrument)
        assert np.isclose(func(np.array([channel]), detector_id=0)[0], energy)

    def test_record_wins_over_xselect(self):
        """Our records correct the HEASARC database, but not the entries for single modes."""
        assert get_instrument_info("xte", "PCA").channel_column == "PHA"
        assert get_instrument_info("xte", "PCA", "STANDARD2A").channel_column == "GOOD"
        assert get_instrument_info("xmm", "EPN").gti_extensions == "STDGTI,GTI0"
        # Also when reading all missions together
        assert read_mission_info()["XTE"]["ecol"] == "PHA"

    def test_mission_names_are_matched_in_full(self):
        """The first letters of a mission are not enough to find it in the database."""
        assert read_mission_info("ast") == {}
        assert read_mission_info("AstroSat")["ecol"] == "Energy"

    def test_user_file(self, obscure_file):
        """A user file defines a new mission: columns, aliases, and energies by instrument."""
        load_instrument_file(obscure_file)
        info = get_instrument_info("OBX-1")
        assert info.mission == "obscurex"
        assert info.gti_extensions == "GOODT,GTI"
        assert np.isclose(info.get_energy_converter()(2), 2.0)
        # A new conversion in the table of the instrument replaces the one of the mission.
        cam2 = get_instrument_info("obscurex", "CAM2")
        assert cam2.channel_column == "CHAN"
        # Without an offset, the first channel starts at 0 and the energy is the channel center
        assert np.isclose(cam2.get_energy_converter()(5), 1.125)
        assert get_instrument_info("obscurex", "cam3").kev_per_channel is None

    def test_later_file_wins(self, obscure_file, tmp_path):
        """A second file only changes the values that it contains."""
        load_instrument_file(obscure_file)
        other = tmp_path / "other.toml"
        other.write_text("[obscurex]\nenergy_offset_kev = 3.0\n")
        load_instrument_file(other)
        info = get_instrument_info("obscurex")
        assert info.kev_per_channel == 0.5 and info.energy_offset_kev == 3.0

    @pytest.mark.parametrize(
        "text,match",
        [
            ("[bad]\nkev_per_chanel = 1.0", "kev_per_chanel.*Did you mean 'kev_per_channel'"),
            ("[bad]\nsomething_else = 1.0", "something_else.*The valid keys are"),
            ("[bad.cam.mode.other]\ntime_column = 'T'", "Too many levels"),
            ("[bad]\nkev_per_channel = 'a'", "kev_per_channel.*number"),
            ("[bad]\ntime_column = 3", "time_column.*text"),
            ("[bad]\nkev_per_channel = 1\nenergy_function = 'a:b'", "both"),
            ("[bad]\nfirst_channel = 1\nenergy_extension = 'EBOUNDS'", "both"),
            ("[bad]\nenergy_function = 'nofunction'", "module:function"),
            ("[bad.cam]\naliases = ['a']", "aliases"),
            ("bad = 1", "bad"),
            ("[bad", "not a valid TOML"),
        ],
    )
    def test_mistakes_in_file_are_explained(self, text, match, tmp_path):
        """A mistake in the file raises an error that names it, and nothing is loaded."""
        fname = tmp_path / "bad.toml"
        fname.write_text(text)
        with pytest.raises(ValueError, match=match):
            load_instrument_file(fname)
        assert read_mission_info("bad") == {}

    def test_environment_variable(self, obscure_file):
        """Programs started with STINGRAY_INSTRUMENTS know the missions in that file."""
        code = (
            "from stingray.mission_support import get_instrument_info as g;"
            "print(g('obscurex').channel_column)"
        )
        env = dict(os.environ, STINGRAY_INSTRUMENTS=str(obscure_file))
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
        )
        assert out.stdout.strip() == "CHAN"

    def test_all_missions_include_new_ones(self, obscure_file):
        """The list of all missions also has those that are not in the HEASARC database."""
        load_instrument_file(obscure_file)
        missions = read_mission_info()
        assert missions["OBSCUREX"] == read_mission_info("obscurex")
        assert missions["GLAST"]["GBM"]["ecol"] == "PHA"
        assert "CHANDRA" not in missions

    @pytest.mark.parametrize(
        "instrument,mode,energy",
        [
            ("CAM1", "SLOW", 6.0),
            ("CAM2", "SLOW", 2.375),
            ("CAM1", "FAST", 2.625),
            ("CAM1", "CODED", 7.0),
        ],
    )
    def test_read_events_of_new_mission(self, instrument, mode, energy, obscure_file, tmp_path):
        """Both loaders read an event file of a mission described by the user, with the energies
        and the ``event_function`` of the instrument and of the observing mode."""
        load_instrument_file(obscure_file)
        events = fits.BinTableHDU.from_columns(
            [
                fits.Column("T", "D", array=[1.0, 2.0, 3.0]),
                fits.Column("CHAN", "J", array=[10, 10, 10]),
            ],
            name="PHOTONS",
        )
        gti = fits.BinTableHDU.from_columns(
            [fits.Column("START", "D", array=[0.5]), fits.Column("STOP", "D", array=[3.5])],
            name="GOODT",
        )
        for hdu in (events, gti):
            hdu.header["TELESCOP"] = "ObscureX"
            hdu.header["CAMERA"] = instrument
            hdu.header["OBSMODE"] = mode
            hdu.header["MJDREF"] = 55000
        fname = tmp_path / "obscure.evt"
        fits.HDUList([fits.PrimaryHDU(), events, gti]).writeto(fname)

        ev = EventList.read(str(fname), fmt="hea")
        assert np.allclose(ev.time, [1, 2, 3])
        assert np.allclose(ev.gti, [[0.5, 3.5]])
        assert np.allclose(ev.energy, energy)
        data = load_events_and_gtis(str(fname))
        assert np.allclose(data.energy_list, energy)
        assert data.instr == instrument.lower()
