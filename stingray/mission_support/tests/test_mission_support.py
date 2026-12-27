import os
import subprocess
import sys

import pytest
import numpy as np
from astropy.io import fits
from stingray.events import EventList
from stingray.io import load_events_and_gtis
from stingray.mission_support.rxte import rxte_pca_event_file_interpretation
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


OBSCURE = """
[obscurex]
aliases = ["obx-1"]
time_column = "T"
events_extension = "PHOTONS"
gti_extensions = ["GOODT", "GTI"]
channel_column = "CHAN"
instrument_keyword = "CAMERA"
kev_per_channel = 0.5
energy_offset_kev = 1.0

[obscurex.cam2]
first_channel = 1
kev_per_channel = 0.25

[obscurex.cam3]
energy_function = "stingray.mission_support.rxte:rxte_calibration_func"
"""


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
            ("nicer", "XTI", 100, 1.0),
            ("xmm", "EPN", 1000, 1.0),
            ("ixpe", "DU1", 25, 1.0),
            ("axaf", "ACIS", 101, 1.46),
        ],
    )
    def test_builtin_linear_energies(self, mission, instrument, channel, energy):
        """The records shipped with Stingray give the known energy of one channel per mission."""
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
        assert np.isclose(cam2.get_energy_converter()(5), 1.0)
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
            ("[bad]\nkev_per_channel = 'a'", "kev_per_channel.*number"),
            ("[bad]\ntime_column = 3", "time_column.*text"),
            ("[bad]\nkev_per_channel = 1\nenergy_function = 'a:b'", "both"),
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

    @pytest.mark.parametrize("instrument,energy", [("CAM1", 6.0), ("CAM2", 2.25)])
    def test_read_events_of_new_mission(self, instrument, energy, obscure_file, tmp_path):
        """Both loaders read an event file of a mission described by the user."""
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
