from contextlib import nullcontext
import numpy as np
import os
import matplotlib.pyplot as plt

import pytest
from astropy.io import fits
from astropy.utils.exceptions import AstropyUserWarning

from ..io import split_numbers
from ..io import ref_mjd
from ..io import high_precision_keyword_read
from ..io import lcurve_from_fits
from ..io import load_events_and_gtis, pi_to_energy, read_mission_info
from ..io import read_header_key, FITSTimeseriesReader, DEFAULT_FORMAT
from ..events import EventList
from ..mission_support import load_instrument_file, reset_instrument_records

import warnings

curdir = os.path.abspath(os.path.dirname(__file__))
datadir = os.path.join(curdir, "data")

_H5PY_INSTALLED = True

try:
    import h5py
except ImportError:
    _H5PY_INSTALLED = False

skip_condition = pytest.mark.skipif(not _H5PY_INSTALLED, reason="H5PY not installed.")


def write_response(fname, n_channels, width, e_min=0.0):
    """Write a response file with channels of the same width (keV), and return its name."""
    edges = e_min + width * np.arange(n_channels + 1)
    cols = [
        fits.Column(name="CHANNEL", format="J", array=np.arange(n_channels)),
        fits.Column(name="E_MIN", format="E", array=edges[:-1]),
        fits.Column(name="E_MAX", format="E", array=edges[1:]),
    ]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols, name="EBOUNDS")]).writeto(
        fname
    )
    return str(fname)


class TestIO(object):
    def test_common_name(self):
        """Test the common_name function."""
        from ..io import common_name

        a = "A_3-50_A"
        b = "B_3-50_B"
        assert common_name(a, b) == "3-50"

    def test_high_precision_keyword(self):
        """Test high precision FITS keyword read."""
        hdr = {"MJDTESTI": 100, "MJDTESTF": np.longdouble(0.5), "CIAO": np.longdouble(0.0)}
        assert high_precision_keyword_read(hdr, "MJDTEST") == np.longdouble(100.5), (
            "Keyword MJDTEST read incorrectly"
        )
        assert high_precision_keyword_read(hdr, "MJDTESTA") == np.longdouble(100.5), (
            "Keyword MJDTESTA read incorrectly"
        )
        assert high_precision_keyword_read(hdr, "CIAO") == np.longdouble(0.0), (
            "Keyword CIAO read incorrectly"
        )
        assert high_precision_keyword_read(hdr, "BU") is None, "Inexistent key read incorrectly"

    def test_xselect_mdb_is_found_headas(self, monkeypatch, tmp_path):
        """The database of the local HEASOFT installation replaces the one shipped with Stingray."""
        path = tmp_path / "bin"
        path.mkdir()
        f = path / "xselect.mdb"
        f.write_text("MAXI:submkey       NONE\nMAXI:instkey       INSTRUME")

        monkeypatch.setenv("HEADAS", str(tmp_path))

        info = read_mission_info()
        assert "MAXI" in info
        # Swift is in our copy of the database, but not in instruments.toml
        assert "SWIFT" not in info

    def test_read_whole_mission_info(self):
        """Test event file reading."""
        info = read_mission_info()
        assert "NUSTAR" in info
        assert "XMM" in info
        assert "NICER" in info

    def test_event_file_read_and_automatic_sort(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "monol_testA_calib.evt")
        with pytest.warns(AstropyUserWarning, match="No valid GTI extensions"):
            evdata = load_events_and_gtis(fname)
        fname_unsrt = os.path.join(datadir, "monol_testA_calib_unsrt.evt")
        with pytest.warns(UserWarning, match="not sorted. Sorting them for you"):
            with pytest.warns(AstropyUserWarning, match="No valid GTI extensions"):
                evdata_unsrt = load_events_and_gtis(fname_unsrt)

        for attr in "ev_list", "energy_list", "pi_list":
            assert np.allclose(getattr(evdata, attr), getattr(evdata_unsrt, attr))

    def test_event_file_read_additional_warns_uncal(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "monol_testA.evt")
        with pytest.warns(UserWarning) as record:
            vals = load_events_and_gtis(fname, additional_columns=["energy"])
        assert np.any(["Column energy not found" in r.message.args[0] for r in record])
        # This is the default calibration for nustar data, as returned
        # from rough_calibration
        assert np.allclose(vals.energy_list, vals.pi_list * 0.04 + 1.62)

    def test_event_file_read_additional_energy_cal(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "monol_testA_calib.evt")
        with pytest.warns(AstropyUserWarning, match="No valid GTI extensions"):
            vals = load_events_and_gtis(fname, additional_columns=["energy"])
        # These energies were calibrated with a different calibration than
        # returned from rough_calibration, on purpose! (notice the +1.)
        assert np.allclose(vals.energy_list, vals.pi_list * 0.04 + 1.6 + 1.0)

    def test_event_file_read_xmm(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "xmm_test.fits")
        with pytest.warns(UserWarning) as record:
            load_events_and_gtis(fname, additional_columns=["PRIOR"])
        assert np.any(["Trying first extension" in r.message.args[0] for r in record])

    def test_event_file_read_rxte(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "xte_test.evt.gz")
        data = load_events_and_gtis(fname)
        assert data.mission.lower() == "xte"

    def test_event_file_read_rxte_gx(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "xte_gx_test.evt.gz")
        data = load_events_and_gtis(fname)
        assert data.mission.lower() == "xte"
        assert np.min(data.pi_list) == 2
        assert np.max(data.pi_list) == 255
        # Channel 2 is the center of channels 0-4, that end at 2.06 keV and are 0.41 keV wide.
        assert np.allclose(data.energy_list.min(), 1.035)
        # Channels 250-255 go from 114.65 to 117.86 keV
        assert np.allclose(data.energy_list.max(), 117.5925)

    def test_event_file_read_chandra(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "chandra_test.fits")
        data = load_events_and_gtis(fname)
        assert data.mission.lower() == "axaf"
        assert hasattr(data, "energy_list")
        assert data.energy_list.max() < 18

    def test_event_file_read_chandra_noE(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "chandra_noener_test.fits")
        data = load_events_and_gtis(fname)
        assert data.mission.lower() == "axaf"
        assert hasattr(data, "energy_list")
        assert data.energy_list.max() < 18

    def test_chandra_acis_keeps_pi(self, tmp_path):
        """If the file has both energies and channels we need both, e.g. to use a response."""
        fname = os.path.join(datadir, "chandra_test.fits")
        with fits.open(fname) as hdulist:
            energy, pi = hdulist[1].data["energy"] / 1000, hdulist[1].data["pi"]
        ev = EventList.read(fname, fmt="hea")
        assert np.allclose(ev.energy, energy)
        assert np.array_equal(ev.pi, pi)

        rmf_file = str(tmp_path / "acis.rmf")
        write_response(rmf_file, 1025, 0.0146, e_min=-0.0146)
        calibrated = EventList.read(fname, fmt="hea", rmf_file=rmf_file)
        good = pi < 1024
        assert np.allclose(calibrated.energy[good], energy[good], atol=0.0146)

    def test_chandra_hrc_has_no_energies(self, tmp_path):
        """The channels of the HRC do not measure the energy, and the ACIS formula is wrong."""
        fname = str(tmp_path / "hrc.fits")
        with fits.open(os.path.join(datadir, "chandra_noener_test.fits")) as hdulist:
            for hdu in hdulist:
                hdu.header["INSTRUME"] = "HRC"
            hdulist.writeto(fname)
        with pytest.warns(UserWarning, match="energies of the events were not calculated.*HRC"):
            ev = EventList.read(fname, fmt="hea")
        with pytest.warns(UserWarning, match="energies of the events were not calculated.*HRC"):
            data = load_events_and_gtis(fname)
        assert ev.energy is None and data.energy_list is None
        assert ev.instr.lower() == data.instr == "hrc"
        assert np.array_equal(ev.pi, data.cal_pi_list)

    def test_event_file_read_laxpc(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "laxpc_file_read.fits")
        with pytest.warns(UserWarning, match="No valid GTI*"):
            data = load_events_and_gtis(fname, additional_columns=["Layer"], hduname="event file")
        assert data.mission.lower() == "astrosat"
        assert read_header_key(fname, "INSTRUME", hdu=0) == "LAXPC3"

    def test_event_file_read_no_mission(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "nomission.evt")
        with (
            pytest.warns(UserWarning, match="Mission babasone is unknown"),
            pytest.warns(UserWarning, match="Sorting them"),
        ):
            load_events_and_gtis(fname)

    def test_event_file_read_no_additional(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "monol_testA.evt")
        load_events_and_gtis(fname)

    def test_event_file_read_no_pi(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "monol_testA.evt")
        load_events_and_gtis(fname)

    def test_read_header_key(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "monol_testA.evt")
        assert read_header_key(fname, "INSTRUME") == "FPMA"
        assert read_header_key(fname, "BU") == ""

    def test_read_mjdref(self):
        """Test event file reading."""
        fname = os.path.join(datadir, "monol_testA.evt")
        assert ref_mjd(fname) is not None

    def test_split_number(self):
        """Test split with high precision numbers."""
        numbers = np.array(
            [57401.0000003423423400453453, 0.00000574010000003426646], dtype=np.longdouble
        )
        number_I, number_F = split_numbers(numbers)
        r_numbers = np.longdouble(number_I) + np.longdouble(number_F)

        assert (numbers == r_numbers).all()

        n = [1234.567, 12.345]
        shift = -2
        n_i, n_f = split_numbers(n, shift)
        assert np.allclose(n_i, [1200, 0])
        r_n = n_i + n_f
        assert (n == r_n).all()


class TmpIOReadWrite(object):
    """A temporary helper class to test all the read and write functions."""

    def __init__(self):
        self.number = 10
        self.str = "Test"
        self.list = [1, 2, 3]
        self.array = np.array([1, 2, 3])
        self.long_number = np.longdouble(1.25)
        self.long_array = np.longdouble([1, 2, 3])

    def test_operation(self):
        return self.number * 10


class TestFileFormats(object):
    def test_savefig_without_plot(self):
        from ..io import savefig

        plt.close("all")
        with pytest.warns(UserWarning, match="plot the image first"):
            savefig("test.png")
        os.unlink("test.png")

    def test_savefig(self):
        from ..io import savefig

        plt.plot([1, 2, 3])
        savefig("test.png")
        os.unlink("test.png")


class TestCalibrate(object):
    @classmethod
    def setup_class(cls):
        curdir = os.path.abspath(os.path.dirname(__file__))
        cls.datadir = os.path.join(curdir, "data")

        cls.rmf = os.path.join(cls.datadir, "test.rmf")

    def test_calibrate_spectrum(self):
        from ..io import pi_to_energy

        pis = np.array([1, 2, 3])
        energies = pi_to_energy(pis, self.rmf)
        assert np.allclose(energies, [1.66, 1.70, 1.74])

    def test_pi_to_energy_unsorted_missing_and_repeated_channels(self, tmp_path):
        """Check that an unsorted RMF with a repeated channel gives the last RMF entry, and that missing channels get zero energy."""
        from astropy.io import fits
        from ..io import pi_to_energy

        # Channel 0 appears twice; the second entry (mid-energy 3.0) must win.
        # Channel 1 is missing from the RMF.
        cols = [
            fits.Column(name="CHANNEL", format="I", array=np.array([3, 0, 2, 0])),
            fits.Column(name="E_MIN", format="E", array=np.array([4.0, 1.0, 3.0, 2.0])),
            fits.Column(name="E_MAX", format="E", array=np.array([5.0, 2.0, 4.0, 4.0])),
        ]
        rmf = str(tmp_path / "unsorted.rmf")
        fits.HDUList(
            [fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols, name="EBOUNDS")]
        ).writeto(rmf)

        energies = pi_to_energy(np.array([3, 1, 0, 2]), rmf)
        assert np.allclose(energies, [4.5, 0.0, 3.0, 3.5])

    def test_pi_to_energy_empty_inputs(self, tmp_path):
        """Check that empty PI arrays and an RMF with no channels both return an empty or all-zero array."""
        from astropy.io import fits
        from ..io import pi_to_energy

        cols = [
            fits.Column(name="CHANNEL", format="I", array=np.array([], dtype=np.int16)),
            fits.Column(name="E_MIN", format="E", array=np.array([], dtype=np.float32)),
            fits.Column(name="E_MAX", format="E", array=np.array([], dtype=np.float32)),
        ]
        empty_rmf = str(tmp_path / "empty.rmf")
        fits.HDUList(
            [fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols, name="EBOUNDS")]
        ).writeto(empty_rmf)

        assert pi_to_energy(np.array([], dtype=int), self.rmf).shape == (0,)
        assert np.array_equal(pi_to_energy(np.array([0, 1]), empty_rmf), [0.0, 0.0])

    @pytest.mark.parametrize("n_joined", [5, 15])
    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_xmm_response(self, n_joined, tmp_path):
        """One channel of an XMM response joins 5 or 15 channels of the events. The energy must be
        the one in the response, which can differ from the nominal one (here, by 2 eV)."""
        rmf_file = write_response(tmp_path / "xmm.rmf", 4096, n_joined / 1000, e_min=0.002)
        fname = os.path.join(datadir, "xmm_test.fits")
        ev = EventList.read(fname, fmt="hea", rmf_file=rmf_file)
        assert np.allclose(ev.energy, (ev.pi // n_joined + 0.5) * n_joined / 1000 + 0.002)

        ev2 = EventList(time=ev.time, pi=ev.pi, mission="xmm", instr="epn", rmf_file=rmf_file)
        assert np.array_equal(ev.energy, ev2.energy)

    def test_pi_to_energy_grouped_response(self, tmp_path):
        """If two NuSTAR channels are joined in the response, both get the energy of the pair."""
        rmf = write_response(tmp_path / "grouped.rmf", 100, 0.08, e_min=1.6)
        energies = pi_to_energy(np.array([-1, 0, 1, 2, 3, 199, 200]), rmf, mission="nustar")
        assert np.allclose(energies, [0, 1.64, 1.64, 1.72, 1.72, 9.56, 0])

    @pytest.mark.parametrize(
        "mission,width,e_min", [("xmm", 0.005, 0.3), ("xmm", 0.005, 0.005), ("nustar", 0.08, 1.68)]
    )
    def test_pi_to_energy_grouped_response_not_from_start(self, mission, width, e_min, tmp_path):
        """If the first channels are missing from a grouped response, even only one, the others
        cannot be found."""
        rmf = write_response(tmp_path / "cut.rmf", 100, width, e_min=e_min)
        with pytest.raises(ValueError, match="does not start from the first channel"):
            pi_to_energy(np.array([300, 301]), rmf, mission=mission)

    def test_response_of_observing_mode(self, tmp_path, request):
        """The response is compared with the channels of the observing mode of the events."""
        request.addfinalizer(reset_instrument_records)
        fname = tmp_path / "modes.toml"
        fname.write_text("[obx]\nkev_per_channel = 0.5\n[obx.cam.fast]\nkev_per_channel = 0.25\n")
        load_instrument_file(fname)
        rmf = write_response(tmp_path / "fast.rmf", 100, 0.25)
        ev = EventList(time=[1, 2], pi=[1, 2], mission="obx", instr="cam")
        with pytest.raises(ValueError, match="not a multiple"):
            ev.convert_pi_to_energy(rmf)
        ev.mode = "FAST"
        ev.convert_pi_to_energy(rmf)
        assert np.allclose(ev.energy, [0.375, 0.625])

    @pytest.mark.parametrize(
        "mission,instrument,n_channels,width,match",
        [
            ("nicer", "XTI", 1000, 0.005, "0.01 keV wide.*0.005 keV"),
            ("nicer", "XTI", 1000, 0.015, "0.01 keV wide.*0.015 keV"),
            ("xte", "PCA", 129, 0.5, "129 channels.*256"),
        ],
    )
    def test_pi_to_energy_wrong_response(
        self, mission, instrument, n_channels, width, match, tmp_path
    ):
        """A response whose channels cannot be those of the events is refused."""
        rmf = write_response(tmp_path / "wrong.rmf", n_channels, width)
        with pytest.raises(ValueError, match=match):
            pi_to_energy(np.array([1, 2]), rmf, mission=mission, instrument=instrument)


class TestEnergiesInEventFile:
    """Fermi/GBM files contain the energies of their channels, different for each detector."""

    def _write_gbm(self, tmp_path, with_energies=True, n_channels=128):
        """A file with the structure of the GBM time-tagged events (checked on real files)."""
        self.pha = np.array([0, 5, 127, 64, 5])
        edges = np.geomspace(4.0, 1000, 129)
        self.energy = ((edges[1:] + edges[:-1]) / 2)[self.pha]
        ebounds = [
            fits.Column("CHANNEL", "I", array=np.arange(n_channels)),
            fits.Column("E_MIN", "E", array=edges[:-1][:n_channels], unit="keV"),
            fits.Column("E_MAX", "E", array=edges[1:][:n_channels], unit="keV"),
        ]
        events = [
            fits.Column("TIME", "D", array=1000.0 + np.arange(5), bzero=1000.0, unit="s"),
            fits.Column("PHA", "I", array=self.pha),
        ]
        gti = [fits.Column("START", "D", array=[1000.0]), fits.Column("STOP", "D", array=[1005.0])]
        hdus = [fits.BinTableHDU.from_columns(events, name="EVENTS")]
        if with_energies:
            hdus.insert(0, fits.BinTableHDU.from_columns(ebounds, name="EBOUNDS"))
        hdus = [fits.PrimaryHDU(), *hdus, fits.BinTableHDU.from_columns(gti, name="GTI")]
        for hdu in hdus:
            hdu.header.update({"TELESCOP": "GLAST", "INSTRUME": "GBM", "DETNAM": "NAI_01"})
            hdu.header.update({"MJDREFI": 51910, "MJDREFF": 7.428703703703703e-4})
            hdu.header.update({"TSTART": 1000.0, "TSTOP": 1005.0})
        fname = str(tmp_path / "glg_tte_n1_bn170817529_v00.fit")
        fits.HDUList(hdus).writeto(fname)
        return fname

    @pytest.mark.filterwarnings("error:.*(unknown|not found|not calculated):UserWarning")
    def test_gbm(self, tmp_path):
        """The channels and the energies are read by both loaders, without giving a format."""
        fname = self._write_gbm(tmp_path)
        ev = EventList.read(fname)
        data = load_events_and_gtis(fname)
        assert np.array_equal(ev.time, 1000.0 + np.arange(5))
        assert np.array_equal(ev.gti, [[1000, 1005]])
        assert np.array_equal(ev.pi, self.pha) and np.array_equal(data.cal_pi_list, self.pha)
        assert np.allclose(ev.energy, self.energy) and np.allclose(data.energy_list, self.energy)
        # The file works as its own response, and the energies can be calculated again
        ev.convert_pi_to_energy(fname)
        assert np.allclose(ev.energy, self.energy)

    def test_empty_table_of_energies(self, tmp_path):
        """If the table with the energies has no rows, events are loaded without energies."""
        fname = self._write_gbm(tmp_path, n_channels=0)
        assert len(fits.getdata(fname, "EBOUNDS")) == 0
        with pytest.warns(UserWarning, match="energies of the events were not calculated"):
            ev = EventList.read(fname)
        assert ev.energy is None and np.array_equal(ev.pi, self.pha)
        with pytest.warns(UserWarning, match="energies of the events were not calculated"):
            assert load_events_and_gtis(fname).energy_list is None

    def test_split_if_events_are_not_first(self, tmp_path):
        """A file can be divided even if the events are not in its first table."""
        reader = FITSTimeseriesReader(self._write_gbm(tmp_path), output_class=EventList)
        (piece,) = reader.filter_at_time_intervals([1000.5, 1003.5])
        assert np.array_equal(piece.time, [1001, 1002, 1003])
        assert np.allclose(piece.energy, self.energy[1:4])

    def test_missing_energies(self, tmp_path):
        """If the table with the energies was lost, the events are loaded with a warning."""
        fname = self._write_gbm(tmp_path, with_energies=False)
        with pytest.warns(UserWarning, match="energies of the events were not calculated.*EBOUNDS"):
            ev = EventList.read(fname)
        with pytest.warns(UserWarning, match="energies of the events were not calculated.*EBOUNDS"):
            data = load_events_and_gtis(fname)
        assert ev.energy is None and data.energy_list is None
        assert np.array_equal(ev.pi, self.pha)


class TestTimezero:
    """``TIMEZERO`` is a clock correction: it has to be added to all the times in the file."""

    @classmethod
    def setup_class(cls):
        cls.times = np.arange(1000.5, 2000)

    def _write_events(self, tmp_path):
        """An event list with one event per second, and a clock correction of 100 s."""
        events = fits.BinTableHDU.from_columns(
            [fits.Column("TIME", "D", array=self.times), fits.Column("PI", "J", array=self.times)],
            name="EVENTS",
        )
        keys = {"TELESCOP": "nustar", "INSTRUME": "FPMA", "MJDREFI": 55197, "MJDREFF": 0.0}
        events.header.update({**keys, "TSTART": 1000.0, "TSTOP": 2000.0, "TIMEZERO": 100.0})
        start, stop = np.array([1000.0, 1600.0]), np.array([1400.0, 2000.0])
        gtis = fits.BinTableHDU.from_columns(
            [fits.Column("START", "D", array=start), fits.Column("STOP", "D", array=stop)],
            name="GTI",
        )
        fname = str(tmp_path / "timezero.evt")
        fits.HDUList([fits.PrimaryHDU(), events, gtis]).writeto(fname)
        return fname

    @pytest.mark.parametrize("external_gtis", [True, False])
    def test_same_correction_everywhere(self, tmp_path, external_gtis):
        """Both loaders correct the events, the good time intervals, and the start and stop."""
        fname = self._write_events(tmp_path)
        gti_file = fname if external_gtis else None
        ev = EventList.read(fname, fmt="hea", gti_file=gti_file)
        data = load_events_and_gtis(fname, gti_file=gti_file, gtistring="GTI")
        for time, gti, t_start, t_stop in (
            (ev.time, ev.gti, ev.t_start, ev.t_stop),
            (data.ev_list, data.gti_list, data.t_start, data.t_stop),
        ):
            assert np.array_equal(time, self.times + 100)
            assert np.array_equal(gti, [[1100, 1500], [1700, 2100]])
            assert (t_start, t_stop) == (1100, 2100)

    def test_time_intervals_are_corrected(self, tmp_path):
        """The reader and the pieces of the file that it returns use the same corrected times."""
        reader = FITSTimeseriesReader(self._write_events(tmp_path), output_class=EventList)
        assert np.array_equal(reader.gti, [[1100, 1500], [1700, 2100]])
        (piece,) = reader.filter_at_time_intervals([1200, 1300])
        assert np.array_equal(piece.gti, [[1200, 1300]])
        assert np.array_equal(piece.time, np.arange(1200.5, 1300))

        pieces = list(reader.split_by_number_of_samples(500))
        assert len(pieces) == 2
        for piece, (start, stop) in zip(pieces, reader.gti):
            assert np.array_equal(piece.gti, [[start, stop]])
            assert np.array_equal(piece.time, np.arange(start + 0.5, stop))

        reader[:].gti[0, 0] = 0
        assert reader.gti[0, 0] == 1100


class TestFITSTimeseriesReader(object):
    @classmethod
    def setup_class(cls):
        curdir = os.path.abspath(os.path.dirname(__file__))
        cls.datadir = os.path.join(curdir, "data")
        cls.fname = os.path.join(datadir, "monol_testA.evt")

    def test_read_fits_timeseries_bad_kind(self):
        with pytest.raises(
            NotImplementedError, match="Only events are supported by FITSTimeseriesReader"
        ):
            FITSTimeseriesReader(self.fname, output_class="bubu", data_kind="BAD_KIND")

    def test_read_fits_timeseries(self):
        reader = FITSTimeseriesReader(self.fname, output_class=EventList)
        # Full slice
        all_ev = reader[:]
        assert np.all((all_ev.time > 80000000) & (all_ev.time < 80001024))

    @pytest.mark.parametrize("root_file_name", [None, "test"])
    @pytest.mark.parametrize("gti_kind", ["same", "one", "multiple"])
    def test_read_apply_gti_lists(self, root_file_name, gti_kind):
        reader = FITSTimeseriesReader(self.fname, output_class=EventList)
        if gti_kind == "same":
            gti_list = [reader.gti]
        elif gti_kind == "one":
            gti_list = [[[80000000, 80001024]]]
        elif gti_kind == "multiple":
            gti_list = [[[80000000, 80000512]], [[80000513, 80001024]]]

        evs = list(reader.apply_gti_lists(gti_list, root_file_name=root_file_name))

        # Check that the number of event lists is the same as the number of GTI lists we input
        assert len(evs) == len(gti_list)

        # If the root_file_name is not None, read the event lists and delete the file(s)
        if root_file_name is not None:
            ev_str = evs
            ctx = (
                pytest.warns(UserWarning, match="Only read pickle files")
                if DEFAULT_FORMAT == "pickle"
                else nullcontext()
            )
            with ctx:
                evs = [EventList.read(ev, fmt=DEFAULT_FORMAT) for ev in ev_str]
            for ev in ev_str:
                os.unlink(ev)

        for i, ev in enumerate(evs):
            # Check that the gtis of the output event lists are the same we input
            assert np.allclose(ev.gti, gti_list[i])

    def test_read_apply_gti_lists_ignore_empty(self):
        reader = FITSTimeseriesReader(self.fname, output_class=EventList)
        gti_list = [[], [[80000000, 80000512]], [[80000513, 80001024]]]
        evs = list(reader.apply_gti_lists(gti_list))
        assert np.allclose(evs[0].gti, gti_list[1])
        assert np.allclose(evs[1].gti, gti_list[2])

    def test_read_apply_gti_lists_first_same_does_not_drop_rest(self):
        """Ensure matching the first GTI list does not drop subsequent GTI lists."""
        reader = FITSTimeseriesReader(self.fname, output_class=EventList)
        gti_list = [reader.gti, [[80000000, 80000512]]]
        evs = list(reader.apply_gti_lists(gti_list))
        assert len(evs) == 2
        assert np.allclose(evs[0].gti, reader.gti)
        assert np.allclose(evs[1].gti, gti_list[1])

    def test_read_fits_timeseries_by_nsamples(self):
        reader = FITSTimeseriesReader(self.fname, output_class=EventList)
        # Full slice
        outfnames = list(reader.split_by_number_of_samples(500, root_file_name="test"))
        assert len(outfnames) == 2
        ctx = (
            pytest.warns(UserWarning, match="Only read pickle files")
            if DEFAULT_FORMAT == "pickle"
            else nullcontext()
        )
        with ctx:
            ev0 = EventList.read(outfnames[0], fmt=DEFAULT_FORMAT)
            ev1 = EventList.read(outfnames[1], fmt=DEFAULT_FORMAT)
        assert np.all(ev0.time < 80000512.5)
        assert np.all(ev1.time > 80000512.5)
        for fname in outfnames:
            os.unlink(fname)

    def test_read_fits_timeseries_by_time_intv(self):
        reader = FITSTimeseriesReader(self.fname, output_class=EventList)
        # Full slice
        outfnames = list(
            reader.filter_at_time_intervals([80000100, 80001100], root_file_name="test")
        )
        assert len(outfnames) == 1
        ctx = (
            pytest.warns(UserWarning, match="Only read pickle files")
            if DEFAULT_FORMAT == "pickle"
            else nullcontext()
        )
        with ctx:
            ev0 = EventList.read(outfnames[0], fmt=DEFAULT_FORMAT)
        assert np.all((ev0.time > 80000100) & (ev0.time < 80001100))
        assert np.all((ev0.gti >= 80000100) & (ev0.gti < 80001100))
        for fname in outfnames:
            os.unlink(fname)

    def test_read_fits_timeseries_by_nsamples_generator(self):
        reader = FITSTimeseriesReader(self.fname, output_class=EventList)
        # Full slice
        ev0, ev1 = list(reader.split_by_number_of_samples(500))

        assert np.all(ev0.time < 80000512.5)
        assert np.all(ev1.time > 80000512.5)

    def test_read_fits_timeseries_by_time_intv_generator(self):
        reader = FITSTimeseriesReader(self.fname, output_class=EventList)
        # Full slice
        evs = list(reader.filter_at_time_intervals([80000100, 80001100]))
        assert len(evs) == 1
        ev0 = evs[0]
        assert np.all((ev0.time > 80000100) & (ev0.time < 80001100))
        assert np.all((ev0.gti >= 80000100) & (ev0.gti < 80001100))


@pytest.mark.filterwarnings("ignore:WARNING! FITS light curve handling")
def test_lcurve_from_fits_pipeline_gti_boundaries():
    """Preserve the XRISM GTI boundaries when only the RATE table has TIMEZERO."""
    path = os.path.join(datadir, "xrism_901001010_lc_excerpt.fits.gz")
    with fits.open(path) as hdus:
        gti = hdus["GTI"].data
        expected = np.column_stack((gti["START"], gti["STOP"]))

    result = lcurve_from_fits(path, gtistring="GTI", ratehdu="RATE")

    assert len(result["time"]) == 16
    assert len(result["gti"]) == 65
    np.testing.assert_allclose(result["time"][0], 181392806.0, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(result["gti"], expected)


@pytest.mark.filterwarnings("ignore:WARNING! FITS light curve handling")
def test_lcurve_from_fits_creates_gtis_from_bin_time(tmp_path):
    """Without a GTI table, GTIs use the bin time in the file, also if the data start with a gap."""
    columns = [
        fits.Column(name="TIME", format="D", array=[0.5, 5.5, 6.5, 7.5]),
        fits.Column(name="RATE", format="D", array=[1.0, 1.0, np.nan, 1.0]),
        fits.Column(name="ERROR", format="D", array=[1.0, 1.0, 1.0, 1.0]),
    ]
    hdu = fits.BinTableHDU.from_columns(columns, name="RATE")
    hdu.header.update(TIMEUNIT="s", MJDREF=55000, TSTART=0.0, TSTOP=8.0, TIMEZERO=0.0, TIMEDEL=1.0)
    fname = tmp_path / "lc.fits"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(fname)
    assert np.allclose(lcurve_from_fits(fname)["gti"], [[0, 6], [7, 8]])


@pytest.mark.parametrize("value", ["JPL-DE421", 421, "421"])
def test_ephemeris_name_from_fits(tmp_path, value):
    """The two FITS readers understand the ephemeris also if the header only has its number."""
    fname = str(tmp_path / "events.fits")
    with fits.open(os.path.join(datadir, "monol_testA.evt")) as hdulist:
        hdulist["EVENTS"].header["PLEPHEM"] = value
        hdulist.writeto(fname)
    assert load_events_and_gtis(fname).ephem == "de421"
    assert FITSTimeseriesReader(fname).ephem == "de421"


@pytest.mark.filterwarnings("ignore:WARNING! FITS light curve handling")
@pytest.mark.parametrize("gti_offset", [0.0, 3.4])
def test_lcurve_from_fits_uses_gti_timezero(tmp_path, gti_offset):
    """Apply the GTI extension's own time offset to its boundaries."""
    rate = fits.BinTableHDU.from_columns(
        [
            fits.Column("TIME", "D", array=[1000.5, 1001.5]),
            fits.Column("RATE", "D", array=[1.0, 2.0]),
        ],
        name="RATE",
    )
    rate.header.update(
        TIMEUNIT="s",
        MJDREF=55000,
        TSTART=1000.0,
        TSTOP=1002.0,
        TIMEDEL=1.0,
        TIMEZERO=3.4,
    )

    gti = fits.BinTableHDU.from_columns(
        [
            fits.Column("START", "D", array=[1000.0]),
            fits.Column("STOP", "D", array=[1002.0]),
        ],
        name="GTI",
    )
    gti.header.update(TIMEUNIT="s", MJDREF=55000, TIMEZERO=gti_offset)

    filename = tmp_path / "lightcurve.fits"
    fits.HDUList([fits.PrimaryHDU(), rate, gti]).writeto(filename)

    result = lcurve_from_fits(filename)

    np.testing.assert_allclose(result["time"], [1003.9, 1004.9], rtol=0, atol=1e-9)
    expected_gti = np.array([[1000.0, 1002.0]]) + gti_offset
    np.testing.assert_allclose(result["gti"], expected_gti, rtol=0, atol=1e-9)


def test_swift_pc_timepixr_preserves_gti_boundaries():
    """Center Swift/XRT photon-counting events and preserve the original GTI."""
    path = os.path.join(datadir, "swift_00031403035_pc_excerpt.evt.gz")
    with fits.open(path) as hdus:
        event_times = hdus["EVENTS"].data["TIME"].copy()
        gti = hdus["GTI"].data
        expected_gti = np.column_stack((gti["START"], gti["STOP"]))

    expected_times = event_times + 1.25365
    result = EventList.read(path, fmt="hea")
    legacy = load_events_and_gtis(path)

    np.testing.assert_allclose(result.time, expected_times, rtol=0, atol=1e-7)
    np.testing.assert_allclose(legacy.ev_list, expected_times, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(result.gti, expected_gti)
    np.testing.assert_array_equal(legacy.gti_list, expected_gti)


def test_event_timepixr_preserves_gti_boundaries(tmp_path):
    """Center event timestamps while applying only the clock correction to GTIs."""
    events = fits.BinTableHDU.from_columns(
        [
            fits.Column("TIME", "D", array=[1000.0, 1001.0]),
            fits.Column("PI", "J", array=[100, 101]),
        ],
        name="EVENTS",
    )
    events.header.update(
        TELESCOP="NuSTAR",
        INSTRUME="FPMA",
        MJDREF=55197.0,
        TIMEUNIT="s",
        TSTART=1000.0,
        TSTOP=1002.0,
        TIMEZERO=3.4,
        TIMEPIXR=0.0,
        TIMEDEL=1.0,
    )
    gti = fits.BinTableHDU.from_columns(
        [
            fits.Column("START", "D", array=[1000.0]),
            fits.Column("STOP", "D", array=[1002.0]),
        ],
        name="GTI",
    )
    filename = str(tmp_path / "events.evt")
    fits.HDUList([fits.PrimaryHDU(), events, gti]).writeto(filename)

    result = EventList.read(filename, fmt="hea")

    np.testing.assert_allclose(result.time, [1003.9, 1004.9], rtol=0, atol=1e-9)
    np.testing.assert_allclose(result.gti, [[1003.4, 1005.4]], rtol=0, atol=1e-9)
    np.testing.assert_allclose([result.t_start, result.t_stop], [1003.4, 1005.4], rtol=0, atol=1e-9)

    legacy = load_events_and_gtis(filename, gtistring="GTI")
    np.testing.assert_allclose(legacy.ev_list, [1003.9, 1004.9], rtol=0, atol=1e-9)
    np.testing.assert_allclose(legacy.gti_list, [[1003.4, 1005.4]], rtol=0, atol=1e-9)
    np.testing.assert_allclose([legacy.t_start, legacy.t_stop], [1003.4, 1005.4], rtol=0, atol=1e-9)


@pytest.mark.filterwarnings("ignore:WARNING! FITS light curve handling")
@pytest.mark.parametrize(
    ("filename", "mjdref", "first_time", "dt"),
    [
        ("integral_jemx1_lc_excerpt.fits.gz", 51544, 2069.4733796342653 * 86400, 1000),
        ("sax_pds_lc_excerpt.fits.gz", 49353, 95652928.795226, 2),
    ],
    ids=["times-in-days", "timezero-just-before-tstart"],
)
def test_lcurve_from_fits_archived_times(filename, mjdref, first_time, dt):
    """Times are seconds from MJDREF, also if the file has days or TIMEZERO is before TSTART.

    The files are the first rows of light curves from the INTEGRAL and BeppoSAX archives.
    """
    with fits.open(os.path.join(datadir, filename)) as hdus:
        elapsed = hdus[1].data["TIME"] - hdus[1].data["TIME"][0]
    if "integral" in filename:
        elapsed = elapsed * 86400

    result = lcurve_from_fits(os.path.join(datadir, filename))

    assert np.isclose(float(result["mjdref"]), mjdref, rtol=0, atol=1e-9)
    assert np.isclose(float(result["dt"]), dt, rtol=1e-5)
    np.testing.assert_allclose(result["time"], first_time + elapsed, rtol=0, atol=1e-5)
    assert np.all((result["gti"] > first_time - 1000) & (result["gti"] < first_time + 1e5))


@pytest.mark.filterwarnings("ignore:WARNING! FITS light curve handling")
@pytest.mark.parametrize("column", ["RATE", "COUNTS"])
@pytest.mark.parametrize("with_gti", [True, False])
def test_lcurve_from_fits_partial_exposure(tmp_path, column, with_gti):
    """RATE is already corrected for exposure, COUNTS is not. Bad bins are never good time."""
    fracexp = np.array([0.35, 1, 0.25, 1, 1, 1])
    signal = np.array([10.0, 11, 12, np.nan, 14, 15])
    columns = [
        fits.Column(name="TIME", format="D", array=np.arange(6) * 2 + 101.0),
        fits.Column(name=column, format="D", array=signal),
        fits.Column(name="ERROR", format="D", array=np.ones(6)),
        fits.Column(name="FRACEXP", format="D", array=fracexp),
    ]
    hdu = fits.BinTableHDU.from_columns(columns, name="RATE")
    hdu.header.update(TIMEUNIT="s", MJDREF=55000, TSTART=100.0, TSTOP=112.0, TIMEDEL=2.0)
    hdus = [fits.PrimaryHDU(), hdu]
    if with_gti:
        gti = [
            fits.Column(name="START", format="D", array=[100.1]),
            fits.Column(name="STOP", format="D", array=[112.0]),
        ]
        hdus.append(fits.BinTableHDU.from_columns(gti, name="GTI"))
    fits.HDUList(hdus).writeto(tmp_path / "lc.fits")

    data = lcurve_from_fits(tmp_path / "lc.fits")

    # The light curve contains counts per bin: RATE is multiplied by the bin time
    factor = 2 if column == "RATE" else 1 / fracexp
    good = [0, 1, 2, 4, 5]
    assert np.allclose((data["counts"].astype(float) / factor)[good], signal[good])
    assert np.allclose((data["err"].astype(float) / factor)[good], 1)
    assert data["counts"][3] == 0
    assert np.allclose(data["gti"].astype(float), [[100.1 if with_gti else 100, 104], [108, 112]])


@pytest.mark.filterwarnings("ignore:WARNING! FITS light curve handling")
def test_lcurve_from_fits_all_bins_below_exposure_limit():
    """If no bin has enough exposure, the warning explains how to read the light curve."""
    fname = os.path.join(datadir, "integral_jemx1_lc_excerpt.fits.gz")
    with pytest.warns(UserWarning, match="fracexp_limit"):
        assert len(lcurve_from_fits(fname, fracexp_limit=0.9)["gti"]) == 0

    data = lcurve_from_fits(fname)
    with fits.open(fname) as hdus:
        rate = hdus[1].data["RATE"]
    assert np.allclose(data["counts"] / float(data["dt"]), rate)
    assert len(data["gti"]) > 0
