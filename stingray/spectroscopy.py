import numpy as np
from scipy.stats import binned_statistic


from astropy.table import Table
from astropy.modeling.models import Lorentz1D
from stingray import Lightcurve, Crossspectrum, AveragedCrossspectrum
from stingray.fourier import get_flux_iterable_from_segments
from stingray.utils import standard_error, find_nearest, fft, ifft
from stingray.filters import Optimal1D, Window1D

__all__ = [
    "load_lc_fits",
    "get_new_df",
    "ccf",
    "ccf_error",
    "get_parameters",
    "waveform",
    "psi_distance",
    "x_2_function",
    "get_mean_phase_difference",
    "get_phase_lag",
    "compute_rms",
]


def load_lc_fits(file, counts_type=True):
    """
    Function to load FITS file having reference band and channel of interest
    bands.

    Parameters
    ----------
    file : string
        Path of the FITS file.

    counts_type : bool, optional, default True
        Set this parameter to False if the unit is ct/s.

    Returns
    -------
    ref : 1-d float array
        Reference band counts array

    ci : 1-d float array
        Channel of Interest band counts array

    meta : dict
        metadata

    """
    lc_fits = Table.read(file)
    meta = lc_fits.meta
    dt = meta["DT"]

    ref = np.asanyarray(lc_fits["REF"].T, dtype=np.float64)
    ci = np.asanyarray(lc_fits["CI"].T, dtype=np.float64)

    if not counts_type:
        print(dt)
        ref *= dt
        ci *= dt

    return ref, ci, meta


def get_new_df(spectrum, n_bins):
    """
    Return the new df used to re-bin the spectrum.

    Parameters
    ----------
    spectrum : Powerspectrum or Crossspectrum class instance

    n_bins : int
        New bin size.

    Returns
    -------
    new_df : float

    """
    _, f_bin_edges, _ = binned_statistic(
        spectrum.freq, spectrum.power, statistic="mean", bins=n_bins
    )
    new_df = np.median(np.diff(f_bin_edges))
    return new_df


def ccf(cs_power, ps_rms, n_bins):
    """
    Return the normalised cross-correlation function of the cross spectrum. It
    is normalised using the average RMS of power spectrum.

    Parameters
    ----------
    cs_power : 1-d float array
        Power of cross spectrum.

    ps_rms : 1-d float array
        RMS of power spectrum.

    n_bins : int
        Number of buns.

    Returns
    -------
    ccf_real_norm : 1-d float array
        Real part of normalised ccf.
    """
    ccf = ifft(cs_power)  # inverse fast fourier transformation
    ccf_real = ccf.real  # real part of ccf
    ccf_real_norm = ccf_real * (2 / n_bins / ps_rms)  # normalisation
    return ccf_real_norm


def ccf_error(
    ref_counts, ci_counts_0, cs_res_model, rebin_log_factor, meta, ps_rms, filter_type="optimal"
):
    n_seg = meta["N_SEG"]
    n_seconds = meta["NSECONDS"]
    dt = meta["DT"]
    n_bins = meta["N_BINS"]

    seg_ref_counts = np.array(np.split(ref_counts, n_seg))
    seg_ci_counts = np.array(np.split(ci_counts_0, n_seg))
    seg_css = np.array([])
    seg_ccfs = np.array([])
    seg_times = np.arange(0, n_seconds, dt)  # light curve time bins

    for i in range(n_seg):  # for each segment
        # Creating cross spectrum
        seg_ci_lc = Lightcurve(seg_times, seg_ci_counts[i], dt=dt)  # CoI light curve
        seg_ref_lc = Lightcurve(seg_times, seg_ref_counts[i], dt=dt)  # reference band light curve
        seg_cs = Crossspectrum(
            data2=seg_ci_lc, data1=seg_ref_lc, norm="leahy", power_type="absolute"
        )  # cross spectrum
        seg_cs = seg_cs.rebin_log(rebin_log_factor)  # cross spectrum rebinning

        # applying filter
        if filter_type == "optimal":
            cs_filter = Optimal1D(cs_res_model)
            filter_freq = cs_filter(seg_cs.freq)
            filtered_seg_cs_power = filter_freq * np.abs(seg_cs.power)
        else:
            cs_filter = Window1D(cs_res_model)
            filter_freq = cs_filter(seg_cs.freq)
            filtered_seg_cs_power = filter_freq * np.abs(seg_cs.power)

        # calculating normalized ccf
        seg_ccf = ifft(filtered_seg_cs_power)  # inverse FFT
        seg_ccf_real = seg_ccf.real  # real part of ccf
        seg_ccf_real_norm = seg_ccf_real * (2 / n_bins / ps_rms)  # normalisation

        if i == 0:
            seg_css = np.hstack((seg_css, np.array(filtered_seg_cs_power)))
        else:
            seg_css = np.vstack((seg_css, np.array(filtered_seg_cs_power)))
        if i == 0:
            seg_ccfs = np.hstack((seg_ccfs, np.array(seg_ccf_real_norm)))
        else:
            seg_ccfs = np.vstack((seg_ccfs, np.array(seg_ccf_real_norm)))

    # ccf after taking avg
    avg_seg_css = np.average(seg_css, axis=0)  # average of cross spectrum
    avg_seg_ccf = ccf(avg_seg_css, ps_rms, n_bins)

    error = standard_error(seg_ccfs, avg_seg_ccf)
    return error, avg_seg_ccf


def _harmonic_bins(n_bin, dt, model):
    """
    Return the Fourier bins used to compare the phases of the two QPO harmonics.

    Parameters
    ----------
    n_bin : int
        Number of time bins in the light curve, or in each segment.

    dt : float
        Time resolution of the light curve.

    model : astropy.modeling.models class instance
        The model of the QPO. The first component is the fundamental.

    Returns
    -------
    idx_1, idx_2 : int
        Indices of the first and second harmonic in the FFT.
    """
    # find_nearest needs sorted frequencies: leave out the negative ones, which come last
    freq = np.fft.fftfreq(n_bin, d=dt)[: (n_bin + 1) // 2]
    fundamental = model[0].x_0.value
    _, idx = find_nearest(freq, fundamental)
    # The second harmonic must be at exactly twice the first bin, not at the bin nearest to its
    # centroid. In a segment of length T, a sine wave of frequency f has phase
    # phi + pi * (f * T - k) in the bin k, so with the bins q and l the phase difference is wrong
    # by pi * (l / 2 - q): this is pi / 2 if l = 2 * q + 1, and zero only if l = 2 * q.
    if idx < 1 or 2 * idx >= freq.size:
        raise ValueError(
            f"The QPO harmonics ({fundamental} and {2 * fundamental} Hz) must fall between zero "
            f"and the Nyquist frequency ({0.5 / dt} Hz), and the light curve or its segments "
            f"({n_bin * dt} s) must contain at least one cycle."
        )
    return idx, 2 * idx


def get_parameters(counts, dt, model):
    """
    Function to calculate mean count rate, phase offset and phase difference
    between the harmonics.

    Parameters
    ----------
    counts : np.array of ints or floats
        Counts in each time bin (not count rates), uniformly sampled and in time order.

    dt : float
        Time resolution of the light curve.

    model: astropy.modeling.models class instance
        The parametric model supposed to represent the data. For details
        see the astropy.modeling documentation. It assumes the first model
        is Lorentzian model fit at QPO component (fundamental) and the
        next Lorentzian model fit at the second harmonic.

    Returns
    -------
    mu : float
        Mean count rate of light curve, in counts per second.

    cap_phi_1 : float
        Phase offset of the first harmonic, in radians.

    cap_phi_2 : float
        Phase offset of the second harmonic, in radians.

    small_psi : float
        Phase difference between the first and second harmonics,
        ``cap_phi_2 / 2 - cap_phi_1``, in radians. It is only known modulo pi.

    Notes
    -----
    The counts are divided by ``dt`` before the calculation. This only changes ``mu``: the phases
    do not depend on the normalization of the light curve.

    The phase offsets are those of :func:`waveform`, where the harmonic ``j`` is
    ``cos(j * x - cap_phi_j)``, as in Ingram & van der Klis (2015).

    The first harmonic is measured in the Fourier bin nearest to the centroid of the first
    Lorentzian, and the second harmonic at exactly twice that frequency. The centroid of the
    second Lorentzian is not used: if the two frequencies are not one the double of the other,
    the phase difference depends on where the light curve starts.

    """
    x = counts / dt
    X = fft(x)  # fourier transform of count rate

    idx_0, idx_1 = _harmonic_bins(X.size, dt, model)

    dft_X_1 = X[idx_0]  # 1st harmonic
    dft_X_2 = X[idx_1]  # 2nd harmonic

    # The FFT gives cos(j * x + phase), but the harmonics in ``waveform`` are cos(j * x - Phi_j)
    cap_phi_1 = -np.angle(dft_X_1)
    cap_phi_2 = -np.angle(dft_X_2)

    mu = np.mean(x)
    small_psi = (cap_phi_2 / 2 - cap_phi_1) % np.pi

    return mu, cap_phi_1, cap_phi_2, small_psi


def waveform(x, mu, avg_sigma_1, avg_sigma_2, cap_phi_1, cap_phi_2):
    """
    Return the QPO waveform (periodic function of QPO phase).

    Parameters
    ----------
    x : np.array of ints or floats
        QPO phase, in radians.

    mu : float
        Mean count rate of light curve.

    avg_sigma_1 : float
        Average fractional rms of the first harmonic (e.g. 0.1 for 10%).

    avg_sigma_2 : float
        Average fractional rms of the second harmonic.

    cap_phi_1 : float
        Phase offset of the first harmonic, in radians.

    cap_phi_2 : float
        Phase offset of the second harmonic, in radians.

    Returns
    -------
    y : np.array
        QPO waveform, in the same units as ``mu``.

    Notes
    -----
    A sine wave with fractional rms ``sigma`` has a peak amplitude of ``sqrt(2) * sigma * mu``. The
    standard deviation of the waveform over a cycle, divided by ``mu``, is
    ``sqrt(avg_sigma_1**2 + avg_sigma_2**2)``.

    """
    y = mu * (
        1
        + np.sqrt(2)
        * (avg_sigma_1 * np.cos(x - cap_phi_1) + avg_sigma_2 * np.cos(2 * x - cap_phi_2))
    )
    return y


def psi_distance(avg_psi, psi):
    """
    Return the distance between array of phase differences of the segments
    and the mean phase difference.

    Phase differences between harmonics repeat every pi, so the distance is
    measured along the shortest way and is never larger than pi / 2.

    Parameters
    ----------
    avg_psi : float
        Mean phase difference between the first and second harmonics.

    psi: np.array of list of floats
        Phase difference of the segments.

    Returns
    -------
    dm : np.array

    """
    delta = np.abs(psi - avg_psi) % np.pi
    return np.minimum(delta, np.pi - delta)


def x_2_function(x, *args):
    """
    Function to minimise to find the average phase difference of the segments.
    """
    psi_m = np.array(args)
    X_2 = np.sum(psi_distance(x, psi_m) ** 2)
    return X_2


def _means_of_sorted_phases(delta, counts):
    """
    Return the means of phases that repeat every pi, for one or more samples.

    See :func:`_circular_mean` for the method.

    Parameters
    ----------
    delta : np.array
        Phases between -pi/2 and pi/2, sorted.

    counts : 2-d np.array of int
        How many times each phase appears (columns) in each sample (rows).

    Returns
    -------
    means : np.array
        Mean of each sample. It can be above pi/2.
    """
    n = np.sum(counts, axis=1, keepdims=True)
    weighted = counts * delta
    total = np.sum(weighted, axis=1, keepdims=True)
    # Number and sum of the phases before each cut, that are moved up by pi
    n_moved = np.cumsum(counts, axis=1) - counts
    sum_moved = np.cumsum(weighted, axis=1) - weighted

    means = (total + np.pi * n_moved) / n
    # Sum of the squared distances, without the sum of delta**2, which is the same for all cuts
    loss = 2 * np.pi * sum_moved + np.pi**2 * n_moved - n * means**2
    return means[np.arange(len(counts)), np.argmin(loss, axis=1)]


def _circular_mean(psi):
    """
    Return the mean of phase differences that repeat every pi.

    The mean is the value with the lowest sum of squared distances (:func:`x_2_function`), as in
    Ingram & van der Klis (2015). This sum can have many local minima, so a numerical search can
    stop at the wrong one. Instead, we try all the possible solutions: cut the circle between two
    phases, move the phases before the cut up by pi, and take the normal mean. The solution
    is the mean for the cut that gives the smallest variance. After sorting the
    phases, the sums for all cuts can be calculated in one go.

    Parameters
    ----------
    psi : array-like of floats
        Phase differences, in radians.

    Returns
    -------
    mean : float
        Mean phase difference, between 0 and pi. If more values are equally good, always the same
        one is returned.
    """
    psi = np.asanyarray(psi, dtype=float)
    if psi.size == 0 or not np.all(np.isfinite(psi)):
        raise ValueError("The mean phase difference needs at least one, and only finite phases")

    # Start from an approximate mean, to avoid rounding errors if all phases are very close
    center = np.angle(np.mean(np.exp(2j * psi))) / 2
    delta = np.sort((psi - center + np.pi / 2) % np.pi - np.pi / 2)

    mean = _means_of_sorted_phases(delta, np.ones((1, delta.size), dtype=int))[0]
    return (center + mean) % np.pi


def _circular_mean_error(psi, mean, n_bootstrap=1000):
    """
    Return the error on the mean of phase differences that repeat every pi.

    The usual error on the mean is too small if some phases are almost pi / 2 away from the mean:
    a small change of the mean makes them jump to the other side, and this moves the mean further.
    To include this effect, we calculate the mean of many random samples of the same phases
    (bootstrap), and take the scatter of these means.

    Parameters
    ----------
    psi : np.array of floats
        Phase differences, in radians.

    mean : float
        Their mean, from :func:`_circular_mean`.

    n_bootstrap : int, default 1000
        Number of random samples. If 0, return the usual error on the mean.

    Returns
    -------
    error : float
        Error on the mean, or NaN if there is only one phase.
    """
    n = psi.size
    if n < 2:
        return np.nan

    delta = np.sort((psi - mean + np.pi / 2) % np.pi - np.pi / 2)
    # If all phases are within pi / 2 of each other none can jump, and the usual error is right
    if n_bootstrap == 0 or delta[-1] - delta[0] < np.pi / 2:
        return np.sqrt(np.sum(delta**2) / (n * (n - 1)))

    # Always the same random numbers, so that the same data give the same error
    rng = np.random.default_rng(1234)
    sum_squares = 0
    n_left = n_bootstrap
    while n_left > 0:
        # A few samples at a time, to limit the memory
        n_samples = min(n_left, max(1, 200000 // n))
        n_left -= n_samples
        rows = np.arange(n_samples)[:, np.newaxis] * n
        drawn = rows + rng.integers(0, n, (n_samples, n))
        counts = np.bincount(drawn.ravel(), minlength=n_samples * n).reshape(n_samples, n)
        means = _means_of_sorted_phases(delta, counts)
        sum_squares += np.sum(psi_distance(0, means) ** 2)

    # The factor n / (n - 1) is the same as in the usual error
    return np.sqrt(sum_squares / n_bootstrap * n / (n - 1))


def _reference_segments(cs):
    """
    Iterate over the reference-band segments that were averaged in a cross spectrum.

    The segments are selected again with the function used to calculate the spectrum, and not
    from their number ``cs.m``, which does not tell where they start and changes with rebinning.

    Parameters
    ----------
    cs : Crossspectrum or AveragedCrossspectrum
        A cross spectrum made from two light curves, with the reference band in ``lc2``.

    Yields
    ------
    counts : np.array
        Counts per bin in the reference band, in one segment.
    """
    subject, reference = getattr(cs, "lc1", None), getattr(cs, "lc2", None)
    if not isinstance(subject, Lightcurve) or not isinstance(reference, Lightcurve):
        raise ValueError(
            "The phase difference between harmonics needs the light curves of the segments: "
            "please create the cross spectrum from two light curves, not from events or lists."
        )

    if not isinstance(cs, AveragedCrossspectrum):
        yield reference.counts
        return

    segments = [
        get_flux_iterable_from_segments(
            lc.time, np.asanyarray(cs.gti), cs.segment_size, dt=lc.dt, fluxes=lc.counts
        )
        for lc in (subject, reference)
    ]
    for subject_counts, counts in zip(*segments):
        # The cross spectrum leaves out the segments that are empty in either band
        if any(c is None or np.all(c == 0) for c in (subject_counts, counts)):
            continue
        yield counts


def get_mean_phase_difference(cs, model, *, n_bootstrap=1000):
    """
    Return the reference band's mean phase difference between harmonics.

    The phase difference is measured in each of the segments averaged in the cross spectrum.

    Parameters
    ----------
    cs : Crossspectrum
        A Crossspectrum instance made from two light curves, with the reference band in ``lc2``.

    model : astropy.modeling.models class instance
        The parametric model supposed to represent the data. For details
        see the astropy.modeling documentation. It assumes the first model
        is Lorentzian model fit at QPO component (fundamental) and the
        next Lorentzian model fit at the second harmonic.

    Other Parameters
    ----------------
    n_bootstrap : int, default 1000
        Number of random samples of the segments used to calculate the error (bootstrap). With 0, use
        the formula of Ingram & van der Klis (2015) instead (see Notes).

    Returns
    -------
    avg_psi : float
        Mean phase difference, between 0 and pi. It is the value with the lowest sum of squared
        distances from the phase differences of the segments (see :func:`x_2_function`).

    stddev : float
        Error on the mean, from the scatter of the segments. It is NaN if there is only one segment.

    Notes
    -----
    Ingram & van der Klis (2015) calculate the error as ``sqrt(S) / M``, where ``S`` is the sum of
    the squared distances of the ``M`` segments from the mean. With ``n_bootstrap=0`` we use
    ``sqrt(S / (M * (M - 1)))``, the same for many segments. This is too small if the phase
    differences scatter by more than about 0.5 radians, because they are only known modulo
    pi. In simulations with 600 segments, it is 2 times too small for a scatter of 0.85 radians, and
    almost 10 times for 1.2 radians, while the bootstrap error agrees with the real scatter within
    about 5%. With less than about 20 segments and a large scatter, also the bootstrap error is
    too small.

    The bootstrap assumes that the segments are independent of each other.
    """
    small_psis = np.array(
        [get_parameters(counts, cs.lc2.dt, model)[-1] for counts in _reference_segments(cs)]
    )
    avg_psi = _circular_mean(small_psis)
    stddev = _circular_mean_error(small_psis, avg_psi, n_bootstrap=n_bootstrap)

    return avg_psi, stddev


def get_phase_lag(cs, model, *, mean_phase_difference=None):
    """
    Return the phase offsets of the QPO harmonics in the subject band of a cross spectrum.

    They can be passed to :func:`waveform` to reconstruct the QPO waveform in this band.

    Parameters
    ----------
    cs : Crossspectrum
        A Crossspectrum instance with the band of interest as first input, and the reference band
        as second input. The reference band should not contain the photons of the band of interest.

    model: astropy.modeling.models class instance
        The parametric model supposed to represent the data. For details
        see the astropy.modeling documentation. It assumes the first model
        is Lorentzian model fit at QPO component (fundamental) and the
        next Lorentzian model fit at the second harmonic.

    Other Parameters
    ----------------
    mean_phase_difference : float, default None
        Mean phase difference between the harmonics, in radians, from
        :func:`get_mean_phase_difference`. By default, it is measured in the reference band of
        ``cs``. To compare the waveforms in different energy bands, measure it once
        in the full energy band, and use the same value for all bands. This is also faster.

    Returns
    -------
    cap_phi_1 : float
        Phase offset of the first harmonic, in radians.

    cap_phi_2 : float
        Phase offset of the second harmonic, in radians.

    small_psi : float
        Phase difference between the first and second harmonics, in radians.

    Notes
    -----
    The second harmonic uses the reference phase ``pi/2``, not the
    energy-dependent first-harmonic phase, following equation (3) of
    Ingram et al. (2016), which corrects equation (8) of Ingram & van der Klis (2015).
    With the corrected equation, a delay moves the waveform in time and does not change its shape.

    The lags are measured in the frequency bins nearest to the centroids of the two Lorentzians. They
    are positive if the band of interest comes after the reference band.

    References
    ----------
    Ingram & van der Klis 2015, MNRAS, 446, 3516

    Ingram et al. 2016, MNRAS, 461, 1967

    Examples
    --------
    We simulate a QPO at 2 Hz. In the hard band it comes 0.05 s later than in the soft band.

    >>> from stingray import Lightcurve, AveragedCrossspectrum
    >>> from astropy.modeling.models import Lorentz1D
    >>> dt = 1 / 64
    >>> time = (np.arange(64 * 64) + 0.5) * dt
    >>> phi_1, phi_2 = np.pi / 2, np.pi + 2 * 0.3  # The phase difference is 0.3
    >>> def qpo(t):
    ...     return waveform(2 * np.pi * 2 * t, 100, 0.1, 0.05, phi_1, phi_2)
    >>> soft = Lightcurve(time, qpo(time), dt=dt, gti=[[0, 64]])
    >>> hard = Lightcurve(time, qpo(time - 0.05), dt=dt, gti=[[0, 64]])
    >>> full = Lightcurve(time, soft.counts + hard.counts, dt=dt, gti=[[0, 64]])
    >>> model = Lorentz1D(x_0=2) + Lorentz1D(x_0=4)

    First, we measure the phase difference between harmonics in the full energy band:

    >>> cs_full = AveragedCrossspectrum(full, full, segment_size=8, silent=True)
    >>> psi, psi_err = get_mean_phase_difference(cs_full, model)

    Then, the phase offsets in the hard band, with the soft band as reference:

    >>> cs = AveragedCrossspectrum(hard, soft, segment_size=8, silent=True)
    >>> hard_phi_1, hard_phi_2, _ = get_phase_lag(cs, model, mean_phase_difference=psi)
    >>> assert np.isclose(hard_phi_1 - np.pi / 2, 2 * np.pi * 2 * 0.05)

    The waveform is the simulated one, delayed by 0.05 s:

    >>> t = np.arange(0, 0.5, 0.01)
    >>> measured = waveform(2 * np.pi * 2 * t, 100, 0.1, 0.05, hard_phi_1, hard_phi_2)
    >>> assert np.allclose(measured, qpo(t - 0.05))

    """
    x_0_0 = model[0].x_0.value
    x_0_1 = model[1].x_0.value

    _, idx_0 = find_nearest(cs.freq, x_0_0)
    _, idx_1 = find_nearest(cs.freq, x_0_1)

    C_E_1 = cs.power[idx_0]  # 1st harmonic
    C_E_2 = cs.power[idx_1]  # 2nd harmonic

    delta_E_1 = np.angle(C_E_1)
    delta_E_2 = np.angle(C_E_2)

    if mean_phase_difference is None:
        # The error is not used here, so skip the bootstrap
        mean_phase_difference, _ = get_mean_phase_difference(cs, model, n_bootstrap=0)

    reference_phase = np.pi / 2
    cap_phi_1 = reference_phase + delta_E_1
    cap_phi_2 = 2 * (reference_phase + mean_phase_difference) + delta_E_2

    return cap_phi_1, cap_phi_2, mean_phase_difference


def compute_rms(spectrum, model, criteria="all"):
    """
    Return the rms of a model of the power spectrum, in a given frequency range.

    The rms is the square root of the area below the model: the sum of the model at the frequencies of
    the spectrum, multiplied by the frequency resolution ``spectrum.df``.

    Parameters
    ----------
    spectrum : Powerspectrum or Crossspectrum class instance
        Only its frequencies are used, not its powers.

    model: astropy.modeling.models class instance
        The parametric model supposed to represent the data. For details
        see the astropy.modeling documentation. All its components are added up, so leave out
        the noise level and the components that are not part of the signal.

    criteria : str, optional, default "all"
        The frequencies to use:

        - ``"all"``: all the frequencies of the spectrum;
        - ``"posfreq"`` or ``"optimal"``: only the positive frequencies;
        - ``"window"``: only the frequencies closer than half of the full width at half maximum
          (FWHM) to the centroid of the first component, which must be a Lorentzian.

    Returns
    -------
    rms : float
        The rms, in the units of the model. It is the fractional rms, as needed by
        :func:`waveform`, if the model was fitted to a spectrum with ``norm="frac"`` that only has
        positive frequencies.

    Notes
    -----
    The ``amplitude`` of a Lorentzian is the power at its peak, not its rms. The area of the full
    Lorentzian is ``pi / 2 * amplitude * fwhm``, and half of it is within the FWHM. Therefore,
    the rms from ``"window"`` is lower than the total one, by a factor ``sqrt(2)`` if the peak is
    narrow and well sampled. Published values can use either convention: check which one before comparing.

    """

    if criteria == "all":
        model_output = model(spectrum.freq)
    elif criteria == "posfreq" or criteria == "optimal":
        model_output = model(spectrum.freq[spectrum.freq > 0])
    elif criteria == "window":
        model_output = model(spectrum.freq)
        assert isinstance(model[0], Lorentz1D)
        x_0 = model[0].x_0.value
        fwhm = model[0].fwhm.value
        for i in range(len(spectrum.freq)):
            if np.abs(spectrum.freq[i] - x_0) >= (fwhm / 2):
                model_output[i] = 0
    else:
        raise ValueError("Incorrect frequency selection criteria.")

    rms = np.sqrt(np.sum(model_output * spectrum.df)).mean()

    return rms
