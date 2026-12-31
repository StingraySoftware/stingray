import warnings

import numpy as np

__all__ = [
    "fftfit",
]


def _find_delay_with_ccf(amp, pha):
    """Measure a phase shift between pulsed profile and template.

    Let P = F(p), S = F(t), where p and t are the pulse profile and the
    template and F indicates the Fourier transform
    The shift between p and t is then given by the maximum of the
    cross-correlation function.
    Here we use a quick-and-dirty algorithm, that works for pulse profiles but
    is not very general (does not substitute ``CrossCorrelation``).
    In particular, we only use part of the frequencies in the input product of
    Fourier Transforms.

    Input
    -----
    amp: array of floats
        Absolute value of the product between the Fourier transform of the
        pulse profile and of the template (|P S|)

    pha: array of floats
        Difference between the angles of P and S

    Output
    ------
    shift: float
        Phase shift between pulse profile and template (interval -0.5 -- 0.5)
    """
    nh = 32
    nprof = nh * 2
    ccf_inv = np.zeros(64, dtype=complex)
    # Use at most 15 harmonics, and only those below the Nyquist frequency of the profile. The
    # negative frequencies are not needed, because only the real part is used below.
    nharm = min(nh // 2, (len(amp) - 1) // 2 + 1)
    ccf_inv[:nharm] = amp[:nharm] * np.cos(pha[:nharm]) + 1.0j * amp[:nharm] * np.sin(pha[:nharm])
    ccf = np.fft.ifft(ccf_inv)

    imax = np.argmax(ccf.real)
    shift = normalize_phase_0d5(imax / nprof)

    return shift


def best_phase_func(tau, amp, pha, ngood=20):
    """Function to minimize for FFTFIT (Taylor 1992), eqn. A7.

    Input
    -----
    tau: float
        Trial phase shift
    amp: array of floats
        Absolute value of the product between the Fourier transform of the
        pulse profile and of the template (|P S|)
    pha: array of floats
        Difference between the angles of P and S

    Results
    -------
    res: float
        Result of the function
    """
    good = slice(1, ngood + 1)
    idx = np.arange(1, ngood + 1, dtype=int)
    res = np.sum(idx * amp[good] * np.sin(-pha[good] + TWOPI * idx * tau))
    return res


TWOPI = 2 * np.pi


def _looks_like_counts(prof):
    """Check if a profile can be made of photon counts: non-negative integers, not all zero.

    Examples
    --------
    >>> assert _looks_like_counts([0.0, 2.0, 5.0])
    >>> assert not _looks_like_counts([0.5, 2.0, 5.0])
    >>> assert not _looks_like_counts([-1, 2, 5])
    """
    prof = np.asarray(prof, dtype=float)
    counts = np.rint(prof)
    return bool(np.all(np.abs(prof - counts) < 1e-6) and np.all(counts >= 0) and np.any(counts > 0))


def _shifted_harmonics(template_ft, shift, harmonics, nbin, derivative=False):
    """Some harmonics of the template, shifted in phase, or their derivative by the shift.

    Input
    -----
    template_ft: array of complex
        Fourier transform of the template
    shift: float
        Phase shift
    harmonics: array of int
        Harmonics to use, from 1 to less than ``nbin / 2``
    nbin: int
        Number of bins of the profile
    derivative: bool
        Return the derivative with respect to ``shift``

    Output
    ------
    prof: array of floats
        The shifted template, or its derivative, in each bin
    """
    new_ft = np.zeros(nbin // 2 + 1, dtype=complex)
    new_ft[harmonics] = template_ft[harmonics] * np.exp(-1j * TWOPI * harmonics * shift)
    if derivative:
        new_ft[harmonics] *= -1j * TWOPI * harmonics
    return np.fft.irfft(new_ft, nbin)


def fftfit(prof, template, sigma=None):
    """Align a template to a pulse profile.

    The phase is calculated with the FFTFIT method (Taylor 1992). The errors take into account
    that the noise can be different in each bin: with photon counts, it is larger on the peak.

    If ``sigma`` is not given, and all the values of the profile are non-negative integers, they
    are considered photon counts, with Poisson errors. If they are not integers, the noise is
    measured from the scatter of the profile around the best-fit pulse, and it is considered the
    same in all bins. This is not right for photon counts that were normalized, or corrected for
    the exposure or the background: if the pulse has a sharp peak, the errors can be too small by a
    factor 2. Use ``sigma`` in these cases.

    If the amplitude is less than 3 times its error, there is no significant pulse, and any phase
    would be random. In this case the phase and its error are NaN, and there is a warning. The same
    happens for a few pulses just above this limit, if the fit finds no solution.

    Parameters
    ----------
    prof : array
        The pulse profile
    template : array, default None
        The template of the pulse used to perform the TOA calculation. If None,
        a simple sinusoid is used

    Other parameters
    ----------------
    sigma : float or array, default None
        Error on the profile, for each bin or the same for all bins

    Returns
    -------
    mean_amp, std_amp : floats
        Mean and standard deviation of the amplitude
    mean_phase, std_phase : floats
        Mean and standard deviation of the phase. NaN if there is no clear pulse
    """
    from scipy.optimize import brentq

    prof = np.asarray(prof, dtype=float)
    if sigma is not None:
        sigma = np.asarray(sigma, dtype=float)
        if sigma.shape not in [(), prof.shape]:
            raise ValueError("sigma must be a number, or have the same size as the profile")
        if not np.all(np.isfinite(sigma)) or np.any(sigma < 0):
            raise ValueError("The values of sigma must be finite and not negative")
        bin_variance = np.broadcast_to(sigma**2, prof.shape)
    elif _looks_like_counts(prof):
        bin_variance = prof
    else:
        bin_variance = None

    # Subtract mean
    prof = prof - np.mean(prof)
    nbin = len(prof)
    if nbin < 3:
        raise ValueError("The profile must have at least 3 bins")

    template = template - np.mean(template)

    # Calculate the Fourier transforms of template and profile
    temp_ft = np.fft.fft(template)
    prof_ft = np.fft.fft(prof)
    freq = np.fft.fftfreq(prof.size)

    # Make sure all frequencies are real
    good = freq == freq

    # Calculate modulus and angle of the Fourier transforms above
    P = np.abs(prof_ft[good])
    theta = np.angle(prof_ft[good])
    S = np.abs(temp_ft[good])
    phi = np.angle(temp_ft[good])

    # Check that the absolute values make sense
    assert np.allclose(temp_ft[good], S * np.exp(1.0j * phi))
    assert np.allclose(prof_ft[good], P * np.exp(1.0j * theta))

    # Calculate phase shift with the cross-correlation function
    amp = P * S
    pha = theta - phi
    dph_ccf = _find_delay_with_ccf(amp, pha)

    mean = np.mean(amp)
    # Only the harmonics below the Nyquist frequency are independent
    ngood = min(np.count_nonzero(amp >= mean), (nbin - 1) // 2)

    # Now minimize the chi squared by minimizing the following function.
    # We start from the phase calculated above.
    def func_to_minimize(tau):
        return best_phase_func(-tau, amp, pha, ngood=ngood)

    start_val = dph_ccf
    start_sign = np.sign(func_to_minimize(start_val))

    # We find the interval of phases for which func_to_minimize is monotonic
    # around the approximate solution. With few bins, a step of one bin would be too long.
    step = 1 / max(nbin, 32)
    count_down = 0
    count_up = 0
    trial_val_up = start_val
    trial_val_down = start_val
    best_dph = start_val
    # If the function is zero, we are already there, or the profile is flat
    while start_sign != 0:
        if np.sign(func_to_minimize(trial_val_up)) != start_sign:
            best_dph = trial_val_up
            break
        if np.sign(func_to_minimize(trial_val_down)) != start_sign:
            best_dph = trial_val_down
            break
        trial_val_down -= step
        count_down += 1
        trial_val_up += step
        count_up += 1

    a, b = best_dph - 2 * step, best_dph + 2 * step

    # Finally, we use the BRENTQ method to find the best estimate of tau in the
    # interval around the approximate solution. Without a clear pulse, there might be no
    # solution there: then we only use the approximate one to estimate the amplitude.
    has_solution = np.sign(func_to_minimize(a)) != np.sign(func_to_minimize(b))
    shift = brentq(func_to_minimize, a, b) if has_solution else start_val
    shift = normalize_phase_0d5(shift)

    # Best-fit amplitude: least-squares fit of the shifted template (Taylor 1992, eqn. A8)
    idx = np.arange(1, ngood + 1)
    cos_term = amp[idx] * np.cos(pha[idx] + TWOPI * idx * shift)
    sum_s2 = np.sum(S[idx] ** 2)
    b = np.sum(cos_term) / sum_s2

    if bin_variance is None:
        # Three parameters were fitted: mean, amplitude and phase
        all_harmonics = np.arange(1, (nbin - 1) // 2 + 1)
        residuals = prof - b * _shifted_harmonics(temp_ft, shift, all_harmonics, nbin)
        bin_variance = np.full(nbin, np.sum(residuals**2) / max(nbin - 3, 1))

    # Taylor's errors (eqns. A10--11) are only valid if the noise is the same in all bins.
    # Here we propagate the variance of each bin instead. The amplitude is a sum of the bins of
    # the profile, multiplied by the shifted template. The phase is where the derivative of this
    # sum is zero, so its error is the error on the derivative divided by the second derivative.
    pulse = _shifted_harmonics(temp_ft, shift, idx, nbin)
    std_b = np.sqrt(np.sum(bin_variance * pulse**2)) / (2 / nbin * sum_s2)

    # In noise, the phase is random and its error is much too small: do not return them
    if not has_solution or not b > 3 * std_b:
        warnings.warn("No clear pulse in the profile: the phase is not defined")
        return b, std_b, np.nan, np.nan

    slope = _shifted_harmonics(temp_ft, shift, idx, nbin, derivative=True)
    second_derivative = 2 / nbin * TWOPI**2 * np.sum(idx**2 * cos_term)
    std_shift = np.sqrt(np.sum(bin_variance * slope**2)) / np.abs(second_derivative)

    return b, std_b, shift, std_shift


def normalize_phase_0d5(phase):
    """Normalize phase between -0.5 and 0.5

    Examples
    --------
    >>> normalize_phase_0d5(0.5)
    0.5
    >>> normalize_phase_0d5(-0.5)
    0.5
    >>> normalize_phase_0d5(4.25)
    0.25
    >>> normalize_phase_0d5(-3.25)
    -0.25
    """
    while phase > 0.5:
        phase -= 1
    while phase <= -0.5:
        phase += 1
    return phase
