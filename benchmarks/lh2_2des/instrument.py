"""Keil linear registration and third-order, phase-matched, finite-pulse readout."""

from itertools import permutations

import numpy as np
from scipy.fft import next_fast_len
from scipy.integrate import cumulative_trapezoid

from .models import CM_TO_RAD_FS, DATA_DIR


def pulse_field(tail):
    """Relative transform-limited field versus optical wavenumber (cm⁻¹)."""
    data = np.loadtxt(DATA_DIR / 'keil_pulse_in_band.csv', delimiter=',', skiprows=1)[::-1]
    w, a = data[:, 1], np.sqrt(data[:, 2])
    if tail not in ('taper', 'hard'):
        raise ValueError('Use taper or hard as the NOPA continuation.')

    def field(x):
        y = np.interp(x, w, a)
        distance = np.maximum(w[0] - x, x - w[-1])
        if tail == 'hard':
            return y * (distance <= 0)
        return y * (0.5 + 0.5 * np.cos(np.pi * np.clip(distance / 652.0, 0, 1)))

    return field


def measured_linear(temp_k):
    """Native independent warm absorption or cold local-oscillator absorption."""
    warm = temp_k == 293
    name = 'keil_absorption_293K_spectrometer.csv' if warm else 'keil_absorption_local_oscillator.csv'
    data = np.loadtxt(DATA_DIR / name, delimiter=',', skiprows=1)
    w, y = (data[:, 1], data[:, 2]) if warm else (data[:, 0], data[:, 1])
    order = np.argsort(w)
    return name, w[order], y[order]


def linear_spectrum(t, corr, frame, freq, pixel, fwhm_cm):
    """Causal absorption on specified optical frequencies, averaged over each native pixel."""
    t, freq = np.asarray(t), np.asarray(freq)
    window = np.exp(-0.5 * (fwhm_cm * CM_TO_RAD_FS * t / 2.354820045) ** 2)
    window[0] *= 0.5
    pixels = np.sinc(np.asarray(pixel)[..., None] * CM_TO_RAD_FS * t / (2 * np.pi))
    return freq * t[1] * ((np.exp(1j * CM_TO_RAD_FS * np.outer(freq-frame, t)) * pixels) @ (corr * window)).real


def linear_origin(t, corr, frame, temp_k, fwhm_cm=0.0, band=None, *, require_b800=True):
    """Locate the material bands and register B800 to its native measured linear peak."""
    t = np.asarray(t)
    if len(t) < 3 or t[0] != 0 or not np.allclose(np.diff(t), t[1]):
        raise ValueError('Linear calibration requires a uniform causal time record.')
    h = np.loadtxt(DATA_DIR / f'H_vertical_{temp_k}K.csv', delimiter=',', skiprows=1)[:, 1:]
    sites = np.genfromtxt(DATA_DIR / 'sites.csv', names=True, delimiter=',', dtype=None, encoding='utf8')
    mu = np.column_stack([sites[f'dipole_{a}_source_units'] for a in 'xyz'])
    eig, u = np.linalg.eigh(h)
    strength = ((u.T @ mu) ** 2).sum(axis=1)
    blue_mask = (u[1::3] ** 2).sum(axis=0) > 0.5
    red, blue = [eig[np.argmax(np.where(mask, strength, -1))] for mask in (~blue_mask, blue_mask)]
    radius = (blue-red)/2
    source, native, measured = measured_linear(temp_k)
    pixels = np.gradient(native)
    nyquist = np.pi / (CM_TO_RAD_FS * t[1])
    result = dict(measurement_source=source, additional_fwhm_cm=fwhm_cm)
    for name, search, region in [('B800', band if band is not None else (blue-radius, blue+radius), (12050., 12850.)),
                                 ('B850', (red-radius, red+radius), (11000., 12050.))]:
        if not (frame-nyquist < search[0] < search[1] < frame+nyquist) or fwhm_cm < 0:
            raise ValueError(f'{name} band or linewidth outside the supported linear spectrum.')
        index = int(np.argmax(np.where((native >= region[0]) & (native <= region[1]), measured, -np.inf)))
        result['measured_'+name+'_cm'] = float(native[index])
        freq = np.arange(np.ceil(search[0]), search[1]+0.5, 1.0)
        line = linear_spectrum(t, corr, frame, freq, pixels[index], fwhm_cm)
        peak = int(np.argmax(line))
        resolved = peak not in (0, len(freq)-1) and line[peak] > 0
        if not resolved and name == 'B800' and require_b800:
            raise ValueError('The linear B800 maximum is unresolved inside the declared band.')
        if resolved:
            curvature = line[peak-1] - 2*line[peak] + line[peak+1]
            offset = 0.5*(line[peak-1]-line[peak+1])/curvature
            result['predicted_'+name+'_cm'] = float(freq[peak]+offset)
            if name == 'B850':
                result['predicted_B850_height'] = float(line[peak]-0.5*curvature*offset**2)
                result['b850_search_band_cm'] = list(search)
                result['b850_pixel_cm'] = float(pixels[index])
        else:
            result['predicted_'+name+'_cm'] = None
        if name == 'B800':
            result.update(delta_cm=float(native[index]-result['predicted_B800_cm']) if resolved else None,
                          native_pixel_cm=float(pixels[index]), model_band_cm=list(search))
    result['measured_gap_cm'] = result['measured_B800_cm'] - result['measured_B850_cm']
    if result['predicted_B850_cm'] is not None and result['predicted_B800_cm'] is not None:
        result['predicted_gap_cm'] = result['predicted_B800_cm'] - result['predicted_B850_cm']
    return result


def _resolution_axis(native, fwhm):
    """Quadrature matrix for a Gaussian line spread, sampled past both native boundaries."""
    if fwhm == 0:
        return native, np.eye(len(native))
    if fwhm < 0:
        raise ValueError('Spectral resolution FWHM must be nonnegative.')
    sigma = fwhm / 2.354820045
    step = min(sigma / 2, np.min(np.diff(native)))
    grid = np.arange(native.min() - 5 * sigma, native.max() + 5 * sigma + step, step)
    weights = np.exp(-0.5 * ((native[:, None] - grid) / sigma) ** 2)
    return grid, weights / weights.sum(axis=1, keepdims=True)


def material_spectrum(t1, t2, t3, responses, frame, pump, waiting, probe, *, tail, resolution=(33.0, 55.0)):
    """Convolve one ensemble member with three ordered fields and the local oscillator.

    Responses contain the signed sums of rephasing and nonrephasing pathways, respectively.
    Input intervals are causal. In mixed frequency space the four field frequencies
    are ν₁, ν₁±Ω, ν₃−Ω, ν₃, where Ω is conjugate to the population interval.
    The opposite second-pulse signs distinguish rephasing from nonrephasing.
    """
    t1, t2, t3, waiting = map(np.asarray, (t1, t2, t3, waiting))
    if not len(waiting) or min(waiting) < 0 or max(waiting) > t2[-1]:
        raise ValueError('Requested delays lie outside the material trajectory.')
    for ts in (t1, t3):
        if len(ts) < 2 or ts[0] != 0 or not np.allclose(np.diff(ts), ts[1]):
            raise ValueError('Spectroscopy requires uniformly sampled positive coherence windows.')
    w1, broad1 = _resolution_axis(pump, resolution[0])
    w3, broad3 = _resolution_axis(probe, resolution[1])
    for w, ts in ((w1, t1), (w3, t3)):
        if max(abs(w - frame)) >= np.pi / (CM_TO_RAD_FS * ts[1]):
            raise ValueError('Material sampling aliases the measurement window. Reduce the saved stride.')
    if tail != 'impulsive':
        if len(t2) < 3 or t2[0] != 0 or not np.allclose(np.diff(t2), t2[1]):
            raise ValueError('Finite fields need a uniform material waiting grid starting at zero.')
        field = pulse_field(tail)
        nw = next_fast_len(2 * len(t2))
        omega = 2 * np.pi * np.fft.fftfreq(nw, d=t2[1]) / CM_TO_RAD_FS
        time_projection = np.exp(-1j * CM_TO_RAD_FS * np.outer(omega, waiting)) / nw
        # Populations beyond the positive-time record are assumed zero. Extend the record
        # past the last scored point and test pulse-tail and waiting-grid convergence.
    elif not np.all(np.isin(waiting, t2)):
        raise ValueError('Impulsive comparison needs exact native waiting delays.')
    integral3 = np.exp(1j * CM_TO_RAD_FS * np.outer(t3, w3 - frame)) * t3[1]
    integral3[0] *= 0.5
    signal = np.zeros((len(pump), len(waiting), len(probe)))
    for sign, response in zip((-1, 1), responses, strict=True):
        d1 = np.exp(1j * sign * CM_TO_RAD_FS * np.outer(w1 - frame, t1)) * t1[1]
        d1[:, 0] *= 0.5
        for a in range(0, len(w1), 4):
            sl = slice(a, a + 4)
            tmp = (d1[sl] @ response.reshape(len(t1), -1)).reshape(-1, len(t2), len(t3)) @ integral3
            if tail == 'impulsive':
                observed = tmp[:, np.searchsorted(t2, waiting), :].real
            else:
                # fft^-1 implements +iΩt in the material transform. Half-weight the causal origin.
                tmp[:, 0] *= 0.5
                mixed = np.fft.ifft(tmp, n=nw, axis=1) * nw
                pump_pair = field(w1[sl, None]) * field(w1[sl, None] - sign * omega)
                probe_pair = field(w3) * field(w3[None, :] - omega[:, None])
                if np.any(
                    pump_pair[:, nw // 2 - 1 : nw // 2 + 1, None] * probe_pair[nw // 2 - 1 : nw // 2 + 1] > 1e-6
                ):
                    raise ValueError('Waiting sampling aliases the spectral pulse product. Reduce dt₂.')
                mixed *= pump_pair[..., None] * probe_pair
                observed = (mixed.transpose(0, 2, 1) @ time_projection).transpose(0, 2, 1).real
            signal += np.einsum('ia,atj->itj', broad1[:, sl], observed @ broad3.T, optimize=True)
    return signal


def overlap_control(h, mu, frame, tail, *, delays=(40.0, 20.0, 20.0), dt=0.5, margin=480.0):
    """Heterodyne a driven hard-core electronic dimer, resolving all six field orderings.

    Evaluate the third-order Dyson terms by nested causal integration in the
    interaction picture. The control isolates pulse overlap for this dimer.
    """
    if h.shape != (2, 2) or mu.shape != (2,):
        raise ValueError('The overlap control needs a dimer and one real projected dipole per pigment.')
    centers = np.r_[0.0, np.cumsum(delays)]
    t = np.arange(-margin, centers[-1] + margin + dt / 2, dt)
    freq = np.arange(10000.0, 14001.0, 4.0)
    electric = pulse_field(tail)(freq)

    def envelope(center):
        return np.trapezoid(
            electric[:, None] * np.exp(-1j * CM_TO_RAD_FS * np.outer(freq - frame, t - center)), freq, axis=0
        )

    envelopes = [envelope(tj) for tj in centers]
    electronic = np.zeros((4, 4))
    electronic[1:3, 1:3] = h - np.eye(2) * frame
    electronic[3, 3] = np.trace(h) - 2 * frame
    energy, v = np.linalg.eigh(electronic)
    raising = np.zeros_like(electronic)
    raising[1:3, 0], raising[3, 1:3] = mu, mu[::-1]
    phase = np.exp(1j * CM_TO_RAD_FS * t[:, None, None] * (energy[:, None] - energy))
    up = phase * (v.T @ raising @ v)
    down = up.conj().transpose(0, 2, 1)
    ground = np.outer(v[0], v[0])
    results = {}
    for label, negative in (('rephasing', 0), ('nonrephasing', 1)):
        values = {}
        for row in permutations(range(3)):
            state = ground
            for j in row:
                op = down if j == negative else up
                e = envelopes[j].conj() if j == negative else envelopes[j]
                state = cumulative_trapezoid(
                    e[:, None, None] * (op @ state - state @ op), t, axis=0, initial=0.0
                )
            p = np.einsum('tij,tji->t', down, state)
            values[row] = np.trapezoid(p * envelopes[3].conj(), t)
        total, ordered = sum(values.values()), values[0, 1, 2]
        pump_exchange = values[1, 0, 2]
        early_probe = total - ordered - pump_exchange
        results[label] = dict(
            ordered=[ordered.real, ordered.imag],
            all_orders=[total.real, total.imag],
            exchanged_pumps=[pump_exchange.real, pump_exchange.imag],
            probe_before_second_pump=[early_probe.real, early_probe.imag],
            early_probe_relative_to_all_orders=float(abs(early_probe) / abs(total)) if total else None,
            omitted_over_sum_abs=float(abs(total - ordered) / sum(abs(z) for z in values.values())),
            relative_to_all_orders=float(abs(total - ordered) / abs(total)) if total else None,
        )
    return results
