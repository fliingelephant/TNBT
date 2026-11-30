"""Fixed experimental comparisons for gas-phase pyrazine. Photon energies are in eV."""
import argparse
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).with_name("data")
ENERGIES = np.array([395.3, 396.4], dtype=np.float64)
DELAYS = np.arange(-40., 141., 10.)
HC_EV_NM = 1239.8419843320026
EV_J = 1.602176634e-19
HBAR_EV_FS = 0.6582119569509067


def first_bright_peak(energies, signal):
    """Interpolate the calculated first bright gas-phase N-edge maximum."""
    window = np.flatnonzero((energies >= 401.) & (energies <= 404.))
    peak = window[np.argmax(signal[window])]
    if peak in (window[0], window[-1]):
        raise ValueError("Static bright maximum lies on the edge of its search interval.")
    a, b, c = signal[peak-1:peak+2]
    return float(energies[peak] + .5 * (energies[1] - energies[0]) * (a-c)/(a-2*b+c))


def measured_lineouts():
    """Return two bands on the original delay grid, with between-scan standard deviations."""
    table = np.genfromtxt(DATA / "chang_gas_nitrogen_lineouts.tsv", names=True,
                          delimiter="\t", dtype=None, encoding="utf8")
    records = []
    for energy in ENERGIES:
        band = np.sort(table[table["energy_eV"] == energy], order="delay_fs")
        np.testing.assert_array_equal(band["delay_fs"], DELAYS)
        records.append([band["differential_OD"], band["between_scan_SD_OD"]])
    means, scatter = np.moveaxis(records, 1, 0)
    return means, scatter


def joint_score(prediction, reference):
    """Score (energy, delay) arrays. Keep a single intensity ratio across both bands."""
    p, r = (np.asarray(x, dtype=np.float64) for x in (prediction, reference))
    if (p.shape != (2, len(DELAYS)) or r.shape != p.shape
            or not np.isfinite(p).all() or not np.isfinite(r).all()):
        raise ValueError("Supply two finite bands on the nineteen-point measurement grid.")
    baseline = DELAYS <= -30
    scored = DELAYS >= 30
    p0, r0 = p[:, baseline].mean(axis=1), r[:, baseline].mean(axis=1)
    p = (p - p0[:, None])[:, scored]
    r = (r - r0[:, None])[:, scored]
    pn, rn = np.linalg.norm(p), np.linalg.norm(r)
    if min(pn, rn) == 0:
        raise ValueError("A zero joint signal has no normalized shape.")
    p_unit, r_unit = p / pn, r / rn
    error = p_unit - r_unit
    return dict(prediction_baseline=p0.tolist(), reference_baseline=r0.tolist(),
                prediction_norm=float(pn), reference_norm=float(rn),
                rms=float(np.sqrt(np.mean(error**2))), maximum=float(np.max(np.abs(error))),
                scored_delays_fs=DELAYS[scored].tolist(),
                prediction_unit=p_unit.tolist(), reference_unit=r_unit.tolist(),
                prediction_contrast=(p_unit[1] - p_unit[0]).tolist(),
                reference_contrast=(r_unit[1] - r_unit[0]).tolist())


def gas_components(xx, xz, yx, yz, angle_deg):
    """Exact fourth-rank isotropic average for the four allowed molecular-axis pairs."""
    cos2 = np.cos(np.deg2rad(angle_deg))**2
    return ((1 + 2*cos2)*xx + (2 - cos2)*(xz + yx + yz))/15


def experimental_controls():
    measured, sd = measured_lineouts()
    check = joint_score(measured, measured)
    static = np.genfromtxt(DATA / "chang_gas_static_Nedge.tsv", delimiter="\t", names=True)
    preedge = static[(static["photon_energy_eV"] >= 397.) & (static["photon_energy_eV"] <= 400.)]
    uv = np.genfromtxt(DATA / "independent_gas_UV_absorption.tsv", delimiter="\t", names=True)
    centre = HC_EV_NM / 266
    intensity_fwhm_fs = 30.
    bandwidth = 4 * np.log(2.) * HBAR_EV_FS / intensity_fwhm_fs
    fluence_j_cm2 = 1e11 * (intensity_fwhm_fs * 1e-15) * np.sqrt(np.pi/(4*np.log(2.)))
    # Integrate the photon-number spectrum on an energy grid resolving the Gaussian.
    energy = np.linspace(centre-5*bandwidth, centre+5*bandwidth, 2001)
    distribution = np.exp(-4*np.log(2.)*((energy-centre)/bandwidth)**2)
    distribution /= np.trapezoid(distribution, energy)
    records = []
    for temp in np.unique(uv["temperature_K"]):
        band = uv[uv["temperature_K"] == temp]
        order = np.argsort(HC_EV_NM / band["wavelength_nm"])
        cross = np.interp(energy, (HC_EV_NM/band["wavelength_nm"])[order],
                          band["sigma_cm2_per_molecule"][order])
        bright = band[(band["wavelength_nm"] >= 250.) & (band["wavelength_nm"] <= 280.)]
        records.append(dict(temperature_K=float(temp),
                            bright_max_nm=float(bright["wavelength_nm"][bright["sigma_cm2_per_molecule"].argmax()]),
                            pump_weighted_cm2=float(np.trapezoid(distribution*cross, energy)),
                            beam_centre_excitation=float(fluence_j_cm2/EV_J *
                                                         np.trapezoid(distribution*cross/energy, energy))))
    return dict(band_energies_eV=ENERGIES.tolist(), all_delays_fs=DELAYS.tolist(),
                baseline_OD=check["reference_baseline"], joint_L2_OD=check["reference_norm"],
                contrast_at_90_fs=check["reference_contrast"][6],
                normalized_between_scan_sd_rms=float(np.sqrt(np.mean(sd[:, DELAYS >= 30]**2)) /
                                                     check["reference_norm"]),
                static_peak_eV=float(preedge["photon_energy_eV"][preedge["pump_off_OD"].argmax()]),
                transform_limited_pump_fwhm_eV=float(bandwidth), uv=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, help="TSV columns delay_fs, band395, band396")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prediction:
        lineouts = np.genfromtxt(args.prediction, delimiter="\t", names=True)
        lineouts.sort(order="delay_fs")
        np.testing.assert_array_equal(lineouts["delay_fs"], DELAYS)
        result = joint_score(np.stack([lineouts["band395"], lineouts["band396"]]), measured_lineouts()[0])
    else:
        result = experimental_controls()
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
