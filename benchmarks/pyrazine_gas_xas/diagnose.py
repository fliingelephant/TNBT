"""Resolve the two XAS markers and compare guided cuts with the dense thermal reference."""
import argparse
import json
from pathlib import Path

import numpy as np

from .analyze import COLORS, Figure, curve
from .assemble import correlations
from .score import DELAYS, ENERGIES, gas_components, joint_score, measured_lineouts
from tnbt.vibronic_response import spectral_kernel


ANGLES = {"parallel": 0., "perpendicular": 90., "magic": np.rad2deg(np.arccos(1 / np.sqrt(3.)))}
CHANNELS = ("x/C1 bleach", "x/C2 S3", "z/C1 S1+S4", "z/C2 S2")
SCORED = DELAYS >= 30.
WINDOW = np.round(np.arange(393., 400.401, .01), 2)


def values(data, energy, stride=1):
    lag = data["lag_fs"][::stride]
    kernel = spectral_kernel(energy, lag, float(data["frame_eV"]), shift_eV=float(data["shift_eV"]),
                             fwhm_eV=.4, lifetime_fs=8.)
    return (data["correlation"][..., ::stride] @ kernel.T).real


def corrected(signal):
    """Subtract the negative-delay baseline. Time and energy are the last two axes."""
    baseline = signal[..., DELAYS <= -30., :].mean(axis=-2, keepdims=True)
    return (signal - baseline)[..., SCORED, :]


def orientation(parts, angle):
    x, y = parts.sum(axis=2)
    return gas_components(x[0], x[1], y[0], y[1], angle)


def relative(delta, reference):
    return float(np.linalg.norm(delta) / np.linalg.norm(reference))


def error_components(delta, angle):
    """Signed projections sum to one, preserving cancellation between optical channels."""
    total = corrected(orientation(delta, angle))
    norm2 = np.vdot(total, total).real
    terms = {}
    for pump, probe, core in np.ndindex(delta.shape[:3]):
        part = np.zeros_like(delta)
        part[pump, probe, core] = delta[pump, probe, core]
        error = corrected(orientation(part, angle))
        label = "xy"[pump] + "/" + CHANNELS[2 * probe + core]
        terms[label] = dict(error_norm_over_total=relative(error, total),
                            signed_projection=float(np.vdot(error, total).real / norm2))
    return terms


def molecular(data, figure_path):
    np.testing.assert_array_equal(data["delay_fs"], DELAYS)
    populations = data["excited_populations"]
    origin = data["correlation"][..., 0]
    # The two z transitions into C1 reach orthogonal core states at zero lag.
    expected = np.stack((.10**2 * data["ground_order_two"], .03**2 * populations[:, :, 2],
                         .06**2 * populations[:, :, 0] + .04**2 * populations[:, :, 3],
                         .06**2 * populations[:, :, 1]), axis=1)
    markers = values(data, ENERGIES)
    measured = measured_lineouts()[0]
    out = dict(source=json.loads(str(data["settings"])), shift_eV=float(data["shift_eV"]),
               zero_lag_dipole_identity_relative=relative(origin.reshape(expected.shape) - expected, expected),
               angle={}, channel={})
    for name, angle in ANGLES.items():
        total = orientation(markers, angle)
        score = joint_score(total.T, measured)
        traces = corrected(total)
        out["angle"][name] = dict(rms=score["rms"], maximum=score["maximum"],
                                  contrast=score["prediction_contrast"], reference_contrast=score["reference_contrast"],
                                  band0_over_band1=(traces[:, 0] / traces[:, 1]).tolist(),
                                  norm_cm2=score["prediction_norm"])

    spectra = corrected(values(data, WINDOW)[1])
    mean_spectra = spectra.mean(axis=-2)
    parallel_mean = corrected(orientation(markers, 0.)).mean(axis=0)
    marks = corrected(markers[1])
    middle = np.flatnonzero(DELAYS == 90.)[0]
    for number, label in enumerate(CHANNELS):
        probe, core = divmod(number, 2)
        spectrum = mean_spectra[probe, core]
        averaged = marks[probe, core].mean(axis=0)
        extremum = np.argmin if number == 0 else np.argmax
        peak = extremum(spectrum)
        individual = WINDOW[extremum(spectra[probe, core], axis=1)]
        # Each y-pump branch has weight 1/15 for parallel polarizations.
        out["channel"][label] = dict(
            y_mean_at_markers_cm2=averaged.tolist(), y_mean_fraction_of_parallel=(averaged / (15 * parallel_mean)).tolist(),
            y_at90_cm2=marks[probe, core, DELAYS[SCORED] == 90.][0].tolist(), mean_peak_eV=float(WINDOW[peak]),
            peak_range_eV=[float(individual.min()), float(individual.max())],
            markers_over_channel_peak=(averaged / spectrum[peak]).tolist(), mean_peak_cm2=float(spectrum[peak]))

    out["y_excited_at_90"] = populations[1, middle].tolist()
    out["y_excited_mean_scored"] = populations[1, SCORED].mean(axis=0).tolist()
    trace = float(data["order_two_trace"][1, middle])
    out["y_trace2_at_90"] = trace
    out["y_trace2_over_excited_at90"] = float(trace / populations[1, middle].sum())
    x_only = markers.copy()
    x_only[1] = 0.
    out["x_pump_fraction_parallel_mean"] = (corrected(orientation(x_only, 0.)).mean(axis=0) / parallel_mean).tolist()

    if figure_path:
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        figure = Figure(figure_path, 1, 2, "gnuplot")
        lines = mean_spectra[1] / 1.e-19
        peaks = figure.data(WINDOW, *lines)
        marks_y = np.array([0., lines.max(), np.nan, 0., lines.max()])
        mark_lines = figure.data([ENERGIES[0], ENERGIES[0], np.nan, ENERGIES[1], ENERGIES[1]], marks_y)
        figure.panel("Assigned channels, 30–140 fs mean", "Registered photon energy (eV)",
                     "Cross section (10⁻¹⁹ cm² per molecule)",
                     [curve(peaks, COLORS[0], "S1 + S4 (X1/X2)", columns="1:2"),
                      curve(peaks, COLORS[1], "S2 (X3/X4)", columns="1:3"),
                      curve(mark_lines, "#64727a", "Chang marker energies", style="lines dt 2 lw 1.3")],
                     xrange="393.8:400", key="top right")
        parallel = out["angle"]["parallel"]
        contrast = figure.data(DELAYS[SCORED], parallel["contrast"], parallel["reference_contrast"])
        figure.panel("Signed marker contrast", "Pump–probe delay (fs)", "396.4 eV − 395.3 eV (joint norm)",
                     [curve(contrast, COLORS[0], "Primary, rank 32, parallel", style="linespoints pt 7 lw 2"),
                      curve(contrast, COLORS[1], "Chang gas, measured means", columns="1:3", style="linespoints pt 5 lw 2")],
                     xrange="27:143", key="bottom right")
        figure.save()
    return out, markers


def reduced(path):
    ref = correlations(path / "dense-split" / "dense-correlations.npz")
    np.testing.assert_array_equal(ref["delay_fs"], DELAYS)
    exact = values(ref, ENERGIES)
    training = np.isin(DELAYS[SCORED], (60., 120.))
    middle = np.flatnonzero(DELAYS == 90.)[0]
    result = dict(angle={}, lag_quadrature={}, branches_90fs={}, seconds={})
    for spacing in (.5, 1.):
        stride = round(spacing / (ref["lag_fs"][1] - ref["lag_fs"][0]))
        coarse = values(ref, ENERGIES, stride)
        errors = {}
        for name, angle in ANGLES.items():
            sampled, truth = orientation(coarse, angle), orientation(exact, angle)
            errors[name] = dict(postbaseline_relative_l2=relative(corrected(sampled-truth), corrected(truth)),
                                normalized_rms=joint_score(sampled.T, truth.T)["rms"])
        errors["parallel"]["error_by_component"] = error_components(coarse - exact, 0.)
        result["lag_quadrature"][str(spacing)] = errors

    methods = ("separate-exact", "svd4", "bt4", "bt4-valence", "bt4-core", "bt4-half", "bt4-quarter",
               "bt4-quarter-valence", "bt4-p3g12", "bt4-p36g4")
    for method in methods:
        folder = path / method
        if method not in methods[:3] and len(list(folder.glob("probe-*-t*.npz"))) != 8 * len(DELAYS):
            continue
        data = correlations(folder)
        np.testing.assert_array_equal(data["delay_fs"], DELAYS)
        got = values(data, ENERGIES)
        origin = ref["correlation"][..., 0].real
        ratio = np.divide(data["correlation"][..., 0].real, origin, out=np.ones_like(origin), where=abs(origin) > 1e-30)
        # Each exact channel keeps its line shape and takes its candidate zero-lag strength.
        amplitude = exact * ratio[..., None]
        result["angle"][method] = {}
        for name, angle in ANGLES.items():
            error = orientation(got - exact, angle)
            truth = orientation(exact, angle)
            residual = corrected(error)
            denom = corrected(truth)
            scores = dict(normalized_rms=joint_score((truth+error).T, truth.T)["rms"], raw_all_delays=relative(error, truth),
                          raw_scored=relative(residual, denom), raw_training_60_120=relative(residual[training], denom[training]),
                          raw_other_scored=relative(residual[~training], denom[~training]))
            if method != "separate-exact":
                scores["scored_error_after_zero_lag_scaling"] = relative(corrected(orientation(got - amplitude, angle)), residual)
                scores["error_by_component"] = error_components(got - exact, angle)
            result["angle"][method][name] = scores
        branches = {}
        for pump, probe, core in ((0, 0, 0), (0, 0, 1), (1, 1, 1), (1, 0, 0)):
            index = (pump, probe, core, middle)
            label = "xy"[pump] + "/" + CHANNELS[2 * probe + core]
            branches[label] = dict(zero_lag_ratio=float(ratio[index]),
                                   band1_ratio=float(got[index][1] / exact[index][1]))
        result["branches_90fs"][method] = branches

    for tag in ("guides4", "guides4-half", "guides4-quarter", "guides-p3g12", "guides-p36g4", *result["angle"]):
        files = list((path / tag).glob("*-cost.npz"))
        if files:
            elapsed = 0.
            for file in files:
                with np.load(file) as cost:
                    elapsed += float(cost["wall_s"])
            result["seconds"][tag] = elapsed
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", type=Path, required=True)
    parser.add_argument("--reduced", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path, help="Write an SVG of the rank-32 source spectra and contrast.")
    args = parser.parse_args()
    results = {"full": {}, "reduced": reduced(args.reduced)}
    primary = {}
    cases = ("primary-svd8", "primary-svd16", "primary-svd32", "primary-svd64", "sala_gamma-svd16",
             "literal-svd16", "sala-svd16", "primary-pump25", "primary-pump35", "primary-room293", "primary-vacuum")
    for name in cases:
        folder = args.production / name
        if len(list(folder.glob("probe-*-t*.npz"))) != 8 * len(DELAYS):
            continue
        results["full"][name], components = molecular(correlations(folder), args.figure if name == "primary-svd32" else None)
        if name.startswith("primary-svd"):
            primary[name] = orientation(components, ANGLES["magic"])
    reference = primary["primary-svd32"]
    results["full_rank_comparison"] = {
        name: dict(raw_all_delays=relative(signal - reference, reference),
                   raw_scored=relative(corrected(signal - reference), corrected(reference)),
                   rms=joint_score(signal.T, reference.T)["rms"]) for name, signal in primary.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
