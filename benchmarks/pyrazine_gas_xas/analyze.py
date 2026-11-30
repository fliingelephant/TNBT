"""Make publication SVGs and numerical summaries from explicitly selected completed runs."""
import argparse
import io
import json
from pathlib import Path
import subprocess

import numpy as np

from .score import (DATA, DELAYS, ENERGIES, HC_EV_NM, experimental_controls,
                    joint_score, measured_lineouts)

INK = "#273644"
COLORS = ("#0072B2", "#D55E00", "#008260", "#9C4D89", "#775D25", "#52778B", "#B34D50")


def quote(text):
    if "\n" in str(text):
        raise ValueError("A figure label must occupy one line.")
    return "'" + str(text).replace("'", "''") + "'"


def curve(block, color, label, style="lines lw 2.4", columns="1:2"):
    return f"{block} using {columns} with {style} lc rgb {quote(color)} title {quote(label)}"


class Figure:
    def __init__(self, path, rows, columns, gnuplot):
        self.path, self.gnuplot = path, gnuplot
        self.blocks = []
        self.panels = []
        self.layout = rows, columns

    def data(self, *columns):
        buffer = io.StringIO()
        np.savetxt(buffer, np.column_stack(columns), fmt="%.14g")
        name = f"$data{len(self.blocks)}"
        self.blocks.append(f"{name} << EOD\n{buffer.getvalue()}EOD")
        return name

    def panel(self, title, xlabel, ylabel, plots, *, xrange="*:*", key=True, vertical=None):
        self.panels.extend(["unset arrow", "set autoscale y", f"set xrange [{xrange}]",
                            f"set title {quote(title)}", f"set xlabel {quote(xlabel)}",
                            f"set ylabel {quote(ylabel)}", ("set key " + (key if isinstance(key, str) else "top left")) if key else "unset key"])
        if vertical is not None:
            self.panels.append(f"set arrow from {vertical}, graph 0 to {vertical}, graph 1 nohead "
                               "dt 3 lw 1.25 lc rgb '#667788' back")
        self.panels.append("plot " + ", \\\n".join(plots))

    def save(self):
        rows, cols = self.layout
        tmp = self.path.with_suffix(".svg.partial")
        header = ["set encoding utf8",
                  f"set terminal svg size {600*cols},{390*rows} standalone font 'Arial,13' noenhanced background 'white'",
                  f"set output {quote(tmp)}", "set border 3 lw 1.15 lc rgb '#4a5966'",
                  "set tics out nomirror scale 0.6", "set grid ytics back lc rgb '#dbe1e4'",
                  "set key font ',10' samplen 2 spacing 1", "set pointsize 0.55"]
        script = "\n".join(header + self.blocks + [f"set multiplot layout {rows},{cols} rowsfirst"] +
                           self.panels + ["unset multiplot", "unset output", ""])
        try:
            subprocess.run([self.gnuplot], input=script, text=True, check=True)
            tmp.write_text("\n".join(line.rstrip() for line in tmp.read_text().rstrip().splitlines())+"\n")
            tmp.replace(self.path)
        finally:
            tmp.unlink(missing_ok=True)


def named(items):
    result = {}
    for label, filename in items:
        if label in result:
            raise ValueError(f"Duplicate dataset label {label!r} in the same figure.")
        result[label] = Path(filename)
    return result


def population_figure(paths, reference, out, commands):
    data = np.genfromtxt(DATA/"freibert_impulsive_MLMCTDH_populations.tsv", names=True,
                         delimiter="\t", dtype=None, encoding="utf8")
    fig = Figure(out/"populations.svg", 2, 2, commands)
    runs, series, report = {}, {}, {}
    for label, path in paths.items():
        run = json.loads(path.read_text())
        t = np.asarray(run["delay_fs"])
        values = np.asarray(run["populations"])
        if values.shape != (len(t), 4) or np.any(np.diff(t) <= 0) or not np.isfinite(values).all():
            raise ValueError(f"Invalid population trajectory {path}")
        runs[label] = t, values
        series[label] = fig.data(t, *values.T)
        report[label] = dict(file=str(path), variant=run["variant"], rank=run["rank"],
                             step_fs=run["step_fs"], modes=run["modes"], dimensions=run["dimensions"],
                             coverage_fs=[float(t[0]), float(t[-1])], published={},
                             maximum_norm_error=float(np.max(np.abs(values.sum(axis=1)-1))),
                             matches_literal_hamiltonian=run["variant"] == "literal")
    for k in range(4):
        state = f"S{k+1}"
        record = data[data["valence_label"] == state]
        t_ref, y_ref = record["delay_fs"], record["population_vector_vertex"]
        plots = [curve(fig.data(t_ref, y_ref), INK, "ML-MCTDH vertices", "points pt 7 ps 0.42")]
        for i, (label, (t, y)) in enumerate(runs.items()):
            valid = (t_ref >= t[0]) & (t_ref <= t[-1])
            if valid.any():
                delta = np.interp(t_ref[valid], t, y[:, k]) - y_ref[valid]
                imax = np.argmax(np.abs(delta))
                report[label]["published"][state] = dict(n_vertices=len(delta),
                    rms=float(np.sqrt(np.mean(delta**2))), maximum=float(abs(delta[imax])),
                    maximum_at_fs=float(t_ref[valid][imax]))
            plots.append(curve(series[label], COLORS[i % len(COLORS)], label,
                               columns=f"1:{k+2}"))
        fig.panel(state, "Pump delay (fs)", "Diabatic population", plots, xrange="0:200", key=k == 0)
    if reference:
        tref, pref = runs[reference]
        for label, (t, p) in runs.items():
            differences = {}
            for k in range(4):
                name = f"S{k+1}"
                native = data["delay_fs"][data["valence_label"] == name]
                shared = native[(native >= max(t[0], tref[0])) & (native <= min(t[-1], tref[-1]))]
                if shared.size:
                    delta = np.interp(shared, t, p[:, k]) - np.interp(shared, tref, pref[:, k])
                    differences[name] = dict(n_vertices=len(shared), rms=float(np.sqrt(np.mean(delta**2))),
                                             maximum=float(np.abs(delta).max()))
            report[label]["numerical"] = dict(reference=reference, state_differences=differences)
    fig.save()
    return report


def impulsive_figure(directory, out, commands):
    """Compare signed native-energy slices with the transitions in Freibert's SI Fig. 1."""
    delays = (0., 20., 100., 200.)
    assigned = {"S1-X1": 1, "S2-X3": 2, "S3-X3": 2, "S0-X2": 1}
    records, sources = {}, {}
    energy = lag = protocol = None
    for path in sorted(directory.rglob("probe-scalar-*-c*-t*.npz")):
        with np.load(path, allow_pickle=False) as f:
            channel, core, t = str(f["probe_axis"]), int(f["core"]), float(f["delay_fs"])
            if t not in delays or channel not in {"scalar", *assigned}:
                continue
            key = channel, core, t
            settings = json.loads(str(f["settings"]))
            if (str(f["pump_axis"]) != "scalar" or settings["variant"] != "literal"
                    or settings["temperature"] != 0 or settings["optical_representation"] != "separate-orders/v1"
                    or settings.get("impulsive") is False or float(f["shift_eV"]) != 0.):
                raise ValueError(f"Expected the native, vacuum, separate-order literal impulsive run in {path}")
            if key in records or (channel in assigned and core != assigned[channel]) or core not in (1, 2):
                raise ValueError(f"Duplicate or inconsistent optical channel in {path}")
            config = dict(settings, fwhm_eV=float(f["fwhm_eV"]), bin_eV=float(f["bin_eV"]),
                          lifetime_fs=float(f["lifetime_fs"]), frame_eV=float(f["frame_eV"]))
            e, u, signal = f["energy_eV"], f["lag_fs"], f["sigma_cm2"]
            if len(e) < 3 or not np.all(np.diff(e) > 0) or signal.shape != e.shape or not np.isfinite(signal).all():
                raise ValueError(f"Expected a resolved finite spectrum in {path}")
            if energy is None:
                energy, lag, protocol = e, u, config
            elif config != protocol or not np.array_equal(energy, e) or not np.array_equal(lag, u):
                raise ValueError(f"Use one energy grid, lag grid and numerical protocol for these slices: {path}")
            records[key], sources[key] = signal, str(path)
    if not records:
        raise ValueError(f"No completed native impulsive spectra at the four selected delays in {directory}")
    report = dict(selected_delays_fs=list(delays), settings=protocol, lag_window_fs=float(lag[-1]),
                  energy_grid_eV=[float(energy[0]), float(energy[-1])], curves={})
    panels = Figure(out/"impulsive-transitions.svg", 2, 2, commands)
    total = Figure(out/"impulsive-total.svg", 1, 1, commands)
    with (out/"impulsive-slices.tsv").open("w") as table:
        table.write("channel\tdelay_fs\tenergy_eV\tdifferential_cross_section_cm2\n")
        for channel in (*assigned, "total"):
            fig = total if channel == "total" else panels
            plots, measured = [], {}
            for index, t in enumerate(delays):
                keys = ([("scalar", 1, t), ("scalar", 2, t)] if channel == "total"
                        else [(channel, assigned[channel], t)])
                if not all(key in records for key in keys):
                    continue
                signal = sum(records[key] for key in keys)
                extrema = {"files": [sources[key] for key in keys]}
                for name, i in (("minimum", int(np.argmin(signal))), ("maximum", int(np.argmax(signal)))):
                    unique = np.count_nonzero(signal == signal[i]) == 1
                    extrema[name] = dict(height_cm2=float(signal[i]), energy_eV=float(energy[i]) if unique else None,
                                         at_grid_edge=(i in (0, len(energy)-1)) if unique else None)
                measured[f"{t:g}"] = extrema
                np.savetxt(table, np.column_stack((energy, signal)), delimiter="\t",
                           fmt=f"{channel}\t{t:g}\t%.12g\t%.16g")
                plots.append(curve(fig.data(energy, signal*1e18), COLORS[index], f"{t:g} fs"))
            report["curves"][channel] = dict(slices=measured, missing_delays_fs=[t for t in delays if f"{t:g}" not in measured])
            title = "Total differential absorption" if channel == "total" else channel.replace("-", " → ")
            if plots:
                fig.panel(f"{title} · {len(plots)} of 4 selected delays", "Native photon energy (eV)",
                          "Differential cross section (Mb)", plots, key="top right")
            elif channel != "total":
                fig.panels.extend(["unset arrow", "unset key", "unset xlabel", "unset ylabel",
                                   f"set title {quote(title + ' · no completed slices')}",
                                   f"set xrange [{energy[0]}:{energy[-1]}]", "set yrange [0:1]", "plot 1/0 notitle"])
    panels.save()
    if report["curves"]["total"]["slices"]:
        total.save()
    return report


def half_height_width(energy, spectrum, peak):
    """Nearest linearly interpolated half-height crossings around one peak, relative to zero."""
    level = spectrum[peak] / 2
    left = np.flatnonzero(spectrum[:peak] < level)
    right = np.flatnonzero(spectrum[peak+1:] < level)
    if not left.size or not right.size:
        return None
    i, j = left[-1], peak + 1 + right[0]
    a = np.interp(level, spectrum[i:i+2], energy[i:i+2])
    b = np.interp(level, spectrum[[j, j-1]], energy[[j, j-1]])
    return float(b-a)


def calibration_figures(uv_paths, edge_paths, out, commands):
    report = {"UV": {}, "N_edge": {}}
    if uv_paths:
        fig = Figure(out/"uv-calibration.svg", 1, 1, commands)
        ref = np.genfromtxt(DATA/"independent_gas_UV_absorption.tsv", names=True, delimiter="\t")
        plots, observed = [], experimental_controls()["uv"]
        for color, item in zip(("#505D64", "#949DA3"), observed):
            row = ref[ref["temperature_K"] == item["temperature_K"]]
            blocks = fig.data(row["wavelength_nm"], row["sigma_cm2_per_molecule"]*1e18,
                              row["published_error_limit_cm2_per_molecule"]*1e18)
            label = f"Gas, {item['temperature_K']:g} K"
            if np.any(np.isfinite(row["published_error_limit_cm2_per_molecule"])):
                plots.append(curve(blocks, color, label, "yerrorbars pt 6 ps 0.38", "1:2:3"))
            else:
                plots.append(curve(blocks, color, label, "points pt 6 ps 0.45"))
        for i, (label, path) in enumerate(uv_paths.items()):
            with np.load(path, allow_pickle=False) as f:
                wl, cross = HC_EV_NM/f["uv_eV"], f["uv_cm2"]
                order = np.argsort(wl)
                wl, cross = wl[order], cross[order]
                bright = (wl >= 250) & (wl <= 280)
                peak = float(wl[bright][np.argmax(cross[bright])])
                pump = float(f["uv_pump_cm2"])
                report["UV"][label] = dict(file=str(path), settings=json.loads(str(f["settings"])),
                    bright_max_nm=peak, pump_average_cm2=pump, comparisons=[])
                for item in observed:
                    report["UV"][label]["comparisons"].append(dict(
                        temperature_K=item["temperature_K"], measured_bright_max_nm=item["bright_max_nm"],
                        peak_difference_nm=peak-item["bright_max_nm"],
                        measured_pump_average_cm2=item["pump_weighted_cm2"],
                        pump_ratio=pump/item["pump_weighted_cm2"]))
                plots.append(curve(fig.data(wl, cross*1e18), COLORS[i % len(COLORS)], label))
        fig.panel("Gas-phase linear UV absorption", "Wavelength (nm)", "Cross section (Mb)",
                  plots, xrange="240:340", key="top right", vertical=266)
        fig.save()
    if edge_paths:
        fig = Figure(out/"nedge-calibration.svg", 1, 2, commands)
        observed = np.genfromtxt(DATA/"chang_gas_static_Nedge.tsv", names=True, delimiter="\t")
        energy, od = observed["photon_energy_eV"], observed["pump_off_OD"]
        first = (energy >= 397) & (energy <= 400)
        measured_peak = int(np.flatnonzero(first)[np.argmax(od[first])])
        raw = []
        aligned = [curve(fig.data(energy, od/od[measured_peak]), INK, "Chang, pump off",
                         "points pt 6 ps 0.52")]
        for i, (label, path) in enumerate(edge_paths.items()):
            with np.load(path, allow_pickle=False) as f:
                e, sig = f["raw_nedge_eV"], f["nedge_cm2"]
                peak, shift = float(f["raw_peak_eV"]), float(f["shift_eV"])
                scale = np.interp(peak, e, sig)
                color = COLORS[i % len(COLORS)]
                raw.append(curve(fig.data(e, sig*1e18), color, label))
                aligned.append(curve(fig.data(e+shift, sig/scale), color, label))
                report["N_edge"][label] = dict(file=str(path), settings=json.loads(str(f["settings"])),
                    native_peak_eV=peak, shift_eV=shift, registered_peak_eV=peak+shift,
                    measured_peak_eV=float(energy[measured_peak]), peak_cross_section_cm2=float(scale),
                    calculated_zero_baseline_fwhm_eV=half_height_width(e, sig, int(np.argmin(abs(e-peak)))),
                    measured_zero_baseline_fwhm_eV=half_height_width(energy, od, measured_peak),
                    energy_resolution_fwhm_eV=float(f["fwhm_eV"]), lifetime_fs=float(f["lifetime_fs"]))
        fig.panel("Calculated pump-off spectrum", "Native photon energy (eV)", "Cross section (Mb)", raw)
        fig.panel("Registration to the first bright band", "Registered photon energy (eV)",
                  "Absorption / first bright peak", aligned, xrange="396.4:400.9", vertical=398.7)
        fig.save()
    return report


def lineout_figures(paths, reference, costs, device, out, commands):
    means, sd = measured_lineouts()
    fig = Figure(out/"lineouts.svg", 3, 2, commands)
    runs, report = {}, {}
    for label, path in paths.items():
        data = np.genfromtxt(path, names=True, delimiter="\t")
        np.testing.assert_array_equal(data["delay_fs"], DELAYS)
        trace = np.stack([data["band395"], data["band396"]])
        runs[label] = trace
        score = joint_score(trace, means)
        report[label] = dict(file=str(path), experimental=score,
                             raw_peak_abs_cm2=np.max(np.abs(trace), axis=1).tolist())
        if (path.parent/"scores.json").exists():
            report[label]["assembly_settings"] = json.loads((path.parent/"scores.json").read_text())["settings"]
    observed = joint_score(means, means)
    raw = []
    for k, color in enumerate((COLORS[0], COLORS[1])):
        raw.append(curve(fig.data(DELAYS, 1e3*means[k], 1e3*sd[k]), color, f"{ENERGIES[k]:g} eV",
                         "yerrorbars pt 7 ps 0.6", "1:2:3"))
    fig.panel("Measured gas-phase lineouts", "Pump–probe delay (fs)", "Differential OD (×10⁻³)", raw)
    t = observed["scored_delays_fs"]
    plots = [curve(fig.data(t, observed["reference_contrast"]), INK, "Chang", "points pt 7 ps 0.7")]
    for i, label in enumerate(runs):
        plots.append(curve(fig.data(t, report[label]["experimental"]["prediction_contrast"]),
                           COLORS[i % len(COLORS)], label))
    fig.panel("Signed two-band contrast", "Pump–probe delay (fs)", "396.4 eV − 395.3 eV",
              plots, xrange="30:140", key=False)
    for k in range(2):
        plots = [curve(fig.data(DELAYS, trace[k]*1.e20), COLORS[i % len(COLORS)], label)
                 for i, (label, trace) in enumerate(runs.items())]
        fig.panel(f"Calculated {ENERGIES[k]:g} eV lineout", "Pump–probe delay (fs)",
                  "Differential cross section (10⁻²⁰ cm²)", plots, key=k == 0)
    for k in range(2):
        measured_unit = (means[k] - observed["reference_baseline"][k]) / observed["reference_norm"]
        bars = sd[k] / observed["reference_norm"]
        plots = [curve(fig.data(DELAYS, measured_unit, bars), INK, "Chang, rescaled scan SD",
                       "yerrorbars pt 7 ps 0.6", "1:2:3")]
        for i, (label, trace) in enumerate(runs.items()):
            score = report[label]["experimental"]
            normalized = (trace[k] - score["prediction_baseline"][k]) / score["prediction_norm"]
            plots.append(curve(fig.data(DELAYS, normalized), COLORS[i % len(COLORS)], label))
        fig.panel(f"{ENERGIES[k]:g} eV", "Pump–probe delay (fs)", "Joint-normalized lineout",
                  plots, key=k == 0)
    fig.save()
    if reference:
        ref = runs[reference]
        for label, trace in runs.items():
            score = joint_score(trace, ref)
            raw = float(np.linalg.norm(trace-ref)/np.linalg.norm(ref))
            scored = DELAYS >= 30
            p = (trace - np.asarray(score["prediction_baseline"])[:, None])[:, scored]
            r = (ref - np.asarray(score["reference_baseline"])[:, None])[:, scored]
            report[label]["numerical"] = dict(reference=reference, raw_relative_l2=raw,
                corrected_scored_relative_l2=float(np.linalg.norm(p-r)/np.linalg.norm(r)),
                pair_within_change_targets=bool(raw <= .01 and score["rms"] <= .003 and score["maximum"] <= .01),
                **score)
    if costs:
        fig = Figure(out/"error-cost.svg", 1, 2, commands)
        methods = {"SVD": [], "BT": []}
        for label, method, *files in costs:
            if label == reference:
                raise ValueError("Supply cost points for candidates, distinct from the named reference.")
            if label not in runs or method not in methods or not files:
                raise ValueError("Each cost entry needs a trace label, SVD or BT, and its stage cost files.")
            files = [Path(f) for f in files]
            if len(set(p.resolve() for p in files)) != len(files):
                raise ValueError(f"Duplicate stage file in {label}")
            stages = []
            coverage = {"x": {}, "y": {}}
            external = set()
            for path in files:
                with np.load(path, allow_pickle=False) as f:
                    phase = path.name.split("-", 1)[0]
                    if "wall_s" not in f or (not path.name.endswith("-cost.npz") and
                                            path.name not in ("static-uv.npz", "static-nedge.npz")):
                        raise ValueError(f"Use a completed stage cost file for {path}")
                    stages.append(dict(file=str(path), phase=phase, seconds=float(f["wall_s"])))
                    if phase == "probe":
                        axis = path.name.split("-")[1]
                        if bool(f["supplied_valence"]):
                            external.add(axis)
                        for fingerprint in f["components"].tolist():
                            covered = coverage[axis]
                            covered[fingerprint] = covered.get(fingerprint, 0) + int(f["n_delays"])
            for axis, covered in coverage.items():
                if sum(n >= len(DELAYS) for n in covered.values()) < 4:
                    raise ValueError(f"Include both probe axes and core pairs at all delays for pump {axis} in {label}")
            names = {p.name for p in files}
            if any(f"pump-{axis}-cost.npz" not in names for axis in external):
                raise ValueError(f"Include the externally prepared pump-stage cost for {label}")
            if method == "BT" and not {"guides-x-cost.npz", "guides-y-cost.npz"} <= names:
                raise ValueError(f"Include both measured pump-axis guide-construction costs for {label}")
            if method == "SVD" and any(p.name.startswith("guides-") for p in files):
                raise ValueError(f"Guide-construction cost supplied for SVD run {label}")
            hours = sum(s["seconds"] for s in stages) / 3600.
            report[label]["cost"] = dict(method=method, sum_stage_hours=hours, stages=stages, device=device)
            score = report[label]["numerical"]
            methods[method].append((hours, score["rms"], score["raw_relative_l2"]))
        for column, ylabel in ((1, "Joint-normalized RMS difference"), (2, "Raw relative L₂ difference")):
            curves = []
            for (method, points), color, pt in zip(methods.items(), COLORS, (7, 5)):
                if points:
                    values = np.asarray(sorted(points))
                    curves.append(curve(fig.data(values[:, 0], values[:, column]), color, method,
                                        f"linespoints lw 2 pt {pt} ps 0.9"))
            fig.panel(f"Compared with {reference}", f"Summed stage time (h){' · '+device if device else ''}",
                      ylabel, curves)
        fig.save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("population", "uv", "nedge", "trace"):
        parser.add_argument("--"+name, action="append", nargs=2, default=[], metavar=("LABEL", "FILE"))
    parser.add_argument("--impulsive", type=Path, help="Directory of native-energy literal impulsive spectra")
    parser.add_argument("--reference", help="Label of a supplied numerical comparison trace")
    parser.add_argument("--population-reference", help="Label of a supplied numerical population comparator")
    parser.add_argument("--cost", action="append", nargs="+", default=[],
                        help="LABEL METHOD followed by measured stage-cost NPZ files, including BT training")
    parser.add_argument("--device", default="", help="Device used for the cost comparison")
    parser.add_argument("--gnuplot", default="gnuplot", help="gnuplot executable")
    args = parser.parse_args()
    if not any((args.population, args.uv, args.nedge, args.trace, args.impulsive)):
        parser.error("Supply at least one completed population, impulsive, static, or lineout artifact.")
    traces = named(args.trace)
    population = named(args.population)
    if args.population_reference and args.population_reference not in population:
        parser.error("The population reference must name a supplied trajectory.")
    if args.reference and args.reference not in traces:
        parser.error("The numerical reference must name a supplied trace.")
    if args.cost and (not args.reference or any(len(c) < 3 for c in args.cost)):
        parser.error("Each cost point needs a numerical reference, a trace label, a method and stage files.")
    args.output.mkdir(exist_ok=True, parents=True)
    report = {}
    if args.population:
        report["populations"] = population_figure(population, args.population_reference, args.output, args.gnuplot)
    if args.impulsive:
        report["impulsive"] = impulsive_figure(args.impulsive, args.output, args.gnuplot)
    if args.uv or args.nedge:
        report["static"] = calibration_figures(named(args.uv), named(args.nedge), args.output, args.gnuplot)
    if traces:
        report["lineouts"] = lineout_figures(traces, args.reference, args.cost, args.device, args.output, args.gnuplot)
    (args.output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
