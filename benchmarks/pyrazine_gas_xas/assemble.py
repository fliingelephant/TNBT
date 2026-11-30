"""Combine stored causal responses into calibrated, isotropic gas-phase lineouts."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.pyrazine_gas_xas.score import DELAYS, ENERGIES, first_bright_peak, gas_components, joint_score, measured_lineouts
from tnbt.vibronic_response import spectral_kernel


def correlations(source):
    """Read raw time-domain wavepacket overlaps in pump, probe, core, delay, lag order."""
    if source.is_file():
        with np.load(source, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    records, preparation = {}, {}
    lag, metadata = None, None
    for file in sorted(source.rglob("probe-*-t*.npz")):
        with np.load(file, allow_pickle=False) as run:
            key = (str(run["pump_axis"].item()), str(run["probe_axis"].item()),
                   int(run["core"]), float(run["delay_fs"]))
            if key in records:
                raise ValueError(f"Duplicate molecular component {key} in {file}")
            current = (float(run["frame_eV"]), float(run["shift_eV"]), str(run["settings"]))
            if metadata is None:
                metadata, lag = current, run["lag_fs"]
            if current != metadata or not np.array_equal(run["lag_fs"], lag):
                raise ValueError(f"Inconsistent physical settings in {file}")
            if "ground_norm" in run:
                order = np.r_[run["ground_norm"], run["excited_populations"], run["ground_order_two"],
                              run["order_two_trace"], run["excited_population_bound"]]
                observation = (key[0], key[-1])
                if observation in preparation and not np.allclose(preparation[observation], order, atol=1e-12):
                    raise ValueError(f"Inconsistent pump preparation for {observation}")
                preparation[observation] = order
            records[key] = run["correlation_real"] + 1j * run["correlation_imag"]
    if not records:
        raise ValueError(f"No complete probe trajectories in {source}")
    delays = sorted({t for _, _, _, t in records})
    values = np.empty((2, 2, 2, len(delays), len(lag)), dtype=np.complex128)
    for i,pump in enumerate(("x", "y")):
        for j,probe in enumerate(("x", "z")):
            for k in (0, 1):
                for n,t in enumerate(delays):
                    key = (pump, probe, k + 1, t)
                    if key not in records:
                        raise ValueError(f"Missing molecular trajectory {key}")
                    values[i,j,k,n] = records[key]
    data = dict(correlation=values, pump_axes=["x","y"], probe_axes=["x","z"], core_pairs=[1,2],
                delay_fs=delays, lag_fs=lag, frame_eV=metadata[0], shift_eV=metadata[1], settings=metadata[2])
    if preparation:
        orders = np.array([[preparation[pump,t] for t in delays] for pump in ("x","y")])
        data.update(ground_norm=orders[...,0], excited_populations=orders[...,1:5],
                    ground_order_two=orders[...,5], order_two_trace=orders[...,6],
                    excited_population_bound=orders[...,7])
    return data


def assemble(data, *, time_shift_fs=0., lifetime_fs=8., fwhm_eV=.4, bin_eV=0., shift_eV=None, max_lag_fs=None):
    target = DELAYS + time_shift_fs
    times = np.asarray(data["delay_fs"])
    indices = np.searchsorted(times, target)
    if np.any(indices >= len(times)) or not np.array_equal(times[indices], target):
        raise ValueError("Compute every requested probe delay before scoring.")
    lags = np.asarray(data["lag_fs"])
    end = len(lags) if max_lag_fs is None else np.searchsorted(lags, max_lag_fs, side="right")
    if max_lag_fs is not None and (end < 2 or lags[end-1] != max_lag_fs):
        raise ValueError("Select a recorded positive lag for the detector horizon.")
    weights = spectral_kernel(ENERGIES, lags[:end], float(data["frame_eV"]),
                              shift_eV=float(data["shift_eV"]) if shift_eV is None else shift_eV,
                              lifetime_fs=lifetime_fs, fwhm_eV=fwhm_eV, bin_eV=bin_eV)
    signal = data["correlation"][..., :end].sum(axis=2)[:, :, indices, :]
    return np.einsum("eu,ijtu->ijet", weights, signal).real.reshape(4, 2, len(target))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="A directory of probe outputs or a packed correlation archive")
    p.add_argument("--archive", type=Path, help="Write the complete intrinsic correlations for reproduction")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-lag-fs", type=float, help="Reintegrate to a shorter recorded lag for convergence")
    p.add_argument("--time-shift-fs", type=float, default=0.)
    p.add_argument("--lifetime-fs", type=float, default=8.)
    p.add_argument("--fwhm-eV", dest="fwhm_eV", type=float, default=.4)
    p.add_argument("--bin-eV", dest="bin_eV", type=float, default=0.)
    p.add_argument("--static", type=Path, help="Pump-off correlation for common rank or detector registration")
    p.add_argument("--numerical-reference", type=Path, help="Directory of assembled high-rank TSV files")
    args = p.parse_args()
    data = correlations(args.source)
    shift = None
    if args.static:
        with np.load(args.static) as stat:
            static_model = json.loads(str(stat["settings"]))
            response_model = json.loads(str(data["settings"]))
            replacement = {"primary", "sala_gamma"}
            if ((static_model["variant"] in replacement) != (response_model["variant"] in replacement)
                    or any(static_model[k] != response_model[k] for k in
                           ("temperature", "modes", "dimensions", "ancillas", "thermal_tail"))):
                raise ValueError("Registration requires matching ground and core surfaces and thermal basis.")
            energy = stat["raw_nedge_eV"]
            kernel = spectral_kernel(energy, stat["lag_fs"], float(stat["frame_eV"]),
                                     lifetime_fs=args.lifetime_fs, fwhm_eV=args.fwhm_eV)
            shape = (kernel @ (stat["correlation_real"] + 1j*stat["correlation_imag"])).real
            shift = 398.7 - first_bright_peak(energy, shape)
    if args.archive:
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.archive, **data)
    molecular = assemble(data, shift_eV=shift, max_lag_fs=args.max_lag_fs, time_shift_fs=args.time_shift_fs, lifetime_fs=args.lifetime_fs,
                         fwhm_eV=args.fwhm_eV, bin_eV=args.bin_eV)
    gas, _ = measured_lineouts()
    args.output.mkdir(exist_ok=True, parents=True)
    report = {"settings": {"static": str(args.static) if args.static else None,
                           "shift_eV": shift, "time_shift_fs": args.time_shift_fs, "max_lag_fs": args.max_lag_fs,
                           "lifetime_fs": args.lifetime_fs, "fwhm_eV": args.fwhm_eV, "bin_eV": args.bin_eV}}
    for name, angle in (("parallel", 0.), ("perpendicular", 90.), ("magic", np.rad2deg(np.arccos(1/np.sqrt(3.))))):
        trace = gas_components(*molecular, angle)
        np.savetxt(args.output/f"{name}.tsv", np.column_stack([DELAYS, trace.T]),
                   delimiter="\t", header="delay_fs\tband395\tband396", comments="", fmt="%.16g")
        report[name] = {"experimental": joint_score(trace, gas)}
        if args.numerical_reference:
            saved = np.loadtxt(args.numerical_reference/f"{name}.tsv", delimiter="\t", skiprows=1)
            np.testing.assert_array_equal(saved[:, 0], DELAYS)
            reference = saved[:, 1:].T
            report[name]["numerical"] = joint_score(trace, reference)
            report[name]["raw_relative_l2"] = float(np.linalg.norm(trace-reference)/np.linalg.norm(reference))
    (args.output/"scores.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
