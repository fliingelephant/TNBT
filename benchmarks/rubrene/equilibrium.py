"""Equilibrium one-hole current in the periodic rubrene models of Li, Ren and Shuai.

Run with `python -m benchmarks.rubrene.equilibrium --help` from the checkout.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import resource
import sys
import tomllib
from importlib.metadata import version

import jax
import numpy as np
from scipy.constants import Boltzmann, elementary_charge, physical_constants
from scipy.integrate import cumulative_trapezoid

from benchmarks.runtime import measure, provenance, save_npz
from tnbt.transport import VibronicChain, equilibrium_current


DATA = Path(__file__).with_name("data")
AU_FS = physical_constants["atomic unit of time"][0] * 1e15
HARTREE_MEV = physical_constants["Hartree energy in eV"][0] * 1e3
CM_TO_MEV = physical_constants["inverse meter-electron volt relationship"][0] * 1e5
KB_EV_K = Boltzmann / elementary_charge
CASES = ("li2021-mixed", "li2021-peierls", "li2021-holstein", "li2020-nine", "li2020-four")


def csv_rows(filename):
    with (DATA / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def li_case(case, temperature_k, sites, local_levels=None, bond_levels=40, delta_v_mev=40):
    """Return a closed, periodic finite-Fock Hamiltonian and its reference record."""
    if sites < 3:
        raise ValueError("Use at least three sites to give each ring bond a distinct neighbour.")
    if case not in CASES:
        raise ValueError(f"Unknown Li case {case!r}.")
    local = []
    bond = []
    reference = {}
    if case.startswith("li2021"):
        if temperature_k != 300 or delta_v_mev not in (30, 40):
            raise ValueError("The selected Li 2021 references use 300 K and ΔV of 30 or 40 meV.")
        spacing, hopping = 7.2, -90.
        if case != "li2021-peierls":
            for row in csv_rows("li2021_local_modes.csv"):
                if row["mode_set"] == "four":
                    energy = float(row["energy_meV"])
                    local.append((energy, energy * float(row["dimensionless_g"])))
        if case != "li2021-holstein":
            energy = 50. * CM_TO_MEV
            amplitude = delta_v_mev * np.sqrt(np.tanh(energy / (2e3 * KB_EV_K * temperature_k)))
            bond = [(energy, float(amplitude), bond_levels)]
        branch = {"li2021-mixed": "Holstein_Peierls", "li2021-peierls": "Peierls",
                  "li2021-holstein": "Holstein"}[case]
        row = next(r for r in csv_rows("li2021_fig1_equilibrium_mobility.csv")
                   if float(r["V_meV"]) == abs(hopping) and float(r["deltaV_meV"]) == delta_v_mev)
        reference["figure1_cm2_Vs"] = float(row[branch + "_cm2_Vs"])
        reference["all_figure1_cm2_Vs"] = {name: float(row[name + "_cm2_Vs"]) for name in (
            "Holstein_Peierls", "Holstein", "Peierls", "Matthiessen"
        )}
        if bond and delta_v_mev == 40:
            rows = csv_rows("li2021_fig2d_equilibrium_correlation.csv")
            reference["time_au"] = np.array([float(r["time_au"]) for r in rows])
            reference["correlation_au"] = np.array([
                complex(float(r[f"Re_{branch}_C_over_R2_au"]), float(r[f"Im_{branch}_C_over_R2_au"]))
                for r in rows
            ])
            reference["transient_localization_au"] = np.array([
                complex(float(r["Re_transient_localization_C_over_R2_au"]),
                        float(r["Im_transient_localization_C_over_R2_au"])) for r in rows
            ])
    else:
        spacing, hopping = 7.19, 83.
        mode_set = case.split("-")[1]
        for row in csv_rows("li2020_figS1_modes.csv"):
            if row["mode_set"] == mode_set:
                energy = float(row["frequency_cm_inv"]) * CM_TO_MEV
                reorganization = float(row["reorganization_cm_inv"]) * CM_TO_MEV
                local.append((energy, float(np.sqrt(energy * reorganization))))
        records = {float(r["temperature_K"]): r for r in csv_rows("rubrene_model_mobility.csv")}
        if temperature_k not in records:
            raise ValueError("Choose a Li 2020 temperature from 200, 250, 300, 350, and 400 K.")
        row = records[temperature_k]
        published = row[f"Li2020_TableS1_{mode_set}_mode"]
        if published:
            reference["tableS1_cm2_Vs"] = float(published)
        if mode_set == "nine":
            reference["figure2_digitized_cm2_Vs"] = float(row["Li2020_Fig2_TD_DMRG"])
            figure = csv_rows("li2020_fig1b_correlation.csv")
            reference["figure1b_time_au"] = np.array([float(r["time_au"]) for r in figure])
            reference["figure1b_as_plotted"] = np.array([
                complex(float(r["Re_C_over_R2_au"]), float(r["authors_plotted_Im_C_over_R2_au"])) for r in figure
            ])
        elif not published:
            raise ValueError("Li 2020 SI Table S1 gives four-mode results at 200, 300, and 400 K.")

    if local:
        if local_levels is None:
            local_levels = (12, 5, 5, 5) if len(local) == 4 else (24, 12, 6, 5, 5, 5, 5, 5, 5)
        elif isinstance(local_levels, int):
            local_levels = (local_levels,) * len(local)
        elif len(local_levels) == 1:
            local_levels = tuple(local_levels) * len(local)
        if len(local_levels) != len(local) or min(local_levels) < 1:
            raise ValueError("Supply one positive local cutoff or one per active local mode.")
        local = [(*pair, level) for pair, level in zip(local, local_levels)]
    if bond and bond_levels < 1:
        raise ValueError("The bond oscillator cutoff must be positive.")
    model = VibronicChain(sites, hopping, local, bond, periodic=True)
    metadata = {
        "case": case, "temperature_K": float(temperature_k), "sites": sites, "periodic": True,
        "hopping_meV": hopping, "spacing_angstrom": spacing, "deltaV_meV": delta_v_mev if bond else 0.,
        "mode_columns": ["energy_meV", "coupling_meV", "fock_levels"],
        "local_modes_per_site": local, "modes_per_bond": bond,
        "ensemble": "canonical one-hole Gibbs", "reference": "10.1038/s41467-021-24520-y"
        if case.startswith("li2021") else "10.1021/acs.jpclett.0c01072",
    }
    return model, metadata, reference


def transport_observables(time_au, correlation_mev2, metadata, reference):
    """Score absolute unsymmetrized C/R² and integrate the real part on the sampled grid."""
    time_au = np.asarray(time_au, dtype=np.float64)
    correlation_mev2 = np.asarray(correlation_mev2, dtype=np.complex128)
    correlation_au = correlation_mev2 / HARTREE_MEV**2
    factor = (metadata["spacing_angstrom"] * 1e-8)**2 / (
        AU_FS * 1e-15 * KB_EV_K * metadata["temperature_K"]
    )
    arrays = {
        "time_au": time_au, "time_fs": time_au * AU_FS, "correlation_meV2": correlation_mev2,
        "correlation_over_R2_au": correlation_au,
        "running_mobility_cm2_Vs": factor * cumulative_trapezoid(correlation_au.real, time_au, initial=0.),
    }
    scores = {k: v for k, v in reference.items() if k.endswith("_cm2_Vs")}
    if "figure1b_as_plotted" in reference:
        arrays["shape_only_Fig1b_time_au"] = reference["figure1b_time_au"]
        arrays["shape_only_Fig1b_as_plotted_over_R2_au"] = reference["figure1b_as_plotted"]
    if "time_au" in reference:
        times = reference["time_au"]
        source = reference["correlation_au"]
        arrays["source_time_au"] = times
        arrays["source_correlation_over_R2_au"] = source
        arrays["transient_localization_theory_over_R2_au"] = reference["transient_localization_au"]
        arrays["source_partial_mobility_cm2_Vs"] = factor * cumulative_trapezoid(source.real, times, initial=0.)
        eligible = times <= time_au[-1] + 1e-9
        selected = times[eligible]
        # Native time points are included in the evolution schedule.
        indices = np.searchsorted(time_au, selected - 1e-9)
        if np.any(indices == time_au.size) or not np.allclose(time_au[indices], selected, rtol=0, atol=1e-9):
            raise ValueError("The time grid must include each deposited time in the simulated interval.")
        residual = correlation_au[indices] - source[eligible]
        arrays["comparison_time_au"] = selected
        arrays["computed_partial_mobility_native_grid_cm2_Vs"] = (
            factor * cumulative_trapezoid(correlation_au[indices].real, selected, initial=0.)
        )
        scale = abs(source[0])
        scores.update(
            matched_time_points=len(selected), total_source_time_points=len(times),
            reference_C0_over_R2_au=float(source[0].real),
            computed_C0_real_ratio_to_reference=float(correlation_au[indices[0]].real / source[0].real),
            C0_absolute_error_over_reference_C0=float(abs(residual[0]) / scale),
            max_real_error_over_C0=float(np.abs(residual.real).max() / scale),
            max_imag_error_over_C0=float(np.abs(residual.imag).max() / scale),
            rms_real_error_over_C0=float(np.sqrt(np.mean(residual.real**2)) / scale),
            rms_imag_error_over_C0=float(np.sqrt(np.mean(residual.imag**2)) / scale),
            rms_complex_error_over_C0=float(np.sqrt(np.mean(np.abs(residual)**2)) / scale),
        )
    return arrays, scores


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="li2021-mixed")
    parser.add_argument("--delta-v-mev", type=int, choices=(30, 40), default=40)
    parser.add_argument("--temperature-k", type=float, default=300.)
    parser.add_argument("--sites", type=int, default=21)
    parser.add_argument("--local-levels", type=lambda v: tuple(int(s) for s in v.split(",")),
                        help="Fock states per local oscillator. Supply one number or an ordered list.")
    parser.add_argument("--bond-levels", type=int, default=40)
    parser.add_argument("--t-max-au", type=float, help="Final time in atomic units (default 2000 or 6000).")
    parser.add_argument("--step-au", type=float, default=25., help="Real-time integration step in atomic units.")
    parser.add_argument("--sample-au", type=float, default=50.)
    parser.add_argument("--thermal-steps", type=int, default=64)
    parser.add_argument("--thermal-arm-rank", type=int, help="Gibbs arm rank (default the real-time arm rank).")
    parser.add_argument("--thermal-back-rank", type=int, help="Gibbs backbone rank (default the real-time backbone rank).")
    parser.add_argument("--arm-rank", type=int, default=16)
    parser.add_argument("--back-rank", type=int, default=32)
    parser.add_argument("--observability", choices=("none", "trace_only", "full"), default="none")
    parser.add_argument("--readout", choices=("direct", "symmetric"), default="direct")
    parser.add_argument("--guide-samples", type=int, default=4)
    parser.add_argument("--guide-rank", type=int, default=8)
    parser.add_argument("--dual-arm-rank", type=int, default=6, help="Arm rank for the adjoint pilot.")
    parser.add_argument("--dual-back-rank", type=int, default=8, help="Backbone rank for the adjoint pilot.")
    parser.add_argument("--checkpoint-every", type=int, default=25, help="Integration intervals between state checkpoints.")
    parser.add_argument("--components", action="store_true", help="Save all four bare/assisted current pairs.")
    parser.add_argument("--checkpoint", type=Path, help="Restart archive (default beside the output).")
    parser.add_argument("--output", required=True, type=Path, help="Portable NPZ containing the finished run.")
    args = parser.parse_args(argv)
    try:
        model, metadata, reference = li_case(args.case, args.temperature_k, args.sites,
                                             args.local_levels, args.bond_levels, args.delta_v_mev)
    except ValueError as error:
        parser.error(str(error))
    t_max = args.t_max_au
    if t_max is None:
        t_max = 2000. if args.case.startswith("li2021") else 6000.
    if not all(np.isfinite(x) and x > 0 for x in (args.step_au, args.sample_au, t_max)):
        parser.error("Use positive finite times and steps.")
    if min(args.thermal_steps, args.arm_rank, args.back_rank, args.guide_samples, args.guide_rank,
           args.dual_arm_rank, args.dual_back_rank, args.checkpoint_every) < 1:
        parser.error("Use positive ranks, thermal steps, guide samples, and checkpoint interval.")
    times = np.arange(int(np.ceil(t_max / args.sample_au)), dtype=np.float64) * args.sample_au
    native = reference.get("time_au", np.array([]))
    times = np.unique(np.r_[times[times < t_max], t_max, native[native <= t_max]])
    if not np.allclose(times / args.step_au, np.rint(times / args.step_au), rtol=0, atol=1e-8):
        parser.error("The step must divide every output time, including the native 50-au grid when scored.")
    checkpoint = args.checkpoint or args.output.with_suffix(".checkpoint.npz")
    if checkpoint.resolve() == args.output.resolve():
        parser.error("Choose distinct paths for the checkpoint and the result.")

    if not jax.config.x64_enabled:
        raise RuntimeError("The Li equilibrium benchmark requires JAX x64.")
    device = jax.devices()[0]
    versions = {name: version(name) for name in ("jax", "jaxlib", "numpy", "scipy")}
    with (DATA.parents[2] / "uv.lock").open("rb") as stream:
        lock = tomllib.load(stream)
    metadata.update(
        provenance(), x64=jax.config.x64_enabled, backend=device.platform, python=platform.python_version(),
        propagation_backend="NumPy/SciPy on host; weighted balanced cuts call JAX",
        arithmetic_cost_scope="JAX operations only when enabled; wall time includes host operations",
        machine=platform.machine(), hostname=platform.node(), slurm_job=os.environ.get("SLURM_JOB_ID"),
        cpus_per_task=os.environ.get("SLURM_CPUS_PER_TASK"), installed_versions=versions,
        locked_versions={p["name"]: p["version"] for p in lock["package"] if p["name"] in versions},
    )
    with measure() as cost:
        result = equilibrium_current(
            model, args.temperature_k, times * AU_FS, step_fs=args.step_au * AU_FS,
            thermal_steps=args.thermal_steps, arm_rank=args.arm_rank, back_rank=args.back_rank,
            observability=args.observability, guide_samples=args.guide_samples, checkpoint=checkpoint,
            checkpoint_every=args.checkpoint_every, components=args.components, guide_rank=args.guide_rank,
            readout=args.readout,
            dual_arm_rank=args.dual_arm_rank, dual_back_rank=args.dual_back_rank,
            thermal_arm_rank=args.thermal_arm_rank, thermal_back_rank=args.thermal_back_rank,
        )
    if np.asarray(result["correlation_mev2"]).dtype != np.dtype(np.complex128):
        raise TypeError("Equilibrium transport requires complex128 currents.")
    arrays, scores = transport_observables(np.asarray(result["times_fs"]) / AU_FS,
                                            result["correlation_mev2"], metadata, reference)
    metadata.update(
        step_au=args.step_au, sample_au=args.sample_au, t_max_au=t_max, thermal_steps=args.thermal_steps,
        arm_rank=args.arm_rank, back_rank=args.back_rank, observability=args.observability,
        thermal_arm_rank=args.arm_rank if args.thermal_arm_rank is None else args.thermal_arm_rank,
        thermal_back_rank=args.back_rank if args.thermal_back_rank is None else args.thermal_back_rank,
        guide_samples=args.guide_samples, checkpoint_name=checkpoint.name, precision="float64/complex128",
        current_components=args.components, readout=args.readout, checkpoint_every=args.checkpoint_every,
        scores=scores, cost=cost,
        guide_rank=args.guide_rank, dual_arm_rank=args.dual_arm_rank,
        dual_back_rank=args.dual_back_rank,
        peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024),
        device_peak_bytes_in_use=(device.memory_stats() or {}).get("peak_bytes_in_use"),
    )
    for name, values in result.get("components_mev2", {}).items():
        arrays[f"C_{name}_meV2"] = np.asarray(values)
        arrays[f"C_{name}_over_R2_au"] = np.asarray(values) / HARTREE_MEV**2
    diagnostics = dict(result["diagnostics"])
    top = diagnostics.pop("thermal_top_occupation")
    stride = 2 if metadata["modes_per_bond"] else 1
    arrays["thermal_top_occupation_local"] = np.asarray(top[::stride], dtype=np.float64)
    if stride == 2:
        arrays["thermal_top_occupation_bond"] = np.asarray(top[1::2], dtype=np.float64)
    arrays["log_z"] = result["log_z"]
    metadata["diagnostics"] = diagnostics
    real_cuts = diagnostics["real_cut_audit"]
    scores.update(
        final_max_normalized_trace_drift=max(diagnostics["normalized_hilbert_trace_drift"].values(), default=0.),
        final_max_relative_norm_drift=max(map(abs, diagnostics["norm_drift"].values()), default=0.),
        real_rank_limited_arm_blocks=sum(branch["arm"][0] for branch in real_cuts.values()),
        real_rank_limited_backbone_blocks=sum(branch["backbone"][0] for branch in real_cuts.values()),
        max_real_relative_discarded_squared_norm=max(
            (cut[1] for branch in real_cuts.values() for cut in branch.values()), default=0.
        ),
        max_real_intermediate_trace_rank_above_cap=max(
            (cut[2] for branch in real_cuts.values() for cut in branch.values()), default=0
        ),
    )
    save_npz(args.output, **arrays, meta=json.dumps(metadata, allow_nan=False))
    print(json.dumps({"result": str(args.output), "final_time_au": t_max,
                      "finite_mobility_cm2_Vs": float(arrays["running_mobility_cm2_Vs"][-1]),
                      **scores}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
