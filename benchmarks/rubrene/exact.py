"""Small fixed-charge Fock-space oracle for the periodic transport benchmark.

The mixed three-site ring with three states per oscillator has dimension 2187.
"""
import argparse
import json
import os
from importlib.metadata import version
from itertools import product
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from scipy.constants import Boltzmann, elementary_charge, hbar
from scipy.linalg import eigh
from scipy.special import logsumexp
from scipy.sparse import csr_matrix


CASES = {
    "author-peierls": (4, -120., (), ((6.19920992166, 4 * 6.19920992166),)),
    "mixed-ring": (3, -55., ((32., 29.),), ((10., 23.),)),
}


def lehmann(sites, hopping, local, bond, temperature, times):
    """Enumerate the bare electronic/occupation basis independently of the comb."""
    modes = [(site, channel, energy, coupling, cutoff) for site in range(sites)
             for channel, family in [("site", local), ("bond", bond)]
             for energy, coupling, cutoff in family]
    states = list(product(range(sites), *(range(mode[-1]) for mode in modes)))
    row_for = {state: index for index, state in enumerate(states)}
    size = len(states)
    h = np.zeros((size, size))
    forward = np.zeros((2, size, size))
    for column, (site, *occupations) in enumerate(states):
        neighbour = (site + 1) % sites
        forward[0, row_for[(neighbour, *occupations)], column] = hopping
        for index, ((owner, channel, energy, coupling, cutoff), occupation) in enumerate(zip(modes, occupations)):
            h[column, column] += energy * occupation
            if owner != site:
                continue
            target_site = neighbour if channel == "bond" else site
            matrix = forward[1] if channel == "bond" else h
            for new_level, amplitude in ((occupation - 1, np.sqrt(occupation)),
                                         (occupation + 1, np.sqrt(occupation + 1))):
                if 0 <= new_level < cutoff:
                    target = occupations.copy()
                    target[index] = new_level
                    matrix[row_for[(target_site, *target)], column] += coupling * amplitude
    assert np.array_equal(h, h.T)
    oscillator_energies = np.diag(h).copy()
    onsite = csr_matrix(h)
    hopping_terms = [csr_matrix(matrix) for matrix in forward]
    kinetic = forward.sum(axis=0)
    h += kinetic + kinetic.T
    # A uniform Peierls phase includes the closing bond. Differentiate the
    # Hamiltonian once for the bare hopping and once for the modulated hopping.
    phase_step = 1e-5
    field_difference = (np.exp(-1j * phase_step) - np.exp(1j * phase_step)).imag / (2 * phase_step)
    current_imag = field_difference * (forward - forward.transpose(0, 2, 1))
    del forward, kinetic
    bare_h = csr_matrix(h)
    bare_j_imag = csr_matrix(current_imag.sum(axis=0))
    energies, u = eigh(h, overwrite_a=True, check_finite=False)
    del h
    beta = elementary_charge * 1e-3 / (Boltzmann * temperature)
    log_z = logsumexp(-beta * energies)
    probabilities = np.exp(-beta * energies - log_z)
    # Contract Tr(ρj²) and [H,ρ] in the original occupation basis without any evolution.
    rho = (u * probabilities) @ u.T
    h_rho = bare_h @ rho
    commutator_residual = np.linalg.norm(h_rho - h_rho.T) / (
        np.max(abs(energies)) * np.linalg.norm(rho)
    )
    direct_zero = float(-(bare_j_imag @ bare_j_imag).multiply(rho.T).sum())
    phonon = float(oscillator_energies @ np.diag(rho))
    energy_parts = dict(electronic=float(2 * hopping_terms[0].multiply(rho.T).sum()),
                        phonon=phonon, holstein=float(onsite.multiply(rho.T).sum()) - phonon,
                        peierls=float(2 * hopping_terms[1].multiply(rho.T).sum()))
    diagnostics = dict(direct_trace_C0_meV2=direct_zero, Gibbs_energy_trace_meV=float(np.trace(h_rho)),
                       Gibbs_energy_parts_meV=energy_parts,
                       Gibbs_trace_error=float(abs(np.trace(rho) - 1.)),
                       Gibbs_commutator_Frobenius_over_Hnorm_rhonorm=float(commutator_residual))
    del rho, h_rho, bare_j_imag, bare_h
    for matrix in current_imag:
        matrix[:] = u.T @ matrix @ u
    del u
    angular = energies * (1e-18 * elementary_charge / hbar)
    phases = np.exp(1j * angular[:, None] * np.asarray(times)[None, :])
    weighted_bra = probabilities[:, None] * phases
    pairs = {}
    for i, first in enumerate("ep"):
        for j, second in enumerate("ep"):
            # j is imaginary in the real energy basis. The bilinear phase
            # contraction needs one D² work matrix and two D-by-time panels.
            strengths = -current_imag[i] * current_imag[j].T
            pairs[first + second] = np.sum(weighted_bra * (strengths @ phases.conj()), axis=0)
    total = current_imag.sum(axis=0)
    # S(ω)=∫dt exp(+iωt) C(t). For a positive gap E_n-E_m, the positive-frequency
    # line has weight p_m |j_mn|² and the reverse line has weight p_n |j_nm|².
    # Compare both independently evaluated matrix elements in each energy pair.
    gap_tol = 100 * np.finfo(float).eps * np.ptp(energies)
    error_sum, downward_sum, error_max, checked = 0., 0., 0., 0
    for m in range(size - 1):
        n = np.flatnonzero(energies[m+1:] - energies[m] > gap_tol) + m + 1
        if not len(n):
            continue
        upwards = probabilities[m] * total[m, n]**2
        downwards = probabilities[n] * total[n, m]**2
        absolute = abs(downwards - np.exp(-beta * (energies[n] - energies[m])) * upwards)
        error_sum += absolute.sum()
        downward_sum += downwards.sum()
        error_max = max(error_max, float(absolute.max()))
        checked += len(n)
    diagnostics.update(
        C0_trace_vs_Lehmann_relative=float(abs(sum(pairs.values())[0] - direct_zero) / direct_zero),
        spectral_KMS_max_weight_residual_over_C0=error_max / direct_zero,
        spectral_KMS_L1_over_downward_weight=float(error_sum / downward_sum) if downward_sum else None,
        nondegenerate_energy_pairs=checked,
        positive_frequency_convention="S(ω) = ∫ exp(+iωt) C(t) dt; E_n > E_m gives +ω",
    )
    return log_z, pairs, diagnostics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--temperature-k", type=float, default=300.)
    parser.add_argument("--times-fs", nargs="+", type=float, default=[0., 2., 4.])
    parser.add_argument("--compare-tnbt", action="store_true", help="Also record the comb result and its errors.")
    parser.add_argument("--step-fs", type=float, default=.25)
    parser.add_argument("--thermal-steps", type=int, default=64)
    parser.add_argument("--thermal-arm-rank", type=int, help="Gibbs arm rank (default the real-time arm rank).")
    parser.add_argument("--thermal-back-rank", type=int, help="Gibbs backbone rank (default the real-time backbone rank).")
    parser.add_argument("--arm-rank", type=int, default=32)
    parser.add_argument("--back-rank", type=int, default=144)
    parser.add_argument("--observability", choices=("none", "trace_only", "full"), default="none")
    parser.add_argument("--readout", choices=("direct", "symmetric"), default="direct")
    parser.add_argument("--guide-samples", type=int, default=6)
    parser.add_argument("--guide-rank", type=int, default=8)
    parser.add_argument("--dual-arm-rank", type=int, default=6)
    parser.add_argument("--dual-back-rank", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.levels < 1 or not np.isfinite(args.temperature_k) or args.temperature_k <= 0:
        parser.error("Choose positive finite temperature and oscillator dimensions.")
    sites, hopping, local, bond = CASES[args.case]
    local = tuple((*mode, args.levels) for mode in local)
    bond = tuple((*mode, args.levels) for mode in bond)
    times = np.asarray(args.times_fs, dtype=np.float64)
    if times[0] != 0. or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        parser.error("Start the time grid at zero and use increasing finite times.")
    dimension = sites * args.levels**(sites * (len(local) + len(bond)))
    origin = perf_counter()
    log_z, pairs, audit = lehmann(sites, hopping, local, bond, args.temperature_k, times)
    exact = sum(pairs.values())
    arrays = {"time_fs": times, "exact_log_z": log_z, "exact_correlation_meV2": exact,
              **{f"exact_C_{k}_meV2": v for k, v in pairs.items()}}
    metadata = {"case": args.case, "dimension": dimension, "sites": sites, "hopping_meV": hopping,
                "periodic": True, "local_modes": local, "bond_modes": bond, "temperature_K": args.temperature_k,
                "ED_wall_s": perf_counter() - origin, "ED_method": "real symmetric eigensystem, unsymmetrized Lehmann sum",
                "current": "uniform phase derivative, meV", "host": platform.node(),
                "slurm_job": os.environ.get("SLURM_JOB_ID"), "python": platform.python_version(),
                "numpy_version": np.__version__, "scipy_version": version("scipy"), "ED_dtype": str(exact.dtype),
                "ED_static_and_spectral_checks": audit}
    if args.compare_tnbt:
        from benchmarks.runtime import provenance
        from tnbt.transport import VibronicChain, equilibrium_current

        model = VibronicChain(sites, hopping, local, bond, periodic=True)
        origin = perf_counter()
        computed = equilibrium_current(
            model, args.temperature_k, times, step_fs=args.step_fs, thermal_steps=args.thermal_steps,
            arm_rank=args.arm_rank, back_rank=args.back_rank, observability=args.observability, components=True,
            guide_samples=args.guide_samples, guide_rank=args.guide_rank,
            dual_arm_rank=args.dual_arm_rank, dual_back_rank=args.dual_back_rank,
            thermal_arm_rank=args.thermal_arm_rank, thermal_back_rank=args.thermal_back_rank,
            readout=args.readout,
        )
        arrays["tnbt_correlation_meV2"] = computed["correlation_mev2"]
        arrays["tnbt_log_z"] = computed["log_z"]
        arrays.update({f"tnbt_C_{k}_meV2": v for k, v in computed["components_mev2"].items()})
        difference = arrays["tnbt_correlation_meV2"] - exact
        scale = abs(exact[0])
        elapsed = perf_counter() - origin
        if np.asarray(computed["correlation_mev2"]).dtype != np.dtype(np.complex128):
            raise TypeError("Expected complex128 from equilibrium_current.")
        metadata.update(provenance(), tnbt_wall_s=elapsed, log_z_error=float(computed["log_z"] - log_z),
                        thermal_energy_error_meV=float(computed["diagnostics"]["thermal_energy_mev"]
                                                      - audit["Gibbs_energy_trace_meV"]),
                        thermal_energy_part_errors_meV={
                            k: float(computed["diagnostics"]["thermal_energy_parts_mev"][k] - v)
                            for k, v in audit["Gibbs_energy_parts_meV"].items()
                        },
                        tnbt_C0_vs_direct_trace_relative=float(
                            abs(arrays["tnbt_correlation_meV2"][0] - audit["direct_trace_C0_meV2"]) / scale),
                        max_real_error_over_C0=float(np.max(abs(difference.real)) / scale),
                        max_imag_error_over_C0=float(np.max(abs(difference.imag)) / scale),
                        rms_real_error_over_C0=float(np.sqrt(np.mean(difference.real**2)) / scale),
                        rms_imag_error_over_C0=float(np.sqrt(np.mean(difference.imag**2)) / scale),
                        max_channel_error_over_C0={k: float(np.max(abs(computed["components_mev2"][k] - pairs[k])) / scale)
                                                   for k in pairs}, tnbt_diagnostics=computed["diagnostics"],
                        step_fs=args.step_fs, thermal_steps=args.thermal_steps,
                        arm_rank=args.arm_rank, back_rank=args.back_rank, observability=args.observability,
                        guide_samples=args.guide_samples, guide_rank=args.guide_rank, readout=args.readout,
                        dual_arm_rank=args.dual_arm_rank, dual_back_rank=args.dual_back_rank)
    from benchmarks.runtime import save_npz
    save_npz(args.output, **arrays, meta=json.dumps(metadata, allow_nan=False))
    print(json.dumps({k: v for k, v in metadata.items() if k != "tnbt_diagnostics"}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
