"""Replay one valence cut on an exact four-mode packet and measure its detector error."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from tnbt import bt
from tnbt.checkpoint import OpticalCheckpoint
from tnbt.vibronic_response import GaussianPump, spectral_kernel
from .dense_xas import FRAME, eigensystem, pump_packets, source_ensemble
from .model import C1, C2, G, HBAR, V, build_model
from .score import ENERGIES


@jax.jit
def split(matrix, weight):
    left, right = bt._cut(matrix, 4, weight=weight)
    return left @ right


def tensor(eigenstate, vectors, model):
    """Undo the spectral basis and interleave each oscillator with its purification index."""
    dims, ancillas = model.dimensions, model.ancillas
    n = len(dims)
    axes = (0, *(j for i in range(1, n + 1) for j in (i, i + n)))
    dvr = (vectors @ eigenstate).reshape(-1, *dims, *ancillas)
    return dvr.transpose(axes).reshape(-1, *np.multiply(dims, ancillas))


def suffixes(path, axis):
    guides = {}
    settings = {}
    for label, directory in (("original", "guides4"), ("half", "guides4-half"), ("quarter", "guides4-quarter")):
        file = path / directory / f"guides-{axis}.npz"
        with np.load(file) as archive:
            _, identity, _ = json.loads(str(archive["manifest"]))
        payload = OpticalCheckpoint(file, identity).load()
        settings[label] = json.loads(payload["setup"])
        weights = {}
        for order in (1, 2):
            cores, heads = payload["valence"][order]
            basis = np.ones((1, 1), dtype=np.complex128)
            for site in range(len(cores)-1, 1, -1):
                basis = (cores[site] @ basis).reshape(cores[site].shape[0], -1)
                np.testing.assert_allclose(basis @ basis.conj().T, np.eye(len(basis)), atol=2e-13)
                weights[order, site] = heads[site] @ basis
        guides[label] = weights
    return guides, settings


def detector(packets, steps, phases, dipoles, kernels, *, differentiate):
    """Independent dense physical two-band signal and gradients at each probe lag."""
    launch = steps[0]
    signal = np.zeros(len(ENERGIES))
    e0, h0 = packets[launch][1:]
    gradients = {}
    if differentiate:
        for step in steps:
            gradients[step] = (np.zeros((len(ENERGIES), *e0.shape), dtype=np.complex128),
                               np.zeros((len(ENERGIES), *h0.shape), dtype=np.complex128))
    for weight, core, mg, me in dipoles:
        ground, excited, second = packets[launch]
        launch_g, launch_e, launch_h = mg @ ground, me @ excited, mg @ second
        for u, step in enumerate(steps):
            g, e, h = packets[step]
            pg, pe = (p[u, :, None] for p in phases[core])
            g, e, h = mg @ g, me @ e, mg @ h
            w = weight * kernels[:, u]
            corr = np.vdot(h, pg*launch_g) + np.vdot(e, pe*launch_e) + np.vdot(g, pg*launch_h)
            signal += (w * corr).real
            if differentiate:
                # Real variations of the evolving bra and the launched ket both contribute.
                a = w[:, None, None]
                gradients[step][0][:] += a * (me.conj().T @ (pe*launch_e))
                gradients[step][1][:] += a * (mg.conj().T @ (pg*launch_g))
                gradients[launch][0][:] += a.conj() * (me.conj().T @ (pe.conj()*e))
                gradients[launch][1][:] += a.conj() * (mg.conj().T @ (pg.conj()*g))
    return signal, gradients


def audit(source, axis):
    with np.load(source / "dense-split" / "dense-correlations.npz") as ref:
        settings = json.loads(str(ref["settings"]))
        modes, dims = settings["modes"], settings["dimensions"]
        model = build_model(settings["variant"], modes=modes, dimensions=dims, temperature=settings["temperature"],
                            thermal_tail=settings["thermal_tail"])
        target = int(np.flatnonzero(ref["delay_fs"] == 90.)[0])
        lag = ref["lag_fs"]
        kernels = spectral_kernel(ENERGIES, lag, FRAME, shift_eV=float(ref["shift_eV"]), lifetime_fs=8., fwhm_eV=.4)
        reference = ref["correlation"][..., target, :] @ kernels.T
    guides, training = suffixes(source, axis)
    ig, ug = eigensystem(model, G)
    ie, ue = eigensystem(model, V)
    pump = GaussianPump(settings["pump_eV"], settings["pump_fwhm_fs"], settings["intensity_W_cm2"])
    ie -= pump.photon_eV
    dt = settings["dt"]
    start = settings["start_fs"]
    series = start + dt * np.arange(round((90. + lag[-1] - start)/dt) + 1)
    steps = np.rint((90. + lag - start) / dt).astype(int)
    times = (-10., 0., 30., 60., 90.)
    cuts = np.rint((np.array(times) - start) / dt).astype(int)
    required = set(steps) | set(cuts)
    fg = np.exp(-1j * np.outer(series - start, ig)/HBAR)
    fe = np.exp(-1j * np.outer(series - start, ie)/HBAR)
    nuclear = np.eye(len(ig))
    pa = "xy".index(axis)
    mu = ue.conj().T @ np.kron(model.pump[pa, 1:, :1], nuclear) @ ug
    thermal, mass = source_ensemble(model, settings["temperature"])
    initial = (ug.conj().T @ thermal) * np.sqrt(mass)
    packets = {k: state for k, state in enumerate(pump_packets(series, ig, ie, initial, mu, pump.coupling, "split"))
               if k in required}

    # In the interaction picture a perturbation to e1 is constant. Its contribution
    # to g2 is minus the adjoint of the integrated pump generator acting on e1.
    integral = np.zeros_like(mu, dtype=np.complex128)
    integrals = {}
    previous = None
    for k, time in enumerate(series):
        drive = (1j / HBAR * pump.coupling(time)) * fe[k].conj()[:, None] * mu * fg[k]
        if previous is not None:
            integral += .5 * dt * (drive + previous)
        if k in required:
            integrals[k] = integral.copy()
        previous = drive

    phases, dipoles = [], []
    quadratic = np.zeros((len(ENERGIES), len(ie), len(ie)), dtype=np.complex128)
    conjugate_evolution = np.exp(1j * np.outer(lag/HBAR, ie))
    angular = (3/15 if axis == "x" else 1/15, 1/15)
    for core, states in enumerate((C1, C2)):
        energies, vectors = eigensystem(model, states)
        phase = np.exp(-1j * np.outer(lag/HBAR, energies - FRAME))
        phases.append((phase, phase * np.exp(1j * lag[:, None] * pump.photon_eV/HBAR)))
        gaps = np.einsum("bu,ui,uc->bic", kernels, conjugate_evolution, phases[-1][1], optimize=True)
        for pr, coord in enumerate((0, 2)):
            moments = model.probe[coord, 2*core:2*core+2]
            mg = vectors.conj().T @ np.kron(moments[:, :1], nuclear) @ ug
            me = vectors.conj().T @ np.kron(moments[:, 1:], nuclear) @ ue
            dipoles.append((angular[pr], core, mg, me))
            quadratic += angular[pr] * ((gaps * me.conj().T) @ me)
    signal, sources = detector(packets, steps, phases, dipoles, kernels, differentiate=True)
    archived = angular @ reference[pa].sum(axis=1).real
    forward_error = float(np.linalg.norm(signal - archived)/np.linalg.norm(archived))
    np.testing.assert_allclose(signal, archived, rtol=3e-9, atol=0.)
    # Transfer the exact probe derivatives to any cut before launch in one backward calculation.
    gradient_e = np.zeros((len(ENERGIES), *packets[steps[0]][1].shape), dtype=np.complex128)
    gradient_h = np.zeros((len(ENERGIES), *initial.shape), dtype=np.complex128)
    for step, (de, dh) in sources.items():
        dh = fg[step].conj()[:, None] * dh
        gradient_h += dh
        gradient_e += fe[step].conj()[:, None] * de - integrals[step] @ dh

    # Check the transported derivative by perturbing both orders well before probe launch.
    k = cuts[1]
    perturb_e, perturb_h = packets[k][1:]
    de = fe[k].conj()[:, None] * perturb_e
    dh = fg[k].conj()[:, None] * perturb_h
    analytic = ((gradient_e + integrals[k] @ gradient_h).conj() * de).sum(axis=(1, 2)).real
    analytic += (gradient_h.conj() * dh).sum(axis=(1, 2)).real
    # Independently propagate the perturbation with the physical half-kick / free / half-kick split.
    pe, ph = perturb_e.copy(), perturb_h.copy()
    varied = {}
    probe_steps = set(steps)
    ue_step = np.exp(-1j * dt/HBAR * ie)[:, None]
    ug_step = np.exp(-1j * dt/HBAR * ig)[:, None]
    for step in range(k, steps[-1]+1):
        if step in probe_steps:
            varied[step] = pe.copy(), ph.copy()
        if step < steps[-1]:
            ph += .5j * dt/HBAR * pump.coupling(series[step]) * (mu.conj().T @ pe)
            pe, ph = ue_step * pe, ug_step * ph
            ph += .5j * dt/HBAR * pump.coupling(series[step+1]) * (mu.conj().T @ pe)
    signed = []
    for sign in (-1, 1):
        changed = {s: (packets[s][0], packets[s][1] + sign * pe, packets[s][2] + sign * ph)
                   for s, (pe, ph) in varied.items()}
        signed.append(detector(changed, steps, phases, dipoles, kernels, differentiate=False)[0])
    difference = .5 * (signed[1] - signed[0])
    derivative_error = float(np.linalg.norm(difference - analytic)/np.linalg.norm(difference))
    np.testing.assert_allclose(analytic, difference, rtol=2e-9, atol=0.)

    # The probe is bilinear. Only the e1/e1 pathway has a quadratic remainder for these perturbations.
    de_launch = varied[steps[0]][0]
    second_difference = .5 * (signed[1] + signed[0]) - signal
    second_exact = (de_launch.conj() * (quadratic @ de_launch)).sum(axis=(1, 2)).real
    np.testing.assert_allclose(second_exact, second_difference, rtol=2e-9, atol=0.)
    n = len(dims)
    to_nuclear = (0, *range(1, 2*n, 2), *range(2, 2*n+1, 2))
    rows = []
    for time, k in zip(times, cuts, strict=True):
        previous_e = fe[k, :, None] * (gradient_e + integrals[k] @ gradient_h)
        previous_h = fg[k, :, None] * gradient_h
        for order, (basis, gradient) in enumerate(((ue, previous_e), (ug, previous_h)), start=1):
            state = tensor(packets[k][order], basis, model)
            detectors = np.stack([tensor(g, basis, model) for g in gradient])
            for site in range(2, len(dims)+1):
                left = int(np.prod(state.shape[:site]))
                matrix = state.reshape(left, -1)
                true = detectors.reshape(len(ENERGIES), *matrix.shape)
                for label, weights in [(None, None), *guides.items()]:
                    weight = None if weights is None else weights[order, site]
                    compressed = np.asarray(split(matrix, weight))
                    delta = compressed - matrix
                    observed = (true.conj() * delta).sum(axis=(1, 2)).real
                    row = dict(pump=axis, time_fs=time, order=order, before_mode=modes[site-1], guide=label or "svd",
                               state_relative_loss=float(np.linalg.norm(delta)/np.linalg.norm(matrix)),
                               linear_marker_change_cm2=observed.tolist())
                    remainder = np.zeros(len(ENERGIES))
                    if order == 1:
                        unpacked = delta.reshape(-1, *(j for pair in zip(dims, model.ancillas) for j in pair))
                        dvr = unpacked.transpose(to_nuclear).reshape(len(ie), -1)
                        change = (fe[steps[0]] * fe[k].conj())[:, None] * (ue.conj().T @ dvr)
                        remainder = (change.conj() * (quadratic @ change)).sum(axis=(1, 2)).real
                    row["exact_marker_change_cm2"] = (observed + remainder).tolist()
                    if weight is not None:
                        measured = matrix @ weight.conj().T
                        row["trained_action_relative_loss"] = float(np.linalg.norm(delta @ weight.conj().T)/np.linalg.norm(measured))
                        action_sv = np.linalg.svd(measured, compute_uv=False)
                        row["action_relative_sv"] = (action_sv / action_sv[0]).tolist()
                        _, singular, right = np.linalg.svd(weight, full_matrices=False)
                        rank = int((singular > singular[0]*max(weight.shape)*np.finfo(float).eps).sum())
                        visible = right[:rank].conj().T
                        captured = np.linalg.norm(true @ visible, axis=(1, 2))**2 / np.linalg.norm(true, axis=(1, 2))**2
                        row.update(guide_rank=rank, guide_head_relative_sv=(singular/singular[0]).tolist(),
                                   exact_gradient_mass_captured=captured.tolist())
                    rows.append(row)
    return dict(forward_relative_error=forward_error, directional_derivative_relative_error=derivative_error,
                quadratic_coefficient_relative_error=float(np.linalg.norm(second_exact-second_difference)/np.linalg.norm(second_exact)),
                parallel_contribution_at_90_cm2=signal.tolist(), training=training, cuts=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reduced", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {axis: audit(args.reduced, axis) for axis in "xy"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
