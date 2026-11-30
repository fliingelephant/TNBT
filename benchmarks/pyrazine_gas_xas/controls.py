"""Independent molecular operator, thermal moment, and small dense-block controls."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.special import roots_hermite

from .model import (C1, C2, GV, HBAR, K_B, SOURCES, TREE_ORDER, build_model, potential_values,
                    primitive_dimensions, read_operator, rows)

_TRANSITIONS = ((0, 21), (0, 1), (0, 3))
_INTERSTATE = ((20, 21), (1, 3), (2, 3), (3, 4))


def moments(model, temperature, *, continuum):
    # Each independent coordinate contributes an additive mean and centered variance.
    mean = np.zeros(7)
    variance = np.zeros(7)
    op = model.operator
    selected = (*GV, *C1)
    block_terms = None if continuum else model.block(selected)[1]
    for j, (mode, eps) in enumerate(zip(model.modes, model.frequencies)):
        if continuum:
            nodes, weights = roots_hermite(48)
            nbar = 1 / np.expm1(eps / (K_B * temperature)) if temperature else 0.
            points = np.sqrt(2 * nbar + 1) * nodes
            weights /= np.sqrt(np.pi)
            values = {}
            for (pair, symbol), c in op.products[mode - 1].items():
                if pair is not None:
                    values[pair] = values.get(pair, 0.) + c * potential_values(symbol, points, op.morse)
            samples = [values.get((b, b), 0.) - values.get((a, a), 0.) for a, b in _TRANSITIONS]
            samples.extend(values.get(pair, 0.) for pair in _INTERSTATE)
            for i, v in enumerate(samples):
                average = np.sum(weights * v)
                mean[i] += average
                variance[i] += np.sum(weights * (v - average) ** 2)
        else:
            thermal = model.thermal[j]
            for i, (a, b) in enumerate((*_TRANSITIONS, *_INTERSTATE)):
                ia, ib = selected.index(a), selected.index(b)
                action = np.zeros_like(thermal)
                for e, h in block_terms[j]:
                    factor = e[ib, ib] - e[ia, ia] if i < 3 else e[ia, ib]
                    if factor:
                        action += factor * (h @ thermal)
                average = np.vdot(thermal, action).real
                mean[i] += average
                variance[i] += np.linalg.norm(action - average * thermal) ** 2
    energy = op.electronic.diagonal().real
    for i, (a, b) in enumerate(_TRANSITIONS):
        mean[i] += energy[b] - energy[a]
    # Independent mode contributions to |V_ab|² include coherent nonzero means.
    square = variance[3:] + mean[3:] ** 2
    gap_variance = variance[0] + square[0]
    leak = square[1:] / HBAR ** 2
    return dict(mean_ground_X2_absorption_eV=mean[0],
                intrinsic_energy_variance_eV2=gap_variance,
                intrinsic_energy_std_eV=np.sqrt(gap_variance),
                S3_to_S1_per_fs2=leak[0], S3_to_S2_per_fs2=leak[1], S3_to_S4_per_fs2=leak[2],
                total_out_of_S3_per_fs2=leak.sum(),
                mean_ground_S1_absorption_eV=mean[1], mean_ground_S3_absorption_eV=mean[2])


def dense_control(variant):
    """Construct potentials pointwise and KE from exact derivative matrix elements."""
    model = build_model(variant, modes=(1, 7, 24), dimensions=(3, 3, 4), temperature=0.)
    op = model.operator
    n = int(np.prod(model.dimensions))
    atom = np.eye(24)
    indices = np.arange(n)
    direct = np.kron(op.electronic.real, np.eye(n)).reshape(24, n, 24, n)
    for j, (mode, d) in enumerate(zip(model.modes, model.dimensions)):
        q, weight = roots_hermite(d)
        phi = np.empty((d, d))
        phi[:, 0] = np.sqrt(weight / np.sqrt(np.pi))
        phi[:, 1] = np.sqrt(2) * q * phi[:, 0]
        for k in range(2, d):
            phi[:, k] = (np.sqrt(2) * q * phi[:, k-1] - np.sqrt(k-1) * phi[:, k-2]) / np.sqrt(k)
        derivative = np.zeros((d+1, d))
        for k in range(d):
            if k:
                derivative[k-1, k] = np.sqrt(k/2)
            derivative[k+1, k] = -np.sqrt((k+1)/2)
        ke = phi @ (derivative.T @ derivative / 2) @ phi.T
        left = np.eye(int(np.prod(model.dimensions[:j])))
        right = np.eye(int(np.prod(model.dimensions[j+1:])))
        x = q[np.unravel_index(indices, model.dimensions)[j]]
        for (pair, symbol), coefficient in op.products[mode - 1].items():
            if symbol == "KE":
                direct += (coefficient * atom[:, None, :, None]
                           * np.kron(left, np.kron(ke, right))[None, :, None, :])
                continue
            if symbol.startswith("q"):
                power = int(symbol[2:]) if "^" in symbol else 1
                value = coefficient * x ** power
            else:
                depth, alpha, x0, offset = op.morse[symbol]
                value = coefficient * (depth * (1 - np.exp(-alpha * (x-x0))) ** 2 + offset)
            for a, b in ((k, k) for k in range(24)) if pair is None else {pair, pair[::-1]}:
                direct[a, indices, b, indices] += value
    direct = direct.reshape(24*n, 24*n)
    active = (*GV, *C1, *C2)
    e0, terms, _ = model.block(active)
    compiled = np.kron(e0, np.eye(n))
    for j, group in enumerate(terms):
        left = np.eye(int(np.prod(model.dimensions[:j])))
        right = np.eye(int(np.prod(model.dimensions[j+1:])))
        for e, h in group:
            compiled += np.kron(e, np.kron(left, np.kron(h, right)))
    keep = np.concatenate([i*n + indices for i in active])
    discard = np.setdiff1d(np.arange(24*n), keep)
    error = np.max(np.abs(compiled - direct[np.ix_(keep, keep)]))
    closure = np.max(np.abs(direct[np.ix_(keep, discard)]))
    # The scalar core loss commutes with the Hermitian core block.
    core = np.concatenate([i*n + indices for i in C1])
    hc = direct[np.ix_(core, core)] - 402.3 * np.eye(len(core))
    loss = np.repeat(op.electronic.diagonal().imag[list(C1)], n)
    dt = model.lifetime_fs
    full = expm((-1j * dt / HBAR) * (hc + 1j * np.diag(loss)))
    factored = np.exp(-.5) * expm((-1j * dt / HBAR) * hc)
    decay_error = np.max(np.abs(full - factored))
    np.testing.assert_allclose([error, closure, decay_error], 0., atol=2.e-12)
    return dict(modes=list(model.modes), dimensions=list(model.dimensions), full_dimension=24*n,
                active_dimension=len(keep), max_element_error_eV=error,
                max_unreachable_coupling_eV=closure, max_core_propagator_error_at_tau=decay_error)


def run():
    reference = {(r["condition"], float(r["temperature_K"])): r
                 for r in rows("pyrazine_model_moment_checks.tsv")}
    assignment_rows = rows("sala_interstate_assignments.tsv")
    quadratic_rows = rows("sala_quadratic_assignments.tsv")
    mode_table = rows("freibert_normal_modes.tsv")
    electronic_table = rows("freibert_electronic_states.tsv")
    output = {}
    for variant in SOURCES:
        operator = read_operator(variant)
        count = (len(operator.parameters), len(operator.morse), operator.term_count)
        assert count == (708, 9, 687 if variant in ("literal", "sala") else 691), count
        model = build_model(variant)
        np.testing.assert_allclose(np.diag(operator.electronic.real),
                                   [float(r["vertical_energy_eV"]) for r in electronic_table],
                                   atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(np.diag(operator.electronic.imag),
                                   [0.] * 20 + [-HBAR / (2 * model.lifetime_fs)] * 4, atol=1.e-14)
        np.testing.assert_allclose(model.frequencies,
                                   [float(mode_table[j-1]["frequency_eV_operator"])
                                    for j in model.modes], rtol=1.e-15)
        for row in assignment_rows:
            origin = "literal" if variant == "literal" else "Sala"
            pair = tuple(sorted(int(row[origin + suffix][1:]) for suffix in ("_initial", "_final")))
            mode = int(row["operator_mode"])
            np.testing.assert_allclose(operator.products[mode-1][pair, "q"], float(row["lambda_eV"]),
                                       rtol=0., atol=1.e-14)
        for row in quadratic_rows:
            state, mode = int(row["electronic_state"][1:]), int(row["operator_mode"])
            value = float(row["literal_gamma_eV" if variant == "literal" else "Sala_table5_gamma_eV"])
            expected = value if variant == "sala_gamma" else .5 * value
            np.testing.assert_allclose(operator.products[mode-1][(state, state), "q^2"], expected,
                                       atol=1.e-14, rtol=0.)
        for row in rows("freibert_transition_dipoles.tsv"):
            np.testing.assert_allclose(operator.parameters[row["operator_parameter"]],
                                       float(row["positive_scalar_au"]), rtol=0., atol=1.e-14)
        records = []
        for temperature in (0., 293.15, 324.15):
            m = build_model(variant, temperature=temperature)
            exact = moments(m, temperature, continuum=True)
            finite = moments(m, temperature, continuum=False)
            refined = build_model(variant, temperature=temperature,
                                  dimensions=tuple(d+4 for d in primitive_dimensions(TREE_ORDER)))
            fine = moments(refined, temperature, continuum=False)
            residuals = {}
            for key, value in exact.items():
                if key.startswith(("mean_ground_S1", "mean_ground_S3")):
                    continue
                core = key.startswith(("mean_", "intrinsic_"))
                restored = variant != "literal" and (not core or variant != "sala")
                source = reference["symmetry_and_Morse_restored" if restored else "literal", temperature]
                residuals[key] = value - float(source[key])
            np.testing.assert_allclose(list(residuals.values()), 0., atol=1.e-8)
            if temperature == 324.15:
                uv_expected = {"primary": 4.767771383331988, "sala": 4.767771383331988,
                               "sala_gamma": 4.745542766663976}
                if variant in uv_expected:
                    np.testing.assert_allclose(exact["mean_ground_S3_absorption_eV"],
                                               uv_expected[variant], atol=3.e-12, rtol=0.)
            records.append(dict(temperature_K=temperature, continuous=exact, source_residuals=residuals,
                                published_grid=finite, grid_plus_four=fine,
                                ancilla_dimensions=m.ancillas, omitted_thermal_mass=m.omitted_thermal_mass,
                                joint_vacuum_probability=float(np.prod(-np.expm1(-m.frequencies / (K_B * temperature))))
                                if temperature else 1.))
        output[variant] = dict(scalars=count[0], function_labels=count[1], product_terms=count[2],
                               dense_control=dense_control(variant), moments=records)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(f"Verified {len(data)} operators against thermal moments and dense controls.")
