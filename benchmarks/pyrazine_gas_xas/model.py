"""Compile the archived Heidelberg operators to shared-coordinate Hamiltonians in eV."""
import csv
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import re

import numpy as np
from scipy.linalg import eigh_tridiagonal

DATA = Path(__file__).with_name("data")
G, V, GV = (0,), (1, 2, 3, 4), tuple(range(5))
C1, C2 = (20, 21), (22, 23)
# Primitive leaves in Freibert et al., JCTC 2024, Fig. 1.
TREE_ORDER = (7, 3, 11, 15, 20, 24, 4, 19, 5, 8, 16, 1, 10, 22,
              17, 12, 14, 13, 18, 9, 23, 2, 6, 21)
SOURCES = {"literal": "freibert_24state_24mode.op", "sala": "freibert_sala_restored.op",
           "primary": "pyrazine_primary.op", "sala_gamma": "pyrazine_primary.op"}
HBAR = 0.6582119569509067  # eV fs
K_B = 8.617333262145e-5  # eV/K
HARTREE = 27.211386245981  # eV


def rows(filename):
    with (DATA / filename).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def scalar(expression, parameters):
    """Evaluate the products and ratios in the Heidelberg file, in atomic units."""
    factors = re.split(r"([*/])", expression.strip())
    result, operation = 1., "*"
    for factor in factors:
        if factor in ("*", "/"):
            operation = factor
            continue
        token = factor.strip().lstrip("+-")
        if token == "I":
            value = 1j
        elif token in parameters:
            value = parameters[token]
        else:
            value = float(token)
        if factor.strip().startswith("-"):
            value = -value
        result = result * value if operation == "*" else result / value
    return result


@dataclass
class Operator:
    parameters: dict
    morse: dict
    electronic: np.ndarray
    # Each nuclear coordinate stores a map (electronic pair, nuclear primitive) -> scalar.
    products: tuple
    term_count: int


@cache
def read_operator(variant):
    text = (DATA / SOURCES[variant]).read_text()

    def section(name):
        match = re.search(rf"^{name}-SECTION\s*$([\s\S]*?)^end-{name}-section\s*$",
                          text, flags=re.M | re.I)
        return [clean for line in match.group(1).splitlines()
                if (clean := line.partition("#")[0].strip())]

    parameters = {}
    units = {"ev": 1 / HARTREE, "fs": HARTREE / HBAR}
    for line in section("parameter"):
        name, definition = (item.strip() for item in line.split("="))
        expr, comma, unit = definition.partition(",")
        parameters[name] = scalar(expr, parameters) * (units[unit.strip()] if comma else 1.)
    morse = {}
    for line in section("labels"):
        label, args = re.fullmatch(r"(\w+)\s*=\s*morse1\[([^\]]+)\]", line).groups()
        depth, alpha, center, offset = (parameters[key.strip()] for key in args.split(","))
        morse[label] = depth * HARTREE, alpha, center, offset * HARTREE
    electronic = np.zeros((24, 24), dtype=np.complex128)
    products = tuple({} for _ in range(24))
    term_count = 0
    for line in section("hamiltonian"):
        if line.startswith(("modes", "---")):
            continue
        expression, *legs = (item.strip() for item in line.split("|"))
        pair, mode, op = None, None, None
        for leg in legs:
            number, symbol = leg.split()
            if int(number) == 25:
                a, b = map(int, re.fullmatch(r"S(\d+)&(\d+)", symbol).groups())
                pair = tuple(sorted((a - 1, b - 1)))
            else:
                mode, op = int(number), symbol
        c = scalar(expression, parameters) * (1. if op in morse else HARTREE)
        if mode is None:
            a, b = pair
            electronic[a, b] += c
            if a != b:
                electronic[b, a] += c
        else:
            if variant == "sala_gamma" and re.fullmatch(r"0\.5\*gamma[2345]_\d+_\d+", expression):
                c *= 2
            key = (pair, op)
            terms = products[mode - 1]
            terms[key] = terms.get(key, 0.) + c
        term_count += 1
    return Operator(parameters, morse, electronic, products, term_count)


def potential_values(op, points, morse):
    if op == "q":
        return points
    if op in ("q^2", "q^4"):
        return points ** int(op[-1])
    depth, alpha, center, offset = morse[op]
    return depth * np.expm1(-alpha * (points - center)) ** 2 + offset


@cache
def oscillator(dimension):
    """Hermite DVR nodes, transform from number states, and projected -d²/dQ² / 2."""
    n = np.arange(dimension, dtype=np.float64)
    q, vectors = eigh_tridiagonal(np.zeros(dimension), np.sqrt(n[1:] / 2), lapack_driver="stev")
    transform = vectors.T.copy()
    # Fix the arbitrary eigenvector phases to the positive oscillator ground function.
    transform *= np.sign(transform[:, :1])
    kinetic = np.diag((n + .5) / 2)
    off = np.sqrt(n[1:-1] * n[2:]) / -4
    kinetic += np.diag(off, 2) + np.diag(off, -2) if dimension >= 2 else 0.
    return q, transform, transform @ kinetic @ transform.T


@dataclass
class MolecularModel:
    variant: str
    operator: Operator
    modes: tuple
    dimensions: tuple
    ancillas: tuple
    frequencies: np.ndarray
    thermal: tuple
    omitted_thermal_mass: float
    pump: np.ndarray
    probe: np.ndarray
    lifetime_fs: float

    def free_modes(self, t_fs):
        """Exact finite-grid evolution of the order-zero purified ground packet."""
        modes = []
        for thermal, omega in zip(self.thermal, self.frequencies):
            d, a = thermal.shape
            energy = np.arange(a, dtype=np.float64) + .5
            # Top number state lacks the |d> intermediate in the DVR q²/2.
            if a == d:
                energy[-1] -= d / 4
            modes.append(thermal * np.exp((-1j * t_fs / HBAR) * omega * energy))
        return tuple(modes)

    def block(self, states, shift=0.):
        """Rectangular-transition manifolds share the same ordered physical coordinates."""
        states = tuple(states)
        n = len(states)
        electronic = self.operator.electronic[np.ix_(states, states)].real.copy() - shift * np.eye(n)
        terms = []
        for mode, d in zip(self.modes, self.dimensions):
            q, _, kinetic = oscillator(d)
            common = np.zeros((d, d))
            pot = np.zeros((n, n, d))
            for (pair, op), coefficient in self.operator.products[mode - 1].items():
                if coefficient == 0.:
                    continue
                if pair is None:
                    common += coefficient * (kinetic if op == "KE" else
                                             np.diag(potential_values(op, q, self.operator.morse)))
                elif pair[0] in states and pair[1] in states:
                    i, j = sorted((states.index(pair[0]), states.index(pair[1])))
                    pot[i, j] += coefficient * potential_values(op, q, self.operator.morse)
            local = [(np.eye(n), common + np.diag(pot[0, 0]))]
            for i in range(n):
                for j in range(i, n):
                    values = pot[i, j] - pot[0, 0] if i == j else pot[i, j]
                    if np.any(values):
                        e = np.zeros((n, n))
                        e[i, j] = e[j, i] = 1.
                        local.append((e, np.diag(values)))
            terms.append(tuple(local))
        return electronic, tuple(terms), self.ancillas


def primitive_dimensions(modes=TREE_ORDER, scale=1., cap=None):
    dims = [int(row["HO_DVR_grid_points_JCTC_fig1"]) for row in rows("freibert_normal_modes.tsv")]
    return tuple(min(int(np.ceil(scale * dims[j-1])), cap) if cap else int(np.ceil(scale * dims[j-1]))
                 for j in modes)


def build_model(variant="primary", *, modes=TREE_ORDER, dimensions=None, temperature=324.15,
                thermal_tail=1.e-8):
    """Prepare primitive Hermite grids, physical dipoles, and a truncated harmonic Gibbs ensemble."""
    modes = tuple(modes)
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= set(range(1, 25)):
        raise ValueError("Use distinct operator mode indices from 1 to 24.")
    if temperature < 0 or not 0 < thermal_tail < 1:
        raise ValueError("Temperature must be nonnegative and thermal_tail must lie in (0, 1).")
    if dimensions is None:
        dimensions = primitive_dimensions(modes)
    elif np.ndim(dimensions) == 0:
        dimensions = (int(dimensions),) * len(modes)
    dimensions = tuple(dimensions)
    if len(dimensions) != len(modes) or any(d < 1 for d in dimensions):
        raise ValueError("Supply a positive primitive dimension for each selected mode.")
    operator = read_operator(variant)
    frequencies = HARTREE * np.array([operator.parameters[f"omega_{j}"] for j in modes])
    if temperature:
        logq = -frequencies / (K_B * temperature)
        ancillas = tuple(map(int, np.clip(np.ceil(np.log(thermal_tail / len(modes)) / logq), 1, dimensions)))
        omitted = -np.expm1(np.sum(np.log1p(-np.exp(logq * ancillas))))
    else:
        ancillas = (1,) * len(modes)
        omitted = 0.
    thermal = []
    for omega, d, a in zip(frequencies, dimensions, ancillas):
        _, transform, _ = oscillator(d)
        weights = np.exp(-omega * np.arange(a) / (K_B * temperature)) if temperature else np.ones(1)
        thermal.append(transform[:, :a] * np.sqrt(weights / weights.sum()))
    pump, probe = np.zeros((3, 5, 5)), np.zeros((3, 4, 5))
    for row in rows("freibert_transition_dipoles.tsv"):
        if row["light_interaction"] == "RIXS":
            continue
        axis = "xyz".index(row["axis_in_paper_irrep_convention"])
        initial, final = int(row["initial"][1:]), int(row["final"][1:])
        value = operator.parameters[row["operator_parameter"]]
        if row["light_interaction"] == "pump":
            pump[axis, initial, final] = pump[axis, final, initial] = value
        else:
            probe[axis, final - 1, initial] = value
    lifetime = operator.parameters["L_t"] * HBAR / HARTREE
    return MolecularModel(variant, operator, modes, dimensions, ancillas, frequencies,
                          tuple(thermal), float(omitted), pump, probe, lifetime)
