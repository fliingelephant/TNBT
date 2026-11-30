"""Finite-pump, linear-probe response of molecular wavepackets.

All times are in fs, electronic energies in eV and dipoles in atomic units.
An order-two rotating-wave pump occupies ground, excited, and ground sectors
at successive perturbation orders. The core propagators act on one copy per
order, with a common photon rotating frame relative to each source sector.
"""
from dataclasses import dataclass

import numpy as np

from tnbt.vibronic import (HBAR_EV_FS, VibronicHamiltonian, combine, electronic_apply, fit_guide,
                           inner)


# In atomic units a line polarized along the field has integrated cross section
# 4 pi^2 alpha E |mu|^2 a0^2. Convert the causal time integral from fs to 1/eV.
CROSS_SECTION = 4 * np.pi / 137.035999177 * (5.29177210544e-9)**2 / HBAR_EV_FS


@dataclass(frozen=True)
class GaussianPump:
    photon_eV: float
    intensity_fwhm_fs: float
    peak_w_cm2: float
    rotating_wave: bool = True
    carrier_phase: float = 0.

    def coupling(self, time_fs):
        """Positive-frequency envelope of an electric dipole of one a.u., in eV."""
        peak = 0.5 * 27.211386245981 * np.sqrt(self.peak_w_cm2 / 3.5094452e16)
        return peak * np.exp(-2 * np.log(2.) * (time_fs / self.intensity_fwhm_fs)**2)

    @property
    def spectral_fwhm_eV(self):
        return 4 * np.log(2.) * HBAR_EV_FS / self.intensity_fwhm_fs


class PumpHierarchy:
    """Symmetric propagation of the three coherent orders in a rotating frame.

    The electronic matrix lift contains the two raising-in-order dipole blocks.
    Its square carries the second-order coincident interaction.
    """

    def __init__(self, hamiltonian, upward, downward, pulse):
        self.hamiltonian = hamiltonian
        self.up = np.asarray(upward, dtype=np.complex128)
        self.down = np.asarray(downward, dtype=np.complex128)
        phase = 1. if pulse.rotating_wave else np.exp(-1j * pulse.carrier_phase)
        self.lift = phase * self.up + phase.conjugate() * self.down
        self.lift2 = self.lift @ self.lift
        self.identity = np.eye(len(upward), dtype=np.complex128)
        self.pulse = pulse

    @classmethod
    def from_manifolds(cls, block, ground, excited, moment, pulse):
        """Lift field-free manifold coefficients and a ground/excited Condon dipole."""
        h, local, ancillas = block
        index = np.r_[ground, excited, ground].astype(int)
        ng, ne = len(ground), len(excited)
        sectors = np.repeat(np.arange(3), [ng, ne, ng])
        keep = sectors[:, None] == sectors[None, :]

        def lift_operator(op):
            return np.asarray(op)[np.ix_(index, index)] * keep

        electronic = lift_operator(h) - np.diag((sectors == 1) * pulse.photon_eV)
        lifted = tuple(tuple((lift_operator(e), op) for e, op in site) for site in local)
        up = np.zeros_like(electronic, dtype=np.complex128)
        down = np.zeros_like(up)
        mu = np.asarray(moment)[np.ix_(excited, ground)]
        up[ng:ng + ne, :ng] = mu
        down[ng + ne:, ng:ng + ne] = mu.conj().T
        return cls(VibronicHamiltonian(electronic, lifted, ancillas), up, down, pulse)

    def kick(self, time_fs, duration_fs):
        z = 1j * duration_fs * self.pulse.coupling(time_fs) / HBAR_EV_FS
        if self.pulse.rotating_wave:
            return self.identity + z * self.lift + .5 * z**2 * self.lift2
        counter = np.exp(1j * (2 * self.pulse.photon_eV * time_fs / HBAR_EV_FS + self.pulse.carrier_phase))
        lift = self.lift + counter * self.up + counter.conjugate() * self.down
        return self.identity + z * lift + .5 * z**2 * (lift @ lift)

    def step(self, state, start_fs, dt_fs, rank, *, adjoint=False, **options):
        first = self.kick(start_fs, dt_fs / 2)
        last = self.kick(start_fs + dt_fs, dt_fs / 2)
        if adjoint:
            first, last = last.conj().T, first.conj().T
        state = electronic_apply(state, first)
        state = self.hamiltonian.step(state, -dt_fs if adjoint else dt_fs, rank, **options)
        return electronic_apply(state, last)


@dataclass(frozen=True)
class ProbeBranch:
    """One independent core manifold, its launch and its signed order-pair readout."""

    hamiltonian: object
    launch: np.ndarray
    detect: np.ndarray

    @classmethod
    def from_manifolds(cls, block, moment, ground, excited, pump_eV, frame_eV):
        """Launch all orders and contract order pairs (0,2), (1,1), (2,0)."""
        h, local, ancillas = block
        nc, ng, ne = len(h), len(ground), len(excited)
        orders = np.eye(3)
        offsets = np.repeat([frame_eV, frame_eV + pump_eV, frame_eV], nc)
        h3 = np.kron(orders, h) - np.diag(offsets)
        lifted = tuple(tuple((np.kron(orders, e), op) for e, op in site) for site in local)
        launch = np.zeros((3 * nc, 2 * ng + ne), dtype=np.complex128)
        launch[:nc, :ng] = moment[:, ground]
        launch[nc:2 * nc, ng:ng + ne] = moment[:, excited]
        launch[2 * nc:, ng + ne:] = moment[:, ground]
        reversed_orders = np.r_[np.arange(ng + ne, 2 * ng + ne),
                                np.arange(ng, ng + ne), np.arange(ng)]
        return cls(VibronicHamiltonian(h3, lifted, ancillas), launch,
                   launch.conj().T[reversed_orders])


def spectral_kernel(energies_eV, lags_fs, frame_eV, *, shift_eV=0., fwhm_eV=0.,
                    lifetime_fs=np.inf, bin_eV=0.):
    """Return the complex detector weights in cm², including lag quadrature.

    The physical photon prefactor lies inside the Gaussian energy convolution.
    shift_eV registers the calculated axis to an independently specified anchor.
    The lag vector can be irregular and must start at zero.
    """
    energies = np.atleast_1d(np.asarray(energies_eV, dtype=np.float64))
    u = np.asarray(lags_fs, dtype=np.float64)
    if u.ndim != 1 or len(u) < 2 or u[0] != 0 or np.any(np.diff(u) <= 0):
        raise ValueError('Use at least two increasing lag times starting at zero.')
    if fwhm_eV < 0 or bin_eV < 0 or lifetime_fs <= 0:
        raise ValueError('Use a positive lifetime and nonnegative detector widths.')
    edges = np.diff(u) / 2
    quadrature = np.r_[0., edges] + np.r_[edges, 0.]
    v = u / HBAR_EV_FS
    sigma = fwhm_eV / np.sqrt(8 * np.log(2.))
    envelope = np.exp(-.5 * (sigma * v)**2 - u / (2 * lifetime_fs))
    phase = np.exp(1j * (energies[:, None] - frame_eV - shift_eV) * v)
    # A bin mean also convolves E' exp(i E' v) with a centered rectangle.
    # Its first moment is the derivative of sinc with respect to v.
    width = .5 * bin_eV
    x = width * v
    mean_phase = np.sinc(x / np.pi)
    derivative = np.zeros_like(x)
    nz = np.abs(x) > 1e-4
    derivative[nz] = width * (np.cos(x[nz]) - mean_phase[nz]) / x[nz]
    derivative[~nz] = width * (-x[~nz]/3 + x[~nz]**3/30)
    prefactor = (energies[:, None] + 1j * sigma**2 * v) * mean_phase - 1j * derivative
    return CROSS_SECTION * phase * prefactor * envelope * quadrature


def paired_correlation(valence, core, branch):
    """Evaluate all coherent order pairs after a probe interaction."""
    return inner(valence, electronic_apply(core, branch.detect))


def detector_guides(pump, initial, branches, energy_eV, delays, *, start_fs, dt_fs,
                    lag_steps, frame_eV, shift_eV, fwhm_eV, lifetime_fs,
                    pilot_rank, guide_rank, samples=8, lag_samples=25, bin_eV=0.,
                    options=None):
    """Fit both partners' cut factors from measured finite-horizon adjoints.

    Each key in branches is an optical output, with a sequence of core
    manifolds. Contributions from those manifolds and complex lag weights
    are added coherently within a detector. Distinct energies, delays and
    outputs contribute positive mass to the fit. Adjoint evolution uses the
    physical split propagator and the same pilot rank as the forward pass.
    """
    options = {} if options is None else options
    delays = tuple(sorted(set(delays)))
    lag = np.unique(np.rint(np.linspace(0, lag_steps, min(lag_samples, lag_steps + 1))).astype(int))
    kernels = spectral_kernel(energy_eV, lag * dt_fs, frame_eV, shift_eV=shift_eV,
                              fwhm_eV=fwhm_eV, lifetime_fs=lifetime_fs, bin_eV=bin_eV)
    # Remove a common units factor before forming square-root guide heads.
    kernels = kernels / np.max(np.abs(kernels))
    want = {t + int(l) for t in delays for l in lag}
    valence = {}
    state = initial
    last_step = max(want)
    for step in range(last_step + 1):
        if step in want:
            valence[step] = state
        if step != last_step:
            state = pump.step(state, start_fs + step * dt_fs, dt_fs, pilot_rank, **options)

    vshots, vmass = [], []
    cshots = {key: [[] for _ in group] for key, group in branches.items()}
    cmass = {key: [[] for _ in group] for key, group in branches.items()}
    lag_index = {int(step): i for i, step in enumerate(lag)}
    for t in delays:
        end = t + lag_steps
        observe_v = set(np.rint(np.linspace(0, end, min(samples, end + 1))).astype(int))
        observe_c = set(np.rint(np.linspace(0, lag_steps, min(samples, lag_steps + 1))).astype(int))
        for key, group in branches.items():
            streams = []
            for branch in group:
                c = electronic_apply(valence[t], branch.launch)
                prefix = {}
                for u in range(lag_steps + 1):
                    if u in lag_index:
                        prefix[u] = c
                    if u < lag_steps:
                        c = branch.hamiltonian.step(c, dt_fs, pilot_rank, **options)
                streams.append(prefix)

            for kernel in kernels:
                valence_sources = {t + int(u): [] for u in lag}
                for ib, (branch, prefix) in enumerate(zip(group, streams)):
                    dual = None
                    for u in range(lag_steps, -1, -1):
                        if u in lag_index:
                            k = kernel[lag_index[u]]
                            bra_seed = electronic_apply(prefix[u], k * branch.detect)
                            valence_sources[t + u].append(bra_seed)
                            core_seed = electronic_apply(valence[t + u], k.conjugate() * branch.detect.conj().T)
                            dual = core_seed if dual is None else combine((dual, core_seed), (1., 1.), pilot_rank)
                        if u in observe_c:
                            cshots[key][ib].append(dual)
                            cmass[key][ib].append(1. / len(observe_c))
                        if u:
                            dual = branch.hamiltonian.step(dual, -dt_fs, pilot_rank, **options)
                    valence_sources[t].append(electronic_apply(dual, branch.launch.conj().T))

                dual = None
                for step in range(end, -1, -1):
                    terms = valence_sources.pop(step, [])
                    if terms:
                        if dual is not None:
                            terms.append(dual)
                        dual = terms[0] if len(terms) == 1 else combine(terms, (1.,) * len(terms), pilot_rank)
                    if step in observe_v:
                        vshots.append(dual)
                        vmass.append(1. / len(observe_v))
                    if step:
                        dual = pump.step(dual, start_fs + (step - 1) * dt_fs, dt_fs,
                                         pilot_rank, adjoint=True, **options)
    return (fit_guide(vshots, vmass, guide_rank),
            {key: tuple(fit_guide(shots, weights, guide_rank)
                        for shots, weights in zip(cshots[key], cmass[key])) for key in branches})
