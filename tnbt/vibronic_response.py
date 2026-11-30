"""Finite-pump, linear-probe response of molecular wavepackets.

All times are in fs, electronic energies in eV and dipoles in atomic units.
An order-two rotating-wave pump occupies ground, excited, and ground sectors
at successive perturbation orders. The core propagators act on one copy per
order, with a common photon rotating frame relative to each source sector.
"""
from dataclasses import dataclass

import numpy as np

from tnbt.vibronic import (HBAR_EV_FS, VibronicHamiltonian, combine, electronic_apply, electronic_density, fit_guide,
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


def _scale(packet, factor):
    if packet is None or factor == 0:
        return None
    return (factor * packet[0], *packet[1:])


def _apply(packet, matrix):
    return None if packet is None or matrix is None else electronic_apply(packet, matrix)


def _sum(terms, rank, guide=None):
    terms = [(a, v) for a, v in terms if v is not None and a != 0]
    if not terms:
        return None
    if len(terms) == 1:
        a, v = terms[0]
        return v if a == 1 else _scale(v, a)
    coefficients, states = zip(*terms)
    return combine(states, coefficients, rank, guide=guide)


def _sum_orders(terms, rank, guide=(None, None, None)):
    return tuple(_sum(((a, orders[j]) for a,orders in terms), rank, guide[j])
                 for j in range(3))


def order_statistics(orders, excited_dimension):
    """Ground norm, excited populations, and signed ground correction, in physical units."""
    g, e, h = orders
    populations = (np.asarray(electronic_density(e)).diagonal().real if e is not None
                   else np.zeros(excited_dimension))
    return np.r_[float(inner(g,g).real) if g is not None else 0., populations,
                 2 * float(inner(g,h).real) if g is not None and h is not None else 0.]


class PumpHierarchy:
    """Three separate packets for the unrestricted perturbation orders g0, e1, g2."""

    def __init__(self, ground_h, excited_h, moment, pulse):
        self.ground = ground_h
        self.excited = excited_h
        self.moment = np.asarray(moment,dtype=np.complex128)
        self.raman = self.moment.conj().T @ self.moment
        self.pulse = pulse

    @classmethod
    def from_manifolds(cls, block, ground, excited, moment, pulse):
        h, sites, ancillas = block
        def sector(indices, offset):
            take = np.ix_(indices,indices)
            electronic = h[take] - offset*np.eye(len(indices))
            local = tuple(tuple((e[take],op) for e,op in site) for site in sites)
            return electronic,local,ancillas
        lower = VibronicHamiltonian(*sector(ground,0.))
        upper = VibronicHamiltonian(*sector(excited,pulse.photon_eV))
        return cls(lower,upper,np.asarray(moment)[np.ix_(excited,ground)],pulse)

    def kick(self, orders, time_fs, duration_fs, rank, guides, adjoint=False):
        pulse = self.pulse
        strength = 1j * duration_fs * pulse.coupling(time_fs) / HBAR_EV_FS
        if strength == 0:
            return orders
        phase = 1.
        if not pulse.rotating_wave:
            phase = (np.exp(-1j*pulse.carrier_phase) +
                     np.exp(1j*(2*pulse.photon_eV*time_fs/HBAR_EV_FS+pulse.carrier_phase)))
        up, down = strength*phase, strength*np.conjugate(phase)
        # K_10 = up mu, K_21 = down mu†, K_20 = down up mu†mu / 2.
        g,e,h = orders
        if adjoint:
            g = _sum(((1.,g),(up.conjugate(),_apply(e,self.moment.conj().T)),
                      (.5*(down*up).conjugate(),_apply(h,self.raman))),rank,guides[0])
            e = _sum(((1.,e),(down.conjugate(),_apply(h,self.moment))),rank,guides[1])
        else:
            h = _sum(((1.,h),(down,_apply(e,self.moment.conj().T)),
                      (.5*down*up,_apply(g,self.raman))),rank,guides[2])
            e = _sum(((1.,e),(up,_apply(g,self.moment))),rank,guides[1])
        return g,e,h

    def step(self, state, start_fs, dt_fs, rank, *, adjoint=False, guide=None, **options):
        guides = (None,)*3 if guide is None else guide
        first,last = (start_fs+dt_fs,start_fs) if adjoint else (start_fs,start_fs+dt_fs)
        state = self.kick(state,first,dt_fs/2,rank,guides,adjoint)
        duration = -dt_fs if adjoint else dt_fs
        state = tuple(h.step(v,duration,rank,guide=guide_i,**options) if v is not None else None
                      for v,h,guide_i in zip(state,(self.ground,self.excited,self.ground),guides,strict=True))
        return self.kick(state,last,dt_fs/2,rank,guides,adjoint)


@dataclass(frozen=True)
class ProbeBranch:
    """A core manifold and three independent, component-resolved launch orders."""

    hamiltonian: object
    moments: tuple
    pump_eV: float

    @classmethod
    def from_manifolds(cls, block, moment, ground, excited, pump_eV, frame_eV):
        h,sites,ancillas = block
        core = VibronicHamiltonian(h-frame_eV*np.eye(len(h)),sites,ancillas)
        dipoles = tuple(mu if np.any(mu) else None for mu in
                        (moment[:,ground],moment[:,excited],moment[:,ground]))
        return cls(core,dipoles,pump_eV)

    def launch(self, orders, *, adjoint=False):
        return tuple(_apply(v,mu.conj().T if adjoint and mu is not None else mu)
                     for v,mu in zip(orders,self.moments,strict=True))

    def detect(self, orders, *, adjoint=False):
        if adjoint:
            return self.launch(orders[::-1])
        return self.launch(orders,adjoint=True)[::-1]

    def step(self, orders, dt_fs, rank, *, guide=None, **options):
        guides = (None,)*3 if guide is None else guide
        state = tuple(self.hamiltonian.step(v,dt_fs,rank,guide=g,**options) if v is not None else None
                      for v,g in zip(orders,guides,strict=True))
        return state[0],_scale(state[1],np.exp(1j*self.pump_eV*dt_fs/HBAR_EV_FS)),state[2]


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
    """Coherently sum the three pump-order contributions with physical bra/ket phases."""
    return sum((inner(b,k) for b,k in zip(valence,branch.detect(core),strict=True)
                if b is not None and k is not None),0j)


def _fit_orders(snapshots, weights, rank):
    guides = []
    for orders in zip(*snapshots,strict=True):
        data = [(v,w) for v,w in zip(orders,weights,strict=True) if v is not None]
        if data:
            states,masses = zip(*data)
            guides.append(fit_guide(states,masses,rank))
        else:
            guides.append(None)
    return tuple(guides)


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
                c = branch.launch(valence[t])
                prefix = {}
                for u in range(lag_steps + 1):
                    if u in lag_index:
                        prefix[u] = c
                    if u < lag_steps:
                        c = branch.step(c, dt_fs, pilot_rank, **options)
                streams.append(prefix)

            for kernel in kernels:
                valence_sources = {t + int(u): [] for u in lag}
                for ib, (branch, prefix) in enumerate(zip(group, streams)):
                    dual = None
                    for u in range(lag_steps, -1, -1):
                        if u in lag_index:
                            k = kernel[lag_index[u]]
                            bra_seed = tuple(_scale(v,k) for v in branch.detect(prefix[u]))
                            valence_sources[t + u].append(bra_seed)
                            core_seed = tuple(_scale(v,k.conjugate()) for v in branch.detect(valence[t+u],adjoint=True))
                            dual = core_seed if dual is None else _sum_orders(((1.,dual),(1.,core_seed)),pilot_rank)
                        if u in observe_c:
                            cshots[key][ib].append(dual)
                            cmass[key][ib].append(1. / len(observe_c))
                        if u:
                            dual = branch.step(dual,-dt_fs,pilot_rank,**options)
                    valence_sources[t].append(branch.launch(dual,adjoint=True))

                dual = None
                for step in range(end, -1, -1):
                    terms = valence_sources.pop(step, [])
                    if terms:
                        if dual is not None:
                            terms.append(dual)
                        dual = terms[0] if len(terms) == 1 else _sum_orders([(1.,v) for v in terms],pilot_rank)
                    if step in observe_v:
                        vshots.append(dual)
                        vmass.append(1. / len(observe_v))
                    if step:
                        dual = pump.step(dual, start_fs + (step - 1) * dt_fs, dt_fs,
                                         pilot_rank, adjoint=True, **options)
    return (_fit_orders(vshots, vmass, guide_rank),
            {key: tuple(_fit_orders(shots, weights, guide_rank)
                        for shots, weights in zip(cshots[key], cmass[key])) for key in branches})
