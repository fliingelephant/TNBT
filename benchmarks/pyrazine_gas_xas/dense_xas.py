"""Dense finite-temperature molecular XAS on selected pyrazine coordinates.

The exact field-free eigensystems and a direct trace over initial oscillator
occupations provide a reduced-dimensional control for the tensor calculation.
The default optical integrator uses fourth-order Runge--Kutta in the interaction
picture. The split option exactly implements the production pulse time grid.
"""
import argparse
from functools import reduce
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from scipy.special import wofz

from tnbt.vibronic_response import CROSS_SECTION, spectral_kernel
from .model import C1, C2, G, HBAR, K_B, SOURCES, V, build_model, oscillator
from .score import DELAYS, ENERGIES, first_bright_peak, gas_components, joint_score, measured_lineouts

FRAME = 400.


def eigensystem(model, states):
    electronic, sites, _ = model.block(states)
    sizes = model.dimensions
    h = np.kron(electronic, np.eye(np.prod(sizes)))
    for j, terms in enumerate(sites):
        left, right = np.eye(int(np.prod(sizes[:j]))), np.eye(int(np.prod(sizes[j+1:])))
        for matrix, local in terms:
            h += reduce(np.kron, (matrix, left, local, right))
    return eigh(h)


def source_ensemble(model, kelvin):
    """Unweighted initial DVR number states and their normalized Boltzmann masses."""
    states, weights = [], []
    for d, a, freq in zip(model.dimensions, model.ancillas, model.frequencies):
        states.append(oscillator(d)[1][:, :a])
        mass = np.exp(-freq * np.arange(a) / (K_B*kelvin)) if kelvin else np.ones(1)
        weights.append(mass/mass.sum())
    return reduce(np.kron, states), reduce(np.kron, weights)


def static_edge(levels, ground_energy, moment, source, weights, lags, lifetime, fwhm):
    """Exact Voigt absorption of every pump-off thermal vibronic transition."""
    strength = np.abs(moment @ source)**2 * weights[None, :] / 3
    lines = (levels[:, None] - ground_energy[None, :]).ravel()
    strength = strength.ravel()
    corr = np.exp(-1j * np.outer(lags/HBAR, lines-FRAME)) @ strength
    energies = np.arange(399., 405.5001, .01)
    gamma = HBAR / (2 * lifetime)
    sigma = fwhm / np.sqrt(8*np.log(2.))
    x = energies[:, None] - lines
    if sigma:
        profile = wofz((x + 1j*gamma)/(sigma*np.sqrt(2.))) / (sigma*np.sqrt(2*np.pi))
        # E' Lorentz(E'-line) = line * Lorentz + gamma * dispersion before convolution.
        signal = (profile.real * lines + gamma*profile.imag) @ strength
    else:
        signal = (energies[:,None] * (gamma/np.pi) / (x*x + gamma*gamma)) @ strength
    signal *= np.pi*HBAR*CROSS_SECTION
    peak = first_bright_peak(energies, signal)
    sampled = (spectral_kernel(energies, lags, FRAME, fwhm_eV=fwhm, lifetime_fs=lifetime) @ corr).real
    return dict(raw_nedge_eV=energies, nedge_cm2=signal, sampled_nedge_cm2=sampled, raw_peak_eV=peak,
                sampled_peak_eV=first_bright_peak(energies, sampled), shift_eV=398.7-peak,
                lag_fs=lags, frame_eV=FRAME, correlation_real=corr.real, correlation_imag=corr.imag,
                lifetime_fs=lifetime, fwhm_eV=fwhm)


def pump_packets(grid, energies_g, energies_e, ground0, moment, field, integrator):
    """Yield the three pump orders as matrices, one column per thermal component."""
    dt = grid[1] - grid[0]
    excited = np.zeros((len(energies_e), ground0.shape[1]), dtype=np.complex128)
    ground2 = np.zeros_like(ground0, dtype=np.complex128)
    eg = energies_e[:,None] - energies_g
    def generator(s):
        return (1j/HBAR * field(grid[0]+s)) * np.exp(1j*s/HBAR * eg) * moment
    a = generator(0.)
    for k, t in enumerate(grid):
        s = t-grid[0]
        fg = np.exp(-1j*s/HBAR*energies_g)[:,None]
        fe = np.exp(-1j*s/HBAR*energies_e)[:,None]
        yield fg*ground0, fe*excited, fg*ground2
        if k == len(grid)-1:
            break
        b = generator(s+dt)
        ea, eb = a @ ground0, b @ ground0
        if integrator == 'rk4':
            m = generator(s+.5*dt)
            em = m @ ground0
            ground2 -= dt/6 * (a.conj().T @ excited +
                m.conj().T @ (4*excited + dt*(ea+em)) +
                b.conj().T @ (excited+dt*em))
            excited += dt/6 * (ea + 4*em + eb)
        else:
            for op, derivative in ((a, ea), (b, eb)):
                ground2 -= (.5*dt) * (op.conj().T @ (excited+.25*dt*derivative))
                excited += (.5*dt)*derivative
        a = b


def calculate(args):
    start = perf_counter()
    modes = tuple(map(int,args.modes.split(',')))
    dimensions = tuple(map(int,args.dimensions.split(',')))
    m = build_model(args.variant,modes=modes,dimensions=dimensions,temperature=args.temperature,
                    thermal_tail=args.thermal_tail)
    every = round(args.lag_step/args.dt)
    nlag = round(args.lag_fs/args.lag_step)
    delay_steps = np.rint((DELAYS-args.start_fs)/args.dt).astype(int)
    if (every < 1 or nlag < 1 or np.min(delay_steps) < 0 or
            not np.isclose(every*args.dt,args.lag_step) or not np.isclose(nlag*args.lag_step,args.lag_fs) or
            not np.allclose(args.start_fs+delay_steps*args.dt,DELAYS)):
        raise ValueError('Place all delays and lag samples on the pump step grid.')
    lags = np.arange(nlag+1)*args.lag_step
    grid = args.start_fs+np.arange(delay_steps[-1]+nlag*every+1)*args.dt
    sources = {t:i for i,t in enumerate(delay_steps)}
    g, ug = eigensystem(m,G)
    e, ue = eigensystem(m,V)
    thermal, weights = source_ensemble(m,args.temperature)
    ground0 = ug.conj().T @ thermal
    initial_energies = np.abs(ground0.T)**2 @ g
    stationarity = np.linalg.norm((g[:,None]-initial_energies[None,:])*ground0,axis=0).max()
    if stationarity > 1e-9:
        raise ValueError('Retained oscillator preparations must be eigenstates of the ground surface.')
    vibration = np.eye(len(g))
    core = []
    for i, states in enumerate((C1,C2)):
        c, uc = eigensystem(m,states)
        dipoles = []
        for axis in (0,2):
            mu = m.probe[axis,2*i:2*i+2]
            mg = uc.conj().T @ np.kron(mu[:,:1],vibration) @ ug
            me = uc.conj().T @ np.kron(mu[:,1:],vibration) @ ue
            dipoles.append((mg,me))
        phase = np.exp(-1j*np.outer(lags/HBAR,c-FRAME))
        phase_e = phase*np.exp(1j*lags[:,None]*args.pump_eV/HBAR)
        core.append((dipoles,phase,phase_e))
        if i == 0:
            static = static_edge(c, initial_energies, dipoles[0][0], ground0, weights, lags,
                                 args.lifetime,args.fwhm)
    order_corr = np.zeros((3,2,2,2,len(DELAYS),len(lags)),dtype=np.complex128)
    populations = np.zeros((2,len(DELAYS),4))
    trace_error = np.zeros(2)
    # cos(omega t) = (exp(i omega t)+exp(-i omega t))/2.
    peak = .5 * 27.211386245981 * np.sqrt(args.intensity/3.5094452e16)
    def field(t):
        return peak * np.exp(-2*np.log(2.)*(t/args.pump_width)**2)
    for pa in (0,1):
        uv = ue.conj().T @ np.kron(m.pump[pa,1:,:1],vibration) @ ug
        active = {}
        for k,(v0,v1,v2) in enumerate(pump_packets(grid,g,e-args.pump_eV,ground0,uv,field,args.integrator)):
            trace = (np.sum(abs(v1)**2,axis=0)+2*np.sum(v0.conj()*v2,axis=0).real) @ weights
            trace_error[pa] = max(trace_error[pa],abs(trace))
            if k in sources:
                active[k] = {}
                original = (ue @ v1).reshape(4,len(g),-1)
                populations[pa,sources[k]] = (np.abs(original)**2).sum(axis=1) @ weights
            wanted = [(t,(k-t)//every) for t in active if (k-t)%every == 0]
            if wanted:
                for ci,(dipoles,phase,phase_e) in enumerate(core):
                    for pr,(mg,me) in enumerate(dipoles):
                        d0,d1,d2 = mg@v0,me@v1,mg@v2
                        if k in sources:
                            active[k][pr,ci] = tuple(s*weights for s in (d0,d1,d2))
                        for t,u in wanted:
                            c0,c1,c2 = active[t][pr,ci]
                            # A conjugate detector acts on each evolving nuclear component.
                            order_corr[:,pa,pr,ci,sources[t],u] = (
                                phase[u] @ np.einsum('an,an->a',d2.conj(),c0),
                                phase_e[u] @ np.einsum('an,an->a',d1.conj(),c1),
                                phase[u] @ np.einsum('an,an->a',d0.conj(),c2))
            active.pop(k-nlag*every,None)
    settings = dict(model='reduced pyrazine dense thermal trace',variant=m.variant,modes=m.modes,
                    dimensions=m.dimensions,ancillas=m.ancillas,temperature=args.temperature,
                    thermal_tail=args.thermal_tail,omitted_thermal_mass=float(m.omitted_thermal_mass),
                    dt=args.dt,start_fs=args.start_fs,pump_eV=args.pump_eV,pump_fwhm_fs=args.pump_width,
                    intensity_W_cm2=args.intensity,lag_step_fs=args.lag_step,lag_fs=args.lag_fs,
                    integrator=args.integrator,thermal_states=len(weights),nuclear_states=len(g),
                    RWA=True)
    static['settings'] = json.dumps(settings)
    corr = order_corr.sum(axis=0)
    data = dict(correlation=corr,order_correlation=order_corr,core_launch_order=[0,1,2],
                pump_axes=['x','y'],probe_axes=['x','z'],core_pairs=[1,2],
                delay_fs=DELAYS,lag_fs=lags,frame_eV=FRAME,shift_eV=static['shift_eV'],
                settings=json.dumps(settings),excited_populations=populations)
    args.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output/'dense-correlations.npz',**data)
    np.savez_compressed(args.output/'static-nedge.npz',**static)
    kernel = spectral_kernel(ENERGIES,lags,FRAME,shift_eV=static['shift_eV'],
                             fwhm_eV=args.fwhm,lifetime_fs=args.lifetime)
    components = np.einsum('eu,oijctu->oijet',kernel,order_corr).real.reshape(3,4,2,len(DELAYS))
    measured = measured_lineouts()[0]
    summary = dict(settings=settings,peak_eV=static['raw_peak_eV'],shift_eV=static['shift_eV'],
                   static_grid_peak_error_eV=static['sampled_peak_eV']-static['raw_peak_eV'],
                   static_grid_relative_l2=float(np.linalg.norm(static['nedge_cm2']-static['sampled_nedge_cm2']) /
                                                 np.linalg.norm(static['nedge_cm2'])),
                   thermal_weight_sum=float(weights.sum()),ground_stationarity_max_eV=float(stationarity),
                   maximum_order_two_trace=trace_error.tolist())
    for name,angle in (('parallel',0.),('perpendicular',90.),('magic',np.rad2deg(np.arccos(1/np.sqrt(3.))))):
        pathways = np.stack([gas_components(*c,angle) for c in components])
        signals = pathways.sum(axis=0)
        np.savetxt(args.output/f'{name}.tsv',np.column_stack((DELAYS,signals.T)),
                   delimiter='\t',header='delay_fs\tband395\tband396',comments='',fmt='%.16g')
        summary[name] = joint_score(signals,measured)
        scored = DELAYS >= 30
        summary[name]['pathway_norms_to_total'] = float(
            sum(np.linalg.norm(path[:,scored]) for path in pathways) / np.linalg.norm(signals[:,scored]))
    summary['wall_s'] = perf_counter()-start
    (args.output/'dense.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ('peak_eV','shift_eV','static_grid_relative_l2',
                                              'maximum_order_two_trace','wall_s')}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--variant',choices=SOURCES,default='primary')
    parser.add_argument('--modes',default='7,5,10,24')
    parser.add_argument('--dimensions',default='3,2,2,3')
    parser.add_argument('--temperature',type=float,default=324.15)
    parser.add_argument('--thermal-tail',type=float,default=1e-8)
    parser.add_argument('--dt',type=float,default=.125)
    parser.add_argument('--lag-step',type=float,default=.25)
    parser.add_argument('--lag-fs',type=float,default=25.)
    parser.add_argument('--start-fs',type=float,default=-80.)
    parser.add_argument('--pump-eV',type=float,default=1239.841984332/266.)
    parser.add_argument('--pump-width',type=float,default=30.)
    parser.add_argument('--intensity',type=float,default=1e11)
    parser.add_argument('--fwhm',type=float,default=.4)
    parser.add_argument('--lifetime',type=float,default=8.)
    parser.add_argument('--integrator',choices=('rk4','split'),default='rk4')
    calculate(parser.parse_args())


if __name__ == '__main__':
    main()
