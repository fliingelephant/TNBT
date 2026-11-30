"""Compare the thermal pump/probe MPS to a finite-field density-matrix response."""
import numpy as np
import pytest
from scipy.linalg import expm

from tnbt.vibronic import HBAR_EV_FS, inner, product_state
from tnbt.vibronic_response import (CROSS_SECTION, GaussianPump, ProbeBranch, PumpHierarchy,
                                    detector_guides, order_statistics, paired_correlation, spectral_kernel)


@pytest.mark.parametrize('carrier_resolved', [False, True])
def test_thermal_paired_response_against_finite_field_density_at_overlap(record_property, carrier_resolved):
    dt, start = .25, -2.
    tgrid = start + np.arange(21) * dt
    optical, xray = .84, 3.2
    pulse = GaussianPump(optical, 1.25, 8.e13, rotating_wave=not carrier_resolved)
    weights = np.array([.68, .32])
    hq = np.diag([0., .29])
    x = np.array([[0., 1.], [1., 0.]])
    g, e = np.diag([1., 0.]), np.diag([0., 1.])
    hv = np.diag([0., .91])
    val_ops = ((np.eye(2), hq), (e, -.14*x), (g, .07*x))
    hc = np.array([[3.87]])
    core_ops = ((np.ones((1, 1)), hq+.18*x),)
    uv = np.array([[0., .81j], [-.81j, 0.]])
    probe = np.array([[.31, .39j]])
    p = PumpHierarchy.from_manifolds((hv, (val_ops,), (2,)), (0,), (1,), uv, pulse)
    branch = ProbeBranch.from_manifolds((hc, (core_ops,), (2,)), probe, (0,), (1,), optical, xray)
    v = (product_state([1.], (np.diag(np.sqrt(weights)),)), None, None)
    snapshots = [v]
    opts = dict(krylov=16, method='two-site')
    for t in tgrid[:-1]:
        snapshots.append(p.step(snapshots[-1], t, dt, 8, **opts))

    traces = []
    got = []
    for t in (5, 8, 14):  # −0.75, 0 and +1.5 fs probe delays
        c = branch.launch(snapshots[t])
        sample = []
        for u in range(6):
            sample.append(complex(paired_correlation(snapshots[t+u], c, branch)))
            if u != 5:
                c = branch.step(c, dt, 8, **opts)
        got.append(sample)
    for state in snapshots:
        traces.append(order_statistics(state,1)[1:].sum())
    trace_error = np.max(np.abs(traces))
    record_property('order_two_trace_error', trace_error)
    assert trace_error < 3e-12

    # Use the physical (unpurified) nuclear density and all-order optical field.
    # A delta probe launches rho_cv=mu rho_v. The bra continues to see the pump.
    hg = np.kron(hv - optical*e, np.eye(2))
    for matrix, mode in val_ops:
        hg += np.kron(matrix, mode)
    vfree = expm(-1j*dt*hg/HBAR_EV_FS)
    cfree = expm(-1j*dt*(hc[0,0]*np.eye(2)+core_ops[0][1])/HBAR_EV_FS)
    moment = np.kron(probe, np.eye(2))
    lab = [np.kron(np.diag([1., np.exp(-1j*t*optical/HBAR_EV_FS)]),np.eye(2)) for t in tgrid]
    def full_field(field):
        envelope = [pulse.coupling(t) for t in tgrid]
        if carrier_resolved:
            # Direct lab-frame cosine field. The oracle has no order lifting or rotating transform.
            lab_free = expm(-1j*dt*(hg+optical*np.kron(e,np.eye(2)))/HBAR_EV_FS)
            kicks = [expm(1j*dt*field*env*np.cos(optical*t/HBAR_EV_FS)*np.kron(uv,np.eye(2))/HBAR_EV_FS)
                     for t,env in zip(tgrid,envelope)]
            steps = [kicks[k+1] @ lab_free @ kicks[k] for k in range(len(tgrid)-1)]
        else:
            kicks = [expm(1j*.5*dt*field*env*np.kron(uv,np.eye(2))/HBAR_EV_FS) for env in envelope]
            steps = [lab[k+1] @ kicks[k+1] @ vfree @ kicks[k] @ lab[k].conj().T for k in range(len(tgrid)-1)]
        rho = [np.kron(g,np.diag(weights))]
        for step in steps:
            rho.append(step @ rho[-1] @ step.conj().T)
        result = []
        for t in (5,8,14):
            cv = moment @ rho[t]
            sample = []
            for u in range(6):
                sample.append(np.trace(moment.conj().T @ cv)*np.exp(1j*xray*u*dt/HBAR_EV_FS))
                if u != 5:
                    cv = cfree @ cv @ steps[t+u].conj().T
            result.append(sample)
        return np.asarray(result)
    zero = full_field(0.)
    def order_two(delta):
        return (full_field(delta)+full_field(-delta)-2*zero)/(2*delta**2)
    coarse, fine, finer = (order_two(delta) for delta in (.02, .01, .005))
    oracle = (16*(4*finer-fine) - (4*fine-coarse))/45
    max_error = np.max(np.abs(np.asarray(got) - oracle))
    record_property('max_complex_overlap_error', max_error)
    assert max_error < 3e-9
    assert np.max(np.abs(oracle)) > .01


def test_coherent_detector_adjoints_for_both_partners(monkeypatch, record_property):
    import tnbt.vibronic_response as response

    p0 = np.diag([1.,0.])
    p1 = np.diag([0.,1.])
    q = np.array([[0.,1.],[1.,0.]])
    bare = np.diag([0.,1.04])
    pu = GaussianPump(.77, 1.5, 2.e13)
    val = ((np.eye(2),.12*p1),(p0,.16*q),(p1,-.18*q))
    core = ((np.ones((1,1)),.15*p1+.12*q),)
    mu = np.array([[.33+.12j, .48]])
    pump = PumpHierarchy.from_manifolds((bare,(val,),(1,)),(0,),(1,),q,pu)
    branch = ProbeBranch.from_manifolds((np.array([[3.6]]),(core,),(1,)),mu,(0,),(1,),.77,3.)
    initial = (product_state([1.],([1.,0.],)),None,None)
    direction = tuple(product_state([a],([.7,.4j],)) for a in (.1+.3j,.21j,.6))
    core_direction = tuple(product_state([a],([.38j,.87],)) for a in (.2j,.15,.36))
    dt, t, nu = .15, 2, 3
    opts = dict(krylov=12, method='two-site')
    monkeypatch.setattr(response, 'fit_guide', lambda states, weights, rank: states)
    v_duals, c_duals = detector_guides(pump, initial, {'test':(branch,)}, [3.14], [t],
        start_fs=-.3, dt_fs=dt, lag_steps=nu, frame_eV=3., shift_eV=-.12,
        fwhm_eV=.4, lifetime_fs=8., pilot_rank=8, guide_rank=4, samples=6, lag_samples=4, options=opts)
    kernel = spectral_kernel([3.14], np.arange(nu+1)*dt, 3., shift_eV=-.12,
                             fwhm_eV=.4,lifetime_fs=8.)[0]
    kernel /= np.max(np.abs(kernel))
    def packets(seed):
        states = [seed]
        for i in range(t+nu):
            states.append(pump.step(states[-1],-.3+i*dt,dt,8,**opts))
        return states
    v, dv = packets(initial), packets(direction)
    c = branch.launch(v[t])
    dc = branch.launch(dv[t])
    injected = core_direction
    dval, dcore = 0., 0.
    for u,w in enumerate(kernel):
        dval += (w*(paired_correlation(dv[t+u],c,branch)+paired_correlation(v[t+u],dc,branch))).real
        dcore += (w*paired_correlation(v[t+u],injected,branch)).real
        if u != nu:
            c,dc,injected = (branch.step(s,dt,8,**opts) for s in (c,dc,injected))
    v_gradient = sum(inner(duals[-1],state).real for duals,state in zip(v_duals,direction))
    c_gradient = sum(inner(duals[-1],state).real for duals,state in zip(c_duals['test'][0],core_direction))
    val_error = abs(float(v_gradient-dval))
    core_error = abs(float(c_gradient-dcore))
    record_property('valence_detector_adjoint_error', val_error)
    record_property('core_detector_adjoint_error', core_error)
    assert max(val_error,core_error) < 2e-11


def test_gaussian_bin_photon_weight_and_lifetime_against_quadrature():
    lag = np.arange(21)*.17
    energy, frame, shift, fwhm, width, tau = 3.9, 4.1, -.13, .46, .41, 7.3
    kernel = spectral_kernel(energy,lag,frame,shift_eV=shift,fwhm_eV=fwhm,
                             lifetime_fs=tau,bin_eV=width)[0]
    nodes, weights = np.polynomial.hermite.hermgauss(24)
    bin_nodes, bin_weights = np.polynomial.legendre.leggauss(8)
    sigma = fwhm / np.sqrt(8*np.log(2.))
    ep = energy + np.sqrt(2.)*sigma*nodes[:,None] + .5*width*bin_nodes
    response = ep[...,None]*np.exp(1j*(ep[...,None]-frame-shift)*lag/HBAR_EV_FS)
    expectation = np.einsum('i,j,ijl->l',weights/np.sqrt(np.pi),bin_weights/2,response)
    trap = np.full_like(lag,.17)
    trap[[0,-1]] *= .5
    np.testing.assert_allclose(kernel/CROSS_SECTION, trap*expectation*np.exp(-lag/(2*tau)),
                               rtol=5e-13,atol=4e-15)

def test_rotating_wave_checkpoint_identity_and_carrier_phase():
    from types import SimpleNamespace
    from benchmarks.pyrazine_gas_xas.spectra import pump_manifest

    args = SimpleNamespace(variant='primary', pump_axis='x', start_fs=-80., pump_eV=4.66,
                           intensity=1e11, pump_width=30., impulsive=False,
                           carrier_resolved=False, carrier_phase=0.)
    baseline = dict(variant='sala', axis='x', start_fs=-80., pulse_eV=4.66, intensity=1e11,
                    width=30., impulsive=False, optical_representation='separate-orders/v1')
    assert pump_manifest(args, {}) == baseline
    args.carrier_phase = np.pi/2
    assert pump_manifest(args, {}) == baseline
    args.carrier_resolved = True
    assert pump_manifest(args, {}) == dict(baseline, carrier_resolved=True, carrier_phase=np.pi/2)


def test_low_rank_molecule_preserves_dark_ground_and_scales_each_pump_order(record_property):
    from benchmarks.pyrazine_gas_xas.model import C1, G, GV, V, build_model

    model = build_model(modes=(7,5,10,24), dimensions=(3,2,2,3))
    ground = product_state([1.],model.thermal)
    initial = (ground,None,None)
    start, dt, steps = -60., 1., 20
    block = model.block(GV)
    optical = 1239.841984332/266.
    branch = ProbeBranch.from_manifolds(model.block(C1),model.probe.sum(axis=0)[:2],G,V,optical,400.)
    stats, overlaps = [], []
    for intensity in (0.,1e11,2.5e10):
        pump = PumpHierarchy.from_manifolds(block,G,V,model.pump[1],GaussianPump(optical,30.,intensity))
        state = initial
        for i in range(steps):
            state = pump.step(state,start+i*dt,dt,2,expansion=2,krylov=6)
        values = order_statistics(state,4)
        reference = product_state([1.],model.free_modes(steps*dt))
        assert abs(complex(inner(reference,state[0]))-1) < 3e-12
        if not intensity:
            assert state[1:] == (None,None)
            np.testing.assert_array_equal(values[1:],0.)
            continue
        assert values[1:5].sum() < 3.e-4
        stats.append(np.r_[values[1:],float(inner(state[2],state[2]).real)])
        core = branch.launch(state)
        for u in range(2):
            state = pump.step(state,start+(steps+u)*dt,dt,2,expansion=2,krylov=6)
            core = branch.step(core,dt,2,expansion=2,krylov=6)
        overlaps.append(complex(paired_correlation(state,core,branch)))
    np.testing.assert_allclose(stats[1][:-1],stats[0][:-1]/4,rtol=3e-9,atol=1e-17)
    np.testing.assert_allclose(stats[1][-1],stats[0][-1]/16,rtol=3e-9,atol=1e-22)
    np.testing.assert_allclose(overlaps[1],overlaps[0]/4,rtol=3e-9,atol=1e-17)
    record_property('low_rank_population_at_minus_40_fs',stats[0][:4].sum())
    record_property('weak_signal_scaling_relative_error',abs(4*overlaps[1]/overlaps[0]-1))
