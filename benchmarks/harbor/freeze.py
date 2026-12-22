"""Freeze public case inputs and observable targets from the research archives.

The release includes the resulting JSON. Building or running tasks needs no raw archives.
Run this script from the repository root only when deliberately updating a release.
"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.fmo7.models import load_case
from benchmarks.qd_superradiance.models import GAAS_PARAMS, dicke_peak

OUT = ROOT / "output"
RAW = OUT / "harbor-work/audit"
WAVE = ROOT / "benchmarks/fmo7/results_wave1"
DOTS = RAW / "qd_scaling_c1bcf77/out"
PHYS = OUT / "qd_physics_formal/results"
ACE = OUT / "qd12-reference-20261214.q4hdjV"
LEDGER = {}


def freeze(c, target, source, checks, description):
    key = c["id"]
    c["budget"] = 50_000_000_000_000
    scale = c["error_scale"] = c.get("dicke_peak_per_ps", 1.0)
    n = round(c["t_max"] / c["dt_out"]) + 1 - c["first_index"]
    assert target.shape == (n, *c["shape"]) and np.isfinite(target).all()
    (HERE/"cases"/f"{key}.json").write_text(json.dumps(c, indent=2, allow_nan=False)+"\n")
    raw = [json.dumps(y, allow_nan=False) for y in target.tolist()]
    (HERE/"references"/f"{key}.json").write_text("[\n  " + ",\n  ".join(raw) + "\n]\n")
    diffs = {}
    for label, series in checks.items():
        stride = 1 if len(series) == n else (n-1)//(len(series)-1)
        truth = target[::stride]
        assert series.shape == truth.shape
        err = abs(series - truth).reshape(len(series), -1).max(axis=1) / scale
        diffs[label] = dict(max_error=float(err.max()), grid=c["dt_out"]*stride,
                            time=round((int(err.argmax())*stride+c["first_index"])*c["dt_out"], 8))
    LEDGER[key] = dict(source=source, description=description, checks=diffs)
    print(key, source, {k: round(v["max_error"], 6) for k,v in diffs.items()})


def populations(f):
    with np.load(f) as z:
        key = "times_fs" if "times_fs" in z else "times"
        t = z[key]
        rho = z["rho"] if key == "times_fs" else z["rhos"]
        assert np.allclose(t, np.arange(0., 1001., t[1]))
        return rho.diagonal(axis1=1, axis2=2).real


def interval(path, dt, stop):
    with np.load(path) as z:
        t = z["times_ps"]
        idx = np.rint(np.arange(round(stop / dt)+1)*dt/t[1]).astype(int)
        assert np.allclose(t[idx], np.arange(len(idx))*dt)
        number = z["n_ex"][idx]
        assert np.all(number >= 0) and np.all(np.diff(number) <= 0)
        return -np.diff(number) / dt


for temp in (77, 300):
    public, _, grid, archive = load_case(temp)
    dampf = archive[::round(1/grid[1])].diagonal(axis1=1, axis2=2).real.copy()
    dampf[0] /= dampf[0].sum()
    checks = {f"DAMPF BD{35 if temp == 77 else 28}": dampf}
    if temp == 77:
        ref = RAW/"fmo7_cctempo_bt_20261203/results/dt1_1fs/cct_dt1_trace_only_r32_1fs.npz"
        fine = RAW/"fmo7_ref_floor_20261203/out/ref1000/cct_tr_dt2_r40_1000.npz"
        checks["CCTEMPO dt2 r32"] = populations(fine.with_name("cct_tr_dt2_r32_1000.npz"))
        checks["CCTEMPO dt2 r40"] = populations(fine)
        checks["Bargmann dt4 r24"] = populations(WAVE/"anchor_77K_laser_full_noW_r24_dt4.npz")
    else:
        ref = WAVE/"anchor_300K_laser_full_noW_r24_dt4.npz"
        checks["Bargmann dt4 r20"] = populations(WAVE/"anchor_300K_laser_full_noW_r20_dt4.npz")
        checks["Bargmann dt1 r16"] = populations(WAVE/"dtconv_300K_laser_full_noW_r16_dt1.npz")
        checks["CCTEMPO dt4 r20"] = populations(RAW/"cct_300K_dt4_r20.npz")
    y = populations(ref)
    assert np.allclose(y[0], np.diag(public["rho0"]), atol=1.e-12)
    # Keep the directly measured DAMPF differences available without rescoring a solver on the archive.
    freeze(dict(id=f"fmo{temp}", task="fmo-transfer", title=f"FMO, seven sites at {temp} K",
        ranked=True, temp_k=temp, n_sites=7, dt_out=1., t_max=1000., unit="fs",
        first_index=0, shape=[7], eps=.01, tolerances=[.05, .02, .01],
        hamiltonian=public["hamiltonian"].tolist(), rho0=public["rho0"].tolist(),
        bath={k:v.tolist() for k,v in public["bath"].items()}), y, ref.name, checks,
        ("CCTEMPO at 1 fs, rank 32" if temp == 77 else "Bargmann comb at 4 fs, 1 fs readout, rank 24"))

for n, rank, dt, stop in [
        (4,24,.5,28.),(8,24,.5,28.),(12,0,.5,28.),
        (16,36,.2,30.),(20,64,.2,25.),(24,64,.2,22.),
        (30,48,.25,23.25),(32,64,.15,18.),(40,80,.15,15.)]:
    peak = dicke_peak(n)[0]*n/50
    controls = {}
    if n == 12:
        label="ACE C++ CCTEMPO dt0.025 eps1e-8, all sites, no renormalization"
        raw=np.loadtxt(ACE/"ace_tr_dt0p025_1e-8_c64/occupations.out")[::20]
        assert np.allclose(raw[:,0],np.arange(57)*.5)
        target=-np.diff(raw[:,1:25:2].sum(axis=1))/.5
        np.testing.assert_allclose(target,np.loadtxt(ACE/"qd12_28ps_intervals.csv", delimiter=",", skiprows=1)[:,4],atol=1.e-12)
        other=OUT/"pareto_comb_formal/results/qd12_comb_hs/qd12_hs_full_b36_dt0p1.npz"
        controls[other.name]=interval(other,dt,stop)
        other=DOTS/"g50_n12_b36.npz"
        controls[other.name]=interval(other,dt,stop)
    else:
        ref=PHYS/"phys_g50_n30_b48.npz" if n==30 else DOTS/f"g50_n{n}_b{rank}.npz"
        label=ref.name
        target=interval(ref,dt,stop)
        if n != 30:
            chk={4:24,8:24,16:36,20:48,24:48,32:48,40:64}[n]
            check=[f"g50_n{n}_b{chk}_gdef.npz"]
            if chk != rank:
                check.append(f"g50_n{n}_b{chk}.npz")
            if n==40:
                check.extend(["g50_n40_b48_gdef_dt0075.npz","g50_n40_b48_deg6_gdef.npz"])
            for f in check:
                controls[f]=interval(DOTS/f,dt,stop)
        if n in (4,8):
            f=f"phys_g50_n{n}_b{16 if n==4 else 24}.npz"
            controls[f]=interval(PHYS/f,dt,stop)
    ranked=n in (4,8,12)
    primary=.01 if n<=16 else (.05 if n==30 else .02)
    freeze(dict(id=f"qd{n}",task="qd-superradiance",title=f"GaAs, {n} emitters at 4 K",ranked=ranked,
        n_sites=n,temp_k=4.,lifetime_ps=50.,gaas=GAAS_PARAMS,cutoff_rad_ps=10.,
        dt_out=dt,t_max=stop,unit="ps",first_index=1,shape=[],dicke_peak_per_ps=peak,
        eps=primary,tolerances=[e for e in (.05,.02,.01) if e>=primary]),target,label,controls,
        ("C++ ACE at 0.025 ps, threshold 10⁻⁸" if n == 12 else f"Bargmann comb, backbone rank {rank}"))

(HERE/"sources.json").write_text(json.dumps(LEDGER,indent=2,allow_nan=False)+"\n")
