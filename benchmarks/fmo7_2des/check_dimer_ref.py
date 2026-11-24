"""Verify our 77 K 31-Lorentzian FMO dimer bath directly against Zenodo 16894519 DAMPF & T-TEDOPA."""
from pathlib import Path
import numpy as np

import tnbt
from benchmarks.fmo7_2des import models

ZENODO = Path('/Users/zhou/autoresearch/FMO/refs/zenodo_16894519/extracted')
CM_TO_RAD_FS = 1.8836515661233488e-4


def main():
    # Exact Fig. S1 dimer from Lorenzoni et al. 2025 (w0=100, Delta=50 cm^-1, init on site 2)
    h = np.array([[-50.0, 50.0], [50.0, 50.0]], dtype=np.float64)
    rho0 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    case = dict(hamiltonian=h, rho0=rho0, bath=models.FMO7_BATH_77K_31L, dt_out=4.0, t_max=1000.0)

    times, rhos, _ = tnbt.solve(case, arm_rank=16, back_rank=16, metric='full', step_fs=4.0)

    dampf = np.load(ZENODO / 'DAMPF_FMO_EET_77K/output_data/Dimer_FigS1_Rhotel_BD_20_dt_1.0_NB_14_77K.npy')
    idx = np.round(times).astype(int)
    dampf_sub = dampf[idx]
    err_dampf = float(np.max(np.abs(rhos - dampf_sub)))
    pop_err_dampf = float(np.max(np.abs(rhos[:, 0, 0].real - dampf_sub[:, 0, 0].real)))
    print(f'TNBT vs DAMPF (77 K 31L dimer, 0..1000 fs): max|drho|={err_dampf:.5f}, max|dpop|={pop_err_dampf:.5f}')

    # Also compare exciton-1 population & coherence against T-TEDOPA (first 250 fs = 0.05 cm)
    evals, evecs = np.linalg.eigh(h)
    ex_rhos = np.einsum('ia,tij,jb->tab', evecs, rhos, evecs)
    tt = np.loadtxt(ZENODO / 'T-TEDOPA/data-dimer/data_dimer_T-TEDOPA_77K.csv', delimiter=',', skiprows=1)
    # In T-TEDOPA main.jl: time is in angular-frequency inverse units (cm), 0.1884 cm = 1000 fs
    t_fs_tt = tt[:, 0] / CM_TO_RAD_FS
    t_common = times[times <= t_fs_tt[-1]]
    p_tt = np.interp(t_common, t_fs_tt, tt[:, 3])
    p_tnbt = ex_rhos[:len(t_common), 0, 0].real
    print(f'TNBT vs T-TEDOPA (77 K dimer, 0..{t_common[-1]:.0f} fs): max|dP_ex1|={float(np.max(np.abs(p_tnbt - p_tt))):.5f}')


if __name__ == '__main__':
    main()
