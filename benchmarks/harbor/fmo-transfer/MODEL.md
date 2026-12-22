# FMO energy transfer

## Preparation

Use the supplied real symmetric Hamiltonian in the one-exciton basis (sites 1–7). A common diagonal shift has already been removed. The field polarization is (0.25, 0.85, 0). Projecting the pigment transition dipoles onto this vector and normalizing the resulting pure state gives `rho0`. Use it directly. At time zero the modes are in a product of free thermal states, independent of the electronic state. There is no trapping site, static disorder or drive after excitation.

## Dynamics

For site s, let P_s project onto the single excitation at s. Let a_sq lower oscillator q at that site. All sites have identical, independent baths. In wavenumber units,

```
H = case["hamiltonian"]
    + sum_sq [w_q a_sq† a_sq + w_q sqrt(S_q) P_s (a_sq + a_sq†)]
D[L] rho = L rho L† - (L† L rho + rho L† L)/2
d rho/dt = c { -i [H, rho]
              + sum_sq gamma_q [(n_q + 1) D[a_sq] rho + n_q D[a_sq†] rho] }
```

The arrays `freq`, `rate`, `hr` and `temp` in `case["bath"]` give w_q (cm⁻¹), gamma_q (cm⁻¹), S_q (dimensionless) and T_q (K). Use c = 1.8836515661233488e-4 radians per fs per cm⁻¹. For T_q > 0, n_q = 1 / expm1(w_q / (0.6950348 T_q)). For T_q = 0 set n_q = 0, including the two negative frequencies in the 300 K input. Each mode has its own effective temperature. The 77 K case has 31 modes per site and the 300 K case has 33.

Equivalently, the Gaussian bath correlation for t ≥ 0 in fs⁻² is

```
C(t) = sum_q (c w_q)^2 S_q exp(-c gamma_q t/2)
       [(n_q + 1) exp(-i c w_q t) + n_q exp(i c w_q t)].
```

Return the seven expectations of P_s. Each must come from the same physical preparation. The solver has no obligation to construct a density matrix.

Physical inputs follow Lorenzoni et al., Science Advances, DOI 10.1126/sciadv.ady6751, Table S1 and data release 10.5281/zenodo.16894519.
