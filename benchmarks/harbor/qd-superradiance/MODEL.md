# Quantum dots in a shared optical channel

## Preparation and evolution

Use `n_sites` identical two-level dots in the fully excited product state. Every dot has an independent, initially undisplaced free thermal phonon bath. Work in a rotating frame. There is no drive, detuning, excitation exchange or extra dephasing. The lifetime of an isolated dot is 50 ps. Write n_s for the excited-state projector at site s and sigma_s^- for its lowering operator.

```
S^- = sum_s sigma_s^-
H/hbar = sum_sk [w_k b_sk† b_sk + n_s g_k (b_sk + b_sk†)]
D[L] rho = L rho L† - (L† L rho + rho L† L)/2
d rho/dt = -i [H/hbar, rho] + D[S^-] rho / lifetime_ps
```

The jump operator is a coherent sum. The number of excitations can fall from N to zero. Each site couples to an independent copy of the same spectral density.

## Acoustic phonons

Use J(w) = sum_k |g_k|² delta(w - w_k). The spectral density below uses SI units. Insert angular frequencies in rad/s and multiply the deformation potentials in eV by 1.602176634e−19 J/eV.

```
A(w) = D_e exp[-(w a_e/(2 c_s))²] - D_h exp[-(w a_h/(2 c_s))²]
J(w) = w³ A(w)² / (4 pi² rho_m hbar c_s^5)
```

`case["gaas"]` contains lengths in metres, mass density in kg/m³, sound speed in m/s and signed deformation potentials in eV. Use hbar = 1.054571817e−34 J s and k_B = 1.380649e−23 J/K. The cutoff is 10 rad/ps. To use ps throughout, J_ps(w) = 1e−12 J_SI(1e12 w). The thermal factor is coth(hbar w_SI / (2 k_B T)) with T = 4 K. The correlation at t = 0 is about 0.24988 ps⁻².

## Readout

I(t) = ⟨S^+ S^-⟩ / lifetime_ps = −d⟨sum_s n_s⟩/dt. Report its interval average in ps⁻¹ at the right edge of each bin. The value `dicke_peak_per_ps` is the continuous maximum of I for the phonon-free problem. The ideal ladder decays from k to k − 1 excitations at rate k(N − k + 1)/lifetime_ps. Use this limit to check units.

The physical model follows Richter and Cygorek, arXiv 2610.10259, Sec. S4, and Krummheuer et al., DOI 10.1103/PhysRevB.71.235329.
