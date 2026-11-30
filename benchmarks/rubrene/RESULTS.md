# Rubrene quantum hole transport

The first 300 K, 200-site calculation reached 450 fs on HPC2. Its 300–350 fs second-moment mobility is **50.7611 cm² V⁻¹ s⁻¹**. The same estimator on Huang's 100 deposited trajectories gives **44.7565 ± 0.5006 cm² V⁻¹ s⁻¹**. The Gaussian calculation conserves the electronic trace to $3.3\times10^{-12}$ but produces negative populations and excess probability outside the physical propagation bound. Its mobility is unconverged. The Li calculations reproduce the signed finite-system current against exact diagonalization. Higher-rank comparisons of the published 21-site curves and DC integrals are in progress. [Model and numerical criteria](REFERENCE.md) · [Run metadata](results/runs.json)

## Localized hole at 300 K

Both TNBT runs use an open 200-site chain, initial site 99, hopping +83 meV, the nine undamped frequencies and couplings of Huang SI Table III, and initially free thermal phonons. The Gaussian density calculation uses Bargmann degree 6, arm/backbone ranks 12/16, a 1 fs Strang step and trace-only truncation. The finite-Fock purification uses the nine published oscillator dimensions, ranks 8/12 and a 1 fs step. The SPA source averages 100 stochastic shared-bath trajectories. The source population standard errors describe finite sampling. The TNBT calculations use independent site baths. [Author deposit](https://doi.org/10.5281/zenodo.22928242) · [Measured profiles](results/population_profiles.csv)

| Ensemble quantity | Gaussian TNBT | Finite-Fock TNBT, raw | Native SPA |
|---|---:|---:|---:|
| $M_2(300\,\mathrm{fs})$, site² | 178.558 | 113.353 | 141.268 |
| $M_2(350\,\mathrm{fs})$, site² | 203.943 | 111.700 | 163.650 |
| $M_2(450\,\mathrm{fs})$, site² | 247.444 | 99.778 | 209.079 |
| 300–350 fs $M_2$ mobility, cm² V⁻¹ s⁻¹ | 50.7611 | −3.3053 | 44.7565 ± 0.5006 |
| 300–350 fs centered ensemble mobility, cm² V⁻¹ s⁻¹ | 50.1103 | −3.3052 | 44.7552 ± 0.5000 |

The published mean of the individual trajectory variances gives **44.6120 ± 0.5006** at 300 K. Reducing the 500 deposited trajectories reproduces the published means and standard errors at all five temperatures to $2\times10^{-14}$ cm² V⁻¹ s⁻¹. The Gaussian run has a minimum sampled electronic density eigenvalue of −0.006119 and a maximum total negative diagonal weight of 0.010879. At 350 fs its population half-L1 distance to the SPA ensemble is 0.05524. The low-rank finite-Fock run retains squared norm 0.44047 at 300 fs and 0.36859 at 350 fs. Dividing its populations by that weight moves the inferred mobility to **91.3809**. The large lost weight precludes a mobility comparison from this rank. [300 K figure](results/huang-300K.pdf) · [Time and radius diagnostics](results/localized.csv) · [SPA comparisons by time](results/spa_comparisons.csv)

The onsite bath cannot move the carrier between sites. For $x=n-99$, $v=2|V|/\hbar$, and $R>vt$, the physical probability outside $|x|<R$ is bounded by $2\exp[2(\sqrt{R^2-(vt)^2}-R\operatorname{arcosh}(R/(vt)))]$. To see this, conjugate the Hamiltonian by $e^{\alpha x}$. The anti-Hermitian part of the hopping bounds norm growth by $v\sinh\alpha$. Apply the exponential bound to each tail of the initially localized charge and minimize over $\alpha>0$. At 50 fs and $R=25$, the bound is $4.72\times10^{-10}$. The Gaussian run puts positive mass $3.18\times10^{-4}$ and negative mass of magnitude $2.00\times10^{-3}$ there. Those sites contribute **−7.40 site²** to its second moment. The finite-Fock run puts positive mass $1.22\times10^{-13}$ there. This gives an independent check on the effect of compression before the late-time mobility window.

## Equilibrium current in the 21-site ring

Li's native 40 meV samples integrate to **5.45579** for mixed Holstein–Peierls and **5.05491** for pure Peierls through 2000 atomic units. The reported DC values are **5.85191** and **5.41705**. The sampled mixed integral contains signed contributions of +21.793 and −16.337 cm² V⁻¹ s⁻¹. A uniform residual of only 0.1% of mixed $C(0)$ across this window changes the integral by about 0.435, the size of the published DC difference. At 30 meV the published mixed and pure Peierls mobilities are **10.28263** and **11.84784**. The current results do not yet establish the sign reversal or a DC plateau. [Native curves](data/li2021_fig2d_equilibrium_correlation.csv) · [Li mobility data](data/li2021_fig1_equilibrium_mobility.csv)

At 40 meV the direct mixed calculation with ranks 10/16, 32 thermal slices, 40 bond levels and a 25 au step gives $C(0)=2.6224303\times10^{-5}$ au against $2.6228206\times10^{-5}$ au in the deposit. Yet its 2000 au integral is **4.78439**, and the maximum signed-component errors reach 2.375% (real) and 2.388% (imaginary) of reference $C(0)$. The pure Peierls result at the same controls is **7.01500** through 2000 au and **7.34004** through 4000 au. At 30 meV its 4000 au result is **15.23611**. The first Li 2020 nine-mode control gives **56.7202** through 6000 au at 300 K, compared with **46.1** digitized from Fig. 2 and **47** in Table S1. All quoted TNBT mobilities are finite-window measurements. [Exported curves](results/equilibrium.csv) · [Li 2020 source](https://doi.org/10.1021/acs.jpclett.0c01072)

## Independent finite-system verification

The exact calculation enumerates the one-hole electronic and oscillator occupations, diagonalizes the joint Hamiltonian, and evaluates the thermal Lehmann sum. The Peierls fixture uses four periodic sites, hopping −120 meV, a 50 cm⁻¹ bond oscillator with dimensionless coupling 4, and 300 K. The mixed fixture uses three periodic sites, hopping −55 meV, a 32 meV local oscillator with force amplitude 29 meV, and a 10 meV bond oscillator with amplitude 23 meV. Both use the full electronic and phonon-assisted current. [Author fixture](https://github.com/shuaigroup/Renormalizer/blob/0.0.1/renormalizer/transport/tests/test_kubo.py) · [Independent implementation](exact.py)

All rows use 64 thermal slices, a 0.25 fs real-time step, and output at 0, 2 and 4 fs. Errors are maxima over those times in units of exact $C(0)$. The energy-unit current is $j/(ea/\hbar)$. The jobs used x86-64 CPUs on HPC2 and float64/complex128 arithmetic.

| Ring | Fock levels | One-hole dimension | Arm / backbone rank | Exact $C(0)$ (meV²) | Max real error | Max imaginary error | $\log Z_{\rm TNBT}-\log Z_{\rm ED}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Peierls | 2 | 64 | 32 / 144 | 2421.703646 | 1.09 × 10⁻⁴ | 1.08 × 10⁻⁴ | 3.93 × 10⁻⁵ |
| Mixed | 2 | 192 | 32 / 144 | 1543.391666 | 2.10 × 10⁻⁵ | 1.11 × 10⁻⁵ | 1.19 × 10⁻⁴ |
| Mixed | 3 | 2187 | 32 / 64 | 2732.623510 | 1.73 × 10⁻⁵ | 1.19 × 10⁻⁵ | 1.86 × 10⁻⁴ |

For the 192-state ring, the exact 4 fs current is $753.10346-1315.62638i$ meV². Comparing the bare, assisted and both mixed pairs tests the relative signs and their cancellation. The 64- and 192-state oracles also evaluate $\mathrm{Tr}(\rho_\beta j^2)$ directly. Its difference from the spectral value is below $2\times10^{-15} C(0)$. Their pairwise detailed-balance residuals are below $1.4\times10^{-15}$ in summed downward spectral weight. These checks verify the independent reference. The propagation errors appear in the table.

## Cost and accuracy of the truncation

This equal-rank test uses the Li 2021 mixed 40 meV model at 300 K on 21 sites. It uses local levels 8/4/4/4, 24 bond levels, 16 thermal slices, a 50 au real-time step, and arm/backbone ranks 6/8. Compare the integral on the 41 native samples through 2000 au. Its reference value is **5.45579 cm²/(V·s)**. All three jobs ran simultaneously on one HPC2 node with one CPU core per calculation.

| Truncation | Native-grid integral (cm²/(V·s)) | Max real error / $C(0)$ | Max imaginary error / $C(0)$ | Total solver wall (s) |
|---|---:|---:|---:|---:|
| Unweighted | 8.79890 | 0.06184 | 0.06264 | 114.8 |
| Trace-only | 9.71953 | 0.09122 | 0.09641 | 179.8 |
| Full current guide | 7.68613 | 0.05010 | 0.05465 | 434.2 |

The full guide took 110.4 s to propagate its adjoint pilot and 10.6 s to fit. It improved the integral at this rank. All three errors exceed the external curve target. The ratios of the final to initial squared current-source norm were 0.2874, 0.2087 and 0.0215, respectively. These values measure the information lost from the full state, including directions with little weight in the chosen observable. [Source correlation](data/li2021_fig2d_equilibrium_correlation.csv) · [Primary model](https://pmc.ncbi.nlm.nih.gov/articles/PMC8275621/)

On the same physical discretization and thermal rank, unweighted real-time ranks 8/12 give 5.64020 in 338.8 s. Ranks 10/16 give 4.55245 in 872.2 s. Their maximum real/imaginary curve errors are 4.96%/4.64% and 4.96%/4.64% of reference $C(0)$. The lower cost and smaller integral error at ranks 8/12 qualify the equal-rank advantage of the guide. The 450 fs Gaussian baseline took 4822 s with process peak RSS 1884 MiB. The finite-Fock ranks 8/12 run took 1863 s with peak RSS 719 MiB. Both measurements include work on HPC2 x86-64 CPUs. [Run settings and costs](results/runs.json)

The original Slurm launcher requested multiple CPUs per task at allocation time. A running four-CPU guide had all threads bound to one CPU. Its measured time is valid for that affinity. The current launcher passes the requested CPUs explicitly to the job step. A four-CPU step in the same allocation verified four allowed CPUs. Existing production runs retain their original launch settings. [Launcher](hpc2.sbatch) · [HPC2 job ledger](results/hpc2_jobs.tsv)
