# LH2 two-dimensional electronic spectroscopy

This benchmark predicts the signed, absorptive third-order spectrum of isolated *Rhodopseudomonas acidophila* LH2. The primary comparison is the 293 K Keil data. The second endpoint is 80 K. The experimental signal contains ground-state bleach (GSB), stimulated emission (SE), and excited-state absorption (ESA). The target calculation propagates the electronic system and its quantum baths non-perturbatively through all three time intervals. The optical signal is third order in the incident fields. [Keil experiment](https://doi.org/10.1021/acs.jpclett.5c03917) · [Measurement methods](https://doi.org/10.1021/acs.jpclett.5c03917.s001) · [Experimental archive, v1](https://doi.org/10.5281/zenodo.17670923)

**Reference instance.** Use the Cupellini–Lipparini–Cao 300 K molecular-dynamics matrix and revised room-temperature bath/disorder at 293 K. At 80 K use their 77 K crystal matrix and corresponding bath/disorder. Evaluate thermal occupation at the actual experimental temperature. The temperature substitutions and the extension of the published linear-spectroscopy model to the double-excitation sector are benchmark choices. The public runner selects this canonical parameter set by default. Select `--preset legacy_50` for the historical sensitivity model. [Model paper](https://doi.org/10.1021/acs.jpcb.0c05180) · [Parameter tables](https://doi.org/10.1021/acs.jpcb.0c05180.s001) · [Original model paper (local PDF)](../../../FMO/.knowledge/.raw/doi/10.1021-acs.jpcb.0c05180.pdf) · [Full audit and literature map](../../output/pdf/lh2_2des_reference.pdf)

## Electronic model

All energies and couplings below are in cm⁻¹. The site IDs in the original workbook and the CSVs are zero-based. In subunit $u=0,\ldots,8$, site $3u$ is B850α, $3u+1$ is B800, and $3u+2$ is B850β. Load the entire signed matrix and the three-dimensional transition dipoles in the same site order and phase convention. The dipole norms in workbook units average 8.656 for α, 8.618 for β and 9.316 for B800. Preserve their relative magnitudes. One common optical scale cancels in the normalized comparison. [Workbook](https://doi.org/10.1021/acs.jpcb.0c05180.s002) · [Sites, centers, dipoles and disorder](data/sites.csv)

| Electronic input | 293 K, using the 300 K source | 80 K, using the 77 K source |
|---|---:|---:|
| Vertical energies, B850α / B850β / B800 | 12798.4 / 12805.7 / 13021.0 | 11162.7 / 11030.4 / 11351.4 |
| Nearest B850 couplings, within / between dimers | 339.2 / 317.5 | 357.0–364.2 / 402.7–411.8 |
| Independent Gaussian static disorder **standard deviations**, α / β / B800 | 270 / 270 / 40 | 250 / 250 / 60 |
| Full matrix with no frequency shift | [Warm matrix](data/H_vertical_293K.csv) | [Cold matrix](data/H_vertical_80K.csv) |

Let $a_i^\dagger$ raise the two-level pigment $i$ and $n_i=a_i^\dagger a_i$. Operators on different sites commute and $(a_i^\dagger)^2=0$. Use

$$
H_{\rm el}/hc=\sum_i (E_i^{\rm vert}+\delta_i+\Delta)n_i+
\sum_{i<j}V_{ij}(a_i^\dagger a_j+a_j^\dagger a_i).
$$

Draw $\delta_i$ once per complex and use it in every sector, pathway, polarization and delay. Keep the ground state, all 27 single excitations, and all 351 unordered pairs $|ij\rangle$ with $i<j$. A pair has the sum of the two occupied site energies. A hop to an empty site retains $V_{ik}$ with the other excitation as spectator. Set the additional pair interaction $U_{ij}$ to zero. Use $\boldsymbol\mu^+=\sum_i\boldsymbol\mu_i a_i^\dagger$ and its adjoint for both ground–single and single–double transitions. Couple each bath to $n_i$ in every sector. Start in the electronic ground state with an equilibrium ground-surface thermal bath. Preserve system–bath correlations through excitation, waiting and detection. [Model Hamiltonian, Eq. 2](https://doi.org/10.1021/acs.jpcb.0c05180) · [LH2 double-excitation optical model](https://doi.org/10.1021/jacs.7b02130)

**Energy convention.** The deposited diagonal is vertical. Use it directly with an unshifted oscillator bath and linear site–bath coupling. Completing the square for a displaced oscillator subtracts $g^2/\nu$ from the energy minimum, hence $E^{00}=E^{\rm vert}-\lambda$. An implementation using completed squares must supply this minimum energy. A common frequency origin $\Delta$ changes neither the inter-ring gap nor this convention. As an input check, bare dipole-weighted bright pairs lie near 12073.6 and 12971.5 cm⁻¹ in the warm matrix, and 10232.7 and 11275.9 cm⁻¹ in the cold matrix. Bath dressing, disorder and optical registration follow that check. [Author arrays](https://doi.org/10.1021/acs.jpcb.0c05180.s002)

## Quantum bath

Assign independent Gaussian harmonic baths to each site. The full numerical curves include the continuum and broadened molecular vibrations. The CSV ordinate is $q_i(\nu)=J_i(\nu)/\pi$ in the following convention. With $b_T=k_BT/(hc)=0.695035T$ in cm⁻¹ and $\kappa=2\pi c=1.883652\times10^{-4}$ for time in fs and wavenumber in cm⁻¹,

$$
\lambda_i=\int_0^\infty\frac{q_i(\nu)}{\nu}\,d\nu,\qquad
\frac{\langle B_i(t)B_j(0)\rangle}{(hc)^2}=\delta_{ij}\int_0^\infty q_i(\nu)
\left[\coth\!\left(\frac{\nu}{2b_T}\right)\cos(\kappa\nu t)-i\sin(\kappa\nu t)\right]d\nu .
$$

| Site class | Source suffix, warm / cold | Nominal continuum λ, warm / cold | Nominal vibrational λ | Integrated finite-grid λ, warm / cold |
|---|---|---:|---:|---:|
| B850α | B850a.140 / B850a.080 | 140 / 80 | 143 | 280.359 / 221.711 |
| B850β | B850b.140 / B850b.080 | 140 / 80 | 165 | 301.876 / 243.228 |
| B800 | B800.040 / B800.080 | 40 / 80 | 139 | 178.573 / 217.672 |

Use the supplied 6000 points from 0 to 2999.5 cm⁻¹ at 0.5 cm⁻¹ spacing. Interpolate $q$ linearly and use zero above the grid. At zero use the first-segment slope for $q/\nu$. The integral in the last column uses that prescription. The paired warm-minus-cold curves isolate the Drude continuum and give $\gamma=106.17675$ cm⁻¹, or 50 fs. The SI rounds this to 100 cm⁻¹. Its revised warm B800 total reads 189, whereas its component sum is $139+40=179$ cm⁻¹. For a bandwidth sensitivity, continuing the analytic Drude tail above the grid adds about 3.15 / 3.15 / 0.90 cm⁻¹ at 293 K or 1.80 cm⁻¹ per class at 80 K. Report which bandwidth was used. A fitted bath representation should reproduce the complex correlation and thermal detailed balance over the frequencies and time lags used by the optical response. [Original six curves](https://doi.org/10.1021/acs.jpcb.0c05180.s003) · [Warm input](data/bath_q_293K.csv) · [Cold input](data/bath_q_80K.csv)

## Experimental alignment

Keil used detergent-isolated LH2 in Tris-HCl/LDAO buffer with glucose, glucose oxidase and catalase, mixed 1:2 with glycerol. The authors depict the 1NKZ nonamer in their SI. The crystal structure was measured at 100 K on strain 10050. The experimental preparation identifies the species but leaves the strain unspecified. [1NKZ structure paper](https://doi.org/10.1016/S0022-2836(03)00024-X) · [PDB biological assembly](https://doi.org/10.2210/pdb1NKZ/pdb) · [Local 1NKZ coordinates](../../../tnbt/benchmarks/external_data/1NKZ.pdb) · [Keil SI, Sec. 1](https://doi.org/10.1021/acs.jpclett.5c03917.s001)

1. **Read the signed absorptive maps.** In the Zenodo ZIP select the temperature, polarization and exact delay under `2DES/`. Each `2D_Total_Real_<delay> fs.txt` has a header row and column around a 100 × 100 signal. The top row is excitation $\bar\nu_1$, the first column is detection $\bar\nu_3$. Multiply both by 1000. Rows in the signal block are detection and columns excitation. Plot excitation horizontally. The B800-pump/B850-probe cross peak is below the diagonal. With the usual optical response convention, Fourier transform rephasing with $e^{-i\kappa\nu_1t_1+i\kappa\nu_3t_3}$ and nonrephasing with $e^{+i\kappa\nu_1t_1+i\kappa\nu_3t_3}$. Restore the numerical rotating frame on both axes and sum the real parts. Positive bleach/SE and negative ESA define the phase/sign check. [Phased maps](https://doi.org/10.5281/zenodo.17670923)
2. **Calibrate a single band origin using 1D absorption.** At 293 K use the independent B800 spectrometer maximum, **12468.83 cm⁻¹**. Compute the same band maximum in the disorder-averaged model absorption, including the optical-frequency prefactor and matching spectral resolution. Set $\Delta=\bar\nu_{800}^{\rm exp}-\bar\nu_{800}^{\rm calc}$ once and freeze it before 2DES scoring. Add $\Delta$ per excitation or translate both optical axes before applying the measured pulse. Publish absolute and calibrated spectra. For the independent cold matrix, the 80 K local-oscillator B800 maximum is **12458.63 cm⁻¹**. A separate cold calibration leaves the B850–B800 gap as a prediction. As a distinct thermal-occupation test, hold the warm Hamiltonian, bath density, disorder and origin fixed and change only $b_T$. The published matrices have different absolute electronic-energy origins. [Spectrometer trace](data/keil_absorption_293K_spectrometer.csv) · [Five local-oscillator absorption traces](data/keil_absorption_local_oscillator.csv)
3. **Apply the pulse and the acquisition resolution.** The NOPA spectrum contains 1340 normalized counts between 780.605 and 909.242 nm. The wavenumber column in the original file also needs the factor of 1000. Both ends exceed 70% of the peak. For the stated instrument model, treat counts as relative in-band spectral intensity versus wavenumber. Use its square root as field amplitude, common beam envelopes, and flat phase. At each end append an amplitude tail $[1+\cos(\pi d/W)]/2$ times the boundary amplitude, with $0\le d\le W$ and $W\simeq652$ cm⁻¹. This gives about 12 fs intensity FWHM. Repeat with the hard-cropped measured interval, which gives about 16.5 fs. Convolve the response with three complex incident fields and heterodyne with the conjugate local oscillator. Pulse overlap matters near zero waiting time. A counts-per-wavelength calibration would require the dispersion/Jacobian and detector response. The SI reports 33/55 cm⁻¹ excitation/detection resolution and a −230 to +550 fs coherence scan at 2 fs steps. Some run headers differ, including the room-temperature −130 to +170 fs scan. Use native grids, document the impulse response, and apply instrumental broadening once. [NOPA samples](data/keil_pulse_in_band.csv) · [Experimental methods](https://doi.org/10.1021/acs.jpclett.5c03917.s001) · [Finite-pulse response derivation](https://doi.org/10.1063/1.4985888)
4. **Compute each polarization from the fourth-rank tensor.** Keil’s AP, CP and MA pulse/detection angle sequences are $(0,0,0,0)$, $(90,90,0,0)$, and $(54.7356,54.7356,0,0)$ degrees. For ordered molecular dipoles define $A=(\mu_1\cdot\mu_2)(\mu_3\cdot\mu_4)$, $B=(\mu_1\cdot\mu_3)(\mu_2\cdot\mu_4)$ and $D=(\mu_1\cdot\mu_4)(\mu_2\cdot\mu_3)$. Their isotropic weights are $(A+B+D)/15$ for AP, $(4A-B-D)/30$ for CP and $A/9$ for MA. Apply these within each pathway for each disorder realization. For equally calibrated signals $S_{\rm MA}=(S_{\rm AP}+2S_{\rm CP})/3$. Use the measured MA for kinetics. Use the signed AP and CP on a common relative scale for anisotropy. [Rotational averaging](https://doi.org/10.1063/1.434725) · [Polarization settings](https://doi.org/10.1021/acs.jpclett.5c03917.s001)

## Scoring observables

Use one positive **20 fs MA map maximum per temperature** across the waiting-time series. Apply the equivalent normalization once to the simulated MA series. Keil Fig. 1 displays 20, 500 and 4000 fs. Score the native common frequency support, preserve signed ESA, and report B800/B850 diagonals, the negative blue-side B850 signal and the lower cross peak separately. Do not mix independently normalized AP and CP maps into an anisotropy. Report disorder-batch uncertainty and convergence of propagation, bath fit and coherence windows on the actual observables. [Keil Fig. 1](https://doi.org/10.1021/acs.jpclett.5c03917)

**B800 → B850 cross-peak kinetics.** Integrate the signed MA response over the closed intervals below, using only native points inside the window and trapezoidal integration on both axes. The dimensionless trace divides the integral by the area spanned by those nodes and the 20 fs MA maximum. Fit $A_\infty+B\exp(-t_2/\tau)$ to every available delay from 100 to 6000 fs with equal weights. The authors do not specify the exact integration polygon in Fig. S2. Apply the supplied reproducible window identically to experiment and theory. [Measured areas and normalized traces](data/keil_ma_crosspeak.csv) · [Published fit, Fig. S2](https://doi.org/10.1021/acs.jpclett.5c03917.s001)

| Temperature | Pump window (cm⁻¹) | Detection window (cm⁻¹) | Measured MA peak at 20 fs | Fixed-window τ | Keil Fig. S2 τ |
|---|---:|---:|---:|---:|---:|
| 293 K | 12369–12569 | 11495–11695 | 0.00025303 | 0.838 ps | 0.66 ps |
| 80 K | 12359–12559 | 11348–11548 | 0.00011744 | 1.018 ps | 1.28 ps |

**B850 anisotropy.** At each shared AP/CP delay bilinearly interpolate the four red/blue pump–probe pairs from Fig. S6. At 293 K the pump values are 11460/11750 and the GSB–SE/ESA probe values are 11370/11900 cm⁻¹. At 80 K they are 11340/11590 and 11350/11750 cm⁻¹. Average the signed ensemble signals first, then form $r=(S_{\rm AP}-gS_{\rm CP})/(S_{\rm AP}+2gS_{\rm CP})$. Exclude denominators indistinguishable from pre-overlap noise. Use $g=1$ for the raw reduction. At 80 K also show $g=(0.5/0.6)^2$ as a sensitivity derived from the run names under equal scaling of the four fields. The CP header repeats the 0.5 nJ parallel settings, while its directory specifies 0.6 nJ CP. At red/red and 500 fs this changes $r$ from 0.076 to 0.210, close to the published trace. The SI mentions possible polarizer misalignment. The 293 K raw red/red value is 0.099. Compare the low-temperature dependence on excitation frequency separately from absolute gain. [Signed AP/CP traces and both reductions](data/keil_b850_anisotropy.csv) · [Keil Fig. S6](https://doi.org/10.1021/acs.jpclett.5c03917.s001)

## Competing models and independent numerical checks

| Reference | Independent use |
|---|---|
| **Detergent Drude model, Kulkarni et al.** | 27 *acidophila* sites. Vertical B850/B800 site energies 12390/12540 cm⁻¹, B850 within/between couplings 315/245, nearest B800 −19 and dominant inter-ring +32 cm⁻¹. Use $J=2\lambda\gamma\nu/(\nu^2+\gamma^2)$ and $(\lambda,\gamma,\sigma)=(160,53,220)$ for B850 and $(35,35,50)$ for B800. Their detergent HEOM benchmark prepares a thermal B800 population and gives a mean downhill rate of 0.83 ps⁻¹. Fig. 6b survives the published correction to generalized Förster results. Exact matrix replication requires the authors’ full mixed-ring coupling specification. [Study](https://doi.org/10.1016/j.bpj.2025.01.011) · [Correction](https://doi.org/10.1016/j.bpj.2025.10.032) |
| **Legacy isolated-pigment 50-mode hypothesis** | The 50 tabulated frequencies cover 84–1680 cm⁻¹, $\sum S_k=0.303$ and $\sum S_k\nu_k=217.6609$ cm⁻¹. The original 24-site input uses $J=2\pi\xi\nu e^{-\nu/200}$ with $\xi=0.40$ for every pigment. The historical 27-site runner changes B800 to 0.12, yielding continuum λ values 160/48 cm⁻¹, and uses identical undamped vibrations on both rings. Kundu describes mild broadening of its aggregate spectral profile. These are distinct bath specifications. [Frequency/HR pairs](data/legacy_50_modes.csv) · [Pigment measurements](https://doi.org/10.1063/1.3518685) · [Runeson source archive](https://doi.org/10.5281/zenodo.14803624) |
| **Kundu–Makri / Runeson population benchmark** | Use the 8 B800 + 16 B850 *molischianum* model with the same initial B800 preparation as the reference. The quantum path-integral population transfer is about 0.5 ps. Runeson’s deposited fully quantum comparison curve was digitized from Kundu. This validates structured-bath population propagation. An optical cross-peak fit includes GSB, SE and ESA contributions. [Kundu, Dani & Makri](https://doi.org/10.1063/5.0093828) · [Structured-bath treatment](https://doi.org/10.1126/sciadv.add0023) · [Runeson comparison](https://doi.org/10.1126/sciadv.adw4798) · [Dryad](https://doi.org/10.5061/dryad.sj3tx96fn) |
| **HEOM dimer with optical double excitation** | Reproduce rephasing and nonrephasing GSB, SE and ESA for two single excitations and one double excitation. This checks pathway signs, multitime bath memory and the frequency convention independently of LH2 parametrization. Lieberherr et al. supply a corresponding seven-site FMO case with 21 doubles. [Chen et al., Fig. 1](https://doi.org/10.1063/1.3293039) · [Lieberherr et al., SI](https://doi.org/10.1063/5.0299204) |

**Historical figure audit.** The 1NKZ construction correctly gives 18 B850 and nine B800 sites. The old runner combined 12415/12215/12500 cm⁻¹ site energies, 363/320 cm⁻¹ B850 couplings, a global point-dipole prefactor of 135000 cm⁻¹ Å³, and an extra site-specific bath counterterm. Its cited sources do not establish these diagonals as a matched set of 0–0 energies. The old Gaussian SDs were 135/80 cm⁻¹. Each saved disorder draw uses one all-parallel direction. The paper figure compared 15 of 16 draws to MA. On the four displayed delays its global correlation is 0.5740 before and 0.8922 after the −110 cm⁻¹ shift. All 16 draws give 0.5377 and 0.8698. The legacy linear peaks require shifts of −105 for B850 and −24 cm⁻¹ for B800. Use those results to track sensitivity to assumptions. [Legacy model](models.py) · [Runner](run.py) · [Audit and figure provenance](../../output/pdf/lh2_2des_reference.pdf) · [Strümpfer–Schulten full-text reading copy at PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC2802260/)

## Physical scope and interpretation

- The structured electronic model is derived from a membrane simulation and a crystal calculation. Keil measured LDAO-solubilized LH2 in glycerol. The detergent family tests the importance of this preparation difference. Cooling at fixed warm parameters tests thermal occupations alone. The independently specified cold model also changes the electronic couplings and bath/disorder. On the same local-oscillator measurement, cooling moves B850 by about −142 cm⁻¹ and B800 by about −5 cm⁻¹. [Electronic structure](https://doi.org/10.1021/acs.jpcb.6b06585) · [Measured bands](data/keil_absorption_local_oscillator.csv)
- The 351 pairs exhaust the hard-core double-$Q_y$ sector. Interpigment charge-transfer states, their fluctuating mixing, true biexciton binding and on-pigment $Q_y$-to-higher-state ESA require extra parameters and optical operators. Charge-transfer mixing can contribute to the B850 width, and Segatta identifies possible $Q_y$-to-Soret absorption near B800. Adding explicit charge transfer requires reassessing disorder already fitted by an effective Frenkel model. Fifth-order transient-grating annihilation is a separate observable from third-order ESA. [Charge-transfer model](https://doi.org/10.1021/acs.jpclett.8b03233) · [Segatta et al.](https://doi.org/10.1021/jacs.7b02130) · [Keil SI](https://doi.org/10.1021/acs.jpclett.5c03917.s001)
- The pulse archive supplies neither spectral phase nor complete spectral tails. Absolute cold AP/CP gains and the original S2 integration boundary are unresolved. The finite-pulse alternatives, explicit masks and gain columns above make those uncertainties visible.
- The literature audit located full-ring approximate nonlinear spectra, single-ring quantum-vibronic photon echoes, and non-perturbative full-ring population dynamics. It found no published, numerically converged two-ring LH2 reference with a thermal quantum bath and the full waiting-time-dependent double-manifold ESA response. Use the dimer and population controls for solver validation and Keil for the optical experiment. [Segatta](https://doi.org/10.1021/jacs.7b02130) · [Sardjan](https://doi.org/10.1021/acs.jpcb.0c08126) · [Quantum-vibronic ring echoes](https://doi.org/10.1063/1.4820135)

## Running and scoring

Run these modules from the checkout root with FP64 JAX. The runner uses Bargmann coordinates for the independent Gaussian bath. Full-observability 2DES uses one forward pilot followed by one adjoint pass. Select `--basis wh` or `--basis fock` for those finite basis models. A fixed projection such as `--pol-idx 0` is a solver control. For the experiment, request `--polarization MA AP CP` together. Six pump directions integrate the fourth-rank isotropic tensor exactly. Each direction shares a waiting trajectory across its parallel and two transverse readouts. Full BT trains the guide on the pooled detector histories before computing their signed optical sum. Converge the weak CP and ESA features with this common guide. The runner writes one atomic NPZ per draw and polarization, with source-order shifts, site permutation, rotating frame, solver settings and pilot schedule. Joint files share the same measured cost. Count it once.

```bash
python -m benchmarks.lh2_2des.run --preset cupellini --draw 0 --pol-idx 0 \
  --temp-k 293 --bath-bins 64 --basis bargmann --degree 4 --arm-rank 4 --back-rank 6 \
  --dt 4 --t1 16 --t3 16 --t2-list 0,4,8,12,16 --out output/lh2/cup-control.npz
python -m benchmarks.lh2_2des.run --mode bath --temp-k 293 --bath-bins 2048 \
  --t1 7800 --dt 4 --out output/lh2/bath-293-2048.npz
```

The bath check compares each model correlation with four-node Gauss integration on every interval of the deposited table. Report the maximum and RMS complex errors relative to each class's $C(0)$. At 293 K, 64 bins give a largest three-class error of 0.00337 through 100 fs and 0.8461 through 1 ps. Through 7.8 ps the largest errors at 1024, 2048 and 4096 bins are 0.0222, 0.00348 and 0.00144. At 80 K these are 0.0236, 0.00345 and 0.00144. These values characterize the bath representation. Converge the optical readouts separately.

Select `--compact-modes 72` or `--compact-modes 96` to use the conditioned Brownian–Padé fit in the Bargmann basis. The budget counts the physical oscillators and the shared thermal modes. The output records the actual counts after equal poles are combined, the input coefficient digest, temperature, and Padé order. The same option works with `--mode bath`, `linear`, and `2des`. Use `--bath-bins 512` for the independent short-lag control. A linear checkpoint uses the same `--checkpoint DIR --checkpoint-stride N` options as a 2DES run. Give each draw, solver configuration, and tile its own directory. [Frozen coefficients and their provenance](data/README.txt)

For a matched historical control, use all 50 vibrons, the archived 12050 cm⁻¹ rotating frame, degree 6, ranks 4/6, and the original single direction. The archived clean run used projection 0. Draw `s06` used projection 6 and NumPy seed 6 in the original 18-B850/9-B800 site order, with SDs 135/80 cm⁻¹. The saved legacy results report the 293 K continuum counterterms before the near-zero pole rounding. They retain fit diagnostics. The 35 numerical pole rows distributed here come from the subsequent frozen HPC2 replay of that fit, which avoids platform-dependent least-squares refitting. The 80 K historical runner still evaluates its original fit. [Frozen B850 continuum](data/legacy_ohmic_293K.csv) · [Historical submission](hpc2_lh2_clean50.sbatch)

```bash
for basis in wh bargmann; do
  for draw in clean 6; do
    pol=0
    if [ "$draw" = 6 ]; then pol=6; fi
    python -m benchmarks.lh2_2des.run --preset legacy_50 --draw "$draw" --pol-idx "$pol" \
      --basis "$basis" --degree 6 --arm-rank 4 --back-rank 6 --bundle-rank 12 \
      --dt 4 --sample-stride 2 --t1 16 --t3 16 --t2-list 0,8,16 \
      --observability full --dual-iters 1 --out "output/lh2/legacy-${draw}-${basis}.npz"
  done
done
```

For the experimental target, keep the dense waiting timeline in each trajectory. Tile the pump and detection grids to fit memory. Every tile uses the same global horizons, waiting guide, model and solver settings. A smaller detection tile repeats the pump and waiting propagation. For each saved waiting time the ground-state bleach applies the free bath propagator to the original pump seed. During preparation, the checkpoint journals the open pilot and detector trajectories and their requested frames. Each source stores the finished guides and a separate prepared reader for each contributing detector and sector. During measurement it commits signed readout blocks and the open excited-state integrator cursor. Linear response gives each Cartesian axis its own preparation, fitted guide, and linear journal with the completed correlation prefix and open cursor. Restart with the same command and checkpoint directory after an interrupted allocation. The scorer checks complete coverage before reading the six pathways. It stages one signed material tensor at a time on local scratch for a tiled run. Set `TMPDIR` to a volume large enough for one complex128 tensor of shape (pump, waiting, detection). The example below requires 0.56 GiB for that tensor.

Qualify the material solver and pilot ranks, time-step accuracy and peak memory on the target hardware before the full schedule. At 2048 modes/site, Hermite degree 6 and arm rank 8, one padded complex128 bath-arm state alone occupies about 1.6 GB across the 27 pigments. Pilot ensembles, detector states and compiler workspaces add to this. The long-window example gives a runnable schedule. Its complete 2048-mode trajectory has not been qualified on one H100. Start with a single small tile and its independent neighboring tile. Increase tile widths only after measuring peak memory and wall time. Keep the global training settings fixed across every tile.

```bash
# bash. Select one temperature and draw per submission group.
temp=293
draw=0
dir="output/lh2/keil-$temp"
bins=2048
base=(--preset cupellini --temp-k "$temp" --draw "$draw" --basis bargmann --bath-bins "$bins"
      --dt 2 --degree 6 --arm-rank 8 --back-rank 12 --observability full)
python -m benchmarks.lh2_2des.run "${base[@]}" --mode linear --t1 1200 \
  --checkpoint "$dir/checkpoints/linear-$draw" --out "$dir/linear-$draw.npz"

global=(--t1 600 --t3 600 --sample-stride 2 --t2-list 0:6600:4
        --guide-wait 0,20,100,200,500,1000,2000,4000,6000,6600 --t1-batch-size 1)
# Measure one early tile. Repeat at a late wait and at successively larger widths.
python -m benchmarks.lh2_2des.run "${base[@]}" "${global[@]}" --polarization MA \
  --t1-save 0 --t2-save 0:12:4 --t3-save 0 --out "$dir/preflight-$draw.npz"

# Supply the two widths (in saved nodes) that met the memory and time budget.
pump_nodes=${LH2_PUMP_NODES:?Set measured pump tile width}
detect_nodes=${LH2_DETECT_NODES:?Set measured detection tile width}
for ((a=0; a<=600; a+=4*pump_nodes)); do
  for ((c=0; c<=600; c+=4*detect_nodes)); do
    ea=$((a+4*(pump_nodes-1))); ((ea>600)) && ea=600
    ec=$((c+4*(detect_nodes-1))); ((ec>600)) && ec=600
    stem="$dir/map-$draw-$a-$c"
    [[ -s "$stem-MA.npz" && -s "$stem-AP.npz" && -s "$stem-CP.npz" ]] && continue
    python -m benchmarks.lh2_2des.run "${base[@]}" "${global[@]}" --polarization MA AP CP \
      --t1-save "$a:$ea:4" --t3-save "$c:$ec:4" \
      --checkpoint "$dir/checkpoints/$draw-$a-$c" --checkpoint-stride 32 --out "$stem.npz"
  done
done
```

Each loop body can be a separate scheduled task. Repeat with independent draw IDs, then run the scorer once per temperature. To sample orientations jointly with disorder, add the same independent `--orientation-seed` to every response tile. Each consecutive block of six global draw IDs receives a random permutation of the six frames. Each draw has a uniform orientation marginal, including draws in a partial block. Average the signed signals before computing maps, anisotropy or kinetics. Use complete six-direction single-draw controls to measure the extra sampling variance. The portable HPC2 pilot accepts runner arguments directly and uses the checkout from which it is submitted.

```bash
python -m benchmarks.lh2_2des.compare_exp --linear "$dir/linear-*.npz" --response "$dir/map-*.npz" \
  --raw /path/to/LH2_raw_data.zip --out "$dir/scores.npz"
```

The scorer locates the linear B800 peak within the interval defined by the bare B850/B800 bright bands. It integrates over the local experimental pixel width. `--linear-fwhm` adds a specified Gaussian instrumental FWHM if characterized. It evaluates the absolute and independently calibrated origins. For ordered fields the Fourier frequency $\Omega$ conjugate to waiting time shifts the two middle pulse frequencies to $\nu_1+\Omega,\nu_3-\Omega$ for rephasing and $\nu_1-\Omega,\nu_3-\Omega$ for nonrephasing. This retains population evolution during the pulses. The detection field enters as the conjugated local oscillator. The default transfer uses flat phase and a Gaussian acquisition line spread with FWHM 33/55 cm⁻¹ applied once. Compare both pulse continuations. Increase the coherence windows, waiting padding and frequency resolution when scores change. The report gives the largest omitted fraction of the discrete waiting kernel's L1 mass at the monitored features and final scored delay.

A separate causal calculation drives the clean $\alpha,\beta$ electronic dimer with the same fields and evaluates all six chronological permutations at external delays (0, 20, 0) and (40, 20, 20) fs. Its score separates exchanging the first two pumps from orderings where the probe arrives before either pump has completed the nominal sequence. It reports all complex contributions and the fractional difference from the full dimer field. This quantifies overlap for this dimer and polarization. Full-ring overlap corrections require additional field orderings. The prediction uses the six ordered material pathways.

The score NPZ includes signed native maps, per-delay errors, diagonal and ESA samples, fixed-window kinetics and the AP/CP denominator masks. The map SEM uses independent disorder draws and the common 20 fs MA normalization. With stratified orientations, the independent sampling units are blocks of six global draw IDs. The scorer retains each observed draw with equal weight, including partial blocks. Paired delete-group estimates for cross-peak areas, fitted lifetimes and anisotropy recompute the normalization or ratio after ensemble averaging. Uncertainty estimates require two or more independent groups. All uncertainties condition on the registered 1D origin. The anisotropy mask requires a denominator exceeding three times the pre-overlap RMS at delays at or below −100 fs. Both cold gain hypotheses act on the measured CP intensities. Ensemble predictions use a common field scale. A full kinetics fit requires all measured delays from 100 through 6000 fs. Each requested time in a subset must exist in at least one of the chosen experimental series. The finite-field Fourier readout evaluates fractional material-grid delays directly.

The score also stores the independent native linear absorption over the measured portion of 11000–13000 cm⁻¹. The predicted linear trace includes each detector pixel's local width. B850 and B800 peaks use different electronic search bands. Their separation tests the band gap after a common origin shift. The warm measured linear peaks are 11655.01 and 12468.83 cm⁻¹.

A score with only third-order inputs supports the absolute origin and a fixed origin derived from independent linear data for the same draw IDs, disorder shifts and rotating frame. The output identifies the availability of a matching linear prediction. For a paired numerical comparison, score both runs with `--separate-esa` to retain the signed R3 and R6 contribution in each channel. Select `--origins absolute` for an unshifted comparison. For a registered comparison, first score the reference with `--origins calibrated`, then score the trial with `--origins fixed --origin-from REFERENCE.npz`. Both calculations must use identical disorder shifts, orientations, frequency resolution, and pulse continuation. Each calculation can have its own time step, coherence windows, ranks, and bath resolution.

```bash
python -m benchmarks.lh2_2des.convergence --reference reference-scores.npz \
  --trial trial-scores.npz --origin registered --pulse taper --out paired-error.json
```

The comparison uses the common native pump, probe, and waiting coordinates, including separate 199 and 200 fs acquisitions. The reference MA maximum at 20 fs sets the amplitude scale for both calculations. It reports signed-map relative L² error for each channel at each delay, separate ESA, lower cross-peak errors up to 500 fs and over the full supplied range, and the change in anisotropy at valid AP/CP denominators. The numerical gates are 2% relative spatial L² per channel and delay for the total and the separate signed ESA, 3% relative L² for the MA lower cross-peak trace, and 0.02 absolute anisotropy change. At a reference spatial RMS at or below 10⁻¹² of MA20, the comparison reports the absolute RMS error and applies a 10⁻¹² MA20 tolerance. A comparison with no valid anisotropy denominators is inconclusive. The kinetic lifetime gate is a 3% relative change in τ and requires the complete 100–6000 fs MA acquisition. At 293 K that series has 54 measured delays.

To measure the effect of the readout window at a fixed guide, use `compare_exp --coherence-window FS` to select equal pump and probe prefixes, or `--material-wait-end FS` to shorten the waiting-time record used by the pulse convolution. The endpoints must be saved samples. The scorer checks complete source-tile coverage first, then reads the requested prefix. Each windowed score retains the full material grid, source tile axes, revision, source solver settings, trained-guide metadata, and the analyzed grid. Use identical acquisition delays for waiting-tail comparisons.

## Local inputs and primary literature

The numerical package contains 13 CSVs. Eleven supply both Hamiltonians, the site table, both source bath tables, two absorption files, the pulse spectrum, both kinetic traces and the legacy 50-mode list. The other two contain the frozen legacy continuum and the conditioned Brownian–Padé coefficients at both temperatures and both mode budgets. [Compact coefficients](data/bath_brownian_pade.csv) The data directory also contains the archive's original file guide. The raw 2DES maps come from the versioned Zenodo dataset. The local copy used in the audit is in the sibling legacy checkout. [File guide](data/README.txt) · [Source ZIP](https://doi.org/10.5281/zenodo.17670923) · [Local raw ZIP](../../../tnbt/benchmarks/external_data/LH2_raw_data.zip)

The table below links to the rendered records in the sibling FMO knowledge base. Its cite keys identify entries in the shared bibliography. The supporting-information tables, workbook and spectral-density ZIP are versioned components of the Cupellini paper and are linked separately above. [KB index](../../../FMO/.knowledge/INDEX.md) · [Bibliography](../../../FMO/.knowledge/references.bib)

The original supporting files are also available locally. In a fresh checkout the DOI links above remain the source of record.

- **Cupellini–Lipparini–Cao model.** [Supporting tables (PDF)](../../../FMO/.knowledge/.raw/doi/10.1021-acs.jpcb.0c05180.s001.pdf) · [Original Hamiltonian workbook](../../../FMO/.knowledge/.raw/doi/10.1021-acs.jpcb.0c05180.s002.xlsx) · [Original spectral densities](../../../FMO/.knowledge/.raw/doi/10.1021-acs.jpcb.0c05180.s003.zip)
- **Keil experiment.** [Methods, kinetics and anisotropy figures (PDF)](../../../FMO/.knowledge/.raw/doi/10.1021-acs.jpclett.5c03917.s001.pdf)
- **Competing structured baths.** [Segatta supporting tables (PDF)](../../../FMO/.knowledge/.raw/doi/10.1021-jacs.7b02130.s001.pdf) · [Kundu–Makri supporting methods (PDF)](../../../FMO/.knowledge/.raw/doi/10.1126-sciadv.add0023.supplement.pdf)

### Primary microscopic model and bath

| Use | Cite key | DOI | Local KB record |
|---|---|---|---|
| Full cumulant absorption and CD, Hamiltonian and bath deposit | `cupellini_2020_absorption` | [10.1021/acs.jpcb.0c05180](https://doi.org/10.1021/acs.jpcb.0c05180) | [JATS](../../../FMO/.knowledge/10-1021-acs-jpcb-0c05180.md) |
| Structural and thermal dependence of LH2 excitons | `cupellini_2016_ab` | [10.1021/acs.jpcb.6b06585](https://doi.org/10.1021/acs.jpcb.6b06585) | [PDF](../../../FMO/.knowledge/10-1021-acs-jpcb-6b06585.md) |
| Structured vibronic model and Qᵧ double excitations | `segatta_2017_quantum` | [10.1021/jacs.7b02130](https://doi.org/10.1021/jacs.7b02130) | [PDF](../../../FMO/.knowledge/10-1021-jacs-7b02130.md) |
| Isolated BChl-a vibrational spectroscopy | `rtsep_2011_demonstration` | [10.1063/1.3518685](https://doi.org/10.1063/1.3518685) | [abstract](../../../FMO/.knowledge/10-1063-1-3518685.md) |
| Charge-transfer mixing and B850 broadening | `cupellini_2018_coupling` | [10.1021/acs.jpclett.8b03233](https://doi.org/10.1021/acs.jpclett.8b03233) | [PDF](../../../FMO/.knowledge/10-1021-acs-jpclett-8b03233.md) |
| Site and electronic-coupling spectral densities | `feighan_2023_efficient` | [10.1063/5.0132417](https://doi.org/10.1063/5.0132417) | [PDF](../../../FMO/.knowledge/10-1063-5-0132417.md) |

### Experiment, structure and optics

| Use | Cite key | DOI | Local KB record |
|---|---|---|---|
| Temperature-resolved polarized 2DES and anisotropy | `keil_2026_ultrafast` | [10.1021/acs.jpclett.5c03917](https://doi.org/10.1021/acs.jpclett.5c03917) | [JATS](../../../FMO/.knowledge/10-1021-acs-jpclett-5c03917.md) |
| 1NKZ structure at 2.0 Å and 100 K | `papiz_2003_structure` | [10.1016/s0022-2836(03)00024-x](https://doi.org/10.1016/s0022-2836(03)00024-x) | [abstract](../../../FMO/.knowledge/10-1016-s0022-2836-03-00024-x.md) |
| Independent cryogenic intraband and trapping experiment | `thyrhaug_2021_intraband` | [10.1063/5.0033802](https://doi.org/10.1063/5.0033802) | [abstract](../../../FMO/.knowledge/10-1063-5-0033802.md) |
| Two-species comparison at 80 K | `keil_2024_light` | [10.1007/s11120-024-01107-4](https://doi.org/10.1007/s11120-024-01107-4) | [JATS](../../../FMO/.knowledge/10-1007-s11120-024-01107-4.md) |
| Single-complex B800 disorder and heterogeneity | `oijen_2000_spectroscopy` | [10.1016/s0006-3495(00)76709-9](https://doi.org/10.1016/s0006-3495(00)76709-9) | [PDF](../../../FMO/.knowledge/10-1016-s0006-3495-00-76709-9.md) |
| Temperature-dependent LH2 absorption and hole burning | `wu_1997_comparison` | [10.1021/jp9715134](https://doi.org/10.1021/jp9715134) | [metadata](../../../FMO/.knowledge/10-1021-jp9715134.md) |
| Finite-pulse response | `do_2017_simplified` | [10.1063/1.4985888](https://doi.org/10.1063/1.4985888) | [PDF](../../../FMO/.knowledge/10-1063-1-4985888.md) |
| Fourth-rank rotational averages | `andrews_1977_three` | [10.1063/1.434725](https://doi.org/10.1063/1.434725) | [PDF](../../../FMO/.knowledge/10-1063-1-434725.md) |

### Independent quantum-dynamics checks

| Use | Cite key | DOI | Local KB record |
|---|---|---|---|
| Detergent and membrane HEOM transfer, local preprint | `kulkarni_2024_theoretical` | [10.1016/j.bpj.2025.01.011](https://doi.org/10.1016/j.bpj.2025.01.011) | [PDF](../../../FMO/.knowledge/2407.12591_theoretical-study-of-the-influence-of-the-photosynthetic-mem.md) |
| Correction to the generalized Förster results | `kulkarni_2025_theory` | [10.1016/j.bpj.2025.10.032](https://doi.org/10.1016/j.bpj.2025.10.032) | [JATS](../../../FMO/.knowledge/10-1016-j-bpj-2025-10-032.md) |
| 24-site path-integral transfer | `kundu_2022_b` | [10.1063/5.0093828](https://doi.org/10.1063/5.0093828) | [abstract](../../../FMO/.knowledge/10-1063-5-0093828.md) |
| 24-site structured bath and population dynamics | `kundu_2022_tight` | [10.1126/sciadv.add0023](https://doi.org/10.1126/sciadv.add0023) | [abstract](../../../FMO/.knowledge/10-1126-sciadv-add0023.md) |
| Nuclear quantum effects and the 24-site population comparison | `runeson_2025_nuclear` | [10.1126/sciadv.adw4798](https://doi.org/10.1126/sciadv.adw4798) | [PDF](../../../FMO/.knowledge/2501.02212_nuclear-quantum-effects-slow-down-the-energy-transfer-in-bio.md) |
| Dimer HEOM with all six optical pathways | `chen_2010_two` | [10.1063/1.3293039](https://doi.org/10.1063/1.3293039) | [PDF](../../../FMO/.knowledge/10-1063-1-3293039.md) |
| HEOM dimer/FMO optical controls | `lieberherr_2025_two` | [10.1063/5.0299204](https://doi.org/10.1063/5.0299204) | [PDF](../../../FMO/.knowledge/2508.19377_two-dimensional-electronic-spectra-from-trajectory-based-dyn.md) |
| 16-site B850 tensor-network path integral | `bose_2022_tensor` | [10.1021/acs.jctc.2c00163](https://doi.org/10.1021/acs.jctc.2c00163) | [PDF](../../../FMO/.knowledge/2202.05350_tensor-network-path-integral-study-of-dynamics-in-b850-lh2-r.md) |
| Multilayer MCTDH on LH2 subunits | `shibl_2017_multilayer` | [10.1088/1361-6455/aa8374](https://doi.org/10.1088/1361-6455/aa8374) | [metadata](../../../FMO/.knowledge/10-1088-1361-6455-aa8374.md) |
| B850 diffusion with adaptive HOPS | `varvelo_2023_formally` | [10.1021/acs.jpclett.3c00086](https://doi.org/10.1021/acs.jpclett.3c00086) | [JATS](../../../FMO/.knowledge/10-1021-acs-jpclett-3c00086.md) |
| B850 transport and depolarization | `novoderezhkin_2023_excitation` | [10.1039/d3cp00671a](https://doi.org/10.1039/d3cp00671a) | [abstract](../../../FMO/.knowledge/10-1039-d3cp00671a.md) |
| 24-site B800–B850 HEOM and perturbative kinetics | `novoderezhkin_2026_excitation` | [10.1007/s11120-026-01213-5](https://doi.org/10.1007/s11120-026-01213-5) | [abstract](../../../FMO/.knowledge/10-1007-s11120-026-01213-5.md) |
| Hybrid hierarchical B850 transfer, pre-existing KB record | `novoderezhkin_2025_energy` | [10.1007/s11120-025-01184-z](https://doi.org/10.1007/s11120-025-01184-z) | [metadata](../../../FMO/.knowledge/10-1007-s11120-025-01184-z.md) |

### Alternative 2DES models and legacy input provenance

| Use | Cite key | DOI | Local KB record |
|---|---|---|---|
| Quantum-vibronic photon echoes of a B850-like ring | `huynh_2013_polaron` | [10.1063/1.4820135](https://doi.org/10.1063/1.4820135) | [PDF](../../../FMO/.knowledge/10-1063-1-4820135.md) |
| Disordered molecular rings and quantum-vibronic echoes | `somoza_2017_dynamics` | [10.1039/c7cp03171h](https://doi.org/10.1039/c7cp03171h) | [PDF](../../../FMO/.knowledge/10-1039-c7cp03171h.md) |
| Temperature-dependent disorder in double-ring 2DES | `rancova_2014_static` | [10.1021/jp5043156](https://doi.org/10.1021/jp5043156) | [abstract](../../../FMO/.knowledge/10-1021-jp5043156.md) |
| Atomistic two-dimensional spectra of 24-site LH2 | `vegte_2015_atomistic` | [10.1021/jp509247p](https://doi.org/10.1021/jp509247p) | [PDF](../../../FMO/.knowledge/10-1021-jp509247p.md) |
| Fluorescence-detected and coherent two-dimensional spectra | `kunsel_2018_simulating` | [10.1021/acs.jpcb.8b10176](https://doi.org/10.1021/acs.jpcb.8b10176) | [JATS](../../../FMO/.knowledge/10-1021-acs-jpcb-8b10176.md) |
| Polarization-resolved stochastic LH2 2DES | `sardjan_2020_observation` | [10.1021/acs.jpcb.0c08126](https://doi.org/10.1021/acs.jpcb.0c08126) | [JATS](../../../FMO/.knowledge/10-1021-acs-jpcb-0c08126.md) |
| Coarse-grained energy-transfer 2DES | `zhong_2024_coarse` | [10.1021/acs.jctc.4c00413](https://doi.org/10.1021/acs.jctc.4c00413) | [JATS](../../../FMO/.knowledge/10-1021-acs-jctc-4c00413.md) |
| B850 HEOM and nearest-neighbor couplings | `strumpfer_2009_light` | [10.1063/1.3271348](https://doi.org/10.1063/1.3271348) | [abstract](../../../FMO/.knowledge/10-1063-1-3271348.md) |
| B850 site and coupling parameters | `yeh_2012_population` | [10.1063/1.4747622](https://doi.org/10.1063/1.4747622) | [PDF](../../../FMO/.knowledge/10-1063-1-4747622.md) |
| Single-ring transition energies and disorder convention | `novoderezhkin_2006_dynamics` | [10.1529/biophysj.105.072652](https://doi.org/10.1529/biophysj.105.072652) | [PDF](../../../FMO/.knowledge/10-1529-biophysj-105-072652.md) |
| Structure-based optical site energies | `sauer_1996_structure` | [10.1111/j.1751-1097.1996.tb03106.x](https://doi.org/10.1111/j.1751-1097.1996.tb03106.x) | [abstract](../../../FMO/.knowledge/10-1111-j-1751-1097-1996-tb03106-x.md) |
| Ab initio BChl-pair couplings | `scholes_1999_ab` | [10.1021/jp9839753](https://doi.org/10.1021/jp9839753) | [metadata](../../../FMO/.knowledge/10-1021-jp9839753.md) |
