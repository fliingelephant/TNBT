LH2 microscopic parameters and experimental comparison traces
Rhodopseudomonas acidophila • version dated 28 November 2026

Model selection
Use the Cupellini–Lipparini–Cao 300 K MD electronic matrix, revised 300 K bath, and site-energy disorder as the parameter prior at 293 K. Use their 77 K crystal matrix, bath and disorder at 80 K. Evaluate thermal factors at the experimental temperature. The 300→293 and 77→80 substitutions and the hard-core two-exciton extension are modeling decisions. This archive contains inputs and measured traces. The accompanying report describes their scope.

The primary paper and three supplements are
https://doi.org/10.1021/acs.jpcb.0c05180
https://doi.org/10.1021/acs.jpcb.0c05180.s001  tables
https://doi.org/10.1021/acs.jpcb.0c05180.s002  electronic workbook
https://doi.org/10.1021/acs.jpcb.0c05180.s003  numerical spectral densities

Electronic Hamiltonians
H_vertical_293K.csv is the unshifted, complete "Hamiltonian 300K" worksheet. H_vertical_80K.csv is the unshifted, complete "Hamiltonian 77K" worksheet. The first column and first row give zero-based site identifiers. Matrix entries are in cm^-1. The source defines its site energies as vertical. Use the diagonal directly in an unshifted linear site-oscillator Hamiltonian. Both matrices are symmetric. A rotating frame is a separate numerical choice.

sites.csv contains the authors' "Centers" and "Dipoles" columns in their original order and gauge, followed by the proposed site-disorder standard deviations. Sites 3u, 3u+1 and 3u+2 are B850 alpha, B800 and B850 beta, with u from 0 to 8. Use the transition dipole vectors together. The workbook labels the dipole component columns X, Y, Z and gives no unit in the sheet. Their relative vectors suffice for the normalized signal. Coordinates are in angstroms. H_vertical_293K[0,2] = 339.2 and H_vertical_293K[2,3] = 317.5 cm^-1. The native class-resolved dipole norms average about 8.656 for alpha, 8.618 for beta and 9.316 for B800.

Model the 27 pigments as two-level systems. In the double manifold use all unordered pairs i<j. Add both site energies, including each site's frozen disorder, to the pair diagonal. A hop to an unoccupied site takes the single-exciton coupling. The default additional pair energy is zero. The one-to-two raising operation on an empty site uses that same site's optical vector. Sum bath couplings over occupied sites. Initialize the electronic ground state with the thermal ground-surface bath. Propagate the same bath through all three optical intervals. Compute the rephasing and nonrephasing third-order GSB, SE and ESA signals.

Numerical baths
bath_q_293K.csv combines the original SDS_B850a.140.dat, SDS_B850b.140.dat and SDS_B800.040.dat. bath_q_80K.csv combines the corresponding three .080.dat files. The files retain all 6000 original ordinate values per class on the 0 to 2999.5 cm^-1 grid with step 0.5 cm^-1. Each column is a TOTAL spectral density. The headings specify class order. Use q = J/pi in the convention lambda = integral [q(nu)/nu] dnu. The real part of the energy-gap correlation is integral q*coth[nu/(2*bT)]*cos(k*nu*t) dnu. Its imaginary part is minus integral q*sin(k*nu*t) dnu. Here bT=0.695035*T in cm^-1 and k=1.88365157e-4 for wavenumber in cm^-1 and time in fs.

For the finite-table reference, interpolate q linearly within the grid and use zero above it. At zero use the first-segment slope for q/nu. Exact integration of the interpolant gives lambda 280.359, 301.876, 178.573 cm^-1 at 293 K, and 221.711, 243.228, 217.672 cm^-1 at 80 K (alpha, beta, B800). The difference between the files at the two temperatures gives continuum width 106.17675 cm^-1, equivalent to 50 fs. Nominal continuum/discrete totals and the optional tail extension are documented in the report. The complex bath fit, if used, is a numerical representation. Publish its temperature, detailed-balance accuracy and effect on the observables. Static local Gaussian disorder is independent across molecules and constant throughout one realization.

bath_brownian_pade.csv contains the benchmark's conditioned fits to the two source q tables. These are derived numerical coefficients. They are independent of the optical experiments and disorder draws. Each row specifies an underdamped Brownian term (lambda, omega0, gamma) in cm^-1 using the convention J=2 lambda omega0^2 gamma nu / ((omega0^2-nu^2)^2+gamma^2 nu^2). For each temperature, mode budget and pigment, pass the ordered rows to RationalBath.brownian_pade with the listed Padé order. The resulting exponents are in fs^-1 and residues in fs^-2. The mode budget includes the shared thermal poles, 12 at 293 K or 24 at 80 K. The solver merges identical oscillator poles. It stores 88/96/96 modes for the nominal warm 96-mode alpha/beta/B800 arms, 71/72/72 for warm 72, 96/96/96 for cold 96, and 72/64/72 for cold 72.

The fit used positive mixtures with sqrt(omega0^2-(gamma/2)^2)/(gamma/2) >= 0.65, nonnegative spectral least squares, width and center refinement, and short-coherence lineshape constraints between 6 and 600 fs. A final constrained strength correction matched the finite-table equal-time covariance, reorganization energy, and zero-frequency slope. The coefficient precision round-trips binary64. SHA256 of this file is bc78a42abf5d31a6643d152e35e15aa5958119d102b0419aadedfbb84770225e. The source bath_q_293K.csv and bath_q_80K.csv digests are 2453d3f914398f3854dbffb0e214aa66b395ec5d8966eb163c1ac7d463d774bb and d1b166bb3195f7ee9df2b35febe9af02b347f6d7bd9f2c201c61deef4f4c7ce1. The largest 96-mode complex correlation errors through 7.8 ps are 0.385% warm and 0.663% cold relative to C(0). Finite Padé order controls thermal accuracy on this frequency band. Optical convergence has to be measured with the same bath and solver settings as the requested observable.

Experimental data and axes
Keil, Malý, Cogdell, Hauer, Zigmantas and Thyrhaug.
https://doi.org/10.1021/acs.jpclett.5c03917
https://doi.org/10.1021/acs.jpclett.5c03917.s001
https://doi.org/10.5281/zenodo.17670923
Use the full original Zenodo v1 archive for maps. Select 2DES / temperature / polarization / "2D_Total_Real_<waiting time> fs.txt". Multiply the top-row pump axis and the first-column probe axis by 1000. Interior rows are detection and columns excitation. Work with the signed data. Each temperature has one normalization maximum from its positive 20 fs MA map. The paper's Fig. 1 displays 20, 500 and 4000 fs.

keil_absorption_293K_spectrometer.csv retains the independent 293 K spectrometer absorbance (already normalized to B850). keil_absorption_local_oscillator.csv retains all five local-oscillator-derived traces. Wavenumbers in these two CSVs are converted to cm^-1. For the warm calibration, use the independent B800 linear maximum of 12468.83 cm^-1. The cold LO B800 maximum is 12458.63 cm^-1. Fit a single origin from the linear model at the same disorder and resolution, then freeze it on both optical axes. Show the unshifted prediction and B850-B800 gap. The two parameter sets have distinct ab initio origins.

keil_pulse_in_band.csv retains the NOPA wavelength, physical wavenumber and normalized spectrometer counts. The supplied data end within a broad spectrum. Counts are not a complex field. The report defines an approximate transform-limited completion and a sensitivity test. No spectral phase or full tails were supplied.

keil_ma_crosspeak.csv contains the signed lower cross-peak for all 219 archived MA delays at 293 K and 80 K. Use the native grid inside the stated closed rectangle. The pump/detection windows in cm^-1 are 12369..12569 / 11495..11695 at 293 K and 12359..12559 / 11348..11548 at 80 K. The bounds are an independent reduction. The CSV records the first and last native nodes retained. Apply trapezoidal integration along both axes. The area units are detector signal times cm^-2. Divide by the 20 fs positive MA maximum and by the area spanned by the native nodes to give a dimensionless mean. The reference maxima are 0.00025303 at 293 K and 0.00011744 at 80 K. Fitting A_inf + B exp(-t/tau) with equal weights from 100 to 6000 fs gives 0.838 and 1.018 ps. Negative delays are retained for assessing the baseline. Distinct 199 and 200 fs acquisitions remain in the table.

keil_b850_anisotropy.csv contains 648 rows, with four frequency pairs at each common AP/CP delay. Columns give the raw signed AP and CP, their denominator, and (AP-g*CP)/(AP+2*g*CP). The first reduction uses g=1. A second column gives the sensitivity g=(0.5/0.6)^2 at 80 K based on energy labels and equal scaling of the four optical fields. This gain has no independent detector calibration. The 80 K CP header repeats AP settings despite the CP directory label. Exclude points where denominator uncertainty dominates. Use the published Fig. S6 as a comparator. Keep AP and CP on a shared relative scale.

Legacy diagnostic table
1NKZ_BChl.pdb retains the biological assembly transforms and BCL Mg, NB and ND atom records from PDB 1NKZ. These are the inputs used by the legacy geometry builder. Structure source: https://doi.org/10.2210/pdb1NKZ/pdb
legacy_50_modes.csv is only the original isolated-BChl-a frequency/HR list used in the legacy model. It is a separate hypothesis from the Cupellini bath tables. Data come from code/input/LH2-specden.dat supplied with Runeson's 24-site implementation. Its second column was divided by 1000 as in the authors' program. Sum S = 0.303. Sum S*nu = 217.6609 cm^-1.
https://doi.org/10.1063/1.3518685
https://doi.org/10.1063/5.0093828
https://doi.org/10.5281/zenodo.14803624
