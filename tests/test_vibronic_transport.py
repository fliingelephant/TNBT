"""Independent finite-Fock references for single-carrier equilibrium transport."""
import numpy as np
import pytest
from scipy.constants import Boltzmann, elementary_charge
from scipy.special import logsumexp

from benchmarks.rubrene.equilibrium import HARTREE_MEV, li_case, transport_observables
from benchmarks.rubrene.exact import lehmann
from tnbt import transport
from tnbt.transport import VibronicChain, equilibrium_current


def test_cut_retries_the_same_panel_after_gesdd_nonconvergence(monkeypatch):
    rng = np.random.default_rng(73)
    matrix = rng.normal(size=(6, 19)) + 1j * rng.normal(size=(6, 19))
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    original_svd = transport.svd
    calls = []

    def fail_divide_and_conquer(panel, **options):
        calls.append((panel, options['lapack_driver']))
        if options['lapack_driver'] == 'gesdd':
            raise np.linalg.LinAlgError('SVD did not converge')
        return original_svd(panel, **options)

    monkeypatch.setattr(transport, 'svd', fail_divide_and_conquer)
    audit = [0, 0., 0]
    left, right = transport._cut(matrix, 3, audit=audit)
    assert [driver for _, driver in calls] == ['gesdd', 'gesvd']
    assert calls[0][0] is calls[1][0]
    assert left.dtype == right.dtype == np.complex128
    np.testing.assert_allclose(left @ right, (u[:, :3] * s[:3]) @ vh[:3], atol=2e-13, rtol=0.)
    np.testing.assert_allclose(right @ right.conj().T, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(audit, [1, np.sum(s[3:]**2) / np.sum(s**2), 0], atol=1e-14)
    with pytest.raises(ValueError, match='infs or NaNs'):
        transport._cut(np.full((4, 4), np.nan), 2)


@pytest.mark.parametrize(
    "sites,hopping,local,bond",
    [
        # Renormalizer v0.0.1 independent Peierls test: four sites × 2⁴ occupations.
        (4, -120., (), ((6.19920992166, 4 * 6.19920992166, 2),)),
        (3, -55., ((32., 29., 2),), ((10., 23., 2),)),
    ],
    ids=["author-peierls-ring", "mixed-ring"],
)
def test_current_matches_thermal_spectral_sum(sites, hopping, local, bond):
    times = np.array([0., 2., 4.])
    log_z, reference, audit = lehmann(sites, hopping, local, bond, 300., times)
    assert audit["spectral_KMS_L1_over_downward_weight"] < 1e-11
    assert audit["C0_trace_vs_Lehmann_relative"] < 1e-12
    assert audit["Gibbs_commutator_Frobenius_over_Hnorm_rhonorm"] < 1e-12
    model = VibronicChain(sites, hopping, local, bond, periodic=True)
    result = equilibrium_current(model, 300., times, step_fs=.25, thermal_steps=64,
                                 arm_rank=32, back_rank=144, observability="none", components=True)
    np.testing.assert_array_equal(result["times_fs"], times)
    assert np.asarray(result["correlation_mev2"]).dtype == np.complex128
    np.testing.assert_allclose(result["log_z"], log_z, rtol=0, atol=2.5e-4)
    np.testing.assert_allclose(result["diagnostics"]["thermal_energy_mev"], audit["Gibbs_energy_trace_meV"],
                               rtol=2e-4, atol=1e-4)
    for label, energy in audit["Gibbs_energy_parts_meV"].items():
        np.testing.assert_allclose(result["diagnostics"]["thermal_energy_parts_mev"][label], energy,
                                   rtol=4e-4, atol=3e-4)
    exact = sum(reference.values())
    measured = result["components_mev2"]
    assert set(measured) == set(reference)
    # All errors share the full-current scale. This remains finite at component zero crossings.
    scale = exact[0].real
    assert scale > 0 and exact[-1].imag < -.01 * scale
    for label, trace in reference.items():
        np.testing.assert_allclose(measured[label], trace, rtol=0, atol=1e-4 * scale)
    np.testing.assert_allclose(result["correlation_mev2"], exact, rtol=0, atol=2e-4 * scale)
    np.testing.assert_allclose(sum(measured.values()), result["correlation_mev2"], rtol=1e-8, atol=1e-8 * scale)


def test_free_band_and_restart(tmp_path):
    sites, hopping, temperature = 3, 18., 290.
    k = 2 * np.pi * np.arange(sites) / sites
    energies = 2 * hopping * np.cos(k)
    beta = elementary_charge * 1e-3 / (Boltzmann * temperature)
    log_z = logsumexp(-beta * energies)
    expected = np.sum(np.exp(-beta * energies - log_z) * (2 * hopping * np.sin(k))**2)
    model = VibronicChain(sites, hopping, (), (), periodic=True)
    times = np.array([0., .5, 1.])
    parameters = dict(step_fs=.25, thermal_steps=32, arm_rank=4, back_rank=32, observability="none")
    uninterrupted = equilibrium_current(model, temperature, times, **parameters)
    np.testing.assert_allclose(uninterrupted["correlation_mev2"], expected, rtol=2e-4, atol=1e-8)
    np.testing.assert_allclose(uninterrupted["log_z"], log_z, rtol=0, atol=2e-4)

    records = []
    def stop_after_first_step(time_fs, value):
        records.append((time_fs, value))
        if time_fs == .5:
            raise InterruptedError("test interruption")

    file = tmp_path / "transport-checkpoint.npz"
    with pytest.raises(InterruptedError, match="test interruption"):
        equilibrium_current(model, temperature, times, **parameters, checkpoint=file, checkpoint_every=1,
                            emit=stop_after_first_step)
    resumed = equilibrium_current(model, temperature, times, **parameters, checkpoint=file, checkpoint_every=1)
    assert records[-1][0] == .5
    np.testing.assert_allclose(resumed["correlation_mev2"], uninterrupted["correlation_mev2"], atol=1e-10)
    np.testing.assert_allclose(resumed["log_z"], uninterrupted["log_z"], atol=1e-12)


def test_symmetric_readout_matches_signed_spectral_weights():
    local, bond = (), ((12., 8., 2),)
    times = np.array([0., .5, 1., 1.5, 2.])
    _, reference, _ = lehmann(3, -14., local, bond, 300., times)
    computed = equilibrium_current(VibronicChain(3, -14., local, bond), 300., times,
                                   step_fs=.5, thermal_steps=32, arm_rank=8, back_rank=32,
                                   components=True, readout="symmetric")
    scale = sum(reference.values())[0].real
    for label, values in reference.items():
        np.testing.assert_allclose(computed["components_mev2"][label], values, atol=1e-4 * scale, rtol=0)
    np.testing.assert_allclose(computed["correlation_mev2"], sum(reference.values()), atol=2e-4 * scale, rtol=0)


@pytest.mark.parametrize("observability", ["trace_only", "full"])
def test_physical_trace_survives_binding_cuts(observability):
    model = VibronicChain(3, -14., (), ((12., 8., 2),))
    result = equilibrium_current(model, 300., [0., 1.], step_fs=1., thermal_steps=2,
                                 arm_rank=2, back_rank=3, observability=observability,
                                 guide_samples=2, guide_rank=2, dual_arm_rank=2, dual_back_rank=3)
    diagnostics = result["diagnostics"]
    cuts = diagnostics["real_cut_audit"]["total"]
    assert cuts["arm"][0] + cuts["backbone"][0] > 0
    assert diagnostics["normalized_hilbert_trace_drift"]["total"] < 1e-11


def test_li_native_grid_and_distinct_mode_tables():
    _, mixed, reference = li_case("li2021-mixed", 300., 21)
    assert mixed["hopping_meV"] == -90.
    assert [mode[0] for mode in mixed["local_modes_per_site"]] == [26., 124., 167., 198.]
    np.testing.assert_allclose(mixed["modes_per_bond"][0][:2], [6.19920992, 13.817486], rtol=1e-6)
    arrays, scores = transport_observables(reference["time_au"], reference["correlation_au"] * HARTREE_MEV**2,
                                          mixed, reference)
    np.testing.assert_allclose(arrays["running_mobility_cm2_Vs"][-1], 5.45578890, rtol=1e-7)
    assert scores["figure1_cm2_Vs"] == pytest.approx(5.851910467313)
    assert scores["matched_time_points"] == 41
    assert scores["max_imag_error_over_C0"] < 1e-14
    assert scores["rms_real_error_over_C0"] < 1e-14 and scores["rms_imag_error_over_C0"] < 1e-14
    assert scores["computed_C0_real_ratio_to_reference"] == pytest.approx(1.)

    _, holdout, ref30 = li_case("li2021-mixed", 300., 21, delta_v_mev=30)
    assert holdout["deltaV_meV"] == 30. and "time_au" not in ref30
    assert ref30["figure1_cm2_Vs"] == pytest.approx(10.28263181202)
    _, nine, ref9 = li_case("li2020-nine", 300., 21)
    _, four, ref4 = li_case("li2020-four", 300., 21)
    assert nine["hopping_meV"] == 83. and nine["spacing_angstrom"] == 7.19
    ep_mev = sum(g**2 / omega for omega, g, _ in nine["local_modes_per_site"])
    assert ep_mev == pytest.approx(73.249864, rel=5e-6)
    assert len(four["local_modes_per_site"]) == 4
    assert (ref9["tableS1_cm2_Vs"], ref4["tableS1_cm2_Vs"]) == (47., 40.)
    assert ref9["figure2_digitized_cm2_Vs"] == 46.1
