"""Reduce the Rubrene trajectories from Huang et al., Zenodo record 22928242.

Pass the original Rubrene.zip from https://doi.org/10.5281/zenodo.22928242.
Only the SPA members are read. The authors' complex64 simulation stores
float64 site populations. This reduction uses float64 throughout.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np


ROOT = "Rubrene/rubrene/"
BATCH_DIR = "data_L200_450fs_dim12-6-4-3-3-4-3-3-4"
TEMPERATURES = (200, 250, 300, 350, 400)
MOMENT_COLUMNS = (
    "temperature_K", "time_fs", "trajectory_count", "ensemble_mean_displacement_sites",
    "ensemble_second_moment_sites2", "ensemble_second_moment_sem_sites2", "ensemble_variance_sites2",
    "ensemble_variance_jackknife_se_sites2", "mean_trajectory_variance_sites2",
    "mean_trajectory_variance_sem_sites2", "between_trajectory_mean_variance_sites2",
    "ensemble_mean_displacement_sem_sites",
)
MOBILITY_COLUMNS = (
    "temperature_K", "trajectory_count", "published_mobility_cm2_Vs", "published_se_cm2_Vs",
    "trajectory_variance_mobility_cm2_Vs", "trajectory_variance_se_cm2_Vs",
    "second_moment_mobility_cm2_Vs", "second_moment_se_cm2_Vs", "ensemble_variance_mobility_cm2_Vs",
    "ensemble_variance_jackknife_se_cm2_Vs",
)


def import_archive(archive, output_dir):
    time = np.arange(451, dtype=np.float64)
    site = np.arange(200)
    displacement = (site - 99).astype(np.float64)
    count = 100
    populations = np.zeros((len(TEMPERATURES), len(time), len(site)), dtype=np.float64)
    population_sum_squared_deviations = np.zeros_like(populations)
    moments, mobilities, checks, source_digests = [], [], {}, {}
    with ZipFile(archive) as source:
        def read_member(name):
            raw = source.read(ROOT + name)  # ZipFile verifies the member CRC32.
            source_digests[name] = hashlib.sha256(raw).hexdigest()
            return raw

        for name in ("01.main.py", "02.postprocess.py", "SM_figure.py", "coupling_const.csv"):
            read_member(name)
        source_mobility = np.loadtxt(io.BytesIO(read_member("mobility_SPA.csv")), delimiter=",")
        np.testing.assert_array_equal(source_mobility[:, 0], TEMPERATURES)
        for it, temperature in enumerate(TEMPERATURES):
            first = np.empty((len(time), count))
            second = np.empty_like(first)
            max_raw_norm_error = 0.
            min_raw_population = np.inf
            max_initial_error = 0.
            for run in range(20):
                member = f"{BATCH_DIR}/T{temperature}_batch5_run{run}"
                info = json.loads(read_member(member + ".json"))
                expected = dict(run_id=run, temperature_K=temperature, center_site=99, chain_length=200,
                                batch_size=5, periodic=False, dtype="complex64", boson_dims=[12,6,4,3,3,4,3,3,4],
                                hopping_mev=83., dt_fs=.1, sample_period_fs=1., sample_time_fs=450.)
                if any(info[k] != v for k, v in expected.items()):
                    raise ValueError(f"Unexpected simulation parameters in {member}.json")
                with np.load(io.BytesIO(read_member(member + ".npz")), allow_pickle=False) as data:
                    np.testing.assert_array_equal(data["time_fs"], time)
                    p = data["site_populations"]
                if p.shape != (451, 5, 200) or p.dtype != np.float64 or not np.isfinite(p).all():
                    raise ValueError(f"Unexpected population data in {member}.npz")
                min_raw_population = min(min_raw_population, p.min())
                # Match both deposited plotting scripts at their input boundary.
                if np.any(p < -1e-10):
                    raise ValueError(f"Negative site population in {member}.npz")
                p[(p < 0) & (p > -1e-10)] = 0.
                norm = p.sum(axis=2, keepdims=True)
                if np.any(norm <= 0):
                    raise ValueError(f"Empty trajectory in {member}.npz")
                max_raw_norm_error = max(max_raw_norm_error, np.max(abs(norm - 1.)))
                p /= norm
                max_initial_error = max(max_initial_error, np.max(abs(p[0, :, 99] - 1.)))
                batch_mean = p.mean(axis=1)
                difference = batch_mean - populations[it]
                population_sum_squared_deviations[it] += np.sum((p - batch_mean[:, None, :])**2, axis=1)
                population_sum_squared_deviations[it] += (5 * run / (run + 1)) * difference**2
                populations[it] += difference / (run + 1)
                slots = slice(5 * run, 5 * (run + 1))
                first[:, slots] = p @ displacement
                second[:, slots] = p @ (displacement**2)

            m = first.mean(axis=1)
            q = second.mean(axis=1)
            centered = q - m**2
            within_trajectory = second - first**2
            within = within_trajectory.mean(axis=1)
            between = first.var(axis=1, ddof=0)
            # Leave out the same trajectory from all times of each replicate.
            leave_m = (count*m[:, None] - first) / (count - 1)
            leave_q = (count*q[:, None] - second) / (count - 1)
            leave_centered = leave_q - leave_m**2
            centered_se = np.sqrt(count - 1) * leave_centered.std(axis=1, ddof=0)
            np.testing.assert_allclose(populations[it].sum(axis=1), 1., rtol=0, atol=1e-13)
            np.testing.assert_allclose(populations[it] @ displacement, m, rtol=0, atol=1e-12)
            np.testing.assert_allclose(populations[it] @ (displacement**2), q, rtol=0, atol=1e-12)
            np.testing.assert_allclose(centered - within, between, rtol=0, atol=1e-12)
            if max_initial_error > 1e-12:
                raise ValueError(f"Initial state does not occupy site 99 at {temperature} K.")
            moments.extend(zip([temperature]*len(time), time, [count]*len(time), m, q,
                               second.std(axis=1, ddof=1)/np.sqrt(count), centered, centered_se, within,
                               within_trajectory.std(axis=1, ddof=1)/np.sqrt(count), between,
                               np.sqrt(between/(count - 1)), strict=True))

            # Match scalabath.constants at the authors' pinned commit, including its k_B.
            factor = (7.19e-8)**2 / (2 * 8.6173303e-5 * temperature * 1e-15)
            endpoints = factor / (time[350] - time[300])
            within_mu = endpoints * (within_trajectory[350] - within_trajectory[300])
            raw_mu = endpoints * (second[350] - second[300])
            center_mu = endpoints * (centered[350] - centered[300])
            leave_mu = endpoints * (leave_centered[350] - leave_centered[300])
            reported, reported_se = source_mobility[it, 1:]
            calculated_mu, calculated_se = within_mu.mean(), within_mu.std(ddof=1)/np.sqrt(count)
            np.testing.assert_allclose([calculated_mu, calculated_se], [reported, reported_se], rtol=1e-10, atol=1e-11)
            mobilities.append((temperature, count, reported, reported_se, calculated_mu, calculated_se,
                               raw_mu.mean(), raw_mu.std(ddof=1)/np.sqrt(count), center_mu,
                               np.sqrt(count-1) * leave_mu.std(ddof=0)))
            checks[str(temperature)] = dict(
                raw_min_population=float(min_raw_population), max_raw_trajectory_norm_error=float(max_raw_norm_error),
                max_normalized_population_sum_error=float(np.max(abs(populations[it].sum(axis=1)-1))),
                max_normalized_initial_site_error=float(max_initial_error),
                max_variance_identity_residual_sites2=float(np.max(abs(centered-within-between))),
            )

    provenance = {
        "source": "Huang, Lin and Xie (2026), Supplemental Fig. 2 and Table IV",
        "source_type": "reduced from native per-trajectory site probabilities",
        "archive_url": "https://zenodo.org/api/records/22928242/files/Rubrene.zip/content",
        "version_doi": "10.5281/zenodo.22928242", "release_date": "2026-09-24",
        "archive_name": "Rubrene.zip", "archive_size_bytes": 1129877093,
        "archive_md5_as_registered_by_zenodo": "f6f6debf657490c7822a019c94938ff0",
        "archive_member_prefix": ROOT, "sha256_of_uncompressed_source_members": dict(sorted(source_digests.items())),
        "trajectory_sampling": "20 batches of 5 trajectories per temperature on the native 0 through 450 fs grid",
        "precision": "Source evolution complex64. Deposited time and populations float64. Reduction float64.",
        "coordinate": "Site indices 0 through 199, displacement site_index minus 99, in sites.",
        "normalization": "At every time and trajectory, set negative populations strictly above -1e-10 to zero, then divide by the site sum.",
        "statistics": {
            "ensemble_second_moment_sites2": "Mean over trajectories of q_r = sum_i (i-99)^2 p_ir. This is the expression in SI Sec. V.",
            "ensemble_variance_sites2": "Mean(q_r) - Mean(m_r)^2, where m_r = sum_i (i-99) p_ir.",
            "mean_trajectory_variance_sites2": "Mean(q_r - m_r^2). The deposited SM_figure.py plots this expression in Supplemental Fig. 2.",
            "between_trajectory_mean_variance_sites2": "Population variance of m_r (divisor N), equal to ensemble_variance minus mean_trajectory_variance.",
            "population_sem": "Per-site, per-time sample SD of normalized trajectory populations divided by sqrt(N). This is a pointwise sampling SE.",
            "ensemble_mean_displacement_sem_sites": "Sample SD of trajectory mean displacement divided by sqrt(N).",
            "sem": "Pointwise SEM of trajectory observations uses sample SD divided by sqrt(N). The per-trajectory mobility SEM uses paired 350 fs minus 300 fs observations.",
            "jackknife_se": "sqrt(N-1) times the population SD of leave-one-trajectory-out estimates. Secants retain the same omitted trajectory at both times.",
            "scope": "Uncertainties describe sampling of these SPA R=1 trajectories.",
        },
        "mobility_conversion": {"spacing_angstrom": 7.19, "k_B_eV_per_K": 8.6173303e-5, "endpoints_fs": [300,350],
                                "constants_commit": "5f58af5fbf6658b5770f5a9d63a916c26299dc22"},
        "validation_by_temperature_K": checks,
        "reproduce": "python -m benchmarks.rubrene.import_huang_reference /path/to/Rubrene.zip",
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as working:
        staging = Path(working)
        for filename, header, rows in (("huang2026_spa_moments.csv", MOMENT_COLUMNS, moments),
                                       ("huang2026_spa_mobility_statistics.csv", MOBILITY_COLUMNS, mobilities)):
            with (staging / filename).open("w", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(header)
                writer.writerows(rows)
        np.savez_compressed(staging / "huang2026_spa_populations.npz", temperature_K=TEMPERATURES,
                            time_fs=time, site_index=site, mean_population=populations,
                            population_sem=np.sqrt(population_sum_squared_deviations / (count * (count-1))),
                            trajectory_count=np.full(len(TEMPERATURES), count, dtype=np.int64), initial_site=99)
        provenance_path = staging / "huang2026_spa_provenance.json"
        provenance_path.write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
        for file in sorted(staging.iterdir(), key=lambda path: path == provenance_path):
            file.replace(output_dir / file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("data"))
    args = parser.parse_args()
    import_archive(args.archive, args.output_dir)
