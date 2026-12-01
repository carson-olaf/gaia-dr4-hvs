"""Synthetic-injection recovery calibration harness for the Gaia DR4 HVS hunt."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Sequence

import astropy.units as u
from astropy.coordinates import SkyCoord
import numpy as np

from src.gaia_tap import sha256_file
from src.kinematics import (
    DEFAULT_MC_SEED,
    MAS_YR_TO_KMS_PER_KPC,
    SourceAstrometry,
    escape_velocity_kms,
    evaluate_source_kinematics,
    galactocentric_frame,
)


DEFAULT_DISTANCES_KPC: tuple[float, ...] = (2.0, 4.0, 6.0, 8.0, 10.0, 15.0)
DEFAULT_G_MAGS: tuple[float, ...] = (11.0, 13.0, 14.5, 16.0)
DEFAULT_V_GC_KMS: tuple[float, ...] = (550.0, 650.0, 800.0, 1000.0, 1400.0)


@dataclass(frozen=True)
class SelectionCuts:
    """Pre-registered selection thresholds shared between live search and completeness injection."""

    min_parallax_over_error: float = 5.0
    max_ruwe: float = 1.4
    max_ipd_gof_harmonic_amplitude: float = 0.10
    max_rv_error_kms: float = 15.0
    min_rv_nb_transits: int = 5
    min_rv_snr: float = 5.0
    max_rv_outlier_prob: float = 0.10
    rvs_faint_limit_g_mag: float = 15.5
    channel_a_min_helio_speed_kms: float = 400.0
    channel_b_min_vtan_kms: float = 650.0
    min_p_unbound: float = 0.80

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class CompletenessCell:
    """Measured synthetic-injection recovery fraction at one (distance, G, v_gc) grid point."""

    distance_kpc: float
    g_mag: float
    v_gc_true_kms: float
    n_injected: int
    n_recovered_channel_a: int
    n_recovered_channel_b: int
    n_recovered_union: int
    completeness_channel_a: float
    completeness_channel_b: float
    completeness_union: float
    sigma_parallax_mas: float
    sigma_pm_mas_yr: float
    sigma_rv_kms: float | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def dr4_parallax_error_mas(g_mag: float) -> float:
    """ESA Gaia DR4 (66-month) approximate sky-averaged parallax uncertainty in mas."""
    z_flux = 10.0 ** (0.4 * (max(g_mag, 13.0) - 15.0))
    return math.sqrt(0.014**2 + (0.022 * math.sqrt(z_flux)) ** 2)


def dr4_pm_error_mas_yr(g_mag: float) -> float:
    """ESA Gaia DR4 (66-month) approximate proper-motion uncertainty in mas/yr."""
    return 0.53 * dr4_parallax_error_mas(g_mag)


def dr4_rv_error_kms(g_mag: float, faint_limit_g_mag: float = 15.5) -> float | None:
    """ESA Gaia DR4 approximate RVS radial-velocity uncertainty in km/s (None fainter than limit)."""
    if g_mag > faint_limit_g_mag:
        return None
    return math.sqrt(0.30**2 + (0.90 * (10.0 ** (0.32 * max(g_mag - 11.0, 0.0)))) ** 2)


def passes_quality_cuts(
    parallax_mas: float,
    parallax_error_mas: float,
    ruwe: float,
    ipd_gof_harmonic_amplitude: float,
    cuts: SelectionCuts,
) -> bool:
    """Return True if astrometric quality cuts pass."""
    if parallax_mas <= 0.0 or parallax_error_mas <= 0.0:
        return False
    if (parallax_mas / parallax_error_mas) < cuts.min_parallax_over_error:
        return False
    if ruwe >= cuts.max_ruwe:
        return False
    if ipd_gof_harmonic_amplitude >= cuts.max_ipd_gof_harmonic_amplitude:
        return False
    return True


def _sample_isotropic_unit_vectors(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    cos_theta = rng.uniform(-1.0, 1.0, size=n_samples)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta**2))
    phi = rng.uniform(0.0, 2.0 * math.pi, size=n_samples)
    return np.column_stack(
        [
            sin_theta * np.cos(phi),
            sin_theta * np.sin(phi),
            cos_theta,
        ]
    )


def _inject_cell(
    distance_kpc: float,
    g_mag: float,
    v_gc_true_kms: float,
    sky_dirs: np.ndarray,
    noise_plx: np.ndarray,
    noise_pmra: np.ndarray,
    noise_pmdec: np.ndarray,
    noise_rv: np.ndarray,
    cuts: SelectionCuts,
    mc_draws_per_star: int,
    seed: int,
) -> CompletenessCell:
    n_injected = int(sky_dirs.shape[0])
    sig_plx = dr4_parallax_error_mas(g_mag)
    sig_pm = dr4_pm_error_mas_yr(g_mag)
    sig_rv = dr4_rv_error_kms(g_mag, faint_limit_g_mag=cuts.rvs_faint_limit_g_mag)

    gc_frame = galactocentric_frame()
    ra_rad = np.arctan2(sky_dirs[:, 1], sky_dirs[:, 0]) % (2.0 * math.pi)
    dec_rad = np.arcsin(np.clip(sky_dirs[:, 2], -1.0, 1.0))

    heliocentric_positions = SkyCoord(
        ra=np.degrees(ra_rad) * u.deg,
        dec=np.degrees(dec_rad) * u.deg,
        distance=np.full(n_injected, distance_kpc) * u.kpc,
        frame="icrs",
    ).transform_to(gc_frame)

    x_gc = heliocentric_positions.x.to_value(u.kpc)
    y_gc = heliocentric_positions.y.to_value(u.kpc)
    z_gc = heliocentric_positions.z.to_value(u.kpc)
    r_gc = np.sqrt(x_gc**2 + y_gc**2 + z_gc**2)

    radial_unit = np.column_stack([x_gc / r_gc, y_gc / r_gc, z_gc / r_gc])
    vx_true = radial_unit[:, 0] * v_gc_true_kms
    vy_true = radial_unit[:, 1] * v_gc_true_kms
    vz_true = radial_unit[:, 2] * v_gc_true_kms

    gc_coords = SkyCoord(
        x=x_gc * u.kpc,
        y=y_gc * u.kpc,
        z=z_gc * u.kpc,
        v_x=vx_true * (u.km / u.s),
        v_y=vy_true * (u.km / u.s),
        v_z=vz_true * (u.km / u.s),
        frame=gc_frame,
    ).transform_to("icrs")

    true_ra = gc_coords.ra.to_value(u.deg)
    true_dec = gc_coords.dec.to_value(u.deg)
    true_plx = 1.0 / gc_coords.distance.to_value(u.kpc)
    true_pmra = gc_coords.pm_ra_cosdec.to_value(u.mas / u.yr)
    true_pmdec = gc_coords.pm_dec.to_value(u.mas / u.yr)
    true_rv = gc_coords.radial_velocity.to_value(u.km / u.s)

    obs_plx = true_plx + sig_plx * noise_plx
    obs_pmra = true_pmra + sig_pm * noise_pmra
    obs_pmdec = true_pmdec + sig_pm * noise_pmdec
    obs_rv = (true_rv + sig_rv * noise_rv) if sig_rv is not None else None

    rec_a = 0
    rec_b = 0
    rec_union = 0

    for idx in range(n_injected):
        plx_i = float(obs_plx[idx])
        if not passes_quality_cuts(plx_i, sig_plx, 1.02, 0.02, cuts):
            continue

        pm_tot = math.hypot(float(obs_pmra[idx]), float(obs_pmdec[idx]))
        v_tan_obs = MAS_YR_TO_KMS_PER_KPC * pm_tot / plx_i

        pass_a = False
        if sig_rv is not None and obs_rv is not None and sig_rv <= cuts.max_rv_error_kms:
            rv_i = float(obs_rv[idx])
            v_helio_3d = math.hypot(v_tan_obs, rv_i)
            if v_helio_3d >= cuts.channel_a_min_helio_speed_kms:
                src_a = SourceAstrometry(
                    source_id=idx + 1,
                    ra_deg=float(true_ra[idx]),
                    dec_deg=float(true_dec[idx]),
                    parallax_mas=plx_i,
                    parallax_error_mas=sig_plx,
                    pmra_mas_yr=float(obs_pmra[idx]),
                    pmra_error_mas_yr=sig_pm,
                    pmdec_mas_yr=float(obs_pmdec[idx]),
                    pmdec_error_mas_yr=sig_pm,
                    radial_velocity_kms=rv_i,
                    radial_velocity_error_kms=sig_rv,
                    phot_g_mean_mag=g_mag,
                    ruwe=1.02,
                    ipd_gof_harmonic_amplitude=0.02,
                )
                kin_a = evaluate_source_kinematics(
                    src_a,
                    n_draws=mc_draws_per_star,
                    seed=seed + idx,
                )
                pass_a = kin_a.p_unbound >= cuts.min_p_unbound

        pass_b = False
        if v_tan_obs >= cuts.channel_b_min_vtan_kms:
            src_b = SourceAstrometry(
                source_id=idx + 1,
                ra_deg=float(true_ra[idx]),
                dec_deg=float(true_dec[idx]),
                parallax_mas=plx_i,
                parallax_error_mas=sig_plx,
                pmra_mas_yr=float(obs_pmra[idx]),
                pmra_error_mas_yr=sig_pm,
                pmdec_mas_yr=float(obs_pmdec[idx]),
                pmdec_error_mas_yr=sig_pm,
                radial_velocity_kms=0.0,
                radial_velocity_error_kms=0.0,
                phot_g_mean_mag=g_mag,
                ruwe=1.02,
                ipd_gof_harmonic_amplitude=0.02,
            )
            kin_b = evaluate_source_kinematics(
                src_b,
                n_draws=mc_draws_per_star,
                seed=seed + idx,
            )
            pass_b = kin_b.p_unbound >= cuts.min_p_unbound

        if pass_a:
            rec_a += 1
        if pass_b:
            rec_b += 1
        if pass_a or pass_b:
            rec_union += 1

    return CompletenessCell(
        distance_kpc=distance_kpc,
        g_mag=g_mag,
        v_gc_true_kms=v_gc_true_kms,
        n_injected=n_injected,
        n_recovered_channel_a=rec_a,
        n_recovered_channel_b=rec_b,
        n_recovered_union=rec_union,
        completeness_channel_a=round(rec_a / n_injected, 4),
        completeness_channel_b=round(rec_b / n_injected, 4),
        completeness_union=round(rec_union / n_injected, 4),
        sigma_parallax_mas=round(sig_plx, 5),
        sigma_pm_mas_yr=round(sig_pm, 5),
        sigma_rv_kms=round(sig_rv, 3) if sig_rv is not None else None,
    )


def run_completeness_grid(
    distances_kpc: Sequence[float] = DEFAULT_DISTANCES_KPC,
    g_mags: Sequence[float] = DEFAULT_G_MAGS,
    v_gc_grid_kms: Sequence[float] = DEFAULT_V_GC_KMS,
    stars_per_cell: int = 40,
    mc_draws_per_star: int = 250,
    cuts: SelectionCuts = SelectionCuts(),
    seed: int = DEFAULT_MC_SEED,
) -> list[CompletenessCell]:
    """Run synthetic HVS injection across (distance, G, v_gc) using common random numbers."""
    cells: list[CompletenessCell] = []
    for d_idx, dist_kpc in enumerate(distances_kpc):
        for g_idx, g_mag in enumerate(g_mags):
            cell_rng = np.random.default_rng(seed + 1000 * d_idx + 100 * g_idx)
            sky_dirs = _sample_isotropic_unit_vectors(stars_per_cell, cell_rng)
            noise_plx = cell_rng.standard_normal(stars_per_cell)
            noise_pmra = cell_rng.standard_normal(stars_per_cell)
            noise_pmdec = cell_rng.standard_normal(stars_per_cell)
            noise_rv = cell_rng.standard_normal(stars_per_cell)
            for v_gc in v_gc_grid_kms:
                cell = _inject_cell(
                    distance_kpc=float(dist_kpc),
                    g_mag=float(g_mag),
                    v_gc_true_kms=float(v_gc),
                    sky_dirs=sky_dirs,
                    noise_plx=noise_plx,
                    noise_pmra=noise_pmra,
                    noise_pmdec=noise_pmdec,
                    noise_rv=noise_rv,
                    cuts=cuts,
                    mc_draws_per_star=mc_draws_per_star,
                    seed=seed + 1000 * d_idx + 100 * g_idx,
                )
                cells.append(cell)
    return cells


def write_completeness_artifacts(
    cells: Sequence[CompletenessCell],
    cuts: SelectionCuts,
    csv_path: Path,
    json_path: Path,
    seed: int = DEFAULT_MC_SEED,
) -> dict[str, object]:
    """Write deterministic completeness CSV and summary JSON with SHA-256 checksum."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(CompletenessCell.__dataclass_fields__.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for cell in cells:
            writer.writerow(cell.to_dict())

    csv_sha = sha256_file(csv_path)
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "v_esc_solar_kms": round(float(escape_velocity_kms(8.122, 0.0)), 2),
        "selection_cuts": cuts.to_dict(),
        "grid_cell_count": len(cells),
        "csv_path": str(csv_path),
        "csv_sha256": csv_sha,
        "high_speed_summary": {
            "g13_d4kpc_v800_union": next(
                (
                    c.completeness_union
                    for c in cells
                    if c.g_mag == 13.0 and c.distance_kpc == 4.0 and c.v_gc_true_kms == 800.0
                ),
                None,
            ),
            "g13_d8kpc_v1000_union": next(
                (
                    c.completeness_union
                    for c in cells
                    if c.g_mag == 13.0 and c.distance_kpc == 8.0 and c.v_gc_true_kms == 1000.0
                ),
                None,
            ),
            "g16_d4kpc_v1000_channel_b": next(
                (
                    c.completeness_channel_b
                    for c in cells
                    if c.g_mag == 16.0 and c.distance_kpc == 4.0 and c.v_gc_true_kms == 1000.0
                ),
                None,
            ),
        },
        "cells": [c.to_dict() for c in cells],
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    cuts = SelectionCuts()
    cells = run_completeness_grid(cuts=cuts)
    summary = write_completeness_artifacts(
        cells=cells,
        cuts=cuts,
        csv_path=root / "verify" / "completeness_grid.csv",
        json_path=root / "verify" / "completeness_summary.json",
    )
    print(
        json.dumps(
            {
                "grid_cell_count": summary["grid_cell_count"],
                "csv_sha256": summary["csv_sha256"],
                "high_speed_summary": summary["high_speed_summary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
