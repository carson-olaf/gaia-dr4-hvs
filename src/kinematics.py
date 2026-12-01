"""Deterministic 6D Galactocentric kinematics and Milky Way escape-velocity evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping

import astropy.units as u
from astropy.coordinates import Galactocentric, SkyCoord
import numpy as np


G_KPC_KMS2_MSUN = 4.300917270038e-6
MAS_YR_TO_KMS_PER_KPC = 4.740470463533349

GALCEN_DISTANCE_KPC = 8.122
Z_SUN_PC = 20.8
GALCEN_V_SUN_KMS = (12.9, 245.6, 7.78)

BULGE_MASS_MSUN = 5.0e9
BULGE_SCALE_KPC = 0.6
DISK_MASS_MSUN = 6.8e10
DISK_SCALE_LENGTH_KPC = 3.0
DISK_SCALE_HEIGHT_KPC = 0.28
HALO_SCALE_MASS_MSUN = 5.4e11
HALO_SCALE_RADIUS_KPC = 16.0

DEFAULT_MC_SAMPLES = 2000
DEFAULT_MC_SEED = 20261202
MIN_PARALLAX_MAS = 1e-4


@dataclass(frozen=True)
class SourceAstrometry:
    """Input astrometric and spectroscopic observables for one Gaia source."""

    source_id: int
    ra_deg: float
    dec_deg: float
    parallax_mas: float | None
    parallax_error_mas: float | None
    pmra_mas_yr: float
    pmra_error_mas_yr: float
    pmdec_mas_yr: float
    pmdec_error_mas_yr: float
    radial_velocity_kms: float | None = None
    radial_velocity_error_kms: float | None = None
    external_distance_kpc: float | None = None
    external_distance_error_kpc: float | None = None
    parallax_zero_point_mas: float = 0.0
    phot_g_mean_mag: float | None = None
    ruwe: float | None = None
    ipd_gof_harmonic_amplitude: float | None = None
    label: str = ""


@dataclass(frozen=True)
class KinematicResult:
    """Monte Carlo 6D Galactocentric kinematics and escape-probability summary."""

    source_id: int
    label: str
    distance_mode: str
    n_draws: int
    valid_draw_fraction: float
    distance_kpc: float
    distance_err_kpc: float
    r_gc_kpc: float
    v_tan_kms: float
    v_gc_kms: float
    v_gc_err_kms: float
    v_gc_p16_kms: float
    v_gc_p84_kms: float
    v_esc_kms: float
    v_esc_monari_kms: float
    p_unbound: float
    p_unbound_monari: float
    x_gc_kpc: float
    y_gc_kpc: float
    z_gc_kpc: float
    vx_gc_kms: float
    vy_gc_kms: float
    vz_gc_kms: float
    min_gc_impact_kpc: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def galactocentric_frame() -> Galactocentric:
    """Return the frozen astropy Galactocentric frame used across all runs."""
    return Galactocentric(
        galcen_distance=GALCEN_DISTANCE_KPC * u.kpc,
        z_sun=Z_SUN_PC * u.pc,
        galcen_v_sun=list(GALCEN_V_SUN_KMS) * (u.km / u.s),
    )


def mw_potential_kms2(r_cyl_kpc: np.ndarray | float, z_kpc: np.ndarray | float) -> np.ndarray:
    """Three-component Milky Way gravitational potential Phi(R, z) in (km/s)^2."""
    r_cyl = np.asarray(r_cyl_kpc, dtype=np.float64)
    z_val = np.asarray(z_kpc, dtype=np.float64)
    r_sph = np.sqrt(r_cyl**2 + z_val**2)

    phi_bulge = -G_KPC_KMS2_MSUN * BULGE_MASS_MSUN / (r_sph + BULGE_SCALE_KPC)
    disk_denom = np.sqrt(
        r_cyl**2 + (DISK_SCALE_LENGTH_KPC + np.sqrt(z_val**2 + DISK_SCALE_HEIGHT_KPC**2)) ** 2
    )
    phi_disk = -G_KPC_KMS2_MSUN * DISK_MASS_MSUN / disk_denom

    x_nfw = np.maximum(r_sph, 1e-6) / HALO_SCALE_RADIUS_KPC
    phi_halo = (
        -G_KPC_KMS2_MSUN
        * HALO_SCALE_MASS_MSUN
        / HALO_SCALE_RADIUS_KPC
        * (np.log1p(x_nfw) / x_nfw)
    )
    return phi_bulge + phi_disk + phi_halo


def escape_velocity_kms(r_cyl_kpc: np.ndarray | float, z_kpc: np.ndarray | float = 0.0) -> np.ndarray:
    """Local Milky Way escape speed sqrt(-2 * Phi(R, z)) in km/s (v_esc(R0)=553.6 km/s)."""
    phi = mw_potential_kms2(r_cyl_kpc, z_kpc)
    return np.sqrt(-2.0 * phi)


def monari2018_escape_velocity_kms(r_gc_kpc: np.ndarray | float) -> np.ndarray:
    """Conservative Monari+2018 heavy-halo reference escape profile anchored at 580 km/s at R0."""
    r_safe = np.maximum(np.asarray(r_gc_kpc, dtype=np.float64), 0.5)
    return 580.0 * np.power(r_safe / GALCEN_DISTANCE_KPC, -0.22)


def _mw_acceleration_kpc_myr2(pos_kpc: np.ndarray) -> np.ndarray:
    x, y, z = pos_kpc[0], pos_kpc[1], pos_kpc[2]
    r_cyl = math.hypot(x, y)
    r_sph = math.sqrt(x * x + y * y + z * z)
    r_safe = max(r_sph, 1e-4)

    bulge_factor = -G_KPC_KMS2_MSUN * BULGE_MASS_MSUN / ((r_safe + BULGE_SCALE_KPC) ** 2 * r_safe)

    z_term = math.sqrt(z * z + DISK_SCALE_HEIGHT_KPC**2)
    b_plus_z = DISK_SCALE_LENGTH_KPC + z_term
    disk_denom3 = (r_cyl * r_cyl + b_plus_z * b_plus_z) ** 1.5
    disk_r_factor = -G_KPC_KMS2_MSUN * DISK_MASS_MSUN / disk_denom3
    disk_z_factor = disk_r_factor * (b_plus_z / z_term)

    u_nfw = r_safe / HALO_SCALE_RADIUS_KPC
    m_enclosed = HALO_SCALE_MASS_MSUN * (math.log1p(u_nfw) - u_nfw / (1.0 + u_nfw))
    halo_factor = -G_KPC_KMS2_MSUN * m_enclosed / (r_safe**3)

    kms2_per_kpc_to_kpc_per_myr2 = (1.0227121650537077e-3) ** 2
    ax = (bulge_factor + disk_r_factor + halo_factor) * x * kms2_per_kpc_to_kpc_per_myr2
    ay = (bulge_factor + disk_r_factor + halo_factor) * y * kms2_per_kpc_to_kpc_per_myr2
    az = (bulge_factor + disk_z_factor + halo_factor) * z * kms2_per_kpc_to_kpc_per_myr2
    return np.array([ax, ay, az], dtype=np.float64)


def min_galactocentric_impact_kpc(
    pos_kpc: np.ndarray,
    vel_kms: np.ndarray,
    max_lookback_myr: float = 50.0,
    dt_myr: float = 0.1,
) -> float:
    """Backward leapfrog integration in the MW potential to find minimum GC approach radius."""
    kms_to_kpc_myr = 1.0227121650537077e-3
    pos = np.array(pos_kpc, dtype=np.float64)
    vel = -np.array(vel_kms, dtype=np.float64) * kms_to_kpc_myr
    min_r = float(np.linalg.norm(pos))

    acc = _mw_acceleration_kpc_myr2(pos)
    steps = int(max_lookback_myr / dt_myr)
    for _ in range(steps):
        vel_half = vel + 0.5 * dt_myr * acc
        pos = pos + dt_myr * vel_half
        acc = _mw_acceleration_kpc_myr2(pos)
        vel = vel_half + 0.5 * dt_myr * acc
        r_now = float(np.linalg.norm(pos))
        if r_now < min_r:
            min_r = r_now
        if r_now > min_r + 25.0 and r_now > 30.0:
            break
    return min_r


def evaluate_source_kinematics(
    source: SourceAstrometry,
    n_draws: int = DEFAULT_MC_SAMPLES,
    seed: int = DEFAULT_MC_SEED,
) -> KinematicResult:
    """Transform 6D astrometry to Galactocentric frame and propagate uncertainties via MC."""
    if n_draws < 100:
        raise ValueError(f"n_draws must be >= 100, got {n_draws}")

    rng = np.random.default_rng(seed)

    if source.external_distance_kpc is not None:
        distance_mode = "external_distance"
        dist_err = source.external_distance_error_kpc or 0.0
        raw_dist = rng.normal(source.external_distance_kpc, dist_err, size=n_draws)
        valid_mask = raw_dist > 1e-4
        valid_fraction = float(np.mean(valid_mask))
        if not np.any(valid_mask):
            raise ValueError(f"All external distance draws non-positive for source {source.source_id}")
        distances_kpc = np.where(valid_mask, raw_dist, np.maximum(source.external_distance_kpc, 1e-3))
    else:
        distance_mode = "parallax"
        if source.parallax_mas is None or source.parallax_error_mas is None:
            raise ValueError(f"Missing parallax for source {source.source_id} without external distance")
        corrected_plx = source.parallax_mas - source.parallax_zero_point_mas
        plx_draws = rng.normal(corrected_plx, source.parallax_error_mas, size=n_draws)
        valid_mask = plx_draws > MIN_PARALLAX_MAS
        valid_fraction = float(np.mean(valid_mask))
        if not np.any(valid_mask):
            raise ValueError(f"No positive parallax draws for source {source.source_id}")
        safe_plx = plx_draws[valid_mask]
        if safe_plx.size < n_draws:
            resample_idx = rng.integers(0, safe_plx.size, size=n_draws)
            safe_plx = safe_plx[resample_idx]
        distances_kpc = 1.0 / safe_plx

    pmra_draws = rng.normal(source.pmra_mas_yr, source.pmra_error_mas_yr, size=n_draws)
    pmdec_draws = rng.normal(source.pmdec_mas_yr, source.pmdec_error_mas_yr, size=n_draws)

    if source.radial_velocity_kms is not None:
        rv_err = source.radial_velocity_error_kms or 0.0
        rv_draws = rng.normal(source.radial_velocity_kms, rv_err, size=n_draws)
    else:
        rv_draws = np.zeros(n_draws, dtype=np.float64)

    ra_arr = np.full(n_draws, source.ra_deg, dtype=np.float64)
    dec_arr = np.full(n_draws, source.dec_deg, dtype=np.float64)

    coords = SkyCoord(
        ra=ra_arr * u.deg,
        dec=dec_arr * u.deg,
        distance=distances_kpc * u.kpc,
        pm_ra_cosdec=pmra_draws * (u.mas / u.yr),
        pm_dec=pmdec_draws * (u.mas / u.yr),
        radial_velocity=rv_draws * (u.km / u.s),
        frame="icrs",
    ).transform_to(galactocentric_frame())

    x_gc = coords.x.to_value(u.kpc)
    y_gc = coords.y.to_value(u.kpc)
    z_gc = coords.z.to_value(u.kpc)
    vx_gc = coords.v_x.to_value(u.km / u.s)
    vy_gc = coords.v_y.to_value(u.km / u.s)
    vz_gc = coords.v_z.to_value(u.km / u.s)

    r_cyl = np.sqrt(x_gc**2 + y_gc**2)
    r_gc = np.sqrt(x_gc**2 + y_gc**2 + z_gc**2)
    v_gc = np.sqrt(vx_gc**2 + vy_gc**2 + vz_gc**2)
    v_esc = escape_velocity_kms(r_cyl, z_gc)
    v_esc_monari = monari2018_escape_velocity_kms(r_gc)

    pm_total = np.hypot(pmra_draws, pmdec_draws)
    v_tan = MAS_YR_TO_KMS_PER_KPC * pm_total * distances_kpc

    p16, p50, p84 = np.percentile(v_gc, [16.0, 50.0, 84.0])
    d16, d50, d84 = np.percentile(distances_kpc, [16.0, 50.0, 84.0])

    med_pos = np.array([float(np.median(x_gc)), float(np.median(y_gc)), float(np.median(z_gc))])
    med_vel = np.array([float(np.median(vx_gc)), float(np.median(vy_gc)), float(np.median(vz_gc))])
    impact_kpc = min_galactocentric_impact_kpc(med_pos, med_vel)

    return KinematicResult(
        source_id=source.source_id,
        label=source.label,
        distance_mode=distance_mode,
        n_draws=n_draws,
        valid_draw_fraction=round(valid_fraction, 6),
        distance_kpc=round(float(d50), 4),
        distance_err_kpc=round(float(0.5 * (d84 - d16)), 4),
        r_gc_kpc=round(float(np.median(r_gc)), 4),
        v_tan_kms=round(float(np.median(v_tan)), 2),
        v_gc_kms=round(float(p50), 2),
        v_gc_err_kms=round(float(0.5 * (p84 - p16)), 2),
        v_gc_p16_kms=round(float(p16), 2),
        v_gc_p84_kms=round(float(p84), 2),
        v_esc_kms=round(float(np.median(v_esc)), 2),
        v_esc_monari_kms=round(float(np.median(v_esc_monari)), 2),
        p_unbound=round(float(np.mean(v_gc > v_esc)), 6),
        p_unbound_monari=round(float(np.mean(v_gc > v_esc_monari)), 6),
        x_gc_kpc=round(float(med_pos[0]), 4),
        y_gc_kpc=round(float(med_pos[1]), 4),
        z_gc_kpc=round(float(med_pos[2]), 4),
        vx_gc_kms=round(float(med_vel[0]), 2),
        vy_gc_kms=round(float(med_vel[1]), 2),
        vz_gc_kms=round(float(med_vel[2]), 2),
        min_gc_impact_kpc=round(float(impact_kpc), 4),
    )


def _optional_float(row: Mapping[str, str], key: str) -> float | None:
    raw = (row.get(key) or "").strip()
    if not raw:
        return None
    val = float(raw)
    return None if math.isnan(val) else val


def source_from_gaia_csv_row(
    row: Mapping[str, str],
    label: str = "",
    external_distance_kpc: float | None = None,
    external_distance_error_kpc: float | None = None,
    external_rv_kms: float | None = None,
    external_rv_error_kms: float | None = None,
) -> SourceAstrometry:
    """Build a SourceAstrometry record from a Gaia TAP CSV row with optional external priors."""
    gaia_rv = _optional_float(row, "radial_velocity")
    gaia_rv_err = _optional_float(row, "radial_velocity_error")
    rv_val = gaia_rv if gaia_rv is not None else external_rv_kms
    rv_err = gaia_rv_err if gaia_rv is not None else external_rv_error_kms

    return SourceAstrometry(
        source_id=int(row["source_id"]),
        ra_deg=float(row["ra"]),
        dec_deg=float(row["dec"]),
        parallax_mas=_optional_float(row, "parallax"),
        parallax_error_mas=_optional_float(row, "parallax_error"),
        pmra_mas_yr=float(row["pmra"]),
        pmra_error_mas_yr=float(row["pmra_error"]),
        pmdec_mas_yr=float(row["pmdec"]),
        pmdec_error_mas_yr=float(row["pmdec_error"]),
        radial_velocity_kms=rv_val,
        radial_velocity_error_kms=rv_err,
        external_distance_kpc=external_distance_kpc,
        external_distance_error_kpc=external_distance_error_kpc,
        phot_g_mean_mag=_optional_float(row, "phot_g_mean_mag"),
        ruwe=_optional_float(row, "ruwe"),
        ipd_gof_harmonic_amplitude=_optional_float(row, "ipd_gof_harmonic_amplitude"),
        label=label,
    )
