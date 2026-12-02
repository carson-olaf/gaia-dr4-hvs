from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
VERIFY = ROOT / "verify"
REPORT_PATH = ROOT / "replay" / "blind_replay_report.json"

SEED = 20261202
N_DRAWS = 2000
ALT_SEED = 977
ALT_DRAWS = 50000
MIN_PARALLAX_MAS = 1e-4

AU_KM = 149597870.7
JULIAN_YEAR_S = 365.25 * 86400.0
K_VT = AU_KM / JULIAN_YEAR_S
GM_SUN_M3_S2 = 1.3271244e20
KPC_M = 3.0856775814913673e19
G_NEWTON = GM_SUN_M3_S2 / KPC_M / 1.0e6

R0_KPC = 8.122
Z_SUN_KPC = 0.0208
V_SUN_KMS = np.array([12.9, 245.6, 7.78])
SGRA_RA_DEG = 266.4051
SGRA_DEC_DEG = -28.936175
NGP_RA_DEG = 192.85948
NGP_DEC_DEG = 27.12825

BULGE_M, BULGE_A = 5.0e9, 0.6
DISK_M, DISK_A, DISK_B = 6.8e10, 3.0, 0.28
HALO_M, HALO_RS = 5.4e11, 16.0

P_MIN = 0.80
P_STRONG = 0.95
KOPOSOV_DISTANCE_KPC = 8.88

D6_IDS = {
    "D6-3": 2156908318076164224,
    "D6-1": 5805243926609660032,
    "D6-2": 1798008584396457088,
}

HASH_TARGETS = [
    ("data/dr4_channel_a_raw_candidates.csv", "verify/dr4_channel_a_summary.json", "raw_csv_sha256"),
    ("verify/dr4_channel_a_kinematics.csv", "verify/dr4_channel_a_summary.json", "kinematics_csv_sha256"),
    ("data/dr4_channel_a_zp_raw_candidates.csv", "verify/dr4_channel_a_zp_summary.json", "raw_csv_sha256"),
    ("verify/dr4_channel_a_zp_kinematics.csv", "verify/dr4_channel_a_zp_summary.json", "kinematics_csv_sha256"),
    ("verify/dr4_channel_a_zp_vetted_survivors.csv", "verify/dr4_channel_a_zp_summary.json", "vetted_csv_sha256"),
    ("data/dr4_channel_b_zp_raw_candidates.csv", "verify/dr4_channel_b_zp_summary.json", "raw_csv_sha256"),
    ("verify/dr4_channel_b_zp_kinematics.csv", "verify/dr4_channel_b_zp_summary.json", "kinematics_csv_sha256"),
    ("verify/dr4_channel_b_zp_vetted_survivors.csv", "verify/dr4_channel_b_zp_summary.json", "vetted_csv_sha256"),
]

CHECKS: list[dict[str, object]] = []


def record(name: str, status: str, **detail: object) -> None:
    CHECKS.append({"check": name, "status": status, "detail": detail})


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(rel: str) -> object:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def load_csv(rel: str) -> list[dict[str, str]]:
    with (ROOT / rel).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def num(rows: list[dict[str, str]], key: str) -> np.ndarray:
    out = np.empty(len(rows), dtype=np.float64)
    for i, row in enumerate(rows):
        raw = (row.get(key) or "").strip()
        out[i] = float(raw) if raw else math.nan
    return out


def ids(rows: list[dict[str, str]]) -> list[int]:
    return [int(r["source_id"]) for r in rows]


def unit_vector(ra_deg: float, dec_deg: float) -> np.ndarray:
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    return np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])


def build_frame() -> tuple[np.ndarray, np.ndarray]:
    x_hat = unit_vector(SGRA_RA_DEG, SGRA_DEC_DEG)
    pole = unit_vector(NGP_RA_DEG, NGP_DEC_DEG)
    z_hat = pole - float(pole @ x_hat) * x_hat
    z_hat = z_hat / np.linalg.norm(z_hat)
    y_hat = np.cross(z_hat, x_hat)
    rotation = np.vstack([x_hat, y_hat, z_hat])
    theta = math.asin(Z_SUN_KPC / R0_KPC)
    tilt = np.array(
        [
            [math.cos(theta), 0.0, math.sin(theta)],
            [0.0, 1.0, 0.0],
            [-math.sin(theta), 0.0, math.cos(theta)],
        ]
    )
    matrix = tilt @ rotation
    offset = -(tilt @ np.array([R0_KPC, 0.0, 0.0]))
    return matrix, offset


FRAME_MATRIX, FRAME_OFFSET = build_frame()


def potential(r_cyl: np.ndarray, z: np.ndarray) -> np.ndarray:
    r = np.sqrt(r_cyl * r_cyl + z * z)
    bulge = -G_NEWTON * BULGE_M / (r + BULGE_A)
    disk = -G_NEWTON * DISK_M / np.sqrt(r_cyl * r_cyl + (DISK_A + np.sqrt(z * z + DISK_B * DISK_B)) ** 2)
    r_safe = np.maximum(r, 1e-6)
    halo = -G_NEWTON * HALO_M * np.log1p(r_safe / HALO_RS) / r_safe
    return bulge + disk + halo


def v_escape(r_cyl: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.sqrt(-2.0 * potential(r_cyl, z))


def v_escape_monari(r_sph: np.ndarray) -> np.ndarray:
    return 580.0 * np.power(np.maximum(r_sph, 0.5) / R0_KPC, -0.22)


def v_circular_midplane(radius: float) -> float:
    bulge = G_NEWTON * BULGE_M * radius / (radius + BULGE_A) ** 2
    disk = G_NEWTON * DISK_M * radius * radius / (radius * radius + (DISK_A + DISK_B) ** 2) ** 1.5
    x = radius / HALO_RS
    halo = G_NEWTON * HALO_M * (math.log1p(x) - x / (1.0 + x)) / radius
    return math.sqrt(bulge + disk + halo)


def sky_basis(ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    r_hat = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)
    east = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], axis=-1)
    north = np.stack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], axis=-1)
    return r_hat @ FRAME_MATRIX.T, east @ FRAME_MATRIX.T, north @ FRAME_MATRIX.T


def standard_normals(seed: int, n_draws: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([rng.normal(0.0, 1.0, size=n_draws) for _ in range(4)])


def exact_star_draws(
    plx: float,
    plx_err: float,
    pmra: float,
    pmra_err: float,
    pmdec: float,
    pmdec_err: float,
    rv: float,
    rv_err: float,
    seed: int,
    n_draws: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    plx_draws = rng.normal(plx, plx_err, size=n_draws)
    safe = plx_draws[plx_draws > MIN_PARALLAX_MAS]
    if safe.size < n_draws:
        safe = safe[rng.integers(0, safe.size, size=n_draws)]
    pmra_draws = rng.normal(pmra, pmra_err, size=n_draws)
    pmdec_draws = rng.normal(pmdec, pmdec_err, size=n_draws)
    if math.isnan(rv):
        rv_draws = np.zeros(n_draws)
    else:
        rv_draws = rng.normal(rv, 0.0 if math.isnan(rv_err) else rv_err, size=n_draws)
    return safe, pmra_draws, pmdec_draws, rv_draws


def replay_block(
    star: dict[str, np.ndarray],
    seed: int = SEED,
    n_draws: int = N_DRAWS,
    fixed_distance_kpc: np.ndarray | None = None,
    distance_frac_sigma: float = 0.0,
) -> dict[str, np.ndarray]:
    z = standard_normals(seed, n_draws)
    plx = star["plx"][:, None] + star["plx_err"][:, None] * z[0][None, :]
    pmra = star["pmra"][:, None] + star["pmra_err"][:, None] * z[1][None, :]
    pmdec = star["pmdec"][:, None] + star["pmdec_err"][:, None] * z[2][None, :]
    has_rv = ~np.isnan(star["rv"])
    rv_nominal = np.where(has_rv, star["rv"], 0.0)
    rv_sigma = np.where(has_rv & ~np.isnan(star["rv_err"]), star["rv_err"], 0.0)
    rv = rv_nominal[:, None] + rv_sigma[:, None] * z[3][None, :]

    needs_exact = np.flatnonzero((plx <= MIN_PARALLAX_MAS).any(axis=1))
    for i in needs_exact:
        plx[i], pmra[i], pmdec[i], rv[i] = exact_star_draws(
            float(star["plx"][i]),
            float(star["plx_err"][i]),
            float(star["pmra"][i]),
            float(star["pmra_err"][i]),
            float(star["pmdec"][i]),
            float(star["pmdec_err"][i]),
            float(star["rv"][i]),
            float(star["rv_err"][i]),
            seed,
            n_draws,
        )

    if fixed_distance_kpc is None:
        dist = 1.0 / plx
    else:
        scatter = 1.0 + distance_frac_sigma * z[0][None, :]
        dist = np.maximum(fixed_distance_kpc[:, None] * scatter, 1e-3)

    r_hat, east, north = sky_basis(star["ra"], star["dec"])
    pos = dist[..., None] * r_hat[:, None, :] + FRAME_OFFSET
    v_plane = K_VT * dist[..., None] * (pmra[..., None] * east[:, None, :] + pmdec[..., None] * north[:, None, :])
    v_no_rv = v_plane + V_SUN_KMS
    vel = v_no_rv + rv[..., None] * r_hat[:, None, :]

    r_cyl = np.hypot(pos[..., 0], pos[..., 1])
    r_sph = np.sqrt((pos * pos).sum(axis=-1))
    v_esc = v_escape(r_cyl, pos[..., 2])
    v_mon = v_escape_monari(r_sph)
    v_gc = np.sqrt((vel * vel).sum(axis=-1))

    rv_at_min = -(v_no_rv * r_hat[:, None, :]).sum(axis=-1)
    v_floor_vec = v_no_rv + rv_at_min[..., None] * r_hat[:, None, :]
    v_floor = np.sqrt((v_floor_vec * v_floor_vec).sum(axis=-1))

    p16, p50, p84 = np.percentile(v_gc, [16.0, 50.0, 84.0], axis=1)
    return {
        "v_gc": p50,
        "v_gc_err": 0.5 * (p84 - p16),
        "v_esc": np.median(v_esc, axis=1),
        "v_esc_monari": np.median(v_mon, axis=1),
        "r_gc": np.median(r_sph, axis=1),
        "distance_kpc": np.median(dist, axis=1),
        "v_tan": np.median(K_VT * np.hypot(pmra, pmdec) * dist, axis=1),
        "p_unbound": (v_gc > v_esc).mean(axis=1),
        "p_monari": (v_gc > v_mon).mean(axis=1),
        "v_gc_min": np.median(v_floor, axis=1),
        "rv_at_min": np.median(rv_at_min, axis=1),
        "p_unbound_min": (v_floor > v_esc).mean(axis=1),
        "p_monari_min": (v_floor > v_mon).mean(axis=1),
        "exact_path_stars": np.full(star["plx"].shape, needs_exact.size),
    }


def replay(star: dict[str, np.ndarray], block: int = 400, **kwargs: object) -> dict[str, np.ndarray]:
    n = star["plx"].size
    parts: list[dict[str, np.ndarray]] = []
    fixed = kwargs.pop("fixed_distance_kpc", None)
    for start in range(0, n, block):
        sl = slice(start, min(start + block, n))
        sub = {k: v[sl] for k, v in star.items()}
        sub_fixed = None if fixed is None else fixed[sl]
        parts.append(replay_block(sub, fixed_distance_kpc=sub_fixed, **kwargs))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def star_arrays(rows: list[dict[str, str]], plx_key: str, use_rv: bool) -> dict[str, np.ndarray]:
    rv = num(rows, "radial_velocity") if use_rv else np.full(len(rows), math.nan)
    rv_err = num(rows, "radial_velocity_error") if use_rv else np.full(len(rows), math.nan)
    return {
        "ra": num(rows, "ra"),
        "dec": num(rows, "dec"),
        "plx": num(rows, plx_key),
        "plx_err": num(rows, "parallax_error"),
        "pmra": num(rows, "pmra"),
        "pmra_err": num(rows, "pmra_error"),
        "pmdec": num(rows, "pmdec"),
        "pmdec_err": num(rows, "pmdec_error"),
        "rv": rv,
        "rv_err": rv_err,
    }


def subset(star: dict[str, np.ndarray], index: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[index] for k, v in star.items()}


def with_overrides(star: dict[str, np.ndarray], **overrides: np.ndarray) -> dict[str, np.ndarray]:
    out = dict(star)
    out.update(overrides)
    return out


def r6(value: float) -> float:
    return round(float(value), 6)


def check_hashes() -> None:
    results = []
    all_ok = True
    for csv_rel, summary_rel, key in HASH_TARGETS:
        actual = sha256_of(ROOT / csv_rel)
        expected = load_json(summary_rel)[key]
        ok = actual == expected
        all_ok = all_ok and ok
        results.append({"file": csv_rel, "summary": summary_rel, "key": key, "sha256": actual, "match": ok})
    record(
        "sha256_integrity_8_files",
        "PASS" if all_ok else "FAIL",
        files=results,
        note="Hashes are self-consistency of pipeline-derived CSVs versus pipeline-written summaries; they do not anchor provenance to ESA parquet shards (data/raw/dr4_day1 is empty).",
    )


def check_zero_point_receipts() -> None:
    quasar = load_json("verify/dr4_quasar_bias_receipt.json")
    agn = quasar["vari_agn_shard_000"]
    qso = quasar["qso_candidates_combined"]
    samples = []
    for name, block in (("vari_agn_shard_000", agn), ("qso_candidates_combined", qso)):
        n = block["n_quasars"]
        raw = block["median_parallax_raw_mas"]
        corr = block["median_parallax_corr_mas"]
        bias = block["median_tentative_parallax_bias_mas"]
        iqr = block.get("iqr_parallax_corr_mas", agn["iqr_parallax_corr_mas"])
        se = 1.2533 * (iqr / 1.349) / math.sqrt(n)
        samples.append(
            {
                "sample": name,
                "n": n,
                "median_raw_mas": raw,
                "median_bias_mas": bias,
                "median_corr_mas": corr,
                "median_standard_error_mas_est": round(se, 5),
                "residual_over_se": round(corr / se, 2),
                "abs_residual_reduced": abs(corr) < abs(raw),
                "raw_minus_bias_of_medians_mas": round(raw - bias, 5),
            }
        )
    sign_ok = all(s["median_raw_mas"] < 0 and s["median_bias_mas"] < 0 and s["abs_residual_reduced"] for s in samples)
    within = all(abs(s["median_corr_mas"]) <= 0.0105 for s in samples)
    n_regions = len({e["region"] for e in quasar["qso_candidates_multi_shard"]})
    record(
        "zp_quasar_sign_and_magnitude",
        "PASS" if sign_ok and within else "FAIL",
        samples=samples,
        raw_range_claim_mas=[-0.052, -0.067],
        corrected_medians_mas=[agn["median_parallax_corr_mas"], qso["median_parallax_corr_mas"]],
        caveats=[
            f"qso_candidates_multi_shard contains {n_regions} region(s) despite its name; both samples are from shard region 000 only.",
            "Receipt-only: no quasar rows are on disk, so medians cannot be recomputed here.",
            "QSO-candidate residual is -0.010 mas (about 1.1 sigma of its median error), not exactly 0.00.",
        ],
    )

    controls = load_json("verify/dr4_controls_receipt.json")
    arithmetic = []
    for entry in controls["positive_controls"] + controls["bound_controls"]:
        expected = entry["parallax_raw"] - entry["tentative_parallax_bias"]
        arithmetic.append(abs(entry["parallax_corr"] - expected))
    s5 = next(e for e in controls["positive_controls"] if e["source_id"] == 6513109241989477504)
    target = 1.0 / KOPOSOV_DISTANCE_KPC
    corr = s5["parallax_raw"] - s5["tentative_parallax_bias"]
    sigma_corr = (target - corr) / s5["parallax_error"]
    sigma_raw = (target - s5["parallax_raw"]) / s5["parallax_error"]
    ok = (
        max(arithmetic) < 1e-12
        and abs(s5["parallax_raw"] - 0.0406) < 5e-5
        and abs(corr - 0.1041) < 5e-5
        and abs(s5["parallax_error"] - 0.0264) < 5e-5
        and abs(abs(sigma_corr) - 0.32) < 0.005
    )
    record(
        "zp_s5_hvs1_calibration",
        "PASS" if ok else "FAIL",
        parallax_raw_mas=r6(s5["parallax_raw"]),
        tentative_parallax_bias_mas=r6(s5["tentative_parallax_bias"]),
        parallax_corr_recomputed_mas=r6(corr),
        parallax_error_mas=r6(s5["parallax_error"]),
        koposov_parallax_mas=r6(target),
        offset_sigma_corrected=round(sigma_corr, 4),
        offset_sigma_raw=round(sigma_raw, 4),
        controls_max_abs_arithmetic_error_mas=float(max(arithmetic)),
        s5_passes_channel_b_zp_cuts=s5["passes_channel_b_zp_cuts"],
        s5_parallax_over_error_corr=round(s5["parallax_over_error_corr"], 3),
        caveat="Single-star check; raw parallax was already only 2.7 sigma from Koposov, so this supports the sign, weakly the magnitude.",
    )


def check_zp_csv(tag: str, rows: list[dict[str, str]], is_a: bool) -> dict[str, object]:
    plx = num(rows, "parallax")
    err = num(rows, "parallax_error")
    bias = num(rows, "tentative_parallax_bias")
    corr = num(rows, "parallax_corr")
    poe_corr = num(rows, "parallax_over_error_corr")
    poe_raw = num(rows, "parallax_over_error")
    vtan = num(rows, "v_tan_zp_kms")
    pm = np.hypot(num(rows, "pmra"), num(rows, "pmdec"))
    bias_filled = np.where(np.isnan(bias), 0.0, bias)
    expected = plx - bias_filled
    wrong_sign = plx + bias_filled
    inversions = int(np.sum((bias_filled != 0.0) & (np.abs(corr - wrong_sign) < np.abs(corr - expected))))
    ruwe = num(rows, "ruwe")
    ipd = num(rows, "ipd_gof_harmonic_amplitude")
    unreliable = sum(1 for r in rows if r["unreliable_astrometry"] != "False")
    cut_violations = int(
        np.sum(~(corr > 0))
        + np.sum(~(poe_corr >= 5.0))
        + np.sum(~(ruwe < 1.4))
        + np.sum(~(ipd < 0.10))
        + unreliable
    )
    if is_a:
        rv = num(rows, "radial_velocity")
        rv_err = num(rows, "radial_velocity_error")
        helio = num(rows, "v_helio_zp_kms")
        outlier = num(rows, "rv_single_outlier_probability")
        sb2_bad = sum(1 for r in rows if r["rv_assumed_sb2"] not in ("", "False"))
        cut_violations += int(
            np.sum(np.isnan(rv))
            + np.sum(~(rv_err <= 15.0))
            + np.sum(~(num(rows, "rv_nb_transits") >= 5))
            + np.sum(~(num(rows, "rv_expected_sig_to_noise") >= 5.0))
            + np.sum(~(np.isnan(outlier) | (outlier < 0.10)))
            + sb2_bad
            + np.sum(~(np.hypot(vtan, rv) >= 400.0))
        )
        helio_err = float(np.max(np.abs(helio - np.hypot(vtan, rv))))
    else:
        cut_violations += int(np.sum(~(vtan >= 650.0)))
        helio_err = 0.0
    source_ids = ids(rows)
    out = {
        "rows": len(rows),
        "duplicate_source_ids": len(source_ids) - len(set(source_ids)),
        "bias_null_rows": int(np.isnan(bias).sum()),
        "bias_negative_rows": int((bias < 0).sum()),
        "bias_nonnegative_rows": int((bias >= 0).sum()),
        "bias_min_mas": r6(np.nanmin(bias)),
        "bias_median_mas": r6(np.nanmedian(bias)),
        "bias_max_mas": r6(np.nanmax(bias)),
        "max_abs_parallax_corr_error_mas": float(np.max(np.abs(corr - expected))),
        "sign_inversions": inversions,
        "max_abs_poe_corr_error": float(np.max(np.abs(poe_corr - corr / err))),
        "max_rel_vtan_error": float(np.max(np.abs(vtan - K_VT * pm / corr) / vtan)),
        "max_abs_v_helio_error_kms": helio_err,
        "zp_cut_violations": cut_violations,
        "rows_failing_preregistered_raw_poe_ge_5": int((poe_raw < 5.0).sum()),
        "rows_with_nss_solution": sum(1 for r in rows if r["nss_solution_type"]),
    }
    ok = (
        out["sign_inversions"] == 0
        and out["max_abs_parallax_corr_error_mas"] < 1e-12
        and out["max_abs_poe_corr_error"] < 1e-9
        and out["max_rel_vtan_error"] < 1e-9
        and out["zp_cut_violations"] == 0
        and out["duplicate_source_ids"] == 0
    )
    record(f"zp_implementation_{tag}", "PASS" if ok else "FAIL", **out)
    return out


def compare_to_csv(tag: str, kin_rows: list[dict[str, str]], mine: dict[str, np.ndarray]) -> dict[str, object]:
    d_p = np.abs(mine["p_unbound"] - num(kin_rows, "p_unbound"))
    d_m = np.abs(mine["p_monari"] - num(kin_rows, "p_unbound_monari"))
    d_v = np.abs(mine["v_gc"] - num(kin_rows, "v_gc_kms"))
    d_e = np.abs(mine["v_esc"] - num(kin_rows, "v_esc_kms"))
    d_mon = np.abs(mine["v_esc_monari"] - num(kin_rows, "v_esc_monari_kms"))
    d_r = np.abs(mine["r_gc"] - num(kin_rows, "r_gc_kpc"))
    csv_surv = num(kin_rows, "p_unbound") >= P_MIN
    my_surv = mine["p_unbound"] >= P_MIN
    out = {
        "stars": len(kin_rows),
        "max_abs_dp_unbound": r6(d_p.max()),
        "max_abs_dp_monari": r6(d_m.max()),
        "stars_with_dp_unbound_gt_0p002": int((d_p > 0.002).sum()),
        "max_abs_dv_gc_kms": r6(d_v.max()),
        "p99_abs_dv_gc_kms": r6(np.percentile(d_v, 99)),
        "max_abs_dv_esc_kms": r6(d_e.max()),
        "max_abs_dv_esc_monari_kms": r6(d_mon.max()),
        "max_abs_dr_gc_kpc": r6(d_r.max()),
        "survivors_csv_p_ge_080": int(csv_surv.sum()),
        "survivors_independent_p_ge_080": int(my_surv.sum()),
        "survivor_set_disagreements": int((csv_surv != my_surv).sum()),
        "csv_p_ge_095": int((num(kin_rows, "p_unbound") >= P_STRONG).sum()),
        "independent_p_ge_095": int((mine["p_unbound"] >= P_STRONG).sum()),
        "stars_using_exact_resample_path": int(mine["exact_path_stars"].max()) if len(kin_rows) else 0,
    }
    ok = out["max_abs_dp_unbound"] <= 0.005 and out["max_abs_dp_monari"] <= 0.005 and out["max_abs_dv_esc_kms"] <= 0.05
    record(f"independent_replay_all_rows_{tag}", "PASS" if ok else "FAIL", **out)
    return out


def align(kin_rows: list[dict[str, str]], raw_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    by_id = {int(r["source_id"]): r for r in raw_rows}
    return [by_id[int(r["source_id"])] for r in kin_rows]


def histogram(p: np.ndarray) -> dict[str, int]:
    edges = np.linspace(0.0, 1.0, 11)
    counts, _ = np.histogram(p, bins=edges)
    out = {f"[{edges[i]:.1f},{edges[i + 1]:.1f}{']' if i == 9 else ')'}": int(c) for i, c in enumerate(counts)}
    out["[0.90,0.95)"] = int(((p >= 0.90) & (p < 0.95)).sum())
    out["[0.95,1.00)"] = int(((p >= 0.95) & (p < 1.0)).sum())
    out["1.000"] = int((p == 1.0).sum())
    return out


def rvs_flags(row: dict[str, str]) -> dict[str, object]:
    def val(key: str) -> float:
        raw = (row.get(key) or "").strip()
        return float(raw) if raw else math.nan

    rv, vtan = val("radial_velocity"), val("v_tan_kms")
    teff, color = val("rv_template_teff"), val("bp_rp")
    med, iqr = val("epoch_rv_median"), val("epoch_rv_iqr")
    valid_n = val("epoch_rv_valid_n")
    flags = {
        "rv_dominated": abs(rv) >= 400.0 and vtan < 300.0,
        "hot_template_red_star": teff >= 6500.0 and color >= 1.5,
        "zero_valid_epoch_rvs": valid_n == 0,
        "epoch_median_disagrees_gt_100": (not math.isnan(med)) and abs(med - rv) > 100.0,
        "epoch_iqr_gt_50": (not math.isnan(iqr)) and iqr > 50.0,
        "rv_error_gt_7": val("radial_velocity_error") > 7.0,
        "epoch_median_consistent_with_rv": (not math.isnan(med)) and abs(med - rv) <= 100.0,
    }
    red = [k for k in ("hot_template_red_star", "zero_valid_epoch_rvs", "epoch_median_disagrees_gt_100", "epoch_iqr_gt_50") if flags[k]]
    return {
        "source_id": int(row["source_id"]),
        "G": round(val("phot_g_mean_mag"), 3),
        "bp_rp": round(color, 3),
        "radial_velocity": round(rv, 1),
        "radial_velocity_error": round(val("radial_velocity_error"), 2),
        "v_tan_kms": vtan,
        "rv_template_teff": teff,
        "epoch_rv_valid_n": valid_n,
        "epoch_rv_median": med,
        "epoch_rv_iqr": iqr,
        "p_unbound": val("p_unbound"),
        "p_unbound_monari": val("p_unbound_monari"),
        "parallax_over_error_raw": round(val("parallax_over_error"), 3),
        "parallax_over_error_corr": round(val("parallax_over_error_corr"), 3),
        "flags": flags,
        "red_flags": red,
        "rvs_false_positive_by_objective_flags": bool(flags["rv_dominated"] and red),
    }


def git_frozen_state() -> dict[str, object]:
    frozen = ["PRE-REGISTRATION.md", "src/kinematics.py", "src/completeness.py", "src/run_hunt.py", "src/gaia_tap.py"]
    try:
        diff = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *frozen], cwd=ROOT, check=False)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, check=False, capture_output=True, text=True)
        head = subprocess.run(["git", "log", "-1", "--format=%H %cI"], cwd=ROOT, check=False, capture_output=True, text=True)
        remote = subprocess.run(
            ["git", "branch", "-r", "--contains", "HEAD"], cwd=ROOT, check=False, capture_output=True, text=True
        )
        return {
            "frozen_files_unmodified_vs_head": diff.returncode == 0,
            "head": head.stdout.strip(),
            "remote_branches_containing_head": [b.strip() for b in remote.stdout.splitlines() if b.strip()],
            "untracked_or_modified": [line.strip() for line in status.stdout.splitlines()],
        }
    except OSError as exc:
        return {"error": str(exc)}


def main() -> None:
    np.seterr(all="ignore")
    check_hashes()
    check_zero_point_receipts()

    v_esc_r0 = float(v_escape(np.array(R0_KPC), np.array(0.0)))
    v_circ_r0 = v_circular_midplane(R0_KPC)
    record(
        "potential_anchor_values",
        "PASS" if abs(v_esc_r0 - 553.6) < 0.1 and abs(v_circ_r0 - 228.3) < 0.1 else "FAIL",
        v_esc_r0_kms=round(v_esc_r0, 3),
        v_circ_r0_kms=round(v_circ_r0, 3),
        g_newton_derived=G_NEWTON,
        k_vt_derived=K_VT,
        sun_position_kpc=[round(float(x), 5) for x in FRAME_OFFSET],
    )

    a_raw = load_csv("data/dr4_channel_a_raw_candidates.csv")
    a_kin = load_csv("verify/dr4_channel_a_kinematics.csv")
    azp_raw = load_csv("data/dr4_channel_a_zp_raw_candidates.csv")
    azp_kin = load_csv("verify/dr4_channel_a_zp_kinematics.csv")
    azp_vet = load_csv("verify/dr4_channel_a_zp_vetted_survivors.csv")
    bzp_raw = load_csv("data/dr4_channel_b_zp_raw_candidates.csv")
    bzp_kin = load_csv("verify/dr4_channel_b_zp_kinematics.csv")
    bzp_vet = load_csv("verify/dr4_channel_b_zp_vetted_survivors.csv")
    forensic = load_json("verify/dr4_channel_b_zp_forensic_vet.json")
    sum_a = load_json("verify/dr4_channel_a_summary.json")
    sum_azp = load_json("verify/dr4_channel_a_zp_summary.json")
    sum_bzp = load_json("verify/dr4_channel_b_zp_summary.json")

    azp_impl = check_zp_csv("channel_a_zp", azp_raw, is_a=True)
    bzp_impl = check_zp_csv("channel_b_zp", bzp_raw, is_a=False)

    counts = {
        "channel_a_raw": {
            "raw_rows": len(a_raw),
            "nss": sum(1 for r in a_raw if r["nss_solution_type"]),
            "kinematics_rows": len(a_kin),
            "summary": [sum_a["raw_channel_a_hits"], sum_a["nss_two_body_excluded"], sum_a["evaluated_non_nss"]],
        },
        "channel_a_zp": {
            "raw_rows": len(azp_raw),
            "nss": sum(1 for r in azp_raw if r["nss_solution_type"]),
            "kinematics_rows": len(azp_kin),
            "summary": [sum_azp["raw_hits"], sum_azp["nss_two_body_excluded"], sum_azp["evaluated_non_nss"]],
        },
        "channel_b_zp": {
            "raw_rows": len(bzp_raw),
            "nss": sum(1 for r in bzp_raw if r["nss_solution_type"]),
            "kinematics_rows": len(bzp_kin),
            "summary": [sum_bzp["raw_hits"], sum_bzp["nss_two_body_excluded"], sum_bzp["evaluated_non_nss"]],
        },
    }
    counts_ok = all(
        [c["raw_rows"], c["nss"], c["kinematics_rows"]] == c["summary"] and c["raw_rows"] - c["nss"] == c["kinematics_rows"]
        for c in counts.values()
    )
    nss_leak = 0
    for raw_rows, kin_rows in ((a_raw, a_kin), (azp_raw, azp_kin), (bzp_raw, bzp_kin)):
        nss_ids = {int(r["source_id"]) for r in raw_rows if r["nss_solution_type"]}
        nss_leak += len(nss_ids & set(ids(kin_rows)))
    record("row_counts_and_nss_exclusion", "PASS" if counts_ok and nss_leak == 0 else "FAIL", counts=counts, nss_rows_leaking_into_kinematics=nss_leak)

    a_star = star_arrays(align(a_kin, a_raw), "parallax", use_rv=True)
    azp_star = star_arrays(align(azp_kin, azp_raw), "parallax_corr", use_rv=True)
    bzp_aligned = align(bzp_kin, bzp_raw)
    bzp_star = star_arrays(bzp_aligned, "parallax_corr", use_rv=False)
    bzp_star_6d = star_arrays(bzp_aligned, "parallax_corr", use_rv=True)

    mine_a = replay(a_star)
    mine_azp = replay(azp_star)
    mine_bzp = replay(bzp_star)
    cmp_a = compare_to_csv("channel_a_raw", a_kin, mine_a)
    cmp_azp = compare_to_csv("channel_a_zp", azp_kin, mine_azp)
    cmp_bzp = compare_to_csv("channel_b_zp", bzp_kin, mine_bzp)

    sys.path.insert(0, str(ROOT))
    from src.completeness import SelectionCuts
    from src.kinematics import SourceAstrometry, evaluate_source_kinematics

    def pipeline_eval(star: dict[str, np.ndarray], i: int, sid: int) -> tuple[float, float, float, float]:
        rv = None if math.isnan(star["rv"][i]) else float(star["rv"][i])
        rv_err = None if rv is None or math.isnan(star["rv_err"][i]) else float(star["rv_err"][i])
        res = evaluate_source_kinematics(
            SourceAstrometry(
                source_id=sid,
                ra_deg=float(star["ra"][i]),
                dec_deg=float(star["dec"][i]),
                parallax_mas=float(star["plx"][i]),
                parallax_error_mas=float(star["plx_err"][i]),
                pmra_mas_yr=float(star["pmra"][i]),
                pmra_error_mas_yr=float(star["pmra_err"][i]),
                pmdec_mas_yr=float(star["pmdec"][i]),
                pmdec_error_mas_yr=float(star["pmdec_err"][i]),
                radial_velocity_kms=rv,
                radial_velocity_error_kms=rv_err,
            )
        )
        return res.p_unbound, res.p_unbound_monari, res.v_gc_kms, res.v_esc_kms

    cross = {"stars": 0, "max_abs_dp_vs_csv": 0.0, "max_abs_dp_vs_independent": 0.0, "max_abs_dv_gc_vs_independent_kms": 0.0, "max_abs_dv_esc_vs_independent_kms": 0.0}
    sampler = np.random.default_rng(ALT_SEED)
    for kin_rows, star, mine in ((azp_kin, azp_star, mine_azp), (bzp_kin, bzp_star, mine_bzp), (a_kin, a_star, mine_a)):
        p_csv = num(kin_rows, "p_unbound")
        surv = np.flatnonzero(p_csv >= P_MIN)[:25]
        extra = sampler.choice(len(kin_rows), size=min(40, len(kin_rows)), replace=False)
        for i in sorted(set(surv.tolist()) | set(extra.tolist())):
            p, pm, vg, ve = pipeline_eval(star, i, int(kin_rows[i]["source_id"]))
            cross["stars"] += 1
            cross["max_abs_dp_vs_csv"] = max(cross["max_abs_dp_vs_csv"], abs(p - p_csv[i]), abs(pm - float(kin_rows[i]["p_unbound_monari"])))
            cross["max_abs_dp_vs_independent"] = max(cross["max_abs_dp_vs_independent"], abs(p - mine["p_unbound"][i]), abs(pm - mine["p_monari"][i]))
            cross["max_abs_dv_gc_vs_independent_kms"] = max(cross["max_abs_dv_gc_vs_independent_kms"], abs(vg - mine["v_gc"][i]))
            cross["max_abs_dv_esc_vs_independent_kms"] = max(cross["max_abs_dv_esc_vs_independent_kms"], abs(ve - mine["v_esc"][i]))
    cross = {k: (r6(v) if isinstance(v, float) else v) for k, v in cross.items()}
    record(
        "cross_check_src_kinematics",
        "PASS" if cross["max_abs_dp_vs_csv"] < 1e-9 and cross["max_abs_dp_vs_independent"] <= 0.005 else "FAIL",
        **cross,
        note="src/kinematics.py re-run with the frozen seed reproduces the CSV; the independent numpy frame agrees within the stated deltas.",
    )

    azp_p = num(azp_kin, "p_unbound")
    azp_surv_idx = np.flatnonzero(azp_p >= P_MIN)
    azp_surv_ids = [int(azp_kin[i]["source_id"]) for i in azp_surv_idx]
    vet_ids_a = ids(azp_vet)
    a_rows = []
    for row in azp_vet:
        entry = rvs_flags(row)
        i = next(j for j in azp_surv_idx if int(azp_kin[j]["source_id"]) == entry["source_id"])
        entry["independent_p_unbound"] = r6(mine_azp["p_unbound"][i])
        entry["independent_p_monari"] = r6(mine_azp["p_monari"][i])
        entry["independent_v_gc_kms"] = round(float(mine_azp["v_gc"][i]), 2)
        entry["independent_v_gc_min_over_rv_kms"] = round(float(mine_azp["v_gc_min"][i]), 2)
        entry["independent_p_unbound_min_over_rv"] = r6(mine_azp["p_unbound_min"][i])
        entry["passes_preregistered_raw_poe_ge_5"] = entry["parallax_over_error_raw"] >= 5.0
        a_rows.append(entry)
    rvs_fp = [e for e in a_rows if e["rvs_false_positive_by_objective_flags"]]
    marginal = [e for e in a_rows if not e["rvs_false_positive_by_objective_flags"] and e["p_unbound_monari"] < P_MIN]
    fp_epoch_consistent = [e["source_id"] for e in rvs_fp if e["flags"]["epoch_median_consistent_with_rv"]]
    a_ok = (
        len(azp_surv_ids) == 9
        and sorted(azp_surv_ids) == sorted(vet_ids_a)
        and len(rvs_fp) == 7
        and len(marginal) == 2
        and all(e["p_unbound"] >= P_STRONG for e in rvs_fp)
        and all(e["p_unbound"] < P_STRONG for e in marginal)
    )
    record(
        "channel_a_zp_survivors_9_equals_7_rvs_fp_plus_2_marginal",
        "PASS" if a_ok else "FAIL",
        survivors=len(azp_surv_ids),
        rvs_false_positive_count=len(rvs_fp),
        marginal_giant_count=len(marginal),
        marginal_giant_ids=[e["source_id"] for e in marginal],
        marginal_giant_p_monari=[e["p_unbound_monari"] for e in marginal],
        rvs_fp_with_epoch_rvs_consistent_with_extreme_rv=fp_epoch_consistent,
        rvs_fp_min_over_rv_p_unbound=[e["independent_p_unbound_min_over_rv"] for e in rvs_fp],
        caveat="The 7 are dismissed by RVS diagnostics that are not in the pre-registered vetting list; those listed as epoch-consistent are rejected on template mismatch and RV dominance only.",
        rows=a_rows,
    )

    bzp_p = num(bzp_kin, "p_unbound")
    bzp_m = num(bzp_kin, "p_unbound_monari")
    b_surv_idx = np.flatnonzero(bzp_p >= P_MIN)
    b_surv_ids = [int(bzp_kin[i]["source_id"]) for i in b_surv_idx]
    top3 = [int(bzp_kin[i]["source_id"]) for i in range(3)]
    d6_ok = (
        set(top3) == set(D6_IDS.values())
        and all(bzp_p[i] == 1.0 and bzp_m[i] == 1.0 for i in range(3))
        and all(mine_bzp["p_unbound"][i] == 1.0 and mine_bzp["p_monari"][i] == 1.0 for i in range(3))
    )
    d6_rows = []
    for i in range(3):
        raw = bzp_aligned[i]
        d6_rows.append(
            {
                "source_id": top3[i],
                "name": next(k for k, v in D6_IDS.items() if v == top3[i]),
                "csv_p_unbound": bzp_p[i],
                "csv_p_monari": bzp_m[i],
                "independent_p_unbound": r6(mine_bzp["p_unbound"][i]),
                "independent_p_monari": r6(mine_bzp["p_monari"][i]),
                "independent_v_gc_kms": round(float(mine_bzp["v_gc"][i]), 1),
                "independent_v_gc_min_over_rv_kms": round(float(mine_bzp["v_gc_min"][i]), 1),
                "independent_p_unbound_min_over_rv": r6(mine_bzp["p_unbound_min"][i]),
                "parallax_over_error_raw": round(float(raw["parallax_over_error"]), 3),
                "parallax_over_error_corr": round(float(raw["parallax_over_error_corr"]), 3),
                "passes_preregistered_raw_poe_ge_5": float(raw["parallax_over_error"]) >= 5.0,
            }
        )
    record(
        "d6_trio_recovered_as_top3_channel_b_zp",
        "PASS" if d6_ok else "FAIL",
        top3_order=top3,
        rows=d6_rows,
        caveat="D6-3 has raw parallax_over_error below 5; it is recovered only because the cut was moved to the ZP-corrected parallax.",
    )

    forensic_by_id = {int(f["source_id"]): f for f in forensic}
    surv_star = subset(bzp_star, b_surv_idx)
    surv_star_6d = subset(bzp_star_6d, b_surv_idx)
    rv0 = replay(surv_star)
    six_d = replay(surv_star_6d)
    r_hat, east, north = sky_basis(surv_star["ra"], surv_star["dec"])
    nominal_d = 1.0 / surv_star["plx"]
    nominal_v0 = K_VT * nominal_d[:, None] * (surv_star["pmra"][:, None] * east + surv_star["pmdec"][:, None] * north) + V_SUN_KMS
    nominal_rv_min = -(nominal_v0 * r_hat).sum(axis=1)
    fixed_rv = replay(with_overrides(surv_star, rv=nominal_rv_min, rv_err=np.zeros_like(nominal_rv_min)))
    alt = replay(surv_star, seed=ALT_SEED, n_draws=ALT_DRAWS, block=20)
    shifted = replay(with_overrides(surv_star, plx=surv_star["plx"] + 0.010))
    shifted_6d = replay(with_overrides(surv_star_6d, plx=surv_star_6d["plx"] + 0.010))

    bj_geo = np.full(len(b_surv_idx), math.nan)
    bj_photogeo = np.full(len(b_surv_idx), math.nan)
    for k, sid in enumerate(b_surv_ids):
        parts = str(forensic_by_id[sid].get("bj21") or "").split()
        if len(parts) >= 3:
            bj_geo[k] = float(parts[1]) / 1000.0
            bj_photogeo[k] = float(parts[2]) / 1000.0
    bj_rv0 = replay(surv_star, fixed_distance_kpc=bj_photogeo)
    bj_6d = replay(surv_star_6d, fixed_distance_kpc=bj_photogeo)
    bj_geo_rv0 = replay(surv_star, fixed_distance_kpc=bj_geo)
    bj_scan = []
    novel_mask = np.array([sid not in D6_IDS.values() for sid in b_surv_ids])
    rv_mask = ~np.isnan(surv_star_6d["rv"])
    for frac in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30):
        scan_rv0 = replay(surv_star, fixed_distance_kpc=bj_photogeo, distance_frac_sigma=frac)
        scan_6d = replay(surv_star_6d, fixed_distance_kpc=bj_photogeo, distance_frac_sigma=frac)
        scan_lb = np.where(rv_mask, scan_6d["p_unbound"], scan_rv0["p_unbound_min"])
        bj_scan.append(
            {
                "assumed_fractional_distance_sigma": frac,
                "novel_ge_080_rv0": int(((scan_rv0["p_unbound"] >= P_MIN) & novel_mask).sum()),
                "novel_ge_080_lower_bound_or_6d": int(((scan_lb >= P_MIN) & novel_mask).sum()),
            }
        )
    bj_stored_keys = sorted({k for f in forensic for k in f if "bj" in k.lower() and k != "bj21"})

    b_rows = []
    max_forensic_dp = 0.0
    for k, i in enumerate(b_surv_idx):
        sid = b_surv_ids[k]
        raw = bzp_aligned[i]
        f = forensic_by_id[sid]
        has_rv = not math.isnan(surv_star_6d["rv"][k])
        p_combined = float(six_d["p_unbound"][k]) if has_rv else float(rv0["p_unbound_min"][k])
        p_combined_fixed = float(six_d["p_unbound"][k]) if has_rv else float(fixed_rv["p_unbound"][k])
        p_bj = float(bj_6d["p_unbound"][k]) if has_rv else float(bj_rv0["p_unbound_min"][k])
        max_forensic_dp = max(
            max_forensic_dp,
            abs(float(f["p_unb_rv0"]) - float(rv0["p_unbound"][k])),
            abs(float(f["p_unbound_true_lb"]) - p_combined_fixed),
        )
        b_rows.append(
            {
                "rank": int(f["rank"]),
                "source_id": sid,
                "known_d6": sid in D6_IDS.values(),
                "G": round(float(raw["phot_g_mean_mag"]), 3),
                "bp_rp": round(float(raw["bp_rp"]), 3),
                "parallax_raw_mas": r6(float(raw["parallax"])),
                "parallax_corr_mas": r6(float(raw["parallax_corr"])),
                "bias_fraction_of_parallax_corr": round(-float(raw["tentative_parallax_bias"]) / float(raw["parallax_corr"]), 3),
                "parallax_over_error_raw": round(float(raw["parallax_over_error"]), 3),
                "parallax_over_error_corr": round(float(raw["parallax_over_error_corr"]), 3),
                "passes_preregistered_raw_poe_ge_5": float(raw["parallax_over_error"]) >= 5.0,
                "pmra": r6(float(raw["pmra"])),
                "pmdec": r6(float(raw["pmdec"])),
                "radial_velocity": None if not has_rv else round(float(surv_star_6d["rv"][k]), 2),
                "csv_p_unbound": bzp_p[i],
                "csv_p_monari": bzp_m[i],
                "independent_p_unbound_rv0": r6(rv0["p_unbound"][k]),
                "independent_p_monari_rv0": r6(rv0["p_monari"][k]),
                "independent_v_gc_rv0_kms": round(float(rv0["v_gc"][k]), 1),
                "independent_rv_at_min_kms": round(float(rv0["rv_at_min"][k]), 1),
                "independent_v_gc_min_over_rv_kms": round(float(rv0["v_gc_min"][k]), 1),
                "independent_p_unbound_min_over_rv_per_draw": r6(rv0["p_unbound_min"][k]),
                "independent_p_monari_min_over_rv_per_draw": r6(rv0["p_monari_min"][k]),
                "independent_p_unbound_fixed_nominal_rv_min": r6(fixed_rv["p_unbound"][k]),
                "independent_p_unbound_6d": r6(six_d["p_unbound"][k]) if has_rv else None,
                "independent_p_monari_6d": r6(six_d["p_monari"][k]) if has_rv else None,
                "independent_p_lower_bound_or_6d": r6(p_combined),
                "forensic_p_unb_rv0": f["p_unb_rv0"],
                "forensic_rv_min_vgc_kms": f["rv_min_vgc_kms"],
                "forensic_vgc_true_lower_bound": f["vgc_true_lower_bound"],
                "forensic_p_unbound_true_lb": f["p_unbound_true_lb"],
                "forensic_p_unb_6d": f.get("p_unb_6d"),
                "alt_seed_50000_p_unbound_rv0": r6(alt["p_unbound"][k]),
                "p_unbound_rv0_if_zp_plus_0p010_mas": r6(shifted["p_unbound"][k]),
                "p_lower_bound_or_6d_if_zp_plus_0p010_mas": r6(shifted_6d["p_unbound"][k] if has_rv else shifted["p_unbound_min"][k]),
                "inverse_parallax_distance_kpc": round(float(nominal_d[k]), 3),
                "bj21_geo_kpc": None if math.isnan(bj_geo[k]) else round(float(bj_geo[k]), 3),
                "bj21_photogeo_kpc": None if math.isnan(bj_photogeo[k]) else round(float(bj_photogeo[k]), 3),
                "p_unbound_bj21_photogeo_rv0": r6(bj_rv0["p_unbound"][k]),
                "p_unbound_bj21_photogeo_lower_bound_or_6d": r6(p_bj),
                "p_unbound_bj21_geo_rv0": r6(bj_geo_rv0["p_unbound"][k]),
                "v_gc_bj21_photogeo_rv0_kms": round(float(bj_rv0["v_gc"][k]), 1),
                "v_esc_bj21_photogeo_kms": round(float(bj_rv0["v_esc"][k]), 1),
                "simbad": f.get("simbad"),
                "ipd_frac_multi_peak": int(float(raw["ipd_frac_multi_peak"])),
                "blended": int(float(raw["blended"])),
            }
        )
    novel = [r for r in b_rows if not r["known_d6"]]
    novel_p = [r["csv_p_unbound"] for r in novel]
    n_lb = sum(1 for r in novel if r["independent_p_lower_bound_or_6d"] >= P_MIN)
    n_lb_forensic = sum(1 for r in novel if r["forensic_p_unbound_true_lb"] >= P_MIN)
    n_lb_fixed = sum(1 for r in novel if (r["independent_p_unbound_6d"] if r["independent_p_unbound_6d"] is not None else r["independent_p_unbound_fixed_nominal_rv_min"]) >= P_MIN)
    n_pure_lb = sum(1 for r in novel if r["independent_p_unbound_min_over_rv_per_draw"] >= P_MIN)
    n_bj_rv0 = sum(1 for r in novel if r["p_unbound_bj21_photogeo_rv0"] >= P_MIN)
    n_bj_lb = sum(1 for r in novel if r["p_unbound_bj21_photogeo_lower_bound_or_6d"] >= P_MIN)
    n_bj_geo = sum(1 for r in novel if r["p_unbound_bj21_geo_rv0"] >= P_MIN)
    n_raw_poe = sum(1 for r in novel if r["passes_preregistered_raw_poe_ge_5"])
    n_monari = sum(1 for r in novel if r["csv_p_monari"] >= P_MIN)
    n_shift = sum(1 for r in novel if r["p_unbound_rv0_if_zp_plus_0p010_mas"] >= P_MIN)
    n_shift_lb = sum(1 for r in novel if r["p_lower_bound_or_6d_if_zp_plus_0p010_mas"] >= P_MIN)
    n_alt = sum(1 for r in novel if r["alt_seed_50000_p_unbound_rv0"] >= P_MIN)

    counts_ok = (
        len(b_surv_ids) == 20
        and sorted(b_surv_ids) == sorted(ids(bzp_vet))
        and sorted(b_surv_ids) == sorted(forensic_by_id)
        and len(novel) == 17
        and abs(min(novel_p) - 0.821) <= 0.0006
        and abs(max(novel_p) - 0.935) <= 0.0006
    )
    record(
        "channel_b_zp_survivors_20_equals_3_d6_plus_17_novel",
        "PASS" if counts_ok else "FAIL",
        survivors=len(b_surv_ids),
        novel=len(novel),
        novel_p_unbound_min=min(novel_p),
        novel_p_unbound_max=max(novel_p),
        novel_with_p_monari_ge_080=n_monari,
        novel_passing_preregistered_raw_poe_ge_5=n_raw_poe,
        novel_parallax_over_error_corr_range=[min(r["parallax_over_error_corr"] for r in novel), max(r["parallax_over_error_corr"] for r in novel)],
        novel_bias_fraction_of_parallax_corr_range=[min(r["bias_fraction_of_parallax_corr"] for r in novel), max(r["bias_fraction_of_parallax_corr"] for r in novel)],
        novel_ge_080_with_alt_seed_50000_draws=n_alt,
        novel_ge_080_if_zp_plus_0p010_mas_rv0=n_shift,
        novel_ge_080_if_zp_plus_0p010_mas_lower_bound_or_6d=n_shift_lb,
        survivors_ipd_frac_multi_peak_max=max(r["ipd_frac_multi_peak"] for r in b_rows),
        survivors_blended_max=max(r["blended"] for r in b_rows),
        novel_with_any_simbad_match=sum(1 for r in novel if r["simbad"]),
        overlap_with_channel_a_zp_survivors=sorted(set(b_surv_ids) & set(azp_surv_ids)),
        rows=b_rows,
    )
    record(
        "channel_b_zp_15_of_17_stay_ge_080_under_rv_lower_bound_or_6d",
        "PASS" if n_lb == 15 and n_lb_forensic == 15 and max_forensic_dp <= 0.005 else "FAIL",
        independent_count_per_draw_minimum_or_6d=n_lb,
        independent_count_fixed_nominal_rv_min_or_6d=n_lb_fixed,
        forensic_count=n_lb_forensic,
        independent_count_pure_rv_agnostic_minimum_all_17=n_pure_lb,
        max_abs_dp_vs_forensic_json=r6(max_forensic_dp),
        dropouts=[r["source_id"] for r in novel if r["independent_p_lower_bound_or_6d"] < P_MIN],
        caveat="The 15 mixes two definitions: measured Gaia RV for stars that have one, RV-minimised bound for the rest. The pure RV-agnostic bound on all 17 is reported separately.",
    )
    record(
        "channel_b_zp_4_of_17_stay_ge_080_under_bj21_photogeo",
        "PASS" if bj_stored_keys and 4 in (n_bj_rv0, n_bj_lb) else "UNVERIFIED",
        claimed_count=4,
        reproducible_from_disk=bool(bj_stored_keys),
        count_scan_with_assumed_distance_uncertainty=bj_scan,
        count_rv0_at_fixed_bj21_photogeo=n_bj_rv0,
        count_lower_bound_or_6d_at_fixed_bj21_photogeo=n_bj_lb,
        count_rv0_at_fixed_bj21_geo=n_bj_geo,
        ids_rv0=[r["source_id"] for r in novel if r["p_unbound_bj21_photogeo_rv0"] >= P_MIN],
        ids_lower_bound_or_6d=[r["source_id"] for r in novel if r["p_unbound_bj21_photogeo_lower_bound_or_6d"] >= P_MIN],
        forensic_json_keys_storing_a_bj21_probability=bj_stored_keys,
        caveat="The forensic JSON stores only BJ21 median distances (no interval, no p-value), so this count is my recomputation at fixed median distance with DR4 proper-motion errors. BJ21 is DR3-based.",
    )

    a_strong = [int(azp_kin[i]["source_id"]) for i in np.flatnonzero(azp_p >= P_STRONG)]
    b_strong = [int(bzp_kin[i]["source_id"]) for i in np.flatnonzero(bzp_p >= P_STRONG)]
    a_strong_mine = int((mine_azp["p_unbound"] >= P_STRONG).sum())
    b_strong_mine = int((mine_bzp["p_unbound"] >= P_STRONG).sum())
    fp_ids = {e["source_id"] for e in rvs_fp}
    unexplained = [s for s in a_strong if s not in fp_ids] + [s for s in b_strong if s not in D6_IDS.values()]
    record(
        "zero_novel_p_unbound_ge_095",
        "PASS" if not unexplained and a_strong_mine == len(a_strong) and b_strong_mine == len(b_strong) else "FAIL",
        channel_b_zp_p_ge_095=b_strong,
        channel_a_zp_p_ge_095=a_strong,
        independent_counts=[a_strong_mine, b_strong_mine],
        unexplained_ids=unexplained,
        caveat="Channel B-ZP holds unconditionally (only the 3 D6 stars). Channel A-ZP has 7 stars at p=1.000; the statement holds only if all 7 are accepted as RVS artefacts.",
    )

    record(
        "channel_b_zp_p_unbound_histogram",
        "PASS" if len(bzp_kin) == 1832 and cmp_bzp["max_abs_dp_unbound"] <= 0.005 else "FAIL",
        stars=len(bzp_kin),
        csv_histogram=histogram(bzp_p),
        independent_histogram=histogram(mine_bzp["p_unbound"]),
        csv_ge_050=int((bzp_p >= 0.5).sum()),
        csv_ge_080=int((bzp_p >= P_MIN).sum()),
        csv_ge_095=int((bzp_p >= P_STRONG).sum()),
        csv_eq_1=int((bzp_p == 1.0).sum()),
        csv_eq_0=int((bzp_p == 0.0).sum()),
        csv_median=r6(np.median(bzp_p)),
        median_parallax_over_error_corr=round(float(np.median(num(bzp_aligned, "parallax_over_error_corr"))), 3),
        fraction_with_parallax_over_error_corr_lt_10=round(float((num(bzp_aligned, "parallax_over_error_corr") < 10).mean()), 4),
    )

    a_p = num(a_kin, "p_unbound")
    a_surv = {int(a_kin[i]["source_id"]) for i in np.flatnonzero(a_p >= P_MIN)}
    azp_p_by_id = {int(r["source_id"]): float(r["p_unbound"]) for r in azp_kin}
    azp_raw_ids = set(ids(azp_raw))
    a_raw_by_id = {int(r["source_id"]): r for r in a_raw}
    surv_plx = np.array([float(a_raw_by_id[s]["parallax"]) for s in a_surv])
    surv_bias = np.array([float(a_raw_by_id[s]["tentative_parallax_bias"] or "nan") for s in a_surv])
    a_raw_poe = num(a_raw, "parallax_over_error")
    raw_cut_violations = int(
        np.sum(~(num(a_raw, "parallax") > 0))
        + np.sum(~(a_raw_poe >= 5.0))
        + np.sum(~(num(a_raw, "ruwe") < 1.4))
        + np.sum(~(num(a_raw, "ipd_gof_harmonic_amplitude") < 0.10))
        + np.sum(~(num(a_raw, "radial_velocity_error") <= 15.0))
        + np.sum(~(num(a_raw, "rv_nb_transits") >= 5))
        + np.sum(~(num(a_raw, "rv_expected_sig_to_noise") >= 5.0))
        + np.sum(~(num(a_raw, "v_helio_kms") >= 400.0))
        + sum(1 for r in a_raw if r["unreliable_astrometry"] != "False")
    )
    raw_a_detail = {
        "raw_rows": len(a_raw),
        "preregistered_cut_violations_in_raw_csv": raw_cut_violations,
        "survivors_p_ge_080_csv": len(a_surv),
        "survivors_p_ge_080_independent": cmp_a["survivors_independent_p_ge_080"],
        "survivors_p_ge_095_csv": int((a_p >= P_STRONG).sum()),
        "survivors_monari_ge_080_csv": int((num(a_kin, "p_unbound_monari") >= P_MIN).sum()),
        "summary_survivors": [sum_a["survivors_p_unbound_ge_080"], sum_a["survivors_monari_ge_080"]],
        "raw_survivors_still_in_channel_a_zp_selection": len(a_surv & azp_raw_ids),
        "raw_survivors_evaluated_in_a_zp": len(a_surv & set(azp_p_by_id)),
        "raw_survivors_with_a_zp_p_ge_080": sum(1 for s in a_surv if azp_p_by_id.get(s, 0.0) >= P_MIN),
        "a_zp_survivors_absent_from_raw_channel_a": sorted(set(azp_surv_ids) - set(ids(a_raw))),
        "raw_survivor_median_parallax_mas": r6(np.median(surv_plx)),
        "raw_survivor_median_abs_bias_over_parallax": round(float(np.nanmedian(-surv_bias / surv_plx)), 3),
    }
    record(
        "preregistered_raw_channel_a_replayed",
        "PASS" if raw_cut_violations == 0 and len(a_surv) == sum_a["survivors_p_unbound_ge_080"] else "FAIL",
        **raw_a_detail,
    )

    prereg = (ROOT / "PRE-REGISTRATION.md").read_text(encoding="utf-8")
    cuts_section = prereg.split("3. Frozen Selection Cuts")[1].split("4. Live Gaia DR3 Positive")[0]
    cuts = SelectionCuts()
    frozen_ok = (
        cuts.min_parallax_over_error == 5.0
        and cuts.max_ruwe == 1.4
        and cuts.max_ipd_gof_harmonic_amplitude == 0.10
        and cuts.max_rv_error_kms == 15.0
        and cuts.min_rv_nb_transits == 5
        and cuts.min_rv_snr == 5.0
        and cuts.channel_a_min_helio_speed_kms == 400.0
        and cuts.channel_b_min_vtan_kms == 650.0
        and cuts.min_p_unbound == 0.80
    )
    raw_b_exists = (DATA / "dr4_channel_b_raw_candidates.csv").exists()
    datalink_dir = DATA / "raw" / "dr4_day1"
    datalink_files = sorted(p.name for p in datalink_dir.iterdir()) if datalink_dir.exists() else []
    union_ids = set(azp_surv_ids) | set(b_surv_ids)
    survivors_raw_poe_fail = sorted(
        {e["source_id"] for e in a_rows if not e["passes_preregistered_raw_poe_ge_5"]}
        | {r["source_id"] for r in b_rows if not r["passes_preregistered_raw_poe_ge_5"]}
    )
    deviations = [
        {
            "id": "D1_zp_correction_not_preregistered",
            "severity": "major",
            "fact": "Section 3 of PRE-REGISTRATION.md never mentions a zero-point correction; frozen cuts use raw parallax and raw parallax_over_error.",
            "tentative_parallax_bias_mentions_in_section_3": cuts_section.count("tentative_parallax_bias"),
        },
        {
            "id": "D2_parallax_over_error_cut_relaxed_post_hoc",
            "severity": "major",
            "fact": "ZP channels cut on (parallax - bias)/parallax_error >= 5. Bias is negative for every row, so this admits stars the frozen raw cut rejects.",
            "channel_a_zp_rows_failing_raw_cut": azp_impl["rows_failing_preregistered_raw_poe_ge_5"],
            "channel_a_zp_rows": azp_impl["rows"],
            "channel_b_zp_rows_failing_raw_cut": bzp_impl["rows_failing_preregistered_raw_poe_ge_5"],
            "channel_b_zp_rows": bzp_impl["rows"],
            "unique_zp_survivors": len(union_ids),
            "zp_survivors_failing_raw_cut": survivors_raw_poe_fail,
            "novel_b_zp_survivors_passing_raw_cut": n_raw_poe,
        },
        {
            "id": "D3_preregistered_raw_channel_b_missing",
            "severity": "major",
            "fact": "No raw (uncorrected) Channel B output exists on disk; only Channel B-ZP was run or kept.",
            "data_dr4_channel_b_raw_candidates_csv_exists": raw_b_exists,
        },
        {
            "id": "D4_raw_channel_a_result_superseded",
            "severity": "major",
            "fact": "The pre-registered Channel A produced thousands of p_unbound >= 0.80 survivors; these were not vetted per section 3.4 but replaced by the A-ZP analysis.",
            "raw_channel_a_survivors": len(a_surv),
            "of_which_survive_a_zp": raw_a_detail["raw_survivors_with_a_zp_p_ge_080"],
        },
        {
            "id": "D5_section_3_4_vetting_incomplete",
            "severity": "moderate",
            "fact": "No DataLink epoch_astrometry products on disk (only the has_epoch_astrometry flag); no cross-match against the 149 DR3 candidates of A&A aa54784-25 on disk; SIMBAD results exist only for Channel B-ZP.",
            "files_in_data_raw_dr4_day1": datalink_files,
        },
        {
            "id": "D6_access_path_changed",
            "severity": "minor",
            "fact": "Pre-registration specifies ESA TAP ADQL with a per-download SHA-256 manifest; execution used bulk CDN parquet through untracked src/cdn_sweep*.py with duckdb, which is not declared in pyproject.toml. No parquet shard hashes were recorded.",
        },
        {
            "id": "D7_rv0_is_not_a_lower_bound",
            "severity": "minor",
            "fact": "Section 3.2 calls RV=0 a lower bound on total speed; in the Galactocentric frame it is not. The forensic vet adds the correct RV-minimised bound.",
            "novel_b_zp_ge_080_under_pure_rv_minimised_bound": n_pure_lb,
        },
    ]
    quasar_receipt_utc = datetime.fromisoformat(load_json("verify/dr4_quasar_bias_receipt.json")["executed_utc"])
    timeline = {"quasar_bias_receipt_written_utc": quasar_receipt_utc.isoformat()}
    for name, summary in (("channel_a_raw", sum_a), ("channel_a_zp", sum_azp), ("channel_b_zp", sum_bzp)):
        end = datetime.fromisoformat(summary["executed_utc"])
        start = end.timestamp() - float(summary["elapsed_seconds"])
        timeline[f"{name}_started_utc"] = datetime.fromtimestamp(start, tz=timezone.utc).isoformat()
        timeline[f"{name}_finished_utc"] = end.isoformat()
    a_zp_start = datetime.fromisoformat(timeline["channel_a_zp_started_utc"])
    b_zp_start = datetime.fromisoformat(timeline["channel_b_zp_started_utc"])
    a_raw_end = datetime.fromisoformat(timeline["channel_a_raw_finished_utc"])
    deviations.append(
        {
            "id": "D8_zp_introduced_after_seeing_raw_result",
            "severity": "moderate",
            "fact": "The ZP sweeps started after raw Channel A finished and before the quasar sign-validation receipt was written.",
            "timeline": timeline,
            "zp_sweeps_started_after_raw_a_finished": a_zp_start > a_raw_end and b_zp_start > a_raw_end,
            "zp_sweeps_started_before_quasar_receipt": a_zp_start < quasar_receipt_utc and b_zp_start < quasar_receipt_utc,
        }
    )
    git_state = git_frozen_state()
    record(
        "preregistration_frozen_code_and_thresholds_unchanged",
        "PASS" if frozen_ok and git_state.get("frozen_files_unmodified_vs_head") else "FAIL",
        selection_cuts=cuts.to_dict(),
        git=git_state,
        executed_utc={"channel_a": sum_a["executed_utc"], "channel_a_zp": sum_azp["executed_utc"], "channel_b_zp": sum_bzp["executed_utc"]},
        note="ruwe, rv_nb_transits and p_unbound thresholds are unchanged in every channel.",
    )
    labels = [sorted({r["label"].rsplit("_", 1)[0] for r in rows}) for rows in (a_kin, azp_kin, bzp_kin)]
    raw_a_uses_raw_parallax = "parallax_corr" not in a_kin[0] and bool(
        np.array_equal(num(a_kin, "parallax"), a_star["plx"])
    )
    zp_use_corrected = bool(
        np.array_equal(num(azp_kin, "parallax_corr"), azp_star["plx"])
        and np.array_equal(num(bzp_kin, "parallax_corr"), bzp_star["plx"])
    )
    separated = (
        raw_a_uses_raw_parallax
        and zp_use_corrected
        and all(len(group) == 1 for group in labels)
        and len({group[0] for group in labels}) == 3
    )
    record(
        "preregistration_channel_separation",
        "PASS" if separated else "FAIL",
        labels=labels,
        raw_channel_a_kinematics_use_uncorrected_parallax=raw_a_uses_raw_parallax,
        zp_channels_kinematics_use_corrected_parallax=zp_use_corrected,
        note="Raw Channel A and the ZP channels live in separate, separately hashed files with distinct labels; the all-row replay reproduces each only with its own parallax definition.",
    )
    record("preregistration_compliance_deviations", "FAIL", deviations=deviations)

    hard_fail = [c["check"] for c in CHECKS if c["status"] == "FAIL"]
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "script": "replay/blind_replay.py",
        "method": {
            "frame": "numpy only: x toward Sgr A* (ICRS 266.4051, -28.936175), z from IAU north Galactic pole orthogonalised against x, tilt by asin(z_sun/R0), solar velocity added",
            "potential": "Hernquist bulge + Miyamoto-Nagai disk + NFW halo, escape to infinity",
            "monte_carlo": f"{N_DRAWS} draws, seed {SEED}, same draw order as the frozen pipeline; alt check {ALT_DRAWS} draws seed {ALT_SEED}",
            "rv_lower_bound": "per-draw analytic minimum of |v_gc| over heliocentric RV",
        },
        "summary": {
            "checks": len(CHECKS),
            "pass": sum(1 for c in CHECKS if c["status"] == "PASS"),
            "fail": len(hard_fail),
            "unverified": [c["check"] for c in CHECKS if c["status"] == "UNVERIFIED"],
            "failed_checks": hard_fail,
        },
        "checks": CHECKS,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")

    for c in CHECKS:
        print(f"[{c['status']}] {c['check']}")
    print(f"report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
