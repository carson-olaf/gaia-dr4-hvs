"""Official ESA Gaia DR4 CDN77 Parquet streaming sweep for Channel A HVS discovery."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
import urllib.request

import duckdb

from src.completeness import SelectionCuts
from src.gaia_tap import sha256_file
from src.kinematics import (
    DEFAULT_MC_SAMPLES,
    DEFAULT_MC_SEED,
    evaluate_source_kinematics,
    source_from_gaia_csv_row,
)


CDN_BASE = "https://cdn.gea.esac.esa.int/Gaia/gdr4"
RV_INDEX_URL = f"{CDN_BASE}/GaiaSourceWithRv/_data_file_sizes.txt"
NSS_INDEX_URL = f"{CDN_BASE}/Non-single_stars/NssTwoBodyOrbit/_data_file_sizes.txt"

SELECTED_COLUMNS: tuple[str, ...] = (
    "source_id",
    "ra",
    "dec",
    "parallax",
    "parallax_error",
    "parallax_over_error",
    "tentative_parallax_bias",
    "pmra",
    "pmra_error",
    "pmdec",
    "pmdec_error",
    "parallax_pmra_corr",
    "parallax_pmdec_corr",
    "pmra_pmdec_corr",
    "radial_velocity",
    "radial_velocity_error",
    "radial_velocity_origin",
    "rv_nb_transits",
    "rv_expected_sig_to_noise",
    "rv_renormalised_gof",
    "rv_single_outlier_probability",
    "rv_assumed_sb2",
    "fraction_double_lined",
    "fraction_emission_lines",
    "rvs_spec_sig_to_noise",
    "phot_g_mean_mag",
    "bp_rp",
    "grvs_mag",
    "ruwe",
    "ipd_gof_harmonic_amplitude",
    "ipd_frac_multi_peak",
    "unreliable_astrometry",
    "blended",
    "astrometric_sigma5d_max",
    "astrometric_params",
)


_thread_local = threading.local()


def _get_duckdb_conn() -> duckdb.DuckDBPyConnection:
    conn = getattr(_thread_local, "conn", None)
    if conn is None:
        conn = duckdb.connect()
        conn.execute("SET threads = 1;")
        conn.execute("LOAD httpfs;")
        _thread_local.conn = conn
    return conn


def fetch_shard_list(index_url: str) -> list[str]:
    req = urllib.request.Request(index_url, headers={"User-Agent": "gaia-dr4-hvs/0.2"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode("utf-8")
    paths: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        rel = line.split("\t")[0].strip()
        if rel.startswith("./"):
            rel = rel[2:]
        paths.append(rel)
    return paths


def build_channel_a_parquet_sql(url: str, cuts: SelectionCuts) -> str:
    cols = ", ".join(SELECTED_COLUMNS)
    vtan = "4.740470463533349 * SQRT(pmra * pmra + pmdec * pmdec) / parallax"
    return f"""
        SELECT
            {cols},
            ({vtan}) AS v_tan_kms,
            SQRT(({vtan}) * ({vtan}) + radial_velocity * radial_velocity) AS v_helio_kms
        FROM read_parquet('{url}')
        WHERE parallax > 0
          AND parallax_over_error >= {cuts.min_parallax_over_error}
          AND ruwe < {cuts.max_ruwe}
          AND ipd_gof_harmonic_amplitude < {cuts.max_ipd_gof_harmonic_amplitude}
          AND unreliable_astrometry = FALSE
          AND radial_velocity IS NOT NULL
          AND radial_velocity_error <= {cuts.max_rv_error_kms}
          AND rv_nb_transits >= {cuts.min_rv_nb_transits}
          AND rv_expected_sig_to_noise >= {cuts.min_rv_snr}
          AND (rv_single_outlier_probability IS NULL OR rv_single_outlier_probability < {cuts.max_rv_outlier_prob})
          AND (rv_assumed_sb2 IS NULL OR rv_assumed_sb2 = FALSE)
          AND SQRT(({vtan}) * ({vtan}) + radial_velocity * radial_velocity) >= {cuts.channel_a_min_helio_speed_kms}
    """


def scan_single_shard(rel_path: str, cuts: SelectionCuts, retries: int = 3) -> tuple[str, int, list[dict[str, object]]]:
    url = f"{CDN_BASE}/GaiaSourceWithRv/{rel_path}"
    sql = build_channel_a_parquet_sql(url, cuts)
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            conn = _get_duckdb_conn()
            total_rows = int(conn.execute(f"SELECT count(*) FROM read_parquet('{url}')").fetchone()[0])
            cur = conn.execute(sql)
            col_names = [desc[0] for desc in cur.description]
            rows = []
            for tup in cur.fetchall():
                rec = dict(zip(col_names, tup))
                rec["shard_path"] = rel_path
                rows.append(rec)
            return rel_path, total_rows, rows
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed shard {rel_path} after {retries} attempts: {last_exc}")


def _check_one_nss_shard(nss_rel: str, sids: list[int], retries: int = 3) -> list[tuple[int, str]]:
    url = f"{CDN_BASE}/Non-single_stars/NssTwoBodyOrbit/{nss_rel}"
    id_list = ", ".join(str(s) for s in sorted(set(sids)))
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            conn = _get_duckdb_conn()
            rows = conn.execute(
                f"SELECT source_id, solution_type FROM read_parquet('{url}') WHERE source_id IN ({id_list})"
            ).fetchall()
            return [(int(sid), str(sol_type)) for sid, sol_type in rows]
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed NSS shard {nss_rel} after {retries} attempts: {last_exc}")


def check_nss_exclusions(
    candidates: list[dict[str, object]],
    nss_shards: set[str],
    max_workers: int = 12,
) -> dict[int, str]:
    by_nss_rel: dict[str, list[int]] = {}
    for row in candidates:
        rv_rel = str(row["shard_path"])
        nss_rel = rv_rel.replace("GaiaSourceWithRv_", "NssTwoBodyOrbit_")
        if nss_rel in nss_shards:
            by_nss_rel.setdefault(nss_rel, []).append(int(row["source_id"]))

    excluded: dict[int, str] = {}
    if not by_nss_rel:
        return excluded

    t0 = time.time()
    print(f"Checking NssTwoBodyOrbit exclusions across {len(by_nss_rel)} shards...", flush=True)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_check_one_nss_shard, nss_rel, sids): nss_rel
            for nss_rel, sids in by_nss_rel.items()
        }
        done = 0
        for fut in as_completed(futures):
            for sid, sol_type in fut.result():
                excluded[sid] = sol_type
            done += 1
            if done % 250 == 0 or done == len(by_nss_rel):
                print(f"  NSS [{done}/{len(by_nss_rel)}] excluded={len(excluded)} elapsed={time.time() - t0:.1f}s", flush=True)
    return excluded


def _eval_one_row(args: tuple[dict[str, object], int]) -> dict[str, object]:
    row, n_draws = args
    str_row = {k: ("" if v is None else str(v)) for k, v in row.items()}
    sid = int(row["source_id"])
    src = source_from_gaia_csv_row(str_row, label=f"dr4_chA_{sid}")
    kin = evaluate_source_kinematics(src, n_draws=n_draws, seed=DEFAULT_MC_SEED)
    merged = kin.to_dict()
    merged.update(
        {
            "ra": row["ra"],
            "dec": row["dec"],
            "parallax": row["parallax"],
            "parallax_over_error": row["parallax_over_error"],
            "pmra": row["pmra"],
            "pmdec": row["pmdec"],
            "radial_velocity": row["radial_velocity"],
            "radial_velocity_error": row["radial_velocity_error"],
            "rv_nb_transits": row["rv_nb_transits"],
            "rv_expected_sig_to_noise": row["rv_expected_sig_to_noise"],
            "rv_renormalised_gof": row["rv_renormalised_gof"],
            "rv_single_outlier_probability": row["rv_single_outlier_probability"],
            "phot_g_mean_mag": row["phot_g_mean_mag"],
            "bp_rp": row["bp_rp"],
            "ruwe": row["ruwe"],
            "ipd_gof_harmonic_amplitude": row["ipd_gof_harmonic_amplitude"],
            "ipd_frac_multi_peak": row["ipd_frac_multi_peak"],
            "blended": row["blended"],
            "fraction_double_lined": row["fraction_double_lined"],
            "fraction_emission_lines": row["fraction_emission_lines"],
            "v_tan_kms": row["v_tan_kms"],
            "v_helio_kms": row["v_helio_kms"],
            "shard_path": row["shard_path"],
        }
    )
    return merged


def run_channel_a_cdn_sweep(
    repo_root: Path,
    max_workers: int = 12,
    limit_shards: int | None = None,
    n_draws: int = DEFAULT_MC_SAMPLES,
) -> dict[str, object]:
    boot_conn = duckdb.connect()
    boot_conn.execute("INSTALL httpfs; LOAD httpfs;")
    boot_conn.close()

    cuts = SelectionCuts()
    rv_shards = fetch_shard_list(RV_INDEX_URL)
    nss_shards = set(fetch_shard_list(NSS_INDEX_URL))
    if limit_shards is not None:
        rv_shards = rv_shards[:limit_shards]

    t0 = time.time()
    print(f"Starting Gaia DR4 Channel A CDN Parquet sweep: {len(rv_shards)} shards, workers={max_workers}", flush=True)

    total_rows_scanned = 0
    all_raw_hits: list[dict[str, object]] = []
    failed_shards: list[str] = []
    completed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(scan_single_shard, rel, cuts): rel for rel in rv_shards}
        for fut in as_completed(futures):
            rel = futures[fut]
            try:
                _, n_rows, hits = fut.result()
                total_rows_scanned += n_rows
                all_raw_hits.extend(hits)
            except Exception as exc:
                failed_shards.append(f"{rel}: {exc}")
            completed += 1
            if completed % 100 == 0 or completed == len(rv_shards):
                print(
                    f"[{completed}/{len(rv_shards)}] scanned={total_rows_scanned:,} "
                    f"raw_hits={len(all_raw_hits)} failed={len(failed_shards)} "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    all_raw_hits.sort(key=lambda r: int(r["source_id"]))
    nss_excluded = check_nss_exclusions(all_raw_hits, nss_shards, max_workers=max_workers)

    data_dir = repo_root / "data"
    verify_dir = repo_root / "verify"
    data_dir.mkdir(parents=True, exist_ok=True)
    verify_dir.mkdir(parents=True, exist_ok=True)

    raw_csv_path = data_dir / "dr4_channel_a_raw_candidates.csv"
    raw_fields = list(SELECTED_COLUMNS) + ["v_tan_kms", "v_helio_kms", "shard_path", "nss_solution_type"]
    with raw_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=raw_fields)
        writer.writeheader()
        for row in all_raw_hits:
            sid = int(row["source_id"])
            out = {k: ("" if row.get(k) is None else row.get(k)) for k in raw_fields[:-1]}
            out["nss_solution_type"] = nss_excluded.get(sid, "")
            writer.writerow(out)

    non_nss_rows = [r for r in all_raw_hits if int(r["source_id"]) not in nss_excluded]
    cpu_workers = min(8, os.cpu_count() or 4)
    t_mc = time.time()
    print(f"Evaluating 2,000-draw MC kinematics on {len(non_nss_rows)} non-NSS candidates ({cpu_workers} CPUs)...", flush=True)
    evaluated: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=cpu_workers) as pool:
        for idx, merged in enumerate(pool.map(_eval_one_row, [(r, n_draws) for r in non_nss_rows], chunksize=32), 1):
            evaluated.append(merged)
            if idx % 2000 == 0 or idx == len(non_nss_rows):
                print(f"  MC [{idx}/{len(non_nss_rows)}] elapsed={time.time() - t_mc:.1f}s", flush=True)

    evaluated.sort(key=lambda r: (float(r["p_unbound"]), float(r["v_gc_kms"])), reverse=True)
    kin_csv_path = verify_dir / "dr4_channel_a_kinematics.csv"
    if evaluated:
        with kin_csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(evaluated[0].keys()))
            writer.writeheader()
            writer.writerows(evaluated)

    survivors = [r for r in evaluated if float(r["p_unbound"]) >= cuts.min_p_unbound]
    monari_survivors = [r for r in evaluated if float(r["p_unbound_monari"]) >= cuts.min_p_unbound]
    clean_blended_survivors = [
        r
        for r in survivors
        if (r["blended"] in (0, None, "")) and (r["ipd_frac_multi_peak"] in (0, 1, 2, None, ""))
    ]

    summary = {
        "mode": "dr4-day1-cdn-channel-a",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "cdn_source": f"{CDN_BASE}/GaiaSourceWithRv/",
        "elapsed_seconds": round(time.time() - t0, 2),
        "shards_requested": len(rv_shards),
        "shards_failed": len(failed_shards),
        "failed_shard_errors": failed_shards,
        "total_dr4_rv_stars_scanned": total_rows_scanned,
        "raw_channel_a_hits": len(all_raw_hits),
        "nss_two_body_excluded": len(nss_excluded),
        "evaluated_non_nss": len(evaluated),
        "survivors_p_unbound_ge_080": len(survivors),
        "survivors_monari_ge_080": len(monari_survivors),
        "survivors_passing_blend_ipd_vet": len(clean_blended_survivors),
        "cuts": cuts.to_dict(),
        "raw_csv_sha256": sha256_file(raw_csv_path),
        "kinematics_csv_sha256": sha256_file(kin_csv_path) if kin_csv_path.exists() else None,
        "top_25_candidates": evaluated[:25],
    }

    summary_path = verify_dir / "dr4_channel_a_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Gaia DR4 Channel A CDN Parquet HVS sweep")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit-shards", type=int, default=None)
    parser.add_argument("--n-draws", type=int, default=DEFAULT_MC_SAMPLES)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    summary = run_channel_a_cdn_sweep(
        repo_root=repo_root,
        max_workers=args.workers,
        limit_shards=args.limit_shards,
        n_draws=args.n_draws,
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "top_25_candidates"},
            indent=2,
        ),
        flush=True,
    )
    print(f"\nTop candidates (p_unbound >= 0.80): {summary['survivors_p_unbound_ge_080']}", flush=True)
    for row in summary["top_25_candidates"][:15]:
        print(
            f"  {row['source_id']} | G={row['phot_g_mean_mag']:.2f} | "
            f"v_gc={row['v_gc_kms']:.1f}±{row['v_gc_err_kms']:.1f} (vesc={row['v_esc_kms']:.1f}) | "
            f"p_unb={row['p_unbound']:.3f} (Monari={row['p_unbound_monari']:.3f}) | "
            f"b_min={row['min_gc_impact_kpc']:.2f} kpc | RV={row['radial_velocity']:.1f}±{row['radial_velocity_error']:.1f} | "
            f"RUWE={row['ruwe']:.2f} | blend={row['blended']} | multi={row['ipd_frac_multi_peak']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
