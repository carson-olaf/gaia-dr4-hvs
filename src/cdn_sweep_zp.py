"""Zero-point-corrected Gaia DR4 CDN77 Parquet sweeps (Channel A-ZP and Channel B-ZP) with automatic epoch vetting."""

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
import numpy as np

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
GS_INDEX_URL = f"{CDN_BASE}/GaiaSource/_data_file_sizes.txt"
NSS_INDEX_URL = f"{CDN_BASE}/Non-single_stars/NssTwoBodyOrbit/_data_file_sizes.txt"
SPURIOUS_INDEX_URL = f"{CDN_BASE}/SpuriousSignal/_data_file_sizes.txt"

CHANNEL_A_COLS: tuple[str, ...] = (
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
    "radial_velocity",
    "radial_velocity_error",
    "rv_nb_transits",
    "rv_expected_sig_to_noise",
    "rv_renormalised_gof",
    "rv_single_outlier_probability",
    "rv_assumed_sb2",
    "phot_g_mean_mag",
    "bp_rp",
    "ruwe",
    "ipd_gof_harmonic_amplitude",
    "ipd_frac_multi_peak",
    "unreliable_astrometry",
    "blended",
)

CHANNEL_B_COLS: tuple[str, ...] = (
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
    "radial_velocity",
    "radial_velocity_error",
    "phot_g_mean_mag",
    "bp_rp",
    "ruwe",
    "ipd_gof_harmonic_amplitude",
    "ipd_frac_multi_peak",
    "unreliable_astrometry",
    "blended",
    "astrometric_params",
    "astrometric_sigma5d_max",
)

_thread_local = threading.local()


def _get_conn() -> duckdb.DuckDBPyConnection:
    conn = getattr(_thread_local, "conn", None)
    if conn is None:
        conn = duckdb.connect()
        conn.execute("SET threads = 1;")
        conn.execute("SET enable_progress_bar = false;")
        conn.execute("LOAD httpfs;")
        _thread_local.conn = conn
    return conn


def _region_sector_key(rel_path: str) -> tuple[str, str]:
    parts = rel_path.split("/")
    return (parts[1], parts[2])


def _aux_shard_path(rel_path: str, table_prefix: str) -> str:
    parts = rel_path.split("/")
    region_code = parts[1].split("=", 1)[1]
    sector_code = parts[2].split("_", 1)[1]
    return f"{parts[0]}/{parts[1]}/{parts[2]}/{table_prefix}_{region_code}_{sector_code}_001.parquet"


def fetch_shard_list(index_url: str) -> list[str]:
    req = urllib.request.Request(index_url, headers={"User-Agent": "gaia-dr4-hvs/0.3"})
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


def _scan_shard_a_zp(rel_path: str, cuts: SelectionCuts, retries: int = 3) -> tuple[str, int, list[dict[str, object]]]:
    url = f"{CDN_BASE}/GaiaSourceWithRv/{rel_path}"
    cols = ", ".join(CHANNEL_A_COLS)
    plx_c = "(parallax - COALESCE(tentative_parallax_bias, 0.0))"
    vtan_c = f"(4.740470463533349 * SQRT(pmra * pmra + pmdec * pmdec) / {plx_c})"
    sql = f"""
        SELECT
            {cols},
            {plx_c} AS parallax_corr,
            ({plx_c} / parallax_error) AS parallax_over_error_corr,
            {vtan_c} AS v_tan_zp_kms,
            SQRT(({vtan_c}) * ({vtan_c}) + radial_velocity * radial_velocity) AS v_helio_zp_kms
        FROM read_parquet('{url}')
        WHERE parallax_error > 0
          AND {plx_c} > 0
          AND ({plx_c} / parallax_error) >= {cuts.min_parallax_over_error}
          AND ruwe < {cuts.max_ruwe}
          AND ipd_gof_harmonic_amplitude < {cuts.max_ipd_gof_harmonic_amplitude}
          AND unreliable_astrometry = FALSE
          AND radial_velocity IS NOT NULL
          AND radial_velocity_error <= {cuts.max_rv_error_kms}
          AND rv_nb_transits >= {cuts.min_rv_nb_transits}
          AND rv_expected_sig_to_noise >= {cuts.min_rv_snr}
          AND (rv_single_outlier_probability IS NULL OR rv_single_outlier_probability < {cuts.max_rv_outlier_prob})
          AND (rv_assumed_sb2 IS NULL OR rv_assumed_sb2 = FALSE)
          AND SQRT(({vtan_c}) * ({vtan_c}) + radial_velocity * radial_velocity) >= {cuts.channel_a_min_helio_speed_kms}
    """
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            conn = _get_conn()
            total_rows = int(conn.execute(f"SELECT count(*) FROM read_parquet('{url}')").fetchone()[0])
            cur = conn.execute(sql)
            names = [d[0] for d in cur.description]
            rows = []
            for tup in cur.fetchall():
                rec = dict(zip(names, tup))
                rec["shard_path"] = rel_path
                rows.append(rec)
            return rel_path, total_rows, rows
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed A-ZP shard {rel_path}: {last_exc}")


def _scan_shard_b_zp(rel_path: str, cuts: SelectionCuts, retries: int = 3) -> tuple[str, int, list[dict[str, object]]]:
    url = f"{CDN_BASE}/GaiaSource/{rel_path}"
    cols = ", ".join(CHANNEL_B_COLS)
    plx_c = "(parallax - COALESCE(tentative_parallax_bias, 0.0))"
    vtan_c = f"(4.740470463533349 * SQRT(pmra * pmra + pmdec * pmdec) / {plx_c})"
    filter_sql = f"""
        SELECT source_id
        FROM read_parquet('{url}')
        WHERE parallax_error > 0
          AND {plx_c} > 0
          AND ({plx_c} / parallax_error) >= {cuts.min_parallax_over_error}
          AND ruwe < {cuts.max_ruwe}
          AND ipd_gof_harmonic_amplitude < {cuts.max_ipd_gof_harmonic_amplitude}
          AND unreliable_astrometry = FALSE
          AND {vtan_c} >= {cuts.channel_b_min_vtan_kms}
    """
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            conn = _get_conn()
            total_rows = int(conn.execute(f"SELECT num_rows FROM parquet_file_metadata('{url}')").fetchone()[0])
            hit_ids = [int(x[0]) for x in conn.execute(filter_sql).fetchall()]
            if not hit_ids:
                return rel_path, total_rows, []
            id_list = ", ".join(str(s) for s in hit_ids)
            full_sql = f"""
                SELECT
                    {cols},
                    {plx_c} AS parallax_corr,
                    ({plx_c} / parallax_error) AS parallax_over_error_corr,
                    {vtan_c} AS v_tan_zp_kms
                FROM read_parquet('{url}')
                WHERE source_id IN ({id_list})
            """
            cur = conn.execute(full_sql)
            names = [d[0] for d in cur.description]
            rows = []
            for tup in cur.fetchall():
                rec = dict(zip(names, tup))
                rec["shard_path"] = rel_path
                rows.append(rec)
            return rel_path, total_rows, rows
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed B-ZP shard {rel_path}: {last_exc}")


def _check_one_nss(nss_rel: str, sids: list[int], retries: int = 3) -> list[tuple[int, str]]:
    url = f"{CDN_BASE}/Non-single_stars/NssTwoBodyOrbit/{nss_rel}"
    id_list = ", ".join(str(s) for s in sorted(set(sids)))
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            conn = _get_conn()
            rows = conn.execute(
                f"SELECT source_id, solution_type FROM read_parquet('{url}') WHERE source_id IN ({id_list})"
            ).fetchall()
            return [(int(sid), str(sol)) for sid, sol in rows]
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed NSS shard {nss_rel}: {last_exc}")


def check_nss_exclusions(
    candidates: list[dict[str, object]],
    source_prefix: str,
    nss_shards: set[str],
    max_workers: int = 12,
) -> dict[int, str]:
    nss_by_reg: dict[tuple[str, str], list[str]] = {}
    for nss_rel in nss_shards:
        nss_by_reg.setdefault(_region_sector_key(nss_rel), []).append(nss_rel)

    by_nss: dict[str, list[int]] = {}
    for row in candidates:
        rel = str(row["shard_path"])
        for nss_rel in nss_by_reg.get(_region_sector_key(rel), ()):
            by_nss.setdefault(nss_rel, []).append(int(row["source_id"]))

    excluded: dict[int, str] = {}
    if not by_nss:
        return excluded
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_check_one_nss, rel, sids) for rel, sids in by_nss.items()]
        for fut in as_completed(futs):
            for sid, sol in fut.result():
                excluded[sid] = sol
    return excluded


def _eval_one_zp(args: tuple[dict[str, object], int, str, bool]) -> dict[str, object]:
    row, n_draws, prefix, force_rv_zero = args
    str_row = {k: ("" if v is None else str(v)) for k, v in row.items()}
    str_row["parallax"] = str(row["parallax_corr"])
    if force_rv_zero:
        str_row["radial_velocity"] = ""
        str_row["radial_velocity_error"] = ""
    sid = int(row["source_id"])
    src = source_from_gaia_csv_row(str_row, label=f"{prefix}_{sid}")
    kin = evaluate_source_kinematics(src, n_draws=n_draws, seed=DEFAULT_MC_SEED)
    out = kin.to_dict()
    for k in (
        "ra",
        "dec",
        "parallax",
        "parallax_corr",
        "tentative_parallax_bias",
        "parallax_over_error",
        "parallax_over_error_corr",
        "pmra",
        "pmdec",
        "radial_velocity",
        "radial_velocity_error",
        "phot_g_mean_mag",
        "bp_rp",
        "ruwe",
        "ipd_gof_harmonic_amplitude",
        "ipd_frac_multi_peak",
        "blended",
        "v_tan_zp_kms",
        "shard_path",
    ):
        out[k] = row.get(k)
    return out


def vet_survivors_dr4_tables(
    survivors: list[dict[str, object]],
    source_prefix: str,
    check_rvs: bool = True,
) -> list[dict[str, object]]:
    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false; LOAD httpfs;")
    vetted: list[dict[str, object]] = []
    for row in survivors:
        sid = int(row["source_id"])
        shard = str(row["shard_path"])
        rec = dict(row)

        flags_url = f"{CDN_BASE}/All-source/AllSourceFlags/{_aux_shard_path(shard, 'AllSourceFlags')}"
        try:
            frow = con.execute(
                f"SELECT phot_variable_flag, phot_variable_best_class, has_epoch_astrometry, has_epoch_rv, in_qso_candidates, in_galaxy_candidates, non_single_star, sea_env_flag FROM read_parquet('{flags_url}') WHERE source_id = {sid}"
            ).fetchone()
            if frow:
                rec["phot_variable_flag"] = frow[0]
                rec["phot_variable_best_class"] = frow[1]
                rec["has_epoch_astrometry"] = frow[2]
                rec["has_epoch_rv"] = frow[3]
                rec["in_qso_candidates"] = frow[4]
                rec["in_galaxy_candidates"] = frow[5]
                rec["non_single_star_flag"] = frow[6]
                rec["sea_env_flag"] = frow[7]
        except Exception:
            pass

        em_url = f"{CDN_BASE}/Astrophysical_parameters/ApEmission/{_aux_shard_path(shard, 'ApEmission')}"
        try:
            erow = con.execute(
                f"SELECT classlabel_espels, classprob_espels_bestar, classprob_espels_herbigstar FROM read_parquet('{em_url}') WHERE source_id = {sid}"
            ).fetchone()
            if erow:
                rec["espels_class"] = erow[0]
                rec["espels_p_be"] = erow[1]
                rec["espels_p_herbig"] = erow[2]
        except Exception:
            pass

        ap_url = f"{CDN_BASE}/Astrophysical_parameters/ApClass/{_aux_shard_path(shard, 'ApClass')}"
        try:
            arow = con.execute(
                f"SELECT classprob_dsc_combmod_star, classprob_dsc_combmod_quasar, classprob_dsc_combmod_galaxy, classlabel_uca FROM read_parquet('{ap_url}') WHERE source_id = {sid}"
            ).fetchone()
            if arow:
                rec["p_star"] = arow[0]
                rec["p_qso"] = arow[1]
                rec["p_gal"] = arow[2]
                rec["uca_class"] = arow[3]
        except Exception:
            pass

        sp_url = f"{CDN_BASE}/SpuriousSignal/{_aux_shard_path(shard, 'SpuriousSignal')}"
        try:
            srow = con.execute(
                f"SELECT astro_scanangle_f2, astro_scanangle_red_chi2, phot_g_scanangle_f2 FROM read_parquet('{sp_url}') WHERE source_id = {sid}"
            ).fetchone()
            if srow:
                rec["spurious_astro_f2"] = srow[0]
                rec["spurious_astro_red_chi2"] = srow[1]
                rec["spurious_phot_f2"] = srow[2]
        except Exception:
            pass

        if check_rvs:
            rvs_url = f"{CDN_BASE}/All-source/AllSourceRvs/{_aux_shard_path(shard, 'AllSourceRvs')}"
            try:
                rrow = con.execute(
                    f"SELECT rv_template_teff, rv_amplitude_robust, rv_chisq_pvalue, rv_renormalised_gof, rv_nb_deblended_transits, rv_nb_transits FROM read_parquet('{rvs_url}') WHERE source_id = {sid}"
                ).fetchone()
                if rrow:
                    rec["rv_template_teff"] = rrow[0]
                    rec["rv_amplitude_robust"] = rrow[1]
                    rec["rv_chisq_pvalue"] = rrow[2]
                    rec["rv_renormalised_gof"] = rrow[3]
                    rec["rv_nb_deblended_transits"] = rrow[4]
                    rec["rv_nb_transits"] = rrow[5]
            except Exception:
                pass

            ep_url = f"{CDN_BASE}/Spectroscopy/RvsEpochParametersSingle/{_aux_shard_path(shard, 'RvsEpochParametersSingle')}"
            try:
                ep_rows = con.execute(
                    f"SELECT radial_velocity, rv_validity_flag FROM read_parquet('{ep_url}') WHERE source_id = {sid}"
                ).fetchall()
                valid_rvs = [float(x[0]) for x in ep_rows if x[0] is not None and x[1] is True]
                all_rvs = [float(x[0]) for x in ep_rows if x[0] is not None]
                rec["epoch_rv_total"] = len(ep_rows)
                rec["epoch_rv_valid_n"] = len(valid_rvs)
                sample = valid_rvs if valid_rvs else all_rvs
                if sample:
                    arr = np.array(sample, dtype=float)
                    rec["epoch_rv_min"] = round(float(np.min(arr)), 1)
                    rec["epoch_rv_median"] = round(float(np.median(arr)), 1)
                    rec["epoch_rv_max"] = round(float(np.max(arr)), 1)
                    rec["epoch_rv_iqr"] = round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 1)
            except Exception:
                pass

        vetted.append(rec)
    return vetted


def run_sweep(
    repo_root: Path,
    channel: str,
    max_workers: int = 16,
    limit_shards: int | None = None,
    n_draws: int = DEFAULT_MC_SAMPLES,
) -> dict[str, object]:
    boot = duckdb.connect()
    boot.execute("INSTALL httpfs; LOAD httpfs;")
    boot.close()

    cuts = SelectionCuts()
    is_a = channel == "a-zp"
    index_url = RV_INDEX_URL if is_a else GS_INDEX_URL
    source_prefix = "GaiaSourceWithRv_" if is_a else "GaiaSource_"
    scanner = _scan_shard_a_zp if is_a else _scan_shard_b_zp
    tag = "dr4_channel_a_zp" if is_a else "dr4_channel_b_zp"

    shards = fetch_shard_list(index_url)
    nss_shards = set(fetch_shard_list(NSS_INDEX_URL))
    if limit_shards is not None:
        shards = shards[:limit_shards]

    t0 = time.time()
    print(f"Starting {tag} sweep: {len(shards)} shards, workers={max_workers}", flush=True)
    total_scanned = 0
    raw_hits: list[dict[str, object]] = []
    failed: list[str] = []
    done = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(scanner, rel, cuts): rel for rel in shards}
        for fut in as_completed(futs):
            rel = futs[fut]
            try:
                _, n_rows, hits = fut.result()
                total_scanned += n_rows
                raw_hits.extend(hits)
            except Exception as exc:
                failed.append(f"{rel}: {exc}")
            done += 1
            if done % 100 == 0 or done == len(shards):
                print(
                    f"[{done}/{len(shards)}] scanned={total_scanned:,} raw_hits={len(raw_hits)} "
                    f"failed={len(failed)} elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    raw_hits.sort(key=lambda r: int(r["source_id"]))
    nss_excluded = check_nss_exclusions(raw_hits, source_prefix, nss_shards, max_workers=max_workers)

    data_dir = repo_root / "data"
    verify_dir = repo_root / "verify"
    data_dir.mkdir(parents=True, exist_ok=True)
    verify_dir.mkdir(parents=True, exist_ok=True)

    raw_csv = data_dir / f"{tag}_raw_candidates.csv"
    if raw_hits:
        fields = list(raw_hits[0].keys()) + ["nss_solution_type"]
        with raw_csv.open("w", encoding="utf-8", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=fields)
            w.writeheader()
            for r in raw_hits:
                row_out = {k: ("" if r.get(k) is None else r.get(k)) for k in fields[:-1]}
                row_out["nss_solution_type"] = nss_excluded.get(int(r["source_id"]), "")
                w.writerow(row_out)

    non_nss = [r for r in raw_hits if int(r["source_id"]) not in nss_excluded]
    cpu_workers = min(8, os.cpu_count() or 4)
    print(f"Running 2,000-draw ZP-corrected MC on {len(non_nss)} non-NSS candidates ({cpu_workers} CPUs)...", flush=True)
    evaluated: list[dict[str, object]] = []
    if non_nss:
        with ProcessPoolExecutor(max_workers=cpu_workers) as pool:
            for merged in pool.map(
                _eval_one_zp,
                [(r, n_draws, tag, not is_a) for r in non_nss],
                chunksize=16,
            ):
                evaluated.append(merged)

    evaluated.sort(key=lambda r: (float(r["p_unbound"]), float(r["v_gc_kms"])), reverse=True)
    kin_csv = verify_dir / f"{tag}_kinematics.csv"
    if evaluated:
        with kin_csv.open("w", encoding="utf-8", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=list(evaluated[0].keys()))
            w.writeheader()
            w.writerows(evaluated)

    survivors = [r for r in evaluated if float(r["p_unbound"]) >= cuts.min_p_unbound]
    monari_surv = [r for r in evaluated if float(r["p_unbound_monari"]) >= cuts.min_p_unbound]

    print(f"Vetting top {min(len(survivors), 60)} survivors against DR4 auxiliary & epoch tables...", flush=True)
    vetted = vet_survivors_dr4_tables(survivors[:60], source_prefix=source_prefix, check_rvs=is_a)

    vet_csv = verify_dir / f"{tag}_vetted_survivors.csv"
    if vetted:
        all_keys: list[str] = []
        for v in vetted:
            for k in v.keys():
                if k not in all_keys:
                    all_keys.append(k)
        with vet_csv.open("w", encoding="utf-8", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=all_keys)
            w.writeheader()
            w.writerows(vetted)

    summary = {
        "mode": tag,
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "shards_requested": len(shards),
        "shards_failed": len(failed),
        "failed_shard_errors": failed[:20],
        "total_stars_scanned": total_scanned,
        "raw_hits": len(raw_hits),
        "nss_two_body_excluded": len(nss_excluded),
        "evaluated_non_nss": len(evaluated),
        "survivors_p_unbound_ge_080": len(survivors),
        "survivors_monari_ge_080": len(monari_surv),
        "raw_csv_sha256": sha256_file(raw_csv) if raw_csv.exists() else None,
        "kinematics_csv_sha256": sha256_file(kin_csv) if kin_csv.exists() else None,
        "vetted_csv_sha256": sha256_file(vet_csv) if vet_csv.exists() else None,
        "vetted_top_survivors": vetted,
    }
    (verify_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", choices=("a-zp", "b-zp"), required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit-shards", type=int, default=None)
    parser.add_argument("--n-draws", type=int, default=DEFAULT_MC_SAMPLES)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    summary = run_sweep(
        repo_root=repo_root,
        channel=args.channel,
        max_workers=args.workers,
        limit_shards=args.limit_shards,
        n_draws=args.n_draws,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "vetted_top_survivors"}, indent=2), flush=True)
    print(f"\n=== VETTED SURVIVORS ({len(summary['vetted_top_survivors'])}) ===", flush=True)
    for r in summary["vetted_top_survivors"][:30]:
        print(
            f"  {r['source_id']} | G={r['phot_g_mean_mag']:.2f} bp_rp={r.get('bp_rp')} | "
            f"plx={r['parallax']:.4f}->{r['parallax_corr']:.4f} (S/N_zp={r['parallax_over_error_corr']:.1f}) | "
            f"vgc={r['v_gc_kms']:.0f}±{r['v_gc_err_kms']:.0f} p={r['p_unbound']:.3f} (M={r['p_unbound_monari']:.3f}) bmin={r['min_gc_impact_kpc']:.2f} | "
            f"RV={r.get('radial_velocity')} ep_valid={r.get('epoch_rv_valid_n')} ep_med={r.get('epoch_rv_median')} ep_iqr={r.get('epoch_rv_iqr')} "
            f"amp={r.get('rv_amplitude_robust')} | var={r.get('phot_variable_flag')}/{r.get('phot_variable_best_class')} | em={r.get('espels_class')} | p_star={r.get('p_star')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
