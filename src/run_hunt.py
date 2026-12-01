"""CLI runner for Gaia DR3 positive-control rehearsal and Gaia DR4 day-one HVS hunt."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Sequence

from src.completeness import SelectionCuts, run_completeness_grid, write_completeness_artifacts
from src.gaia_tap import (
    ARI_MIRROR_TAP_URL,
    ESA_TAP_URL,
    MAX_CONCURRENT_JOBS,
    GaiaTapClient,
    TapQueryReceipt,
    TapQuerySpec,
    TapServiceUnavailableError,
    sha256_file,
    write_checksum_manifest,
)
from src.kinematics import (
    DEFAULT_MC_SAMPLES,
    DEFAULT_MC_SEED,
    KinematicResult,
    evaluate_source_kinematics,
    source_from_gaia_csv_row,
)


S5_HVS1_SOURCE_ID = 6513109241989477504
D6_1_SOURCE_ID = 5805243926609660032
D6_2_SOURCE_ID = 1798008584396457088
LP_40_365_SOURCE_ID = 1711956376295435520

BOUND_CONTROL_IDS: tuple[int, ...] = (
    4116978736071675520,
    4066436552945895040,
    4101236233413065600,
    4251866650759679232,
    4252148812904575360,
)

EXTERNAL_PRIORS_BY_SOURCE_ID: dict[int, dict[str, float | str]] = {
    S5_HVS1_SOURCE_ID: {
        "label": "S5-HVS1 (Koposov+2020 AAT RV + spectrophotometric distance)",
        "external_distance_kpc": 8.88,
        "external_distance_error_kpc": 0.25,
        "external_rv_kms": 1017.0,
        "external_rv_error_kms": 2.7,
    },
    D6_1_SOURCE_ID: {
        "label": "D6-1 (Shen+2018 Gaia DR3 parallax+PM, RV=0 lower bound)",
    },
    D6_2_SOURCE_ID: {
        "label": "D6-2 (Shen+2018 Gaia DR3 parallax+PM, RV=0 lower bound)",
    },
    LP_40_365_SOURCE_ID: {
        "label": "LP 40-365 (Raddi+2018 RV + Gaia DR3 parallax+PM)",
        "external_rv_kms": 498.0,
        "external_rv_error_kms": 5.0,
    },
}

DR4_REQUIRED_GAIA_SOURCE_COLUMNS: tuple[str, ...] = (
    "source_id",
    "ra",
    "dec",
    "parallax",
    "parallax_error",
    "parallax_over_error",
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

DR4_REQUIRED_NSS_COLUMNS: tuple[str, ...] = ("source_id", "solution_type")


def build_dr3_rehearsal_queries() -> list[TapQuerySpec]:
    """Return ADQL queries for S5-HVS1, D6/LP positive controls, and bound disk controls."""
    positive_ids = ", ".join(
        str(sid)
        for sid in (S5_HVS1_SOURCE_ID, D6_1_SOURCE_ID, D6_2_SOURCE_ID, LP_40_365_SOURCE_ID)
    )
    bound_ids = ", ".join(str(sid) for sid in BOUND_CONTROL_IDS)
    cols = (
        "source_id, ra, dec, parallax, parallax_error, parallax_over_error, "
        "pmra, pmra_error, pmdec, pmdec_error, radial_velocity, radial_velocity_error, "
        "phot_g_mean_mag, bp_rp, ruwe, ipd_gof_harmonic_amplitude"
    )
    return [
        TapQuerySpec(
            name="dr3_positive_controls",
            adql=f"SELECT {cols} FROM gaiadr3.gaia_source WHERE source_id IN ({positive_ids}) ORDER BY source_id",
        ),
        TapQuerySpec(
            name="dr3_bound_controls",
            adql=f"SELECT {cols} FROM gaiadr3.gaia_source WHERE source_id IN ({bound_ids}) ORDER BY source_id",
        ),
    ]


def build_dr4_day1_queries(cuts: SelectionCuts = SelectionCuts()) -> list[TapQuerySpec]:
    """Return pre-registered Gaia DR4 ADQL queries (Channel A 6D RVS and Channel B astrometric)."""
    cols = (
        "g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.parallax_over_error, "
        "g.pmra, g.pmra_error, g.pmdec, g.pmdec_error, "
        "g.radial_velocity, g.radial_velocity_error, g.rv_nb_transits, "
        "g.rv_expected_sig_to_noise, g.rv_renormalised_gof, g.rv_single_outlier_probability, "
        "g.phot_g_mean_mag, g.bp_rp, g.ruwe, g.ipd_gof_harmonic_amplitude, "
        "g.ipd_frac_multi_peak, g.blended, g.distance_gspphot"
    )
    vtan_expr = "4.740470463533349 * SQRT(g.pmra * g.pmra + g.pmdec * g.pmdec) / g.parallax"
    quality_where = (
        f"g.parallax > 0 "
        f"AND g.parallax_over_error >= {cuts.min_parallax_over_error} "
        f"AND g.ruwe < {cuts.max_ruwe} "
        f"AND g.ipd_gof_harmonic_amplitude < {cuts.max_ipd_gof_harmonic_amplitude} "
        f"AND g.unreliable_astrometry = 'false' "
        f"AND NOT EXISTS (SELECT 1 FROM gaiadr4.nss_two_body_orbit n WHERE n.source_id = g.source_id)"
    )

    channel_a = TapQuerySpec(
        name="dr4_channel_a_rvs_6d",
        adql=(
            f"SELECT {cols}, {vtan_expr} AS v_tan_kms "
            "FROM gaiadr4.gaia_source AS g "
            f"WHERE {quality_where} "
            "AND g.radial_velocity IS NOT NULL "
            f"AND g.radial_velocity_error <= {cuts.max_rv_error_kms} "
            f"AND g.rv_nb_transits >= {cuts.min_rv_nb_transits} "
            f"AND g.rv_expected_sig_to_noise >= {cuts.min_rv_snr} "
            f"AND (g.rv_single_outlier_probability IS NULL OR g.rv_single_outlier_probability < {cuts.max_rv_outlier_prob}) "
            "AND (g.rv_assumed_sb2 IS NULL OR g.rv_assumed_sb2 = 'false') "
            f"AND SQRT(({vtan_expr}) * ({vtan_expr}) + g.radial_velocity * g.radial_velocity) >= {cuts.channel_a_min_helio_speed_kms}"
        ),
    )

    channel_b = TapQuerySpec(
        name="dr4_channel_b_astrometric_vtan",
        adql=(
            f"SELECT {cols}, {vtan_expr} AS v_tan_kms "
            "FROM gaiadr4.gaia_source AS g "
            f"WHERE {quality_where} "
            f"AND ({vtan_expr}) >= {cuts.channel_b_min_vtan_kms}"
        ),
    )
    return [channel_a, channel_b]


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _evaluate_csv_rows(
    rows: Sequence[dict[str, str]],
    default_label_prefix: str,
    n_draws: int = DEFAULT_MC_SAMPLES,
    seed: int = DEFAULT_MC_SEED,
) -> list[KinematicResult]:
    results: list[KinematicResult] = []
    for row in rows:
        sid = int(row["source_id"])
        priors = EXTERNAL_PRIORS_BY_SOURCE_ID.get(sid, {})
        label = str(priors.get("label") or f"{default_label_prefix}_{sid}")
        src = source_from_gaia_csv_row(
            row,
            label=label,
            external_distance_kpc=(
                float(priors["external_distance_kpc"])
                if "external_distance_kpc" in priors
                else None
            ),
            external_distance_error_kpc=(
                float(priors["external_distance_error_kpc"])
                if "external_distance_error_kpc" in priors
                else None
            ),
            external_rv_kms=(
                float(priors["external_rv_kms"]) if "external_rv_kms" in priors else None
            ),
            external_rv_error_kms=(
                float(priors["external_rv_error_kms"])
                if "external_rv_error_kms" in priors
                else None
            ),
        )
        results.append(evaluate_source_kinematics(src, n_draws=n_draws, seed=seed))
    return results


def _connect_live_client(
    preferred_tap_url: str,
    fallback_tap_url: str | None,
    max_workers: int,
) -> tuple[GaiaTapClient, str, str | None]:
    primary_client = GaiaTapClient(tap_url=preferred_tap_url, max_workers=max_workers)
    probe_adql = "SELECT TOP 1 source_id FROM gaiadr3.gaia_source"
    tmp_probe = Path("/tmp/gaia_tap_probe.csv")
    try:
        primary_client.query_sync(probe_adql, tmp_probe, query_name="tap_probe")
        tmp_probe.unlink(missing_ok=True)
        return primary_client, preferred_tap_url, None
    except TapServiceUnavailableError as exc:
        tmp_probe.unlink(missing_ok=True)
        if fallback_tap_url is None:
            raise
        fallback_client = GaiaTapClient(tap_url=fallback_tap_url, max_workers=max_workers)
        return fallback_client, fallback_tap_url, str(exc)


def run_dr3_rehearsal(
    repo_root: Path,
    tap_url: str = ESA_TAP_URL,
    fallback_tap_url: str | None = ARI_MIRROR_TAP_URL,
    max_workers: int = 2,
    n_draws: int = DEFAULT_MC_SAMPLES,
) -> dict[str, object]:
    """Execute live Gaia DR3 positive/negative control rehearsal and completeness calibration."""
    client, active_url, fallback_reason = _connect_live_client(
        preferred_tap_url=tap_url,
        fallback_tap_url=fallback_tap_url,
        max_workers=max_workers,
    )
    data_dir = repo_root / "data"
    verify_dir = repo_root / "verify"

    queries = build_dr3_rehearsal_queries()
    receipts = client.run_batch(queries, output_dir=data_dir, async_mode=False, max_workers=max_workers)
    write_checksum_manifest(receipts, verify_dir / "dr3_tap_manifest.json")

    pos_rows = _read_csv_rows(data_dir / "dr3_positive_controls.csv")
    bound_rows = _read_csv_rows(data_dir / "dr3_bound_controls.csv")

    pos_results = _evaluate_csv_rows(pos_rows, default_label_prefix="positive", n_draws=n_draws)
    bound_results = _evaluate_csv_rows(bound_rows, default_label_prefix="bound_disk", n_draws=n_draws)

    cuts = SelectionCuts()
    comp_cells = run_completeness_grid(cuts=cuts)
    comp_summary = write_completeness_artifacts(
        cells=comp_cells,
        cuts=cuts,
        csv_path=verify_dir / "completeness_grid.csv",
        json_path=verify_dir / "completeness_summary.json",
    )

    s5_result = next(r for r in pos_results if r.source_id == S5_HVS1_SOURCE_ID)
    receipt = {
        "mode": "dr3-rehearsal",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "requested_tap_url": tap_url,
        "active_tap_url": active_url,
        "fallback_reason": fallback_reason,
        "max_workers": max_workers,
        "mc_draws": n_draws,
        "mc_seed": DEFAULT_MC_SEED,
        "tap_receipts": [r.to_dict() for r in receipts],
        "s5_hvs1_recovery": s5_result.to_dict(),
        "positive_controls": [r.to_dict() for r in pos_results],
        "bound_controls": [r.to_dict() for r in bound_results],
        "completeness": {
            "grid_cell_count": comp_summary["grid_cell_count"],
            "csv_sha256": comp_summary["csv_sha256"],
            "json_sha256": sha256_file(verify_dir / "completeness_summary.json"),
            "high_speed_summary": comp_summary["high_speed_summary"],
        },
    }
    receipt_path = verify_dir / "dr3_rehearsal_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def run_dr4_day1(
    repo_root: Path,
    tap_url: str = ESA_TAP_URL,
    max_workers: int = MAX_CONCURRENT_JOBS,
    n_draws: int = DEFAULT_MC_SAMPLES,
    async_mode: bool = True,
    schema_only: bool = False,
) -> dict[str, object]:
    """Verify live Gaia DR4 schema and run the pre-registered Channel A + B day-one hunt."""
    client = GaiaTapClient(tap_url=tap_url, max_workers=max_workers)
    raw_dir = repo_root / "data" / "raw" / "dr4_day1"
    raw_dir.mkdir(parents=True, exist_ok=True)

    gs_ok, gs_missing, gs_receipt = client.verify_table_columns(
        "gaiadr4.gaia_source",
        DR4_REQUIRED_GAIA_SOURCE_COLUMNS,
        cache_dir=raw_dir,
    )
    nss_ok, nss_missing, nss_receipt = client.verify_table_columns(
        "gaiadr4.nss_two_body_orbit",
        DR4_REQUIRED_NSS_COLUMNS,
        cache_dir=raw_dir,
    )

    schema_check = {
        "gaiadr4_gaia_source_ok": gs_ok,
        "gaiadr4_gaia_source_missing": gs_missing,
        "gaiadr4_nss_two_body_orbit_ok": nss_ok,
        "gaiadr4_nss_two_body_orbit_missing": nss_missing,
    }
    if not (gs_ok and nss_ok):
        raise RuntimeError(f"DR4 live schema mismatch: {json.dumps(schema_check)}")
    if schema_only:
        return schema_check

    cuts = SelectionCuts()
    queries = build_dr4_day1_queries(cuts=cuts)
    query_receipts = client.run_batch(
        queries,
        output_dir=raw_dir,
        async_mode=async_mode,
        max_workers=max_workers,
    )
    all_receipts: list[TapQueryReceipt] = [gs_receipt, nss_receipt, *query_receipts]
    write_checksum_manifest(all_receipts, raw_dir / "dr4_tap_manifest.json")

    candidates_by_id: dict[int, tuple[str, KinematicResult]] = {}
    for receipt in query_receipts:
        rows = _read_csv_rows(Path(receipt.output_path))
        evaluated = _evaluate_csv_rows(rows, default_label_prefix=receipt.query_name, n_draws=n_draws)
        for item in evaluated:
            if item.p_unbound >= cuts.min_p_unbound:
                existing = candidates_by_id.get(item.source_id)
                if existing is None or item.p_unbound > existing[1].p_unbound:
                    candidates_by_id[item.source_id] = (receipt.query_name, item)

    ranked = sorted(
        candidates_by_id.values(),
        key=lambda pair: (pair[1].p_unbound, pair[1].v_gc_kms),
        reverse=True,
    )
    output_summary = {
        "mode": "dr4-day1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tap_url": tap_url,
        "schema_check": schema_check,
        "tap_receipts": [r.to_dict() for r in all_receipts],
        "candidate_count_p_unbound_ge_0_80": len(ranked),
        "candidates": [
            {"channel": ch, **res.to_dict()} for ch, res in ranked
        ],
    }
    out_path = repo_root / "verify" / "dr4_day1_candidates.json"
    out_path.write_text(json.dumps(output_summary, indent=2) + "\n", encoding="utf-8")
    return output_summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gaia DR4 Hypervelocity Star Hunt Runner")
    parser.add_argument(
        "--mode",
        choices=("dr3-rehearsal", "dr4-day1"),
        required=True,
        help="Execution mode: dr3-rehearsal (live positive control) or dr4-day1 (target sweep).",
    )
    parser.add_argument(
        "--tap-url",
        default=ESA_TAP_URL,
        help=f"Primary TAP endpoint URL (default: {ESA_TAP_URL}).",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Disable fallback to ARI Heidelberg Gaia Partner Data Centre during dr3-rehearsal.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=2,
        help=f"Concurrent TAP jobs (hard cap <= {MAX_CONCURRENT_JOBS}).",
    )
    parser.add_argument(
        "--mc-draws",
        type=int,
        default=DEFAULT_MC_SAMPLES,
        help=f"Monte Carlo draws per source (default: {DEFAULT_MC_SAMPLES}).",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Use synchronous TAP mode in dr4-day1 instead of async UWS jobs.",
    )
    parser.add_argument(
        "--schema-only",
        action="store_true",
        help="In dr4-day1 mode, stop after verifying live tap_schema columns.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent
    if args.mode == "dr3-rehearsal":
        fallback = None if args.no_fallback else ARI_MIRROR_TAP_URL
        receipt = run_dr3_rehearsal(
            repo_root=repo_root,
            tap_url=args.tap_url,
            fallback_tap_url=fallback,
            max_workers=args.max_workers,
            n_draws=args.mc_draws,
        )
        print(
            json.dumps(
                {
                    "mode": receipt["mode"],
                    "active_tap_url": receipt["active_tap_url"],
                    "s5_hvs1_recovery": receipt["s5_hvs1_recovery"],
                    "bound_max_p_unbound": max(
                        item["p_unbound"] for item in receipt["bound_controls"]
                    ),
                    "completeness": receipt["completeness"],
                },
                indent=2,
            )
        )
    else:
        result = run_dr4_day1(
            repo_root=repo_root,
            tap_url=args.tap_url,
            max_workers=args.max_workers,
            n_draws=args.mc_draws,
            async_mode=not args.sync,
            schema_only=args.schema_only,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
