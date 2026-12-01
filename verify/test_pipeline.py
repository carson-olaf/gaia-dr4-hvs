"""Behavioral verification suite for the Gaia DR4 Hypervelocity Star hunt pipeline."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path

import pytest
import requests

from src.completeness import SelectionCuts, run_completeness_grid
from src.gaia_tap import (
    ESA_QUEUE_LIMIT,
    MAX_CONCURRENT_JOBS,
    GaiaTapClient,
    TapQuerySpec,
    TapServiceUnavailableError,
    sha256_file,
    validate_concurrency,
)
from src.kinematics import (
    evaluate_source_kinematics,
    source_from_gaia_csv_row,
)
from src.run_hunt import (
    D6_1_SOURCE_ID,
    D6_2_SOURCE_ID,
    EXTERNAL_PRIORS_BY_SOURCE_ID,
    LP_40_365_SOURCE_ID,
    S5_HVS1_SOURCE_ID,
    build_dr4_day1_queries,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
VERIFY_DIR = REPO_ROOT / "verify"


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_s5_hvs1_and_positive_controls_recovery() -> None:
    rows = _load_csv(DATA_DIR / "dr3_positive_controls.csv")
    by_id = {int(row["source_id"]): row for row in rows}
    assert S5_HVS1_SOURCE_ID in by_id
    assert D6_1_SOURCE_ID in by_id
    assert D6_2_SOURCE_ID in by_id
    assert LP_40_365_SOURCE_ID in by_id

    s5_priors = EXTERNAL_PRIORS_BY_SOURCE_ID[S5_HVS1_SOURCE_ID]
    s5_src = source_from_gaia_csv_row(
        by_id[S5_HVS1_SOURCE_ID],
        label=str(s5_priors["label"]),
        external_distance_kpc=float(s5_priors["external_distance_kpc"]),
        external_distance_error_kpc=float(s5_priors["external_distance_error_kpc"]),
        external_rv_kms=float(s5_priors["external_rv_kms"]),
        external_rv_error_kms=float(s5_priors["external_rv_error_kms"]),
    )
    s5_res = evaluate_source_kinematics(s5_src)

    assert s5_res.v_gc_kms > 1500.0
    assert 1700.0 <= s5_res.v_gc_kms <= 1760.0
    assert s5_res.p_unbound >= 0.99
    assert s5_res.p_unbound_monari >= 0.99
    assert s5_res.min_gc_impact_kpc < 0.20

    for sid in (D6_1_SOURCE_ID, D6_2_SOURCE_ID, LP_40_365_SOURCE_ID):
        priors = EXTERNAL_PRIORS_BY_SOURCE_ID[sid]
        src = source_from_gaia_csv_row(
            by_id[sid],
            label=str(priors["label"]),
            external_rv_kms=(
                float(priors["external_rv_kms"]) if "external_rv_kms" in priors else None
            ),
            external_rv_error_kms=(
                float(priors["external_rv_error_kms"])
                if "external_rv_error_kms" in priors
                else None
            ),
        )
        res = evaluate_source_kinematics(src)
        assert res.p_unbound >= 0.99
        assert res.v_gc_kms > res.v_esc_kms


def test_bound_control_stars_rejected() -> None:
    rows = _load_csv(DATA_DIR / "dr3_bound_controls.csv")
    assert len(rows) == 5
    for row in rows:
        src = source_from_gaia_csv_row(row, label=f"bound_{row['source_id']}")
        res = evaluate_source_kinematics(src)
        assert res.p_unbound < 0.05
        assert res.p_unbound_monari < 0.05
        assert res.v_gc_kms < 350.0


@pytest.mark.parametrize("bad_workers", [0, -1, 4, 5, 10, True])
def test_concurrency_guard_rejects_invalid_workers(bad_workers: int) -> None:
    with pytest.raises(ValueError):
        validate_concurrency(bad_workers)
    with pytest.raises(ValueError):
        GaiaTapClient(max_workers=bad_workers)


def test_concurrency_guard_accepts_safe_workers_and_caps_queue(tmp_path: Path) -> None:
    for valid_workers in range(1, MAX_CONCURRENT_JOBS + 1):
        client = GaiaTapClient(max_workers=valid_workers)
        assert client.max_workers == valid_workers

    client = GaiaTapClient(max_workers=2)
    oversized = [TapQuerySpec(name=f"q{i}", adql="SELECT 1") for i in range(ESA_QUEUE_LIMIT + 1)]
    with pytest.raises(ValueError, match="ESA queue limit"):
        client.run_batch(oversized, output_dir=tmp_path)


def test_tap_client_detects_html_maintenance_page(tmp_path: Path) -> None:
    class MaintenanceSession(requests.Session):
        def request(self, method: str, url: str, **kwargs: object) -> requests.Response:
            resp = requests.Response()
            resp.status_code = 200
            resp.headers["content-type"] = "text/html; charset=utf-8"
            resp._content = b"<!doctype html><html><body>Preparing for Gaia DR4</body></html>"
            return resp

    client = GaiaTapClient(session=MaintenanceSession(), max_workers=1)
    with pytest.raises(TapServiceUnavailableError, match="HTML"):
        client.query_sync("SELECT 1", tmp_path / "out.csv")


def test_completeness_curve_monotonicity_committed_artifact() -> None:
    rows = _load_csv(VERIFY_DIR / "completeness_grid.csv")
    assert len(rows) == 120
    by_dg: dict[tuple[float, float], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_dg[(float(row["distance_kpc"]), float(row["g_mag"]))].append(row)

    for group in by_dg.values():
        group.sort(key=lambda r: float(r["v_gc_true_kms"]))
        for col in ("completeness_channel_a", "completeness_channel_b", "completeness_union"):
            vals = [float(r[col]) for r in group]
            assert all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1)), (
                f"Non-monotonic {col}: {vals}"
            )


def test_completeness_grid_live_monotonicity_and_determinism() -> None:
    cuts = SelectionCuts()
    run_1 = run_completeness_grid(
        distances_kpc=(4.0, 8.0),
        g_mags=(13.0, 16.0),
        v_gc_grid_kms=(550.0, 800.0, 1200.0),
        stars_per_cell=16,
        mc_draws_per_star=120,
        cuts=cuts,
    )
    run_2 = run_completeness_grid(
        distances_kpc=(4.0, 8.0),
        g_mags=(13.0, 16.0),
        v_gc_grid_kms=(550.0, 800.0, 1200.0),
        stars_per_cell=16,
        mc_draws_per_star=120,
        cuts=cuts,
    )
    assert run_1 == run_2

    by_dg: dict[tuple[float, float], list[float]] = defaultdict(list)
    for cell in run_1:
        by_dg[(cell.distance_kpc, cell.g_mag)].append(cell.completeness_union)
    for vals in by_dg.values():
        assert vals[0] <= vals[1] <= vals[2]
    assert by_dg[(4.0, 13.0)][-1] >= 0.90


def test_rehearsal_receipt_checksums_match_disk() -> None:
    receipt = json.loads((VERIFY_DIR / "dr3_rehearsal_receipt.json").read_text(encoding="utf-8"))
    for tap_item in receipt["tap_receipts"]:
        path = Path(tap_item["output_path"])
        assert path.exists()
        assert sha256_file(path) == tap_item["sha256"]

    assert sha256_file(VERIFY_DIR / "completeness_grid.csv") == receipt["completeness"]["csv_sha256"]
    assert (
        sha256_file(VERIFY_DIR / "completeness_summary.json")
        == receipt["completeness"]["json_sha256"]
    )


def test_dr4_day1_adql_queries_enforce_preregistered_cuts() -> None:
    queries = build_dr4_day1_queries()
    assert len(queries) == 2
    for q in queries:
        assert "gaiadr4.gaia_source" in q.adql
        assert "gaiadr4.nss_two_body_orbit" in q.adql
        assert "ruwe < 1.4" in q.adql
        assert "ipd_gof_harmonic_amplitude < 0.1" in q.adql
        assert "unreliable_astrometry = 'false'" in q.adql
