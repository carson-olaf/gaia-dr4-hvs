# Gaia DR4 Day-One Hypervelocity Star (HVS) Hunt

Pre-registered, deterministic pipeline for searching **ESA Gaia DR4** (opening `2026-12-02 11:00 UTC / 03:00 PST`) for Milky Way-unbound hypervelocity stars (`p_unbound >= 0.80`), with live Gaia DR3 positive/negative controls and a 120-cell synthetic-injection completeness calibration.

## Repository Layout

- [PRE-REGISTRATION.md](PRE-REGISTRATION.md) — Frozen hypothesis, verified June 2026 ESA DR4 draft schema, ADQL cuts, escape-velocity model, live DR3 S5-HVS1 receipt, kill condition, and calibrated-null commitment.
- `src/gaia_tap.py` — Sync/async ESA Gaia TAP client with hard `<= 3` concurrent-job guard, retry/backoff, maintenance-HTML detection, and SHA-256 receipt logging.
- `src/kinematics.py` — Deterministic `astropy` 6D Galactocentric transformation, 3-component Milky Way escape-velocity model (`v_esc(R_0) = 553.6 km/s`) + Monari et al. (2018) heavy-halo check, `N=2000` Monte Carlo error propagation (`seed=20261202`), and 50 Myr backward leapfrog Galactic-center impact integrator.
- `src/completeness.py` — Synthetic HVS injection harness across a 120-cell `(distance, G, v_gc)` grid through exact frozen selection cuts.
- `src/run_hunt.py` — CLI for `--mode dr3-rehearsal` and `--mode dr4-day1`.
- `data/` — Small SHA-256-verified Gaia DR3 positive/negative control CSV fixtures (`data/raw/` is gitignored for bulk DR4 downloads).
- `verify/` — Pytest verification suite (`verify/test_pipeline.py`), DR3 rehearsal receipt (`verify/dr3_rehearsal_receipt.json`), and completeness grid outputs (`verify/completeness_grid.csv`, `verify/completeness_summary.json`).
- `replay/` — Destination for fresh-context independent blind replay logs after DR4 execution.

## Quickstart

```bash
uv sync
uv run pytest -v
```

Re-run the live Gaia DR3 positive-control rehearsal and synthetic completeness grid:

```bash
uv run python -m src.run_hunt --mode dr3-rehearsal
```

On Gaia DR4 launch (`2026-12-02 11:00 UTC`), verify live `tap_schema` columns first, then run the pre-registered sweep:

```bash
uv run python -m src.run_hunt --mode dr4-day1 --schema-only
uv run python -m src.run_hunt --mode dr4-day1 --max-workers 3
```
