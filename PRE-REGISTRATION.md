# Pre-Registration: Gaia DR4 Day-One Hypervelocity Star (HVS) Hunt

- **Frozen Timestamp (UTC):** `2026-12-01T20:40:07Z` (`2026-12-01 12:40 PST` / `13:40 Vancouver UTC-7`)
- **Target Release:** ESA Gaia Data Release 4 (`gaiadr4`), archive opens `2026-12-02 11:00 UTC` (`03:00 PST` / `12:00 CET`)
- **Stop Date:** `2026-12-06 23:59 UTC`
- **Spend Cap:** `$0` (100% public ESA Gaia archive + local deterministic Python compute)
- **Data Scope:** 100% public ESA Gaia DR3/DR4 astrometry, photometry, and RVS spectroscopy. Zero private data.

---

## 1. Research Question & Strategic Rationale

**Question:** Does Gaia DR4 (`2.00B` `gaia_source` rows, `312.2M` `all_source_rvs` rows, 66-month astrometric baseline) contain previously unreported Milky Way-unbound hypervelocity stars (`P_unbound >= 0.80`) that survive strict astrometric, spectroscopic, binary-orbit, and epoch-astrometry vetting?

**Why Hypervelocity Stars (and not binary companions or dormant black holes):**
- ESA DPAC publishes day-one performance-verification catalogues for exoplanet candidates (`gaia_exoplanet_candidates`), brown-dwarf/giant-planet companions, and dormant black holes (`bh_two_body_orbit`), leaving zero day-one novelty edge in companion hunting.
- Zero DPAC day-one tables target hypervelocity stars. **S5-HVS1** (Koposov et al. 2020) remains the sole unambiguous Hills-mechanism Galactic-center-ejected benchmark, and 149 Gaia DR3 candidates are catalogued in A&A `aa54784-25`.
- Gaia DR4 expands RVS coverage by nearly an order of magnitude (`312M` rows vs `33.8M` in DR3) and tightens proper-motion uncertainties by `~2.5x`, directly improving unbound discrimination for both bright 6D RVS stars and faint high-tangential-velocity runaways.

---

## 2. Verified Gaia DR4 Pre-Release Schema

Verified directly against the official ESA June 2026 Draft Gaia DR4 Data Model (`gaia-dr4-prerelease-draft-data-model_2026-06-26.zip`, fetched from `https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/dr4-prerelease/` on `2026-12-01`):

| Table | Access | Verified Columns Used | DR4-Specific Notes |
|---|---|---|---|
| `gaiadr4.gaia_source` | TAP | `source_id`, `ra`, `dec`, `parallax`, `parallax_error`, `parallax_over_error`, `tentative_parallax_bias`, `pmra`, `pmra_error`, `pmdec`, `pmdec_error`, `ruwe`, `ipd_gof_harmonic_amplitude`, `ipd_frac_multi_peak`, `unreliable_astrometry`, `blended`, `phot_g_mean_mag`, `bp_rp`, `radial_velocity`, `radial_velocity_error`, `radial_velocity_origin`, `rv_nb_transits`, `rv_expected_sig_to_noise`, `rv_renormalised_gof`, `rv_single_outlier_probability`, `rv_assumed_sb2`, `fraction_double_lined`, `distance_gspphot` | Consolidates only **valid** RVs from `all_source_rvs`; adds `unreliable_astrometry`, `blended`, `rv_single_outlier_probability`, and `rv_assumed_sb2`. |
| `gaiadr4.all_source_rvs` | TAP | `source_id`, `radial_velocity_single`, `radial_velocity_single_error`, `radial_velocity_single_is_valid`, `rv_invalid_reason`, `rv_nb_transits`, `rv_visibility_periods_used`, `rv_expected_sig_to_noise`, `rv_single_outlier_probability`, `rv_renormalised_gof`, `rv_chisq_pvalue`, `rv_assumed_sb2` | Stores both valid and invalid RVs; used only for secondary audit of flagged candidates, never to bypass `gaia_source` validity. |
| `gaiadr4.nss_two_body_orbit` | TAP | `source_id`, `solution_type` | Column renamed from DR3 `nss_solution_type` to `solution_type`; excluded via `NOT EXISTS` on `source_id`. |
| `gaiadr4.epoch_astrometry` | DataLink | `source_id`, `transit_id`, `obs_time_tcb`, `centroid_pos_al`, `centroid_pos_error_al`, `used_by_agis_al`, `multipeak`, `blended` | Retrieved only for top surviving candidates (`<= 50`) to reject multi-peak/blended astrometric false positives. |

**Day-1 Live Schema Gate:** At `2026-12-01T20:39Z`, `https://gea.esac.esa.int/tap-server/tap` returned ESA's official pre-release maintenance page (`"Preparing for Gaia DR4 — Data release deployment in progress"`). When the archive reopens on `2026-12-02 11:00 UTC`, `src/run_hunt.py --mode dr4-day1` executes `verify_table_columns()` against live `tap_schema.columns` for `gaiadr4.gaia_source` and `gaiadr4.nss_two_body_orbit` before submitting any science query, failing closed on any missing column.

**TAP Throttle Cap:** Hard cap of `<= 3` concurrent ADQL jobs (`src/gaia_tap.py:MAX_CONCURRENT_JOBS = 3`) and `<= 50` queued jobs, keeping a safety margin below ESA's `5` parallel / `50` queue ceiling. Every downloaded result is SHA-256 checksummed into a manifest.

---

## 3. Frozen Selection Cuts & Kinematic Model

All selection parameters are frozen in `src/completeness.py:SelectionCuts` and `src/run_hunt.py:build_dr4_day1_queries`.

### 3.1 Shared Astrometric & Binary-Exclusion Cuts
- `parallax > 0` and `parallax_over_error >= 5.0`
- `ruwe < 1.4`
- `ipd_gof_harmonic_amplitude < 0.10`
- `unreliable_astrometry = 'false'`
- `NOT EXISTS (SELECT 1 FROM gaiadr4.nss_two_body_orbit n WHERE n.source_id = g.source_id)`

### 3.2 Two Pre-Registered Discovery Channels
1. **Channel A — Pure Gaia 6D RVS (`dr4_channel_a_rvs_6d`):**
   - `radial_velocity IS NOT NULL`
   - `radial_velocity_error <= 15.0` km/s
   - `rv_nb_transits >= 5` and `rv_expected_sig_to_noise >= 5.0`
   - `rv_single_outlier_probability IS NULL OR rv_single_outlier_probability < 0.10`
   - `rv_assumed_sb2 IS NULL OR rv_assumed_sb2 = 'false'`
   - Heliocentric 3D speed pre-filter: `sqrt(v_tan^2 + radial_velocity^2) >= 400.0` km/s
2. **Channel B — High-Tangential-Velocity Astrometric (`dr4_channel_b_astrometric_vtan`):**
   - Targets faint or hot stars lacking Gaia RVS (e.g. D6-1/D6-2/S5-HVS1-like stars)
   - `v_tan = 4.740470463533349 * sqrt(pmra^2 + pmdec^2) / parallax >= 650.0` km/s
   - Evaluated conservatively with `radial_velocity = 0` km/s as a lower bound on total speed unless external spectroscopy exists.

### 3.3 Galactocentric Frame & Escape-Velocity Model (`src/kinematics.py`)
- **Astropy `Galactocentric` frame:** `galcen_distance = 8.122 kpc`, `z_sun = 20.8 pc`, `galcen_v_sun = (12.9, 245.6, 7.78) km/s`.
- **Primary Milky Way Potential:** Axisymmetric 3-component analytical potential (Hernquist bulge `M = 5.0e9 M_sun`, `a = 0.6 kpc`; Miyamoto-Nagai disk `M = 6.8e10 M_sun`, `a = 3.0 kpc`, `b = 0.28 kpc`; NFW halo `M_s = 5.4e11 M_sun`, `r_s = 16.0 kpc`), yielding `v_circ(R_0) = 228.3 km/s` and `v_esc(R_0) = 553.6 km/s` (escape to infinity, conservative relative to `r_max = 100 kpc` truncated potentials).
- **Heavy-Halo Sensitivity Check:** Monari et al. (2018) reference profile `v_esc_monari(r) = 580.0 * (r / 8.122)^(-0.22)` km/s reported alongside primary `v_esc`.
- **Uncertainty Propagation:** Deterministic Monte Carlo (`N = 2000` draws, fixed seed `20261202`), reporting median `v_gc_kms`, `v_gc_err_kms = 0.5 * (p84 - p16)`, `p_unbound = P(v_gc > v_esc)`, `p_unbound_monari`, and backward leapfrog minimum Galactic-center impact radius `min_gc_impact_kpc` (50 Myr lookback, `dt = 0.1 Myr`).
- **Primary Candidate Acceptance Threshold:** `p_unbound >= 0.80`.

### 3.4 Post-Selection Vetting & Blind Replay Protocol
Every candidate surviving `p_unbound >= 0.80` must pass:
1. DataLink `epoch_astrometry` inspection (`multipeak`, `blended`, AL residual coherence across transits) plus `blended = 0` and `ipd_frac_multi_peak <= 2` check.
2. Novelty cross-match against SIMBAD/CDS and the 149 Gaia DR3 candidates in A&A `aa54784-25` (plus known D6/LP 40-365/S5-HVS1 catalogues).
3. Fresh-context independent replay in `replay/` from raw SHA-256-verified DR4 CSV downloads before any public claim.

---

## 4. Live Gaia DR3 Positive & Negative Control Receipt (Pre-DR4)

Executed live on `2026-12-01T20:39:00Z` via `uv run python -m src.run_hunt --mode dr3-rehearsal`. Because ESA primary TAP returned pre-release DR4 deployment maintenance HTML, the client logged the fallback and queried the official ESA Gaia Partner Data Centre at ARI Heidelberg (`https://gaia.ari.uni-heidelberg.de/tap`).

- **Positive-controls fixture:** `data/dr3_positive_controls.csv` (`SHA-256: 92681beb631e65c5fe31208141933462326cdb3e585ca97feee87121ffb39c8c`)
- **Bound-controls fixture:** `data/dr3_bound_controls.csv` (`SHA-256: f6b87773fa1b338ab3b05028a4b1b7de0c308a9a4010a8b53cb63d4b95526a57`)
- **Full machine receipt:** `verify/dr3_rehearsal_receipt.json`

| Source | Gaia DR3 `source_id` | Mode | `v_gc` (km/s) | `v_esc` (km/s) | `p_unbound` | `p_unbound` (Monari) | `min_gc_impact` (kpc) | Verdict |
|---|---|---|---|---|---|---|---|---|
| **S5-HVS1** | `6513109241989477504` | Live DR3 astrometry + Koposov+2020 `d=8.88±0.25 kpc`, `RV=+1017.0±2.7` | **1721.19 ± 34.92** | 537.88 | **1.000** | **1.000** | **0.0346** (34.6 pc) | Recovered (GC origin) |
| **D6-1** | `5805243926609660032` | Live DR3 parallax + PM (`RV=0` lower bound) | **1750.00 ± 260.68** | 567.16 | **1.000** | **1.000** | 3.1486 | Recovered (Channel B) |
| **D6-2** | `1798008584396457088` | Live DR3 parallax + PM (`RV=0` lower bound) | **1133.00 ± 56.54** | 554.92 | **1.000** | **1.000** | 4.4994 | Recovered (Channel B) |
| **LP 40-365** | `1711956376295435520` | Live DR3 parallax + PM + Raddi+2018 `RV=+498±5` | **837.61 ± 5.68** | 550.58 | **1.000** | **1.000** | 6.1146 | Recovered |
| **5 Bound Disk Controls** | `4066436552945895040` et al. | Live DR3 6D (parallax + PM + RVS RV) | `222.32–260.21` | `554.22–554.57` | **0.000** (all 5) | **0.000** (all 5) | `7.96–8.06` | Rejected (0% FP) |

*Astrophysical note verified on live DR3:* S5-HVS1 (`G = 16.005`) has `parallax = 0.0351 ± 0.0402 mas` (`parallax_over_error = 0.87`) and `radial_velocity = NULL` in DR3. Channel A/B's `parallax_over_error >= 5` cut intentionally trades off faint distant stars (`G >= 16, d >= 8 kpc`) to maintain near-zero false-positive rates without external spectroscopy—a trade-off explicitly quantified in our synthetic completeness curve below.

---

## 5. Pre-Registered Synthetic Completeness Calibration (`src/completeness.py`)

Synthetic Galactic-center radial outflow HVS stars were injected across a 120-cell grid (`6 distances x 4 G-magnitudes x 5 v_gc speeds`, `40` stars/cell, `250` MC draws/star, fixed seed `20261202`, ESA 66-month DR4 noise scaling) and passed through the exact frozen `SelectionCuts` and `evaluate_source_kinematics()` pipeline.

- **Artifact:** `verify/completeness_grid.csv` (`SHA-256: 86659f644359678c6ecbea97684b02e72f6a1b5f88143c5ece5117d0f25a2df5`)
- **Summary:** `verify/completeness_summary.json` (`SHA-256: d4c4e9cf26f995ee2942734ceb9f098436202bc4efc38ba617fab927e73ee92a`)
- **Monotonicity:** `0` inversions across all 120 cells (Channel A, Channel B, and Union).
- **Key Sensitivity Benchmarks (Union Recovery):**
  - `G = 11.0–13.0`, `d <= 8 kpc`, `v_gc >= 800 km/s`: **100.0%** recovery.
  - `G = 14.5`, `d <= 6 kpc`, `v_gc >= 800 km/s`: **100.0%** recovery; **72.5%** at `d = 8 kpc, v_gc = 1000 km/s`; **37.5%** at `d = 10 kpc`.
  - `G = 16.0` (Channel B astrometric-only, no Gaia RVS): **75.0%** at `d = 2 kpc, v_gc = 1000 km/s` (**92.5%** at `1400 km/s`); **72.5%** at `d = 4 kpc, v_gc = 1000 km/s` (**87.5%** at `1400 km/s`); drops to **0.0%** by `d = 8 kpc` due to the `parallax_over_error >= 5` boundary.

---

## 6. Kill Condition & Calibrated-Null Publication Commitment

- **Kill Condition:** Stop on `2026-12-06 23:59 UTC` (or earlier if both pre-registered DR4 channels complete and all surviving candidates fail DataLink `epoch_astrometry`, binary/crowding, or SIMBAD novelty vetting). Do **not** relax `ruwe`, `parallax_over_error`, `rv_nb_transits`, or `p_unbound` cuts post-hoc to manufacture candidates.
- **Calibrated-Null Commitment:** Whether Gaia DR4 yields new vetted hypervelocity star candidates or zero surviving candidates, we commit to publishing the full reproducible repository, SHA-256 TAP receipts, blind-replay log, and calibrated `(distance, G, v_gc)` completeness curve (translating any null result into a concrete upper bound on the local Gaia DR4 HVS population within the calibrated volume).
