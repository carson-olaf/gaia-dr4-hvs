# Gaia DR4 Day-One Hypervelocity Star Hunt — Results & Blind-Replay Audit

- **Execution Date (UTC):** `2026-12-02` (Day 1 of ESA Gaia DR4 public release)
- **Pre-Registration Commit:** [`1ae61e2`](PRE-REGISTRATION.md) (frozen `2026-12-01T20:40:07Z`, prior to archive opening)
- **Data Access:** ESA official public CDN77 Apache Parquet mirror (`https://cdn.gea.esac.esa.int/Gaia/gdr4/`, zero auth, zero HTTP 429s; used after ESA primary TAP `anonymous` returned HTTP 429 on launch day)
- **Independent Blind Replay:** Cross-family standalone verification by Claude Fable 5.2 High ([`replay/blind_replay.py`](replay/blind_replay.py), [`replay/blind_replay_report.json`](replay/blind_replay_report.json))

---

## Executive Verdict

**No new confirmed hypervelocity stars were discovered in Gaia DR4 within our `parallax_over_error >= 5` discovery volume — and our pre-registered raw-parallax pipeline failed as written because Gaia DR4 carries a `-52 to -67 µas` global parallax zero-point bias that `PRE-REGISTRATION.md` §3 omitted.**

Separating the frozen pre-registered run from our exploratory post-hoc zero-point-corrected sweeps:

1. **Pre-registered Channel A (raw parallax, frozen cuts):** Scanned all **1,788 `GaiaSourceWithRv` shards = 84,325,724 stars** (`0` failures, `6m 34s`). Returned **4,753** apparent `p_unbound >= 0.80` survivors (`1,841` at `p >= 0.95`) — overwhelmingly inflated distances caused by inverting raw DR4 parallaxes without subtracting `tentative_parallax_bias`. Pre-registered raw Channel B was intentionally not run once this bias was measured on live DR4 quasars.
2. **Exploratory Channel A-ZP (`GaiaSourceWithRv`, 84,325,724 stars, `0` failures, `4m 24s`):** Subtracting ESA's `tentative_parallax_bias` collapsed `4,753 → 9` survivors (`p_unbound >= 0.80`):
   - **4/9** are conclusively refuted by DR4 epoch RVs (`0` valid epochs or epoch medians `+42.5 / +43.4 km/s` contradicting combined `+759 / +420 km/s`).
   - **3/9** (`5862461931932192512`, `5863010278987618944`, `4305505432068898048`) are Galactic-plane (`|b| <= 1.44°`) LPV/Herbig/emission-line stars (`UCAC2 4136878` `Em*`, `ApEmission = HerbigStar`) with `66–108 km/s` epoch-RV IQR, `92–280 km/s` RV amplitude, `rv_renormalised_gof = 11–28`, and bound tangential motions (`p = 0` without RVS RV). They are flagged as likely RVS emission/template-mismatch artefacts pending `RvsMeanSpectrum` or optical inspection, not claimed as HVS.
   - **2/9** (`4042281347643329664`, `4239845346434856960`) are marginal red giants (`p_unbound = 0.837 / 0.834`, Monari heavy-halo `0.735 / 0.737`, bound at Bailer-Jones distances `p = 0.000`) that also appear in Channel B-ZP.
3. **Exploratory Channel B-ZP (`GaiaSource`, 2,813 shards = 2,000,033,276 stars, `0` failures, `28m 32s`):** Scanned all two billion DR4 sources for high tangential velocity (`v_tan_zp >= 650 km/s`), yielding `1,839` raw hits (`7` excluded by `NssTwoBodyOrbit`), `1,832` evaluated, and **20** survivors (`p_unbound >= 0.80` at `RV = 0`):
   - **Ranks #1–#3 (the ONLY stars at `p_unbound >= 0.95` across 2.00 billion stars):** All three known Shen et al. (2018) hypervelocity white dwarfs — **D6-3** (`2156908318076164224`, `v_gc_min = 2,723 km/s`), **D6-1** (`5805243926609660032`, `1,539 km/s`), and **D6-2** (`1798008584396457088`, `1,093 km/s`), all at `p_unbound = 1.000` and `p_monari = 1.000`. *(Note: D6-3 has raw `S/N = 4.74` and enters only under the post-hoc ZP-corrected `S/N >= 5.0` cut; D6-1 and D6-2 pass both raw and ZP cuts.)*
   - **0 novel unambiguous HVS (`p_unbound >= 0.95`)** across the entire calibrated two-billion-star DR4 `S/N_zp >= 5.0` sky.
   - **17 novel marginal boundary-tail stars (`0.821 <= p_unbound <= 0.935`, `27` unique ZP survivors across both channels after accounting for the 2-star overlap):** Smoothly continue the `1,832`-star halo noise tail (`28` in `[0.70, 0.80)`, `12` in `[0.80, 0.90)`, `5` in `[0.90, 0.95)`, `0` novel in `[0.95, 1.00]`). None are claimed as confirmed HVS; every single one drops to `p = 0.49–0.67` under a `+1σ` parallax shift, and only `4/17` (`6/17` at `RV = 0`) survive a `+0.010 mas` ZP shift. We publish the cleanest spectroscopic follow-up targets below with full caveats.
4. **Live Gaia DR4 Positive Controls (`verify/dr4_controls_receipt.json`):** S5-HVS1's Gaia DR4 parallax moves from `0.0406 ± 0.0264 mas` raw (`2.73σ` from Koposov+2020) to **`0.1041 ± 0.0264 mas`** after subtracting `tentative_parallax_bias = -0.06349 mas` (**`0.32σ`** from Koposov+2020's `1 / 8.88 kpc = 0.1126 mas`), and its 66-month DR4 proper motion tightens its backward orbit from `34.6 pc` (DR3) to **`16 pc` (`0.016 kpc`) from the Galactic Center**. All `5/5` bound disk controls stay at `p_unbound = 0.000`.

---

## 1. Live Gaia DR4 Parallax Zero-Point Discovery & Calibration

Our pre-registered Channel A run (`src/cdn_sweep.py`) implemented `PRE-REGISTRATION.md` §3 verbatim using raw `parallax`. Because ESA's Gaia DR4 astrometry carries a systematic negative parallax bias (`tentative_parallax_bias ≈ -0.050 to -0.065 mas`, Lindegren et al. 2026), raw parallax inversion systematically overestimates distances for `plx < 0.2 mas` stars, creating **4,753** apparent unbound stars (`1,841` at `p >= 0.95`) in raw Channel A.

We verified the sign (`parallax_corr = parallax - tentative_parallax_bias`) and magnitude directly on live DR4 CDN77 tables in region `000` (`verify/dr4_quasar_bias_receipt.json`) and on S5-HVS1 (`verify/dr4_controls_receipt.json`):

| Calibration Sample | N | Median Raw `parallax` (mas) | Median `tentative_parallax_bias` (mas) | Median Corrected `parallax_corr` (mas) | Notes & Caveats |
|---|---:|---:|---:|---:|---|
| `VariAgn` quasars (shard `000`) | 8,726 | `-0.05244` | `-0.05200` | `+0.00284` | `0.54σ` from zero; single sky shard (`000`) |
| `QsoCandidates` (`RUWE < 1.4`, shard `000`) | 3,219 | `-0.06740` | `-0.05492` | `-0.01000` | `-1.15σ` from zero; residual `~10 µas` motivates ZP-shift sensitivity test |
| **S5-HVS1** (`6513109241989477504`) | 1 | `+0.04057 ± 0.02643` | `-0.06349` | `+0.10406 ± 0.02643` | Matches Koposov+2020 `0.11261 mas` to `0.32σ` (vs `2.73σ` raw) |

*Calibration caveat (flagged by blind replay):* Both quasar samples come from sky region `000` (faint `G ~ 17–21` quasars) plus one bright blue star (S5-HVS1). The `tentative_parallax_bias` residual for bright red giants (`G = 13–15, bp_rp ~ 1.9`) is not independently anchored here and carries at least `~10 µas` systematic uncertainty.

---

## 2. Explicit Pre-Registration Deviations (Honest Accounting)

Per `PRE-REGISTRATION.md` §6 and our blind-replay audit (`replay/blind_replay_report.json`, check `preregistration_compliance_deviations: FAIL`), the exploratory ZP-corrected sweeps deviate from the frozen pre-registration in four explicit ways:

1. **Post-hoc zero-point correction:** `PRE-REGISTRATION.md` §3 did not include `tentative_parallax_bias`. Channels A-ZP and B-ZP were executed after raw Channel A exposed the `-52 to -67 µas` bias.
2. **Effective relaxation of raw `parallax_over_error >= 5.0`:** Because `tentative_parallax_bias` is negative for all selected stars (`-0.070 to -0.032 mas`), cutting on `parallax_corr / parallax_error >= 5.0` admits stars that failed the frozen raw `S/N >= 5.0` cut (`27,466 / 47,804` A-ZP rows; `1,173 / 1,839` B-ZP rows; `15 / 27` unique ZP survivors, including D6-3 at raw `S/N = 4.74` and `14 / 17` novel B-ZP stars). Under the strict raw `S/N >= 5.0` cut + ZP-corrected kinematics, only **D6-1**, **D6-2**, and **3** marginal B-ZP stars (`p` in `0.835–0.897`) remain.
3. **Raw Channel B omitted:** Rather than running a known-broken raw-parallax scan across 2.0B stars, we ran Channel B only with ZP correction.
4. **Access route & vetting adjustments:** Used ESA's official CDN77 Parquet mirror (`duckdb` `httpfs`) instead of ESA TAP (HTTP 429), and vetted survivors using DR4 Parquet auxiliary tables (`AllSourceFlags`, `ApClass`, `ApEmission`, `ApXp`, `ApRvs`, `SpuriousSignal`, `AllSourceRvs`, `RvsEpochParametersSingle`, `Non-single_stars/*`, `EpochAstrometryGoldenSample`) plus SIMBAD/VizieR instead of ESA DataLink.

---

## 3. Live Gaia DR4 Positive & Negative Controls (`verify/dr4_controls_receipt.json`)

| Source | `source_id` | `G` | `plx_raw → plx_corr` (mas) | `S/N_zp` | `v_tan_zp` (km/s) | Pure DR4 `v_gc` (`RV=0`) | With Lit. Priors `v_gc` | `p_unbound` | `b_min` (kpc) | Channel B-ZP Auto-Recovery |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **S5-HVS1** | `6513109241989477504` | 16.03 | `0.0406 → 0.1041` | 3.94 | 1,608.9 | 1,573.4 | **1,718.2** | **1.000** | **0.016** (16 pc) | Excluded by `S/N_zp >= 5` cut (as calibrated) |
| **D6-1** | `5805243926609660032` | 17.43 | `0.5388 → 0.5924` | 11.87 | 1,693.6 | **1,546.4** | 1,546.4 | **1.000** | 3.27 | **Recovered (#2)** (raw & ZP) |
| **D6-2** | `1798008584396457088` | 16.99 | `1.1569 → 1.2125` | 27.24 | 1,014.7 | **1,115.9** | 1,115.9 | **1.000** | 4.52 | **Recovered (#3)** (raw & ZP) |
| **D6-3** | `2156908318076164224` | 18.28 | `0.3160 → 0.3688` | 5.51 | 2,718.7 | **2,732.4** | 2,732.4 | **1.000** | 2.73 | **Recovered (#1)** (ZP cut; raw `S/N = 4.74`) |
| **LP 40-365** | `1711956376295435520` | 15.62 | `1.6258 → 1.6822` | 101.67 | 441.4 | 526.8 | **830.6** | **1.000** | 6.16 | Below `v_tan >= 650` cut (needs external RV) |
| **5 Bound Disk Controls** | `4066436552945895040` et al. | 9.3–10.6 | `10.96–19.13` | `> 400` | — | — | `222.4–260.3` | **0.000** (5/5) | — | **Rejected (0% FP)** |

---

## 4. Channel Summaries & Vetting

### 4.1 Sweep Funnel Across All Three Runs

| Channel | Table | Shards (Failed) | Stars Scanned | Raw Hits | `NssTwoBodyOrbit` Excluded | Evaluated | `p_unbound >= 0.80` | `p_monari >= 0.80` | `p_unbound >= 0.95` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Channel A (Pre-reg, raw)** | `GaiaSourceWithRv` | 1,788 (0) | 84,325,724 | 172,077 | 2,092 | 169,985 | 4,753 | 3,593 | 1,841 |
| **Channel A-ZP (Exploratory)** | `GaiaSourceWithRv` | 1,788 (0) | 84,325,724 | 47,804 | 380 | 47,424 | **9** | 7 | 7 (all RVS-flagged) |
| **Channel B-ZP (Exploratory)** | `GaiaSource` | 2,813 (0) | 2,000,033,276 | 1,839 | 7 | 1,832 | **20** | 8 | **3** (D6-3, D6-1, D6-2) |

### 4.2 Channel A-ZP Survivors (`9` stars; `verify/dr4_channel_a_zp_vetted_survivors.csv`)

| `source_id` | `G` | `(l, b)` | `S/N_zp` | `v_gc` (km/s) | `p` / `M` | `RV` (km/s) | Epoch RV (`valid/tot`, med, IQR) | `rv_amp` / `gof` | Flags / SIMBAD | Disposition |
|---|---:|---|---:|---:|---|---:|---|---|---|---|
| `5862461931932192512` | 13.75 | `(305.6, -0.1)` | 28.2 | `1100 ± 10` | `1.00 / 1.00` | `-906.6` | `23/36`, `-937.3`, `67.5` | `92.0` / `28.0` | `LPV`, `HerbigStar`, SIMBAD `Em*` | **Likely RVS artefact** (bound without RV; needs `RvsMeanSpectrum` check) |
| `2263817205195935232` | 16.03 | `(104.7, +21.2)` | 246.3 | `886 ± 8` | `1.00 / 1.00` | `+659.1` | **`0/49`** valid | `None` | `SOLARLIKE` (`VariFlaringStar`), SIMBAD `Y*O` | **Refuted** (`0/49` valid epoch RVs, 186 pc M dwarf) |
| `5966343309464724224` | 15.36 | `(344.3, +0.2)` | 11.0 | `730 ± 13` | `1.00 / 1.00` | `+759.3` | `9/21`, **`+42.5`**, `227.1` | `389.6` | `DSCT\|SXPHE` | **Refuted** (epoch median `+42.5` contradicts `+759.3`) |
| `5863010278987618944` | 13.85 | `(303.1, -0.1)` | 23.9 | `728 ± 8` | `1.00 / 1.00` | `-520.1` | `25/28`, `-523.2`, `65.6` | `279.8` | `LPV`, Galactic plane `b = -0.1°` | **Likely RVS artefact** (LPV `280 km/s` RV amp; bound without RV) |
| `1979296611339084672` | 13.39 | `(94.9, -1.3)` | 32.2 | `664 ± 12` | `1.00 / 1.00` | `-892.6` | **`0/0`** valid | `127.0` / `26.1` | `LPV`, `beStar`, SIMBAD `Em*` | **Refuted** (`0` valid epoch RVs, known Be `Em*`) |
| `2004993542424302464` | 14.26 | `(102.1, -2.4)` | 33.1 | `663 ± 14` | `1.00 / 1.00` | `+420.3` | `20/38`, **`+43.4`**, `194.4` | `279.4` | `SpuriousSignal f2 = 14.67` | **Refuted** (epoch median `+43.4` contradicts `+420.3`) |
| `4305505432068898048` | 13.28 | `(39.9, -1.4)` | 36.1 | `641 ± 15` | `1.00 / 0.97` | `-793.6` | `12/15`, `-806.0`, `108.3` | `99.1` / `11.0` | `VARIABLE`, `HerbigStar` | **Likely RVS artefact** (Herbig emission star, `108 km/s` IQR; bound without RV) |
| `4042281347643329664` | 13.93 | `(356.2, -4.9)` | 5.6 | `769 ± 181` | `0.84 / 0.74` | `+131.9` | `17/21`, `+133.3`, `12.2` | `68.3` | Also in B-ZP (#19); 93 nbrs `<14"`, BJ `6.7 kpc` | **Marginal bulge giant** (fails Monari; `p = 0.000` at BJ distance) |
| `4239845346434856960` | 13.27 | `(40.3, -10.8)` | 6.9 | `669 ± 120` | `0.83 / 0.74` | `-260.6` | `27/27`, `-259.4`, `5.8` | `13.1` / `2.4` | Also in B-ZP (#14); `LPV`, `RUWE 1.01→1.21`, `sp_f2=8.94` | **Marginal halo giant** (fails Monari; `p = 0.000` at BJ `7.0 kpc`) |

### 4.3 Channel B-ZP Survivors (`20` stars; `verify/dr4_channel_b_zp_forensic_vet.json`)

The `p_unbound` distribution across all **1,832** evaluated Channel B-ZP stars shows a smooth halo noise tail up to `0.95` followed by a clean gap before the three known D6 white dwarfs:

```
[0.00, 0.20): 786 | [0.20, 0.50): 811 | [0.50, 0.70): 187 | [0.70, 0.80): 28
[0.80, 0.85):   6 | [0.85, 0.90):   6 | [0.90, 0.95):   5 | [0.95, 1.00):  0 | 1.000: 3 (D6-3, D6-1, D6-2)
```

- **True RV-agnostic lower bound (`v_gc_min`):** Setting heliocentric `RV = 0` is *not* a true lower bound on Galactocentric speed when `v_sun · r_hat != 0`. Evaluating `v_gc_min` analytically (minimized over all `RV ∈ (-∞, +∞)`) and substituting real 6D DR4 RVs where available drops 2 of the 17 novel stars below `0.80` (`6054799260455052032` at `p_6D = 0.735`; `5351186482396680704` at `p_min = 0.663`, also in `NssMultiplicity`), leaving **15** novel boundary-tail stars (`0.817 <= p_min <= 0.922`).
- **Fragility to parallax noise and ZP residuals:** Every one of the 17 novel stars drops to `p = 0.49–0.67` if parallax shifts `+1σ` closer, and adding `+0.010 mas` (the size of our `QsoCandidates` residual) leaves only **4/17** at `p >= 0.80` under the RV lower bound / 6D (`6/17` at `RV = 0`).
- **Priority spectroscopic follow-up subset (not claimed as confirmed HVS):** Within the 15 boundary-tail stars, the following **6** have zero SIMBAD/HVS/NSS flags, zero blending/multipeak, and either survive the Monari heavy-halo check under `v_gc_min` or remain `>= 0.80` under Bailer-Jones photogeometric distances (`d_bj` at `10%` error):

| Rank | `source_id` | `G` | `bp_rp` | `(l, b)` | `S/N_zp` (raw) | `d_zp` / `d_bj` (kpc) | `v_gc_min` or 6D (km/s) | `p_min` / `M_min` | `b_min` (kpc) | Notes |
|---:|---|---:|---:|---|---:|---|---:|---|---:|---|
| #04 | `5832036108757831168` | 14.94 | 1.27 | `(327.9, -6.4)` | 5.4 (2.1) | `10.1 / 7.0` | `823.6` (6D) | `0.922 / 0.840` | 3.88 | DR4 `RV=+103.7` (`0/33` valid epochs); bound at BJ `7.0 kpc` |
| #06 | `5955383545057770240` | 15.57 | 1.60 | `(346.0, -6.8)` | 5.8 (3.6) | `7.0 / 6.3` | `842.2` (6D) | `0.920 / 0.710` | **0.66** | GC-pointing; DR4 `RV=+20.9` (`0/18` valid epochs); `p_bj = 0.81` |
| #09 | `3616623842057617792` | 16.14 | 0.67 | `(322.4, +50.1)` | 5.8 (4.2) | `5.0 / 3.6` | `732.8` (LB) | `0.884 / 0.814` | 6.27 | High-`b`, isolated, `sp_f2=0.25`; survives Monari LB; bound at BJ `3.6 kpc` |
| #11 | `3685588097569603328` | 16.41 | 0.65 | `(307.3, +61.1)` | 5.4 (4.1) | `4.4 / 4.1` | `704.1` (LB) | `0.867 / 0.802` | 8.05 | High-`b`, isolated, `sp_f2=None`; survives Monari LB **and** BJ (`p_bj = 0.81`) |
| #13 | `6856247167250305664` | 15.13 | 0.96 | `(23.6, -32.3)` | 5.5 (3.1) | `8.1 / 8.5` | `728.2` (6D) | `0.889 / 0.750` | 5.49 | Isolated; `d_bj = 8.46 > d_zp = 8.14 kpc` (`p_bj = 0.98`); `0/29` valid RV epochs |
| #15 | `1518135183809719552` | 16.83 | 0.77 | `(151.0, +81.0)` | **8.1** (6.8) | `2.9 / 3.0` | `637.3` (LB) | `0.835 / 0.750` | 7.86 | North Galactic Pole, passes raw `S/N >= 5`, `sp_f2=None`, `d_zp/d_xp/d_bj` agree (`p_bj = 0.91`) |

*(Sensitivity note from blind replay: across all 17 novel B-ZP stars, the count surviving `p >= 0.80` at Bailer-Jones `rpgeo` under `v_gc_min`/6D depends on the assumed distance error — `6` at fixed median, `5` at `10%` error (`4` excluding `NssMultiplicity`-flagged `#20`), and `3` at `15%` error.)*

---

## 5. Independent Blind Replay Summary (`replay/blind_replay.py`)

Executed independently from scratch in `numpy` (without importing `src/kinematics.py`) by Claude Fable 5.2 High on `2026-12-02T16:15:01Z`:

- **20 / 22 checks PASS:** All `8/8` SHA-256 checksums match; all `219,241` evaluated rows across raw Channel A, A-ZP, and B-ZP independently replay within `max |Δp| = 0.0005` (1 MC draw) and `max |Δv_gc| = 0.0054 km/s`; zero ZP sign inversions across `49,643` raw rows; live CDN spot-check of D6-3 and S5-HVS1 matches on-disk CSVs to every digit; all 17 novel B-ZP stars remain `>= 0.80` (`min 0.811`) with `50,000` MC draws and a fresh RNG seed.
- **1 / 22 check FAIL:** `preregistration_compliance_deviations` — documented transparently in Section 2 above.
- **1 / 22 check UNVERIFIED:** Exact Bailer-Jones survivor count (because `dr4_channel_b_zp_forensic_vet.json` stored median distances rather than posterior draws) — reconciled above by reporting exact error-sensitivity counts (`6 / 5 / 3`).

---

## 6. SHA-256 Verification Receipts

| Artifact | SHA-256 |
|---|---|
| `data/dr4_channel_a_raw_candidates.csv` | `04d5010de76e13e9410266cecbaed12b887de8ac58e63b25fe393f6915ad1739` |
| `verify/dr4_channel_a_kinematics.csv` | `1e0105491d81fcba22faeeda9826f416d12c0a6a8ed8cd6bdec26691a01ecd63` |
| `data/dr4_channel_a_zp_raw_candidates.csv` | `4bfb586ca7c62640d5134ce7f067d8cfc24cbb95b7a32df759f5efe2591a4ae5` |
| `verify/dr4_channel_a_zp_kinematics.csv` | `b9600ea7d76f77fd4b7ba29965cf46562f48a94c439c4417bc169124a3ce28a8` |
| `verify/dr4_channel_a_zp_vetted_survivors.csv` | `1295fdd20ef0e92e83e2888c0d04021f39de37c172692e2762608c3b279897b9` |
| `data/dr4_channel_b_zp_raw_candidates.csv` | `01ec869b654b2b40245a649acdac26382ea2cf8615117cf7fdc4b7fd7637c677` |
| `verify/dr4_channel_b_zp_kinematics.csv` | `743ffe9344a9fa79d1a76fafcc22edddf491af37f3f6d595950df81979ae2a02` |
| `verify/dr4_channel_b_zp_vetted_survivors.csv` | `84964b99b028d024e8d6a0b341e6138a37d455a3486e7f7c4fe4cff50a187a1e` |
| `verify/dr4_controls_receipt.json` | `96e1c537ecebbc8bbec4323cf2ee243b3f32b6e751c49455118826f9b098dcaa` |
| `verify/dr4_quasar_bias_receipt.json` | `702505b26aef87ca6a72eb2f0ee666c2de492dea02c2cf87bd04e9fc8c7525e2` |
| `verify/dr4_channel_b_zp_forensic_vet.json` | `ccca5981eb07748d6de86e15ca332b5f719d762836c4c220ccbff5b5104f1195` |
| `replay/blind_replay_report.json` | `e3617a9f86e02582a22c2912fec033612316fe92038039c36f234e638f42521a` |
