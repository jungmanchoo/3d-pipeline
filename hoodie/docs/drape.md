# Drape calculators and batch (plan steps 3b-3g)

PatternSpec + BodyArtifact -> draped GLB + metrics, with GarmentCode and NeDO, then the Phase 3 checks. Untagged statements are [I].

## Plan deviations

| Plan text | Now | Why |
|---|---|---|
| 3c bodies "teammate A, teammate B" | `bodym-a`, `bodym-b`: two BodyM test-A subjects, tape-fitted from their 4 BodyM measurements + height (`fit_body`) | Teammates' tape values do not exist (D-09). Rule: the first male and the first female subject whose BodyM chest is below the S chart chest (98 cm), so every size is wearable. BodyM data is CC BY-NC 4.0; bodies stay in `artifacts/` |
| 3c "synthetic" | `synthetic-01`: the default adult Anny body | the S0.5/S0.2 body |
| 3f' non-A pose | NeDO only: body moves from A45 to arms 20 deg during the drape | GarmentCode panel placement assumes A45 sleeves (S0.5); NeDO takes a moving body (S0.2 rollout) |
| 3g "chart with known expected ease" | the synthetic body against the fixture chart: expected ease = chart chest - measured body chest | the same jobs as 3c |
| "NeDO init per S0.2 outcome" = panel init | **sewn init**: NeDO starts from the GarmentCode A45 drape of the same body and pattern (lead decision 2026-12-20) | panel init fails with the chart patterns, see "NeDO init" |

## NeDO init (decided 2026-12-20)

**NeDO depends on the GarmentCode drape.** Its result starts from it, so the two calculators are not independent, and a NeDO drape costs GarmentCode's time plus its own. Phase 4 (AC-13) must report NeDO alone and GC + NeDO.

[V] synthetic body, size M, expected chest ease 6.85 cm (`.omc/scripts/nedo_variants.py`, not committed; GarmentCode drape and patterns of this change, one run unless noted):

| Variant | Ease cm | Max edge ratio | Note |
|---|---|---|---|
| panel init, 1500 steps (S0.2) | 14.28, 14.96 | 1.53, 1.71 | rejected: the wide neckline slides off one shoulder, the shirt turns and its hem rolls (NeDO has no collar attachment) |
| panel init, 3000 steps | 8.67 | 1.41 | rejected: one run only, 15.3 s solver, S0.2 showed more steps do not remove run-to-run variation |
| sewn init, 1500 steps | 7.55, 7.56 | 1.14 | chosen |

## Sleeve opening

The size chart has no sleeve opening. With the template's `sleeve.end_width` 0.5 the flat opening was 9.5 cm (19 cm around), tighter than an upper arm: M stretched to 1.98x at the cuff on the synthetic body and 1.72x on GarmentCode's own reference body [V] (`.omc/scripts/edge_stats.py`, `edge_spike.py`). `end_width` is now 1.0 (about 19 cm flat), pattern-inversion.md.

## Data flow

```
chart.json ─ wedit.drape.pattern ─► <size>/pattern_spec.json + tee-<size>_specification.json
params ─ body.artifact.write_body + drape.placement ─► artifacts/bodies/<id>/{body.obj, body.json, gc_segmentation.json, gc_preset.yaml}
                              DrapeJob (job.json)
   wedit.drape.run ──► calculators/garmentcode/cli.py            (env wedit-gc)
                   ──► calculators/garmentcode/cli.py --boxmesh-only, then calculators/nedo/cli.py (env wedit-nedo)
                   ◄── calc/{garment.obj, garment_segmentation.txt, mesh.npz, calc.json}
                   ──► wedit.drape.checks + wedit.measure, export_glb ─► artifacts/<job_hash>/{garment.glb, metrics.json, manifest.json}
server/scripts/drape_batch.py ─► artifacts/drape_batch/summary.json
```

## CLI contract

```
$WEDIT_GC_PYTHON   calculators/garmentcode/cli.py --job job.json --out DIR [--repeats N] [--nedo-init]
$WEDIT_NEDO_PYTHON calculators/nedo/cli.py        --job job.json --garment DIR --out DIR [--repeats N] [--clip]
```
- `job.json` is a `DrapeJob`. Each CLI checks the sha256 of every file it reads: `body_ref`, `pattern_ref`, the body mesh, both placement files, the pattern specification, `pose_ref` (`calculators/garmentcode/jobfile.py`, stdlib, shared). Non-zero exit with a message on any failure.
- The pattern specification reaches the job hash as `PatternSpec.design_params["specification"]` = FileRef (answers the contracts.md open question; no schema change).
- Body files are cm; each CLI converts to metres. Placement = the rigid panel translation of S0.5 (`panel_shift_cm` in `gc_preset.yaml`). Panel shapes are never changed.
- GarmentCode takes `job.material.params` (all 10 keys of the cotton bundle) and `job.resolution_cm`. It refuses `pose_ref`.
- NeDO uses its own defaults; `job.material` is `nedo-default` with no params, or `nedo-fabric` with tri_ke, tri_ka, density, friction (product-reader.md "Fabric -> material"). Settings: S0.2 except the init (sewn, see "NeDO init"; checkpoint `2026-12-05.pt`, stitch stiffness 100, damping 5 1/s, 1500 steps). `--garment` is the `--nedo-init` output.
- `--clip` (motion fit, D-25; docs/specs/motion-fit.md): needs `job.pose_ref` starting at A45; writes 30 fps `clip<run>.npz` (all frames after output-only push_out, the body per frame, raw depth, projected count, inter-frame jump, D-25 pass per frame) instead of `mesh.npz`; `--repeats` defaults to 1. The body units check (per-frame Y extent 0.5-3.0 m) now applies in all modes. Format and timings: motion-fit.md "NeDO clip mode".
- `--nedo-init` (job calculator `nedo`) drapes once with `PatternSpec.material` on the A45 body (the first frame of `pose_ref` if set) and keeps `DIR/garment/` (box mesh, segmentation, placed specification, sim mesh) and `DIR/calc.json`.

Output (both calculators), cm, Y-up:

| File | Content |
|---|---|
| `garment.obj` | welded draped mesh, vertex order of the GarmentCode box mesh |
| `garment_segmentation.txt` | GarmentCode label per vertex (panel name or stitch ids) |
| `mesh.npz` | `positions` (N,3), `rest_2d` (N,2), `faces`, `weld` (panel vertex -> welded vertex), `panel` (flat panel id) of the unwelded panel mesh; `repeat_positions` (repeats,N,3), every repeat's drape, the last = `positions` (D-15); NeDO also `raw_repeat_positions`, before the final projection |
| `calc.json` | `drape_times_s` (one per repeat), `notes`; NeDO also `init_time_s` (its GarmentCode drape) |

`Metrics.drape_times_s` holds the first 3 of them (contracts.md; AC-13 is judged on their median, unchanged by D-18); `calc.json` keeps all. `drape_times_s`: GarmentCode = its `sim_time` of `run_sim` (all repeats in one process; excludes Python start and rendering); NeDO = `result.json` `seconds` (solver) plus the final projection. The draped mesh is the last repeat. NeDO's `init_time_s` is one GarmentCode drape and is not in `drape_times_s`; the batch summary keeps both.

## Job hash inputs

`env_sha` = sha256 over the calculator's `env.lock.txt` (`pip freeze`) and its CLI sources, so solver settings, checkpoint name and adapter code change the hash. `pinned_shas` = `git rev-parse HEAD` of the checkouts in `third_party/`. `git_sha` = HEAD of this repo (the working tree may be ahead of it).

## Metrics and checks (`server/wedit/drape/checks.py`)

| Value | Definition | Pass |
|---|---|---|
| `penetration_count` | welded vertices deeper than 2 mm inside the body (winding number, CPU warp; moved from `scripts/check_penetration.py`) | 0 (D-06) |
| `blowup.nan_count` | non-finite coordinates in `positions` | 0 |
| `blowup.max_edge_ratio` | max over panel-mesh edges of draped length / flat length (`rest_2d`) | <= 1.5 |
| `blowup.max_bbox_overshoot_cm` | max distance the garment bbox reaches past the body bbox | <= 20 |
| `ease_cm.chest_circumference` | `wedit.measure.slice_circumference` of the torso panels (`*torso`, `main_loop=False`) at the body chest level, minus `measure_body` chest; last repeat (the GLB mesh) | O4, ~~AC-11~~ (D-15) |
| chest-line girth (batch row `body_chest_line_cm`) | D-17: arm-free body hull at the draped garment's underarm (the chest line, where the chart's flat chest is measured; same method as `scripts/chest_profile.py`); last repeat. `tight` = chart chest < this | O4 exclusion |
| AC-11 ease (batch row `ac11_ease_repeats_cm`) | D-15: the same two hulls, both at min(body chest level, garment underarm - 2.5 cm); one value per repeat. Underarm = lowest welded vertex shared by a front torso, a back torso and a sleeve panel | AC-11 |
| contact gap (batch row `contact_gap_cm`) | D-14: p10 distance from the torso section at the body chest level to the body surface | O4 floor |
| worn (summary only) | highest garment vertex at most 5 cm below the body's shoulder line (abs(x) = 12 cm) | true |

A fallen shirt has no penetration, hence "worn". `seam_hem_cm` stays empty until Phase 4a.

- ~~AC-11, per body and calculator: ease S < M < L and each step >= 50% of the chart's chest step (>= 2.5 cm).~~ (body chest level, last repeat; replaced by D-15)
- ~~AC-11 (D-15), per body and calculator: the **median of 3 drapes** of the AC-11 ease S < M < L, each step >= 50% of the chart's chest step (>= 2.5 cm). A job with other than 3 drapes fails.~~ (repeat count replaced by D-18)
- AC-11 (D-15 level, D-18 count), per body and calculator: the **median of 5 drapes** of the AC-11 ease S < M < L, each step >= 50% of the chart's chest step (>= 2.5 cm). A job with other than 5 drapes fails.
- ~~O4: synthetic body, each size and calculator: |ease - (chart chest - body chest)| <= 1.5 cm.~~ (replaced by D-14)
- ~~O4 (D-14), every size.~~ (tight sizes excluded by D-17)
- O4 (D-14, D-17): synthetic body, each size that is not `tight`, each calculator: |ease - max(chart chest - body chest, contact floor)| <= 1.5 cm. Contact floor = 2 * pi * (smallest contact gap over that calculator's synthetic drapes in the batch), measured by every batch run, not a constant.
- AC-13 branch: any `drape_time_median_s` (NeDO: plus `init_time_s`) > 30 s -> add pre-computed A45 drapes per size.

## Decisions (user, 2026-12-20)

- **D-14 (O4):** expected ease = max(chart chest - body chest, contact floor). Why: cloth does not lie closer to the skin than the collision thickness lets it, and a hull offset by d grows by 2*pi*d, so an expected ease below that is not reachable ("Investigation", synthetic S: GC gap 0.34 cm -> +2.15 cm). The 1.5 cm tolerance is unchanged.
- **D-15 (AC-11):** measure garment and body chest at min(body chest level, garment underarm - 2.5 cm) and judge the median of 3 drapes. Why: on bodym-b the body chest level is above the draped underarm (the cut runs through the armholes) and one drape per job is noise-limited ("Investigation", bodym-b NeDO). O4 keeps the body chest level (D-15 names AC-11 only).
- **D-17 (O4):** a size whose chart chest is below the body chest (negative chart ease: the cloth must stretch) is not judged by O4; the batch summary reports its ease and `tight: true`. Other sizes keep the D-14 rule. "Body chest" here is the body girth at the garment's chest line (`body_chest_line_cm`), not `measure_body` chest at the bust point. Why: the decision was taken on synthetic S, chart 98 < 99.0 at the shirt's chest line, 2.5 cm above the bust-point level where the body is 96.2 ("Investigation": flat S stretched x1.047 there, x1.032 at the level). Under D-14 S still failed with the measured floor (GC 4.59 vs 2.01, NeDO 4.03 vs 1.85).
- **D-18 (AC-11):** judge the median of 5 drapes per job (was 3, D-15); the D-15 level stays. Why: bodym-b GarmentCode failed on a M->L step of 2.25 < 2.5 with M repeats spanning 23.30-24.91.
- NeDO's ~~3~~ 5 repeats share one GarmentCode init, so their spread leaves out the init's spread.

## Material (3e)

One bundle `cotton` = the material block of GarmentCodeRC `assets/Sim_props/default_sim_props.yaml` (values in contracts.md), constant `COTTON` in `wedit/drape/pattern.py`.

## Tests

| Test | Expected | Marker |
|---|---|---|
| `test_drape.py`: edge ratio | unit square, one corner moved so one edge is 2 long -> 2.0 | fast |
| bbox overshoot | body box -10..10, garment point x = 35 -> 25.0 | fast |
| torso chest | 64-gon tube radius 20 labelled torso + a tube labelled sleeve -> 125.61 cm, sleeve ignored | fast |
| AC-11 rule | chart 98/103/108: eases 2, 7, 12 pass; 2, 4, 12 fail | fast |
| AC-11 level (D-15) | body level 135.0, underarm 136.0 -> 133.5; body level 129.2, underarm 134.0 -> 129.2; underarm = lower of the two armpit vertices | fast |
| ~~AC-11 median (D-15)~~ | ~~L repeats 12, 12, 8.5 (last 8.5) pass; M repeats 4, 4, 7 (last 7) fail; 1 repeat fails~~ (D-18) | fast |
| AC-11 median (D-18) | L repeats 12, 12, 12, 8.5, 8.5 pass; M repeats 4, 4, 4, 7, 7 fail; 3 repeats fail | fast |
| O4 tight (D-17) | body chest 96, girth at the chest line 99: chart 98 is tight, not judged; chart 99 is judged | fast |
| chest-line girth (D-17) | tubes radius 20 (y 80..125) and 25 (y 126..150), underarm 130 -> 64-gon of radius 25 = 157.02 cm | fast |
| O4 floor (D-14) | chart 98, body 96.15, gap 0.34 -> floor 2.14: ease 3.6 passes, 3.7 fails; gap 0.1 -> expected 1.85 | fast |
| contact gap (D-14) | cylinder radius 20.5 around a radius-20 cylinder -> 0.5 | fast |
| repeat limit (D-18) | both calculator CLIs accept `jobfile.MAX_REPEATS` = 5 >= the AC-11 count | fast |
| timed repeats | 5 times -> the first 3 go into `Metrics.drape_times_s` | fast |
| placement preset | height 180, shoulder delta +10, reference height 171.99 -> `head_l` = 180 - (ref neck + 10) | fast |
| job file | a wrong sha256 -> error naming the file | fast |
| `test_drape_checks.py`: `COTTON` equals the GarmentCode yaml | 10 values | gpu |
| batch summary: AC-14 + blow-up + worn for 18 jobs, AC-11 for 6 groups, O4 for 6 jobs | as above | gpu, local |

## Run

```
cd server && uv run python scripts/drape_batch.py            # builds bodies, patterns, 18 A45 jobs + the arms-20 job
cd server && uv run pytest -q -m gpu tests/test_drape_checks.py
```

## Status

Built (2026-12-20): calculator CLIs, adapter, placement, checks, batch, material bundle. 18 A45 drapes + the arms-20 drape ran. ~~**Two criteria are not met**; no criterion was changed.~~ D-14 and D-15 ("Decisions") changed O4 and AC-11; ~~**with the new rules O4 still fails at size S (both calculators) and AC-11 fails on bodym-b GarmentCode** ("Results with D-14 and D-15").~~ With D-17 and D-18 O4 and AC-11 pass and one AC-14 vertex fails ("Results with D-17 and D-18"). ~~One AC-14 vertex fails.~~ With the NeDO final projection every criterion passes ("Results with the NeDO projection"). The table and criteria rows directly below are the 6db9c8a run under the old rules.

[V] `cd server && uv run python scripts/drape_batch.py`, then one rerun of `bodym-a S garmentcode` (first try: GPU memory allocation failed while another session used the GPU). Machine under load from other sessions.

| Body | Size | Calculator | Chest ease cm | Body / chart chest | Pen >2mm | Max edge | Overshoot cm | Time s | + GC init s | times_s |
| bodym-a | S | garmentcode | 7.99 | 89.5 / 98 | 0 | 1.09 | 0.3 | 8.8 | - | 9.4/8.8/8.8 |
| bodym-a | S | nedo | 8.26 | 89.5 / 98 | 0 | 1.19 | 0.2 | 6.9 | 9.7 | 8.2/6.9/6.4 |
| bodym-a | M | garmentcode | 11.25 | 89.5 / 103 | 0 | 1.11 | 1.9 | 10.5 | - | 11.1/10.5/10.3 |
| bodym-a | M | nedo | 12.05 | 89.5 / 103 | 0 | 1.20 | 0.9 | 6.5 | 9.9 | 6.4/6.5/6.8 |
| bodym-a | L | garmentcode | 14.40 | 89.5 / 108 | 0 | 1.13 | 3.0 | 12.0 | - | 12.0/12.9/10.9 |
| bodym-a | L | nedo | 15.12 | 89.5 / 108 | 0 | 1.21 | 2.4 | 7.1 | 11.4 | 8.8/7.0/7.1 |
| bodym-b | S | garmentcode | 15.26 | 81.7 / 98 | 0 | 1.27 | 0.3 | 9.4 | - | 9.8/9.4/9.2 |
| bodym-b | S | nedo | 14.01 | 81.7 / 98 | 0 | 1.27 | 0.2 | 6.7 | 10.2 | 6.8/6.7/6.7 |
| bodym-b | M | garmentcode | 18.91 | 81.7 / 103 | 0 | 1.24 | 0.3 | 9.7 | - | 9.7/9.5/10.6 |
| bodym-b | M | nedo | 17.48 | 81.7 / 103 | 0 | 1.27 | 0.2 | 6.9 | 10.3 | 6.8/6.9/7.0 |
| bodym-b | L | garmentcode | 21.54 | 81.7 / 108 | 0 | 1.18 | 0.5 | 11.7 | - | 11.7/10.4/12.1 |
| bodym-b | L | nedo | 19.04 | 81.7 / 108 | 0 | 1.24 | 0.2 | 7.3 | 11.5 | 7.2/7.3/7.3 |
| synthetic-01 | S | garmentcode | 4.60 | 96.2 / 98 | 0 | 1.29 | 0.4 | 9.4 | - | 10.3/9.4/9.2 |
| synthetic-01 | S | nedo | 4.04 | 96.2 / 98 | 0 | 1.21 | 0.2 | 6.8 | 10.3 | 6.8/6.8/6.7 |
| synthetic-01 | M | garmentcode | 7.87 | 96.2 / 103 | 0 | 1.19 | 0.4 | 9.4 | - | 9.8/9.2/9.4 |
| synthetic-01 | M | nedo | 7.55 | 96.2 / 103 | 0 | 1.14 | 0.2 | 6.6 | 9.6 | 6.6/6.7/6.5 |
| synthetic-01 | L | garmentcode | 11.31 | 96.2 / 108 | 0 | 1.31 | 2.0 | 10.5 | - | 11.2/10.1/10.5 |
| synthetic-01 | L | nedo | 11.65 | 96.2 / 108 | 0 | 1.15 | 0.8 | 6.6 | 10.9 | 7.0/6.4/6.6 |
| synthetic-01-arms20 | M | nedo | 8.02 | 95.0 / 103 | 0 | 1.16 | 0.2 | 6.3 | 9.4 | 6.4/6.3/6.3 |

| Criterion | Result |
|---|---|
| AC-14 penetration 0 | met, 19/19 |
| Blow-up rules | met, 19/19 (no NaN, max edge 1.31, overshoot 3.0 cm) |
| Garment stays on | met, 19/19 |
| AC-13 30 s | met (max total 18.8 s), branch not triggered |
| AC-11 ease S<M<L, step >= 2.5 cm | 5/6 groups. **Fails: bodym-b NeDO**, steps 3.47 and 1.56 |
| O4 synthetic ease within 1.5 cm | 4/6. **Fails: size S**, GarmentCode +2.75 (4.60 vs 1.85), NeDO +2.19 (4.04 vs 1.85); M +1.02 / +0.70, L -0.54 / -0.20 |

Why the two fail: see "Investigation" below. ~~First guess: O4 S fails because the chest level is at the bottom of the armholes, where the sleeves pull the torso panels.~~ Wrong for the synthetic body: its chest level is 1.3-3.0 cm below the draped underarm, and the torso cut there is the full chart chest.

Open:
- ~~GarmentCode's drape is the last of 3 repeats; NeDO's is too. Run-to-run spread of the ease was not measured for GarmentCode.~~ AC-11 reads all ~~3~~ 5 repeats (D-15, D-18); spreads in the table below. The GLB, `ease_cm` and O4 are still the last repeat.
- The GLBs were not opened in three.js; NeDO labels come from the box mesh, not checked visually.
- `-m gpu` batch check reads `artifacts/drape_batch/summary.json`; it does not rerun drapes.
- Sleeve opening: chosen from one upper-arm fit argument, not from a brand's measurement [?].

## Results with D-14 and D-15 (2026-12-20)

[V] `cd server && uv run python scripts/drape_batch.py`, code of 656e425, `artifacts/drape_batch/summary.json` (exit 1, 4 failures). Other sessions changed `wedit/body` around the run; the tape-fitted bodies have the same chest as before (89.5 / 81.7). RTX 5070. Other sessions shared the machine (load average up to 27 during the NeDO half: another worker's BodyM photo fits), so times are upper values.

| Body | Size | Chart | GC ease | GC AC-11 median (repeats) | GC gap | NeDO ease | NeDO AC-11 median (repeats) | NeDO gap |
|---|---|---|---|---|---|---|---|---|
| bodym-a | S | 98 | 8.02 | 8.63 (8.60/8.76/8.63) | 0.34 | 8.26 | 11.26 (11.25/11.26/11.26) | 0.18 |
| bodym-a | M | 103 | 11.63 | 13.20 (13.19/13.39/13.20) | 0.35 | 12.04 | 16.83 (16.83/16.86/16.81) | 0.19 |
| bodym-a | L | 108 | 14.52 | 18.10 (18.10/17.70/18.45) | 0.36 | 15.48 | 21.89 (21.89/21.89/21.89) | 0.19 |
| bodym-b | S | 98 | 15.46 | 19.55 (19.55/19.55/19.46) | 0.34 | 14.05 | 20.05 (20.05/20.02/20.05) | 0.19 |
| bodym-b | M | 103 | 19.00 | 24.41 (24.91/23.30/24.41) | 0.34 | 17.06 | 25.19 (25.19/24.85/25.45) | 0.19 |
| bodym-b | L | 108 | 21.05 | 26.66 (26.83/26.66/26.47) | 0.35 | 20.66 | 29.10 (29.11/29.10/28.94) | 0.20 |
| synthetic-01 | S | 98 | 4.59 | 4.59 (4.60/4.58/4.59) | 0.32 | 4.03 | 4.15 (4.14/4.15/4.15) | 0.18 |
| synthetic-01 | M | 103 | 7.82 | 7.87 (7.98/7.87/7.82) | 0.34 | 7.57 | 8.32 (8.32/8.32/8.34) | 0.17 |
| synthetic-01 | L | 108 | 11.33 | 11.24 (11.24/11.19/11.33) | 0.34 | 11.66 | 13.29 (13.22/13.29/13.39) | 0.19 |

Ease = `ease_cm` (body chest level, last repeat); gap = `contact_gap_cm`; all cm.

| Criterion | Result |
|---|---|
| AC-14 penetration 0, blow-up, garment stays on | met, 19/19 (max edge 1.31, overshoot 3.1 cm) |
| AC-11 (D-15) | 5/6 groups. **Fails: bodym-b GarmentCode**, median steps 4.86 and 2.25 < 2.5 (the M repeats span 23.30-24.91). bodym-b NeDO now passes (5.14, 3.91) |
| O4 (D-14), floor GC 2.01, NeDO 1.05 cm | 4/6. **Fails: size S**, GarmentCode 4.59 vs expected 2.01 (+2.58), NeDO 4.03 vs 1.85 (+2.18); M +0.97 / +0.72, L -0.52 / -0.19 |
| AC-13 30 s | batch: **bodym-b L NeDO 30.6 s** (12.2 + 18.4 init) under load. The same job alone right after (load average 5-7, `drape_batch.drape("bodym-b", "L", "nedo", 3)`): 7.8 + 12.3 = 20.1 s. No pre-computed drapes added [I: load, not the drape] |

- The floor does not rescue S: at S the cloth is stretched over a body wider than the shirt 2.5 cm above the chest line ("Investigation"), which adds ease on top of the contact offset. The floor is below the +2.15 cm quoted in D-14 because the gap is now the exact distance (GC synthetic p10 0.32 cm, was 0.34 from surface sampling); neither value passes.
- AC-11 eases are larger than `ease_cm` because the body is narrower at the lower level (bodym-b: 77.4-74.6 vs 81.7 at the chest level).
- O4 at size S would fail at the AC-11 level too (synthetic S: level 135.1 GC / 134.9 NeDO, ease 4.59 / 4.15).

## Results with D-17 and D-18 (2026-12-21)

[V] `cd server && uv run python scripts/drape_batch.py` (5 repeats), code of 081dd5f, `artifacts/drape_batch/summary.json` (exit 1, 1 failure). RTX 5070. Then `uv run pytest -q -m gpu tests/test_drape_checks.py`: 1 passed (`COTTON`), 1 failed (the batch test, on that failure).

| Body | Size | Chart | GC girth at chest line | GC tight | GC ease | GC AC-11 median (min-max) | NeDO girth at chest line | NeDO tight | NeDO ease | NeDO AC-11 median (min-max) |
|---|---|---|---|---|---|---|---|---|---|---|
| bodym-a | S | 98 | 90.36 | no | 7.95 | 8.54 (8.51-8.67) | 89.73 | no | 8.26 | 11.27 (11.22-11.30) |
| bodym-a | M | 103 | 90.22 | no | 11.94 | 13.32 (13.31-13.47) | 88.89 | no | 12.03 | 17.13 (17.13-17.13) |
| bodym-a | L | 108 | 89.40 | no | 15.14 | 18.09 (17.45-19.26) | 87.20 | no | 15.04 | 21.94 (21.94-21.94) |
| bodym-b | S | 98 | 81.38 | no | 15.53 | 19.45 (19.38-19.74) | 80.53 | no | 14.01 | 20.10 (19.96-20.11) |
| bodym-b | M | 103 | 80.56 | no | 18.48 | 24.10 (23.65-24.57) | 79.70 | no | 16.99 | 24.41 (24.35-24.44) |
| bodym-b | L | 108 | 80.60 | no | 21.55 | 27.41 (26.39-27.57) | 78.27 | no | 20.04 | 29.14 (29.11-29.43) |
| synthetic-01 | S | 98 | 99.40 | **yes** | 4.54 | 4.57 (4.54-4.59) | 98.78 | **yes** | 4.06 | 4.19 (4.15-4.27) |
| synthetic-01 | M | 103 | 99.43 | no | 7.89 | 7.89 (7.86-7.97) | 98.31 | no | 7.54 | 8.29 (8.26-8.32) |
| synthetic-01 | L | 108 | 99.41 | no | 11.27 | 11.29 (11.27-11.36) | 97.84 | no | 11.65 | 13.25 (13.16-13.28) |

All cm. Ease = `ease_cm` (body chest level, last repeat).

| Criterion | Result |
|---|---|
| O4 (D-14, D-17), floor GC 2.01, NeDO 1.06 cm | met, 4/4 judged. Synthetic S is tight and only reported (GC 4.54, NeDO 4.06) |
| AC-11 (D-15, D-18) | met, 6/6 groups; median steps GC 4.78/4.77 (bodym-a), 4.65/3.31 (bodym-b), 3.32/3.40 (synthetic); NeDO 5.86/4.81, 4.31/4.73, 4.10/4.96 |
| AC-14 penetration 0 | **not met, 18/19**: synthetic-01 L NeDO, 1 welded vertex 3.19 mm deep in the judged (last) repeat |
| Blow-up, garment stays on | met, 19/19 (max edge 1.32, overshoot 3.0 cm) |
| AC-13 30 s | met, no rerun. Largest: synthetic-01 L NeDO 9.5 + 20.0 (GarmentCode init) = 29.5 s, close to the limit |

[V] Penetration recomputed on every repeat of the 18 A45 jobs from `calc/mesh.npz` `repeat_positions` (`checks.depths`, one-off): 2 of 90 drapes have 1 vertex deeper than 2 mm, both NeDO (bodym-b M repeat 1: 2.03 mm; synthetic-01 L repeat 5: 3.19 mm). The batch judges the last repeat only, so only the second one fails.

## NeDO final collision projection (nedopen, 2026-12-21)

NeDO's body contact is a soft penalty, so a drape can end with a vertex inside the body ("Investigation: NeDO penetration"). `calculators/nedo/cli.py` therefore ends every drape (`push_out`, calculators/common/clipout.py) with a projection. D-06 is unchanged.

- Input: the final panel-vertex positions of each repeat (cm) and the job's body mesh (`body.mesh`; for a `pose_ref` job this is the final pose).
- A vertex inside the body (winding number) and at most `MAX_PUSH_CM` = 1.0 cm deep moves to the closest surface point plus `BODY_GAP_CM` = 0.2 cm (NeDO's `body_contact_radius`) towards the outside. Up to 3 passes, for places where one push lands in another body part.
- Vertices outside the body do not move. A vertex deeper than 1.0 cm does not move: that is a failed drape and the penetration check must still report it.
- `mesh.npz` `positions` / `repeat_positions` and `garment.obj` are the projected drape; `raw_repeat_positions` keeps NeDO's own. `calc.json` `notes` has one line with the moved vertex count and the largest move per repeat. `drape_times_s` includes the projection time.

Tests: `test_drape.py`, sphere of radius 10 cm: a point 0.3 cm inside ends 0.2 cm outside (radius 10.2); a point 0.05 cm outside and a point 5 cm inside do not move. `test_drape_checks.py` (`gpu`, `local`): the synthetic L NeDO job, all 5 repeats, 0 vertices deeper than 2 mm (NeDO is not deterministic, so this rerun passed about 4 times in 5 without the projection too; the fast test is the one that fails without it).

## Results with the NeDO projection (nedopen, 2026-12-21)

[V] `cd server && uv run python scripts/drape_batch.py` (5 repeats), calculator code of 4af2b74, `artifacts/drape_batch/summary.json` (exit 0, 0 failures), then `uv run pytest -q -m gpu tests/test_drape_checks.py -k "batch or cotton"`: 2 passed; the NeDO rerun test (`-k synthetic_l_nedo`, before the batch): 1 passed. RTX 5070.

| Body | Size | Chart | GC ease | GC AC-11 median (min-max) | GC time s | NeDO ease | NeDO AC-11 median (min-max) | NeDO time + GC init s |
|---|---|---|---|---|---|---|---|---|
| bodym-a | S | 98 | 8.09 | 8.61 (8.49-8.80) | 9.5 | 8.25 | 11.16 (11.13-11.31) | 6.3 + 9.0 |
| bodym-a | M | 103 | 12.25 | 13.46 (13.27-13.61) | 10.9 | 12.03 | 17.37 (17.35-17.37) | 6.3 + 9.8 |
| bodym-a | L | 108 | 14.32 | 18.16 (17.91-18.37) | 10.3 | 15.36 | 21.60 (21.60-21.60) | 6.4 + 10.6 |
| bodym-b | S | 98 | 15.79 | 19.48 (19.41-19.53) | 11.3 | 13.29 | 19.60 (19.56-19.62) | 6.3 + 9.4 |
| bodym-b | M | 103 | 18.73 | 24.11 (22.96-24.64) | 12.7 | 17.68 | 25.41 (25.17-25.55) | 6.4 + 9.5 |
| bodym-b | L | 108 | 21.47 | 27.16 (26.22-27.68) | 10.4 | 19.81 | 28.84 (28.80-28.86) | 6.7 + 10.4 |
| synthetic-01 | S (tight) | 98 | 4.58 | 4.58 (4.58-4.60) | 9.2 | 4.04 | 4.18 (4.17-4.19) | 6.4 + 9.4 |
| synthetic-01 | M | 103 | 7.95 | 7.95 (7.90-7.98) | 9.0 | 7.54 | 8.31 (8.27-8.32) | 6.4 + 9.3 |
| synthetic-01 | L | 108 | 11.31 | 11.33 (11.29-11.34) | 10.2 | 11.63 | 13.23 (13.16-13.28) | 6.4 + 10.4 |

| Criterion | Result |
|---|---|
| AC-14 penetration 0 | met, 19/19; over every repeat of the 18 A45 jobs 0 of 90 drapes deeper than 2 mm (`server/scripts/nedo_dent_where.py`; was 2 of 90) |
| O4, AC-11, blow-up, garment stays on | met (max edge 1.31, overshoot 3.1 cm) |
| AC-13 30 s | met, max 17.1 s, no rerun. The 29.5 s of the previous batch was not seen again [I: GPU shared then] |

[V] Effect of the projection, NeDO's own drape vs the projected one on the same drapes (`server/scripts/nedo_dent_effect.py`): this batch, 2 of 50 drapes changed (45 A45 + 5 arms-20), one vertex each, at most 0.41 cm; 1 of them was deeper than 2 mm (synthetic L repeat 2: 2.14 mm -> 0). On the D-17/D-18 batch's drapes (`--stored`, before this batch replaced them) 5 of 50 changed, at most 0.52 cm, and 2 -> 0 deeper than 2 mm. Chest ease and AC-11 ease changed by 0.000 cm in every case. `push_out` takes 0.06 s per drape, 0.26 s for the first of a job (`nedo_dent_timing.py`; a first-ever run also compiles the warp kernel once, about 3.5 s).

## Investigation: NeDO penetration (nedopen, 2026-12-21)

[V] artifacts of the D-17/D-18 batch (code 081dd5f) and reruns; scripts (docs/TOOLING.md) `server/scripts/nedo_dent_{where,repro,sign}.py`.

- Where: both final-state vertices are one interior vertex of `right_ftorso` on the middle of the chest, x = -2 cm, z = 11 cm (synthetic-01 L repeat 5: y = 143.0, 3.19 mm; bodym-b M repeat 1: y = 136.4, 2.03 mm). The 1-ring of the synthetic one is 1.3-3.9 mm outside: a single-vertex dent, not a fold or a seam.
- Determinism: none. The 5 repeats of one job share one init and end with different depths (synthetic L: -1.61, -1.83, -0.28, -1.83, +3.19 mm; negative = outside).
- Frequency: 24 reruns of synthetic L NeDO from one fresh GarmentCode init, 0 ended deeper than 2 mm; together with the batch, 1 of 29 (2 of 90 over the batch's A45 drapes).
- Mid-settle (saved every 30 steps): 10 of the first 20 reruns had some vertex deeper than 2 mm at some saved step (up to 3.5 mm; 8.1 mm in one of the 4 later runs), at steps 510-1470, and it came out again. Seen on the chest, the upper arm and near the shoulder (x = -20 cm).
- Ruled out: a wrong inside/outside sign from NeDO's ray-parity query. Parity and winding number agreed on all 2.17M vertex positions of 4 rollouts.
- [I] Cause: body contact is a penalty (stiffness 1000, radius 2 mm) minimised by a learned optimiser, with no hard constraint (DAT truncates cloth-cloth motion only), so single vertices dip in and out and the last step now and then catches one. More settle steps do not remove it: dips still occur at step 1470 of 1500.

## Investigation of the two failures (p3inv, 2026-12-20)

No criterion or threshold was changed. **No measurement bug was found**, so no code changed and the batch was not rerun. Checked against the batch artifacts of 6db9c8a (`artifacts/drape_batch/summary.json` job hashes) and 18 new bodym-b drapes. Scripts (docs/TOOLING.md): `server/scripts/chest_profile.py JOB_HASH...` (sections around the chest level), `contact_gap.py JOB_HASH...` (cloth-to-skin distance), `ease_noise.py RUNS JOB_HASH...` (re-drapes into `.omc/logs/p3inv/`), `noise_levels.py`. The gap min / median below came from the first version of contact_gap.py (surface sampling); the committed one prints the p10 from the exact distance.

### How ease is measured [V]
- Body: `measure_body` chest = convex-hull perimeter of all loops (`main_loop=False`) of the arm-free torso (`torso_faces`, since 86c152c) at the bust-point height (`landmark_levels`) (`server/wedit/measure/landmarks.py`).
- Garment: `checks.garment_chest_cm` = the same hull over the faces of the four `*torso` panels only (sleeve faces left out by label) at the same height (`server/wedit/drape/checks.py`, `run.py`). Same definition on both sides.
- Chart chest = the flat torso width at the underarm (top of the side seam), summed over the four panels (`measure_flat`). Below the underarm the panels are straight: the flat length of the torso cut 10 cm below the chest level is 98.0 / 103.0 / 108.1 cm for S/M/L (`chest_profile.py`, column flat_arc).
- O4 expectation = chart chest - body chest (`checks.failures`).

### O4, synthetic S: a contact and stretch limit, not a bug
Synthetic body: chest level 135.1 cm, body chest 96.2. Draped underarm (vertex shared by front torso, back torso and sleeve): GarmentCode 137.9-138.0, NeDO 136.4-137.4, so the level is 1.3-3.0 cm below the armhole and the cut holds no armhole or sleeve cloth: its flat length is 98.0-98.1 / 103.0 / 108.1 [V] (`chest_profile.py`).

Section per height, S (cm; arc = draped length of the torso cut, flat_arc = the same cut on the flat panels via `rest_2d`) [V]:

| dy from level | body hull | GC hull | GC arc | GC flat_arc | NeDO hull | NeDO arc | NeDO flat_arc |
|---|---|---|---|---|---|---|---|
| -10 | 82.0 | 96.6 | 97.9 | 98.0 | 96.9 | 97.2 | 98.0 |
| -5 | 86.2 | 97.5 | 98.2 | 98.0 | 97.5 | 97.5 | 98.0 |
| -2.5 | 90.6 | 98.4 | 99.1 | 98.0 | 98.3 | 98.4 | 98.0 |
| 0 | 96.2 | 100.8 | 101.2 | 98.1 | 100.2 | 100.2 | 98.0 |
| +2.5 | 99.0 | 102.5 | 102.8 | 98.2 | 101.5 | 99.5 | 96.5 |

The error is stretch (arc - flat_arc) plus the hull-vs-cloth difference (hull - arc), to within 0.1 cm (flat_arc - chart) [V]:

| Size | Calc | Expected | Measured | Stretch | Hull - arc | Sum |
|---|---|---|---|---|---|---|
| S | GC | 1.85 | 4.60 | +3.1 (x1.032) | -0.4 | 4.55 |
| S | NeDO | 1.85 | 4.04 | +2.2 (x1.022) | 0.0 | 4.05 |
| M | GC | 6.85 | 7.87 | +1.6 (x1.015) | -0.6 | 7.85 |
| L | GC | 11.85 | 11.31 | +0.6 (x1.005) | -1.2 | 11.25 |

Why S stretches:
- [V] The body is wider than the S shirt where the shirt's chest line sits: arm-free body hull 99.0 cm at +2.5 cm (the underarm is at +2.9), flat S chest 98. The cloth is pulled 4.7% at +2.5 and 3.2% at the level (GC).
- [V] Touching cloth sits off the skin. Gap from the S torso cut at the level to the body surface, min / p10 / median: GC 0.30 / 0.34 / 0.56 cm, NeDO 0.15 / 0.21 / 0.58 cm (`contact_gap.py`). A hull offset by d grows by 2*pi*d: 2.15 cm (GC) and 1.31 cm (NeDO) of ease before any slack. GarmentCode's `body_collision_thickness` is 0.25 in `default_sim_props.yaml` [I: that it is the cause of the 0.3 cm gap].
- So +1.85 cm cannot be reached at S [I from the two above]: GarmentCode's contact offset alone gives 2.15, and the shirt is tighter than the body 3 cm higher, so it stretches. Expected values at or below ~2*pi*gap are a physics limit of the cloth model, not a measuring error.

Fix options (lead/user call; each changes a criterion or its input, none was done):
1. O4 on cases whose expected ease clears the contact floor (M and L pass today; or a smaller synthetic body for S).
2. Expectation = max(chart - body, 2*pi*gap) with stretch allowed when chart - body is small.
3. Lower `body_collision_thickness`: changes the cotton bundle and the penetration margin; not recommended.

### AC-11, bodym-b NeDO: level crosses the armhole, plus run-to-run noise
bodym-b: chest level 129.2 cm, body chest 81.7. Draped underarm: GC 128.0-129.0, NeDO 126.3-128.7, so the level sits 0.1-2.9 cm **above** the garment underarm and the cut runs through the armholes [V] (`chest_profile.py`, batch artifacts). (bodym-a: also within -1.8..+1.7 cm of its underarms; it passes.)

- [V] At the level the torso cut is not the chart chest: flat_arc 92.6 / 93.6 / 96.9 (NeDO S/M/L), 94.6 / 97.5 / 103.8 (GC), against 98 / 103 / 108. The hull bridges the armhole openings (hull/arc up to 1.07). The result depends on how far each drape hangs below the level; NeDO hangs 1-2 cm lower than GarmentCode and lower with size.
- [V] Run-to-run spread, 3 separate drapes per job, `--repeats 1`, same inputs (`ease_noise.py`; NeDO = GarmentCode init + NeDO every run):

| Calc | S ease (range) | M ease (range) | L ease (range) | Mean steps |
|---|---|---|---|---|
| GC | 15.31, 15.32, 15.40 (0.08) | 18.41, 19.39, 18.30 (1.09) | 21.85, 21.66, 22.01 (0.35) | 3.36, 3.14 |
| NeDO | 14.02, 13.35, 13.87 (0.67) | 17.16, 17.01, 16.99 (0.17) | 20.11, 19.29, 20.46 (1.17) | 3.30, 2.90 |

  Batch NeDO M->L step 1.56 came from M 17.48 (above all 3 reruns) and L 19.04 (below all 3); single-run M->L steps from the reruns span 2.13-3.47. **1.56 is noise around a mean of 2.90**, which passes; with a ~0.6 cm spread on L one run passes about 3 times in 4 [I].
- [V] 5 cm below the level (under every armhole) the steps are clear and the spread is smaller: NeDO 21.58-21.91 / 25.66-25.94 / 29.28-29.91, GC 22.21-22.24 / 25.80-26.54 / 29.54-29.79 (`noise_levels.py`); every single-run step is >= 3.0.
- [V] Loose cloth folds: on L the hull is 3-5% shorter than the cloth arc below the armhole (hull/arc 0.950-0.977 NeDO, 0.961-0.970 GC; S 0.987-0.996). The hull reads every loose size short, which is why even clean steps are ~4 cm, not the chart's 5. This is what a tape over folds reads, not a bug.

Fix options (lead/user call; none was done):
1. Measure garment ease at a height under the garment's underarm, e.g. min(body chest level, underarm - 2.5 cm), like a chart's chest line (definition change; makes the two sides different heights, so the body side needs the same rule).
2. Judge AC-11 on the median of 3 drapes per job (the batch already runs 3 repeats but keeps only the last).
3. Report ease at the level with the garment-underarm offset, and flag drapes where the level is above the underarm.
