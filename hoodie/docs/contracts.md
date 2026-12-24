# Contracts (plan step 1a)

Data contracts between the server (`wedit`), the calculator CLIs (`calculators/*/cli.py`) and the web client. Code: `server/wedit/schema.py`. JSON Schema: `cd server && uv run python scripts/export_schema.py` → `server/schema/<Model>.json` → `cd web && npm run gen:schema` → `web/src/gen/schema.ts`. `test_committed_json_schema_matches_models` fails when the JSON Schema is stale.

[V] claims were checked against the working tree on top of commit 5e1c2f0 (review fixes) by `cd server && uv run pytest -q -m "not gpu and not anny and not local"` and by reading the cited lines. Untagged statements are [I].

## Conventions

| Convention | Rule | Tag / source |
|---|---|---|
| Units | Every length in a contract is cm. Field names end in `_cm` (or `_s`, `_mm`) where the unit is not fixed by a `units` field. | [V] `schema.py` field names; `units: Literal["cm"]` on `BodyArtifact`, `DrapeResult` |
| Axes | Y-up, right-handed; body faces +Z; lowest body vertex at y = 0. | [V] `up_axis: Literal["Y"]`; facing/floor from env-spike-s03.md "Axis adapter" |
| Pose | `Pose` enum, only `A45` for now: upper arm and forearm straight, 45° from vertical in the frontal plane, each ankle below its hip joint, soles at rest orientation. Default of every `pose` field. | [V] `schema.py` `Pose`; definition from env-spike-s03.md "A45 pose" |
| Paths | Repo-relative POSIX paths: segments are non-empty and not `.` or `..`; no leading or trailing `/`, no `\`, no `:` in the first segment (Windows drive), so job files and artifacts stay valid after `sync_host.sh` copies them to the other host. The rule is a `pattern` in the exported JSON Schema. | [V] `schema.py` `RelPath`; `test_rejects_bad_paths`, `test_relative_path_rule_is_in_the_exported_schema` |
| Hashes | File hashes are sha256, 64 lowercase hex. Git/commit SHAs are 7-64 lowercase hex. | [V] `Sha256`, `GitSha` patterns; `test_rejects_other_bad_values` |
| Numbers | NaN and ±inf are rejected in every float field, including dict values and `design_params`. Numeric contract fields reject bool and numeric strings (strict; an int is accepted for a float). `design_params` is free JSON and may hold bools. Lengths that must be positive (`chart_items_cm`, `resolution_cm`) reject ≤ 0. | [V] `allow_inf_nan=False`, `_finite_json`, `Num`/`Count`/`Cm`; `test_rejects_non_finite_numbers`, `test_rejects_bad_resolution`, `test_numeric_fields_reject_bool` |
| Strictness | Unknown fields are rejected; models are frozen; strings are stripped and must be non-empty. | [V] `_Model.model_config`; `test_rejects_other_bad_values` |
| Versioning | Every top-level model carries `schema_version: Literal[1]`. A breaking change bumps `SCHEMA_VERSION`; old files then fail validation instead of being misread. | [V] `schema.py` `SCHEMA_VERSION`; `schema_version=2` rejected in tests |
| glTF | Our GLBs are in cm, not the glTF metre; three.js loads them with scale 0.01. | [I] plan-midterm.md "Contracts"; three.js load not yet tested (env-spike-s03.md "Not checked") |

### Adapter rule
Anny's native mesh is in **metres, Z-up, facing -Y, origin at the pelvis** [V] (env-spike-s03.md "Model facts"). Conversion to contract space happens **only at the adapter boundary** (the Anny wrapper in `wedit/body/`, later): `(x, y, z) → (x, z, -y) · 100`, then shift so the lowest vertex is at y = 0 [V] (`anny_adapter._to_contract` and `_forward`). Nothing that reads or writes a contract model sees metres or Z-up. The same applies to each calculator CLI: it converts its native units inside the CLI and writes cm, Y-up results.

## Models

### `FileRef`
`path` (repo-relative) + `sha256` of the file's bytes. Used wherever a contract points at a file whose content matters for reproducibility.

### `BodyArtifact` — one fitted body
| Field | Meaning |
|---|---|
| `body_id` | Stable name (e.g. `teammate-a`, `synthetic-01`). |
| `source` | `auto` (height + photos estimate) or `tape` (tape override, D-03). |
| `params` | Anny phenotype and local-change values, name → float. |
| `pose`, `units`, `up_axis` | `A45`, `cm`, `Y`. |
| `pose_ref` | Optional FileRef to a pose parameters file, for poses `Pose` cannot name (precise view); `None` for A45. Also on `DrapeJob` and `DrapeResult`. Its file format is not defined yet [?]. |
| `mesh` | The exact mesh calculators drape on; its sha256 is `Metrics.body_mesh_hash`. |
| `skinned_glb` | Skinned GLB for the web (A45 is its bind pose [V] env-spike-s03.md). |
| `landmark_vertex_ids` | Landmark name → non-empty list of vertex indices into `mesh` (defined in `docs/specs/body-measurements.md`, step 1b). |
| `garmentcode_placement` | Optional `{measurement_preset, segmentation}` FileRefs: the body inputs GarmentCode needs to place panels **when draping** (S0.5). `None` until produced; the GarmentCode adapter must refuse a job whose body has none. |

**`garmentcode_placement` never feeds `PatternSpec`.** Patterns are generated against the fixed `PatternSpec.reference_body`, never the user's body (CLAUDE.md: garments keep size-chart dimensions). The placement files only position the already-sized panels around the user's body for draping.

### `PatternSpec` — one garment size
| Field | Meaning |
|---|---|
| `pattern_id`, `size` | E.g. `tee-M`, `M`. |
| `garment` | `tshirt` only (⑥ jacket+ deferred, D-01). |
| `chart_items_cm` | Size-chart item → positive cm. Keys are limited to `wedit.sizechart` `STANDARD_ITEMS` (also for `Metrics.ease_cm`). |
| `reference_body` | The fixed reference body file the pattern is generated against (step 3a). Same file for every size and every user. |
| `design_params` | GarmentCode design parameters as JSON (nested), finite numbers only. |
| `resolution_cm` | Target mesh edge length of the generated panels, > 0. |
| `material` | Default `MaterialBundle` for this pattern. |

The sha256 of the PatternSpec JSON file is `DrapeJob.pattern_ref.sha256` and `Metrics.pattern_hash`.

### `MaterialBundle`
`name` + `params` (name → finite float).

One bundle, untuned: `cotton` = the material block of GarmentCodeRC `assets/Sim_props/default_sim_props.yaml` (step 3e; constant `COTTON` in `wedit/drape/pattern.py`, equality checked by `tests/test_drape_checks.py`) [V]:

| Param | Value | Param | Value |
|---|---|---|---|
| `garment_tri_ka` | 10000.0 | `garment_tri_kd` | 1.0 |
| `garment_edge_ke` | 1.0 | `spring_kd` | 10.0 |
| `garment_tri_ke` | 10000.0 | `fabric_density` | 1.0 |
| `spring_ke` | 50000.0 | `fabric_thickness` | 0.1 |
| `garment_edge_kd` | 10.0 | `fabric_friction` | 0.5 |

NeDO jobs of a garment with an info-page `fabric` use `nedo-fabric` (product-reader.md "Fabric -> material"); without one they use `nedo-default` with no params: NeDO's own material (`third_party/nedo/config.yaml`); the cotton values are not mapped to NeDO units [?]. Other bundles in `assets/Sim_props/` (`mid_bending`, `minimal_bending`) are not used.

### `DrapeJob` — one calculator run
| Field | Meaning |
|---|---|
| `body_ref`, `pattern_ref` | FileRefs to the BodyArtifact and PatternSpec JSON files. The BodyArtifact JSON holds the mesh and `garmentcode_placement` FileRefs, so their content reaches `job_hash` through it. A calculator checks each sha256 when it reads the file (`calculators/garmentcode/jobfile.py`). |
| `pose` | `A45` (S0.6 adds a non-A pose later). |
| `calculator` | `garmentcode` or `nedo`. |
| `resolution_cm` | Simulation mesh edge length the calculator actually uses. |
| `material` | Full bundle actually used (overrides `PatternSpec.material`), so its values enter `job_hash`. |
| `host` | Where it runs, e.g. `rtx5070`, `rtx3070`. |

### `DrapeResult` — `artifacts/<job_hash>/manifest.json` [I]
| Field | Meaning |
|---|---|
| `job_hash` | Hash of the job that produced it. |
| `mesh` | Draped garment GLB (cm, Y-up, `pose`). |
| `panel_label_attribute` | Name of the per-vertex glTF attribute holding the panel index; default `_PANEL`. |
| `panel_labels` | Panel index → panel name (non-empty). |
| `edge_label_attribute` | Per-vertex attribute holding the seam/hem index; default `_EDGE`; -1 = vertex on no labelled edge. |
| `edge_labels` | Edge index → name (e.g. `hem`, `shoulder_l`), read by `garment_landmarks.py` (4a). |
| `metrics` | Embedded `Metrics`. |

Label attribute names must start with `_` [V] `_glb_attr` (glTF 2.0 requires application-specific vertex attributes to start with an underscore [I], from the spec's mesh attribute section, not re-read here).

### `Metrics` — `artifacts/<job_hash>/metrics.json`
| Field | Meaning |
|---|---|
| `calculator`, `host`, `gpu` | What ran where (GPU name string). |
| `env_name`, `env_sha` | Calculator environment name and sha256 of its lock/spec file (the same value passed to `job_hash`). |
| `pinned_shas` | Component → commit SHA (e.g. `garmentcode`, `warp`, `nedo`). |
| `git_sha` | This repo's commit. |
| `body_mesh_hash`, `pattern_hash` | Recorded inputs: `BodyArtifact.mesh.sha256` and `DrapeJob.pattern_ref.sha256`. |
| `drape_times_s` | 1 to 3 warm drape times (excluding env start/JIT): three for benchmarks, one for a single on-demand drape. |
| `drape_time_median_s` | Their median; validated to equal it [V] `Metrics._median`. |
| `penetration_count` | Garment vertices deeper than `PENETRATION_DEPTH_MM` = 2.0 inside the body; pass = 0 (D-06). |
| `blowup` | `nan_count` (pass 0), `max_edge_ratio` draped/rest (pass ≤ 1.5), `max_bbox_overshoot_cm` how far the garment bbox reaches past the body bbox (pass ≤ 20). Raw values are stored; thresholds (plan 3d) are applied by the checks, not the schema. |
| `ease_cm` | Signed `garment − body` per chart item. |
| `seam_hem_cm` | Seam/hem measures, e.g. shoulder seam offset, HPS → hem length (4a). |

All cm values here come from `server/wedit/measure` (CLAUDE.md).

## `job_hash`
```
job_hash(job, env_sha) =
  sha256_hex( canonical_json({"job": job.model_dump(mode="json"), "env_sha": ...}) )
canonical_json = json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
```
- Inputs enter through the job: `body_ref.sha256` and `pattern_ref.sha256` change when either JSON file is rewritten, even at the same path [V] (`test_job_hash_covers_referenced_json_content`). There is no separate body mesh or pattern hash argument.
- [V] Key order of the input does not matter (keys sorted; `test_job_hash_stable_under_key_reordering`). Int and float spellings of the same number hash alike, because fields are parsed to float first (same test).
- [V] Changing `env_sha` or any job field (calculator, resolution, host, material value, pose_ref) changes the hash (`test_job_hash_changes_with_*`).
- [V] `env_sha` must be 64 lowercase hex, otherwise `ValidationError` (`test_job_hash_rejects_bad_env_sha`).
- Defaults (`schema_version`, `pose`, `pose_ref`) are included in the dump, so adding a field later changes every hash; that is intended (a stale artifact is never reused).
- Calculator options that are not job fields (NeDO checkpoint, init mode, solver settings) and this repo's own adapter code are not hashed [I]; decide in 3b.
- Artifacts live in `artifacts/<job_hash>/`.

## Open
- Settled in 3b (docs/specs/drape.md): the generated specification file is `PatternSpec.design_params["specification"]` (a FileRef), so it reaches `job_hash` through `pattern_ref`; `env_sha` = sha256 over the calculator's committed `env.lock.txt` and CLI sources.
- `pose_ref` format (first use, 3f'): an npz `{vertices (F,V,3) cm, body_triangles, timestamps s}` from A45 to the job's pose; `BodyArtifact.mesh` is the last frame. Optional `render_vertices` (same shape): the body to show, when `vertices` is a collision body (D-30: self-overlapped skin moved to the outer surface, `wedit.motion.collision`); engines and D-25 use `vertices` only.
