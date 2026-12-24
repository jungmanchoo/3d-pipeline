# More garments on the live mirror (D-82)

Goal: besides the hoodie and the long pants, the live mirror and `/phone` wear a T-shirt, sweatshirt, zip-up, shirt, jacket, shorts, skirt and dress, each at its size chart's dimensions. User, 2026-12-23: "make all of them for now". Tags: [V] verified, [I] inferred, [?] unknown. Code references checked against 276a06d.

## What exists
- [V] Pattern programs: `tshirt` (GarmentCode tee, solved to the chart), `hoodie` (`calculators/garmentcode/hoodie.py`, straight from the chart), `pants` (`pants.py`). `server/wedit/drape/pattern.py` `GARMENT_ITEMS`, `GATE_CM`, `PREFIX`.
- [V] The live path knows exactly two garments by name: `live_reg.GARMENTS`, `live_register` (items, combos, `_checked`, `_drape`), `live_session.worker_config`, `worker.HANG_BONES`/`Outfit`, `live_details.WEAVE`, `live_refit.OUTFIT`, `api._start_registration`, `web/src/phone/person.ts`. A registration needs both of them.
- [V] The shoulder of `hoodie.py`'s torso may be narrower than its half chest (the armhole line then leans), so one torso serves drop-shoulder and regular fits; only `shoulder_x >= NECK_WIDTH_CM / 2 + 2` is required.

## Design
**Slots, not names.** `hoodie` stays the key of the TOP slot and `pants` of the BOTTOM slot in folders, configs, URLs and phone bundles; what is worn there is the item's `category`. Reason: a rename would touch every module above and make existing registrations and phone bundles unreadable.

| slot | categories |
|---|---|
| top (`hoodie`) | hoodie, tshirt, sweatshirt, zipup, shirt, jacket, dress |
| bottom (`pants`) | pants, shorts, skirt |

- A registration takes a top, a bottom, or both (now: both). Combos only when both are there. A missing category in an old `reg.json` means the slot's own name.
- The payload of `registration_hash` for hoodie + pants keeps its form (the id still changes once, see "Tests and bars"). Therefore `pattern.py`, `hoodie.py` and `pants.py` stay byte-identical: a new garment is its own CLI next to them (`wedit.drape.pattern.PROGRAM_FILES`), and may import from them.
- The worker config gets `kinds: {slot: category}`; behaviour that belongs to a kind and not to the slot (hanging bones, tether, waist pin, leg corrections) is looked up by it.

**Programs.** `hoodie.py` stays as it is (its hash is in registration ids).

| category | program | chart items | difference |
|---|---|---|---|
| tshirt | GarmentCode tee | 4 top items | exists; only the live path is new |
| sweatshirt | `tops.py` | 4 top items | hoodie torso, sleeves and rib bands; a neck band in place of the hood |
| zipup | `tops.py` | 4 top items | hoodie or sweatshirt with a zipper drawn on the centre front seam |
| shirt | `tops.py` | 4 top items | ~~turn-down~~ stand collar ("Tops"), straight hem without a band, cuffs, a button placket |
| jacket | `tops.py` | 4 top items | shirt block, collar, no rib, thick fabric |
| dress | `tops.py` | 4 top items and `hem_circumference` | torso continued into a flared skirt, no waist seam |
| shorts | `shorts.py` (imports `pants.py`) | pants items | `total_length` from 30 cm |
| skirt | `skirt.py` | waist, hip, hem circumference, total length | two panels and the elastic waistband of the pants |

**Front openings are worn closed (D-84, lead call).** The centre front seam is sewn; zipper, placket and buttons are drawn (D-47: no opening zipper, rendering only). Not in this spec: hood down. ~~Worn open, a jacket over another top (a third layer)~~: since D-85 a zip-up, shirt or jacket in the place `outer` can do both, [outerwear.md](outerwear.md); in the place `hoodie` it stays closed.

**Stand-in charts.** The repository has real products only for the hoodie and the pants. Every new category gets one made-up chart of usual sizes, S/M/L, in `server/tests/fixtures/garments/<category>.json`, marked `"source": "made up"`. They show that the category works, not that a product is reproduced.

## Steps
1. Foundation: schema categories, registration with either slot, `kinds`, T-shirt on `/live`.
2. In parallel: `tops.py` (sweatshirt, zipup, shirt, jacket) and the bottoms (shorts, skirt).
3. Dress, after both: the torso of step 2's tops with the hanging of its skirt.
4. `/phone` bundles for the new categories; labels on both pages.

## Tests and bars
- Pattern: the flat panels equal the chart within 0.5 cm per item (P-3; pants and shorts 0.1), S/M/L; each missing, NaN, negative and out-of-range item is an error.
- Drape on synthetic-01 and synthetic-tall: worn, D-06 0, `MAX_EDGE_RATIO` 3.0 reported.
- Live, one recorded clip with the five movements and M10: D-25 0 for tops and trousers; top against bottom 0. Skirt and dress: counted and reported first, since a skirt spans two legs and nothing here was tuned for that [?].
- Hoodie + pants: existing registrations and their links keep working and the live results do not change. ~~The same request keeps its registration id~~: the waist pin of shorts and skirt is in `garmentcode/cli.py` and `nedo/cli.py`, which `run.env_sha` hashes, so a re-POST of an old request registers anew once (about 35 minutes; lead call, 2026-12-23).
- A person has to look at each one; numbers do not show whether a collar looks like a collar.

## Risks
- Skirt and dress: the cloth is bound to the nearest skin (`worker.Binding`), so the middle between the legs follows either leg. Expected fix: weights of the pelvis for the part between the legs, contact with both legs [I].
- Turn-down collar: two cloth layers 0.4 cm apart at the neck; the self-collision radius is 0.4 cm (`SELF_CM`). Fallback: a stand collar, the turned part drawn.
- Sleeve corrections (D-72, D-77) are made from arm poses of a long sleeve; short sleeves may not need them.

## Status
All four steps done, 2026-12-23. [V] on 34184f7 and the commits after it: registrations on synthetic-01 through the API or its code, every item and combo `done` with its corrections; then the live worker offline on the M10 movements (`truth-lead`, 1048 frames: jumps, arm swings, turns, squats, lunges, kicks), size L (T-shirt S, M, L).

| outfit | registration | D-25 top / bottom | layers over 2 mm | frames over 3x, top (max) |
|---|---|---|---|---|
| T-shirt + pants | `9d215b6f` | 0 / 0 | 0 | 33 (3.8) |
| sweatshirt + shorts | `09672ad0` | 0 / 0 | 0 | 70 (9.4) |
| shirt + pants | `fd982b75` | 0 / 0 | 0 | 383 (6.0) |
| jacket + skirt | `2284c70e` | 0 / 0 | 0 | 193 (9.5) |
| zip-up with hood + pants | `26a0d7c2` | 0 / 0 | 0 | 214 (8.2) |
| dress | `18769d2a` | 0 / - | - | 3 (3.1) |
| for comparison: hoodie + pants, same code | `2d5378f0` | 0 / 0 | 0 | 79 (8.5) |

- [V] Tick p50/p95 ms on a part of M10 (280 frames), other work on the PC: shirt + pants 16.2/18.7, jacket + skirt 11.8/14.4; dress alone 7.9/10.6 on all of it. The other runs shared the GPU with registrations, so their ticks say nothing.
- [V] Pictures of each outfit on the real page looked at (8 frames each: standing, jump, arm swing, squat, lunge, kick, close-ups of zipper and buttons).
- [V] `/phone`: a bundle of all six; `phone_replay.py` pictures looked at. `phone_run.py` with the dress in desktop Chrome: 30.0 fps, capture -> shown p95 69 ms, runs again with the servers off.
- What was found: skin over the T-shirt's shoulders (the cloth lies on the collision body, whose shoulders are 1.1-1.5 cm lower than the drawn ones once the arms hang; `worker.Outfit.drawn`), and the two hiding faults of "/phone".

Open:
- Skirt on a chair: D-25 13 of 83 frames of `sit_body` ("Bottoms"); a top over the seated skirt overlaps it in 34.
- In every top, the original hoodie included: a fold across the chest in a jump, and a spot of skin at the shoulder in arm swings of 2-3 Hz. The shirt's armholes are bunched most.
- `/phone`: spots of skin at the sleeve ends and at a neck band.
- No turned-down collar. Not checked: a person, a camera, an iPhone, products with real charts and photos, other bodies live, S and M live except the T-shirt's.

## Tops (sweatshirt, zipup, shirt, jacket)
2026-12-23. [V] claims were checked on the working tree over 28d108f with the code of this change, synthetic bodies only; the trial script, drapes and pictures are in the git-ignored `artifacts/tops-trial/`.

**Definitions** (`calculators/garmentcode/tops.py`; charts `server/tests/fixtures/garments/{sweatshirt,zipup,shirt,jacket}.json`, made up)
- Panels: `{left,right}_{f,b}torso`, `{s}_sleeve_{f,b}`, `{s}_cuff_{f,b}`; `{s}_hem_{f,b}` (sweatshirt, zipup); `{s}_neck_{f,b}` (a rib band or a stand collar) or `Hood_{s}` (zipup with `hood`). The centre front is sewn.
- `total_length` runs from the HPS to the lowest edge: the hem band's (sweatshirt, zipup) or the torso's (shirt, jacket). `sleeve_length` from the shoulder point, cuff included. Bounds: length 50..100, shoulder 30..90, chest 60..180, sleeve 10..90.
- Neck (width, front, back drop, cm): hood 22/10/2.5 (the hoodie's), rib 20/9/2.5 with a 2.5 cm band of 0.9 x the neckline, stand collar 19/8/2 with a 3.5 cm strip of 0.95 x the neckline.
- Fixed choices: shoulder slope 18 deg, armhole 0.4 x half chest, hem band 6, cuff 5 x 14, sleeve end 18. The initial sleeve placement drops less for a narrower shoulder (the hoodie's 9 cm drop at 33 cm half shoulder put the arm over a shirt sleeve, seen in the first shirt drape).
- The zip-up's hood reaches the program as `"hood"` in `request.json` (`make_patterns(..., hood=)`, from `features.hood` at registration).
- `live_details`: sweatshirt and zipup as the hoodie (their neck band is rib); shirt and jacket have the pants' weave, no rib, a stitched hem and collar edge.
- **The turn-down collar was not built.** Three attempts crumpled in every GarmentCode warm start (self-crossings 400..3500, max edge ratio 8.5..10): a stand with a folded fall (twice, two placements) and one flat layer sewn to the neckline. Shirt and jacket have a stand collar; a turned-down part and the placket are still to be drawn.

**Results**
- [V] The flat panels of S, M and L equal the chart within 0.5 cm, zip-up with and without hood (`uv run pytest tests/test_tops_pattern.py -m local`).
- [V] Size M, the registration's steps (GarmentCode warm start, NeDO, `live_register._checked`), default fabric. All ten: worn, 0 vertices deeper than 2 mm.

| garment | body | max edge ratio | warm start self-crossings, per attempt | final drape self-crossings |
|---|---|---|---|---|
| sweatshirt | synthetic-01 / tall | 1.90 / 1.32 | 40 / 82, 119, 140 | 29 / 93 |
| zipup | synthetic-01 / tall | 2.77 / 1.58 | 87, 18 / 226, 168, 449 | 21 / 160 |
| zipup with hood | synthetic-01 / tall | 2.77 / 1.33 | 14 / 237, 154, 112 | 9 / 99 |
| shirt | synthetic-01 / tall | 1.32 / 1.48 | 137, 137, 255 / 634, 608, 1022 | 139 / 607 |
| jacket | synthetic-01 / tall | 2.20 / 1.48 | 244, 115, 182 / 361, 798, 321 | 120 / 325 |

- [V] Pictures looked at (`artifacts/tops-trial/<case>-<body>.png`: front, back, neck from three sides): neck bands and stand collars lie around the neck; the hood is worn up, as the hoodie's. The cloth is bunched at the armholes in all of them, most on the narrow-shouldered shirt.
- [I] The self-crossings (over D-37's 50 in most) are in the bunched armholes; where they are was not measured.
- [?] Not checked: a person, sizes S and L draped, a product's fabric (a thick jacket), textures, the live worker, sleeve corrections, `/phone`, a full registration through the API.

## Dress
- `tops.py`, category `dress`: the tops' torso, flared in a straight A line from the underarm to the hem; rib neck band; sleeves without cuffs that narrow by 0.6 % of the armhole per cm. Items: the four of the tops and `hem_circumference` (at least the chest). Bounds: length 75..150, hem 80..300.
- The side seam is as long as the centre from hem to underarm height, so the hem's corner sits a little higher (1.0 cm at size M) and the hem hangs level.
- Live: skin weights below the hips as a skirt's (the legs' share goes to the two thighs by the place between them), sleeves as a top's; it is not pinned at a waist. It hangs from the waist (`HANG_BONES["dress"]`, `HANG_SPREAD` 200): hung from the chest as the other tops, its weight folded it across the chest in a jump (five settings compared on jump and squats, `.omc/scripts/dress_try.py`, local; pictures looked at).
- [V] Flat panels of S, M and L equal the made-up chart within 0.5 cm (`uv run pytest tests/test_tops_pattern.py -m local`, 2026-12-23).
- [V] Size L on synthetic-01 (registration `18769d2a...`, no bottom, 10 minutes): worn, 0 deep, max edge ratio 1.35. Live worker offline: D-25 0 of 1048 frames of the M10 movements (max edge ratio 3.1, tick p50/p95 7.9/10.6 ms) and 0 of 584 of `cg_live2` with its sitting (17 frames over 3x, max 11.0, at the sudden changes of movement of that clip).
- [V] Pictures looked at (real page, 8 frames each): arms up, forward, seated, walking, squat, jump. With the arms up the sleeve slides down the upper arm, so `arm_out.py` counts 31 frames there. Open: a fast turn leaves a fold at the waist for some frames.

## Drawn closures (D-84)
Of a front worn closed; an open one: outerwear.md "Drawn front".

`live_details` finds the centre front (the sewn edges between the right and left front torso, hem band and neck band) and adds `closure` to the details file: `zipper` (zipup, jacket) one line from the neck's edge to the hem, `buttons` (shirt) a 1.1 cm piece per button, the first 1.7 cm under the collar's edge, then every 9 cm, none in the last 8 cm. The page lays them on the cloth as it does the topstitches (`lookGarment.ts` `CLOSURE`), with a topstitch row 0.9 cm (zipper) or 1.6 cm (placket) to each side. The field is optional, so `details.v2.json` keeps its version and older files stay valid. The avatar view and `/phone` draw it, AR does not.

## /phone
`phone_bundle.py` and the page take any top, over a bottom or alone; the manifest names what is worn (`kinds`). Found on the way, both with a test:
- [V] A bare head, arms or trunk were hidden as "an island under cloth" by `without_islands`, a rule for armpits: over a T-shirt's neckline or a waistband they are ringed by hidden skin. A patch of more than 100 vertices is no island now (armpits have up to 14).
- [V] `live_cover` took the waistband of trousers for a neckline (from the T-shirt's fix, b159861, never pushed on its own). A bottom has no neckline now.
- The phone draws covered skin only up to 1 cm from a neckline (`/live` 4 cm), because its cloth does not slip.

[V] `phone_replay.py`, M10 poses, pictures looked at: T-shirt + pants, sweatshirt + shorts, dress; largest error against the worker's bound target 0.018-0.020 cm; `person.ts` 2.0-4.6 ms p50 a frame on this PC. As before, the phone's cloth has no solver: depths are counted, not gated (D-66).

## Bottoms (shorts, skirt)
2026-12-23. [V] claims were checked on the working tree over 28d108f with the code of this change, synthetic bodies only; trial output is in the git-ignored `artifacts/bottoms-trial/`.

**Definitions** (`calculators/garmentcode/shorts.py`, `skirt.py`; charts `server/tests/fixtures/garments/{shorts,skirt}.json`, made up)
- Shorts: the outline of `pants.py` with the leg 40 cm longer, then everything above the hem lowered by those 40 cm. `total_length` 30..75 cm, with at least 2 cm of inseam under the crotch; rises, pleats and panel names as the pants.
- Skirt: `{left,right}_skirt_{f,b}` and `{s}_band_{f,b}`, sewn at the centre and the sides, on the elastic waistband of the pants. Hip line 20 cm under the band top; `hem_circumference` is the lowest edge; `total_length` runs from the band top to the hem. Bounds: waist 50..130, hip 70..180 and at least the waist, hem 60..300, length 30..120.
- Drapes pin the waist of both (`jobfile.holds_waist`). "Worn" of a skirt is judged at its band top (`measure.pants.band_top_height`).
- Live (`kinds`): shorts are worn as pants are, leg corrections included. A skirt's skin weight on leg bones goes to the two thigh bones, shared by x between their heads (`worker.skirt_weights`); its bound target is not pushed to one leg's side; no leg corrections, no tether; it keeps hanging when the thighs are lifted (`SKIRT_SIT_LOOSE`). Weights of the pelvis for the middle (see Risks) were not tried: a middle bound to the pelvis would not follow the thighs of a seated person [I].

**Results**
- [V] The flat panels of S, M and L equal the chart within 0.1 cm (`uv run pytest tests/test_bottoms.py -m local`).
- [V] Drape of size M: worn and 0 vertices deeper than 2 mm in all four; max edge ratio 1.42 (shorts, synthetic-01), 1.55 (shorts, synthetic-tall), 1.26 (skirt, synthetic-01), 1.41 (skirt, synthetic-tall).
- [V] Live worker offline, synthetic-01, size M, no top. D-25 = frames with a vertex deeper than 2 mm after push out; the sequences are `cg_live2` (584 frames), `walk` (121), `squat_slow_body` (130), `sit_body` (83).

| run | D-25 cg / walk / squat / sit | frames with an edge over 3x |
|---|---|---|
| shorts, without leg corrections | 0 / 0 / 0 / 0 | 0 |
| shorts, with them (as a registration makes them, 10 poses, 363 s) | 0 / 0 / 0 / 0 | 0 |
| skirt, held when seated as trousers are (attempt 1) | 4 / 0 / 0 / 4 | 69 / 0 / 31 / 33 |
| skirt, hanging when seated (attempt 2, kept) | 1 / 0 / 0 / 13 | 7 / 0 / 0 / 33 |
| skirt, half held when seated (attempt 3) | 1 / 0 / 0 / 10 | 61 / 0 / 27 / 33 |

- [V] Thigh centre line outside the garment (`artifacts/bottoms-trial/outside.py`): shorts 0 frames; kept skirt 7 of 584 (cg), 0 elsewhere.
- [V] **The skirt misses D-25** after three attempts; the bar is unchanged. Attempt 2 is kept although attempt 1 fails fewer frames (8 against 14): held to the drape's skinned shape, the back of a skirt goes through the shins in a squat (seen in the pictures).
- [V] Where the kept skirt fails: in `sit_body`, at the side corners of the chair box (x = 20..24 cm, 0.5..0.75 cm deep) and between a thigh and the seat (1.14 cm); in `cg_live2`, one frame (384) with 33 vertices 13 cm deep, inside the chair box. [I] The flat box is the cause; nothing was tried for it.
- [V] Hoodie L over the kept skirt M registers (combo worn, 0 deep, max edge ratio 1.29) and runs. D-25 cg / walk / squat / sit: hoodie 0 / 0 / 0 / 23, skirt 1 / 0 / 0 / 12, hoodie against skirt 0 / 3 / 0 / 34 frames (max 4.97 cm). For comparison, hoodie L over pants L in `sit_body` with HEAD's worker: hoodie 1, pants 0, hoodie against pants 26 (3.47 cm). [?] Why the hoodie fails so much more over a seated skirt. Hoodie over shorts was not run.
- [V] Hoodie + pants: replays of `squat_slow_body` and `sit_body` differ from HEAD's `worker.py` by no more than two runs of HEAD differ from each other (the GPU solver is not deterministic).
- [V] Pictures looked at: `artifacts/bottoms-trial/shorts-2.png`, `skirt-2.png` (walk, squat, sit; front, side, back). Shorts crumple at the hip crease in squat and sit (less with the corrections); the skirt drapes over the thighs and lies on the seat.
- [?] Not checked: a person, the camera, sizes S and L live, other bodies live. The page and `/phone` have no labels for the two kinds yet (step 4).
