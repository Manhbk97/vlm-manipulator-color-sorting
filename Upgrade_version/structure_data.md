# Upgrade_version — Data Structures, Data Flow & Functions

This document describes the **data structures**, the **data flow** between them, and the
**functions** that make up the `Upgrade_version` of the VLM color-sorting / relational-reasoning
project.

Three source files:

| File | Role |
|---|---|
| `panda_vision_simulation.py` | The simulation engine: physics (PyBullet), vision (CLIP), camera, robot control, stacking, and the relational executor. Defines class `VisionLanguagePandaSimulation`. |
| `relational_reasoning.py` | Pure NLP layer: parses natural-language commands into `Action` plans and resolves them to concrete object names. No PyBullet/CLIP imports. |
| `color_sorting_vlm.py` | The entry point / UI: a menu with 3 demo modes and the interactive loops that drive the simulation. |

---

## 1. Core Data Structures

### 1.1 `Action` (dataclass) — `relational_reasoning.py`

The normalized representation of **one step** of a plan. Parser-agnostic, so a future LLM
parser could emit the same schema.

```python
@dataclass
class Action:
    verb: str                       # 'stack' | 'place' | 'pick'
    target_desc: str = ""           # raw target text for this step
    target_color: Optional[str]     # 'red'|'blue'|'green'|'yellow' | None
    target_shape: Optional[str]     # 'cube'|'sphere'|'cylinder' | None
    quantifier: str = "one"         # 'all' | 'one'
    relation: Optional[str]         # 'on_top_of' | 'in_zone' | None
    reference_desc: Optional[str]   # raw text describing the relation's reference
    reference_color: Optional[str]
    reference_shape: Optional[str]
    zone: Optional[str]             # for 'in_zone': 'red'|'blue'|...
    order: int = 0                  # execution order (0,1,2,... from "then"/",")
```

`describe()` renders a human-readable string, e.g. `"stack all blue cube"` or
`"place red sphere on top of green sphere"`.

### 1.2 Closed vocabulary — `relational_reasoning.py` (module constants)

| Constant | Type | Contents |
|---|---|---|
| `COLORS` | `set[str]` | `{"red","blue","green","yellow"}` |
| `SHAPE_SYNONYMS` | `dict[str,str]` | maps `box/block/cube→cube`, `ball/sphere→sphere`, `can/cylinder→cylinder` |
| `QUANTIFIER_ALL` | `set[str]` | `{"all","every","each","both"}` |
| `STACK_VERBS` | `set[str]` | `{"stack","pile"}` |
| `PLACE_VERBS` | `set[str]` | `{"put","place","set","move","drop"}` |
| `SEQ_PATTERN` | regex | splits a command on `then / after that / next / , . ;` |
| `ON_TOP_PATTERN`, `IN_ZONE_PATTERN` | regex | detect the two relations |

### 1.3 Simulation state — `VisionLanguagePandaSimulation.__init__`

The class is the single source of truth for the live scene. Key attributes:

| Attribute | Type | Meaning |
|---|---|---|
| `physics_client` | int | PyBullet connection (GUI or DIRECT) |
| `model`, `processor`, `device` | CLIP | the vision-language model + tokenizer + `'cuda'`/`'cpu'` |
| `robot_id`, `table_id` | int | PyBullet body IDs |
| **`objects`** | `dict[str, dict]` | **the object registry** (see 1.4) |
| **`held_object`** | `str` \| None | name of object currently in the gripper (None if empty) |
| **`stacks`** | `dict[str, list[str]]` | `stack_id -> [names bottom→top]` |
| `_stack_counter` | int | mints unique `stack_id`s (`"stack_0"`, `"stack_1"`, …) |
| `stack_base_position` | `[x,y,z]` | fixed clear spot where towers are built (`[0.45, 0.0, 0.66]`) |
| `gripper_open_position` / `gripper_close_position` | float | `0.04` / `0.0` |
| `camera_position`, `camera_target` | `[x,y,z]` | main synthetic camera eye / look-at |
| `camera_width`, `camera_height` | int | `800 × 480` |
| `home_position`, `place_position` | `[x,y,z]` | arm rest / default drop |
| **`sorting_zones`** | `dict[str, dict]` | 4 colored zones (see 1.5) |

### 1.4 The object registry — `self.objects`

Built in `create_multiple_objects()`. One entry per spawned object:

```python
self.objects["red_cube"] = {
    "id": <pybullet_body_id:int>,          # used everywhere for poses / AABB / segmentation
    "config": {                            # the spawn spec (ground truth)
        "name":  "red_cube",
        "shape": "cube",                   # 'cube'|'sphere'|'cylinder'
        "position": [0.6, -0.1, 0.65],
        "color": [1, 0, 0, 1],             # RGBA
        "size":  0.05,
    },
    "initial_position": [0.6, -0.1, 0.65], # copy of the spawn position
}
```

Default scene (7 objects):
`red_cube`, `red_sphere`, `green_sphere`, `yellow_cylinder`, `blue_cube`, `blue_cube_2`,
`blue_cube_3` — the three blue cubes make *"stack all blue cubes"* meaningful.

### 1.5 Sorting zones — `self.sorting_zones`

```python
self.sorting_zones["red_zone"] = {
    "position": [-0.1, 0.3, 0.65],   # [x,y,z] center on table
    "color":    [1, 0, 0, 0.3],      # semi-transparent RGBA
    "size":     [0.15, 0.15, 0.02],  # 15cm × 15cm × 2cm pad
}
```
Keys: `red_zone`, `blue_zone`, `green_zone`, `yellow_zone`.

### 1.6 Vision intermediate structures (passed between methods)

| Name | Type | Produced by | Shape / meaning |
|---|---|---|---|
| `image` | `PIL.Image` | `capture_camera_image` | RGB scene render |
| `depth_array` | `np.float32 [H,W]` | `capture_camera_image_with_segmentation`, `_capture_from_view` | depth buffer `[0,1]` |
| `seg_array` | `np.int32 [H,W]` | same | per-pixel **PyBullet body id** |
| `object_masks` | `dict[str, np.uint8[H,W]]` | `get_object_segmentation_masks` | binary mask per visible object |
| `bounding_boxes` | `dict[str, (x1,y1,x2,y2)]` | `get_*_bounding_boxes*` | 2D pixel boxes per object |
| `crops` | `dict[str, PIL.Image]` | `crop_image_*` | one cropped image per object |
| `similarity_scores` | `dict[str, float]` | `compute_object_similarity` | CLIP score per object |
| `frame` | `dict` | `_capture_from_view` | `{depth, seg, view(4×4), proj(4×4), width, height}` |
| `result` (alignment) | `dict` | `estimate_stack_misalignment` | est vs. true offset in mm (see 4.3) |
| `results` (plan) | `list[dict]` | `run_relational_command` | `[{action, targets, success}]` |

---

## 2. High-Level Data Flow (the 3 modes)

```
                 color_sorting_vlm.py : main()
                 ┌───────────────────────────────┐
   user picks ──▶│  mode 1  mode 2  mode 3        │
                 └───┬────────┬───────────┬───────┘
                     │        │           │
        ┌────────────▼─┐  ┌───▼────────┐  ┌▼───────────────────────┐
        │ Auto color   │  │ Interactive│  │ Relational commands     │
        │ sorting      │  │ text prompt│  │ (multi-object)          │
        └──────┬───────┘  └─────┬──────┘  └───────────┬─────────────┘
               │                │                     │
   run_color_sorting_demo  run_vision_guided      run_relational_command
               │            _pick_and_place              │
               └────────────────┬───────────────────────┘
                                ▼
              ┌──────────────────────────────────────────┐
              │  VisionLanguagePandaSimulation primitives │
              │  capture → CLIP → select → pick → place   │
              └──────────────────────────────────────────┘
                                ▼
                        PyBullet physics
```

### 2.1 Mode 1 — Automatic color sorting
`run_color_sorting_demo()` → for each object: `_get_target_zone_for_object()` →
`pick_object()` → `place_object_in_sorting_zone()`. Returns a list of
`{object, zone, success}` summaries.

### 2.2 Mode 2 — Interactive text prompt
Loop in `run_interactive_text_prompt_demo()`:
`capture_and_process_scene()` → `compute_object_similarity(crops, prompt)` →
`select_best_object()` → user confirms → `pick_object()` → place helper
(`place_object_in_specific_zone` / `safe_place_object` / `throw_object_away`).

### 2.3 Mode 3 — Relational commands (the Upgrade_version feature)
This is the most interesting flow:

```
text command
   │  CommandParser.parse()                 (relational_reasoning.py)
   ▼
list[Action]  (ordered by `order`)
   │  for each Action, in order:
   ▼
ObjectSelector.resolve_targets(action) ───▶ list[str] target names
   │        ├─ explicit color/shape ─▶ sim.filter_objects_by_attributes()   (symbolic, authoritative)
   │        └─ vague phrasing       ─▶ CLIP path: capture → similarity → select_objects()
   ▼
dispatch by verb / relation:
   ├─ verb=='stack'        ─▶ sim.stack_objects(targets, base_position)
   ├─ relation=='on_top_of'─▶ resolve_reference() → pick_object() → place_object_on_top()
   ├─ relation=='in_zone'  ─▶ pick_object() → place_object_in_sorting_zone()
   └─ else (plain)         ─▶ pick_object() → place_object_in_sorting_zone()
   ▼
results.append({action, targets, success})   (stop on first failure)
```

---

## 3. Function Reference — `relational_reasoning.py`

| Function / method | Input → Output | Purpose |
|---|---|---|
| `_extract_color(text)` | str → `str?` | first color word found |
| `_extract_shape(text)` | str → `str?` | first shape synonym → canonical shape |
| `_extract_quantifier(text)` | str → `'all'｜'one'` | detect "all/every/each/both" |
| `_extract_verb(text)` | str → `'stack'｜'place'｜'pick'` | classify the verb (default `place`) |
| `CommandParser.parse(text)` | str → `list[Action]` | split on `then`/punctuation, parse each clause, ordered |
| `CommandParser._parse_clause(clause, order)` | str,int → `Action?` | extract verb/quantifier/target/relation/reference; `None` if not actionable |
| `ObjectSelector.__init__(sim)` | sim → — | holds a back-reference to the simulation |
| `ObjectSelector.resolve_targets(action)` | Action → `list[str]` | explicit attrs → symbolic filter; vague → CLIP fallback |
| `ObjectSelector.resolve_reference(action)` | Action → `str?` | reference object for `on_top_of` (named obj, else top of last stack) |
| `ObjectSelector._resolve_with_clip(desc, take_all)` | str,bool → `list[str]` | capture scene → CLIP similarity → `select_objects` |

---

## 4. Function Reference — `panda_vision_simulation.py`

### 4.1 Setup & scene construction

| Method | Input → Output | Purpose |
|---|---|---|
| `__init__(gui_mode, model_name)` | bool,str → — | connect PyBullet, load CLIP, init all state (§1.3) |
| `_initialize_clip(model_name)` | str → — | load `CLIPModel` + `CLIPProcessor` onto device |
| `setup_simulation()` | — → — | gravity, plane, table, robot, objects, zones, camera |
| `create_multiple_objects()` | — → — | spawn the 7 objects, populate `self.objects` |
| `create_object(config)` | dict → `int` | build one collision+visual body from a config |
| `create_sorting_zones()` | — → — | spawn the 4 colored zone pads |
| `setup_camera()` | — → — | set the **GUI debug** camera (viewing only) |
| `set_initial_robot_pose()` | — → — | move arm to a known starting joint pose |

### 4.2 Camera & vision pipeline

| Method | Input → Output | Purpose |
|---|---|---|
| `capture_camera_image()` | — → `PIL.Image` | render the main synthetic camera (RGB) |
| `capture_camera_image_with_segmentation()` | — → `(PIL.Image, depth[H,W], seg[H,W])` | RGB + depth + segmentation |
| `get_object_bounding_boxes(image)` | image → `dict[name,(x1,y1,x2,y2)]` | 2D boxes via projecting object centers |
| `project_3d_to_2d(world_pos, view, proj)` | → `(u,v)` | world → pixel projection |
| `crop_image_regions(image, bboxes)` | → `dict[name,PIL]` | crop per bbox |
| `get_object_segmentation_masks(seg)` | seg → `dict[name,mask]` | binary mask per visible body id |
| `get_precise_bounding_boxes_from_masks(masks)` | → `dict[name,bbox]` | tight boxes from masks |
| `crop_image_with_masks(image, masks, bboxes)` | → `dict[name,PIL]` | masked crops (clean background) |
| `plot_masked_crops(crops)` | — | debug visualization of crops |
| `capture_and_process_scene()` | — → `(image, bboxes, crops)` | **one-call** seg-based scene capture used by modes 2 & 3 |
| `compute_object_similarity(crops, prompt)` | → `dict[name,float]` | CLIP score per crop vs. prompt |
| `_compute_clip_similarity(crops, prompt)` | → `dict[name,float]` | low-level CLIP scoring |

### 4.3 Selection & symbolic reasoning

| Method | Input → Output | Purpose |
|---|---|---|
| `select_best_object(scores)` | dict → `(name, score)` | single highest-scoring object |
| `select_objects(scores, mode, k, threshold)` | → `list[str]` | set-aware: `best`/`all`/`topk`/`thresh` |
| `filter_objects_by_attributes(color, shape)` | → `list[str]` | **symbolic** ground-truth filter (authoritative for explicit attrs) |

### 4.4 Stacking & alignment (Upgrade_version additions)

| Method | Input → Output | Purpose |
|---|---|---|
| `get_object_top_position(name)` | → `(x,y,z_top)?` | live top-surface height from AABB |
| `_object_half_height(name)` | → float | half vertical extent (AABB) |
| `_settle_object(name, steps,…)` | → bool | step physics until object stops moving |
| `verify_target_for_stacking(name, reach)` | → `(ok, top?)` | base settled + reachable **before** placing |
| `verify_placement(placed, target, tol)` | → bool | **ground-truth** check it landed on top |
| `_capture_from_view(eye, target, up)` | → `frame` | render depth+seg from an **arbitrary** pose + matrices |
| `_pixel_to_world(u, v, depth, frame)` | → `(x,y,z)?` | back-project a pixel into world space |
| `_estimate_object_center_from_views(name, frames)` | → `(x,y,z)?` | seg-centroid back-projection averaged over views |
| `orbit_views_around(center, radius, height, n_views)` | → `list[frame]` | move camera around a point, capture N angles |
| `estimate_stack_misalignment(top, base,…)` | → `dict?` | **vision-only** XY offset estimate vs. ground truth (mm) |
| `place_object_on_top(target, clearance, verify, visual_align_check)` | → bool | stack held object onto target, with pre/post + orbit check |
| `stack_objects(names, base_position)` | → `stack_id?` | build a tower bottom→top, registers in `self.stacks` |

`estimate_stack_misalignment` returns:
```python
{
  'estimated_offset_mm': float,   # from images only
  'true_offset_mm':      float,   # from physics
  'estimator_error_mm':  float,   # |est - true|
  'estimated_dx_dy': (dx, dy),
  'true_dx_dy':      (dx, dy),
  'n_views_top':  int, 'n_views_base': int,
}
```

### 4.5 Robot motion & pick/place

| Method | Input → Output | Purpose |
|---|---|---|
| `move_to_position(target, orient)` | → — | IK move end-effector to a point |
| `safe_move_to_position(target, orient, min_height)` | → — | move with a high clearance arc (avoid table) |
| `control_gripper(position)` | float → — | open/close fingers |
| `wait_for_movement(timeout)` | → — | step physics until motion settles |
| `pick_object(name)` | → bool | approach, grasp, lift; sets `held_object` |
| `place_object()` | → — | drop at default `place_position` |
| `place_object_in_sorting_zone(name)` | → — | place into the color-matching zone |
| `_get_target_zone_for_object(name)` | → `str` | map object color → zone key |

### 4.6 Demo drivers & lifecycle

| Method | Input → Output | Purpose |
|---|---|---|
| `run_vision_guided_pick_and_place(prompt, visualize)` | → bool | single prompt → pick → place |
| `run_simulation_with_prompts(prompts, duration)` | → — | batch of prompts |
| `run_color_sorting_demo(visualize)` | → `list[dict]` | **mode 1** automatic sorting |
| `run_relational_command(text, visualize)` | → `list[dict]` | **mode 3** parse + execute ordered plan |
| `visualize_selection(image, bboxes, scores, selected)` | — | annotate + show selection |
| `cleanup()` | → — | disconnect PyBullet |

---

## 5. Function Reference — `color_sorting_vlm.py` (entry point)

| Function | Purpose |
|---|---|
| `main()` | menu (mode 1/2/3), build sim, setup, show initial scene, dispatch to the chosen demo, cleanup |
| `run_interactive_text_prompt_demo(sim)` | **mode 2** loop: prompt → CLIP → select → confirm → pick → choose zone |
| `run_relational_command_demo(sim)` | **mode 3** loop: read command → `sim.run_relational_command()` → print plan summary |
| `analyze_full_scene_with_prompt(sim, prompt)` | full-scene (non-crop) CLIP analysis entry |
| `_analyze_full_scene_clip(sim, image, prompt)` | full-scene CLIP scoring + counting-boost heuristic |
| `place_object_in_specific_zone(sim, obj, zone)` | place into a user-chosen zone |
| `safe_place_object(sim, obj)` | high-trajectory safe drop |
| `throw_object_away(sim, obj)` | fast "throw" release off the workspace |

---

## 6. Key Design Notes

- **Two cameras.** `setup_camera()` configures only the GUI debug view; the *synthetic*
  camera (`capture_camera_image`, `_capture_from_view`) is what produces the RGB/depth/seg
  arrays fed to CLIP and the alignment estimator.
- **Symbolic-first selection.** When a command names an explicit color/shape, resolution
  goes through `filter_objects_by_attributes` (ground truth) — CLIP is only the fallback for
  vague phrasing. This makes mode 3 deterministic for the common case.
- **Two kinds of verification.** `verify_placement` reads exact poses from physics (truth);
  `estimate_stack_misalignment` deliberately uses *images only* and reports its own error vs.
  that truth — modeling what a real, pose-blind robot would have to do.
- **Parser is swappable.** `Action` + `CommandParser` form a closed-vocabulary rule parser
  with no PyBullet/CLIP dependency, so an LLM parser could replace it behind the same
  `parse() -> list[Action]` interface without touching the executor.
- **Failure stops the plan.** `run_relational_command` executes steps in `order` and halts on
  the first unsuccessful step, returning per-step `{action, targets, success}`.
