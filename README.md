# Upgrade_version — Multi-Object Relational Reasoning

This folder is a **self-contained copy** of the project with a new capability added:
**natural-language commands that involve multiple objects and relationships between
them**, e.g.

> "Stack all blue cubes, then put the red sphere on top"

The original files in the project root are **unchanged**. Everything here is a copy;
modifications live only in this folder.

## What's in here

| File | Status | Notes |
|---|---|---|
| `panda_vision_simulation.py` | copied + extended | new relational primitives + extra blue cubes |
| `color_sorting_vlm.py` | copied + extended | new **mode 3** menu option + demo driver |
| `relational_reasoning.py` | **new** | command parser + object selector |
| `requirements.txt` | copied | unchanged |

## How to run

```bash
cd /home/rgt/vlm-robot-color-sorting/Upgrade_version
../.venv/bin/python color_sorting_vlm.py
```

Choose **mode 3** at the menu, then type commands like:
- `stack all blue cubes`
- `stack all blue cubes, then put the red sphere on top`
- `put the red cube on top of the green sphere`
- `move all blue cubes in the blue zone`

## What changed (mapped to the design in `../update.md`)

### New module: `relational_reasoning.py`
- **`Action` dataclass** — one normalized plan step (verb, color, shape, quantifier,
  relation, reference, order).
- **`CommandParser`** — rule-based parser over the closed vocabulary (4 colors,
  3 shapes). Splits on "then"/","; extracts verb, quantifier ("all" vs "the"),
  target color/shape, and relations ("on top of", "in the X zone").
- **`ObjectSelector`** — resolves an Action to concrete object names. Uses the
  authoritative symbolic attribute filter when color/shape are explicit, and falls
  back to CLIP similarity for vague phrasing.

### Extended `panda_vision_simulation.py`
New runtime state in `__init__`: `self.held_object`, `self.stacks`,
`self.stack_base_position`.

New methods:
- `filter_objects_by_attributes(color, shape)` — symbolic set filter over ground-truth
  object configs.
- `select_objects(scores, mode, k, threshold)` — set-aware generalization of
  `select_best_object` (`best`/`all`/`topk`/`thresh`).
- `get_object_top_position(name)` — live top-surface (x, y, z) via `p.getAABB`.
- `place_object_on_top(target, clearance)` — stack the held object onto another.
- `stack_objects(names, base_position)` — build a tower bottom→top.
- `run_relational_command(text)` — parse → execute ordered plan; returns per-step
  results.

Scene change: added `blue_cube_2`, `blue_cube_3` so "stack **all** blue cubes" is
meaningful.

The existing public methods and modes 1 & 2 are untouched; all new behavior is additive.

## Verified

- Parser produces correct `Action` plans for all example commands (unit-tested).
- Headless integration run of the full example command parses, resolves "all blue
  cubes", builds the stack in order, and places the sphere — end to end without errors.

## Known limitation (carry-over from base project)

**Grasp/stack stability.** In headless tests the first stack level holds, but cubes
can slip out of the gripper during transport on later picks, so tall towers don't
always stay aligned. This is a property of the *original* `pick_object` grasp (gripper
force / finger friction / transport speed), not of the relational layer — the planning,
selection, and stacking-target math are correct. Improving it means tuning the grasp
(higher gripper force, more finger friction, slower/again-lower transport, or a fixed
constraint while carrying). Left as a follow-up so it doesn't change base behavior.
