#!/usr/bin/env python3
"""
Relational reasoning layer (Upgrade_version)

Turns natural-language, multi-object commands into an ordered plan of normalized
Actions, and resolves each Action's description to concrete object names in the
scene.

Example:
    "Stack all blue cubes, then put the red sphere on top"
        -> [ Action(verb='stack', quantifier='all', color='blue', shape='cube', order=0),
             Action(verb='place', quantifier='the', color='red', shape='sphere',
                    relation='on_top_of', reference_desc='...', order=1) ]

Design note: this is a deliberately small, rule-based parser over the closed
vocabulary of this simulation (4 colors, 3 shapes). It has no external
dependencies. The Action schema is parser-agnostic, so an LLM-based parser could
later be swapped in behind the same interface without touching the executor.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional


# --- Closed vocabulary for this simulation --------------------------------
COLORS = {"red", "blue", "green", "yellow"}

# shape synonyms -> canonical shape name
SHAPE_SYNONYMS = {
    "cube": "cube", "cubes": "cube", "box": "cube", "boxes": "cube", "block": "cube",
    "blocks": "cube",
    "sphere": "sphere", "spheres": "sphere", "ball": "sphere", "balls": "sphere",
    "round": "sphere",
    "cylinder": "cylinder", "cylinders": "cylinder", "can": "cylinder",
}

QUANTIFIER_ALL = {"all", "every", "each", "both"}

# verbs that imply picking + relocating
STACK_VERBS = {"stack", "pile"}
PLACE_VERBS = {"put", "place", "set", "move", "drop"}

# sequence separators -> split a command into ordered clauses
SEQ_PATTERN = re.compile(r"\b(?:then|after that|afterwards|next)\b|[,.;]")

# relation cues
ON_TOP_PATTERN = re.compile(r"\bon (?:top|top of)\b|\bonto\b|\bon\b")
IN_ZONE_PATTERN = re.compile(r"\bin (?:the )?(red|blue|green|yellow) zone\b")


@dataclass
class Action:
    """One normalized step of a plan."""
    verb: str                         # 'stack' | 'place' | 'pick'
    target_desc: str = ""             # raw target text for this step
    target_color: Optional[str] = None
    target_shape: Optional[str] = None
    quantifier: str = "one"           # 'all' | 'one'
    relation: Optional[str] = None    # 'on_top_of' | 'in_zone' | None
    reference_desc: Optional[str] = None   # raw text describing the relation's reference
    reference_color: Optional[str] = None
    reference_shape: Optional[str] = None
    zone: Optional[str] = None        # for relation 'in_zone': 'red'|'blue'|...
    order: int = 0

    def describe(self) -> str:
        q = "all " if self.quantifier == "all" else ""
        desc = f"{self.verb} {q}{self.target_color or ''} {self.target_shape or 'object'}".strip()
        if self.relation == "on_top_of":
            desc += f" on top of {self.reference_color or ''} {self.reference_shape or 'it'}".rstrip()
        elif self.relation == "in_zone":
            desc += f" in {self.zone} zone"
        return desc


def _extract_color(text: str) -> Optional[str]:
    for c in COLORS:
        if re.search(rf"\b{c}\b", text):
            return c
    return None


def _extract_shape(text: str) -> Optional[str]:
    for token in re.findall(r"[a-z]+", text):
        if token in SHAPE_SYNONYMS:
            return SHAPE_SYNONYMS[token]
    return None


def _extract_quantifier(text: str) -> str:
    for token in re.findall(r"[a-z]+", text):
        if token in QUANTIFIER_ALL:
            return "all"
    return "one"


def _extract_verb(text: str) -> str:
    for token in re.findall(r"[a-z]+", text):
        if token in STACK_VERBS:
            return "stack"
        if token in PLACE_VERBS:
            return "place"
        if token == "pick":
            return "pick"
    # default: a bare "<color> <shape>" clause means pick/place it
    return "place"


class CommandParser:
    """Rule-based parser: natural-language command -> ordered list[Action]."""

    def parse(self, text: str) -> List[Action]:
        text = text.strip().lower()
        if not text:
            return []

        clauses = [c.strip() for c in SEQ_PATTERN.split(text) if c and c.strip()]
        actions: List[Action] = []

        for i, clause in enumerate(clauses):
            action = self._parse_clause(clause, order=i)
            if action is not None:
                actions.append(action)
        return actions

    def _parse_clause(self, clause: str, order: int) -> Optional[Action]:
        verb = _extract_verb(clause)
        quantifier = _extract_quantifier(clause)

        # Detect a relation and split target vs reference around it.
        relation = None
        zone = None
        reference_part = ""
        target_part = clause

        zone_match = IN_ZONE_PATTERN.search(clause)
        if zone_match:
            relation = "in_zone"
            zone = zone_match.group(1)
            target_part = clause[:zone_match.start()]
        else:
            top_match = ON_TOP_PATTERN.search(clause)
            if top_match:
                relation = "on_top_of"
                target_part = clause[:top_match.start()]
                reference_part = clause[top_match.end():]

        target_color = _extract_color(target_part)
        target_shape = _extract_shape(target_part)

        reference_color = _extract_color(reference_part) if reference_part else None
        reference_shape = _extract_shape(reference_part) if reference_part else None

        # A clause with no target attributes and no relation is not actionable.
        if target_color is None and target_shape is None and relation is None:
            return None

        return Action(
            verb=verb,
            target_desc=target_part.strip(),
            target_color=target_color,
            target_shape=target_shape,
            quantifier=quantifier,
            relation=relation,
            reference_desc=reference_part.strip() or None,
            reference_color=reference_color,
            reference_shape=reference_shape,
            zone=zone,
            order=order,
        )


class ObjectSelector:
    """
    Resolve an Action's symbolic description to concrete object names in the scene.

    Holds a reference to the simulation so it can use both the symbolic attribute
    filter (authoritative for explicit color/shape) and, as a fallback, CLIP
    similarity for vague phrasing.
    """

    def __init__(self, sim):
        self.sim = sim

    def resolve_targets(self, action: Action) -> List[str]:
        """Return the object names this action should act on."""
        # Symbolic path: explicit color and/or shape.
        if action.target_color is not None or action.target_shape is not None:
            matches = self.sim.filter_objects_by_attributes(
                color=action.target_color, shape=action.target_shape
            )
            if action.quantifier == "all":
                return matches
            return matches[:1] if matches else []

        # Vague path: fall back to CLIP over the live scene.
        return self._resolve_with_clip(action.target_desc, take_all=(action.quantifier == "all"))

    def resolve_reference(self, action: Action) -> Optional[str]:
        """
        Resolve the reference object for an 'on_top_of' relation. If the reference
        names a color/shape, resolve it symbolically; otherwise default to the top
        of the most recently created stack.
        """
        if action.reference_color is not None or action.reference_shape is not None:
            matches = self.sim.filter_objects_by_attributes(
                color=action.reference_color, shape=action.reference_shape
            )
            if matches:
                return matches[0]

        # Default: top of the most recent stack, if any.
        if self.sim.stacks:
            last_stack = list(self.sim.stacks.values())[-1]
            return last_stack[-1]
        return None

    def _resolve_with_clip(self, desc: str, take_all: bool) -> List[str]:
        if not desc:
            return []
        _, bounding_boxes, crops = self.sim.capture_and_process_scene()
        if not crops:
            return []
        scores = self.sim.compute_object_similarity(crops, desc)
        if not scores:
            return []
        mode = "all" if take_all else "best"
        return self.sim.select_objects(scores, mode=mode)
