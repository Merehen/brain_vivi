"""vivi_brain — Multi-block graph brain for ViVi.

One substrate (SQLite). Layers:
  1. Working memory      — activations with decay
  2. Semantic memory     — block graph (blocks/nodes/edges + per-block tables)
  3. Episodic memory     — episodes + outcomes
  4. Procedural memory   — skills (stub)
  5. Goals/motivation    — goals with priorities
  6. Understanding log   — activation snapshots (diagnostic)
  7. Block registry      — which block created which table

The cycle: perceive → activate → understand → decide → act → outcome.

NOTE: cycle.py (old, with seed_lexicon + hardcoded decide) is DEPRECATED.
      cycle_v2.py (no hardcoded rules, LearningLayer-based) is the canonical cycle.
      This was flagged in the technical audit — __init__ was exporting the wrong one.

Usage:
  from vivi_brain.db import BrainDB
  from vivi_brain.cycle_v2 import ViViCycleV2
  from vivi_brain.world_bridge import WorldBridge

  db = BrainDB("vivi.db")
  bridge = WorldBridge("http://127.0.0.1:8080")
  cycle = ViViCycleV2(db, bridge)
  cycle.run()

Or interactive teacher:
  python -m vivi_brain.teacher
"""
from vivi_brain.db import BrainDB
from vivi_brain.activation import (
    perceive_text, perceive_world_state, spread_activation,
    understand, detect_new_domain, base_level_activation,
)
from vivi_brain.world_bridge import WorldBridge
from vivi_brain.cycle_v2 import ViViCycleV2
from vivi_brain.learning import LearningLayer

__all__ = [
    "BrainDB",
    "WorldBridge",
    "ViViCycleV2",
    "LearningLayer",
    "perceive_text", "perceive_world_state",
    "spread_activation", "understand", "detect_new_domain",
    "base_level_activation",
]
