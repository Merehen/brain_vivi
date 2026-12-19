# ViVi Brain

Multi-block graph cognitive system that learns **methods**, not just content.

## Architecture

```
SQLite substrate (one file)
├── blocks/nodes/edges         — semantic memory (property graph)
├── working_memory             — activations with decay
├── episodes                   — episodic memory
├── cue_stats                  — learned word→primitive signals
├── response_patterns          — learned sentence templates
├── curiosity_gaps             — unknown words → questions
├── surface_forms              — word→entity associations
└── methods                    — DISCOVERED solution methods
```

## Key Modules

| Module | Role |
|---|---|
| `db.py` | SQLite multi-block graph + access layer |
| `learning.py` | Cue/template/surface learning, no hardcoded rules |
| `graph_ops.py` | Generic graph operations (walk, lookup, chain, repeated_walk) |
| `method_registry.py` | Method discovery: tries operations, saves what works |
| `activation.py` | Spreading activation (ACT-R style) |
| `cycle_v2.py` | No-hardcoded-rules cycle (perceive→infer→generate→act) |
| `grounding.py` | Reality check: verifies claims against world state |
| `distiller.py` | Pattern discovery from episodes |
| `world_bridge.py` | HTTP client to 3D world server |
| `world_sim.py` | Virtual world simulator (no browser needed) |
| `training_session.py` | 7-phase training curriculum |

## Proof Tests

| Test | What it proves | Result |
|---|---|---|
| `proof_arithmetic.py` | Addition via graph walk | 12/12 unseen ✓ |
| `proof_multiplication.py` | Multiplication as repeated addition | 14/14 unseen ✓ |
| `proof_transitive.py` | Transitive reasoning (A→B, B→C → A→C) | 9/9 unseen ✓ |
| `proof_method_discovery.py` | ViVi DISCOVERS which operation solves the problem | 23/23 unseen ✓ |
| `proof_no_hardcoded.py` | No hardcoded response strings | 5/5 ✓ |
| `proof_child_learning.py` | Error-driven learning + pattern discovery | 4/4 ✓ |

## Quick Start

```python
from vivi_brain.db import BrainDB
from vivi_brain.learning import LearningLayer

db = BrainDB("vivi_world.db")
learning = LearningLayer(db)

# Teach sequence
learning.teach_sequence(["1","2","3","4","5","6","7","8","9"])

# Teach addition
learning.teach_addition_example("1", "1", "2")

# Solve
print(learning.walk_sequence("2", 3))  # → "5"
```

## Method Discovery

ViVi doesn't use hardcoded algorithms. She TRIES graph operations
and DISCOVERS which one works:

```
Problem: 2+3=? (expected: 5)
  ✗ lookup(2, "addition_result") → None
  ✓ walk(2, "next", 3) → "5" → MATCH!
  → Saved: method "addition" = walk(start, "next", steps)

Problem: 2×3=? (expected: 6)
  ✗ walk(2, "next", 3) → "5" (addition fails for mult!)
  ✓ repeated_walk(2, "next", 2, 2) → "6" → MATCH!
  → Saved: method "multiplication" = repeated_walk(...)
  → Insight: multiplication = repeated addition
```

Methods are stored in SQLite, not in code.
