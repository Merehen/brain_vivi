# Legacy sources note

The following modules are in this folder (transferred from Merehen/vivi-brain foundation):

- __init__.py, activation.py, cycle_v2.py, demo_training.py
- graph_ops.py, grounding.py, teacher.py, world_bridge.py, world_sim.py

If `world_sim.py` is missing after transfer, it is identical to
`Merehen/vivi-brain` branch `foundation` path `legacy/vivi_brain/world_sim.py`.

Legacy depends on modules not in this snapshot (db.py, learning.py) —
it is reference-only, not runnable standalone.
