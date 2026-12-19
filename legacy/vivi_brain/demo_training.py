"""demo_training.py — Demo: teacher trains ViVi through the 3D world.

Shows the full cycle:
  1. Teacher teaches facts (via world bridge)
  2. ViVi perceives + activates the graph
  3. Teacher asks questions
  4. ViVi answers from its graph (not from LLM, not from rules)
  5. ViVi acts in the world (goto, say)
"""
from __future__ import annotations
import sys
import os
import time
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from vivi_brain.db import BrainDB
from vivi_brain.world_bridge import WorldBridge
from vivi_brain.cycle import ViViCycle, seed_lexicon, decide
from vivi_brain.activation import perceive_text, spread_activation, understand
from vivi_brain.teacher import teach_fact, show_object


def demo(world_url="http://127.0.0.1:8080"):
    print("="*70)
    print("ViVi Brain Demo — learning through 3D world")
    print("="*70)
    db = BrainDB(":memory:")
    seed_lexicon(db)
    bridge = WorldBridge(world_url)
    print(f"\n1. Brain initialized: {db.stats()}")
    if bridge.health():
        print(f"   World server: {world_url} [CONNECTED]")
    else:
        print(f"   World server: {world_url} [OFFLINE]")
    training_facts = [
        ("куб", "is_color", "красный"), ("шар", "is_color", "синий"),
        ("куб", "located_in", "библиотека"), ("шар", "located_in", "кухня"),
    ]
    for subj, pred, obj in training_facts:
        teach_fact(db, bridge, subj, pred, obj)
        time.sleep(0.3)
        print(f"   ✓ {subj} --{pred}--> {obj}")
    db.close()
    print(f"\nDemo complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-url", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    demo(args.world_url)
