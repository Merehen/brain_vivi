"""teacher.py — Teacher interface for training ViVi.

The teacher (you) can:
  1. Teach ViVi a fact: "запомни: X — это Y"
  2. Ask ViVi to do something: "подойди к кубу"
  3. Confirm/correct ViVi's response: "да" / "нет, это не куб"
  4. Show ViVi an object: "это красный куб"
"""
from __future__ import annotations
import sys
import time
from typing import Optional

from vivi_brain.db import BrainDB
from vivi_brain.world_bridge import WorldBridge
from vivi_brain.cycle_v2 import ViViCycleV2
from vivi_brain.activation import perceive_text, understand


def teach_fact(db: BrainDB, bridge: WorldBridge, subject: str, predicate: str, obj: str, confidence: float = 0.8):
    src = db.get_or_create_node(subject, block_name="lexicon")
    dst = db.get_or_create_node(obj, block_name="lexicon")
    edge_id = db.get_or_create_edge(src, dst, predicate, confidence)
    db.reinforce_edge(edge_id, delta=0.2, evidence_delta=1)
    bridge.say("ava", f"Запомнила: {subject} {predicate} {obj}.")
    db.log_episode(source="teacher", input_text=f"{subject} {predicate} {obj}", action="teach", outcome="ok")


def show_object(db: BrainDB, bridge: WorldBridge, obj_name: str, properties: dict):
    obj_node = db.get_or_create_node(obj_name, kind="object_type", block_name="world_3d", uri=f"world:{obj_name}")
    for prop, value in properties.items():
        val_node = db.get_or_create_node(value, kind="property", block_name="world_3d")
        pred = f"is_{prop}"
        edge_id = db.get_or_create_edge(obj_node, val_node, pred, 0.8)
        db.reinforce_edge(edge_id, delta=0.2)
    bridge.say("ava", f"Вижу: {obj_name}.")
    db.log_episode(source="teacher", input_text=f"show {obj_name} {properties}", action="show", outcome="ok")


def run_teacher_session(db_path=":memory:", world_url="http://127.0.0.1:8080"):
    db = BrainDB(db_path)
    bridge = WorldBridge(world_url)
    if bridge.health():
        print(f"  World server: {world_url} [OK]")
    else:
        print(f"  World server: {world_url} [UNREACHABLE]")
    cycle = ViViCycleV2(db, bridge, cycle_interval=2.0, npc_target="ava")
    print(f"\n  ViVi brain ready. {db.stats()}")
    print(f"  Commands: teach <s> <p> <o> | show <obj> <k=v> | ask <q> | goto <place> | cycle | stats | quit")
    while True:
        try:
            cmd = input("teacher> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not cmd:
            continue
        parts = cmd.split()
        verb = parts[0].lower()
        if verb == "quit":
            break
        elif verb == "stats":
            print(f"  {db.stats()}")
            top = db.top_active(10)
            if top:
                print(f"  Working memory (top {len(top)}):")
                for n in top:
                    print(f"    {n['surface']:15s} act={n['activation']:.3f}")
        elif verb == "cycle":
            result = cycle.step()
            print(f"  perceived={result['perceived']} wm={result['wm_size']}")
        elif verb == "teach":
            if len(parts) < 4:
                print("  Usage: teach <subject> <predicate> <object>")
                continue
            subject, predicate, obj = parts[1], parts[2], parts[3]
            teach_fact(db, bridge, subject, predicate, obj)
        elif verb == "ask":
            question = " ".join(parts[1:])
            perceive_text(db, question, source="teacher")
            und = understand(db, threshold=0.15)
            print(f"  Understanding (conf={und['confidence']:.2f}):")
            for n in und["nodes"][:5]:
                print(f"    {n['surface']:15s} act={n['activation']:.3f}")
        elif verb == "goto":
            place = parts[1] if len(parts) > 1 else ""
            if bridge.health():
                ok = bridge.goto_place("ava", place)
                print(f"  goto {place}: {'OK' if ok else 'FAILED'}")
        else:
            print(f"  Unknown: {verb}")
    db.close()
    print("  Session ended.")
