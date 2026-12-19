"""activation.py — Spreading activation over the multi-block graph.

ACT-R-inspired: activation of a node = base_level (frequency + recency)
+ spreading from neighbours via edges weighted by confidence.

The cycle:
  1. PERCEPT injects activation into nodes matching the input
  2. SPREAD propagates activation along edges (one hop per call,
     multi-hop by repeated calls)
  3. DECAY attenuates everything, prunes below threshold
  4. TOP-K gives the working set (the "understood subgraph")
"""
from __future__ import annotations
import math
import time
from typing import Optional
from collections import defaultdict

from vivi_brain.db import BrainDB


def base_level_activation(frequency: int, last_seen_ts: Optional[str],
                          decay: float = 0.5,
                          now: Optional[float] = None) -> float:
    """ACT-R base-level learning: B = ln(sum(t_j^(-d)))

    Simplified: more frequent + more recent → higher activation.
    Returns 0..1.
    """
    if frequency <= 0:
        return 0.0
    if now is None:
        now = time.time()
    if last_seen_ts:
        try:
            t = time.mktime(time.strptime(last_seen_ts, "%Y-%m-%dT%H:%M:%S"))
            age = max(1.0, now - t)
        except Exception:
            age = 3600.0
    else:
        age = 3600.0
    recency = 1.0 / (1.0 + math.log(1.0 + age / 3600.0))
    freq_factor = math.log(1.0 + frequency) / math.log(20.0)
    return min(1.0, 0.4 * freq_factor + 0.4 * recency + 0.2)


def spread_activation(db: BrainDB, hops: int = 2,
                      spread_factor: float = 0.5,
                      min_activation: float = 0.1):
    for hop in range(hops):
        active = db.conn.execute(
            "SELECT node_id, activation FROM working_memory WHERE activation >= ?",
            (min_activation,),
        ).fetchall()
        if not active:
            break
        new_activations = defaultdict(float)
        for row in active:
            src_id = row["node_id"]
            src_act = row["activation"]
            edges = db.conn.execute(
                "SELECT to_id, confidence FROM edges WHERE from_id=?", (src_id,)
            ).fetchall()
            for e in edges:
                propagated = src_act * spread_factor * e["confidence"]
                new_activations[e["to_id"]] = max(
                    new_activations[e["to_id"]], propagated
                )
        for node_id, act in new_activations.items():
            if act >= min_activation:
                db.activate(node_id, strength=act, source="spread")
        db.decay_working_memory()


def perceive_text(db: BrainDB, text: str, source: str = "chat"):
    import re
    tokens = re.findall(r'\w+|[^\w\s]', text.lower(), flags=re.UNICODE)
    activated = []
    for tok in tokens:
        rows = db.conn.execute(
            "SELECT id, surface FROM nodes WHERE LOWER(surface)=?", (tok,)
        ).fetchall()
        for r in rows:
            db.activate(r["id"], strength=1.0, source=source)
            activated.append(r["surface"])
    return activated


def perceive_world_state(db: BrainDB, state: dict):
    activated = []
    for npc in state.get("npcs", []):
        name = npc.get("name", "").lower()
        if name:
            rows = db.conn.execute(
                "SELECT id FROM nodes WHERE LOWER(surface)=?", (name,)
            ).fetchall()
            for r in rows:
                db.activate(r["id"], strength=0.8, source="world")
                activated.append(name)
    for fact in state.get("knowledge", []):
        activated.extend(perceive_text(db, fact, source="world"))
    for msg in state.get("chat", [])[-3:]:
        if isinstance(msg, dict):
            text = msg.get("text", "")
        else:
            text = str(msg)
        activated.extend(perceive_text(db, text, source="chat"))
    return activated


def understand(db: BrainDB, threshold: float = 0.15,
               max_nodes: int = 20) -> dict:
    top = db.top_active(max_nodes)
    if not top:
        return {"nodes": [], "edges": [], "confidence": 0.0, "missing": []}
    top_ids = {n["id"] for n in top}
    edges = []
    for n in top:
        neighbors = db.neighbors(n["id"])
        for edge, neighbor in neighbors:
            if neighbor["id"] in top_ids:
                edges.append({
                    "from": n["surface"], "to": neighbor["surface"],
                    "predicate": edge["predicate"],
                    "confidence": edge["confidence"],
                })
    mean_act = sum(n["activation"] for n in top) / len(top)
    return {
        "nodes": [{"id": n["id"], "surface": n["surface"],
                   "kind": n["kind"], "activation": round(n["activation"], 3),
                   "block": n["block_id"]} for n in top],
        "edges": edges,
        "confidence": round(mean_act, 3),
        "missing": [],
    }


def detect_new_domain(db: BrainDB, threshold: float = 0.2) -> bool:
    top = db.top_active(1)
    if not top:
        return True
    return top[0]["activation"] < threshold
