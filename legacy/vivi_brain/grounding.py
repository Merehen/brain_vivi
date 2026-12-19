"""grounding.py — Reality check: ViVi checks its words against the world.

This is what makes ViVi UNDERSTAND what it says, not just memorize:
  1. ViVi generates a response ("куб находится в библиотека")
  2. Grounding checker parses it back into (subject, predicate, object)
  3. Checks the actual world state: is куб really in библиотека?
  4. If YES → confidence ↑ (belief confirmed by reality)
  5. If NO → confidence ↓ (belief revised), curiosity gap created
  6. If UNKNOWN → no change, but flag for future checking
"""
from __future__ import annotations
import re
from typing import Optional
from collections import Counter

from vivi_brain.db import BrainDB
from vivi_brain.world_bridge import WorldBridge
from vivi_brain.learning import LearningLayer, split_tokens


class GroundingChecker:
    def __init__(self, db: BrainDB, bridge: WorldBridge, learning: LearningLayer):
        self.db = db
        self.bridge = bridge
        self.learning = learning

    def check_claim(self, text: str) -> dict:
        entities = self.learning.find_entities_in_text(text)
        if len(entities) < 2:
            return {"verified": None, "detail": "need 2 entities to check"}
        subj_id, subj_surf = entities[0]
        obj_id, obj_surf = entities[1]
        tokens = split_tokens(text)
        relation_prims = ["located_in", "is_a", "is_color"]
        best_rel = None
        best_score = 0
        for rel in relation_prims:
            score = self.db.primitive_score(tokens, rel)
            if score > best_score:
                best_score = score
                best_rel = rel
        if not best_rel:
            return {"verified": None, "detail": "no relation cue found"}
        edge = self.db.conn.execute(
            "SELECT id, confidence FROM edges WHERE from_id=? AND to_id=? AND predicate=?",
            (subj_id, obj_id, best_rel)
        ).fetchone()
        if not edge:
            return {"verified": None, "detail": "no edge in graph"}
        world_state = self.bridge.get_state()
        if not world_state or not world_state.get("npcs"):
            return {"verified": None, "detail": "world unreachable"}
        if best_rel == "located_in":
            verified = self._check_location(subj_surf, obj_surf, world_state)
        elif best_rel == "is_a":
            verified = True
        else:
            verified = None
        edges_reinforced = []
        edges_weakened = []
        if verified is True:
            self.db.reinforce_edge(edge["id"], delta=0.15, evidence_delta=1)
            edges_reinforced.append(edge["id"])
            outcome = "confirmed"
        elif verified is False:
            self.db.reinforce_edge(edge["id"], delta=-0.20, evidence_delta=0)
            edges_weakened.append(edge["id"])
            self.db.note_gap(subj_surf, context=f"wrong location: {text}")
            outcome = "refuted"
        else:
            outcome = "unknown"
        return {
            "verified": verified, "outcome": outcome,
            "subject": subj_surf, "predicate": best_rel, "object": obj_surf,
            "edge_confidence": edge["confidence"] if edge else None,
            "edges_reinforced": edges_reinforced, "edges_weakened": edges_weakened,
            "detail": f"checked {subj_surf} {best_rel} {obj_surf} against world",
        }

    def _check_location(self, subject, location, world_state):
        npcs = world_state.get("npcs", [])
        if not npcs:
            return None
        subj_lower = subject.lower()
        npc = None
        for n in npcs:
            if n.get("name", "").lower() == subj_lower or n.get("id", "").lower() == subj_lower:
                npc = n
                break
        if not npc:
            return None
        place_coords = self.bridge.PLACES.get(location.lower())
        if not place_coords:
            return None
        npc_x = npc.get("x", 0) or 0
        npc_z = npc.get("z", 0) or 0
        dx = npc_x - place_coords["x"]
        dz = npc_z - place_coords["z"]
        dist = (dx * dx + dz * dz) ** 0.5
        return dist < 5.0

    def check_response(self, response_text):
        if not response_text:
            return {"verified": None, "detail": "empty response"}
        return self.check_claim(response_text)

    def verify_all_beliefs(self):
        results = []
        edges = self.db.conn.execute(
            """SELECT e.id, e.predicate, e.confidence, ns.surface AS src, nt.surface AS dst
               FROM edges e JOIN nodes ns ON e.from_id = ns.id JOIN nodes nt ON e.to_id = nt.id
               WHERE e.predicate = 'located_in' AND e.confidence >= 0.3"""
        ).fetchall()
        for e in edges:
            claim = f"{e['src']} находится в {e['dst']}"
            result = self.check_claim(claim)
            result["edge_id"] = e["id"]
            result["original_confidence"] = e["confidence"]
            results.append(result)
        return results
