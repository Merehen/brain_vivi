"""cycle_v2.py — No-hardcoded-rules brain cycle.

Replaces cycle.py's hardcoded decide() and seed_lexicon with
learning-based approach:

  - Brain starts EMPTY (no seed words, no seed edges)
  - Teacher provides examples → brain learns cues, surfaces, templates
  - Intent detection uses LEARNED cue scores, not pattern matching
  - Response generation retrieves LEARNED templates, not hardcoded strings
  - Unknown words → curiosity gaps (not hardcoded "я не знаю")
"""
from __future__ import annotations
import time
from typing import Optional

from vivi_brain.db import BrainDB
from vivi_brain.world_bridge import WorldBridge
from vivi_brain.activation import (
    perceive_text, perceive_world_state, spread_activation, understand,
)
from vivi_brain.learning import LearningLayer, split_tokens


class ViViCycleV2:
    """The no-rules brain cycle."""

    def __init__(self, db, bridge, cycle_interval=2.0, npc_target="ava"):
        self.db = db
        self.bridge = bridge
        self.cycle_interval = cycle_interval
        self.npc_target = npc_target
        self.learning = LearningLayer(db)
        self.episode_count = 0
        self.last_state = None

    def teach_entity(self, surface, kind="object_type", uri=""):
        self.learning.teach_entity_name(surface, kind, uri)
        self.db.log_episode("teacher", f"show: {surface} ({kind})", action="show", outcome="ok")

    def teach_fact(self, text, subject, predicate, obj):
        self.learning.teach_relation(text, subject, predicate, obj)
        self.db.log_episode("teacher", f"teach: {text}", action="teach", outcome="ok")

    def teach_question(self, question, primitive, entities=None):
        self.learning.teach_question_cue(question, primitive, entities)
        self.db.log_episode("teacher", f"question cue: {question} -> {primitive}", action="teach_cue", outcome="ok")

    def teach_greeting(self, greeting, response):
        self.learning.teach_greeting(greeting, response)

    def teach_command(self, command_word):
        self.learning.teach_command_cue(command_word, "command")

    def teach_clarify_pattern(self, template):
        self.learning.teach_clarification_pattern(template)

    def teach_response_template(self, primitive, template, slot_kinds="entity"):
        self.learning.teach_response(primitive, template, slot_kinds)

    def perceive(self):
        state = self.bridge.get_state()
        commands = self.bridge.get_commands()
        entities_found = []
        unknowns = []
        if state:
            self.last_state = state
            entities_found = perceive_world_state(self.db, state)
        for cmd in commands:
            text = cmd.get("text", "")
            if text:
                found = perceive_text(self.db, text, source=cmd.get("kind", "chat"))
                entities_found.extend(found)
                for tok in split_tokens(text):
                    if not self.db.surface_to_entity(tok):
                        unknowns.append(tok)
                        self.db.note_gap(tok, context=text)
        return {"entities": entities_found, "unknowns": unknowns, "commands": commands, "state": state}

    def activate(self):
        spread_activation(self.db, hops=2)

    def decide_and_respond(self, text, perc):
        intent, conf = self.learning.detect_intent(text)
        response = self.learning.generate_response(intent, text)
        if not response:
            response = {"text": "", "action": "clarify", "outcome": "unknown"}
        ep_id = self.db.log_episode("user", text, action=intent, outcome=response.get("outcome", ""))
        und = understand(self.db)
        self.db.log_understanding(ep_id)
        response["intent"] = intent
        response["intent_confidence"] = conf
        response["episode_id"] = ep_id
        return response

    def act(self, response):
        text = response.get("text", "")
        action = response.get("action")
        if action == "execute":
            action_type = response.get("action_type", "")
            if action_type:
                ok = self.bridge.action(self.npc_target, action_type)
                return {"action": action_type, "ok": ok}
            return None
        if action == "clarify":
            if text and self.bridge.health():
                ok = self.bridge.say(self.npc_target, text)
                return {"action": "clarify", "text": text, "ok": ok}
            return {"action": "clarify", "text": text, "ok": False}
        if text and self.bridge.health():
            ok = self.bridge.say(self.npc_target, text)
            return {"action": "say", "text": text, "ok": ok}
        return None

    def step(self):
        perc = self.perceive()
        self.activate()
        responses = []
        for cmd in perc.get("commands", []):
            if cmd.get("kind") in ("chat", "say"):
                text = cmd.get("text", "")
                resp = self.decide_and_respond(text, perc)
                act_res = self.act(resp)
                resp["action_result"] = act_res
                responses.append(resp)
        self.db.decay_working_memory()
        return {
            "perceived": len(perc.get("entities", [])),
            "unknowns": perc.get("unknowns", []),
            "wm_size": self.db.working_memory_size(),
            "responses": [{"intent": r["intent"], "text": r.get("text", "")[:60], "outcome": r.get("outcome", "")} for r in responses],
        }

    def run(self, max_cycles=None, verbose=True):
        self.running = True
        cycle = 0
        while self.running:
            if max_cycles and cycle >= max_cycles:
                break
            try:
                result = self.step()
                if verbose and result.get("responses"):
                    for r in result["responses"]:
                        print(f"  cycle {cycle}: intent={r['intent']} outcome={r['outcome']} text=\"{r['text']}\"")
            except KeyboardInterrupt:
                break
            except Exception as e:
                if verbose:
                    print(f"  cycle {cycle}: ERROR {e}")
            cycle += 1
            time.sleep(self.cycle_interval)
