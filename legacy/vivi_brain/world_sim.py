"""world_sim.py — Lightweight world simulator (no browser needed).

Maintains virtual world state:
  - Objects with positions (куб, шар, книга, etc.)
  - NPC (Ава) with position
  - Processes commands: goto, say, teach
  - Posts state to the world server's /api/state endpoint
"""
from __future__ import annotations
import json
import time
import threading
import urllib.request
from collections import defaultdict


class WorldSim:
    PLACES = {
        "library": {"x": 8, "z": 8, "name": "библиотека"},
        "kitchen": {"x": 8, "z": 16, "name": "кухня"},
        "bedroom": {"x": 16, "z": 8, "name": "спальня"},
        "living": {"x": 16, "z": 16, "name": "гостиная"},
        "porch": {"x": 4, "z": 4, "name": "крыльцо"},
        "pond": {"x": 24, "z": 24, "name": "пруд"},
    }

    def __init__(self, world_url: str = "http://127.0.0.1:8080"):
        self.world_url = world_url.rstrip("/")
        self.objects: dict[str, dict] = {}
        self.npc = {"id": "ava", "name": "Ава", "x": 4.0, "z": 4.0, "mode": "idle", "sitting": False}
        self.chat_log: list[dict] = []
        self.knowledge: list[str] = []
        self.running = False
        self._thread = None
        self._lock = threading.Lock()

    def add_object(self, name, location, x=None, z=None, kind="object"):
        place = self.PLACES.get(location)
        if place:
            x = x if x is not None else place["x"]
            z = z if z is not None else place["z"]
        else:
            x = x or 0
            z = z or 0
        self.objects[name] = {"name": name, "x": float(x), "z": float(z), "location": location, "kind": kind}

    def move_object(self, name, location):
        if name in self.objects and location in self.PLACES:
            place = self.PLACES[location]
            self.objects[name]["x"] = float(place["x"])
            self.objects[name]["z"] = float(place["z"])
            self.objects[name]["location"] = location

    def goto(self, x, z):
        with self._lock:
            self.npc["x"] = float(x)
            self.npc["z"] = float(z)
            self.npc["mode"] = "idle"

    def goto_place(self, place):
        coords = self.PLACES.get(place)
        if coords:
            self.goto(coords["x"], coords["z"])

    def say(self, text):
        with self._lock:
            self.chat_log.append({"npc": "ava", "text": text, "ts": time.time()})
            if len(self.chat_log) > 20:
                self.chat_log = self.chat_log[-20:]

    def teach(self, fact):
        with self._lock:
            if fact not in self.knowledge:
                self.knowledge.append(fact)

    def process_command(self, cmd):
        kind = cmd.get("kind", "")
        text = cmd.get("text", "")
        data = cmd.get("data", {})
        if kind == "say":
            self.say(text)
        elif kind == "teach":
            fact = data.get("fact", text)
            self.teach(fact)
            self.say(f"Запомнила: {fact}")
        elif kind == "action":
            action = data.get("action", "")
            if action == "goto":
                x = data.get("x")
                z = data.get("z")
                if x is not None and z is not None:
                    self.goto(float(x), float(z))
            elif action in ("come", "follow", "stay", "stop", "sit", "wave", "look", "dance"):
                self.npc["mode"] = action
        elif kind == "chat":
            self.say(text)

    def get_state(self):
        with self._lock:
            return {
                "world": "dom-avy",
                "ts": time.time(),
                "player": {"x": 4.0, "y": 0, "z": 4.0, "yaw": 0},
                "selected": "ava",
                "brain": {"mode": "sim", "model": ""},
                "knowledge": list(self.knowledge),
                "books": [],
                "npcs": [dict(self.npc)],
                "chat": list(self.chat_log[-14:]),
                "objects": {name: {"x": o["x"], "z": o["z"], "location": o["location"], "kind": o["kind"]} for name, o in self.objects.items()},
            }

    def _post_state(self):
        try:
            state = self.get_state()
            body = json.dumps(state).encode("utf-8")
            req = urllib.request.Request(f"{self.world_url}/api/state", data=body, headers={"Content-Type": "application/json"}, method="POST")
            urllib.request.urlopen(req, timeout=2)
        except Exception:
            pass

    def _poll_commands(self):
        try:
            url = f"{self.world_url}/api/commands?after=0"
            with urllib.request.urlopen(url, timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if data.get("ok"):
                for cmd in data.get("commands", []):
                    self.process_command(cmd)
        except Exception:
            pass

    def _run_loop(self):
        while self.running:
            self._post_state()
            self._poll_commands()
            time.sleep(1.0)

    def start(self):
        if self.running:
            return
        self.running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=3)

    def object_at(self, name):
        return self.objects.get(name)

    def npc_at(self):
        return {"x": self.npc["x"], "z": self.npc["z"]}

    def is_npc_near(self, place, threshold=5.0):
        coords = self.PLACES.get(place)
        if not coords:
            return False
        dx = self.npc["x"] - coords["x"]
        dz = self.npc["z"] - coords["z"]
        return (dx * dx + dz * dz) ** 0.5 < threshold

    def is_object_at(self, obj_name, place):
        obj = self.objects.get(obj_name)
        if not obj:
            return False
        return obj.get("location") == place
