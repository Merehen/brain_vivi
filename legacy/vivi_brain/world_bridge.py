"""world_bridge.py — HTTP client to the 3D world server.

The world server (download/world/world/server.py) exposes:
  GET  /api/state           — current world state
  GET  /api/commands?after=N — command queue
  POST /api/command          — send command to NPC
"""
from __future__ import annotations
import json
import urllib.request
import urllib.error
import time
from typing import Optional


class WorldBridge:
    def __init__(self, base_url: str = "http://127.0.0.1:8080"):
        self.base_url = base_url.rstrip("/")
        self._last_command_id = 0

    def _get(self, path: str, timeout: float = 5.0) -> Optional[dict]:
        url = f"{self.base_url}{path}"
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def _post(self, path: str, data: dict, timeout: float = 5.0) -> Optional[dict]:
        url = f"{self.base_url}{path}"
        try:
            body = json.dumps(data).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def get_state(self) -> Optional[dict]:
        r = self._get("/api/state")
        if r and r.get("ok"):
            return r.get("state", {})
        return None

    def get_commands(self) -> list[dict]:
        r = self._get(f"/api/commands?after={self._last_command_id}")
        if not r or not r.get("ok"):
            return []
        cmds = r.get("commands", [])
        if cmds:
            self._last_command_id = max(c["id"] for c in cmds)
        return cmds

    def say(self, target: str, text: str) -> bool:
        r = self._post("/api/command", {"target": target, "kind": "say", "text": text, "source": "vivi"})
        return bool(r and r.get("ok"))

    def chat(self, target: str, text: str) -> bool:
        r = self._post("/api/command", {"target": target, "kind": "chat", "text": text, "source": "vivi"})
        return bool(r and r.get("ok"))

    def teach(self, target: str, fact: str) -> bool:
        r = self._post("/api/command", {"target": target, "kind": "teach", "data": {"fact": fact}, "source": "vivi"})
        return bool(r and r.get("ok"))

    def action(self, target: str, action: str, x: Optional[float] = None, z: Optional[float] = None) -> bool:
        data = {"action": action}
        if x is not None and z is not None:
            data["x"] = x
            data["z"] = z
        r = self._post("/api/command", {"target": target, "kind": "action", "data": data, "source": "vivi"})
        return bool(r and r.get("ok"))

    def goto(self, target: str, x: float, z: float) -> bool:
        return self.action(target, "goto", x=x, z=z)

    PLACES = {
        "library": {"x": 8, "z": 8},
        "kitchen": {"x": 8, "z": 16},
        "bedroom": {"x": 16, "z": 8},
        "living": {"x": 16, "z": 16},
        "porch": {"x": 4, "z": 4},
        "pond": {"x": 24, "z": 24},
    }

    def goto_place(self, target: str, place: str) -> bool:
        p = self.PLACES.get(place.lower())
        if not p:
            return False
        return self.goto(target, p["x"], p["z"])

    def health(self) -> bool:
        r = self._get("/api/health", timeout=2.0)
        return bool(r and r.get("ok"))
