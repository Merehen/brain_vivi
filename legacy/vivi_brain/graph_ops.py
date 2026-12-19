"""graph_ops.py — Primitive graph operations ViVi can try.

These are NOT algorithms for specific problems (addition, multiplication).
They are GENERIC graph operations — the building blocks ViVi combines
to discover solution methods.

Operations:
  lookup:     find direct edge (A, predicate, ?) → B
  walk:       follow edges of type P from A, N steps → result
  chain:      walk and collect all nodes along the way → list
  count:      count steps between A and B via predicate P → integer
  reverse:    find (?, predicate, B) → A
"""
from __future__ import annotations
from typing import Optional, Callable
from dataclasses import dataclass

from vivi_brain.db import BrainDB


@dataclass
class GraphOp:
    name: str
    func: Callable
    description: str


def lookup(db: BrainDB, from_surface: str, predicate: str) -> Optional[str]:
    from_node = db.surface_to_entity(from_surface)
    if from_node is None:
        return None
    edge = db.conn.execute(
        "SELECT to_id FROM edges WHERE from_id=? AND predicate=? ORDER BY confidence DESC LIMIT 1",
        (from_node, predicate)
    ).fetchone()
    if not edge:
        return None
    node = db.node_by_id(edge["to_id"])
    return node["surface"] if node else None


def walk(db: BrainDB, start: str, edge_type: str, steps: int) -> Optional[str]:
    current = db.surface_to_entity(start)
    if current is None:
        return None
    for _ in range(steps):
        edge = db.conn.execute(
            "SELECT to_id FROM edges WHERE from_id=? AND predicate=?",
            (current, edge_type)
        ).fetchone()
        if not edge:
            return None
        current = edge["to_id"]
    node = db.node_by_id(current)
    return node["surface"] if node else None


def chain(db: BrainDB, start: str, edge_type: str, max_depth: int = 10) -> list[str]:
    current = db.surface_to_entity(start)
    if current is None:
        return []
    result = []
    visited = {current}
    for _ in range(max_depth):
        edge = db.conn.execute(
            "SELECT to_id FROM edges WHERE from_id=? AND predicate=?",
            (current, edge_type)
        ).fetchone()
        if not edge or edge["to_id"] in visited:
            break
        current = edge["to_id"]
        visited.add(current)
        node = db.node_by_id(current)
        if node:
            result.append(node["surface"])
    return result


def count_steps(db: BrainDB, start: str, end: str, edge_type: str) -> Optional[int]:
    current = db.surface_to_entity(start)
    end_node = db.surface_to_entity(end)
    if current is None or end_node is None:
        return None
    steps = 0
    visited = {current}
    while current != end_node:
        edge = db.conn.execute(
            "SELECT to_id FROM edges WHERE from_id=? AND predicate=?",
            (current, edge_type)
        ).fetchone()
        if not edge or edge["to_id"] in visited:
            return None
        current = edge["to_id"]
        visited.add(current)
        steps += 1
        if steps > 100:
            return None
    return steps


def reverse_lookup(db: BrainDB, to: str, predicate: str) -> list[str]:
    to_node = db.surface_to_entity(to)
    if to_node is None:
        return []
    rows = db.conn.execute(
        "SELECT ns.surface AS src FROM edges e JOIN nodes ns ON e.from_id = ns.id WHERE e.to_id=? AND e.predicate=? ORDER BY e.confidence DESC",
        (to_node, predicate)
    ).fetchall()
    return [r["src"] for r in rows]


def repeated_walk(db: BrainDB, start: str, edge_type: str, step_size: int, repetitions: int) -> Optional[str]:
    current = start
    for _ in range(repetitions):
        result = walk(db, current, edge_type, step_size)
        if result is None:
            return None
        current = result
    return current


OPERATIONS = {
    "lookup": GraphOp("lookup", lookup, "find direct edge A--P-->B"),
    "walk": GraphOp("walk", walk, "follow P-edges N steps from A"),
    "chain": GraphOp("chain", chain, "walk and collect all nodes"),
    "count": GraphOp("count", count_steps, "count steps from A to B"),
    "reverse": GraphOp("reverse", reverse_lookup, "find all A where A--P-->B"),
    "repeated_walk": GraphOp("repeated_walk", repeated_walk, "walk N steps, repeated M times"),
}


def try_operation(db: BrainDB, op_name: str, **kwargs):
    op = OPERATIONS.get(op_name)
    if not op:
        return None
    try:
        return op.func(db, **kwargs)
    except Exception:
        return None
