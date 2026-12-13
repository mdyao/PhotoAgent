"""
M3.2 — 把 ``plan_atomic_steps`` 输出的线性 steps 列表转成一个最小 Edit Graph。

Edit Graph 数据结构::

    {
      "nodes": [{"id": "n0", "op": "color_grade", "prompt": "...", "depends_on": []}, ...],
      "edges": [{"from": "n0", "to": "n1"}, ...],
      "constraints": ["preserve_face_id", ...]
    }

提供:
- ``steps_to_graph(steps)``：默认按线性依赖建图，节点 id ``n0``…``nN``。
- ``topo_order(graph)``：返回拓扑序的节点列表；如果有环则按原顺序返回。
- ``graph_to_steps(graph)``：按 ``topo_order`` 还原 steps，便于现有主循环消费。
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from typing import Any, Dict, List, Sequence

logger = logging.getLogger(__name__)


def steps_to_graph(steps: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, str]] = []
    for i, s in enumerate(steps):
        node_id = f"n{i}"
        depends = []
        if i > 0:
            depends = [f"n{i - 1}"]
            edges.append({"from": f"n{i - 1}", "to": node_id})
        nodes.append(
            {
                "id": node_id,
                "op": str(s.get("operation_type") or "semantic_edit"),
                "prompt": str(s.get("prompt") or ""),
                "depends_on": depends,
                "raw": dict(s),
            }
        )
    return {"nodes": nodes, "edges": edges, "constraints": []}


def topo_order(graph: Dict[str, Any]) -> List[Dict[str, Any]]:
    nodes = list(graph.get("nodes", []))
    by_id = {n["id"]: n for n in nodes}
    indeg: Dict[str, int] = defaultdict(int)
    adj: Dict[str, List[str]] = defaultdict(list)
    for e in graph.get("edges", []):
        a, b = e.get("from"), e.get("to")
        if a in by_id and b in by_id:
            indeg[b] += 1
            adj[a].append(b)
    q = deque([nid for nid in by_id if indeg[nid] == 0])
    order: List[str] = []
    while q:
        x = q.popleft()
        order.append(x)
        for y in adj[x]:
            indeg[y] -= 1
            if indeg[y] == 0:
                q.append(y)
    if len(order) != len(by_id):
        logger.warning("[edit_graph] cycle detected, falling back to original order")
        return list(nodes)
    return [by_id[x] for x in order]


def graph_to_steps(graph: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {**n.get("raw", {}), "prompt": n["prompt"], "operation_type": n["op"]}
        for n in topo_order(graph)
    ]
