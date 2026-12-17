"""
Closest nodes of a given type: "a dancing woman" -> the CommercialFilm she is in.

The search matches any node of the graph (a person, an event...). From each of
those seeds, the graph is walked to the nearest nodes of the wanted types, which
are then ranked:

    relevance(target) = sum over its seeds of  score * distance_decay ** distance / log2(1 + n)

- score: the seed's embedding similarity to the question;
- distance: relationships between the seed and the target (0: the target is a seed),
  each multiplying the score by distance_decay (0.5 by default);
- n: how many targets the seed reaches at that distance or closer, so that a node
  shared by many targets (a brand, a country) says little about any of them
  (left out of the formula without penalize_shared).

A walk stops at the first target it meets: a target is never reached through
another one.
"""

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional

from .config import logger
from .db_adapter import GraphAdapter
from .models import RetrievalNode, RetrievalTarget, TargetMatch, TargetPathStep

# Relationships read per hop: bounds the walk around very connected nodes.
MAX_RELATIONSHIPS_PER_HOP = 50_000
# Seeds reported per target, the most telling first (all count in its relevance).
MAX_MATCHES_PER_TARGET = 5

# Not content: the indexer's own nodes.
_CONTENT = "NOT {n}:GraphChunk AND NOT {n}:Community"


@dataclass
class _Node:
    name: str
    is_target: bool


@dataclass
class _Edge:
    to: str
    rel_type: str


def _read_seeds(db: GraphAdapter, ids: List[str], types: List[str]) -> Dict[str, _Node]:
    id_fn = db.id_function
    rows = db.query(
        f"""
        MATCH (n)
        WHERE toString({id_fn}(n)) IN $ids AND {_CONTENT.format(n="n")}
        RETURN toString({id_fn}(n)) AS id, coalesce(n.label, n.name, "") AS name,
               any(l IN labels(n) WHERE l IN $types) AS is_target
        """,
        params={"ids": ids, "types": types},
    )
    return {r["id"]: _Node(str(r["name"]), bool(r["is_target"])) for r in rows}


def _read_neighbours(
    db: GraphAdapter,
    ids: List[str],
    types: List[str],
    allowed_rel_types: Optional[List[str]],
    denied_rel_types: Optional[List[str]],
) -> list:
    id_fn = db.id_function
    filters = [f"toString({id_fn}(n)) IN $ids", _CONTENT.format(n="m")]
    params = {"ids": ids, "types": types, "limit": MAX_RELATIONSHIPS_PER_HOP}
    if allowed_rel_types:
        filters.append("type(r) IN $allowed_rel_types")
        params["allowed_rel_types"] = allowed_rel_types
    if denied_rel_types:
        filters.append("NOT type(r) IN $denied_rel_types")
        params["denied_rel_types"] = denied_rel_types
    rows = db.query(
        f"""
        MATCH (n)-[r]-(m)
        WHERE {" AND ".join(filters)}
        RETURN DISTINCT toString({id_fn}(n)) AS source, toString({id_fn}(m)) AS id,
               type(r) AS rel_type, coalesce(m.label, m.name, "") AS name,
               any(l IN labels(m) WHERE l IN $types) AS is_target
        LIMIT $limit
        """,
        params=params,
    )
    if len(rows) >= MAX_RELATIONSHIPS_PER_HOP:
        logger.warning(
            f"Target search: more than {MAX_RELATIONSHIPS_PER_HOP} relationships in one hop; "
            "some targets may be missed."
        )
    return rows


def _walk(seed: str, nodes: Dict[str, _Node], edges: Dict[str, List[_Edge]], max_hops: int):
    """The targets nearest to a seed: {target id: [(node id, relationship type to it), ...]}."""
    reached = {seed: [(seed, None)]}
    found = {}
    frontier = [seed]
    for hop in range(max_hops + 1):
        following = []
        for node_id in frontier:
            if nodes[node_id].is_target:
                found[node_id] = reached[node_id]
                continue  # never through a target
            if hop == max_hops:
                continue
            for edge in edges.get(node_id, ()):
                if edge.to not in reached:
                    reached[edge.to] = reached[node_id] + [(edge.to, edge.rel_type)]
                    following.append(edge.to)
        frontier = following
    return found


def find_targets(
    db: GraphAdapter,
    seed_scores: Dict[str, float],
    target_types: List[str],
    max_targets: int,
    max_hops: int,
    allowed_rel_types: Optional[List[str]] = None,
    denied_rel_types: Optional[List[str]] = None,
    distance_decay: float = 0.5,
    penalize_shared: bool = True,
) -> List[RetrievalTarget]:
    """
    The nodes of `target_types` closest to the seeds, best first; empty when none
    is within `max_hops` relationships of a seed. `seed_scores`: node id -> its
    similarity to the question.
    """
    if not seed_scores:
        return []
    nodes = _read_seeds(db, list(seed_scores), target_types)

    # The graph around the seeds, one query per hop, whatever the number of seeds.
    edges: Dict[str, List[_Edge]] = defaultdict(list)
    frontier = [node_id for node_id, node in nodes.items() if not node.is_target]
    for _ in range(max_hops):
        if not frontier:
            break
        following = []
        for row in _read_neighbours(
            db, frontier, target_types, allowed_rel_types, denied_rel_types
        ):
            edges[row["source"]].append(_Edge(row["id"], row["rel_type"]))
            if row["id"] not in nodes:
                nodes[row["id"]] = _Node(str(row["name"]), bool(row["is_target"]))
                if not row["is_target"]:
                    following.append(row["id"])
        frontier = following

    relevance: Dict[str, float] = defaultdict(float)
    matches: Dict[str, list] = defaultdict(list)
    for seed, score in seed_scores.items():
        if seed not in nodes:
            continue
        paths = _walk(seed, nodes, edges, max_hops)
        distances = {target: len(path) - 1 for target, path in paths.items()}
        for target, path in paths.items():
            distance = distances[target]
            sharing = sum(1 for d in distances.values() if d <= distance)
            weight = score * distance_decay**distance
            if penalize_shared:
                weight /= math.log2(1 + sharing)
            relevance[target] += weight
            match = TargetMatch(
                element_id=seed,
                label=nodes[seed].name,
                score=score,
                distance=distance,
                path=[
                    TargetPathStep(element_id=i, label=nodes[i].name, relationship_type=rel)
                    for i, rel in path
                ],
            )
            matches[target].append((weight, match))

    # The id breaks ties, so the same question always gives the same order.
    best = sorted(relevance, key=lambda t: (-relevance[t], t))[:max_targets]
    if not best:
        return []

    id_fn = db.id_function
    rows = db.query(
        f"""
        MATCH (n) WHERE toString({id_fn}(n)) IN $ids
        RETURN toString({id_fn}(n)) AS id, properties(n) AS properties
        """,
        params={"ids": best},
    )
    properties = {r["id"]: r["properties"] for r in rows}
    return [
        RetrievalTarget(
            node=RetrievalNode(**{**properties.get(target, {}), "element_id": target}),
            relevance=relevance[target],
            matches=[
                match
                for _, match in sorted(
                    matches[target], key=lambda m: (-m[0], m[1].element_id)
                )[:MAX_MATCHES_PER_TARGET]
            ],
        )
        for target in best
    ]
