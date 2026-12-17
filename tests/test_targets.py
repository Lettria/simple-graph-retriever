"""Closest nodes of a given type (RetrievalConfig.target_types)."""

from types import SimpleNamespace

import pytest

from simple_graph_retriever.models import RetrievalConfig
from simple_graph_retriever.retriever import GraphRetriever
from simple_graph_retriever.targets import MAX_MATCHES_PER_TARGET, find_targets

FILM = ["CommercialFilm"]


class FakeGraph:
    """Answers the target search's queries from a dict of nodes and a list of relationships."""

    id_function = "elementId"

    def __init__(self, nodes, rels):
        self.nodes = nodes  # id -> label (type)
        self.rels = rels  # (id, type, id)
        self.queries = []

    def _row(self, i, types):
        return {"id": i, "name": i, "is_target": self.nodes[i] in types}

    def query(self, query, params=None):
        self.queries.append(query)
        if "-[r]-" in query and "rel_type" in query:
            rows = []
            for a, t, b in self.rels:
                if "allowed_rel_types" in params and t not in params["allowed_rel_types"]:
                    continue
                if "denied_rel_types" in params and t in params["denied_rel_types"]:
                    continue
                for s, o in ((a, b), (b, a)):
                    if s in params["ids"]:
                        rows.append({"source": s, "rel_type": t, **self._row(o, params["types"])})
            return rows
        if "is_target" in query:
            return [self._row(i, params["types"]) for i in params["ids"] if i in self.nodes]
        if "properties(n)" in query:
            return [{"id": i, "properties": {"label": i}} for i in params["ids"]]
        if "collect(DISTINCT" in query:
            return [{"nodes": [{"element_id": i} for i in params["ids"]], "relationships": []}]
        return []


def graph():
    return FakeGraph(
        {
            "woman": "Person", "dance": "Event", "man": "Person", "nike": "Brand",
            "A": "CommercialFilm", "B": "CommercialFilm", "C": "CommercialFilm",
            "lonely": "Person",
        },
        [
            ("woman", "APPEARS_IN", "A"), ("woman", "DOES", "dance"),
            ("man", "APPEARS_IN", "B"), ("nike", "PAYS", "A"), ("nike", "PAYS", "B"),
            ("nike", "PAYS", "C"),
        ],
    )  # fmt: skip


def search(seeds, db=None, max_targets=10, max_hops=3, **kwargs):
    return find_targets(db or graph(), seeds, FILM, max_targets, max_hops, **kwargs)


def ids(targets):
    return [t.node.element_id for t in targets]


def test_the_film_of_the_dancing_woman_comes_first():
    targets = search({"woman": 0.8, "dance": 0.7, "man": 0.5})
    assert ids(targets) == ["A", "B"]
    woman, dance = targets[0].matches
    assert (woman.element_id, woman.distance) == ("woman", 1)
    assert (dance.element_id, dance.distance) == ("dance", 2)
    assert [(s.element_id, s.relationship_type) for s in dance.path] == [
        ("dance", None), ("woman", "DOES"), ("A", "APPEARS_IN"),
    ]  # fmt: skip
    assert targets[0].relevance == pytest.approx(0.8 * 0.5 + 0.7 * 0.25)


def test_a_walk_stops_at_the_first_target():
    # C is only reachable through A and the brand.
    assert ids(search({"woman": 0.8}, max_hops=5)) == ["A"]


def test_a_target_found_by_the_search_counts_at_distance_0():
    (target,) = search({"C": 0.6})
    assert target.relevance == pytest.approx(0.6)
    assert target.matches[0].distance == 0


def test_a_shared_node_weighs_less():
    # The brand is closer to the question than the man, but says nothing of which film.
    targets = search({"nike": 0.6, "man": 0.5})
    assert ids(targets)[0] == "B"
    assert targets[1].relevance == pytest.approx(0.6 * 0.5 / 2)  # 3 films: log2(4)


def test_no_target_several_targets_and_the_limit():
    assert search({}) == []
    assert search({"lonely": 0.9}) == []
    assert search({"dance": 0.9}, max_hops=1) == []
    assert len(search({"nike": 0.9})) == 3
    assert len(search({"nike": 0.9}, max_targets=1)) == 1


def test_relationship_filters_apply_to_the_walk():
    assert search({"woman": 0.8}, denied_rel_types=["APPEARS_IN"]) == []
    assert search({"nike": 0.8}, allowed_rel_types=["APPEARS_IN"]) == []


def test_matches_are_capped_but_all_count():
    people = [f"p{i}" for i in range(8)]
    db = FakeGraph(
        {"A": "CommercialFilm", **{p: "Person" for p in people}},
        [(p, "APPEARS_IN", "A") for p in people],
    )
    (target,) = search({p: 0.5 for p in people}, db)
    assert len(target.matches) == MAX_MATCHES_PER_TARGET
    assert target.relevance == pytest.approx(8 * 0.25)


class FakeQdrant:
    """The node search finds the woman; a search by node id scores the dance."""

    def __init__(self, by_id_score=0.7):
        self.by_id = []
        self.by_id_score = by_id_score

    def search(self, collection_name, query_vector, limit, query_filter=None, **kwargs):
        if query_filter and query_filter.must[0].key == "center_node_id":
            self.by_id.append((query_filter.must[0].match.any, kwargs["score_threshold"]))
            return [SimpleNamespace(payload={"center_node_id": "dance"}, score=self.by_id_score)]
        return [SimpleNamespace(payload={"center_node_id": "woman"}, score=0.8)]


def retriever(db, qdrant):
    r = GraphRetriever(
        db_adapter=db,
        qdrant_url="http://unused:6333",
        embed_fn=lambda texts: [[0.1, 0.2] for _ in texts],
        cypher_generator=SimpleNamespace(
            query=lambda *a, **k: SimpleNamespace(cypher=["..."], results=[[{"id": "dance"}]])
        ),
        llm_fn=lambda prompt: "",
    )
    r.qdrant_client = qdrant
    return r


def test_without_target_types_the_retrieval_is_unchanged():
    db, qdrant = graph(), FakeQdrant()
    r = retriever(db, qdrant)
    config = RetrievalConfig(use_communities=False)
    result = r.retrieve_graph("a dancing woman", config)
    assert result.targets == []
    assert len(db.queries) == 1  # the subgraph's, as before
    assert qdrant.by_id == []
    keys = [e.key for e in r.iter_retrieve_graph("a dancing woman", config)]
    assert keys == ["embed_query", "nodes", "nl2cypher", "subgraph", "done"]
    assert "Closest matches" not in result.to_markdown()


def test_with_target_types_the_same_subgraph_and_the_targets():
    config = RetrievalConfig(use_communities=False, target_types=FILM)
    qdrant = FakeQdrant()
    r = retriever(graph(), qdrant)
    plain = r.retrieve_graph("q", RetrievalConfig(use_communities=False))
    result = r.retrieve_graph("q", config)
    assert (result.nodes, result.relationships) == (plain.nodes, plain.relationships)
    # The seed of the generated Cypher gets its similarity.
    assert qdrant.by_id == [(["dance"], None)]
    assert ids(result.targets) == ["A"]
    assert result.targets[0].relevance == pytest.approx(0.8 * 0.5 + 0.7 * 0.25)
    assert "1. A\n   - woman -[APPEARS_IN]- A" in result.to_markdown()

    events = list(r.iter_retrieve_graph("q", config))
    assert [e.key for e in events][-3:] == ["targets", "subgraph", "done"]
    assert events[-1].result == result


def test_a_node_found_by_cypher_counts_below_the_threshold():
    config = RetrievalConfig(use_nodes=False, use_communities=False, target_types=FILM)
    r = retriever(graph(), FakeQdrant(by_id_score=0.1))
    result = r.retrieve_graph("who dances?", config)
    assert ids(result.targets) == ["A"]
    assert result.targets[0].relevance == pytest.approx(0.1 * 0.25)
    assert list(r.iter_retrieve_graph("who dances?", config))[-1].result == result


def test_the_lowest_score_of_a_seed():
    def targets(**config):
        r = retriever(graph(), FakeQdrant(by_id_score=0.1))
        config = RetrievalConfig(use_communities=False, target_types=FILM, **config)
        return r.retrieve_graph("q", config).targets

    # Every seed counts by default; the limit applies to the node search's seeds too.
    assert targets()[0].relevance == pytest.approx(0.8 * 0.5 + 0.1 * 0.25)
    assert targets(target_min_seed_score=0.2)[0].relevance == pytest.approx(0.8 * 0.5)
    assert targets(target_min_seed_score=0.9) == []


def test_the_distance_decay():
    (near,) = search({"woman": 0.8}, distance_decay=0.1)
    assert near.relevance == pytest.approx(0.8 * 0.1)
    (far,) = search({"dance": 0.8}, distance_decay=1)
    assert far.relevance == pytest.approx(0.8)
    for wrong in (0, 1.1):
        with pytest.raises(ValueError):
            RetrievalConfig(target_distance_decay=wrong)


def test_a_shared_seed_counts_in_full_without_the_penalty():
    shared = search({"nike": 0.8})
    full = search({"nike": 0.8}, penalize_shared=False)
    assert [t.relevance for t in shared] == pytest.approx([0.8 * 0.5 / 2] * 3)
    assert [t.relevance for t in full] == pytest.approx([0.8 * 0.5] * 3)


def test_the_ranking_settings_reach_the_search():
    config = RetrievalConfig(
        use_communities=False, target_types=FILM,
        target_distance_decay=1, target_penalize_shared=False)
    r = retriever(graph(), FakeQdrant())
    assert r.retrieve_graph("q", config).targets[0].relevance == pytest.approx(0.8 + 0.7)
