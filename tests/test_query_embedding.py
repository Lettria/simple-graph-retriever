"""A retrieval embeds the question once: NL2Cypher reuses the retrieval's vector."""

from types import SimpleNamespace

import pytest

from simple_graph_retriever.models import RetrievalConfig
from simple_graph_retriever.nl2cypher import CypherGenerator
from simple_graph_retriever.retriever import GraphRetriever


class FakeDB:
    id_function = "elementId"

    def query(self, query, params=None):
        return []


class FakeQdrant:
    """Records the vector of each search; the schema collection has one entry."""

    def __init__(self):
        self.searches = []

    def search(self, collection_name, query_vector, limit, **kwargs):
        self.searches.append((collection_name, list(query_vector)))
        if collection_name == "schema":
            return [SimpleNamespace(payload={"text": "(:Person {name: STRING})"})]
        return []


def build():
    embedded = []

    def embed_fn(texts):
        embedded.append(list(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]

    qdrant = FakeQdrant()
    db = FakeDB()
    generator = CypherGenerator(db_adapter=db, qdrant_url="http://unused:6333", embed_fn=embed_fn)
    generator.qdrant_client = qdrant
    retriever = GraphRetriever(
        db_adapter=db,
        qdrant_url="http://unused:6333",
        embed_fn=embed_fn,
        cypher_generator=generator,
        llm_fn=lambda prompt: "MATCH (n:Person) RETURN toString(elementId(n)) AS id",
    )
    retriever.qdrant_client = qdrant
    return retriever, generator, qdrant, embedded


@pytest.mark.parametrize("streaming", [False, True])
def test_a_retrieval_embeds_the_question_once(streaming):
    retriever, _, qdrant, embedded = build()

    if streaming:
        list(retriever.iter_retrieve_graph("Who is Alice?", RetrievalConfig()))
    else:
        retriever.retrieve_graph("Who is Alice?", RetrievalConfig())

    assert embedded == [["Who is Alice?"]]
    # The schema search ran, with the retrieval's vector.
    assert ("schema", [0.1, 0.2, 0.3]) in qdrant.searches


def test_nl2cypher_alone_embeds_the_question():
    _, generator, qdrant, embedded = build()

    generator.query("Who is Alice?", lambda prompt: "NONE")

    assert embedded == [["Who is Alice?"]]
    assert qdrant.searches == [("schema", [0.1, 0.2, 0.3])]
