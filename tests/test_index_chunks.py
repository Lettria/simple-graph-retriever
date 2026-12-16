"""The chunk step of the indexer: one text per node, embedded straight into Qdrant."""

from simple_graph_retriever.indexer import GraphIndexer


class FakeDB:
    """Serves the chunk page query from a list of (node id, community, text)."""

    id_function = "elementId"

    def __init__(self, nodes):
        self.nodes = sorted(nodes)
        self.queries = []

    def query(self, query, params=None):
        params = params or {}
        self.queries.append(query)
        if "toString(elementId(n)) > $after" in query:
            page = [n for n in self.nodes if n[0] > params["after"]][: params["batch_size"]]
            return [{"center_node_id": i, "comm_id": c, "text": t} for i, c, t in page]
        raise AssertionError(f"unexpected query: {query[:60]}")


class FakeQdrant:
    def __init__(self):
        self.points = []

    def upsert(self, collection_name, points):
        assert collection_name == "chunks"
        self.points.extend(points)


def build(nodes, batch_size=2):
    embedded = []

    def embed_fn(texts):
        embedded.append(list(texts))
        return [[float(len(t))] for t in texts]

    db = FakeDB(nodes)
    indexer = GraphIndexer(db_adapter=db, qdrant_url="http://localhost:1", embed_fn=embed_fn)
    indexer.qdrant = FakeQdrant()
    indexer.vector_batch_size = batch_size
    return indexer, db, embedded


NODES = [
    ("4:a:1", 0, "Node: Drug, \nProps:\nlabel: Keytruda\n"),
    ("4:a:2", 0, "Node: Condition, \nProps:\nlabel: Melanoma\n"),
    ("4:a:3", 1, "Node: Company, \nProps:\nlabel: Merck\n"),
]


def test_every_node_gets_one_point_in_pages():
    indexer, _, embedded = build(NODES, batch_size=2)

    indexer.index_chunks()

    # Two pages of at most 2 nodes, in id order.
    assert embedded == [[NODES[0][2], NODES[1][2]], [NODES[2][2]]]
    payloads = [point.payload for point in indexer.qdrant.points]
    assert payloads == [
        {"text": t, "community_id": c, "center_node_id": i, "type": "chunk"} for i, c, t in NODES
    ]


def test_nothing_is_written_to_the_graph():
    indexer, db, _ = build(NODES)

    indexer.index_chunks()

    # Read-only: the chunks live in Qdrant only (no :GraphChunk nodes).
    assert all("CREATE" not in q and "SET" not in q for q in db.queries)


def test_an_empty_graph_indexes_nothing():
    indexer, _, embedded = build([])

    indexer.index_chunks()

    assert embedded == []
    assert indexer.qdrant.points == []


def test_list_properties_are_written_out():
    """toString() refuses a list: each value is written, whatever the property holds."""
    query = GraphIndexer._CHUNK_PAGE_QUERY
    assert "toString(properties(n)[k])" not in query
    assert "v IN [] + properties(n)[k]" in query
