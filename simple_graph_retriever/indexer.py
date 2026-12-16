import json
import time
import uuid
from typing import Callable, List, Optional
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct, Distance, VectorParams
import igraph as ig
import leidenalg as la
from .community_summary import (
    DEFAULT_LIMITS,
    SummarizeFn,
    SummaryLimits,
    fit_budget,
    node_line,
    summarize_communities,
)
from .config import logger
from .db_adapter import GraphAdapter

# Fixed so that the same graph always gives the same communities: their
# summaries (and embeddings) can then be reused when nothing changed.
COMMUNITY_SEED = 42


class GraphIndexer:
    def __init__(
        self,
        db_adapter: GraphAdapter,  # Changed from uri/auth to adapter
        qdrant_url,
        embed_fn: Callable[[List[str]], List[List[float]]],
        qdrant_api_key: Optional[str] = None,
        vector_size=384,
        chunks_collection: str = "chunks",
        communities_collection: str = "communities",
        schema_collection: str = "schema",
        summarize_fn: Optional[SummarizeFn] = None,
        summary_limits: SummaryLimits = DEFAULT_LIMITS,
    ):
        self.db = db_adapter
        # Writes a summary of each community from all its nodes (an LLM call
        # per prompt). Without it, or when a call fails, a community's summary
        # is the list of its key elements.
        self.summarize_fn = summarize_fn
        self.summary_limits = summary_limits
        self.qdrant = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        self.embed_fn = embed_fn
        self.vector_batch_size = 100
        self.vector_size = vector_size
        self.chunks_collection = chunks_collection
        self.communities_collection = communities_collection
        self.schema_collection = schema_collection
        self._ensure_qdrant_collections_exist()

    def close_qdrant(self):
        self.qdrant.close()

    # _ensure_qdrant_collections_exist remains the same...
    def _ensure_qdrant_collections_exist(self):
        # ... (same as your original code) ...
        pass

    def _clear_graph_chunks(self):
        logger.info("   Wiping all graph chunk data...")
        self.qdrant.recreate_collection(
            collection_name=self.chunks_collection,
            vectors_config=VectorParams(
                size=self.vector_size, distance=Distance.COSINE
            ),
        )
        logger.info("   Wiping graph chunk data from DB...")
        self.db.query("MATCH (c:GraphChunk) DETACH DELETE c")

    def _clear_communities(self):
        logger.info("   Wiping all community data...")
        self.qdrant.recreate_collection(
            collection_name=self.communities_collection,
            vectors_config=VectorParams(
                size=self.vector_size, distance=Distance.COSINE
            ),
        )
        logger.info("   Wiping community data from DB...")
        self.db.query("MATCH (c:Community) DETACH DELETE c")
        self.db.query(
            "MATCH (n) WHERE n.community_id IS NOT NULL REMOVE n.community_id, n:_CommunityMember"
        )

    def _clear_schema(self):
        logger.info("   Wiping schema discovery data...")
        self.qdrant.recreate_collection(
            collection_name=self.schema_collection,
            vectors_config=VectorParams(
                size=self.vector_size, distance=Distance.COSINE
            ),
        )

    def discover_schema(self):
        logger.info("0️⃣  Discovering Graph Schema...")
        self._clear_schema()

        label_query = """
        MATCH (n)
        WHERE NOT n:GraphChunk AND NOT n:Community
        WITH labels(n)[0] AS label, n
        WITH label, collect(n) AS nodes
        RETURN label, size(nodes) AS node_count,
               [k IN keys(nodes[0]) WHERE k <> 'uuid' AND k <> 'community_id'] AS property_keys,
               [x IN nodes[0..3] | properties(x)] AS samples
        """
        rel_query = """
        MATCH (a)-[r]->(b)
        WHERE NOT a:GraphChunk AND NOT a:Community AND NOT b:GraphChunk AND NOT b:Community
        WITH labels(a)[0] AS from_label, type(r) AS rel_type, labels(b)[0] AS to_label, r
        WITH from_label, rel_type, to_label, collect(r) AS rels
        RETURN from_label, rel_type, to_label, size(rels) AS rel_count,
               [k IN keys(rels[0])] AS property_keys
        """

        labels_data = self.db.query(label_query)
        rels_data = self.db.query(rel_query)
        logger.info(
            f"   Discovered {len(labels_data)} node labels and {len(rels_data)} relationship patterns."
        )

        texts = []
        payloads = []

        for row in labels_data:
            property_keys = row.get("property_keys") or []
            samples = row.get("samples") or []
            prop_lines = []
            for key in property_keys:
                example = next(
                    (s[key] for s in samples if key in s and s[key] is not None), None
                )
                if example is not None:
                    prop_lines.append(f"{key} (e.g. {json.dumps(example)})")
                else:
                    prop_lines.append(key)

            text = (
                f"NodeLabel: {row['label']}\n"
                f"Count: {row['node_count']}\n"
                f"Properties: {', '.join(prop_lines) if prop_lines else 'none'}"
            )
            texts.append(text)
            payloads.append(
                {
                    "type": "node_label",
                    "label": row["label"],
                    "node_count": row["node_count"],
                    "property_keys": property_keys,
                    "text": text,
                }
            )

        for row in rels_data:
            property_keys = row.get("property_keys") or []
            text = (
                f"Relationship: ({row['from_label']})-[:{row['rel_type']}]->({row['to_label']})\n"
                f"Count: {row['rel_count']}\n"
                f"Properties: {', '.join(property_keys) if property_keys else 'none'}"
            )
            texts.append(text)
            payloads.append(
                {
                    "type": "relationship",
                    "rel_type": row["rel_type"],
                    "from_label": row["from_label"],
                    "to_label": row["to_label"],
                    "rel_count": row["rel_count"],
                    "property_keys": property_keys,
                    "text": text,
                }
            )

        if not texts:
            logger.warning("   No schema elements discovered; skipping indexing.")
            return

        vectors = self.embed_batch(texts)
        points = []
        for vector, payload in zip(vectors, payloads):
            if not vector:
                continue
            points.append(
                PointStruct(id=str(uuid.uuid4()), vector=vector, payload=payload)
            )

        if points:
            self.qdrant.upsert(collection_name=self.schema_collection, points=points)
        logger.info(f"✅ Indexed {len(points)} schema elements.")

    def run_community_detection(self):
        logger.info("1️⃣  Refreshing Community Structure...")
        self._clear_communities()

        # Dynamic ID function (elementId or ID)
        id_fn = self.db.id_function

        logger.info("   Fetching graph data...")
        # Note: toString() handles FalkorDB integers vs Neo4j strings
        logger.info(f"Using ID function: {id_fn}(n)")
        # A fixed order (the data's uuid, then the id), so that the same graph
        # gives the same partition: see COMMUNITY_SEED.
        nodes_data = self.db.query(
            f"MATCH (n) WHERE NOT n:GraphChunk AND NOT n:Community "
            f"RETURN {id_fn}(n) as id, coalesce(n.uuid, '') as uuid "
            f"ORDER BY uuid, id"
        )
        logger.info(f"Nodes fetched: {len(nodes_data)}")
        rels_data = self.db.query(
            f"MATCH (a)-[r]->(b) WHERE NOT a:GraphChunk AND NOT a:Community AND NOT b:GraphChunk AND NOT b:Community "
            f"RETURN {id_fn}(r) as id, {id_fn}(a) as source, {id_fn}(b) as target"
        )
        if nodes_data:
            logger.info(f"DEBUG: First node keys: {nodes_data[0].keys()}")
        else:
            logger.warning("DEBUG: nodes_data is empty!")
        node_id_to_idx = {str(node["id"]): i for i, node in enumerate(nodes_data)}
        g = ig.Graph(directed=True)
        g.add_vertices(len(nodes_data))
        g.vs["graph_id"] = [node["id"] for node in nodes_data]

        edges = []
        for rel in rels_data:
            source_id = str(rel.get("source"))
            target_id = str(rel.get("target"))

            source_idx = node_id_to_idx.get(source_id)
            target_idx = node_id_to_idx.get(target_id)
            if source_idx is not None and target_idx is not None:
                edges.append((source_idx, target_idx))
            else:
                logger.warning(
                    f"Skipping edge with missing node: {source_id} -> {target_id}"
                )
        edges.sort()
        g.add_edges(edges)
        logger.info(f"   Running Leiden algorithm on {g.vcount()} nodes...")
        partition = la.find_partition(
            g, la.ModularityVertexPartition, seed=COMMUNITY_SEED
        )
        logger.info(f"✅ Detected {len(partition)} communities.")

        logger.info("   Writing community IDs to DB...")
        batch_size = 1000
        id_check = "ID(n)" if self.db.id_function == "ID" else "elementId(n)"
        updates = [
            {"id": g.vs[i]["graph_id"], "community_id": community_id}
            for i, community_id in enumerate(partition.membership)
        ]

        for i in range(0, len(updates), batch_size):
            batch = updates[i:i + batch_size]
            self.db.query(
                f"""
                UNWIND $updates AS u
                MATCH (n) WHERE {id_check} = u.id
                SET n.community_id = u.community_id, n:_CommunityMember
                """,
                params={"updates": batch},
            )
            logger.info(f"   Updates: {min(i + batch_size, len(updates))}/{len(updates)}")

        # community_id has no common label to scope a schema index to on its own,
        # so every node that gets a community_id is also tagged :_CommunityMember
        # above, and the index is scoped to that label. Without this,
        # retrieve_nodes_from_communities()'s `MATCH (n) WHERE n.community_id IN $cids`
        # has to full-scan every node in the graph.
        try:
            # FalkorDB's Cypher dialect doesn't support "IF NOT EXISTS" on
            # CREATE INDEX (it errors on parsing); Neo4j requires it to stay
            # idempotent across re-indexing runs. FalkorDB itself no-ops
            # (rather than erroring) when the index already exists, so the
            # plain form is safe to re-run there.
            if self.db.id_function == "ID":
                self.db.query(
                    "CREATE INDEX FOR (n:_CommunityMember) ON (n.community_id)"
                )
            else:
                self.db.query(
                    "CREATE INDEX IF NOT EXISTS FOR (n:_CommunityMember) ON (n.community_id)"
                )
            logger.info("✅ Ensured index on :_CommunityMember(community_id).")
        except Exception as e:
            logger.warning(
                f"Could not create index on :_CommunityMember(community_id): {e}"
            )

        # Materialize Community Nodes
        self.db.query(
            """
            MATCH (n) WHERE n.community_id IS NOT NULL
            WITH n.community_id AS cid, count(n) as size
            MERGE (c:Community {id: cid})
            SET c.size = size
        """
        )
        logger.info("✅ Materialized :Community nodes.")

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        logger.info(f"   Embedding {len(texts)} texts...")
        start = time.perf_counter()
        vectors = self.embed_fn(texts)
        logger.info(f"   Embedded {len(texts)} texts in {(time.perf_counter() - start) * 1000:.1f}ms.")
        return vectors

    def create_chunks(self):
        """
        Prepares the chunk index: an empty `chunks` collection. The chunks
        themselves (one text per node) are built and embedded by
        `index_chunks`, straight into Qdrant: they are not stored in the graph
        (older versions wrote `:GraphChunk` nodes, deleted here if present).
        """
        logger.info("2️⃣  Preparing the chunk index...")
        self._clear_graph_chunks()

    # One page of nodes (after `$after`, in id order) with the text of their
    # chunk: labels, properties and up to 10 neighbours, in a fixed order, so
    # the same node and neighbourhood always give the same text (and the same
    # embedding, reusable from one indexing to the next). Standard Cypher (no
    # APOC), for Neo4j and FalkorDB.
    _CHUNK_PAGE_QUERY = """
        MATCH (n)
        WHERE NOT n:GraphChunk AND NOT n:Community AND toString({id_fn}(n)) > $after
        WITH n ORDER BY toString({id_fn}(n)) LIMIT $batch_size

        // 1. Textualize Properties (Standard Cypher). `[] + value`: a list of
        // values is written "a, b" (toString() refuses lists), a single one as is.
        WITH n,
             reduce(s = "", l IN labels(n) | s + l + ", ") as lbls,
             reduce(s = "", k IN [k IN keys(properties(n)) WHERE k <> 'uuid' AND k <> 'community_id'] |
                s + k + ": " + reduce(t = "", v IN [] + properties(n)[k] |
                    t + CASE WHEN t = "" THEN "" ELSE ", " END + toString(v)) + "\n") as props_text

        // 2. Gather Context
        CALL {{
            WITH n
            MATCH (n)-[r]-(m)
            WHERE NOT m:GraphChunk AND NOT m:Community
            WITH type(r) as rel_type, labels(m) as n_labels, m
            ORDER BY rel_type, head(labels(m)), coalesce(m.label, m.name, ""), coalesce(m.uuid, "")
            LIMIT 10
            RETURN collect(
                rel_type + " -> " + head(labels(m)) + ":" +
                coalesce(m.label, m.name, "Node")
            ) as context_list
        }}

        // 3. Format
        WITH n, lbls, props_text,
             reduce(s = "", c IN context_list | s + c + "\n") as context_text

        RETURN toString({id_fn}(n)) as center_node_id,
               n.community_id as comm_id,
               "Node: " + lbls + "\nProps:\n" + props_text + "\nContext:\n" + context_text as text
        ORDER BY center_node_id
    """

    def index_chunks(self):
        """
        Embeds one chunk per node into the `chunks` collection, a page of
        nodes at a time. A point's payload names its node (`center_node_id`)
        and community: that is what retrieval reads, nothing in the graph.
        """
        logger.info("3️⃣  Indexing Chunks...")
        query = self._CHUNK_PAGE_QUERY.format(id_fn=self.db.id_function)
        after = ""
        total = 0
        while True:
            records = self.db.query(
                query, params={"after": after, "batch_size": self.vector_batch_size}
            )
            if not records:
                break
            after = records[-1]["center_node_id"]

            vectors = self.embed_batch([r["text"] for r in records])
            points = [
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vectors[i],
                    payload={
                        "text": rec["text"],
                        "community_id": rec["comm_id"],
                        "center_node_id": rec["center_node_id"],
                        "type": "chunk",
                    },
                )
                for i, rec in enumerate(records)
                if vectors[i]
            ]
            if points:
                self.qdrant.upsert(
                    collection_name=self.chunks_collection, points=points
                )
            total += len(points)
            logger.info(f"   Indexed {len(points)} chunks.")
        logger.info(f"✅ Total chunks indexed: {total}")

    # The communities not indexed yet, smallest first (so that, under the run's
    # character budget, the largest communities are the ones cut down), with
    # their key elements: the five best-connected nodes, which are a
    # community's summary when no LLM wrote one.
    _COMMUNITIES_QUERY = """
        MATCH (c:Community)
        WHERE c.indexed IS NULL
        WITH c ORDER BY c.size, c.id LIMIT $batch_size

        CALL {
            WITH c
            MATCH (n) WHERE n.community_id = c.id AND NOT n:GraphChunk

            OPTIONAL MATCH (n)-[r]-()
            WITH n, count(r) as degree
            ORDER BY degree DESC, coalesce(n.uuid, "") LIMIT 5

            WITH n, head(labels(n)) + ":" + coalesce(n.label, n.name, "Item") as summary
            RETURN collect(summary) as summaries
        }

        WITH c, "Key Elements:\n" +
             reduce(s="", x IN summaries | s + x + "\n") as elements
        RETURN c.id as id, elements
    """

    # Every node of a community with all its data: its properties and all its
    # relationships, outgoing and incoming (each written on both of its ends,
    # with its direction), best-connected first, in a fixed order.
    _COMMUNITY_NODES_QUERY = """
        MATCH (n) WHERE n.community_id = $cid AND NOT n:GraphChunk AND NOT n:Community
        CALL {
            WITH n
            MATCH (n)-[r]->(m) WHERE NOT m:GraphChunk AND NOT m:Community
            WITH r, m ORDER BY type(r), coalesce(m.label, m.name, ""), coalesce(m.uuid, "")
            RETURN collect({type: type(r), dir: "out", target: coalesce(m.label, m.name, "Item"),
                            label: head([l IN labels(m) WHERE NOT l STARTS WITH '_']) }) AS outs
        }
        CALL {
            WITH n
            MATCH (n)<-[r]-(m) WHERE NOT m:GraphChunk AND NOT m:Community
            WITH r, m ORDER BY type(r), coalesce(m.label, m.name, ""), coalesce(m.uuid, "")
            RETURN collect({type: type(r), dir: "in", target: coalesce(m.label, m.name, "Item"),
                            label: head([l IN labels(m) WHERE NOT l STARTS WITH '_']) }) AS ins
        }
        RETURN labels(n) AS labels, coalesce(n.label, n.name, "") AS name,
               properties(n) AS props, outs + ins AS rels, coalesce(n.uuid, "") AS uuid
        ORDER BY size(rels) DESC, uuid
    """

    def _community_lines(self, community_id) -> List[str]:
        rows = self.db.query(
            self._COMMUNITY_NODES_QUERY, params={"cid": community_id}
        )
        return [
            node_line(
                row["labels"],
                row["name"],
                row["props"] or {},
                [rel for rel in (row["rels"] or []) if rel],
                self.summary_limits,
            )
            for row in rows
        ]

    def _summarize_batch(self, records, chars_used: int) -> tuple:
        """LLM summaries of a batch of communities; returns them and the
        characters of node lines read, counted against the run's budget."""
        limits = self.summary_limits
        prepared = []
        for rec in records:
            lines = self._community_lines(rec["id"])
            lines, cut = fit_budget(
                lines, limits.max_chars_per_run - chars_used, limits
            )
            if cut:
                logger.warning(
                    f"   Community {rec['id']}: only its {len(lines)} best-connected "
                    f"nodes are summarized (the run's budget is used up)."
                )
            chars_used += sum(len(line) + 1 for line in lines)
            prepared.append((rec["id"], lines))
        return summarize_communities(prepared, self.summarize_fn, limits), chars_used

    def index_communities(self):
        logger.info("4️⃣  Indexing Communities...")

        mark_done = (
            "MATCH (c:Community {id: $id}) "
            "SET c.indexed = true, c.summary = $summary, c.summarized = $summarized"
        )
        chars_used = 0

        while True:
            records = self.db.query(
                self._COMMUNITIES_QUERY,
                params={"batch_size": self.vector_batch_size},
            )
            if not records:
                break

            summaries = {}
            if self.summarize_fn:
                summaries, chars_used = self._summarize_batch(records, chars_used)

            # A community always has a summary to embed: the LLM's, or its key
            # elements when there is no LLM or its call failed.
            summarized = {rec["id"]: bool(summaries.get(rec["id"])) for rec in records}
            texts = [
                summaries.get(rec["id"]) or rec["elements"] for rec in records
            ]
            vectors = self.embed_batch(texts)
            points = []

            for i, rec in enumerate(records):
                if not vectors[i]:
                    continue

                points.append(
                    PointStruct(
                        id=rec["id"],
                        vector=vectors[i],
                        payload={
                            "summary": texts[i],
                            "community_id": rec["id"],
                            "type": "community",
                        },
                    )
                )

            if points:
                self.qdrant.upsert(
                    collection_name=self.communities_collection, points=points
                )

            # Every community is marked, even one with no vector: otherwise
            # the query above would return it again, forever.
            for i, rec in enumerate(records):
                self.db.query(
                    mark_done,
                    params={
                        "id": rec["id"],
                        "summary": texts[i],
                        "summarized": summarized[rec["id"]],
                    },
                )

            logger.info(
                f"   Indexed {len(points)} communities "
                f"({sum(summarized.values())} summarized by the LLM)."
            )
