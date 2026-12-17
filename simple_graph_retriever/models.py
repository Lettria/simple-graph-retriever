import warnings
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


class CypherGenerationConfig(BaseModel):
    top_k_schema: int = 10
    max_queries: int = 3
    result_limit: int = 50


class NLQueryResult(BaseModel):
    cypher: List[str]
    results: List[List[Dict[str, Any]]]  # results[i] came from cypher[i]


# RetrievalConfig's names before 1.0.0rc36 -> today's. A "chunk" is one node of
# the graph as a search text, so the parameters are named after nodes.
DEPRECATED_CONFIG_NAMES = {
    "use_chunks": "use_nodes",
    "max_chunks": "max_seed_nodes",
    "chunk_score_threshold": "node_score_threshold",
    "chunk_score_drop_off_pct": "node_score_drop_off_pct",
}


class RetrievalConfig(BaseModel):
    use_communities: bool = True
    use_nodes: bool = True
    max_communities: int = 3
    max_seed_nodes: int = 10
    max_hops: int = 1
    community_score_threshold: float = 0.4
    node_score_threshold: float = 0.4
    community_score_drop_off_pct: float = 0.07
    node_score_drop_off_pct: float = 0.2
    community_expansion_limit: int = 25
    allowed_rel_types: Optional[List[str]] = None
    denied_rel_types: Optional[List[str]] = None
    include_scores: bool = False
    use_nl2cypher: bool = True
    nl2cypher_mode: Literal["seed_nodes", "freeform"] = "seed_nodes"
    nl2cypher_config: Optional[CypherGenerationConfig] = None
    # Also return the nodes of these types (labels) closest to what the search
    # found, ranked, in `RetrievalResult.targets`. None: no such search.
    target_types: Optional[List[str]] = None
    max_targets: int = Field(default=10, ge=1)
    target_max_hops: int = Field(default=3, ge=0)
    # Their ranking (see targets.py): the lowest similarity a seed must have to count,
    # what each relationship of distance multiplies its score by, and whether a seed
    # shared by many targets counts less.
    target_min_seed_score: float = Field(default=0.0, ge=0, le=1)
    target_distance_decay: float = Field(default=0.5, gt=0, le=1)
    target_penalize_shared: bool = True

    @model_validator(mode="before")
    @classmethod
    def _accept_deprecated_names(cls, values: Any) -> Any:
        """Unknown fields are ignored, so an old name would silently do nothing."""
        if not isinstance(values, dict):
            return values
        old_names = [name for name in DEPRECATED_CONFIG_NAMES if name in values]
        if not old_names:
            return values
        values = dict(values)
        for old in old_names:
            new = DEPRECATED_CONFIG_NAMES[old]
            warnings.warn(
                f"RetrievalConfig.{old} is deprecated, use {new}.",
                DeprecationWarning,
                stacklevel=2,
            )
            value = values.pop(old)
            values.setdefault(new, value)
        return values


class RetrievalNode(BaseModel):
    element_id: str
    community_id: Optional[int] = None
    label: Optional[str] = None
    uuid: Optional[str] = None
    # node_score: Optional[float] = None
    # community_score: Optional[float] = None

    model_config = ConfigDict(extra="allow")

    def __iter__(self):
        return iter(self.model_dump().items())


class RetrievalRelationship(BaseModel):
    element_id: str
    start_node_element_id: str
    end_node_element_id: str
    type: str

    model_config = ConfigDict(extra="allow")

    def __iter__(self):
        return iter(self.model_dump().items())


class TargetPathStep(BaseModel):
    element_id: str
    label: str
    # The relationship that leads to this node; None on the first one.
    relationship_type: Optional[str] = None


class TargetMatch(BaseModel):
    """A node the search found, and the way from it to the target."""

    element_id: str
    label: str
    score: float  # its embedding similarity to the question
    distance: int  # relationships to the target; 0: it is the target
    path: List[TargetPathStep]  # from the node found to the target, both included


class RetrievalTarget(BaseModel):
    node: RetrievalNode
    # Orders the targets of one search; not a probability, nor comparable between searches.
    relevance: float
    matches: List[TargetMatch]  # why it was found, the most telling first


class RetrievalResult(BaseModel):
    nodes: List[RetrievalNode]
    relationships: List[RetrievalRelationship]
    generated_cypher: List[str] = []
    cypher_results: List[List[Dict[str, Any]]] = []  # cypher_results[i] came from generated_cypher[i]
    targets: List[RetrievalTarget] = []  # best first; only with RetrievalConfig.target_types

    def __iter__(self):
        return iter(self.model_dump().items())

    def json(self, **kwargs) -> str:
        """
        Serialize the retrieval result to a JSON string.
        """
        return super().model_dump_json(**kwargs)

    def to_markdown(self) -> str:
        """
        Textualize the retrieval result in Markdown format.
        Only prints properties and relationships if they exist.
        """
        lines = []
        if self.targets:
            lines.append("# Closest matches\n")
            for rank, target in enumerate(self.targets, 1):
                lines.append(f"{rank}. {target.node.label or target.node.element_id}")
                for match in target.matches:
                    steps = [match.path[0].label or match.path[0].element_id]
                    for step in match.path[1:]:
                        steps.append(f"-[{step.relationship_type}]- {step.label or step.element_id}")
                    lines.append(f"   - {' '.join(steps)}")
            lines.append("")
        lines.append("# Nodes\n")

        # Map node element_id to label for relationships
        node_label_map = {
            node.element_id: node.label or node.element_id for node in self.nodes
        }

        for node in self.nodes:
            data = node.model_dump()
            label = data.get("label") or node.element_id

            # Node header
            lines.append(f"## {label}\n")

            # Extra properties
            core_fields = {
                "element_id",
                "label",
                "uuid",
                "node_score",
                "community_score",
                "community_id",
            }
            extra_properties = {k: v for k, v in data.items() if k not in core_fields}
            if extra_properties:
                lines.append("**Properties:**")
                for k, v in extra_properties.items():
                    lines.append(f"- {k}: {v}")
                lines.append("")  # empty line for spacing

            # Relationships
            outgoing_rels = [
                rel
                for rel in self.relationships
                if rel.start_node_element_id == node.element_id
            ]
            if outgoing_rels:
                lines.append("**Relationships:**")
                for rel in outgoing_rels:
                    target_label = node_label_map.get(
                        rel.end_node_element_id, rel.end_node_element_id
                    )
                    lines.append(f"- {rel.type} => {target_label}")
                lines.append("")  # empty line for spacing

        return "\n".join(lines)


class RetrievalStepSubEvent(BaseModel):
    title: str
    output: str


class RetrievalStepEvent(BaseModel):
    key: str
    title: str
    output: Optional[str] = None
    sub_events: List[RetrievalStepSubEvent] = []
    data: Optional[Any] = None
    result: Optional[RetrievalResult] = None
