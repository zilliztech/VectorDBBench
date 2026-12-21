import logging
import re
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import numpy as np
import redis

from vectordb_bench.backend.filter import Filter, FilterOp

from ..api import VectorDB
from .config import DragonflyHNSWConfig

log = logging.getLogger(__name__)

# TAG values accept only letters, digits and `_` unescaped; escape everything else.
_TAG_ESCAPE = re.compile(r"([^A-Za-z0-9_])")


def escape_tag_value(value: str) -> str:
    return _TAG_ESCAPE.sub(r"\\\1", value)


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _as_pairs(flat: Any) -> dict[str, Any]:
    """Turn a flat RESP2 key/value list into a dict with lowercase keys."""
    items = iter(flat)
    return {_text(key).lower(): value for key, value in zip(items, items, strict=False)}


def _index_attributes(info: Any) -> dict[str, dict[str, str]]:
    """Map each indexed attribute name to its FT.INFO properties (lowercase keys, string values)."""
    attributes = _as_pairs(info).get("attributes") or []
    result: dict[str, dict[str, str]] = {}
    for attribute in attributes:
        props = {key: _text(value) for key, value in _as_pairs(attribute).items()}
        name = props.get("attribute") or props.get("identifier")
        if name:
            result[name] = props
    return result


def _is_missing_index_error(error: Exception) -> bool:
    # Dragonfly replies "<name>: no such index"; Redis-family servers say "Unknown Index name".
    message = str(error).lower()
    return "no such index" in message or "unknown index" in message


_DROP_CHUNK_SIZE = 10_000
_INSERT_CHUNK_SIZE = 1_000


class Dragonfly(VectorDB):
    """Dragonfly vector search through the FT.* commands, using redis-py as the wire client."""

    supported_filter_types: list[FilterOp] = [
        FilterOp.NonFilter,
        FilterOp.NumGE,
        FilterOp.StrEqual,
    ]

    def __init__(
        self,
        dim: int,
        db_config: dict,
        db_case_config: DragonflyHNSWConfig,
        collection_name: str = "vdbbench_dragonfly",
        drop_old: bool = False,
        with_scalar_labels: bool = False,
        **kwargs,
    ):
        self.name = "Dragonfly"
        self.db_config = db_config
        self.case_config = db_case_config
        self.collection_name = db_config.get("collection_name") or collection_name
        self.key_prefix = f"{self.collection_name}:"
        self.with_scalar_labels = with_scalar_labels
        self.filter_query = "*"
        self.conn: redis.Redis | None = None

        conn = self._create_client()
        try:
            if drop_old:
                self._drop_index(conn)
                self._make_index(dim, conn)
            else:
                self._validate_index(dim, conn)
        finally:
            conn.close()

    def _create_client(self) -> redis.Redis:
        # RESP2 keeps the FT.SEARCH reply a flat list, which is what _parse_document_ids expects.
        return redis.Redis(
            host=self.db_config["host"],
            port=self.db_config["port"],
            password=self.db_config["password"],
            ssl=self.db_config["ssl"],
            socket_timeout=self.db_config["request_timeout_s"],
            db=0,
            protocol=2,
        )

    def _index_exists(self, conn: redis.Redis) -> bool:
        return self._index_info(conn) is not None

    def _index_info(self, conn: redis.Redis) -> Any | None:
        """Return the FT.INFO reply, or None only when the server confirms the index is missing.

        Any other error (for example a denied lookup) is re-raised so callers never mistake
        "could not look it up" for "does not exist".
        """
        try:
            return conn.execute_command("FT.INFO", self.collection_name)
        except redis.exceptions.ResponseError as e:
            if _is_missing_index_error(e):
                return None
            raise

    def _drop_index(self, conn: redis.Redis) -> None:
        if self._index_exists(conn):
            conn.execute_command("FT.DROPINDEX", self.collection_name)
            log.info("Dragonfly dropped old index: %s", self.collection_name)
        else:
            log.info("Dragonfly index did not exist: %s", self.collection_name)
        self._delete_prefixed_documents(conn)

    def _delete_prefixed_documents(self, conn: redis.Redis) -> None:
        deleted = 0
        pending: list[bytes] = []
        for key in conn.scan_iter(match=f"{self.key_prefix}*", count=_DROP_CHUNK_SIZE):
            pending.append(key)
            if len(pending) == _DROP_CHUNK_SIZE:
                conn.unlink(*pending)
                deleted += len(pending)
                pending = []
        if pending:
            conn.unlink(*pending)
            deleted += len(pending)
        if deleted:
            log.info("Dragonfly deleted %s documents with prefix %s", deleted, self.key_prefix)

    def _validate_index(self, vector_dimensions: int, conn: redis.Redis) -> None:
        """Search-only runs reuse an existing index, so fail early unless it matches the config."""
        info = self._index_info(conn)
        if info is None:
            msg = (
                f"Dragonfly index {self.collection_name!r} does not exist, so there is nothing to search. "
                "Run the drop-old and load stages first."
            )
            raise ValueError(msg)

        index_param = self.case_config.index_param()
        expected = {
            "algorithm": "HNSW",
            "dim": str(vector_dimensions),
            "distance_metric": index_param["metric_type"],
            "m": str(index_param["params"]["M"]),
            "ef_construction": str(index_param["params"]["efConstruction"]),
        }
        attributes = _index_attributes(info)
        vector = attributes.get("vector")
        if vector is None or vector.get("type") != "VECTOR":
            msg = f"Dragonfly index {self.collection_name!r} has no 'vector' VECTOR field"
            raise ValueError(msg)

        mismatches = []
        for key, want in expected.items():
            have = vector.get(key)
            if have is None or have.upper() != want.upper():
                mismatches.append(f"{key}: index has {have}, config wants {want}")
        if self.with_scalar_labels:
            label = attributes.get("label")
            if label is None or label.get("type") != "TAG":
                mismatches.append("label: index has no TAG field, but scalar labels are enabled")
        if mismatches:
            msg = (
                f"Dragonfly index {self.collection_name!r} does not match the run config "
                f"({'; '.join(mismatches)}). Re-run with drop-old and load, or use matching settings."
            )
            raise ValueError(msg)

    def _make_index(self, vector_dimensions: int, conn: redis.Redis) -> None:
        index_param = self.case_config.index_param()
        schema = [
            "metadata",
            "NUMERIC",
        ]
        if self.with_scalar_labels:
            schema += ["label", "TAG"]
        schema += [
            "vector",
            "VECTOR",
            "HNSW",
            "10",
            "TYPE",
            "FLOAT32",
            "DIM",
            str(vector_dimensions),
            "DISTANCE_METRIC",
            index_param["metric_type"],
            "M",
            str(index_param["params"]["M"]),
            "EF_CONSTRUCTION",
            str(index_param["params"]["efConstruction"]),
        ]
        conn.execute_command(
            "FT.CREATE",
            self.collection_name,
            "ON",
            "HASH",
            "PREFIX",
            "1",
            self.key_prefix,
            "SCHEMA",
            *schema,
        )

    @contextmanager
    def init(self) -> Generator[None, None, None]:
        conn = self._create_client()
        self.conn = conn
        try:
            yield
        finally:
            self.conn = None
            conn.close()

    def optimize(self, data_size: int | None = None) -> None:
        """Dragonfly indexes documents as they are written, so there is no separate build step."""
        return

    def insert_embeddings(
        self,
        embeddings: list[list[float]],
        metadata: list[int],
        labels_data: list[str] | None = None,
        **kwargs: Any,
    ) -> tuple[int, Exception | None]:
        assert self.conn is not None, "Please call self.init() before insert_embeddings"
        if len(embeddings) != len(metadata):
            msg = "Embeddings and metadata must have the same length"
            raise ValueError(msg)
        if self.with_scalar_labels and (labels_data is None or len(labels_data) != len(embeddings)):
            msg = "Scalar labels must be provided for every embedding"
            raise ValueError(msg)
        if not embeddings:
            return 0, None

        try:
            pipe = self.conn.pipeline(transaction=False)
            for i, embedding in enumerate(embeddings):
                doc_id = metadata[i]
                mapping = {
                    "metadata": str(doc_id),
                    "vector": np.asarray(embedding, dtype=np.float32).tobytes(),
                }
                if self.with_scalar_labels and labels_data is not None:
                    mapping["label"] = labels_data[i]
                pipe.hset(f"{self.key_prefix}{doc_id}", mapping=mapping)
                if (i + 1) % _INSERT_CHUNK_SIZE == 0:
                    pipe.execute()
            pipe.execute()
        except Exception as e:
            return 0, e

        return len(embeddings), None

    def prepare_filter(self, filters: Filter) -> None:
        if filters.type == FilterOp.NonFilter:
            self.filter_query = "*"
        elif filters.type == FilterOp.NumGE:
            self.filter_query = f"@metadata:[{filters.int_value} +inf]"
        elif filters.type == FilterOp.StrEqual:
            label = escape_tag_value(filters.label_value)
            self.filter_query = f"@label:{{{label}}}"
        else:
            msg = f"Unsupported filter for Dragonfly: {filters}"
            raise ValueError(msg)

    def search_embedding(
        self,
        query: list[float],
        k: int = 100,
        filters: dict | None = None,
        timeout: int | None = None,
        **kwargs: Any,
    ) -> list[int]:
        assert self.conn is not None, "Please call self.init() before search_embedding"

        ef_runtime = self.case_config.search_param()["params"]["ef"]
        knn = f"KNN {k} @vector $vec EF_RUNTIME {ef_runtime}"
        args: list[Any] = [
            "FT.SEARCH",
            self.collection_name,
            f"{self.filter_query}=>[{knn}]",
            "NOCONTENT",
            "LIMIT",
            0,
            k,
        ]
        args += ["PARAMS", 2, "vec", np.asarray(query, dtype=np.float32).tobytes(), "DIALECT", 2]
        result = self.conn.execute_command(*args)
        return [self._parse_document_id(document_id) for document_id in result[1:]]

    def _parse_document_id(self, document_id: str | bytes) -> int:
        if isinstance(document_id, bytes):
            document_id = document_id.decode()
        if document_id.startswith(self.key_prefix):
            document_id = document_id[len(self.key_prefix) :]
        return int(document_id)
