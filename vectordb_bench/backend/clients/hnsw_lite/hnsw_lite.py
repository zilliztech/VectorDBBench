"""Wrapper around the embedded hnsw-lite C++20 vector search engine."""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from vectordb_bench.backend.filter import Filter, FilterOp

from ..api import MetricType, VectorDB
from .config import HnswLiteIndexConfig

log = logging.getLogger(__name__)

CHUNK_DIR = "chunks"
INDEX_FILE = "index.hnsw"
MMAP_FILE = "index.hnswm"
MANIFEST_FILE = "manifest.json"
SCALAR_ID_FIELD = "id"
SCALAR_LABEL_FIELD = "label"


class HnswLite(VectorDB):
    """Embedded hnsw-lite client supporting HNSW, quantization, mmap sharing, and metadata filters."""

    supports_batch_search = True
    supported_filter_types: list[FilterOp] = [
        FilterOp.NonFilter,
        FilterOp.NumGE,
        FilterOp.StrEqual,
        FilterOp.NumRange,
    ]

    def __init__(
        self,
        dim: int,
        db_config: dict,
        db_case_config: HnswLiteIndexConfig | None,
        collection_name: str = "hnsw_lite_bench",
        drop_old: bool = False,
        with_scalar_labels: bool = False,
        dataset_identity: dict | None = None,
        **kwargs,
    ):
        if not isinstance(dataset_identity, dict) or not dataset_identity:
            msg = "HnswLite requires a dataset identity to validate saved-index reuse"
            raise ValueError(msg)
        self.name = "HnswLite"
        self.dim = dim
        self.db_config = db_config
        self.case_config = db_case_config if db_case_config is not None else HnswLiteIndexConfig()
        self.collection_name = collection_name
        self.with_scalar_labels = with_scalar_labels
        self._range_filter_field: str | None = kwargs.get("range_filter_field")

        self.root = Path(db_config["path"]) / collection_name
        self._index = None
        self._active_filter_spec: dict | None = None
        self._compiled_filter = None
        self._identity = json.loads(
            json.dumps(
                {
                    "version": 1,
                    "dataset": dataset_identity,
                    "dim": dim,
                    "with_scalar_labels": with_scalar_labels,
                    "range_filter_field": self._range_filter_field,
                    "build": self.case_config.index_param(),
                }
            )
        )

        if drop_old and self.root.exists():
            shutil.rmtree(self.root)
        if (self.root / MANIFEST_FILE).exists():
            self._read_manifest()
        elif self.root.exists() and any(self.root.iterdir()):
            msg = "HnswLite index has no identity manifest; rebuild without --skip-drop-old"
            raise ValueError(msg)
        else:
            self.root.mkdir(parents=True, exist_ok=True)
            self._write_manifest(built=False, has_mmap=False)
        (self.root / CHUNK_DIR).mkdir(parents=True, exist_ok=True)

    def _read_manifest(self) -> dict:
        try:
            manifest = json.loads((self.root / MANIFEST_FILE).read_text())
        except (OSError, ValueError) as exc:
            msg = "HnswLite identity manifest is unreadable; rebuild without --skip-drop-old"
            raise ValueError(msg) from exc
        if not isinstance(manifest, dict) or manifest.get("identity") != self._identity:
            msg = "HnswLite dataset or build settings do not match; rebuild without --skip-drop-old"
            raise ValueError(msg)
        built = manifest.get("built")
        has_mmap = manifest.get("has_mmap")
        if type(built) is not bool or type(has_mmap) is not bool:
            msg = "HnswLite saved index manifest is malformed; rebuild without --skip-drop-old"
            raise ValueError(msg)
        index_present = (self.root / INDEX_FILE).is_file()
        mmap_present = (self.root / MMAP_FILE).is_file()
        if index_present != built or (built and has_mmap and not mmap_present) or (not built and mmap_present):
            msg = "HnswLite saved index is incomplete; rebuild without --skip-drop-old"
            raise ValueError(msg)
        return manifest

    def _write_manifest(self, *, built: bool, has_mmap: bool) -> None:
        tmp = self.root / f"{MANIFEST_FILE}.{uuid.uuid4().hex}.tmp"
        payload = {
            "identity": self._identity,
            "built": built,
            "has_mmap": has_mmap,
        }
        try:
            tmp.write_text(json.dumps(payload, sort_keys=True) + "\n")
            tmp.replace(self.root / MANIFEST_FILE)
        finally:
            tmp.unlink(missing_ok=True)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_index"] = None
        state["_compiled_filter"] = None
        return state

    @staticmethod
    def _resolve_metric(hl: Any, metric_type: MetricType | None):
        if metric_type == MetricType.L2:
            return hl.Metric.L2
        if metric_type in (MetricType.IP, MetricType.DP):
            return hl.Metric.INNER_PRODUCT
        return hl.Metric.COSINE

    @staticmethod
    def _compile_filter(hl: Any, spec: dict | None):
        if not spec:
            return None
        op = spec["op"]
        if op == FilterOp.NumGE.value:
            return hl.Filter.ge(SCALAR_ID_FIELD, int(spec["int_value"]))
        if op == FilterOp.StrEqual.value:
            return hl.Filter.eq(SCALAR_LABEL_FIELD, str(spec["label_value"]))
        if op == FilterOp.NumRange.value:
            field = str(spec["int_field"])
            return hl.Filter.ge(field, int(spec["low"])) & hl.Filter.lt(field, int(spec["high_exclusive"]))
        msg = f"Unsupported hnsw-lite filter spec: {spec}"
        raise ValueError(msg)

    @contextmanager
    def init(self):
        import hnsw_lite_lib as hl

        try:
            manifest = self._read_manifest()
            self._compiled_filter = self._compile_filter(hl, self._active_filter_spec)
            if manifest["built"]:
                use_mmap = (
                    self._compiled_filter is None
                    and manifest["has_mmap"]
                    and (self.root / MMAP_FILE).is_file()
                    and hasattr(hl.HnswIndex, "open_mmap")
                )
                if use_mmap:
                    self._index = hl.HnswIndex.open_mmap(str(self.root / MMAP_FILE), verify_checksum=False)
                else:
                    self._index = hl.HnswIndex.load(str(self.root / INDEX_FILE))
            yield
        finally:
            self._index = None
            self._compiled_filter = None

    def prepare_filter(self, filters: Filter):
        if filters.type == FilterOp.NonFilter:
            self._active_filter_spec = None
        elif filters.type == FilterOp.NumGE:
            self._active_filter_spec = {"op": FilterOp.NumGE.value, "int_value": filters.int_value}
        elif filters.type == FilterOp.StrEqual:
            self._active_filter_spec = {"op": FilterOp.StrEqual.value, "label_value": filters.label_value}
        elif filters.type == FilterOp.NumRange:
            if filters.int_field != self._range_filter_field:
                msg = (
                    f"HnswLite collection has no range field {filters.int_field!r}; "
                    "create it with range_filter_field"
                )
                raise ValueError(msg)
            self._active_filter_spec = {
                "op": FilterOp.NumRange.value,
                "int_field": filters.int_field,
                "low": filters.low,
                "high_exclusive": filters.high_exclusive,
            }
        else:
            msg = f"Not support Filter for HnswLite - {filters}"
            raise ValueError(msg)

    def insert_embeddings(
        self,
        embeddings: list[list[float]],
        metadata: list[int],
        labels_data: list[str] | None = None,
        **kwargs,
    ) -> tuple[int, Exception | None]:
        try:
            if self._read_manifest()["built"]:
                msg = "HnswLite cannot insert into a saved index; rebuild without --skip-drop-old"
                raise ValueError(msg)  # noqa: TRY301
            vectors = np.asarray(embeddings, dtype=np.float32)
            ids = np.asarray(metadata, dtype=np.uint64)
            if vectors.ndim != 2 or vectors.shape != (len(ids), self.dim):
                msg = f"expected ({len(ids)}, {self.dim}) embeddings, got {vectors.shape}"
                raise ValueError(msg)  # noqa: TRY301
            if self.with_scalar_labels and (labels_data is None or len(labels_data) != len(ids)):
                msg = "with_scalar_labels=True requires labels_data matching metadata length"
                raise ValueError(msg)  # noqa: TRY301

            range_vals = None
            if self._range_filter_field:
                int_data = kwargs.get("int_data") or {}
                if self._range_filter_field not in int_data:
                    msg = f"missing int_data[{self._range_filter_field!r}] for range filter field"
                    raise ValueError(msg)  # noqa: TRY301
                range_vals = np.asarray(int_data[self._range_filter_field], dtype=np.int64)
                if len(range_vals) != len(ids):
                    msg = f"range field {self._range_filter_field!r} length mismatch"
                    raise ValueError(msg)  # noqa: TRY301

            name = uuid.uuid4().hex
            chunk_dir = self.root / CHUNK_DIR
            chunk_dir.mkdir(parents=True, exist_ok=True)
            np.save(chunk_dir / f"{name}.vec.tmp.npy", vectors)
            np.save(chunk_dir / f"{name}.ids.tmp.npy", ids)
            if self.with_scalar_labels and labels_data is not None:
                lbl_tmp = chunk_dir / f"{name}.lbl.tmp.json"
                lbl_tmp.write_text(json.dumps(list(labels_data)))
                lbl_tmp.replace(chunk_dir / f"{name}.lbl.json")
            if range_vals is not None:
                np.save(chunk_dir / f"{name}.rng.tmp.npy", range_vals)
                (chunk_dir / f"{name}.rng.tmp.npy").replace(chunk_dir / f"{name}.rng.npy")
            (chunk_dir / f"{name}.vec.tmp.npy").replace(chunk_dir / f"{name}.vec.npy")
            (chunk_dir / f"{name}.ids.tmp.npy").replace(chunk_dir / f"{name}.ids.npy")
        except Exception as e:
            log.warning(f"Failed to stage embeddings for HnswLite: {e}")
            return 0, e
        return len(metadata), None

    def _load_staged_chunks(
        self, chunk_dir: Path, names: list[str]
    ) -> tuple[np.ndarray, np.ndarray, list[str] | None, np.ndarray | None]:
        id_parts = [np.load(chunk_dir / f"{n}.ids.npy", allow_pickle=False) for n in names]
        ids = np.concatenate(id_parts)
        del id_parts
        total_rows = len(ids)

        matrix = np.empty((total_rows, self.dim), dtype=np.float32)
        labels: list[str] | None = [] if self.with_scalar_labels else None
        range_vals: np.ndarray | None = np.empty(total_rows, dtype=np.int64) if self._range_filter_field else None

        row = 0
        for name in names:
            part = np.load(chunk_dir / f"{name}.vec.npy", mmap_mode="r", allow_pickle=False)
            count = len(part)
            matrix[row : row + count] = part
            if labels is not None:
                labels.extend(json.loads((chunk_dir / f"{name}.lbl.json").read_text()))
            if range_vals is not None:
                range_vals[row : row + count] = np.load(chunk_dir / f"{name}.rng.npy", allow_pickle=False)
            row += count
        return ids, matrix, labels, range_vals

    def _build_params(self, hl: Any, metric: Any, total_rows: int):
        params = hl.HnswParams()
        params.M = self.case_config.m
        params.ef_construction = self.case_config.ef_construction
        if metric == hl.Metric.COSINE and hasattr(params.quantization, "originals"):
            params.quantization.originals = hl.OriginalsKind.NONE

        qtype = self.case_config.quantize_type
        if qtype == "sq8":
            params.quantization.codec = hl.Codec.SQ8
            params.quantization.train_after = min(50000, total_rows)
            params.quantization.rerank = self.case_config.rerank
        elif qtype == "f16":
            params.quantization.codec = hl.Codec.F16
            params.quantization.rerank = self.case_config.rerank
        elif qtype == "rabitq4" and hasattr(hl.Codec, "RABITQ4"):
            params.quantization.codec = hl.Codec.RABITQ4
            params.quantization.train_after = min(50000, total_rows)
            params.quantization.rerank = self.case_config.rerank
        return params

    def optimize(self, data_size: int | None = None):
        import hnsw_lite_lib as hl

        manifest = self._read_manifest()
        chunk_dir = self.root / CHUNK_DIR
        names = sorted(p.name[: -len(".ids.npy")] for p in chunk_dir.glob("*.ids.npy") if ".tmp." not in p.name)
        if not names:
            if manifest["built"]:
                return
            msg = "no inserted vectors to build the HnswLite index from"
            raise RuntimeError(msg)

        ids, matrix, labels, range_vals = self._load_staged_chunks(chunk_dir, names)
        total_rows = len(ids)

        metric = self._resolve_metric(hl, self.case_config.metric_type)
        params = self._build_params(hl, metric, total_rows)
        index = hl.HnswIndex(self.dim, metric, params)

        meta_rows = []
        for i in range(total_rows):
            m = {SCALAR_ID_FIELD: int(ids[i])}
            if labels is not None:
                m[SCALAR_LABEL_FIELD] = labels[i]
            if range_vals is not None and self._range_filter_field:
                m[self._range_filter_field] = int(range_vals[i])
            meta_rows.append(m)

        index.add(ids, matrix, meta_rows, threads=self.case_config.threads)
        del matrix, meta_rows

        if labels is not None and hasattr(index, "create_payload_index"):
            index.create_payload_index(SCALAR_LABEL_FIELD)

        index.save(str(self.root / INDEX_FILE))

        has_mmap = False
        if self.case_config.use_mmap and self.case_config.quantize_type == "none" and hasattr(index, "save_mapped"):
            index.save_mapped(str(self.root / MMAP_FILE))
            has_mmap = True

        self._write_manifest(built=True, has_mmap=has_mmap)
        shutil.rmtree(chunk_dir, ignore_errors=True)
        log.info(f"HnswLite index built over {total_rows} vectors (mmap={has_mmap})")

    def search_embedding(
        self,
        query: list[float],
        k: int = 100,
        filters: dict | None = None,
        timeout: int | None = None,
    ) -> list[int]:
        if self._index is None:
            msg = "HnswLite index is not built; run load/optimize before searching"
            raise RuntimeError(msg)
        q = np.asarray(query, dtype=np.float32)
        ef = max(self.case_config.ef_search, k)
        if self._compiled_filter is not None:
            ids, _ = self._index.search(q, k=k, ef=ef, filter=self._compiled_filter)
        else:
            ids, _ = self._index.search(q, k=k, ef=ef)
        return [int(i) for i in ids]

    def search_embeddings(
        self,
        queries: list[list[float]],
        k: int = 100,
        filters: dict | None = None,
        timeout: int | None = None,
    ) -> list[list[int]]:
        if self._index is None:
            msg = "HnswLite index is not built; run load/optimize before searching"
            raise RuntimeError(msg)
        ef = max(self.case_config.ef_search, k)
        if self._compiled_filter is not None:
            out: list[list[int]] = []
            for q in queries:
                ids, _ = self._index.search(np.asarray(q, dtype=np.float32), k=k, ef=ef, filter=self._compiled_filter)
                out.append([int(i) for i in ids])
            return out
        batch = np.ascontiguousarray(queries, dtype=np.float32)
        ids, _ = self._index.search_batch(batch, k=k, ef=ef, threads=0)
        return [[int(i) for i in row] for row in ids]
