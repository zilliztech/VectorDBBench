"""VectorDBBench client adapter for DOT Spherical VecDB (SVDB3 v2.4.0).

Supports VectorDBBench's multi-threaded and multi-process lifecycle:
  - Load (`ConcurrentInsertRunner` / `SerialInsertRunner`): thread-safe concurrent insertions
    persisting native 64-bit external IDs directly inside `.svdbhnsw`/`.svdbivf`.
  - Search (`MultiProcessingSearchRunner` / `SerialSearchRunner`): zero-copy `mmap=True`
    reload across `spawn` worker processes (`0` RAM duplication across 1..35 workers)
    and thread-local prepared buffers for lock-free concurrent queries.

Upstream dependency: https://github.com/Nondual-Observer/dot-spherical-vecdb (v2.4.0, Non-Commercial Research License).
"""

from __future__ import annotations

import copy
import json
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from vectordb_bench.backend.filter import FilterOp
from vectordb_bench.backend.payload import PayloadProfile

from ..api import DBCaseConfig, IndexType, VectorDB
from .config import (
    DotSphericalConfig,
    DotSphericalE8Config,
    DotSphericalIndexConfig,
    _dot_spherical_case_config,
    default_vdbb_dir,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable


_INDEX_FILE_PATTERNS: tuple[str, ...] = (
    "manifest.json",
    "ext_ids.npy",
    "*.svdbhnsw",
    "*.svdbivf",
    "*.svdb",
    "*.svdbhnsw.tmp*",
    "*.svdbivf.tmp*",
    "*.svdb.tmp*",
)


def _norm_metric(metric_type: Any) -> str:
    mt = str(metric_type.value if hasattr(metric_type, "value") else metric_type).upper()
    if mt in ("IP", "MIPS", "DOT", "DP"):
        return "mips"
    if mt in ("COSINE", "ANGULAR", "NORMALIZED"):
        return "cosine"
    msg = f"DOT Spherical VecDB supports COSINE and IP/MIPS metrics, got {metric_type!r}"
    raise ValueError(msg)


def _import_spherical_index(lib_path: str | None = None) -> tuple[Any, Any]:
    if lib_path:
        os.environ["DOT_SPH_LIB_PATH"] = str(lib_path)
    try:
        from spherical_index import SphericalHNSWIndex, SphericalIVFIndex
    except ImportError as exc:
        msg = (
            "DOT Spherical VecDB is not installed. Install v2.4.0 with: "
            'pip install "git+https://github.com/Nondual-Observer/dot-spherical-vecdb.git@v2.4.0"'
        )
        raise ImportError(msg) from exc
    return SphericalHNSWIndex, SphericalIVFIndex


class DotSphericalVecDB(VectorDB):
    """VectorDBBench client (`vectordb_bench.backend.clients.api.VectorDB`) for DOT Spherical VecDB.

    Implements single-query (`search_embedding`), batch-query (`search_embeddings`),
    native 64-bit external IDs, thread-safe concurrent inserts/queries, `spawn`-safe pickling,
    and zero-copy `mmap=True` multi-process worker reloads over packed 4-bit Paley-II HNSW / IVF indices.
    """

    name: str = "DotSphericalVecDB"
    supports_batch_search: bool = True
    thread_safe: bool = True
    supported_filter_types: list[Any] = [FilterOp.NonFilter]

    @classmethod
    def config_cls(cls) -> type[DotSphericalConfig]:
        return DotSphericalConfig

    @classmethod
    def case_config_cls(cls, index_type: IndexType | None = None) -> type[DotSphericalIndexConfig]:
        return _dot_spherical_case_config.get(index_type, DotSphericalE8Config)

    def __init__(
        self,
        dim: int,
        db_config: dict[str, Any] | DotSphericalConfig | None = None,
        db_case_config: DBCaseConfig | None = None,
        collection_name: str = "dot_spherical_vdbb",
        drop_old: bool = False,
        **kwargs: Any,
    ) -> None:
        self.dim = int(dim)
        if self.dim <= 0:
            msg = f"dim must be positive, got {self.dim}"
            raise ValueError(msg)
        self._eff_dim = ((self.dim + 31) // 32) * 32
        self.collection_name = str(collection_name or "")

        if db_config is None:
            cfg: dict[str, Any] = {}
        elif isinstance(db_config, DotSphericalConfig):
            cfg = db_config.to_dict()
        else:
            cfg = dict(db_config)
        self.db_config = cfg
        self.case_config = db_case_config
        self.lib_path: str | None = str(cfg["lib_path"]) if cfg.get("lib_path") else None

        base_dir = Path(str(cfg.get("db_path") or kwargs.get("db_path") or default_vdbb_dir()))
        self.db_path = (base_dir / self.collection_name) if self.collection_name else base_dir

        idx_p = db_case_config.index_param() if db_case_config is not None else {}
        srch_p = db_case_config.search_param() if db_case_config is not None else {}

        raw_metric = idx_p.get("metric_type", kwargs.get("metric_type", "COSINE"))
        self.metric = _norm_metric(raw_metric)
        self.mode = str(idx_p.get("mode", kwargs.get("mode", "hnsw"))).lower()
        self.M = int(idx_p.get("M", kwargs.get("M", 16)))
        self.ef_construction = int(idx_p.get("ef_construction", kwargs.get("ef_construction", 160)))
        self.nlist = int(idx_p.get("nlist", kwargs.get("nlist", 512)))
        self.use_apl = bool(idx_p.get("use_apl", kwargs.get("use_apl", True)))
        self.build_1bit = bool(idx_p.get("build_1bit", kwargs.get("build_1bit", False)))
        self.e8_residual = bool(idx_p.get("e8_residual", kwargs.get("e8_residual", True)))
        self.fp16_rerank = bool(idx_p.get("fp16_rerank", kwargs.get("fp16_rerank", False)))

        self.ef_search = int(srch_p.get("ef_search", kwargs.get("ef_search", 96)))
        self.nprobe = int(srch_p.get("nprobe", kwargs.get("nprobe", 32)))
        self.prefilter_1bit_m = int(srch_p.get("prefilter_1bit_m", kwargs.get("prefilter_1bit_m", 0)))
        self.rerank_k = int(srch_p.get("rerank_k", kwargs.get("rerank_k", 96 if self.e8_residual else 0)))

        cfg_threads = int(cfg.get("num_threads") or kwargs.get("n_threads") or 0)
        self.n_threads = cfg_threads if cfg_threads > 0 else min(8, os.cpu_count() or 4)

        # Default to zero-copy `mmap=True` whenever reloading a persisted collection across worker processes
        self.use_mmap: bool = bool(cfg.get("mmap", kwargs.get("mmap", True)))
        self._index: Any = None
        self._tls: threading.local | None = None
        self._write_lock: threading.Lock | None = None
        self._id_chunks: list[np.ndarray] = []
        self._id_map_cache: np.ndarray | None = None
        self._dirty: bool = False

        if drop_old and self.db_path.exists():
            for pat in _INDEX_FILE_PATTERNS:
                for f in self.db_path.glob(pat):
                    if f.is_file():
                        f.unlink()

    def __getstate__(self) -> dict[str, Any]:
        """Strip unpicklable thread locks, thread-local buffers, and live C++ handles for `spawn` workers."""
        state = self.__dict__.copy()
        state["_index"] = None
        state["_tls"] = None
        state["_write_lock"] = None
        state["_id_chunks"] = []
        state["_id_map_cache"] = None
        state["_dirty"] = False
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def _get_write_lock(self) -> threading.Lock:
        if self._write_lock is None:
            self._write_lock = threading.Lock()
        return self._write_lock

    def _get_thread_prep_buf(self, top_k: int) -> Any:
        if self._tls is None:
            self._tls = threading.local()
        buf = getattr(self._tls, "prep_buf", None)
        if buf is None or getattr(self._tls, "owner_id", None) != id(self._index):
            buf = self._index.new_prepared_buffer(top_k=top_k)
            self._tls.prep_buf = buf
            self._tls.owner_id = id(self._index)
        return buf

    def _clear_tls(self) -> None:
        if self._tls is not None and hasattr(self._tls, "prep_buf"):
            self._tls.prep_buf = None
            self._tls.owner_id = None

    @property
    def _id_map(self) -> np.ndarray | None:
        if self._id_map_cache is not None:
            return self._id_map_cache
        if not self._id_chunks:
            return None
        self._id_map_cache = self._id_chunks[0] if len(self._id_chunks) == 1 else np.concatenate(self._id_chunks)
        return self._id_map_cache

    def copy_for_thread(self) -> DotSphericalVecDB:
        """Create an isolated worker copy that opens the persisted index via zero-copy `mmap=True` on `init()`."""
        if self._dirty and self._index is not None and self._index.ntotal > 0 and not self._index.is_readonly:
            self.optimize()
        cloned = copy.copy(self)
        cloned.use_mmap = True
        cloned._index = None
        cloned._tls = None
        cloned._write_lock = None
        cloned._id_chunks = []
        cloned._id_map_cache = None
        cloned._dirty = False
        return cloned

    def need_normalize_cosine(self) -> bool:
        return False

    def _ensure_mutable_index(self) -> None:
        """Transparently upgrade a read-only `mmap=True` view to mutable RAM on write (`SerialInsertRunner`)."""
        if self._index is not None and self._index.is_readonly:
            spherical_hnsw_cls, spherical_ivf_cls = _import_spherical_index(self.lib_path)
            self._clear_tls()
            self._index = None
            if self.mode == "hnsw":
                self._index = spherical_hnsw_cls.load(self.db_path, mmap=False)
            else:
                self._index = spherical_ivf_cls.load(self.db_path, mmap=False)

    @contextmanager
    def init(self) -> Generator[DotSphericalVecDB, None, None]:
        spherical_hnsw_cls, spherical_ivf_cls = _import_spherical_index(self.lib_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        manifest = self.db_path / "manifest.json"
        if manifest.exists():
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            if "HNSW" in meta.get("format", ""):
                self._index = spherical_hnsw_cls.load(self.db_path, mmap=self.use_mmap)
                self.mode = "hnsw"
            else:
                self._index = spherical_ivf_cls.load(self.db_path, mmap=self.use_mmap)
                self.mode = "ivf"
            if int(self._index.dim) != self.dim:
                loaded_dim = int(self._index.dim)
                self._index = None
                msg = f"Persisted index at {self.db_path} has dim={loaded_dim}, expected dim={self.dim}"
                raise ValueError(msg)
            self._eff_dim = getattr(self._index, "eff_dim", self._index.dim)
            self.metric = self._index.metric
            self.e8_residual = self._index.build_e8_residual
            self.fp16_rerank = self._index.build_fp16_rerank
            id_file = self.db_path / "ext_ids.npy"
            if not getattr(self._index, "_has_custom_ids", False) and id_file.exists():
                loaded_ids = np.load(id_file, allow_pickle=False)
                self._id_chunks = [loaded_ids]
                self._id_map_cache = loaded_ids
            else:
                self._id_chunks = []
                self._id_map_cache = None
        else:
            if self.mode == "hnsw":
                self._index = spherical_hnsw_cls(
                    dim=self.dim,
                    M=self.M,
                    ef_construction=self.ef_construction,
                    metric=self.metric,
                    use_apl=self.use_apl,
                    build_e8_residual=self.e8_residual,
                    build_fp16_rerank=self.fp16_rerank,
                )
            elif self.mode == "ivf":
                self._index = spherical_ivf_cls(
                    dim=self.dim,
                    nlist=self.nlist,
                    metric=self.metric,
                    use_apl=self.use_apl,
                    build_1bit=self.build_1bit,
                    build_e8_residual=self.e8_residual,
                    build_fp16_rerank=self.fp16_rerank,
                    auto_train_threshold=min(65536, max(32768, 16 * self.nlist)),
                )
            else:
                msg = f"Unsupported mode={self.mode!r}; expected 'hnsw' or 'ivf'"
                raise ValueError(msg)
            self._eff_dim = getattr(self._index, "eff_dim", self._index.dim)
            self._id_chunks = []
            self._id_map_cache = None
        self._clear_tls()
        self._dirty = False
        try:
            yield self
        finally:
            if self._dirty and self._index is not None and self._index.ntotal > 0 and not self._index.is_readonly:
                self.optimize()
            self._clear_tls()
            self._index = None

    def _insert_validated(
        self,
        embeddings: Iterable[Iterable[float]],
        metadata: list[int] | None = None,
    ) -> int:
        if self._index is None:
            msg = "insert_embeddings() called outside init() context"
            raise RuntimeError(msg)
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            msg = f"Expected embeddings of shape (N, {self.dim}), got {arr.shape}"
            raise ValueError(msg)
        n = int(arr.shape[0])
        if n == 0:
            return 0
        if metadata is not None and len(metadata) != n:
            msg = f"metadata length {len(metadata)} != embeddings count {n}"
            raise ValueError(msg)
        arr_c = np.ascontiguousarray(arr, dtype=np.float32)
        explicit_ids = np.ascontiguousarray(np.asarray(metadata, dtype=np.int64)) if metadata is not None else None
        with self._get_write_lock():
            self._ensure_mutable_index()
            base = self._index.ntotal
            id_arr = explicit_ids if explicit_ids is not None else np.arange(base, base + n, dtype=np.int64)
            # Atomic commit in C++: stores native 64-bit external IDs directly inside SVDB3 container.
            self._index.add(arr_c, n_threads=self.n_threads, ids=id_arr)
            if not getattr(self._index, "_has_custom_ids", False):
                self._id_chunks.append(id_arr)
                self._id_map_cache = None
            self._dirty = True
        return n

    def insert_embeddings(
        self,
        embeddings: Iterable[Iterable[float]],
        metadata: list[int] | None = None,
        labels_data: list[str] | None = None,
        tenant_labels_data: list[str] | None = None,
        **kwargs: Any,
    ) -> tuple[int, Exception | None]:
        try:
            n = self._insert_validated(embeddings, metadata=metadata)
        except Exception as exc:
            return 0, exc
        return n, None

    def optimize(self, data_size: int | None = None) -> None:
        with self._get_write_lock():
            if self._index is None or self._index.ntotal <= 0 or self._index.is_readonly:
                return
            manifest = self.db_path / "manifest.json"
            if self._dirty or not manifest.exists():
                self._index.save(self.db_path)
                self._dirty = False

    def _effective_rerank_k(self, k: int) -> int:
        if not (self.e8_residual or self.fp16_rerank):
            return 0
        rr = max(self.rerank_k, int(k))
        if self.mode == "hnsw":
            return min(rr, max(self.ef_search, int(k)))
        return rr

    def _map_ids(self, valid: np.ndarray) -> list[int]:
        if not getattr(self._index, "_has_custom_ids", False) and self._id_map is not None:
            m = self._id_map
            return [int(m[i]) for i in valid]
        return [int(i) for i in valid]

    def search_embedding(
        self,
        query: Iterable[float],
        k: int = 100,
        payload_profile: Any = PayloadProfile.IDS_ONLY,
        tenant: str | None = None,
        **kwargs: Any,
    ) -> list[int]:
        if self._index is None:
            msg = "search_embedding() called outside init() context"
            raise RuntimeError(msg)
        q = np.asarray(query, dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != self.dim:
            msg = f"Expected 1D query of length {self.dim}, got {q.shape}"
            raise ValueError(msg)
        kk = max(1, int(k))
        prep_buf = self._get_thread_prep_buf(kk)
        prep_buf.stage_raw(q, raw_dim=self.dim)
        rr = self._effective_rerank_k(kk)
        if self.mode == "hnsw":
            nres = self._index.run_prepared_query(
                prep_buf,
                top_k=kk,
                ef_search=max(self.ef_search, kk),
                rerank_k=rr,
            )
        else:
            nres = self._index.run_prepared_query(
                prep_buf,
                top_k=kk,
                nprobe=self.nprobe,
                prefilter_1bit_m=self.prefilter_1bit_m,
                rerank_k=rr,
                n_threads=1,
            )
        ids = prep_buf.ids_view(nres)
        sc = prep_buf.out_sc[:nres]
        return self._map_ids(ids[np.isfinite(sc)])

    def search_embeddings(
        self,
        queries: Iterable[Iterable[float]],
        k: int = 100,
        payload_profile: Any = PayloadProfile.IDS_ONLY,
        tenant: str | None = None,
        **kwargs: Any,
    ) -> list[list[int]]:
        if self._index is None:
            msg = "search_embeddings() called outside init() context"
            raise RuntimeError(msg)
        q_mat = np.asarray(queries, dtype=np.float32)
        if q_mat.size == 0:
            return []
        if q_mat.ndim == 1:
            q_mat = q_mat[None, :]
        if q_mat.ndim != 2 or q_mat.shape[1] != self.dim:
            msg = f"Expected queries of shape (B, {self.dim}), got {q_mat.shape}"
            raise ValueError(msg)
        kk = max(1, int(k))
        q_c = np.ascontiguousarray(q_mat, dtype=np.float32)
        rr = self._effective_rerank_k(kk)
        batch_threads = max(1, min(self.n_threads, len(q_c)))
        ids_mat, sc_mat = (
            self._index.search_batch(
                q_c,
                top_k=kk,
                ef_search=max(self.ef_search, kk),
                rerank_k=rr,
                n_threads=batch_threads,
            )
            if self.mode == "hnsw"
            else self._index.search_batch(
                q_c,
                top_k=kk,
                nprobe=self.nprobe,
                prefilter_1bit_m=self.prefilter_1bit_m,
                rerank_k=rr,
                n_threads=batch_threads,
            )
        )
        return [self._map_ids(ids_mat[i][np.isfinite(sc_mat[i])]) for i in range(len(ids_mat))]


class DotSphericalVectorDBClient(DotSphericalVecDB):
    """Backwards-compatible standalone VectorDBBench client constructor."""

    def __init__(
        self,
        dim: int,
        db_path: str | Path = "./vdbb_dot_spherical_store",
        metric_type: str = "COSINE",
        mode: str = "hnsw",
        M: int = 16,  # noqa: N803
        ef_construction: int = 128,
        ef_search: int = 96,
        nlist: int = 512,
        nprobe: int = 32,
        e8_residual: bool = True,
        fp16_rerank: bool = False,
        rerank_k: int = 80,
        drop_old: bool = False,
        n_threads: int = 0,
    ) -> None:
        cfg = DotSphericalConfig(db_path=str(db_path), num_threads=int(n_threads))
        case_cfg = DotSphericalIndexConfig(
            metric_type=str(metric_type),
            mode=str(mode).lower(),
            M=int(M),
            ef_construction=int(ef_construction),
            ef_search=int(ef_search),
            nlist=int(nlist),
            nprobe=int(nprobe),
            e8_residual=bool(e8_residual),
            fp16_rerank=bool(fp16_rerank),
            rerank_k=int(rerank_k),
        )
        super().__init__(
            dim=dim,
            db_config=cfg,
            db_case_config=case_cfg,
            collection_name="",
            drop_old=drop_old,
        )
