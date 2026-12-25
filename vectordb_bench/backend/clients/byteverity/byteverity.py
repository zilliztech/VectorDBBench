from __future__ import annotations

import copy
import ctypes
import hashlib
import json
import os
import socket
import struct
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from vectordb_bench.backend.filter import Filter, FilterOp
from vectordb_bench.backend.payload import PayloadProfile

from ..api import DBCaseConfig, IndexType, VectorDB
from .config import (
    BV_LOAD_FLAGS,
    ByteVerityConfig,
    ByteVerityGraphRaBitQ4Config,
    _byteverity_case_config,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

BV_METRIC_MAP: dict[str, int] = {
    "IP": 0,
    "DOT": 0,
    "DP": 0,
    "COSINE": 1,
    "ANGULAR": 1,
    "NORMALIZED": 1,
    "L2": 2,
    "EUCLIDEAN": 2,
}
BV_MODE_MAP: dict[str, int] = {
    "exact": 0,
    "rabitq4": 1,
    "rabitq1": 2,
    "graph_rabitq4": 3,
    "graph_rq4": 3,
    "hnsw": 3,
}
_INT32_MIN = -2147483648
_INT32_MAX = 2147483647


def encode_str_label(label: str) -> int:
    """Deterministically map a string label to a signed 32-bit integer across processes."""
    digest = hashlib.blake2b(str(label).encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, byteorder="little", signed=True)


class _BvBuildParams(ctypes.Structure):
    _fields_ = [
        ("nlist", ctypes.c_uint32),
        ("build_flags", ctypes.c_uint32),
        ("seed", ctypes.c_uint32),
        ("num_threads", ctypes.c_uint32),
        ("graph_m", ctypes.c_uint32),
        ("graph_ef_c", ctypes.c_uint32),
    ]


class _BvSearchParams(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("nprobe", ctypes.c_uint32),
        ("rerank_k", ctypes.c_uint32),
        ("enable_p3", ctypes.c_uint32),
        ("num_threads", ctypes.c_uint32),
        ("ef_search", ctypes.c_uint32),
        ("rerank_mode", ctypes.c_uint32),
    ]


class _BvHit(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int32), ("score", ctypes.c_float)]


class _BvQStats(ctypes.Structure):
    _fields_ = [
        ("total_rows", ctypes.c_uint64),
        ("clusters_scanned", ctypes.c_uint64),
        ("clusters_total", ctypes.c_uint64),
        ("tier1_evals", ctypes.c_uint64),
        ("tier2_evals", ctypes.c_uint64),
        ("tier2_rerank_pruned", ctypes.c_uint64),
        ("p3_hits", ctypes.c_uint64),
        ("prefilter_used", ctypes.c_uint64),
        ("elapsed_us", ctypes.c_double),
    ]


class _BvStats(ctypes.Structure):
    _fields_ = [
        ("n_vectors", ctypes.c_uint64),
        ("dim", ctypes.c_uint32),
        ("dim_padded", ctypes.c_uint32),
        ("metric", ctypes.c_uint32),
        ("nlist", ctypes.c_uint32),
        ("loaded_flags", ctypes.c_uint32),
        ("has_labels", ctypes.c_uint32),
        ("tier1_total_bytes", ctypes.c_uint64),
        ("tier1_common_bytes", ctypes.c_uint64),
        ("tier1_sq8_bytes", ctypes.c_uint64),
        ("tier1_rabitq4_bytes", ctypes.c_uint64),
        ("tier1_rabitq1_bytes", ctypes.c_uint64),
        ("tier1_graph_rq4_bytes", ctypes.c_uint64),
        ("tier1_label_bytes", ctypes.c_uint64),
        ("tier2_disk_bytes", ctypes.c_uint64),
        ("p3_anchor_count", ctypes.c_uint32),
        ("graph_max_degree", ctypes.c_uint32),
        ("graph_total_edges", ctypes.c_uint64),
    ]


class _ServerConn:
    """Picklable client connection to standalone `bv-vectordb-server` over Unix socket or TCP."""

    def __init__(self, unix_socket: str | None = None, host: str = "127.0.0.1", port: int = 19530) -> None:
        self.unix_socket = unix_socket or None
        self.host = host or "127.0.0.1"
        self.port = int(port)
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()

    def __getstate__(self) -> dict:
        return {
            "unix_socket": self.unix_socket,
            "host": self.host,
            "port": self.port,
        }

    def __setstate__(self, state: dict) -> None:
        self.unix_socket = state["unix_socket"]
        self.host = state["host"]
        self.port = state["port"]
        self._sock = None
        self._lock = threading.Lock()

    def connect(self) -> None:
        if self._sock is not None:
            return
        if self.unix_socket:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(self.unix_socket)
        else:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.connect((self.host, self.port))
        self._sock = s

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                msg = "bv-vectordb-server closed connection unexpectedly"
                raise ConnectionError(msg)
            buf.extend(chunk)
        return bytes(buf)

    def rpc(self, header: dict, payload: bytes = b"") -> tuple[dict, bytes]:
        with self._lock:
            self.connect()
            hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
            self._sock.sendall(struct.pack("<II", len(hb), len(payload)) + hb + payload)
            hl, bl = struct.unpack("<II", self._recv_exact(8))
            resp_hdr = json.loads(self._recv_exact(hl).decode("utf-8")) if hl > 0 else {}
            resp_bin = self._recv_exact(bl) if bl > 0 else b""
            return resp_hdr, resp_bin

    def close(self) -> None:
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                finally:
                    self._sock = None


class ByteVerity(VectorDB):
    """VectorDBBench client for ByteVerity VectorDB v0.3 (`bv-vectordb-server` or C99 ABI)."""

    name: str = "ByteVerity"
    supports_batch_search: bool = True
    thread_safe: bool = False
    supported_filter_types: list[FilterOp] = [
        FilterOp.NonFilter,
        FilterOp.NumGE,
        FilterOp.StrEqual,
    ]

    @classmethod
    def config_cls(cls) -> type[ByteVerityConfig]:
        return ByteVerityConfig

    @classmethod
    def case_config_cls(cls, index_type: IndexType | None = None) -> type[DBCaseConfig]:
        return _byteverity_case_config.get(index_type, ByteVerityGraphRaBitQ4Config)

    def __init__(
        self,
        dim: int,
        db_config: dict | ByteVerityConfig,
        db_case_config: DBCaseConfig,
        collection_name: str = "bv_vdb_bench",
        drop_old: bool = False,
        with_scalar_labels: bool = False,
        **kwargs,
    ) -> None:
        self.dim = int(dim)
        if self.dim <= 0:
            msg = f"dim must be > 0, got {self.dim}"
            raise ValueError(msg)
        self.collection_name = collection_name
        self.with_scalar_labels = bool(with_scalar_labels)
        self.drop_old = bool(drop_old)

        cfg = db_config.to_dict() if isinstance(db_config, ByteVerityConfig) else dict(db_config or {})
        self.db_config = cfg
        self.case_config = db_case_config

        idx_params = db_case_config.index_param() if db_case_config is not None else {}
        srch_params = db_case_config.search_param() if db_case_config is not None else {}

        self.index_prefix = str(cfg.get("index_prefix") or f"/tmp/{collection_name}")
        self.metric = str(idx_params.get("metric_type", "COSINE")).upper()
        if self.metric not in BV_METRIC_MAP:
            msg = f"Unsupported metric_type for ByteVerity: {self.metric!r} (supported: COSINE, L2, IP)"
            raise ValueError(msg)
        self.mode = str(srch_params.get("mode", idx_params.get("mode", "graph_rabitq4"))).lower()
        if self.mode not in BV_MODE_MAP:
            msg = f"Unsupported mode for ByteVerity: {self.mode!r}"
            raise ValueError(msg)
        self.nlist = int(idx_params.get("nlist", 0))
        self.nprobe = int(srch_params.get("nprobe", 64))
        self.ef_search = int(srch_params.get("ef_search", self.nprobe))
        self.rerank_k = int(srch_params.get("rerank_k", 128))
        self.graph_m = int(idx_params.get("graph_m", 0))
        self.graph_ef_c = int(idx_params.get("graph_ef_c", 96))
        self.rerank_mode = int(srch_params.get("rerank_mode", 0))
        self.enable_p3 = 1 if srch_params.get("enable_p3_witness", True) else 0
        self.num_threads = int(cfg.get("num_threads", 0))
        lf = idx_params.get("load_flags")
        bf = idx_params.get("build_flags")
        self.load_flags = int(lf) if lf is not None else BV_LOAD_FLAGS[self.mode]
        self.build_flags = int(bf) if bf is not None else self.load_flags
        self._lib_path = str(
            cfg.get("lib_path") or os.environ.get("BV_VECTORDB_LIB", "/opt/byteverity/lib/libbv_vectordb.so")
        )

        self._init_runtime_state(cfg)

        if self._use_server:
            self._init_server_collection(drop_old=self.drop_old)
        else:
            self._ensure_c_lib()
            if self.drop_old:
                for ext in (".tier1.bvdb", ".tier2.f32"):
                    p = Path(self.index_prefix + ext)
                    if p.exists():
                        p.unlink()

    def _init_runtime_state(self, cfg: dict) -> None:
        eff_unix = cfg.get("unix_socket")
        eff_host = cfg.get("host")
        self._use_server = bool(eff_unix or eff_host)
        self._unix_socket = eff_unix
        self._host = eff_host or "127.0.0.1"
        self._port = int(cfg.get("port", 19530))
        self._conn: _ServerConn | None = (
            _ServerConn(unix_socket=self._unix_socket, host=self._host, port=self._port) if self._use_server else None
        )
        self._lib = None
        self._idx = None
        self._buf_vecs: list[np.ndarray] = []
        self._buf_ids: list[int] = []
        self._buf_labels: list[int] = []
        self._has_labels = False
        self._id_map: np.ndarray | None = None
        self._prepared_filter: dict | None = None
        self._last_stats: dict | None = None

    def _validate_loaded_metadata(
        self,
        *,
        loaded_dim: int | None,
        loaded_metric: str | int | None,
        loaded_flags: int | None,
        source: str,
    ) -> None:
        if loaded_dim is not None and int(loaded_dim) != self.dim:
            msg = f"{source} has dim={loaded_dim}, expected dim={self.dim}"
            raise RuntimeError(msg)
        if loaded_metric is not None:
            expected_id = BV_METRIC_MAP[self.metric]
            actual_id = (
                int(loaded_metric)
                if isinstance(loaded_metric, int)
                else BV_METRIC_MAP.get(str(loaded_metric).upper(), -1)
            )
            if actual_id != expected_id:
                msg = f"{source} has metric={loaded_metric!r}, expected {self.metric!r}"
                raise RuntimeError(msg)
        required_flag = BV_LOAD_FLAGS[self.mode]
        if loaded_flags is not None and (int(loaded_flags) & required_flag) != required_flag:
            msg = (
                f"{source} has loaded_flags={loaded_flags}, missing required mode flag "
                f"{required_flag} for mode={self.mode!r}"
            )
            raise RuntimeError(msg)

    def _validate_server_stats(self, conn: _ServerConn) -> None:
        stats, _ = conn.rpc({"cmd": "stats"})
        if not stats.get("ok"):
            msg = f"bv-vectordb-server stats failed on existing index: {stats}"
            raise RuntimeError(msg)
        self._validate_loaded_metadata(
            loaded_dim=stats.get("dim"),
            loaded_metric=stats.get("metric"),
            loaded_flags=stats.get("loaded_flags"),
            source="Existing bv-vectordb-server index",
        )

    def _init_server_collection(self, *, drop_old: bool) -> None:
        init_conn = _ServerConn(unix_socket=self._unix_socket, host=self._host, port=self._port)
        try:
            if drop_old:
                self._server_create(init_conn, drop_old=1)
                return
            health, _ = init_conn.rpc({"cmd": "health"})
            if health.get("ready"):
                self._validate_server_stats(init_conn)
                return
            if Path(self.index_prefix + ".tier1.bvdb").exists():
                resp, _ = init_conn.rpc(
                    {"cmd": "open", "index_prefix": self.index_prefix, "load_flags": self.load_flags}
                )
                if not resp.get("ok"):
                    msg = f"bv-vectordb-server open failed: {resp}"
                    raise RuntimeError(msg)
                self._validate_server_stats(init_conn)
            else:
                self._server_create(init_conn, drop_old=0)
        finally:
            init_conn.close()

    def _server_create(self, conn: _ServerConn, *, drop_old: int) -> None:
        resp, _ = conn.rpc(
            {
                "cmd": "create",
                "dim": self.dim,
                "metric": self.metric,
                "index_prefix": self.index_prefix,
                "nlist": self.nlist,
                "graph_m": self.graph_m,
                "graph_ef_c": self.graph_ef_c,
                "build_flags": self.build_flags,
                "drop_old": drop_old,
            }
        )
        if not resp.get("ok"):
            msg = f"bv-vectordb-server create failed: {resp}"
            raise RuntimeError(msg)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_lib"] = None
        state["_idx"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._lib = None
        self._idx = None

    def copy_for_thread(self) -> ByteVerity:
        cloned = copy.copy(self)
        cloned._conn = (
            _ServerConn(unix_socket=self._unix_socket, host=self._host, port=self._port) if self._use_server else None
        )
        cloned._lib = None
        cloned._idx = None
        return cloned

    def _ensure_c_lib(self) -> None:
        if self._lib is None:
            self._lib = ctypes.CDLL(self._lib_path)
            self._bind_c_api()

    def _bind_c_api(self) -> None:
        lib = self._lib
        lib.bv_vdb_build_file.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(_BvBuildParams),
            ctypes.c_char_p,
        ]
        lib.bv_vdb_build_file.restype = ctypes.c_int
        lib.bv_vdb_open.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
        lib.bv_vdb_open.restype = ctypes.c_void_p
        lib.bv_vdb_search.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(_BvSearchParams),
            ctypes.POINTER(_BvHit),
            ctypes.POINTER(_BvQStats),
        ]
        lib.bv_vdb_search.restype = ctypes.c_int
        lib.bv_vdb_search_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_BvSearchParams),
            ctypes.POINTER(_BvHit),
            ctypes.POINTER(_BvQStats),
        ]
        lib.bv_vdb_search_batch.restype = ctypes.c_int
        lib.bv_vdb_search_filtered_label.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_BvSearchParams),
            ctypes.POINTER(_BvHit),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(_BvQStats),
        ]
        lib.bv_vdb_search_filtered_label.restype = ctypes.c_int
        lib.bv_vdb_search_filtered_label_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_BvSearchParams),
            ctypes.POINTER(_BvHit),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(_BvQStats),
        ]
        lib.bv_vdb_search_filtered_label_batch.restype = ctypes.c_int
        lib.bv_vdb_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_BvStats)]
        lib.bv_vdb_close.argtypes = [ctypes.c_void_p]
        lib.bv_vdb_version.restype = ctypes.c_char_p

    def need_normalize_cosine(self) -> bool:
        """ByteVerity VectorDB unit-normalizes COSINE vectors internally."""
        return False

    @contextmanager
    def init(self):
        if self._use_server:
            if self._conn is None:
                self._conn = _ServerConn(unix_socket=self._unix_socket, host=self._host, port=self._port)
            self._conn.connect()
            try:
                yield
            finally:
                self._conn.close()
        else:
            self._ensure_c_lib()
            opened_here = False
            if self._idx is None and Path(self.index_prefix + ".tier1.bvdb").exists():
                self._idx = self._lib.bv_vdb_open(self.index_prefix.encode("utf-8"), self.load_flags)
                if not self._idx:
                    msg = f"bv_vdb_open failed for index_prefix={self.index_prefix!r}"
                    raise RuntimeError(msg)
                opened_here = True
                st = _BvStats()
                self._lib.bv_vdb_get_stats(self._idx, ctypes.byref(st))
                try:
                    self._validate_loaded_metadata(
                        loaded_dim=int(st.dim),
                        loaded_metric=int(st.metric),
                        loaded_flags=int(st.loaded_flags),
                        source=f"Existing index {self.index_prefix!r}",
                    )
                except Exception:
                    self._lib.bv_vdb_close(self._idx)
                    self._idx = None
                    raise
            try:
                yield
            finally:
                if opened_here and self._idx is not None:
                    self._lib.bv_vdb_close(self._idx)
                    self._idx = None

    def prepare_filter(self, filters: Filter | dict | None) -> None:
        if filters is None:
            self._prepared_filter = None
            return
        if isinstance(filters, dict):
            self._prepared_filter = self._parse_filter(filters) if filters else None
            return
        ftype = getattr(filters, "type", None)
        if ftype == FilterOp.NonFilter:
            self._prepared_filter = None
        elif ftype == FilterOp.NumGE:
            self._prepared_filter = {
                "filter_type": "label_range",
                "label_lo": int(filters.int_value),
                "label_hi": _INT32_MAX,
            }
        elif ftype == FilterOp.StrEqual:
            code = encode_str_label(filters.label_value)
            self._prepared_filter = {
                "filter_type": "label_eq",
                "label": code,
                "label_lo": code,
                "label_hi": code,
            }
        else:
            msg = f"Unsupported VectorDBBench filter for ByteVerity: {filters}"
            raise ValueError(msg)

    def _prepare_insert_arrays(
        self,
        embeddings: Iterable[list[float]] | np.ndarray,
        metadata: list[int],
        labels_data: list[str] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            msg = f"Expected shape (*, {self.dim}), got {arr.shape}"
            raise ValueError(msg)
        if arr.shape[0] != len(metadata):
            msg = f"Mismatch between embeddings ({arr.shape[0]}) and metadata ({len(metadata)})"
            raise ValueError(msg)
        ids_i64 = np.asarray(metadata, dtype=np.int64)
        if ids_i64.size > 0 and (int(ids_i64.min()) < _INT32_MIN or int(ids_i64.max()) > _INT32_MAX):
            msg = f"ByteVerity VectorDB requires int32 vector IDs in [{_INT32_MIN}, {_INT32_MAX}]"
            raise ValueError(msg)
        ids_arr = np.ascontiguousarray(ids_i64, dtype=np.int32)
        if labels_data is not None:
            if len(labels_data) != len(metadata):
                msg = f"Mismatch between labels_data ({len(labels_data)}) and metadata ({len(metadata)})"
                raise ValueError(msg)
            lbl_arr = np.ascontiguousarray([encode_str_label(s) for s in labels_data], dtype=np.int32)
        else:
            lbl_arr = ids_arr
        return arr, ids_arr, lbl_arr

    def insert_embeddings(
        self,
        embeddings: Iterable[list[float]] | np.ndarray,
        metadata: list[int],
        labels_data: list[str] | None = None,
        tenant_labels_data: list[str] | None = None,
        **kwargs,
    ) -> tuple[int, Exception | None]:
        del tenant_labels_data
        if len(metadata) == 0:
            return 0, None
        try:
            arr, ids_arr, lbl_arr = self._prepare_insert_arrays(embeddings, metadata, labels_data)
            if self._use_server:
                if self._conn is None:
                    msg = "Server connection is not initialized; call inside `with client.init():`"
                    return 0, RuntimeError(msg)
                payload = arr.tobytes() + ids_arr.tobytes() + lbl_arr.tobytes()
                resp, _ = self._conn.rpc(
                    {"cmd": "insert", "count": int(arr.shape[0]), "has_ids": 1, "has_labels": 1},
                    payload,
                )
                if not resp.get("ok"):
                    msg = f"server insert failed: {resp}"
                    return 0, RuntimeError(msg)
                return len(metadata), None

            self._buf_vecs.append(arr)
            self._buf_ids.extend(int(m) for m in metadata)
            self._has_labels = True
            self._buf_labels.extend(int(x) for x in lbl_arr)
        except Exception as exc:
            return 0, exc
        return len(metadata), None

    def optimize(self, data_size: int | None = None) -> None:
        if self._use_server:
            if self._conn is None:
                msg = "Server connection is not initialized; call inside `with client.init():`"
                raise RuntimeError(msg)
            resp, _ = self._conn.rpc(
                {
                    "cmd": "build",
                    "nlist": self.nlist,
                    "graph_m": self.graph_m,
                    "graph_ef_c": self.graph_ef_c,
                    "build_flags": self.build_flags,
                    "load_flags": self.load_flags,
                    "num_threads": self.num_threads,
                }
            )
            if not resp.get("ok"):
                msg = f"bv-vectordb-server build failed: {resp}"
                raise RuntimeError(msg)
            if data_size is not None and int(resp.get("n", -1)) != int(data_size):
                msg = f"Indexed vector count {resp.get('n')} differs from expected data_size={data_size}"
                raise RuntimeError(msg)
            return

        self._ensure_c_lib()
        if not self._buf_vecs:
            return
        all_vecs = np.ascontiguousarray(np.vstack(self._buf_vecs), dtype=np.float32)
        if data_size is not None and all_vecs.shape[0] != int(data_size):
            msg = f"Staged vector count {all_vecs.shape[0]} differs from data_size={data_size}"
            raise RuntimeError(msg)
        self._id_map = np.asarray(self._buf_ids, dtype=np.int64)
        lbl_arr = np.ascontiguousarray(self._buf_labels, dtype=np.int32) if self._has_labels else None
        self._buf_vecs.clear()
        self._buf_ids.clear()
        self._buf_labels.clear()

        bp = _BvBuildParams(self.nlist, self.build_flags, 42, self.num_threads, self.graph_m, self.graph_ef_c)
        lbl_ptr = lbl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if lbl_arr is not None else None
        rc = self._lib.bv_vdb_build_file(
            all_vecs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            all_vecs.shape[0],
            self.dim,
            BV_METRIC_MAP[self.metric],
            lbl_ptr,
            ctypes.byref(bp),
            self.index_prefix.encode("utf-8"),
        )
        if rc != 0:
            msg = f"bv_vdb_build_file failed rc={rc}"
            raise RuntimeError(msg)
        if self._idx is not None:
            self._lib.bv_vdb_close(self._idx)
        self._idx = self._lib.bv_vdb_open(self.index_prefix.encode("utf-8"), self.load_flags)
        if not self._idx:
            msg = "bv_vdb_open failed after build"
            raise RuntimeError(msg)

    def _parse_filter(self, filters: dict) -> dict:
        if "filter_type" in filters:
            return filters
        if "label" in filters:
            raw_v = filters["label"]
            val = encode_str_label(raw_v) if isinstance(raw_v, str) else int(raw_v)
            return {"filter_type": "label_eq", "label": val, "label_lo": val, "label_hi": val}
        if "label_ge" in filters or "label_le" in filters:
            lo = int(filters.get("label_ge", _INT32_MIN))
            hi = int(filters.get("label_le", _INT32_MAX))
            return {"filter_type": "label_range", "label_lo": lo, "label_hi": hi}
        if "id" in filters:
            lo = int(filters["id"])
            return {"filter_type": "label_range", "label_lo": lo, "label_hi": _INT32_MAX}
        msg = f"Unsupported filter specification: {filters}"
        raise ValueError(msg)

    def _validate_search_k(self, k: int) -> int:
        kk = int(k)
        if kk <= 0:
            msg = f"k must be > 0, got {kk}"
            raise ValueError(msg)
        mode_id = BV_MODE_MAP[self.mode]
        if mode_id == 3 and self.ef_search > 0 and kk > self.ef_search:
            msg = f"k={kk} exceeds ef_search={self.ef_search}; ef_search must be at least k."
            raise ValueError(msg)
        if mode_id != 0 and self.rerank_k > 0 and kk > self.rerank_k:
            msg = f"k={kk} exceeds rerank_k={self.rerank_k}; rerank_k must be 0 (disabled) or at least k."
            raise ValueError(msg)
        return kk

    def _server_search(self, data: bytes, nq: int, k: int, fspec: dict | None) -> list[list[int]]:
        if self._conn is None:
            msg = "Server connection is not initialized; call inside `with client.init():`"
            raise RuntimeError(msg)
        if fspec is not None:
            req = {
                "cmd": "filtered_search",
                "k": k,
                "nq": nq,
                "mode": self.mode,
                "nprobe": self.nprobe,
                "ef_search": self.ef_search,
                "rerank_k": self.rerank_k,
                "rerank_mode": self.rerank_mode,
                "num_threads": self.num_threads,
                "filter_type": fspec["filter_type"],
                "label": fspec.get("label", 0),
                "label_lo": fspec.get("label_lo", 0),
                "label_hi": fspec.get("label_hi", 0),
            }
            resp, b = self._conn.rpc(req, data)
            if not resp.get("ok"):
                msg = f"server filtered_search failed: {resp}"
                raise RuntimeError(msg)
            self._last_stats = resp
            total = nq * k
            expected_bytes = total * 8 + nq * 4
            if len(b) < expected_bytes:
                msg = f"server filtered_search truncated payload: got {len(b)} bytes, expected >= {expected_bytes}"
                raise RuntimeError(msg)
            ids = np.frombuffer(b[: total * 4], dtype=np.int32).reshape(nq, k)
            cnts = np.frombuffer(b[total * 8 : expected_bytes], dtype=np.uint32)
            out: list[list[int]] = []
            for qi in range(nq):
                cnt = int(cnts[qi])
                if cnt > k:
                    msg = f"server filtered_search returned count={cnt} > k={k}"
                    raise RuntimeError(msg)
                out.append([int(x) for x in ids[qi, :cnt]])
            return out

        resp, b = self._conn.rpc(
            {
                "cmd": "search",
                "k": k,
                "nq": nq,
                "mode": self.mode,
                "nprobe": self.nprobe,
                "ef_search": self.ef_search,
                "rerank_k": self.rerank_k,
                "rerank_mode": self.rerank_mode,
                "enable_p3": self.enable_p3,
                "num_threads": self.num_threads,
            },
            data,
        )
        if not resp.get("ok"):
            msg = f"server search failed: {resp}"
            raise RuntimeError(msg)
        self._last_stats = resp
        expected_bytes = nq * k * 4
        if len(b) < expected_bytes:
            msg = f"server search truncated payload: got {len(b)} bytes, expected >= {expected_bytes}"
            raise RuntimeError(msg)
        ids = np.frombuffer(b[:expected_bytes], dtype=np.int32).reshape(nq, k)
        return ids.tolist()

    def search_embedding(
        self,
        query: list[float] | np.ndarray,
        k: int = 100,
        filters: dict | None = None,
        timeout: int | None = None,
        payload_profile: PayloadProfile = PayloadProfile.IDS_ONLY,
        tenant: str | None = None,
    ) -> list[int]:
        del timeout, tenant
        if payload_profile != PayloadProfile.IDS_ONLY:
            msg = f"{self.name} does not support payload_profile={payload_profile}"
            raise NotImplementedError(msg)
        kk = self._validate_search_k(k)
        q = np.ascontiguousarray(query, dtype=np.float32)
        if q.ndim != 1 or q.shape[0] != self.dim:
            msg = f"Expected query shape ({self.dim},), got {q.shape}"
            raise ValueError(msg)
        fspec = self._parse_filter(filters) if filters else self._prepared_filter
        if self._use_server:
            return self._server_search(q.tobytes(), 1, kk, fspec)[0]
        if self._idx is None:
            msg = "ByteVerity index is not open; build via optimize() or open an existing index via init()."
            raise RuntimeError(msg)

        sp = _BvSearchParams(
            BV_MODE_MAP[self.mode],
            self.nprobe,
            self.rerank_k,
            self.enable_p3,
            self.num_threads,
            self.ef_search,
            self.rerank_mode,
        )
        hits = (_BvHit * kk)()
        st = _BvQStats()
        cnt_val = kk
        if fspec is not None:
            oc = ctypes.c_uint32(0)
            rc = self._lib.bv_vdb_search_filtered_label(
                self._idx,
                q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                kk,
                int(fspec["label_lo"]),
                int(fspec["label_hi"]),
                ctypes.byref(sp),
                hits,
                ctypes.byref(oc),
                ctypes.byref(st),
            )
            cnt_val = int(oc.value)
        else:
            rc = self._lib.bv_vdb_search(
                self._idx,
                q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                kk,
                ctypes.byref(sp),
                hits,
                ctypes.byref(st),
            )
        if rc != 0:
            msg = f"bv_vdb_search failed rc={rc}"
            raise RuntimeError(msg)
        if self._id_map is not None:
            return [int(self._id_map[hits[i].id]) for i in range(cnt_val)]
        return [int(hits[i].id) for i in range(cnt_val)]

    def search_embeddings(
        self,
        queries: list[list[float]] | np.ndarray,
        k: int = 100,
        payload_profile: PayloadProfile = PayloadProfile.IDS_ONLY,
        tenant: str | None = None,
    ) -> list[list[int]]:
        del tenant
        if payload_profile != PayloadProfile.IDS_ONLY:
            msg = f"{self.name} does not support payload_profile={payload_profile}"
            raise NotImplementedError(msg)
        kk = self._validate_search_k(k)
        q_arr = np.ascontiguousarray(queries, dtype=np.float32)
        if q_arr.ndim != 2 or q_arr.shape[1] != self.dim:
            msg = f"Expected queries shape (nq, {self.dim}), got {q_arr.shape}"
            raise ValueError(msg)
        nq = int(q_arr.shape[0])
        if nq == 0:
            return []
        fspec = self._prepared_filter
        if self._use_server:
            return self._server_search(q_arr.tobytes(), nq, kk, fspec)
        if self._idx is None:
            msg = "ByteVerity index is not open; build via optimize() or open an existing index via init()."
            raise RuntimeError(msg)

        sp = _BvSearchParams(
            BV_MODE_MAP[self.mode],
            self.nprobe,
            self.rerank_k,
            self.enable_p3,
            self.num_threads,
            self.ef_search,
            self.rerank_mode,
        )
        hits = (_BvHit * (nq * kk))()
        st = _BvQStats()
        if fspec is not None:
            cnts = (ctypes.c_uint32 * nq)()
            rc = self._lib.bv_vdb_search_filtered_label_batch(
                self._idx,
                q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                nq,
                kk,
                int(fspec["label_lo"]),
                int(fspec["label_hi"]),
                ctypes.byref(sp),
                hits,
                cnts,
                ctypes.byref(st),
            )
            if rc != 0:
                msg = f"bv_vdb_search_filtered_label_batch failed rc={rc}"
                raise RuntimeError(msg)
            return [
                [
                    int(self._id_map[hits[qi * kk + j].id]) if self._id_map is not None else int(hits[qi * kk + j].id)
                    for j in range(int(cnts[qi]))
                ]
                for qi in range(nq)
            ]

        rc = self._lib.bv_vdb_search_batch(
            self._idx,
            q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            nq,
            kk,
            ctypes.byref(sp),
            hits,
            ctypes.byref(st),
        )
        if rc != 0:
            msg = f"bv_vdb_search_batch failed rc={rc}"
            raise RuntimeError(msg)
        return [
            [
                int(self._id_map[hits[qi * kk + j].id]) if self._id_map is not None else int(hits[qi * kk + j].id)
                for j in range(kk)
            ]
            for qi in range(nq)
        ]
