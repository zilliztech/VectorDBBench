"""Wrapper around the MatrixDB GPU vector database over VectorDB."""

import copy
import http.client
import json
import logging
import re
import ssl
import struct
import zlib
from contextlib import contextmanager, suppress
from urllib.parse import urlparse

import numpy as np

from vectordb_bench.backend.filter import Filter, FilterOp
from vectordb_bench.backend.payload import PayloadProfile

from ..api import IndexType, VectorDB
from .config import MatrixDBConfigDict, MatrixDBIndexConfig

log = logging.getLogger(__name__)

_SENTINEL_ID = 0xFFFFFFFF
_MAX_BATCH_RAW = 512
_MAX_TOP_K = 128


def _sanitize_table_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_")
    if not cleaned or cleaned.startswith("__shard_"):
        cleaned = f"vdb_{cleaned}" if cleaned else "vdb_matrixdb"
    return cleaned[:64]


def _encode_label(label: str) -> int:
    """Deterministically hash a string label into a non-zero u32 code."""
    code = zlib.crc32(str(label).encode("utf-8")) & 0xFFFFFFFF
    return code if code != 0 else 1


def build_load_chunk_envelope(
    embeddings: np.ndarray,
    ids: np.ndarray,
    *,
    dim: int,
    dtype_wire: str,
    cosine: bool,
    row_offset: int | None = None,
    label_codes: np.ndarray | None = None,
    total_rows: int | None = None,
) -> bytes:
    """Pack one MatrixDB `/tables/{name}/load_chunk` binary envelope."""
    n = len(ids)
    vec_f32 = np.ascontiguousarray(embeddings, dtype="<f4")
    if vec_f32.shape != (n, dim):
        msg = f"expected ({n}, {dim}) embeddings, got shape {vec_f32.shape}"
        raise ValueError(msg)
    id_i64 = np.ascontiguousarray(ids, dtype="<i8")

    vec_bytes = vec_f32.tobytes()
    id_bytes = id_i64.tobytes()

    columns: list[dict[str, object]] = [
        {
            "name": "v",
            "kind": "vec",
            "dim": int(dim),
            "dtype": dtype_wire,
            "offset": 0,
            "bytes": len(vec_bytes),
            "metric": "cosine" if cosine else "dot",
        },
        {
            "name": "id",
            "kind": "i64",
            "offset": len(vec_bytes),
            "bytes": len(id_bytes),
        },
    ]
    raw_parts = [vec_bytes, id_bytes]
    off = len(vec_bytes) + len(id_bytes)

    if label_codes is not None:
        lbl_u32 = np.ascontiguousarray(label_codes, dtype="<u4")
        if lbl_u32.shape != (n,):
            msg = f"expected ({n},) label codes, got shape {lbl_u32.shape}"
            raise ValueError(msg)
        lbl_bytes = lbl_u32.tobytes()
        columns.append({"name": "label", "kind": "u32", "offset": off, "bytes": len(lbl_bytes)})
        raw_parts.append(lbl_bytes)

    header: dict[str, object] = {
        "rows": int(n),
        "columns": columns,
        "append": True,
    }
    if row_offset is not None:
        header["row_offset"] = int(row_offset)
    if total_rows is not None:
        header["total_rows"] = int(total_rows)
        if row_offset is not None:
            header["finalize"] = bool(row_offset + n >= total_rows)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(header_bytes)) + header_bytes + b"".join(raw_parts)


def build_search_batch_raw_envelope(
    queries: np.ndarray,
    *,
    k: int,
    quant: str,
    cosine: bool,
    nprobe: int,
    filters: list[dict[str, object]],
    return_id_col: str | None = "id",
) -> bytes:
    """Pack one MatrixDB `/tables/{name}/search_batch_raw` binary request."""
    arr = np.ascontiguousarray(queries, dtype="<f4")
    if arr.ndim != 2:
        msg = f"expected 2D queries array, got shape {arr.shape}"
        raise ValueError(msg)
    batch_size, dim = int(arr.shape[0]), int(arr.shape[1])
    header: dict[str, object] = {
        "vec": "v",
        "batch": batch_size,
        "dim": dim,
        "k": int(k),
        "quant": quant,
        "cosine": bool(cosine),
    }
    if return_id_col:
        header["return_id_col"] = return_id_col
    if nprobe > 0:
        header["nprobe"] = int(nprobe)
    if filters:
        header["filters"] = filters
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(header_bytes)) + header_bytes + arr.tobytes()


class MatrixDB(VectorDB):
    """VectorDBBench client for GPU-resident MatrixDB (HTTP/1.1 + binary batch protocol)."""

    name: str = "MatrixDB"
    supported_filter_types: list[FilterOp] = [FilterOp.NonFilter, FilterOp.NumGE, FilterOp.StrEqual]
    supports_batch_search: bool = True
    thread_safe: bool = False

    def __init__(
        self,
        dim: int,
        db_config: MatrixDBConfigDict,
        db_case_config: MatrixDBIndexConfig,
        collection_name: str = "vdb_matrixdb",
        drop_old: bool = False,
        with_scalar_labels: bool = False,
        **kwargs,
    ) -> None:
        self.dim = int(dim)
        self.db_config = db_config
        self.case_config = db_case_config
        raw_table = db_config.get("table_name") or collection_name
        self.table_name = _sanitize_table_name(raw_table)
        self._with_scalar_labels = bool(with_scalar_labels)

        parsed = urlparse(db_config["uri"])
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            msg = f"invalid MatrixDB uri: {db_config['uri']!r}"
            raise ValueError(msg)
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        self._api_key = db_config.get("api_key", "")
        self._verify_tls = bool(db_config.get("verify_tls", True))
        self._timeout = int(db_config.get("timeout", 300))

        index_params = self.case_config.index_param()
        search_params = self.case_config.search_param()
        self._index = IndexType(index_params["index"])
        self._quant: str = str(search_params["quant"])
        self._dtype_wire = "FP16" if self._quant == "fp16" else "INT8"
        self._cosine: bool = bool(search_params["cosine"])
        self._nlist_cfg: int | None = index_params["nlist"]
        self._nprobe: int = int(search_params["nprobe"])
        self._total_rows: int | None = index_params["total_rows"]

        self._filters: list[dict[str, object]] = []
        self._conn: http.client.HTTPConnection | None = None
        self._initialized = False

        if drop_old:
            with self.init():
                health = self._request_json("GET", "/health")
                if not health.get("ok"):
                    msg = f"MatrixDB /health check failed: {health!r}"
                    raise RuntimeError(msg)
                try:
                    self._request_json("POST", f"/tables/{self.table_name}/drop")
                except RuntimeError as exc:
                    if not str(exc).startswith("HTTP 404 "):
                        raise
            log.info(
                "MatrixDB initialized table=%s dim=%d quant=%s index=%s cosine=%s",
                self.table_name,
                self.dim,
                self._quant,
                self._index.value,
                self._cosine,
            )

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_conn"] = None
        state["_initialized"] = False
        return state

    def copy_for_thread(self) -> "MatrixDB":
        """Create a per-thread shallow copy sharing read-only ID/label maps with a fresh socket."""
        cloned = copy.copy(self)
        cloned._conn = None
        cloned._initialized = False
        cloned._filters = list(self._filters)
        return cloned

    def _open_conn(self) -> http.client.HTTPConnection:
        if self._scheme == "https":
            ctx = ssl.create_default_context()
            if not self._verify_tls:
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
            return http.client.HTTPSConnection(self._host, self._port, timeout=self._timeout, context=ctx)
        return http.client.HTTPConnection(self._host, self._port, timeout=self._timeout)

    def _close_conn(self) -> None:
        if self._conn is not None:
            with suppress(Exception):
                self._conn.close()
            self._conn = None

    def _request_raw(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        content_type: str | None = None,
    ) -> bytes:
        full_path = f"{self._base_path}{path}" if self._base_path else path
        headers: dict[str, str] = {}
        if content_type is not None:
            headers["Content-Type"] = content_type
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        last_err: Exception | None = None
        status = 0
        data = b""
        for attempt in range(2):
            if self._conn is None:
                self._conn = self._open_conn()
            conn = self._conn
            try:
                conn.request(method, full_path, body=body, headers=headers)
                resp = conn.getresponse()
                status = resp.status
                data = resp.read()
                if resp.will_close:
                    self._close_conn()
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                self._close_conn()
                if attempt == 1:
                    raise
        if last_err is not None:
            raise last_err
        if status < 200 or status >= 300:
            msg = f"HTTP {status} for {method} {full_path}: {data.decode('utf-8', 'replace')[:400]}"
            raise RuntimeError(msg)
        return data

    def _request_json(self, method: str, path: str, payload: dict[str, object] | None = None) -> dict:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8") if payload is not None else None
        ctype = "application/json" if body is not None else None
        return json.loads(self._request_raw(method, path, body=body, content_type=ctype).decode("utf-8"))

    @contextmanager
    def init(self):
        self._initialized = True
        self._conn = self._open_conn()
        try:
            yield
        finally:
            self._initialized = False
            self._close_conn()

    def _encode_labels(self, labels_data: list[str] | None, n: int) -> np.ndarray | None:
        if labels_data is None and not self._with_scalar_labels:
            return None
        if labels_data is None:
            return np.zeros(n, dtype="<u4")
        return np.fromiter((_encode_label(lbl) for lbl in labels_data), dtype="<u4", count=n)

    def insert_embeddings(
        self,
        embeddings: list[list[float]],
        metadata: list[int],
        labels_data: list[str] | None = None,
        tenant_labels_data: list[str] | None = None,
        **kwargs,
    ) -> tuple[int, Exception | None]:
        assert self._initialized, "Call insert_embeddings inside `with db.init():`"
        if tenant_labels_data is not None:
            return 0, ValueError("MatrixDB client does not support multitenant payloads")
        if not metadata:
            return 0, None
        try:
            emb_arr = np.asarray(embeddings, dtype="<f4")
            id_arr = np.asarray(metadata, dtype="<i8")
            n = len(id_arr)
            label_codes = self._encode_labels(labels_data, n)
            payload = build_load_chunk_envelope(
                emb_arr,
                id_arr,
                dim=self.dim,
                dtype_wire=self._dtype_wire,
                cosine=self._cosine,
                row_offset=None,
                label_codes=label_codes,
                total_rows=self._total_rows,
            )
            res = self._request_raw(
                "POST",
                f"/tables/{self.table_name}/load_chunk",
                body=payload,
                content_type="application/octet-stream",
            )
            body = json.loads(res.decode("utf-8"))
            if not body.get("ok"):
                return 0, RuntimeError(f"load_chunk rejected payload: {body!r}")
        except Exception as exc:
            log.warning("MatrixDB insert_embeddings failed on table %s: %s", self.table_name, exc)
            return 0, exc
        else:
            return n, None

    def optimize(self, data_size: int | None = None) -> None:
        assert self._initialized, "Call optimize inside `with db.init():`"
        if self._index != IndexType.GPU_IVF_FLAT or self._nprobe <= 0:
            return
        total = int(data_size or self._total_rows or 0)
        default_nlist = 4096 if total >= 5_000_000 else 1024
        nlist = int(self._nlist_cfg or default_nlist)
        if total > 0:
            nlist = min(nlist, total)
        nlist = max(1, nlist)
        res = self._request_json("POST", f"/tables/{self.table_name}/build_ivf", {"nlist": nlist})
        if not res.get("ok"):
            msg = f"MatrixDB build_ivf failed on table {self.table_name}: {res!r}"
            raise RuntimeError(msg)

    def prepare_filter(self, filters: Filter) -> None:
        if filters.type == FilterOp.NonFilter:
            self._filters = []
            return
        if filters.type == FilterOp.NumGE:
            self._filters = [{"col": "id", "op": "gte", "value": int(filters.int_value)}]
            return
        if filters.type == FilterOp.StrEqual:
            code = _encode_label(str(filters.label_value))
            self._filters = [{"col": "label", "op": "eq", "value": int(code)}]
            return
        msg = f"MatrixDB does not support filter type {filters.type}"
        raise ValueError(msg)

    def _effective_nprobe(self) -> int:
        if self._index != IndexType.GPU_IVF_FLAT or self._nprobe <= 0:
            return 0
        return self._nprobe

    def search_embedding(
        self,
        query: list[float],
        k: int = 100,
        payload_profile: PayloadProfile = PayloadProfile.IDS_ONLY,
        tenant: str | None = None,
    ) -> list[int]:
        assert self._initialized, "Call search_embedding inside `with db.init():`"
        if k > _MAX_TOP_K:
            msg = f"MatrixDB supports k <= {_MAX_TOP_K}, got k={k}"
            raise ValueError(msg)
        if tenant is not None:
            msg = "MatrixDB client does not support multitenant search"
            raise ValueError(msg)

        payload: dict[str, object] = {
            "vec": "v",
            "query": [float(x) for x in query],
            "k": int(k),
            "quant": self._quant,
            "cosine": self._cosine,
            "return_id_col": "id",
        }
        np_eff = self._effective_nprobe()
        if np_eff > 0:
            payload["nprobe"] = np_eff
        if self._filters:
            payload["filters"] = self._filters

        res = self._request_json("POST", f"/tables/{self.table_name}/vector_search", payload)
        if not res.get("ok"):
            msg = f"MatrixDB vector_search failed: {res!r}"
            raise RuntimeError(msg)
        return [int(x) for x in res.get("ids", []) if int(x) != _SENTINEL_ID and int(x) >= 0]

    def _search_batch_slice(self, queries_arr: np.ndarray, k: int) -> list[list[int]]:
        batch_size = int(queries_arr.shape[0])
        np_eff = self._effective_nprobe()
        req_bytes = build_search_batch_raw_envelope(
            queries_arr,
            k=k,
            quant=self._quant,
            cosine=self._cosine,
            nprobe=np_eff,
            filters=self._filters,
            return_id_col="id",
        )
        raw = self._request_raw(
            "POST",
            f"/tables/{self.table_name}/search_batch_raw",
            body=req_bytes,
            content_type="application/octet-stream",
        )
        if len(raw) < 4:
            msg = f"MatrixDB search_batch_raw short response ({len(raw)} bytes)"
            raise RuntimeError(msg)
        (rjlen,) = struct.unpack("<I", raw[:4])
        if len(raw) < 4 + rjlen:
            msg = "MatrixDB search_batch_raw truncated JSON header"
            raise RuntimeError(msg)
        meta = json.loads(raw[4 : 4 + rjlen].decode("utf-8"))
        if not meta.get("ok"):
            msg = f"MatrixDB search_batch_raw failed: {meta!r}"
            raise RuntimeError(msg)

        off = 4 + rjlen
        id_bytes = int(meta.get("id_bytes", 4))
        id_dtype = "<i8" if id_bytes == 8 else "<u4"
        sentinel = -1 if id_bytes == 8 else _SENTINEL_ID
        need = batch_size * k * (id_bytes + 4)
        if len(raw) < off + need:
            msg = f"MatrixDB search_batch_raw truncated payload: have={len(raw)} need>={off + need}"
            raise RuntimeError(msg)
        ids_2d = np.frombuffer(raw, dtype=id_dtype, count=batch_size * k, offset=off).reshape(batch_size, k)
        counts = meta.get("counts")
        results: list[list[int]] = []
        for qi in range(batch_size):
            lim = int(counts[qi]) if isinstance(counts, list) and qi < len(counts) else k
            results.append([int(x) for x in ids_2d[qi][:lim] if int(x) != sentinel])
        return results

    def search_embeddings(
        self,
        queries: list[list[float]],
        k: int = 100,
        payload_profile: PayloadProfile = PayloadProfile.IDS_ONLY,
        tenant: str | None = None,
    ) -> list[list[int]]:
        assert self._initialized, "Call search_embeddings inside `with db.init():`"
        if k > _MAX_TOP_K:
            msg = f"MatrixDB supports k <= {_MAX_TOP_K}, got k={k}"
            raise ValueError(msg)
        if tenant is not None:
            msg = "MatrixDB client does not support multitenant search"
            raise ValueError(msg)
        if not queries:
            return []

        arr = np.ascontiguousarray(queries, dtype="<f4")
        if arr.shape[0] <= _MAX_BATCH_RAW:
            return self._search_batch_slice(arr, k)

        out: list[list[int]] = []
        for start in range(0, arr.shape[0], _MAX_BATCH_RAW):
            out.extend(self._search_batch_slice(arr[start : start + _MAX_BATCH_RAW], k))
        return out
