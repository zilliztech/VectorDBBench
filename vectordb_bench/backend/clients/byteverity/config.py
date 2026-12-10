from enum import Enum
from typing import ClassVar

from pydantic import BaseModel

from ..api import DBCaseConfig, DBConfig, IndexType, MetricType

BV_LOAD_FLAGS: dict[str, int] = {
    "exact": 1,
    "rabitq4": 2,
    "rabitq1": 4,
    "graph_rabitq4": 8,
    "graph_rq4": 8,
    "hnsw": 8,
    "all": 15,
}


class ByteVerityConfig(DBConfig):
    """Connection configuration for ByteVerity VectorDB v0.3 (`bv-vectordb-server` or direct C99 ABI)."""

    _extra_empty_skip: ClassVar[frozenset[str]] = frozenset({"unix_socket", "host", "index_prefix", "lib_path"})

    unix_socket: str = ""
    host: str = "127.0.0.1"
    port: int = 19530
    index_prefix: str = "/tmp/bv_vdb_index"
    num_threads: int = 0
    lib_path: str = ""

    def to_dict(self) -> dict:
        return {
            "unix_socket": self.unix_socket or None,
            "host": self.host or None,
            "port": int(self.port),
            "index_prefix": self.index_prefix,
            "num_threads": int(self.num_threads),
            "lib_path": self.lib_path or None,
        }


class ByteVerityIndexConfig(BaseModel, DBCaseConfig):
    """Case configuration for ByteVerity VectorDB v0.3."""

    metric_type: MetricType | None = None
    index: IndexType = IndexType.HNSW
    mode: str = "graph_rabitq4"
    nlist: int = 0
    nprobe: int = 64
    ef_search: int = 128
    rerank_k: int = 128
    graph_m: int = 0
    graph_ef_c: int = 96
    rerank_mode: int = 0
    enable_p3_witness: bool = True
    build_flags: int | None = None
    load_flags: int | None = None

    def parse_metric(self) -> str:
        mt = self.metric_type
        if mt is None:
            return "COSINE"
        mt_str = mt.value if isinstance(mt, Enum) else str(mt)
        mt_up = mt_str.upper()
        if mt_up in ("L2", "EUCLIDEAN"):
            return "L2"
        if mt_up in ("IP", "DP", "DOT"):
            return "IP"
        if mt_up in ("COSINE", "ANGULAR", "NORMALIZED"):
            return "COSINE"
        msg = f"Unsupported metric_type for ByteVerity: {mt_str!r} (supported: COSINE, L2, IP)"
        raise ValueError(msg)

    def index_param(self) -> dict:
        idx_str = self.index.value if isinstance(self.index, Enum) else str(self.index)
        mode_l = self.mode.lower()
        if mode_l not in BV_LOAD_FLAGS:
            msg = f"Unsupported ByteVerity mode: {self.mode!r}"
            raise ValueError(msg)
        for field_name in ("nlist", "graph_m", "graph_ef_c", "nprobe", "ef_search", "rerank_k"):
            if int(getattr(self, field_name)) < 0:
                msg = f"{field_name} must be >= 0, got {getattr(self, field_name)}"
                raise ValueError(msg)
        lf = int(self.load_flags) if self.load_flags is not None else BV_LOAD_FLAGS[mode_l]
        bf = int(self.build_flags) if self.build_flags is not None else lf
        return {
            "index_type": idx_str,
            "metric_type": self.parse_metric(),
            "mode": mode_l,
            "nlist": int(self.nlist),
            "graph_m": int(self.graph_m),
            "graph_ef_c": int(self.graph_ef_c),
            "build_flags": bf,
            "load_flags": lf,
        }

    def search_param(self) -> dict:
        mode_l = self.mode.lower()
        if mode_l not in BV_LOAD_FLAGS:
            msg = f"Unsupported ByteVerity mode: {self.mode!r}"
            raise ValueError(msg)
        return {
            "mode": mode_l,
            "nprobe": int(self.nprobe),
            "ef_search": int(self.ef_search),
            "rerank_k": int(self.rerank_k),
            "rerank_mode": int(self.rerank_mode),
            "enable_p3_witness": bool(self.enable_p3_witness),
        }


class ByteVerityGraphRaBitQ4Config(ByteVerityIndexConfig):
    """Compact single-layer Graph-RaBitQ4 with exact-bound pruned Tier-2 FP32 rerank."""

    index: IndexType = IndexType.HNSW
    mode: str = "graph_rabitq4"
    ef_search: int = 128
    nprobe: int = 64
    rerank_k: int = 128
    graph_m: int = 0
    graph_ef_c: int = 96


class ByteVerityExactConfig(ByteVerityIndexConfig):
    """Certified exact rotated-SQ8 + exact witness mode (Recall@K = 1.0000)."""

    index: IndexType = IndexType.IVFSQ8
    mode: str = "exact"
    nprobe: int = 0
    ef_search: int = 0
    rerank_k: int = 0


class ByteVerityRaBitQ4Config(ByteVerityIndexConfig):
    """4-bit Extended RaBitQ IVF + exact-bound pruned out-of-core Tier-2 FP32 rerank."""

    index: IndexType = IndexType.IVF_RABITQ
    mode: str = "rabitq4"
    nprobe: int = 64
    ef_search: int = 0
    rerank_k: int = 150


class ByteVerityRaBitQ1Config(ByteVerityIndexConfig):
    """1-bit Extended RaBitQ IVF + out-of-core Tier-2 FP32 rerank (minimum RAM)."""

    index: IndexType = IndexType.IVF_RABITQ
    mode: str = "rabitq1"
    nprobe: int = 128
    ef_search: int = 0
    rerank_k: int = 512


_byteverity_case_config: dict[IndexType | None, type[DBCaseConfig]] = {
    IndexType.HNSW: ByteVerityGraphRaBitQ4Config,
    IndexType.IVF_RABITQ: ByteVerityRaBitQ4Config,
    IndexType.IVFSQ8: ByteVerityExactConfig,
    IndexType.Flat: ByteVerityExactConfig,
    None: ByteVerityGraphRaBitQ4Config,
}
