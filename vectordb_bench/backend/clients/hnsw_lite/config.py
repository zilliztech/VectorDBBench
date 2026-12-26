from typing import Literal

from pydantic import BaseModel, Field

from ..api import DBCaseConfig, DBConfig, IndexType, MetricType

DEFAULT_HNSW_LITE_PATH = "/tmp/vectordb_bench/hnsw_lite"


class HnswLiteConfig(DBConfig):
    """Connection and storage configuration for embedded hnsw-lite."""

    path: str = DEFAULT_HNSW_LITE_PATH

    def to_dict(self) -> dict:
        return {"path": self.path}


class HnswLiteIndexConfig(BaseModel, DBCaseConfig):
    index: IndexType = IndexType.HNSW
    metric_type: MetricType | None = None
    m: int = Field(default=16, ge=2, le=128)
    ef_construction: int = Field(default=200, ge=8)
    ef_search: int = Field(default=100, ge=1)
    quantize_type: Literal["none", "sq8", "f16", "rabitq4"] = "none"
    rerank: bool = True
    use_mmap: bool = True
    threads: int = Field(default=0, ge=0)

    def _metric_name(self) -> str:
        if self.metric_type == MetricType.L2:
            return "l2"
        if self.metric_type in (MetricType.IP, MetricType.DP):
            return "ip"
        return "cosine"

    def index_param(self) -> dict:
        return {
            "metric": self._metric_name(),
            "m": self.m,
            "ef_construction": self.ef_construction,
            "quantize_type": self.quantize_type,
            "rerank": self.rerank,
            "use_mmap": self.use_mmap,
            "threads": self.threads,
        }

    def search_param(self) -> dict:
        return {
            "ef_search": self.ef_search,
        }
