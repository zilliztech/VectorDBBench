from typing import ClassVar, Literal, TypedDict

from pydantic import BaseModel, Field, SecretStr

from ..api import DBCaseConfig, DBConfig, IndexType, MetricType

_METRICS: dict[MetricType | None, bool] = {
    None: True,
    MetricType.COSINE: True,
    MetricType.IP: False,
    MetricType.DP: False,
}

_SUPPORTED_INDEXES: frozenset[IndexType] = frozenset({
    IndexType.GPU_IVF_FLAT,
    IndexType.GPU_BRUTE_FORCE,
})


class MatrixDBConfigDict(TypedDict):
    uri: str
    api_key: str
    verify_tls: bool
    timeout: int
    table_name: str


class MatrixDBConfig(DBConfig):
    """Connection configuration for a GPU-backed MatrixDB server."""

    _extra_empty_skip: ClassVar[frozenset[str]] = frozenset({"api_key", "table_name"})

    uri: str = "http://127.0.0.1:7070"
    api_key: SecretStr = SecretStr("")
    verify_tls: bool = True
    timeout: int = Field(default=300, ge=1)
    table_name: str = ""

    def to_dict(self) -> MatrixDBConfigDict:
        return {
            "uri": self.uri.rstrip("/"),
            "api_key": self.api_key.get_secret_value(),
            "verify_tls": self.verify_tls,
            "timeout": self.timeout,
            "table_name": self.table_name,
        }


class MatrixDBIndexConfig(BaseModel, DBCaseConfig):
    """Case-level index, quantization, and search settings for MatrixDB."""

    metric_type: MetricType | None = None
    index: IndexType = IndexType.GPU_IVF_FLAT
    quant: Literal["fp16", "int8"] = "fp16"
    nlist: int | None = Field(default=None, ge=1, le=65536)
    nprobe: int = Field(default=64, ge=0, le=65536)
    total_rows: int | None = Field(default=None, ge=1, le=20_000_000)

    def parse_cosine(self) -> bool:
        cosine = _METRICS.get(self.metric_type)
        if cosine is None:
            supported = ", ".join(m.value for m in _METRICS if m is not None)
            msg = f"MatrixDB does not support metric_type={self.metric_type}; supported: {supported}"
            raise ValueError(msg)
        return cosine

    def parse_index(self) -> IndexType:
        if self.index not in _SUPPORTED_INDEXES:
            supported = ", ".join(sorted(idx.value for idx in _SUPPORTED_INDEXES))
            msg = f"MatrixDB does not support index={self.index}; supported: {supported}"
            raise ValueError(msg)
        return self.index

    def index_param(self) -> dict:
        idx = self.parse_index()
        return {
            "index": idx.value,
            "quant": self.quant,
            "cosine": self.parse_cosine(),
            "nlist": self.nlist,
            "total_rows": self.total_rows,
        }

    def search_param(self) -> dict:
        idx = self.parse_index()
        return {
            "quant": self.quant,
            "cosine": self.parse_cosine(),
            "nprobe": 0 if idx == IndexType.GPU_BRUTE_FORCE else self.nprobe,
        }


_matrixdb_case_config = {
    IndexType.GPU_IVF_FLAT: MatrixDBIndexConfig,
    IndexType.GPU_BRUTE_FORCE: MatrixDBIndexConfig,
}
