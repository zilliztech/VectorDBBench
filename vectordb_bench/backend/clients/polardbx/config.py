from typing import ClassVar, TypedDict

from pydantic import BaseModel, Field, SecretStr

from ..api import DBCaseConfig, DBConfig, IndexType, MetricType


class PolarDBXConfigDict(TypedDict, total=False):
    user: str
    password: str
    host: str
    port: int
    database: str
    unix_socket: str | None
    ssl_disabled: bool


class PolarDBXConfig(DBConfig):
    # Allow empty passwords for local DNs using DBConfig's optional-credential whitelist.
    _extra_empty_skip: ClassVar[frozenset[str]] = frozenset({"password"})
    user_name: str = "root"
    password: SecretStr = SecretStr("")
    host: str = "127.0.0.1"
    port: int = 3001
    database: str = "vectordbbench"
    unix_socket: str | None = None
    ssl: bool = False

    @staticmethod
    def common_long_configs() -> list[str]:
        return ["note", "unix_socket"]

    def to_dict(self) -> PolarDBXConfigDict:
        return {
            "host": self.host,
            "port": self.port,
            "user": self.user_name,
            "password": self.password.get_secret_value(),
            "database": self.database,
            "unix_socket": self.unix_socket or None,
            "ssl_disabled": not self.ssl,
        }


class PolarDBXIndexConfig(BaseModel):
    metric_type: MetricType | None = None

    def parse_metric(self) -> str:
        if self.metric_type == MetricType.L2:
            return "euclidean"
        if self.metric_type == MetricType.COSINE:
            return "cosine"
        if self.metric_type in {MetricType.IP, MetricType.DP}:
            return "inner_product"
        msg = f"Metric type {self.metric_type} is not supported!"
        raise ValueError(msg)


CACHE_PAGE_BYTES = 64 * 1024
MAX_HNSW_CACHE_BYTES = 0xFFFFFFFF * CACHE_PAGE_BYTES
DEFAULT_HNSW_CACHE_BYTES = 3 * 1024**3


class PolarDBXHNSWConfig(PolarDBXIndexConfig, DBCaseConfig):
    M: int = Field(default=16, ge=3, le=127)
    ef_construction: int = Field(default=200, ge=5, le=1000)
    ef_search: int = Field(default=64, ge=1, le=10000)
    insert_workers: int = Field(default=1, ge=1, le=64)
    post_load_index: bool = True
    hnsw_cache_size: int = Field(default=DEFAULT_HNSW_CACHE_BYTES, ge=1024 * 1024, le=MAX_HNSW_CACHE_BYTES)
    ddl_threads: int | None = Field(default=None, ge=1, le=64)
    ddl_buffer_size: int | None = Field(default=None, ge=1024 * 1024, le=2**64 - 1)
    partitions: int | None = Field(default=None, ge=1, le=4096)
    wait_timeout: int = Field(default=600, ge=1, le=31536000)
    preload: bool = False
    index: IndexType = IndexType.HNSW

    def index_param(self) -> dict:
        return {
            "metric_type": self.parse_metric(),
            "index_type": self.index.value,
            "M": self.M,
            "ef_construction": self.ef_construction,
        }

    def search_param(self) -> dict:
        return {
            "metric_type": self.parse_metric(),
            "ef_search": self.ef_search,
        }


_polardbx_case_config = {
    IndexType.HNSW: PolarDBXHNSWConfig,
}
