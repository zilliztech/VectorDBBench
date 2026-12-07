from pydantic import BaseModel, Field, SecretStr

from ..api import DBCaseConfig, DBConfig, IndexType, MetricType


class DragonflyConfig(DBConfig):
    password: SecretStr | None = None
    host: SecretStr
    port: int = Field(default=6379, ge=1, le=65535)
    ssl: bool = False
    request_timeout_s: float = Field(default=600.0, gt=0)
    collection_name: str = Field(default="vdbbench_dragonfly", pattern=r"^[A-Za-z0-9_.-]+$")

    def to_dict(self) -> dict:
        return {
            "host": self.host.get_secret_value(),
            "port": self.port,
            "password": self.password.get_secret_value() if self.password is not None else None,
            "ssl": self.ssl,
            "request_timeout_s": self.request_timeout_s,
            "collection_name": self.collection_name,
        }


class DragonflyIndexConfig(BaseModel):
    metric_type: MetricType | None = None

    def parse_metric(self) -> str:
        if self.metric_type in {None, MetricType.COSINE}:
            return "COSINE"
        if self.metric_type in {MetricType.L2, MetricType.IP}:
            return self.metric_type.value
        msg = f"Unsupported metric type: {self.metric_type}"
        raise ValueError(msg)


class DragonflyHNSWConfig(DragonflyIndexConfig, DBCaseConfig):
    M: int = Field(default=16, gt=0)
    efConstruction: int = Field(default=200, gt=0)
    ef: int = Field(default=10, gt=0)
    index: IndexType = IndexType.HNSW

    def index_param(self) -> dict:
        return {
            "metric_type": self.parse_metric(),
            "index_type": self.index.value,
            "params": {"M": self.M, "efConstruction": self.efConstruction},
        }

    def search_param(self) -> dict:
        return {
            "metric_type": self.parse_metric(),
            "params": {"ef": self.ef},
        }
