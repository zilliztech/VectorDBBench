from pydantic import SecretStr

from ..api import DBConfig


class PineconeConfig(DBConfig):
    api_key: SecretStr
    index_name: str
    grpc_search: bool = False
    multitenant_namespace_prefix: str = "vdbbench_mt_"

    def to_dict(self) -> dict:
        return {
            "api_key": self.api_key.get_secret_value(),
            "index_name": self.index_name,
            "grpc_search": self.grpc_search,
            "multitenant_namespace_prefix": self.multitenant_namespace_prefix,
        }
