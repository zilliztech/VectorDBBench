from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..cases import CaseLabel

from .api import (
    DBCaseConfig,
    DBConfig,
    EmptyDBCaseConfig,
    IndexType,
    MetricType,
    VectorDB,
)


class DB(Enum):
    """Database types

    Examples:
        >>> DB.Milvus
        <DB.Milvus: 'Milvus'>
        >>> DB.Milvus.value
        "Milvus"
        >>> DB.Milvus.name
        "Milvus"
    """

    Milvus = "Milvus"
    ZillizCloud = "ZillizCloud"
    Pinecone = "Pinecone"
    ElasticCloud = "ElasticCloud"
    QdrantCloud = "QdrantCloud"
    QdrantLocal = "QdrantLocal"
    WeaviateCloud = "WeaviateCloud"
    PgVector = "PgVector"
    PolarDBPG = "PolarDBPG"
    PgVectoRS = "PgVectoRS"
    PgVectorScale = "PgVectorScale"
    PgDiskANN = "PgDiskANN"
    PgSVS = "PgSVS"
    AlloyDB = "AlloyDB"
    LakebaseVector = "LakebaseVector"
    Redis = "Redis"
    Valkey = "Valkey"
    MemoryDB = "MemoryDB"
    KiviDB = "KiviDB"
    Chroma = "Chroma"
    AWSOpenSearch = "OpenSearch"
    OSSOpenSearch = "OSSOpenSearch"
    AliyunElasticsearch = "AliyunElasticsearch"
    MariaDB = "MariaDB"
    Test = "test"
    AliyunOpenSearch = "AliyunOpenSearch"
    MongoDB = "MongoDB"
    TiDB = "TiDB"
    CockroachDB = "CockroachDB"
    Clickhouse = "Clickhouse"
    Vespa = "Vespa"
    LanceDB = "LanceDB"
    OceanBase = "OceanBase"
    S3Vectors = "S3Vectors"
    Hologres = "Alibaba Cloud Hologres"
    TencentElasticsearch = "TencentElasticsearch"
    AliSQL = "AlibabaCloudRDSMySQL"
    Doris = "Doris"
    TurboPuffer = "TurboPuffer"
    Turso = "Turso"
    Zvec = "Zvec"
    Warm = "Warm"
    Endee = "Endee"
    Lindorm = "Lindorm"
    VectorChord = "VectorChord"
    PolarDB = "PolarDB"
    Pinot = "Pinot"
    SeekDB = "SeekDB"
    VolcMySQL = "VolcMySQL"
    Adbpg = "AnalyticDB for PostgreSQL"
    HouyiDB = "HouyiDB"
    Databend = "Databend"
    RaBitQLib = "RaBitQLib"

    @property
    def builds_static_index(self) -> bool:
        """Embedded clients that build one saved index after loading and reuse it.

        They run only performance cases, and need the dataset identity to check
        that a reused index was built from the same dataset.
        """
        return self in {DB.Warm, DB.RaBitQLib}

    def supports_case_label(self, label: "CaseLabel") -> bool:
        from ..cases import CaseLabel

        return not self.builds_static_index or label == CaseLabel.Performance

    @property
    def init_cls(self) -> type[VectorDB]:  # noqa: PLR0911, PLR0912, C901, PLR0915
        """Import while in use"""
        if self == DB.Milvus:
            from .milvus.milvus import Milvus

            return Milvus

        if self == DB.ZillizCloud:
            from .zilliz_cloud.zilliz_cloud import ZillizCloud

            return ZillizCloud

        if self == DB.Pinecone:
            from .pinecone.pinecone import Pinecone

            return Pinecone

        if self == DB.ElasticCloud:
            from .elastic_cloud.elastic_cloud import ElasticCloud

            return ElasticCloud

        if self == DB.QdrantCloud:
            from .qdrant_cloud.qdrant_cloud import QdrantCloud

            return QdrantCloud

        if self == DB.QdrantLocal:
            from .qdrant_local.qdrant_local import QdrantLocal

            return QdrantLocal

        if self == DB.WeaviateCloud:
            from .weaviate_cloud.weaviate_cloud import WeaviateCloud

            return WeaviateCloud

        if self == DB.PgVector:
            from .pgvector.pgvector import PgVector

            return PgVector

        if self == DB.PolarDBPG:
            from .polardb_pg.polardb_pg import PolarDBPgHNSW

            return PolarDBPgHNSW

        if self == DB.PgVectoRS:
            from .pgvecto_rs.pgvecto_rs import PgVectoRS

            return PgVectoRS

        if self == DB.PgVectorScale:
            from .pgvectorscale.pgvectorscale import PgVectorScale

            return PgVectorScale

        if self == DB.PgDiskANN:
            from .pgdiskann.pgdiskann import PgDiskANN

            return PgDiskANN

        if self == DB.PgSVS:
            from .pgsvs.pgsvs import PgSVS

            return PgSVS

        if self == DB.Redis:
            from .redis.redis import Redis

            return Redis

        if self == DB.Valkey:
            from .valkey.valkey import Valkey

            return Valkey

        if self == DB.MemoryDB:
            from .memorydb.memorydb import MemoryDB

            return MemoryDB

        if self == DB.KiviDB:
            from .kividb.kividb import KiviDB

            return KiviDB

        if self == DB.Chroma:
            from .chroma.chroma import ChromaClient

            return ChromaClient

        if self == DB.AWSOpenSearch:
            from .aws_opensearch.aws_opensearch import AWSOpenSearch

            return AWSOpenSearch

        if self == DB.OSSOpenSearch:
            from .oss_opensearch.oss_opensearch import OSSOpenSearch

            return OSSOpenSearch

        if self == DB.Clickhouse:
            from .clickhouse.clickhouse import Clickhouse

            return Clickhouse

        if self == DB.AlloyDB:
            from .alloydb.alloydb import AlloyDB

            return AlloyDB

        if self == DB.LakebaseVector:
            from .lakebase_vector.lakebase_vector import LakebaseVector

            return LakebaseVector

        if self == DB.AliyunElasticsearch:
            from .aliyun_elasticsearch.aliyun_elasticsearch import AliyunElasticsearch

            return AliyunElasticsearch

        if self == DB.AliyunOpenSearch:
            from .aliyun_opensearch.aliyun_opensearch import AliyunOpenSearch

            return AliyunOpenSearch

        if self == DB.MongoDB:
            from .mongodb.mongodb import MongoDB

            return MongoDB

        if self == DB.OceanBase:
            from .oceanbase.oceanbase import OceanBase

            return OceanBase

        if self == DB.MariaDB:
            from .mariadb.mariadb import MariaDB

            return MariaDB

        if self == DB.TiDB:
            from .tidb.tidb import TiDB

            return TiDB

        if self == DB.CockroachDB:
            from .cockroachdb.cockroachdb import CockroachDB

            return CockroachDB
        if self == DB.Doris:
            from .doris.doris import Doris

            return Doris
        if self == DB.TurboPuffer:
            from .turbopuffer.turbopuffer import TurboPuffer

            return TurboPuffer

        if self == DB.Turso:
            from .turso.turso import Turso

            return Turso

        if self == DB.Test:
            from .test.test import Test

            return Test

        if self == DB.Vespa:
            from .vespa.vespa import Vespa

            return Vespa

        if self == DB.LanceDB:
            from .lancedb.lancedb import LanceDB

            return LanceDB

        if self == DB.S3Vectors:
            from .s3_vectors.s3_vectors import S3Vectors

            return S3Vectors

        if self == DB.Hologres:
            from .hologres.hologres import Hologres

            return Hologres

        if self == DB.TencentElasticsearch:
            from .tencent_elasticsearch.tencent_elasticsearch import TencentElasticsearch

            return TencentElasticsearch

        if self == DB.AliSQL:
            from .alisql.alisql import AliSQL

            return AliSQL

        if self == DB.Endee:
            from .endee.endee import Endee

            return Endee

        if self == DB.Zvec:
            from .zvec.zvec import Zvec

            return Zvec

        if self == DB.Warm:
            from .warm.warm import Warm

            return Warm

        if self == DB.Lindorm:
            from .lindorm.lindorm_search import LindormVector

            return LindormVector

        if self == DB.VectorChord:
            from .vectorchord.vectorchord import VectorChord

            return VectorChord
        if self == DB.PolarDB:
            from .polardb.polardb import PolarDB

            return PolarDB

        if self == DB.Databend:
            from .databend.databend import Databend

            return Databend

        if self == DB.Pinot:
            from .pinot.pinot import Pinot

            return Pinot

        if self == DB.SeekDB:
            from .seekdb.seekdb import SeekDB

            return SeekDB

        if self == DB.VolcMySQL:
            from .volc_mysql.volc_mysql import VolcMySQL

            return VolcMySQL

        if self == DB.Adbpg:
            from .adbpg.adbpg import Adbpg

            return Adbpg

        if self == DB.HouyiDB:
            from .houyidb.houyidb import HouyiDB

            return HouyiDB

        if self == DB.RaBitQLib:
            from .rabitqlib.rabitqlib import RaBitQLib

            return RaBitQLib

        msg = f"Unknown DB: {self.name}"
        raise ValueError(msg)

    @property
    def config_cls(self) -> type[DBConfig]:  # noqa: PLR0911, PLR0912, C901, PLR0915
        """Import while in use"""
        if self == DB.Milvus:
            from .milvus.config import MilvusConfig

            return MilvusConfig

        if self == DB.ZillizCloud:
            from .zilliz_cloud.config import ZillizCloudConfig

            return ZillizCloudConfig

        if self == DB.Pinecone:
            from .pinecone.config import PineconeConfig

            return PineconeConfig

        if self == DB.ElasticCloud:
            from .elastic_cloud.config import ElasticCloudConfig

            return ElasticCloudConfig

        if self == DB.QdrantCloud:
            from .qdrant_cloud.config import QdrantConfig

            return QdrantConfig

        if self == DB.QdrantLocal:
            from .qdrant_local.config import QdrantLocalConfig

            return QdrantLocalConfig

        if self == DB.WeaviateCloud:
            from .weaviate_cloud.config import WeaviateConfig

            return WeaviateConfig

        if self == DB.PgVector:
            from .pgvector.config import PgVectorConfig

            return PgVectorConfig

        if self == DB.PolarDBPG:
            from .polardb_pg.config import PolarDBPgConfig

            return PolarDBPgConfig

        if self == DB.PgVectoRS:
            from .pgvecto_rs.config import PgVectoRSConfig

            return PgVectoRSConfig

        if self == DB.PgVectorScale:
            from .pgvectorscale.config import PgVectorScaleConfig

            return PgVectorScaleConfig

        if self == DB.PgDiskANN:
            from .pgdiskann.config import PgDiskANNConfig

            return PgDiskANNConfig

        if self == DB.PgSVS:
            from .pgsvs.config import PgSVSConfig

            return PgSVSConfig

        if self == DB.Redis:
            from .redis.config import RedisConfig

            return RedisConfig

        if self == DB.Valkey:
            from .valkey.config import ValkeyConfig

            return ValkeyConfig

        if self == DB.MemoryDB:
            from .memorydb.config import MemoryDBConfig

            return MemoryDBConfig

        if self == DB.KiviDB:
            from .kividb.config import KiviDBConfig

            return KiviDBConfig

        if self == DB.Chroma:
            from .chroma.config import ChromaConfig

            return ChromaConfig

        if self == DB.AWSOpenSearch:
            from .aws_opensearch.config import AWSOpenSearchConfig

            return AWSOpenSearchConfig

        if self == DB.OSSOpenSearch:
            from .oss_opensearch.config import OSSOpenSearchConfig

            return OSSOpenSearchConfig

        if self == DB.Clickhouse:
            from .clickhouse.config import ClickhouseConfig

            return ClickhouseConfig

        if self == DB.AlloyDB:
            from .alloydb.config import AlloyDBConfig

            return AlloyDBConfig

        if self == DB.LakebaseVector:
            from .lakebase_vector.config import LakebaseVectorConfig

            return LakebaseVectorConfig

        if self == DB.AliyunElasticsearch:
            from .aliyun_elasticsearch.config import AliyunElasticsearchConfig

            return AliyunElasticsearchConfig

        if self == DB.AliyunOpenSearch:
            from .aliyun_opensearch.config import AliyunOpenSearchConfig

            return AliyunOpenSearchConfig

        if self == DB.MongoDB:
            from .mongodb.config import MongoDBConfig

            return MongoDBConfig

        if self == DB.OceanBase:
            from .oceanbase.config import OceanBaseConfig

            return OceanBaseConfig

        if self == DB.MariaDB:
            from .mariadb.config import MariaDBConfig

            return MariaDBConfig

        if self == DB.TiDB:
            from .tidb.config import TiDBConfig

            return TiDBConfig

        if self == DB.CockroachDB:
            from .cockroachdb.config import CockroachDBConfig

            return CockroachDBConfig
        if self == DB.Doris:
            from .doris.config import DorisConfig

            return DorisConfig
        if self == DB.TurboPuffer:
            from .turbopuffer.config import TurboPufferConfig

            return TurboPufferConfig

        if self == DB.Turso:
            from .turso.config import TursoConfig

            return TursoConfig

        if self == DB.Test:
            from .test.config import TestConfig

            return TestConfig

        if self == DB.Vespa:
            from .vespa.config import VespaConfig

            return VespaConfig

        if self == DB.LanceDB:
            from .lancedb.config import LanceDBConfig

            return LanceDBConfig

        if self == DB.S3Vectors:
            from .s3_vectors.config import S3VectorsConfig

            return S3VectorsConfig

        if self == DB.Hologres:
            from .hologres.config import HologresConfig

            return HologresConfig

        if self == DB.TencentElasticsearch:
            from .tencent_elasticsearch.config import TencentElasticsearchConfig

            return TencentElasticsearchConfig

        if self == DB.AliSQL:
            from .alisql.config import AliSQLConfig

            return AliSQLConfig

        if self == DB.Endee:
            from .endee.config import EndeeConfig

            return EndeeConfig

        if self == DB.Zvec:
            from .zvec.config import ZvecConfig

            return ZvecConfig

        if self == DB.Warm:
            from .warm.config import WarmConfig

            return WarmConfig

        if self == DB.Lindorm:
            from .lindorm.config import LindormConfig

            return LindormConfig

        if self == DB.VectorChord:
            from .vectorchord.config import VectorChordConfig

            return VectorChordConfig
        if self == DB.PolarDB:
            from .polardb.config import PolarDBConfig

            return PolarDBConfig

        if self == DB.Pinot:
            from .pinot.config import PinotConfig

            return PinotConfig

        if self == DB.SeekDB:
            from .seekdb.config import SeekDBConfig

            return SeekDBConfig

        if self == DB.VolcMySQL:
            from .volc_mysql.config import VolcMySQLConfig

            return VolcMySQLConfig

        if self == DB.Adbpg:
            from .adbpg.config import AdbpgConfig

            return AdbpgConfig

        if self == DB.HouyiDB:
            from .houyidb.config import HouyiDBConfig

            return HouyiDBConfig

        if self == DB.RaBitQLib:
            from .rabitqlib.config import RaBitQLibConfig

            return RaBitQLibConfig

        if self == DB.Databend:
            from .databend.config import DatabendConfig

            return DatabendConfig

        msg = f"Unknown DB: {self.name}"
        raise ValueError(msg)

    def case_config_cls(  # noqa: C901, PLR0911, PLR0912, PLR0915
        self,
        index_type: IndexType | None = None,
    ) -> type[DBCaseConfig]:
        if self == DB.Milvus:
            from .milvus.config import _milvus_case_config

            return _milvus_case_config.get(index_type)

        if self == DB.ZillizCloud:
            if index_type == IndexType.FTS:
                from .zilliz_cloud.config import ZillizCloudFtsConfig

                return ZillizCloudFtsConfig
            from .zilliz_cloud.config import AutoIndexConfig

            return AutoIndexConfig

        if self == DB.ElasticCloud:
            if index_type == IndexType.FTS:
                from .elastic_cloud.config import ElasticCloudFtsConfig

                return ElasticCloudFtsConfig
            from .elastic_cloud.config import ElasticCloudIndexConfig

            return ElasticCloudIndexConfig

        if self == DB.QdrantCloud:
            from .qdrant_cloud.config import QdrantIndexConfig

            return QdrantIndexConfig

        if self == DB.QdrantLocal:
            from .qdrant_local.config import QdrantLocalIndexConfig

            return QdrantLocalIndexConfig

        if self == DB.WeaviateCloud:
            from .weaviate_cloud.config import WeaviateIndexConfig

            return WeaviateIndexConfig

        if self == DB.PgVector:
            from .pgvector.config import _pgvector_case_config

            return _pgvector_case_config.get(index_type)

        if self == DB.PolarDBPG:
            from .polardb_pg.config import _polardb_pg_case_config

            return _polardb_pg_case_config.get(index_type)

        if self == DB.PgVectoRS:
            from .pgvecto_rs.config import _pgvecto_rs_case_config

            return _pgvecto_rs_case_config.get(index_type)

        if self == DB.AWSOpenSearch:
            from .aws_opensearch.config import AWSOpenSearchIndexConfig

            return AWSOpenSearchIndexConfig

        if self == DB.OSSOpenSearch:
            if index_type == IndexType.FTS:
                from .oss_opensearch.config import OSSOpenSearchFtsConfig

                return OSSOpenSearchFtsConfig
            from .oss_opensearch.config import OSSOpenSearchIndexConfig

            return OSSOpenSearchIndexConfig

        if self == DB.Clickhouse:
            from .clickhouse.config import ClickhouseHNSWConfig

            return ClickhouseHNSWConfig

        if self == DB.PgVectorScale:
            from .pgvectorscale.config import _pgvectorscale_case_config

            return _pgvectorscale_case_config.get(index_type)

        if self == DB.PgDiskANN:
            from .pgdiskann.config import _pgdiskann_case_config

            return _pgdiskann_case_config.get(index_type)

        if self == DB.PgSVS:
            from .pgsvs.config import _pgsvs_case_config

            return _pgsvs_case_config.get(index_type)

        if self == DB.AlloyDB:
            from .alloydb.config import _alloydb_case_config

            return _alloydb_case_config.get(index_type)

        if self == DB.LakebaseVector:
            from .lakebase_vector.config import _lakebase_search_case_config

            return _lakebase_search_case_config.get(index_type)

        if self == DB.AliyunElasticsearch:
            from .elastic_cloud.config import ElasticCloudIndexConfig

            return ElasticCloudIndexConfig

        if self == DB.AliyunOpenSearch:
            from .aliyun_opensearch.config import AliyunOpenSearchIndexConfig

            return AliyunOpenSearchIndexConfig

        if self == DB.MongoDB:
            from .mongodb.config import MongoDBIndexConfig

            return MongoDBIndexConfig

        if self == DB.OceanBase:
            from .oceanbase.config import _oceanbase_case_config

            return _oceanbase_case_config.get(index_type)

        if self == DB.MariaDB:
            from .mariadb.config import _mariadb_case_config

            return _mariadb_case_config.get(index_type)

        if self == DB.TiDB:
            from .tidb.config import TiDBIndexConfig

            return TiDBIndexConfig

        if self == DB.CockroachDB:
            from .cockroachdb.config import _cockroachdb_case_config

            return _cockroachdb_case_config.get(index_type)

        if self == DB.Vespa:
            if index_type == IndexType.FTS:
                from .vespa.config import VespaFtsConfig

                return VespaFtsConfig
            from .vespa.config import VespaHNSWConfig

            return VespaHNSWConfig

        if self == DB.LanceDB:
            from .lancedb.config import _lancedb_case_config

            return _lancedb_case_config.get(index_type)

        if self == DB.S3Vectors:
            from .s3_vectors.config import S3VectorsIndexConfig

            return S3VectorsIndexConfig
        if self == DB.Hologres:
            from .hologres.config import HologresIndexConfig

            return HologresIndexConfig

        if self == DB.Zvec:
            from .zvec.config import ZvecDiskANNIndexConfig, ZvecHNSWIndexConfig

            if index_type == IndexType.DISKANN:
                return ZvecDiskANNIndexConfig
            return ZvecHNSWIndexConfig

        if self == DB.Warm:
            from .warm.config import WarmIndexConfig

            return WarmIndexConfig

        if self == DB.TencentElasticsearch:
            from .tencent_elasticsearch.config import TencentElasticsearchIndexConfig

            return TencentElasticsearchIndexConfig

        if self == DB.AliSQL:
            from .alisql.alisql import AliSQLIndexConfig

            return AliSQLIndexConfig

        if self == DB.PolarDB:
            from .polardb.config import _polardb_case_config

            return _polardb_case_config.get(index_type)

        if self == DB.Doris:
            from .doris.config import DorisCaseConfig

            return DorisCaseConfig

        if self == DB.TurboPuffer:
            if index_type == IndexType.FTS:
                from .turbopuffer.config import TurboPufferFtsConfig

                return TurboPufferFtsConfig
            from .turbopuffer.config import TurboPufferIndexConfig

            return TurboPufferIndexConfig

        if self == DB.Turso:
            from .turso.config import TursoIndexConfig

            return TursoIndexConfig

        if self == DB.Chroma:
            from .chroma.config import ChromaIndexConfig

            return ChromaIndexConfig

        if self == DB.Lindorm:
            from .lindorm.config import _lindorm_vector_case_config

            return _lindorm_vector_case_config.get(index_type)

        if self == DB.VectorChord:
            from .vectorchord.config import _vectorchord_case_config

            return _vectorchord_case_config.get(index_type)

        if self == DB.Pinot:
            from .pinot.config import PinotHNSWConfig, PinotIVFFlatConfig, PinotIVFPQConfig

            return {
                IndexType.HNSW: PinotHNSWConfig,
                IndexType.IVFFlat: PinotIVFFlatConfig,
                IndexType.IVFPQ: PinotIVFPQConfig,
            }.get(index_type, PinotHNSWConfig)

        if self == DB.SeekDB:
            from .seekdb.config import _seekdb_case_config

            return _seekdb_case_config.get(index_type)

        if self == DB.VolcMySQL:
            from .volc_mysql.config import _volcmysql_case_config

            return _volcmysql_case_config.get(index_type)

        if self == DB.Adbpg:
            from .adbpg.config import AdbpgIndexConfig

            return AdbpgIndexConfig

        if self == DB.Valkey:
            from .valkey.config import ValkeyHNSWConfig

            return ValkeyHNSWConfig

        if self == DB.KiviDB:
            from .kividb.config import KiviDBHNSWConfig, _kividb_case_config

            return _kividb_case_config.get(index_type, KiviDBHNSWConfig)

        if self == DB.HouyiDB:
            from .houyidb.config import HouyiDBIndexConfig

            return HouyiDBIndexConfig

        if self == DB.RaBitQLib:
            from .rabitqlib.config import RaBitQLibHNSWConfig, _rabitqlib_case_config

            return _rabitqlib_case_config.get(index_type, RaBitQLibHNSWConfig)

        if self == DB.Databend:
            from .databend.config import DatabendIndexConfig

            return DatabendIndexConfig

        # DB.Pinecone, DB.Redis
        return EmptyDBCaseConfig


__all__ = [
    "DB",
    "DBCaseConfig",
    "DBConfig",
    "EmptyDBCaseConfig",
    "IndexType",
    "MetricType",
    "VectorDB",
]
