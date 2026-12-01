from typing import get_type_hints

from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import IndexType
from vectordb_bench.backend.clients.elastic_cloud.config import ElasticCloudFtsConfig, ElasticCloudIndexConfig
from vectordb_bench.backend.clients.milvus.config import MilvusFtsConfig
from vectordb_bench.backend.clients.vespa.config import VespaFtsConfig, VespaHNSWConfig
from vectordb_bench.backend.dataset import FtsDatasetWithSizeType
from vectordb_bench.cli.cli import CommonTypedDict, get_custom_case_config, select_cli_db_case_config


def test_common_cli_exposes_optional_fts_bm25_overrides():
    hints = get_type_hints(CommonTypedDict, include_extras=True)

    assert "bm25_k1" in hints
    assert "bm25_b" in hints
    assert "fts_filter_rate" in hints
    assert "fts_filter_id_distribution" not in hints


def test_cli_builds_fts_filter_case_config():
    custom_case = get_custom_case_config(
        {
            "case_type": "FTSBm25Performance",
            "dataset_with_size_type": FtsDatasetWithSizeType.MSMarcoLarge.value,
            "payload_profile": "ids_only",
            "fts_filter_rate": 0.95,
        }
    )

    assert custom_case == {
        "dataset_with_size_type": FtsDatasetWithSizeType.MSMarcoLarge.value,
        "payload_profile": "ids_only",
        "filter_rate": 0.95,
    }


def test_cli_applies_bm25_overrides_to_existing_fts_config():
    config = MilvusFtsConfig(drop_ratio_search=0.1)

    selected = select_cli_db_case_config(
        DB.Milvus,
        config,
        "FTSBm25Performance",
        {"bm25_k1": 1.4, "bm25_b": 0.6},
    )

    assert isinstance(selected, MilvusFtsConfig)
    assert selected.bm25_k1 == 1.4
    assert selected.bm25_b == 0.6
    assert selected.drop_ratio_search == 0.1
    assert selected.sparse_index_param()["params"] == {
        "inverted_index_algo": "DAAT_MAXSCORE",
        "bm25_k1": 1.4,
        "bm25_b": 0.6,
    }


def test_cli_applies_bm25_overrides_after_routing_vector_config_to_fts():
    selected = select_cli_db_case_config(
        DB.ElasticCloud,
        ElasticCloudIndexConfig(index=IndexType.ES_HNSW, number_of_shards=3),
        "FTSBm25Performance",
        {"bm25_k1": 1.7, "bm25_b": 0.2},
    )

    assert isinstance(selected, ElasticCloudFtsConfig)
    assert selected.number_of_shards == 3
    assert selected.bm25_k1 == 1.7
    assert selected.bm25_b == 0.2
    assert selected.index_param()["properties"]["text"]["similarity"] == "vdbbench_bm25"
    assert selected.similarity_settings() == {
        "similarity": {
            "vdbbench_bm25": {
                "type": "BM25",
                "k1": 1.7,
                "b": 0.2,
            }
        }
    }


def test_cli_preserves_milvus_force_merge_options_when_routing_vector_config_to_fts():
    from vectordb_bench.backend.clients.milvus.config import MilvusIndexConfig

    selected = select_cli_db_case_config(
        DB.Milvus,
        MilvusIndexConfig(
            index=IndexType.HNSW,
            force_merge_enabled=False,
            force_merge_target_size_mb=512,
        ),
        "FTSBm25Performance",
        {},
    )

    assert isinstance(selected, MilvusFtsConfig)
    assert selected.force_merge_enabled is False
    assert selected.force_merge_target_size_mb == 512


def test_cli_leaves_fts_bm25_defaults_when_options_are_omitted():
    selected = select_cli_db_case_config(
        DB.Vespa,
        VespaHNSWConfig(),
        "FTSBm25Performance",
        {"bm25_k1": None, "bm25_b": None},
    )

    assert isinstance(selected, VespaFtsConfig)
    assert selected.bm25_k1 is None
    assert selected.bm25_b is None
    assert selected.rank_properties() == []


def test_elastic_cloud_cli_and_client_honor_index_name(monkeypatch):
    import sys
    import types
    from click.testing import CliRunner
    from vectordb_bench.backend.clients.elastic_cloud import cli as es_cli
    from vectordb_bench.backend.clients.elastic_cloud.config import ElasticCloudFtsConfig

    captured = {}
    monkeypatch.setattr(es_cli, "run", lambda **kwargs: captured.update(kwargs))
    result = CliRunner().invoke(
        es_cli.ElasticCloudHNSW,
        ["--host", "localhost", "--password", "", "--index-name", "msmarco_8_8m", "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    db_dict = captured["db_config"].to_dict()
    assert db_dict["index_name"] == "msmarco_8_8m"

    seen_client_kwargs = {}
    fake_es = types.SimpleNamespace(
        Elasticsearch=lambda **kwargs: seen_client_kwargs.update(kwargs) or types.SimpleNamespace(),
        helpers=types.SimpleNamespace(bulk=lambda *args, **kwargs: None),
    )
    monkeypatch.setitem(sys.modules, "elasticsearch", fake_es)
    monkeypatch.setitem(sys.modules, "elasticsearch.helpers", fake_es.helpers)
    from vectordb_bench.backend.clients.elastic_cloud.elastic_cloud import ElasticCloud

    client = ElasticCloud(dim=0, db_config=db_dict, db_case_config=ElasticCloudFtsConfig(), drop_old=False)
    assert client.indice == "msmarco_8_8m"
    assert "index_name" not in seen_client_kwargs
