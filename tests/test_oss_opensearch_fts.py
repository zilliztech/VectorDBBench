# ruff: noqa: E402

import pickle
import sys
import types

import pytest
from click.testing import CliRunner
from packaging.version import Version


class _FakeOpenSearch:
    pass


sys.modules.setdefault("opensearchpy", types.SimpleNamespace(OpenSearch=_FakeOpenSearch))

from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import IndexType
from vectordb_bench.backend.clients.elastic_cloud.config import ElasticCloudFtsConfig
from vectordb_bench.backend.clients.oss_opensearch import cli as oss_opensearch_cli
from vectordb_bench.backend.clients.oss_opensearch.config import OSSOpenSearchFtsConfig, OSSOpenSearchIndexConfig
from vectordb_bench.backend.clients.oss_opensearch.oss_opensearch import OSSOpenSearch, OpenSearchError
from vectordb_bench.backend.filter import NewIntFilter
from vectordb_bench.backend.payload import PayloadProfile
from vectordb_bench.cli.cli import select_cli_db_case_config


def make_fts_db():
    db = OSSOpenSearch.__new__(OSSOpenSearch)
    db.index_name = "idx"
    db.id_col_name = "doc_id"
    db.text_col_name = "text"
    db.filter_id_col_name = "filter_id"
    db.filter = None
    db._is_fts = True
    db.client = object()
    return db


def test_oss_opensearch_fts_config_defaults():
    config = OSSOpenSearchFtsConfig()

    assert config.index_param() == ElasticCloudFtsConfig().index_param()
    assert config.index_param()["properties"]["doc_id"] == {"type": "keyword"}
    assert config.index_param()["properties"]["filter_id"] == {"type": "long"}
    assert config.index_param()["properties"]["text"] == {"type": "text"}
    assert config.search_param() == {}


def test_oss_opensearch_cli_propagates_metric_type(monkeypatch):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(oss_opensearch_cli, "run", fake_run)
    result = CliRunner().invoke(
        oss_opensearch_cli.OSSOpenSearch,
        [
            "--host",
            "localhost",
            "--metric-type",
            "cosine",
            "--m",
            "16",
            "--ef-construction",
            "256",
            "--ef-search",
            "100",
            "--case-type",
            "Performance768D1M",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["db_case_config"].metric_type_name == "cosine"
    assert captured["db_case_config"].knn_derived_source_enabled is False


@pytest.mark.parametrize(
    ("flag", "expected"),
    [("--knn-derived-source-enabled", True), ("--no-knn-derived-source-enabled", False)],
)
def test_oss_opensearch_cli_propagates_knn_derived_source_enabled(
    monkeypatch: pytest.MonkeyPatch, flag: str, expected: bool
):
    captured = {}
    monkeypatch.setattr(oss_opensearch_cli, "run", lambda **kwargs: captured.update(kwargs))
    result = CliRunner().invoke(
        oss_opensearch_cli.OSSOpenSearch,
        ["--host", "localhost", "--m", "30", "--ef-construction", "360", "--ef-search", "100", flag, "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    assert captured["db_case_config"].knn_derived_source_enabled is expected


def test_oss_opensearch_fts_config_supports_bm25_similarity():
    config = OSSOpenSearchFtsConfig(bm25_k1=1.2, bm25_b=0.75)
    elastic_config = ElasticCloudFtsConfig(bm25_k1=1.2, bm25_b=0.75)

    assert config.similarity_settings() == elastic_config.similarity_settings()
    assert config.index_param()["properties"]["text"]["similarity"] == "vdbbench_bm25"
    assert config.similarity_settings() == {
        "similarity": {
            "vdbbench_bm25": {
                "type": "BM25",
                "k1": 1.2,
                "b": 0.75,
            }
        }
    }


def test_oss_opensearch_declares_full_text_support():
    assert OSSOpenSearch.supports_full_text_search() is True
    assert DB.OSSOpenSearch.case_config_cls(IndexType.FTS) is OSSOpenSearchFtsConfig


def test_oss_opensearch_fts_cli_does_not_require_vector_index_options(monkeypatch: pytest.MonkeyPatch):
    captured = {}
    monkeypatch.setattr(oss_opensearch_cli, "run", lambda **kwargs: captured.update(kwargs))

    result = CliRunner().invoke(
        oss_opensearch_cli.OSSOpenSearch,
        ["--host", "localhost", "--case-type", "FTSBm25Performance", "--dry-run"],
    )

    assert result.exit_code == 0, result.output
    assert isinstance(captured["db_case_config"], OSSOpenSearchFtsConfig)


def test_oss_opensearch_fts_cli_uses_single_node_defaults_and_force_merge_flag(monkeypatch: pytest.MonkeyPatch):
    captured = {}
    monkeypatch.setattr(oss_opensearch_cli, "run", lambda **kwargs: captured.update(kwargs))

    result = CliRunner().invoke(
        oss_opensearch_cli.OSSOpenSearch,
        [
            "--host",
            "localhost",
            "--case-type",
            "FTSBm25Performance",
            "--force-merge-enabled",
            "false",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["db_case_config"].number_of_replicas == 0
    assert captured["db_case_config"].force_merge_enabled is False


def test_oss_opensearch_generic_fts_routing_preserves_force_merge():
    selected = select_cli_db_case_config(
        DB.OSSOpenSearch,
        OSSOpenSearchIndexConfig(force_merge_enabled=False),
        "FTSBm25Performance",
    )

    assert isinstance(selected, OSSOpenSearchFtsConfig)
    assert selected.force_merge_enabled is False


def test_oss_opensearch_green_health_wait_is_bounded_and_diagnostic():
    db = make_fts_db()
    db.case_config = OSSOpenSearchFtsConfig(number_of_replicas=1)
    calls = {}

    class Cluster:
        def health(self, **kwargs):
            calls.update(kwargs)
            return {
                "status": "yellow",
                "timed_out": True,
                "unassigned_shards": 1,
                "number_of_nodes": 1,
            }

    db.client = types.SimpleNamespace(cluster=Cluster())

    with pytest.raises(OpenSearchError, match="configured_replicas=1.*unassigned_shards=1.*number_of_nodes=1"):
        db._wait_till_green()

    assert calls == {
        "index": "idx",
        "wait_for_status": "green",
        "timeout": "30m",
        "request_timeout": 1860,
    }


def test_oss_opensearch_create_index_fts_uses_text_mappings_and_settings():
    db = OSSOpenSearch.__new__(OSSOpenSearch)
    db._is_fts = True
    db.case_config = OSSOpenSearchFtsConfig(
        number_of_shards=2,
        number_of_replicas=1,
        refresh_interval="10s",
    )
    db.index_name = "idx"
    calls = {}

    class Indices:
        def create(self, **kwargs):
            calls.update(kwargs)

    class Client:
        indices = Indices()

    db._create_index(Client())

    assert calls == {
        "index": "idx",
        "body": {
            "settings": {
                "index": {
                    "number_of_shards": 2,
                    "number_of_replicas": 1,
                    "refresh_interval": "10s",
                }
            },
            "mappings": {
                "properties": {
                    "doc_id": {"type": "keyword"},
                    "filter_id": {"type": "long"},
                    "text": {"type": "text"},
                }
            },
        },
    }


def test_oss_opensearch_insert_documents_builds_bulk_body():
    db = make_fts_db()
    captured = {}

    class Client:
        def bulk(self, **kwargs):
            captured.update(kwargs)
            return {"errors": False}

    db.client = Client()

    assert db.insert_documents(["alpha", "beta"], ["d1", "d2"], filter_ids=[0, 7]) == (2, None)
    assert captured["body"] == [
        {"index": {"_index": "idx", "_id": "d1"}},
        {"doc_id": "d1", "text": "alpha", "filter_id": 0},
        {"index": {"_index": "idx", "_id": "d2"}},
        {"doc_id": "d2", "text": "beta", "filter_id": 7},
    ]


def test_oss_opensearch_insert_documents_reports_partial_bulk_failure():
    db = make_fts_db()

    class Client:
        def bulk(self, **kwargs):
            return {
                "errors": True,
                "items": [
                    {"index": {"_id": "d1", "status": 201}},
                    {
                        "index": {
                            "_id": "d2",
                            "status": 429,
                            "error": {
                                "type": "rejected_execution_exception",
                                "reason": "indexing queue is full",
                            },
                        }
                    },
                ],
            }

    db.client = Client()

    insert_count, error = db.insert_documents(["alpha", "beta"], ["d1", "d2"])

    assert insert_count == 1
    assert isinstance(error, RuntimeError)
    assert "failed for 1/2 documents" in str(error)
    assert "successful=1" in str(error)
    assert "id=d2" in str(error)
    assert "rejected_execution_exception: indexing queue is full" in str(error)


def test_oss_opensearch_insert_documents_rejects_malformed_bulk_error_response():
    db = make_fts_db()

    class Client:
        def bulk(self, **kwargs):
            return {"errors": True}

    db.client = Client()

    insert_count, error = db.insert_documents(["alpha"], ["d1"])

    assert insert_count == 0
    assert isinstance(error, RuntimeError)
    assert str(error) == "OpenSearch FTS bulk response reported errors without an items list"


def test_oss_opensearch_insert_documents_validates_lengths():
    db = make_fts_db()

    class Client:
        def bulk(self, **kwargs):
            raise AssertionError("bulk should not be called")

    db.client = Client()

    with pytest.raises(ValueError, match=r"Mismatch between texts .* and doc_ids .* lengths"):
        db.insert_documents(["alpha", "beta"], ["d1"])


def test_oss_opensearch_search_documents_builds_match_query():
    db = make_fts_db()
    calls = {}

    class Client:
        def search(self, **kwargs):
            calls.update(kwargs)
            return {"hits": {"hits": [{"fields": {"doc_id": ["d1"]}}]}}

    db.client = Client()

    assert db.search_documents("hello world", k=3) == ["d1"]
    assert calls["index"] == "idx"
    assert calls["body"] == {"query": {"match": {"text": "hello world"}}}
    assert calls["size"] == 3
    assert calls["stored_fields"] == "_none_"
    assert calls["filter_path"] == ["hits.hits._id", "hits.hits.fields.doc_id"]


def test_oss_opensearch_search_documents_applies_fts_filter():
    db = make_fts_db()
    calls = {}

    class Client:
        def search(self, **kwargs):
            calls.update(kwargs)
            return {"hits": {"hits": [{"fields": {"doc_id": ["d1"]}}]}}

    db.client = Client()
    db.prepare_filter(NewIntFilter(filter_rate=0.5, int_field="filter_id", int_value=10))

    assert db.search_documents("hello world", k=3) == ["d1"]
    assert calls["body"] == {
        "query": {
            "bool": {
                "must": {"match": {"text": "hello world"}},
                "filter": {"range": {"filter_id": {"gte": 10}}},
            }
        }
    }


def test_oss_opensearch_search_documents_requests_text_payload():
    db = make_fts_db()
    calls = {}

    class Client:
        def search(self, **kwargs):
            calls.update(kwargs)
            return {"hits": {"hits": [{"_id": "d1", "_source": {"text": "hello"}}]}}

    db.client = Client()

    assert db.search_documents("hello world", k=3, payload_profile=PayloadProfile.TEXT) == ["d1"]
    assert calls["_source"] == ["text"]
    assert "stored_fields" not in calls
    assert calls["filter_path"] == [
        "hits.hits._id",
        "hits.hits.fields.doc_id",
        "hits.hits._source.text",
    ]


def test_oss_opensearch_document_methods_guard_non_fts_mode():
    db = OSSOpenSearch.__new__(OSSOpenSearch)
    db._is_fts = False
    db.client = object()

    with pytest.raises(RuntimeError, match="OSSOpenSearch full-text insert requires OSSOpenSearchFtsConfig"):
        db.insert_documents(["alpha"], ["d1"])

    with pytest.raises(RuntimeError, match="OSSOpenSearch full-text search requires OSSOpenSearchFtsConfig"):
        db.search_documents("alpha")


@pytest.mark.parametrize(
    ("version_str", "expect_method_params"),
    [("2.11.1", False), ("2.16.0", True), ("3.0.0", True)],
)
def test_oss_opensearch_search_embedding_gates_method_parameters_by_version(
    version_str: str, expect_method_params: bool
):
    db = OSSOpenSearch.__new__(OSSOpenSearch)
    db.index_name = "cohere_10m"
    db.id_col_name = "_id"
    db.vector_col_name = "embedding"
    db.filter = None
    db.routing_key = None
    db.case_config = OSSOpenSearchIndexConfig(efSearch=150)
    calls = {}

    class Client:
        def info(self):
            return {"version": {"number": version_str}}

        def search(self, **kwargs):
            calls.update(kwargs)
            return {"took": 1, "_shards": {}, "hits": {"total": 1, "hits": [{"_id": "42"}]}}

    db.client = Client()
    assert db.search_embedding([0.1, 0.2], k=5) == [42]
    knn_clause = calls["body"]["query"]["knn"]["embedding"]
    if expect_method_params:
        assert knn_clause["method_parameters"] == {"ef_search": 150}
    else:
        assert "method_parameters" not in knn_clause


@pytest.mark.parametrize(
    ("version_str", "expect_threshold_setting"),
    [("2.11.1", False), ("3.0.0", True)],
)
def test_oss_opensearch_force_merge_gates_approximate_threshold_by_version(
    monkeypatch: pytest.MonkeyPatch, version_str: str, expect_threshold_setting: bool
):
    db = OSSOpenSearch.__new__(OSSOpenSearch)
    db.index_name = "cohere_10m"
    db.case_config = OSSOpenSearchIndexConfig(number_of_segments=1, index_thread_qty_during_force_merge=4)
    index_settings_calls = []

    class Indices:
        def put_settings(self, **kwargs):
            index_settings_calls.append(kwargs)
            return {"acknowledged": True}

    class Cluster:
        def put_settings(self, **kwargs):
            return {"acknowledged": True}

    class Tasks:
        def get(self, **kwargs):
            return {"completed": True}

    class Transport:
        def perform_request(self, method: str, path: str):
            return {"task": "t1"}

    db.client = types.SimpleNamespace(
        info=lambda: {"version": {"number": version_str}},
        indices=Indices(),
        cluster=Cluster(),
        tasks=Tasks(),
        transport=Transport(),
    )
    monkeypatch.setattr("vectordb_bench.backend.clients.oss_opensearch.oss_opensearch.time.sleep", lambda *_: None)
    db._do_force_merge()
    if expect_threshold_setting:
        assert any("knn.advanced.approximate_threshold" in call["body"]["index"] for call in index_settings_calls)
    else:
        assert index_settings_calls == []


def test_oss_opensearch_int_id_col_name_bulk_and_cli(monkeypatch: pytest.MonkeyPatch):
    captured = {}
    monkeypatch.setattr(oss_opensearch_cli, "run", lambda **kwargs: captured.update(kwargs))
    result = CliRunner().invoke(
        oss_opensearch_cli.OSSOpenSearch,
        [
            "--host",
            "localhost",
            "--m",
            "30",
            "--ef-construction",
            "360",
            "--ef-search",
            "100",
            "--index-name",
            "cohere_10m_filtered",
            "--id-col-name",
            "id",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    db_dict = captured["db_config"].to_dict()
    assert db_dict["index_name"] == "cohere_10m_filtered"
    assert db_dict["id_col_name"] == "id"

    db = OSSOpenSearch.__new__(OSSOpenSearch)
    db.index_name = "cohere_10m_filtered"
    db.id_col_name = "id"
    db.vector_col_name = "embedding"
    db.label_col_name = "label"
    db.with_scalar_labels = False
    db.case_config = OSSOpenSearchIndexConfig()
    bulk_body = db._get_bulk_manager(object()).prepare_bulk_data(
        [[0.1, 0.2]], [9000001], None, "id", "embedding", "label", False
    )
    assert bulk_body == [
        {"index": {"_index": "cohere_10m_filtered", "_id": 9000001}},
        {"embedding": [0.1, 0.2], "id": 9000001},
    ]


@pytest.mark.parametrize(
    ("version_str", "force_merge_enabled", "expected"),
    [("3.0.0", True, "-1"), ("3.0.0", False, "0"), ("2.11.1", False, None)],
)
def test_oss_opensearch_approximate_threshold_matches_force_merge(
    version_str: str, force_merge_enabled: bool, expected: str | None
):
    db = OSSOpenSearch.__new__(OSSOpenSearch)
    db.case_config = OSSOpenSearchIndexConfig(force_merge_enabled=force_merge_enabled)
    settings = db._get_version_specific_settings(Version(version_str))
    if expected is None:
        assert "knn.advanced.approximate_threshold" not in settings
    else:
        assert settings["knn.advanced.approximate_threshold"] == expected


@pytest.mark.parametrize("drop_old", [True, False])
def test_oss_opensearch_caches_cluster_version_before_search(monkeypatch: pytest.MonkeyPatch, drop_old: bool):
    info_calls = 0

    def fake_info():
        nonlocal info_calls
        info_calls += 1
        return {"version": {"number": "2.16.0"}}

    fake_client = types.SimpleNamespace(
        info=fake_info,
        indices=types.SimpleNamespace(
            exists=lambda **_: True,
            delete=lambda **_: {"acknowledged": True},
            create=lambda **_: {"acknowledged": True},
            get_settings=lambda **_: {"idx": {"settings": {"index": {"knn.algo_param": {"ef_search": "150"}}}}},
            put_settings=lambda **_: {"acknowledged": True},
        ),
        cluster=types.SimpleNamespace(put_settings=lambda **_: {"acknowledged": True}),
        transport=types.SimpleNamespace(perform_request=lambda *_args: {"acknowledged": True}),
        search=lambda **_: {"took": 1, "_shards": {}, "hits": {"total": 1, "hits": [{"_id": "42"}]}},
    )
    monkeypatch.setattr(
        "vectordb_bench.backend.clients.oss_opensearch.oss_opensearch.OpenSearch", lambda **_: fake_client
    )

    db = OSSOpenSearch(
        dim=2,
        db_config={"host": "localhost", "port": 9200, "index_name": "idx"},
        db_case_config=OSSOpenSearchIndexConfig(metric_type_name="l2", efSearch=150),
        drop_old=drop_old,
    )
    assert info_calls == 1
    assert db._cluster_version == Version("2.16.0")

    worker_db = pickle.loads(pickle.dumps(db))  # noqa: S301
    worker_db.client = fake_client
    assert worker_db.search_embedding([0.1, 0.2], k=5) == [42]
    assert info_calls == 1
