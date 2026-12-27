import json
import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from vectordb_bench import config
from vectordb_bench.backend.clients import DB, IndexType
from vectordb_bench.backend.clients.api import EmptyDBCaseConfig
from vectordb_bench.backend.payload import PayloadProfile
from vectordb_bench.models import CaseConfig, CaseResult, CaseType, Metric, TaskConfig, TestResult
from vectordb_bench.restful.format_res import format_results
from vectordb_bench.results import getLeaderboardDataV2

log = logging.getLogger("vectordb_bench")


def test_performance_case_config_applies_top_level_payload_without_mutating_custom_case():
    custom_case = {}
    case_config = CaseConfig(
        case_id=CaseType.Performance768D100M,
        custom_case=custom_case,
        payload_profile=PayloadProfile.VECTOR,
    )

    assert case_config.case.payload_profile == PayloadProfile.VECTOR
    assert custom_case == {}


def test_performance_case_config_payload_round_trip_and_hash_identity():
    ids_only = CaseConfig(
        case_id=CaseType.Performance768D100M,
        payload_profile=PayloadProfile.IDS_ONLY,
    )
    vector = CaseConfig(
        case_id=CaseType.Performance768D100M,
        payload_profile=PayloadProfile.VECTOR,
    )

    restored = CaseConfig.model_validate(vector.model_dump(mode="json"))

    assert restored.payload_profile == PayloadProfile.VECTOR
    assert restored.case.payload_profile == PayloadProfile.VECTOR
    assert hash(ids_only) != hash(vector)


def test_case_config_rejects_payload_for_non_performance_case():
    with pytest.raises(ValidationError, match="only supported for PerformanceCase"):
        CaseConfig(
            case_id=CaseType.CapacityDim128,
            payload_profile=PayloadProfile.VECTOR,
        )


@pytest.fixture
def result_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    # Exercise the bundled formats without reading or overwriting a user's runs.
    source = Path(__file__).resolve().parents[1] / "vectordb_bench" / "results"
    files = sorted(source.rglob("result*.json"))
    assert files
    monkeypatch.setattr(config, "RESULTS_LOCAL_DIR", tmp_path)
    return files


class TestModels:
    @pytest.mark.skip("runs locally")
    def test_test_result(self):
        result = CaseResult(
            task_config=TaskConfig(
                db=DB.Milvus,
                db_config=DB.Milvus.config(),
                db_case_config=DB.Milvus.case_config_cls(index=IndexType.Flat)(),
                case_config=CaseConfig(case_id=CaseType.Performance10M),
            ),
            metrics=Metric(),
        )

        test_result = TestResult(run_id=10000, results=[result])
        test_result.flush()

    def test_missing_result_file(self, tmp_path: Path):
        with pytest.raises(ValueError, match="No such file"):
            TestResult.read_file(tmp_path / "nosuchfile.json")

    def test_test_result_read_write(self, result_files: list[Path], tmp_path: Path):
        for json_file in result_files:
            res = TestResult.read_file(json_file)
            res.flush()
        assert list(tmp_path.rglob("result*.json"))

    def test_test_result_merge(self, result_files: list[Path], tmp_path: Path):
        inputs = [TestResult.read_file(path) for path in result_files]
        cases = [case for result in inputs for case in result.results]
        merged = TestResult(run_id=inputs[0].run_id, task_label="standard", results=cases)
        merged.flush()

        written = [TestResult.read_file(path) for path in tmp_path.rglob("result*.json")]
        assert written
        assert all(result.run_id == merged.run_id for result in written)
        assert sum(len(result.results) for result in written) == len(cases)

    def test_test_result_display(self, result_files: list[Path]):
        for json_file in result_files:
            log.info(json_file)
            res = TestResult.read_file(json_file)
            res.display()


def test_old_result_defaults_large_topk_metrics(tmp_path: Path):
    test_result = _large_topk_test_result(Metric())
    payload = test_result.model_dump_for_output()
    case_config = payload["results"][0]["task_config"]["case_config"]
    metrics = payload["results"][0]["metrics"]
    case_config.pop("payload_profile", None)
    metrics.pop("serial_latency_p50", None)
    metrics.pop("conc_latency_p50_list", None)
    metrics.pop("recall_at", None)
    metrics.pop("payload_profile", None)
    metrics.pop("payload_estimated_bytes_per_query", None)
    result_file = tmp_path / "old-result.json"
    result_file.write_text(json.dumps(payload), encoding="utf-8")

    loaded = TestResult.read_file(result_file)

    assert loaded.results[0].task_config.case_config.payload_profile is None
    assert loaded.results[0].task_config.case_config.case.payload_profile == PayloadProfile.IDS_ONLY
    assert loaded.results[0].metrics.serial_latency_p50 == 0
    assert loaded.results[0].metrics.conc_latency_p50_list == []
    assert loaded.results[0].metrics.recall_at == {}
    assert loaded.results[0].metrics.payload_profile == "ids_only"
    assert loaded.results[0].metrics.payload_estimated_bytes_per_query == 0


def test_recall_tail_result_round_trip_and_legacy_defaults(tmp_path: Path):
    values = {"recall_min": 0.0, "recall_p1": 0.1, "recall_p5": 0.2, "recall_p10": 0.3}
    stage_values = {f"st_{key}_list": [value, None] for key, value in values.items()}
    result = _large_topk_test_result(Metric(**values, **stage_values))
    path = tmp_path / "result.json"
    payload = result.model_dump_for_output()
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = TestResult.read_file(path, trans_unit=True).results[0].metrics
    assert {key: getattr(loaded, key) for key in values} == values
    assert {key: getattr(loaded, key) for key in stage_values} == stage_values
    formatted = format_results([result], task_label="large-topk")[0]
    assert {key: formatted[key] for key in values} == values
    assert {key: formatted[key] for key in stage_values} == stage_values

    for key in (*values, *stage_values):
        payload["results"][0]["metrics"].pop(key)
    path.write_text(json.dumps(payload), encoding="utf-8")
    legacy = TestResult.read_file(path).results[0].metrics
    assert all(getattr(legacy, key) is None for key in values)
    assert all(getattr(legacy, key) == [] for key in stage_values)


def test_large_topk_metrics_round_trip_and_convert_serial_p50(tmp_path: Path):
    test_result = _large_topk_test_result(
        Metric(
            serial_latency_p50=0.25,
            conc_latency_p50_list=[0.3],
            recall_at={100: 0.9, 1_000: 0.8},
            payload_profile="vector",
            payload_estimated_bytes_per_query=3_092_000_000,
        ),
        payload_profile=PayloadProfile.VECTOR,
    )
    result_file = tmp_path / "large-topk-result.json"
    result_file.write_text(json.dumps(test_result.model_dump_for_output()), encoding="utf-8")

    loaded = TestResult.read_file(result_file, trans_unit=True)

    metrics = loaded.results[0].metrics
    assert loaded.results[0].task_config.case_config.payload_profile == PayloadProfile.VECTOR
    assert metrics.serial_latency_p50 == 250
    assert metrics.conc_latency_p50_list == [0.3]
    assert metrics.recall_at == {100: 0.9, 1_000: 0.8}
    assert metrics.payload_profile == "vector"
    assert metrics.payload_estimated_bytes_per_query == 3_092_000_000


def test_rest_formatter_exports_large_topk_metrics():
    test_result = _large_topk_test_result(
        Metric(
            load_duration=1129.4487,
            serial_latency_p50=0.25,
            conc_latency_p50_list=[0.3],
            recall_at={100: 0.9},
            payload_profile="vector",
            payload_estimated_bytes_per_query=3_092_000_000,
        ),
        payload_profile=PayloadProfile.VECTOR,
    )

    formatted = format_results([test_result], task_label="large-topk")[0]

    assert formatted["load_duration"] == 1129.4487
    assert formatted["serial_latency_p50"] == 0.25
    assert formatted["conc_latency_p50_list"] == [0.3]
    assert formatted["recall_at"] == {100: 0.9}
    assert formatted["payload_profile"] == "vector"
    assert formatted["payload_estimated_bytes_per_query"] == 3_092_000_000


def test_legacy_leaderboard_exports_payload_profile(monkeypatch: pytest.MonkeyPatch):
    captured = {}
    result = _large_topk_test_result(
        Metric(qps=1, recall=1, payload_profile="vector"),
        payload_profile=PayloadProfile.VECTOR,
    ).results[0]

    monkeypatch.setattr(getLeaderboardDataV2, "get_standard_2025_results", lambda: [result])
    monkeypatch.setattr(
        getLeaderboardDataV2,
        "save_to_json",
        lambda data, file_name: captured.setdefault(str(file_name), data),
    )

    getLeaderboardDataV2.main()

    performance_rows = next(rows for rows in captured.values() if rows)
    assert performance_rows[0]["payload_profile"] == "vector"


def _large_topk_test_result(
    metric: Metric,
    payload_profile: PayloadProfile | None = None,
) -> TestResult:
    return TestResult(
        run_id="large-topk",
        task_label="large-topk",
        results=[
            CaseResult(
                task_config=TaskConfig(
                    db=DB.Test,
                    db_config=DB.Test.config_cls(),
                    db_case_config=EmptyDBCaseConfig(),
                    case_config=CaseConfig(
                        case_id=CaseType.Performance768D100M,
                        k=1_000_000,
                        payload_profile=payload_profile,
                    ),
                ),
                metrics=metric,
            )
        ],
    )
