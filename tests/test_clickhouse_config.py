"""Offline tests for running Clickhouse from the web UI.

`CASE_CONFIG_MAP` had no Clickhouse entry while `ClickhouseHNSWConfig` required
`M` and `efConstruction`, so the UI failed validation before any run started.
"""

from pydantic import SecretStr

from vectordb_bench.backend.cases import CaseLabel, CaseType
from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.clickhouse.config import ClickhouseConfig, ClickhouseHNSWConfig
from vectordb_bench.frontend.components.run_test.generateTasks import generate_tasks
from vectordb_bench.frontend.config.dbCaseConfigs import get_case_config_inputs
from vectordb_bench.models import CaseConfig


def _ui_tasks(case_label: CaseLabel):
    case = CaseConfig(case_id=CaseType.Performance1536D50K)
    inputs = get_case_config_inputs(DB.Clickhouse, case_label)
    ui_values = {i.label: i.inputConfig["value"] for i in inputs}
    return generate_tasks(
        [DB.Clickhouse],
        {DB.Clickhouse: ClickhouseConfig(password=SecretStr("pw"))},
        [case],
        {DB.Clickhouse: {case: ui_values}},
        batch_size=100,
    )


def test_config_builds_without_index_params():
    config = ClickhouseHNSWConfig()

    # None makes the client emit the short vector_similarity form, i.e. ClickHouse defaults
    assert config.index_param()["params"] == {"M": None, "efConstruction": None}
    assert config.search_param()["params"] == {"ef": None}


def test_ui_exposes_the_hnsw_params():
    load = {i.label.value for i in get_case_config_inputs(DB.Clickhouse, CaseLabel.Load)}
    perf = {i.label.value for i in get_case_config_inputs(DB.Clickhouse, CaseLabel.Performance)}

    assert load == {"M", "efConstruction"}
    assert perf == {"M", "efConstruction", "ef"}


def test_ui_defaults_reach_index_and_search_params():
    (task,) = _ui_tasks(CaseLabel.Performance)
    db_case_config = task.db_case_config

    assert isinstance(db_case_config, ClickhouseHNSWConfig)
    assert db_case_config.index_param()["params"] == {"M": 32, "efConstruction": 128}
    assert db_case_config.search_param()["params"] == {"ef": 256}


def test_load_case_builds_from_ui():
    (task,) = _ui_tasks(CaseLabel.Load)

    assert task.db_case_config.index_param()["params"] == {"M": 32, "efConstruction": 128}
    assert task.db_case_config.search_param()["params"] == {"ef": None}


def test_ui_bounds_match_clickhouse():
    inputs = {i.label.value: i for i in get_case_config_inputs(DB.Clickhouse, CaseLabel.Performance)}

    # ClickHouse rejects M < 2 and hnsw_candidate_list_size_for_search = 0
    assert inputs["M"].inputConfig["min"] >= 2
    assert inputs["ef"].inputConfig["min"] >= 1
