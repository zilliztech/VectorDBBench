import json
import logging
import shutil
import threading
from contextlib import contextmanager

import click
import numpy as np
import pyarrow.parquet as pq
import pytest

from vectordb_bench.backend.assembler import Assembler, FilterNotSupportedError
from vectordb_bench.backend.cases import CaseType, PerformanceCustomDataset
from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import VectorDB
from vectordb_bench.backend.clients.milvus.config import FLATConfig, MilvusConfig
from vectordb_bench.backend.clients.milvus.milvus import Milvus
from vectordb_bench.backend.clients.test.config import TestConfig, TestIndexConfig
from vectordb_bench.backend.data_source import DatasetSource
from vectordb_bench.backend.filter import ExplicitLabelFilter, FilterOp, IntRangeFilter, LabelFilter
from vectordb_bench.backend.filtered_dataset import (
    CaseType as FixtureCaseType,
)
from vectordb_bench.backend.filtered_dataset import (
    FilterCaseSpec,
    FilteredDatasetSpec,
    LabelSpec,
    generate_dataset,
)
from vectordb_bench.backend.filtered_dataset.case_config import custom_case_config
from vectordb_bench.backend.runner.concurrent_runner import ConcurrentInsertRunner
from vectordb_bench.backend.runner.serial_runner import SerialSearchRunner
from vectordb_bench.cli.cli import check_custom_case_parameters, get_custom_case_config
from vectordb_bench.models import CaseConfig, TaskConfig, TaskStage

LABEL_CASE = "00_label_equal_0.01"
RANGE_CASE = "01_int_range_0.02"
WIDE_LABEL_CASE = "02_label_equal_0.2"


@pytest.fixture(scope="module")
def fixture_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("fixture")
    spec = FilteredDatasetSpec(
        num_train=2_000,
        num_test=10,
        dim=8,
        num_clusters=4,
        labels=LabelSpec(num_values=20),
        cases=[
            FilterCaseSpec(type=FixtureCaseType.LABEL_EQUAL, target_selectivity=0.01),
            FilterCaseSpec(type=FixtureCaseType.INT_RANGE, target_selectivity=0.02),
            FilterCaseSpec(type=FixtureCaseType.LABEL_EQUAL, target_selectivity=0.2),
        ],
    )
    generate_dataset(spec, out)
    return out


def manifest_case(fixture_dir, case_id):
    manifest = json.loads((fixture_dir / "manifest.json").read_text())
    return next(case for case in manifest["cases"] if case["case_id"] == case_id)


def fixture_custom_case(fixture_dir, case_id):
    return custom_case_config(fixture_dir, case_id, load_timeout=3600, optimize_timeout=3600)


def fixture_case(fixture_dir, case_id) -> PerformanceCustomDataset:
    custom = fixture_custom_case(fixture_dir, case_id)
    return CaseConfig(case_id=CaseType.PerformanceCustomDataset, custom_case=custom).case


def test_label_case_maps_to_a_label_filter_with_the_manifest_value(fixture_dir):
    case = fixture_case(fixture_dir, LABEL_CASE)
    entry = manifest_case(fixture_dir, LABEL_CASE)

    filters = case.filters
    assert isinstance(case, PerformanceCustomDataset)
    assert isinstance(filters, ExplicitLabelFilter)
    assert filters.type == FilterOp.StrEqual
    assert filters.label_field == "labels"
    assert filters.label_value == entry["condition"]["value"]
    assert filters.groundtruth_file == entry["groundtruth_file"]
    assert case.filter_rate == pytest.approx(entry["filter_rate"])
    assert case.dataset.data.size == 2_000
    assert entry["expr"] in case.description


def test_range_case_maps_to_an_int_range_filter(fixture_dir):
    case = fixture_case(fixture_dir, RANGE_CASE)
    condition = manifest_case(fixture_dir, RANGE_CASE)["condition"]

    filters = case.filters
    assert isinstance(filters, IntRangeFilter)
    assert (filters.type, filters.int_field) == (FilterOp.NumRange, "int_attr")
    assert (filters.low, filters.high_exclusive) == (condition["low"], condition["high_exclusive"])
    # The range column is read from scalar_labels, but the labels themselves are not inserted.
    assert not case.with_scalar_labels


def test_unknown_case_and_wrong_version_are_rejected(fixture_dir, tmp_path):
    with pytest.raises(ValueError, match="has no case 'nope'"):
        fixture_custom_case(fixture_dir, "nope")

    manifest = json.loads((fixture_dir / "manifest.json").read_text())
    manifest["format_version"] = 99
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported format_version"):
        fixture_custom_case(tmp_path, LABEL_CASE)


def cli_parameters(**overrides):
    parameters = {
        "case_type": "PerformanceCustomDataset",
        "fixture_dir": None,
        "fixture_case": None,
        "custom_case_load_timeout": 36000,
        "custom_case_optimize_timeout": 36000,
    }
    parameters.update(overrides)
    return parameters


def test_cli_fixture_options_fill_in_the_custom_dataset_case(fixture_dir):
    custom = get_custom_case_config(cli_parameters(fixture_dir=str(fixture_dir), fixture_case=RANGE_CASE))
    case = CaseConfig(case_id=CaseType.PerformanceCustomDataset, custom_case=custom).case
    assert isinstance(case, PerformanceCustomDataset)
    assert case.filter_metadata["case_id"] == RANGE_CASE
    assert case.load_timeout == 36000

    with pytest.raises(click.UsageError, match="together"):
        get_custom_case_config(cli_parameters(fixture_dir=str(fixture_dir)))
    with pytest.raises(click.UsageError, match="together"):
        get_custom_case_config(cli_parameters(fixture_case=RANGE_CASE))


def test_cli_fixture_options_need_the_custom_dataset_case_type(fixture_dir):
    with pytest.raises(click.UsageError, match="need --case-type PerformanceCustomDataset"):
        get_custom_case_config(
            cli_parameters(case_type="Performance1536D50K", fixture_dir=str(fixture_dir), fixture_case=RANGE_CASE)
        )


def test_cli_fixture_case_alone_skips_the_custom_dataset_options():
    """--fixture-case without --fixture-dir reaches the "together" error, not the --custom-dataset-* one."""

    class Ctx:
        params = {"case_type": "PerformanceCustomDataset", "fixture_case": RANGE_CASE}

    assert check_custom_case_parameters(Ctx(), None, None) is None
    Ctx.params = {"case_type": "PerformanceCustomDataset"}
    with pytest.raises(click.BadParameter, match="are required"):
        check_custom_case_parameters(Ctx(), None, None)


def test_cli_reports_bad_fixture_paths_and_case_ids_as_usage_errors(fixture_dir, tmp_path):
    with pytest.raises(click.UsageError, match="No such file"):
        get_custom_case_config(cli_parameters(fixture_dir=str(tmp_path / "missing"), fixture_case=RANGE_CASE))
    with pytest.raises(click.UsageError, match="has no case 'nope'"):
        get_custom_case_config(cli_parameters(fixture_dir=str(fixture_dir), fixture_case="nope"))


def test_an_explicit_filter_works_without_a_fixture_manifest(fixture_dir):
    """Any custom dataset can name its filter and ground-truth file directly."""
    entry = manifest_case(fixture_dir, RANGE_CASE)
    case = PerformanceCustomDataset(
        name="my filtered dataset",
        description="",
        load_timeout=3600,
        optimize_timeout=3600,
        dataset_config={"name": "mine", "dir": str(fixture_dir), "size": 2_000, "dim": 8, "metric_type": "L2"},
        filter_config={
            "type": "int_range",
            "field": "int_attr",
            "low": entry["condition"]["low"],
            "high_exclusive": entry["condition"]["high_exclusive"],
            "gt_name": entry["groundtruth_file"].removesuffix(".parquet"),
            "matching_rows": entry["matching_rows"],
        },
    )
    assert case.filter_metadata is None
    case.dataset.prepare(filters=case.filters, with_scalar_labels=case.with_scalar_labels)
    assert case.dataset.gt_data.path.name == entry["groundtruth_file"]
    assert case.filter_rate == pytest.approx(entry["filter_rate"])


def test_invalid_explicit_filters_are_rejected(fixture_dir):
    custom = fixture_custom_case(fixture_dir, LABEL_CASE)
    with pytest.raises(ValueError, match="not both"):
        PerformanceCustomDataset(**custom, use_filter=True, label_percentage=0.01)
    del custom["filter_config"]["value"]
    with pytest.raises(ValueError, match="needs a value"):
        PerformanceCustomDataset(**custom)

    custom = fixture_custom_case(fixture_dir, RANGE_CASE)
    custom["filter_config"]["high_exclusive"] = custom["filter_config"]["low"]
    with pytest.raises(ValueError, match="low < high_exclusive"):
        PerformanceCustomDataset(**custom)

    custom = fixture_custom_case(fixture_dir, RANGE_CASE)
    custom["filter_config"]["matching_rows"] = 2_001
    with pytest.raises(ValueError, match="exceeds the dataset size"):
        PerformanceCustomDataset(**custom)
    custom["filter_config"]["matching_rows"] = 0
    with pytest.raises(ValueError, match="greater than 0"):
        PerformanceCustomDataset(**custom)


class OrdinaryLabelFilter(LabelFilter):
    """A plain label filter pointed at a given ground-truth file (allows_short_groundtruth stays False)."""

    gt_file_name: str

    @property
    def groundtruth_file(self) -> str:
        return self.gt_file_name


def test_short_groundtruth_loads_for_explicit_filters_only(fixture_dir):
    case = fixture_case(fixture_dir, LABEL_CASE)
    matching = manifest_case(fixture_dir, LABEL_CASE)["matching_rows"]
    assert matching < 100

    case.dataset.prepare(filters=case.filters, with_scalar_labels=True)
    assert case.dataset.gt_data.width == matching

    # The same narrow file is still rejected for an ordinary filter that expects K neighbors.
    narrow = OrdinaryLabelFilter(label_percentage=0.01, gt_file_name=case.filters.groundtruth_file)
    with pytest.raises(ValueError, match="smaller than requested K"):
        case.dataset.prepare(filters=narrow, with_scalar_labels=True)


class RecordingDB(VectorDB):
    """Answers each query with a fixed list of ids and records the filter it was given."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.prepared = None

    @contextmanager
    def init(self):
        yield

    def prepare_filter(self, filters):
        self.prepared = filters

    def insert_embeddings(self, embeddings, metadata, **kwargs):
        return len(metadata), None

    def search_embedding(self, query, k=100, **kwargs):
        return self.answers.pop(0)

    def optimize(self, data_size=None):
        pass


def test_recall_is_scored_against_the_neighbors_the_filter_allows(fixture_dir):
    case = fixture_case(fixture_dir, LABEL_CASE)
    case.dataset.prepare(filters=case.filters, with_scalar_labels=True)
    truth = [row.tolist() for row in case.dataset.gt_data.iter_rows()]

    perfect = RecordingDB(truth)
    runner = SerialSearchRunner(perfect, case.dataset.test_data, case.dataset.gt_data, k=100, filters=case.filters)
    recall, ndcg, *_ = runner.search((runner.test_data, runner.ground_truth))
    assert (recall, ndcg) == (1.0, 1.0)
    assert perfect.prepared is not None
    assert perfect.prepared.label_value == case.filters.label_value

    half = RecordingDB(row[: len(row) // 2] for row in truth)
    runner = SerialSearchRunner(half, case.dataset.test_data, case.dataset.gt_data, k=100, filters=case.filters)
    recall, *_ = runner.search((runner.test_data, runner.ground_truth))
    assert recall == pytest.approx(np.mean([(len(row) // 2) / len(row) for row in truth]), abs=1e-4)


def first_insert_batch(case):
    case.dataset.prepare(filters=case.filters, with_scalar_labels=case.with_scalar_labels)
    runner = ConcurrentInsertRunner(
        RecordingDB([]), case.dataset, normalize=False, filters=case.filters, with_scalar_labels=case.with_scalar_labels
    )
    runner._iter_lock = threading.Lock()
    runner._deadline = None
    runner._dataset_iter = case.dataset.iter_batches(runner.batch_size)
    return runner, runner._next_vector_batch()


def test_insert_batches_carry_the_range_column(fixture_dir):
    case = fixture_case(fixture_dir, RANGE_CASE)
    # A range case inserts only its int column, not the labels (so Milvus adds no label field or index).
    assert not case.with_scalar_labels
    runner, batch = first_insert_batch(case)
    written = pq.read_table(fixture_dir / "scalar_labels.parquet").column("int_attr").to_pylist()
    assert batch["int_data"]["int_attr"] == [written[i] for i in batch["metadata"]]
    assert batch["labels_data"] is None

    label_case = fixture_case(fixture_dir, LABEL_CASE)
    assert label_case.with_scalar_labels
    label_case.dataset.prepare(filters=label_case.filters, with_scalar_labels=True)
    runner.with_scalar_labels = True
    runner.filters = label_case.filters
    runner.dataset = label_case.dataset
    runner._dataset_iter = label_case.dataset.iter_batches(runner.batch_size)
    assert "int_data" not in runner._next_vector_batch()


def test_a_range_dataset_without_a_labels_column_inserts(fixture_dir, tmp_path):
    """A custom dataset with only id and the range column in scalar_labels.parquet."""
    for name in ("train.parquet", "test.parquet", "neighbors.parquet"):
        shutil.copy(fixture_dir / name, tmp_path / name)
    entry = manifest_case(fixture_dir, RANGE_CASE)
    shutil.copy(fixture_dir / entry["groundtruth_file"], tmp_path / entry["groundtruth_file"])
    pq.write_table(
        pq.read_table(fixture_dir / "scalar_labels.parquet").select(["id", "int_attr"]),
        tmp_path / "scalar_labels.parquet",
    )

    case = PerformanceCustomDataset(
        name="range only",
        description="",
        load_timeout=3600,
        optimize_timeout=3600,
        dataset_config={"name": "mine", "dir": str(tmp_path), "size": 2_000, "dim": 8, "metric_type": "L2"},
        filter_config={
            "type": "int_range",
            "field": "int_attr",
            "low": entry["condition"]["low"],
            "high_exclusive": entry["condition"]["high_exclusive"],
            "gt_name": entry["groundtruth_file"].removesuffix(".parquet"),
            "matching_rows": entry["matching_rows"],
        },
    )
    _, batch = first_insert_batch(case)
    assert batch["labels_data"] is None
    assert len(batch["int_data"]["int_attr"]) == len(batch["metadata"])


def test_milvus_rejects_a_range_field_that_clashes_with_its_own_fields():
    for field in ("id", "pk", "vector", "label"):
        with pytest.raises(ValueError, match="clashes with a Milvus field"):
            Milvus(
                dim=8,
                db_config={"uri": "http://127.0.0.1:1"},
                db_case_config=FLATConfig(),
                range_filter_field=field,
            )


def test_milvus_builds_the_range_expression():
    milvus = Milvus.__new__(Milvus)
    milvus._is_fts = False
    milvus._range_filter_field = "int_attr"
    milvus.prepare_filter(
        IntRangeFilter(low=4, high_exclusive=113, filter_rate=0.98, gt_file_name="n.parquet", matching_rows=51)
    )
    assert milvus.expr == "int_attr >= 4 and int_attr < 113"
    assert FilterOp.NumRange in Milvus.supported_filter_types

    milvus._range_filter_field = None
    with pytest.raises(ValueError, match="no range field"):
        milvus.prepare_filter(
            IntRangeFilter(low=0, high_exclusive=1, filter_rate=0.5, gt_file_name="n.parquet", matching_rows=1)
        )


def _task(db, db_config, db_case_config, fixture_dir, case_id):
    return TaskConfig(
        db=db,
        db_config=db_config,
        db_case_config=db_case_config,
        case_config=CaseConfig(
            case_id=CaseType.PerformanceCustomDataset, custom_case=fixture_custom_case(fixture_dir, case_id)
        ),
        stages=[TaskStage.DROP_OLD, TaskStage.LOAD, TaskStage.SEARCH_SERIAL],
    )


@contextmanager
def captured_warnings(caplog):
    # The vectordb_bench logger does not propagate to the root logger that caplog listens on.
    logger = logging.getLogger("vectordb_bench")
    logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger="vectordb_bench"):
            yield
    finally:
        logger.removeHandler(caplog.handler)


def test_assembler_skips_explicit_filters_a_client_cannot_run(fixture_dir, caplog):
    tasks = [
        _task(DB.Milvus, MilvusConfig(uri="http://localhost:19530"), FLATConfig(), fixture_dir, RANGE_CASE),
        _task(DB.Test, TestConfig(), TestIndexConfig(), fixture_dir, LABEL_CASE),
        _task(DB.Test, TestConfig(), TestIndexConfig(), fixture_dir, RANGE_CASE),
    ]
    with captured_warnings(caplog):
        runner = Assembler.assemble_all("run-id", "task-label", tasks, DatasetSource.S3)

    kept = [(r.config.db, r.ca.filter_metadata["case_id"]) for r in runner.case_runners]
    assert kept == [(DB.Milvus, RANGE_CASE)]
    skipped = [rec.getMessage() for rec in caplog.records if "Skipping" in rec.getMessage()]
    assert len(skipped) == 2
    assert any("Label filters" in msg for msg in skipped)
    assert any("NumRange filters" in msg and "int_attr >=" in msg for msg in skipped)


def test_assembler_fails_when_every_case_is_skipped(fixture_dir):
    tasks = [_task(DB.Test, TestConfig(), TestIndexConfig(), fixture_dir, RANGE_CASE)]
    with pytest.raises(FilterNotSupportedError):
        Assembler.assemble_all("run-id", "task-label", tasks, DatasetSource.S3)


def test_assembler_still_fails_ordinary_unsupported_cases():
    task = TaskConfig(
        db=DB.Test,
        db_config=TestConfig(),
        db_case_config=TestIndexConfig(),
        case_config=CaseConfig(
            case_id=CaseType.LabelFilterPerformanceCase,
            custom_case={"dataset_with_size_type": "Small Cohere (768dim, 100K)", "label_percentage": 0.01},
        ),
        stages=[TaskStage.SEARCH_SERIAL],
    )
    with pytest.raises(FilterNotSupportedError):
        Assembler.assemble_all("run-id", "task-label", [task], DatasetSource.S3)


def test_a_range_case_does_not_reuse_a_label_case_load(fixture_dir):
    tasks = [
        _task(DB.Milvus, MilvusConfig(uri="http://localhost:19530"), FLATConfig(), fixture_dir, LABEL_CASE),
        _task(DB.Milvus, MilvusConfig(uri="http://localhost:19530"), FLATConfig(), fixture_dir, RANGE_CASE),
        _task(DB.Milvus, MilvusConfig(uri="http://localhost:19530"), FLATConfig(), fixture_dir, WIDE_LABEL_CASE),
    ]
    runners = Assembler.assemble_all("run-id", "task-label", tasks, DatasetSource.S3).case_runners
    keys = {r.ca.filter_metadata["case_id"]: r.load_reuse_key() for r in runners}

    # Label cases share one load; the range case needs a collection with the int column.
    assert keys[LABEL_CASE] == keys[WIDE_LABEL_CASE]
    assert keys[RANGE_CASE] != keys[LABEL_CASE]


def test_k_above_the_fixture_k_is_rejected(tmp_path):
    spec = FilteredDatasetSpec(
        num_train=1_000,
        num_test=5,
        dim=8,
        k=10,
        labels=LabelSpec(num_values=4),
        cases=[FilterCaseSpec(type=FixtureCaseType.LABEL_EQUAL, target_selectivity=0.3)],
    )
    generate_dataset(spec, tmp_path)
    case_id = json.loads((tmp_path / "manifest.json").read_text())["cases"][0]["case_id"]
    case = fixture_case(tmp_path, case_id)
    assert case.filter_config.matching_rows > 100

    # 10-wide ground truth cannot score K=100 when far more than 100 rows match.
    with pytest.raises(ValueError, match="smaller than requested K"):
        case.dataset.prepare(filters=case.filters, with_scalar_labels=True, k=100)
    case.dataset.prepare(filters=case.filters, with_scalar_labels=True, k=10)
    assert case.dataset.gt_data.width == 10


def test_saved_result_loads_after_the_fixture_moves(fixture_dir, tmp_path, monkeypatch):
    moved = tmp_path / "fixture"
    shutil.copytree(fixture_dir, moved)
    monkeypatch.chdir(tmp_path)
    custom = get_custom_case_config(cli_parameters(fixture_dir="fixture", fixture_case=RANGE_CASE))
    assert custom["dataset_config"]["dir"] == str(moved.resolve())

    shutil.rmtree(moved)
    case = CaseConfig(case_id=CaseType.PerformanceCustomDataset, custom_case=custom).case
    assert case.filters.type == FilterOp.NumRange
    assert case.filter_metadata["case_id"] == RANGE_CASE
