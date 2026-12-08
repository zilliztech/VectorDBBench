import logging
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from pprint import pformat
from typing import (
    Annotated,
    Any,
    TypedDict,
    Unpack,
    get_origin,
    get_type_hints,
)

import click
from click.core import ParameterSource
from yaml import load

from .. import config
from ..backend.cases import FTS_FILTER_RATES, PerformanceCase, type2case
from ..backend.clients import DB
from ..backend.clients.api import IndexType, MetricType
from ..backend.dataset import REGISTERED_DATASETS, DatasetWithSizeType, FtsDatasetWithSizeType
from ..backend.filtered_dataset.case_config import custom_case_config as fixture_custom_case_config
from ..backend.payload import PayloadProfile
from ..interface import benchmark_runner
from ..models import (
    CaseConfig,
    CaseType,
    ConcurrencySearchConfig,
    DBCaseConfig,
    DBConfig,
    TaskConfig,
    TaskStage,
)

try:
    from yaml import CLoader as Loader
except ImportError:
    from yaml import Loader

DEFAULT_DATASET_WITH_SIZE_TYPE = DatasetWithSizeType.CohereMedium.value
SUPPORTED_DATASET_WITH_SIZE_TYPES = "|".join(dataset.value for dataset in DatasetWithSizeType)
SUPPORTED_FTS_DATASET_WITH_SIZE_TYPES = "|".join(dataset.value for dataset in FtsDatasetWithSizeType)
SUPPORTED_FTS_FILTER_RATES = "|".join(f"{rate:g}" for rate in FTS_FILTER_RATES)
SUPPORTED_DATASET_NAMES = "|".join(REGISTERED_DATASETS)


def copy_if_not_none(
    custom_case_config: dict[str, Any],
    parameters: dict[str, Any],
    key: str,
    target_key: str | None = None,
) -> None:
    value = parameters[key]
    if value is not None:
        custom_case_config[target_key or key] = value


def click_get_defaults_from_file(ctx, param, value):  # noqa: ANN001, ARG001
    if value:
        path = Path(value)
        input_file = path if path.exists() else Path(config.CONFIG_LOCAL_DIR, path)
        try:
            with input_file.open() as f:
                _config: dict[str, dict[str, Any]] = load(f.read(), Loader=Loader)  # noqa: S506
                ctx.default_map = _config.get(ctx.command.name, {})
        except Exception as e:
            msg = f"Failed to load config file: {e}"
            raise click.BadParameter(msg) from e
    return value


def resolve_db_note(note: str, note_file: Path | None) -> str:
    ctx = click.get_current_context()
    note_source = ctx.get_parameter_source("note")
    note_file_source = ctx.get_parameter_source("note_file")
    note_supplied = note_source not in {None, ParameterSource.DEFAULT}
    note_file_supplied = note_file_source not in {None, ParameterSource.DEFAULT}

    if note_supplied and note_file_supplied:
        raise click.UsageError("--note and --note-file cannot be used together")
    if note_file is None:
        return note
    try:
        content = note_file.read_text(encoding="utf-8").rstrip("\r\n")
    except UnicodeDecodeError as e:
        raise click.BadParameter("Note file is not valid UTF-8", param_hint="--note-file") from e
    if not content.strip():
        raise click.BadParameter("Note file is empty", param_hint="--note-file")
    return content


def click_parameter_decorators_from_typed_dict(
    typed_dict: type,
) -> Callable[[click.decorators.FC], click.decorators.FC]:
    """A convenience method decorator that will read in a TypedDict with parameters defined by Annotated types.
    from .models import CaseConfig, CaseType, DBCaseConfig, DBConfig, TaskConfig, TaskStage
    The click.options will be collected and re-composed as a single decorator to apply to the click.command.

    Args:
        typed_dict (TypedDict) with Annotated[..., click.option()] keys

    Returns:
        a fully decorated method


    For clarity, the key names of the TypedDict will be used to determine the type hints for the input parameters.
    The actual function parameters are controlled by the click.option definitions.
    You must manually ensure these are aligned in a sensible way!

    Example:
    ```
    class CommonTypedDict(TypedDict):
        z: Annotated[
            int,
            click.option("--z/--no-z", is_flag=True, type=bool, help="help z", default=True, show_default=True)
        ]
        name: Annotated[str, click.argument("name", required=False, default="Jeff")]

    class FooTypedDict(CommonTypedDict):
        x: Annotated[int, click.option("--x", type=int, help="help x", default=1, show_default=True)]
        y: Annotated[str, click.option("--y", type=str, help="help y", default="foo", show_default=True)]

    @cli.command()
    @click_parameter_decorators_from_typed_dict(FooTypedDict)
    def foo(**parameters: Unpack[FooTypedDict]):
        "Foo docstring"
        print(f"input parameters: {parameters["x"]}")
    ```
    """
    decorators = []
    for _, t in get_type_hints(typed_dict, include_extras=True).items():
        assert get_origin(t) is Annotated
        if len(t.__metadata__) == 1 and t.__metadata__[0].__module__ == "click.decorators":
            # happy path -- only accept Annotated[..., Union[click.option,click.argument,...]]
            # with no additional metadata defined (len=1)
            decorators.append(t.__metadata__[0])
        else:
            raise RuntimeError(
                "Click-TypedDict decorator parsing must only contain root type "
                "and a click decorator like click.option. See docstring",
            )

    def deco(f):  # noqa: ANN001
        for dec in reversed(decorators):
            f = dec(f)
        return f

    return deco


def click_arg_split(ctx: click.Context, param: click.core.Option, value: any):  # noqa: ARG001
    """Will split a comma-separated list input into an actual list.

    Args:
        ctx (...): unused click arg
        param (...): unused click arg
        value (str): input comma-separated list

    Returns:
        value (List[str]): list of original
    """
    # split columns by ',' and remove whitespace
    if value is None:
        return []
    return [c.strip() for c in value.split(",") if c.strip()]


def parse_task_stages(
    drop_old: bool,
    load: bool,
    search_serial: bool,
    search_concurrent: bool,
) -> list[TaskStage]:
    stages = []
    if load and not drop_old:
        raise RuntimeError("Dropping old data cannot be skipped if loading data")
    if drop_old and not load:
        raise RuntimeError("Load cannot be skipped if dropping old data")
    if drop_old:
        stages.append(TaskStage.DROP_OLD)
    if load:
        stages.append(TaskStage.LOAD)
    if search_serial:
        stages.append(TaskStage.SEARCH_SERIAL)
    if search_concurrent:
        stages.append(TaskStage.SEARCH_CONCURRENT)
    return stages


def check_custom_case_parameters(ctx: any, param: any, value: any):  # noqa: ARG001
    # The fixture options are eager, so they are already parsed here; a fixture supplies the dataset settings.
    if (
        ctx.params.get("case_type") == "PerformanceCustomDataset"
        and value is None
        and not ctx.params.get("fixture_dir")
        and not ctx.params.get("fixture_case")
    ):
        raise click.BadParameter(
            """ Custom case parameters
--custom-case-name
--custom-dataset-name
--custom-dataset-dir
--custom-dataset-sizes
--custom-dataset-dim
--custom-dataset-file-count
are required """,
        )
    return value


def _get_performance_case_config(parameters: dict) -> dict:
    dataset_name = parameters["dataset_name"]
    if dataset_name is None:
        raise click.UsageError("--dataset-name is required for Performance")
    return {"dataset_name": dataset_name}


def _get_fixture_case_config(parameters: dict) -> dict:
    if parameters["case_type"] != "PerformanceCustomDataset":
        msg = "--fixture-dir and --fixture-case need --case-type PerformanceCustomDataset"
        raise click.UsageError(msg)
    if not parameters.get("fixture_dir") or not parameters.get("fixture_case"):
        msg = "--fixture-dir and --fixture-case must be given together"
        raise click.UsageError(msg)
    try:
        return fixture_custom_case_config(
            parameters["fixture_dir"],
            parameters["fixture_case"],
            load_timeout=parameters["custom_case_load_timeout"],
            optimize_timeout=parameters["custom_case_optimize_timeout"],
        )
    except (FileNotFoundError, ValueError) as e:
        raise click.UsageError(str(e)) from e


def get_custom_case_config(parameters: dict) -> dict:  # noqa: PLR0912
    if parameters["case_type"] == "Performance":
        return _get_performance_case_config(parameters)
    if parameters.get("fixture_dir") or parameters.get("fixture_case"):
        return _get_fixture_case_config(parameters)
    custom_case_config = {}
    dataset_with_size_type = parameters["dataset_with_size_type"] or DEFAULT_DATASET_WITH_SIZE_TYPE
    if parameters["case_type"] == "PerformanceCustomDataset":
        custom_case_config = {
            "name": parameters["custom_case_name"],
            "description": parameters["custom_case_description"],
            "load_timeout": parameters["custom_case_load_timeout"],
            "optimize_timeout": parameters["custom_case_optimize_timeout"],
            "dataset_config": {
                "name": parameters["custom_dataset_name"],
                "dir": parameters["custom_dataset_dir"],
                "size": parameters["custom_dataset_size"],
                "dim": parameters["custom_dataset_dim"],
                "metric_type": parameters["custom_dataset_metric_type"],
                "file_count": parameters["custom_dataset_file_count"],
                "use_shuffled": parameters["custom_dataset_use_shuffled"],
                "with_gt": parameters["custom_dataset_with_gt"],
            },
        }
    elif parameters["case_type"] == "NewIntFilterPerformanceCase":
        custom_case_config = {
            "dataset_with_size_type": dataset_with_size_type,
            "filter_rate": parameters["filter_rate"],
        }
    elif parameters["case_type"] == "LabelFilterPerformanceCase":
        custom_case_config = {
            "dataset_with_size_type": dataset_with_size_type,
            "label_percentage": parameters["label_percentage"],
        }
    elif parameters["case_type"] in {
        "StreamingPerformanceCase",
        "StreamingCustomDataset",
    }:
        custom_case_config = {
            "insert_rate": parameters["streaming_insert_rate"],
        }
    elif parameters["case_type"] == "CloudPayloadSearchCase":
        custom_case_config = {
            "payload_profile": parameters["payload_profile"],
        }
        copy_if_not_none(custom_case_config, parameters, "dataset_with_size_type")
        if parameters["cloud_filter_rate"] is not None:
            custom_case_config["filter_rate"] = parameters["cloud_filter_rate"]
        if parameters["cloud_label_percentage"] is not None:
            custom_case_config["label_percentage"] = parameters["cloud_label_percentage"]
    elif parameters["case_type"] == "CloudColdLatencyCase":
        custom_case_config = {
            "payload_profile": parameters["payload_profile"],
            "query_count": parameters["cloud_cold_query_count"],
        }
        copy_if_not_none(custom_case_config, parameters, "dataset_with_size_type")
        copy_if_not_none(custom_case_config, parameters, "cloud_filter_rate", "filter_rate")
        copy_if_not_none(custom_case_config, parameters, "cloud_label_percentage", "label_percentage")
    elif parameters["case_type"] == "CloudInsertCase":
        custom_case_config = {
            "duration": parameters["cloud_insert_duration"],
            "dataset_with_size_type": dataset_with_size_type,
        }
        copy_if_not_none(custom_case_config, parameters, "cloud_insert_readiness_timeout", "readiness_timeout")
        copy_if_not_none(
            custom_case_config,
            parameters,
            "cloud_insert_readiness_poll_interval",
            "readiness_poll_interval",
        )
    elif parameters["case_type"] == "CloudMultiTenantSearchCase":
        custom_case_config = {
            "tenant_count": parameters["tenant_count"],
            "tenant_prefix": parameters["tenant_prefix"],
            "tenant_id_width": parameters["tenant_id_width"],
            "payload_profile": parameters["payload_profile"],
        }
        copy_if_not_none(custom_case_config, parameters, "dataset_with_size_type")
        if parameters["cloud_filter_rate"] is not None:
            custom_case_config["filter_rate"] = parameters["cloud_filter_rate"]
        if parameters["cloud_label_percentage"] is not None:
            custom_case_config["label_percentage"] = parameters["cloud_label_percentage"]
    elif parameters["case_type"] == "FTSBm25Performance":
        dataset_with_size_type = parameters["dataset_with_size_type"]
        if dataset_with_size_type not in {dataset.value for dataset in FtsDatasetWithSizeType}:
            dataset_with_size_type = FtsDatasetWithSizeType.MSMarcoSmall.value
        custom_case_config = {
            "dataset_with_size_type": dataset_with_size_type,
            "payload_profile": parameters.get("payload_profile", PayloadProfile.IDS_ONLY.value),
        }
        copy_if_not_none(custom_case_config, parameters, "fts_filter_rate", "filter_rate")
    return custom_case_config


def copy_fts_compatible_db_case_fields(source: DBCaseConfig, target: DBCaseConfig) -> DBCaseConfig:
    """Copy CLI fields that remain meaningful when routing a backend to its FTS config."""
    preserved_fields = (
        "number_of_shards",
        "number_of_replicas",
        "refresh_interval",
        "use_force_merge",
        "force_merge_enabled",
        "force_merge_target_size_mb",
        "disable_backpressure",
        "level",
    )
    updates = {
        field: getattr(source, field) for field in preserved_fields if hasattr(source, field) and hasattr(target, field)
    }
    if not updates:
        return target
    return target.model_copy(update=updates)


def apply_fts_cli_db_case_params(
    db_case_config: DBCaseConfig,
    parameters: dict[str, Any] | None,
) -> DBCaseConfig:
    if not parameters:
        return db_case_config

    updates = {
        field: parameters[field]
        for field in ("bm25_k1", "bm25_b")
        if parameters.get(field) is not None and hasattr(db_case_config, field)
    }
    if not updates:
        return db_case_config
    return db_case_config.model_copy(update=updates)


def get_case_payload_profile(parameters: dict[str, Any]) -> PayloadProfile | None:
    case_type = CaseType[parameters["case_type"]]
    if not issubclass(type2case[case_type], PerformanceCase):
        return None
    return PayloadProfile(parameters["payload_profile"])


def select_cli_db_case_config(
    db: DB,
    db_case_config: DBCaseConfig,
    case_type: str,
    parameters: dict[str, Any] | None = None,
) -> DBCaseConfig:
    if case_type != CaseType.FTSBm25Performance.name:
        return db_case_config

    fts_case_config_cls = db.case_config_cls(IndexType.FTS)
    if isinstance(db_case_config, fts_case_config_cls):
        return apply_fts_cli_db_case_params(db_case_config, parameters)
    fts_db_case_config = copy_fts_compatible_db_case_fields(db_case_config, fts_case_config_cls())
    return apply_fts_cli_db_case_params(fts_db_case_config, parameters)


log = logging.getLogger(__name__)


class CommonTypedDict(TypedDict):
    config_file: Annotated[
        bool,
        click.option(
            "--config-file",
            type=click.Path(),
            callback=click_get_defaults_from_file,
            is_eager=True,
            expose_value=False,
            help="Read configuration from yaml file",
        ),
    ]
    drop_old: Annotated[
        bool,
        click.option(
            "--drop-old/--skip-drop-old",
            type=bool,
            default=True,
            help="Drop old or skip",
            show_default=True,
        ),
    ]
    load: Annotated[
        bool,
        click.option(
            "--load/--skip-load",
            type=bool,
            default=True,
            help="Load or skip",
            show_default=True,
        ),
    ]
    load_concurrency: Annotated[
        int,
        click.option(
            "--load-concurrency",
            type=int,
            default=config.LOAD_CONCURRENCY,
            show_default=True,
            help="Number of concurrent workers for data loading in performance cases (0 = cpu_count)",
        ),
    ]
    insert_batch_size: Annotated[
        int,
        click.option(
            "--insert-batch-size",
            type=click.IntRange(min=1),
            default=config.DEFAULT_INSERT_BATCH_SIZE,
            show_default=True,
            help="Rows or documents in each logical VDBBench insert batch; backends may split it further",
        ),
    ]
    streaming_insert_rate: Annotated[
        int,
        click.option(
            "--streaming-insert-rate",
            type=click.IntRange(min=1),
            default=config.DEFAULT_STREAMING_INSERT_RATE,
            show_default=True,
            help="Rows inserted per second for StreamingPerformanceCase",
        ),
    ]
    search_serial: Annotated[
        bool,
        click.option(
            "--search-serial/--skip-search-serial",
            type=bool,
            default=True,
            help="Search serial or skip",
            show_default=True,
        ),
    ]
    search_concurrent: Annotated[
        bool,
        click.option(
            "--search-concurrent/--skip-search-concurrent",
            type=bool,
            default=True,
            help="Search concurrent or skip",
            show_default=True,
        ),
    ]
    case_type: Annotated[
        str,
        click.option(
            "--case-type",
            type=click.Choice([ct.name for ct in CaseType if ct.name != "Custom"]),
            is_eager=True,
            default="Performance1536D50K",
            help="Case type",
        ),
    ]
    db_label: Annotated[
        str,
        click.option(
            "--db-label",
            type=str,
            help="Db label, default: date in ISO format",
            show_default=True,
            default=datetime.now().isoformat(),
        ),
    ]
    note: Annotated[
        str,
        click.option(
            "--note",
            type=str,
            help="Run context stored with each result",
            default="",
            show_default=True,
        ),
    ]
    note_file: Annotated[
        Path | None,
        click.option(
            "--note-file",
            type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path),
            help="Read run context from a UTF-8 text file",
            default=None,
        ),
    ]
    dry_run: Annotated[
        bool,
        click.option(
            "--dry-run",
            type=bool,
            default=False,
            is_flag=True,
            help="Print just the configuration and exit without running the tasks",
        ),
    ]
    k: Annotated[
        int,
        click.option(
            "--k",
            type=click.IntRange(min=1),
            default=config.K_DEFAULT,
            show_default=True,
            help="Number of nearest neighbors. LAION 100M selects tiered GT automatically up to 1,000,000.",
        ),
    ]
    nq: Annotated[
        int,
        click.option(
            "--nq",
            type=click.IntRange(min=1),
            default=1,
            show_default=True,
            help="Query vectors per concurrent search request; serial latency and recall always use nq=1.",
        ),
    ]
    concurrency_duration: Annotated[
        int,
        click.option(
            "--concurrency-duration",
            type=int,
            default=config.CONCURRENCY_DURATION,
            show_default=True,
            help="Adjusts the duration in seconds of each concurrency search",
        ),
    ]
    num_concurrency: Annotated[
        list[str],
        click.option(
            "--num-concurrency",
            type=str,
            help="Comma-separated list of concurrency values to test during concurrent search",
            show_default=True,
            default=",".join(map(str, config.NUM_CONCURRENCY)),
            callback=lambda *args: list(map(int, click_arg_split(*args))),
        ),
    ]
    concurrency_timeout: Annotated[
        int,
        click.option(
            "--concurrency-timeout",
            type=int,
            default=config.CONCURRENCY_TIMEOUT,
            show_default=True,
            help="Timeout (in seconds) to wait for a concurrency slot before failing. "
            "Set to a negative value to wait indefinitely.",
        ),
    ]
    serial_cooldown: Annotated[
        float,
        click.option(
            "--serial-cooldown",
            type=float,
            default=config.SERIAL_COOLDOWN,
            show_default=True,
            help="Cooldown in seconds between concurrent and serial search phases",
        ),
    ]
    custom_case_name: Annotated[
        str,
        click.option(
            "--custom-case-name",
            help="Custom dataset case name",
            callback=check_custom_case_parameters,
        ),
    ]
    custom_case_description: Annotated[
        str,
        click.option(
            "--custom-case-description",
            help="Custom dataset case description",
            default="This is a customized dataset.",
            show_default=True,
        ),
    ]
    custom_case_load_timeout: Annotated[
        int,
        click.option(
            "--custom-case-load-timeout",
            help="Custom dataset case load timeout",
            default=36000,
            show_default=True,
        ),
    ]
    custom_case_optimize_timeout: Annotated[
        int,
        click.option(
            "--custom-case-optimize-timeout",
            help="Custom dataset case optimize timeout",
            default=36000,
            show_default=True,
        ),
    ]
    custom_dataset_name: Annotated[
        str,
        click.option(
            "--custom-dataset-name",
            help="Custom dataset name",
            callback=check_custom_case_parameters,
        ),
    ]
    custom_dataset_dir: Annotated[
        str,
        click.option(
            "--custom-dataset-dir",
            help="Custom dataset directory",
            callback=check_custom_case_parameters,
        ),
    ]
    custom_dataset_size: Annotated[
        int,
        click.option(
            "--custom-dataset-size",
            help="Custom dataset size",
            callback=check_custom_case_parameters,
        ),
    ]
    custom_dataset_dim: Annotated[
        int,
        click.option(
            "--custom-dataset-dim",
            help="Custom dataset dimension",
            callback=check_custom_case_parameters,
        ),
    ]
    custom_dataset_metric_type: Annotated[
        str,
        click.option(
            "--custom-dataset-metric-type",
            help="Custom dataset metric type",
            default=MetricType.COSINE.name,
            show_default=True,
        ),
    ]
    custom_dataset_file_count: Annotated[
        int,
        click.option(
            "--custom-dataset-file-count",
            help="Custom dataset file count",
            callback=check_custom_case_parameters,
        ),
    ]
    custom_dataset_use_shuffled: Annotated[
        bool,
        click.option(
            "--custom-dataset-use-shuffled/--skip-custom-dataset-use-shuffled",
            help="Custom dataset use shuffled",
            default=False,
            show_default=True,
        ),
    ]
    custom_dataset_with_gt: Annotated[
        bool,
        click.option(
            "--custom-dataset-with-gt/--skip-custom-dataset-with-gt",
            help="Custom dataset with ground truth",
            default=True,
            show_default=True,
        ),
    ]
    task_label: Annotated[str, click.option("--task-label", help="Task label")]
    dataset_with_size_type: Annotated[
        str | None,
        click.option(
            "--dataset-with-size-type",
            help="Dataset with size type. When omitted, filter/insert cases use Medium Cohere (768dim, 1M), "
            "CloudPayloadSearchCase and CloudColdLatencyCase use LAION 100M, and CloudMultiTenantSearchCase "
            f"uses Large Cohere (768dim, 10M). Supported vector values include "
            f"{SUPPORTED_DATASET_WITH_SIZE_TYPES}. For FTSBm25Performance, supported datasets include "
            f"{SUPPORTED_FTS_DATASET_WITH_SIZE_TYPES}.",
            default=None,
        ),
    ]
    dataset_name: Annotated[
        str | None,
        click.option(
            "--dataset-name",
            type=click.Choice(list(REGISTERED_DATASETS)),
            help=f"Registered dataset used by the Performance case: {SUPPORTED_DATASET_NAMES}.",
            default=None,
        ),
    ]
    filter_rate: Annotated[
        float,
        click.option(
            "--filter-rate",
            help="Filter rate for NewIntFilterPerformanceCase",
            default=0.01,
            show_default=True,
        ),
    ]
    label_percentage: Annotated[
        float,
        click.option(
            "--label-percentage",
            help="Filter rate for LabelFilterPerformanceCase",
            default=0.01,
            show_default=True,
        ),
    ]
    fixture_dir: Annotated[
        str | None,
        click.option(
            "--fixture-dir",
            type=str,
            default=None,
            is_eager=True,
            help="PerformanceCustomDataset: run a case of the fixture in this directory (written by "
            "`python -m vectordb_bench.backend.filtered_dataset`) instead of the --custom-dataset-* settings",
        ),
    ]
    fixture_case: Annotated[
        str | None,
        click.option(
            "--fixture-case",
            type=str,
            default=None,
            is_eager=True,
            help="PerformanceCustomDataset with --fixture-dir: case_id from the fixture's manifest.json, "
            "e.g. 00_label_equal_0.01",
        ),
    ]
    payload_profile: Annotated[
        str,
        click.option(
            "--payload-profile",
            type=click.Choice([profile.value for profile in PayloadProfile]),
            help="Response payload profile for vector performance, cloud payload, and FTS cases",
            default="ids_only",
            show_default=True,
        ),
    ]
    bm25_k1: Annotated[
        float | None,
        click.option(
            "--bm25-k1",
            type=float,
            default=None,
            help="Optional BM25 k1 override for FTS cases. Omit to use the backend default.",
        ),
    ]
    bm25_b: Annotated[
        float | None,
        click.option(
            "--bm25-b",
            type=float,
            default=None,
            help="Optional BM25 b override for FTS cases. Omit to use the backend default.",
        ),
    ]
    fts_filter_rate: Annotated[
        float | None,
        click.option(
            "--fts-filter-rate",
            type=float,
            default=None,
            help=(
                "Optional FTS integer filter rate for FTSBm25Performance. "
                f"Only valid for large FTS datasets. Supported values: {SUPPORTED_FTS_FILTER_RATES}."
            ),
        ),
    ]
    cloud_filter_rate: Annotated[
        float | None,
        click.option(
            "--cloud-filter-rate",
            type=float,
            default=None,
            help="Optional int filter rate for CloudPayloadSearchCase and CloudColdLatencyCase",
        ),
    ]
    cloud_label_percentage: Annotated[
        float | None,
        click.option(
            "--cloud-label-percentage",
            type=float,
            default=None,
            help="Optional label percentage for CloudPayloadSearchCase and CloudColdLatencyCase",
        ),
    ]
    cloud_cold_query_count: Annotated[
        int,
        click.option(
            "--cloud-cold-query-count",
            type=int,
            default=1000,
            show_default=True,
            help="Number of serial queries per cold/warm pass for CloudColdLatencyCase",
        ),
    ]
    cloud_insert_duration: Annotated[
        float | None,
        click.option(
            "--cloud-insert-duration",
            type=float,
            default=None,
            help="Optional insert duration in seconds for CloudInsertCase",
        ),
    ]
    cloud_insert_readiness_timeout: Annotated[
        float | None,
        click.option(
            "--cloud-insert-readiness-timeout",
            type=float,
            default=None,
            help="Optional readiness polling timeout in seconds for CloudInsertCase",
        ),
    ]
    cloud_insert_readiness_poll_interval: Annotated[
        float | None,
        click.option(
            "--cloud-insert-readiness-poll-interval",
            type=float,
            default=None,
            help="Optional readiness polling interval in seconds for CloudInsertCase",
        ),
    ]
    tenant_count: Annotated[
        int,
        click.option(
            "--tenant-count",
            type=int,
            default=1000,
            show_default=True,
            help="Tenant count for CloudMultiTenantSearchCase",
        ),
    ]
    tenant_prefix: Annotated[
        str,
        click.option(
            "--tenant-prefix",
            type=str,
            default="tenant_",
            show_default=True,
            help="Tenant label prefix for CloudMultiTenantSearchCase",
        ),
    ]
    tenant_id_width: Annotated[
        int,
        click.option(
            "--tenant-id-width",
            type=int,
            default=4,
            show_default=True,
            help="Zero-padding width for CloudMultiTenantSearchCase tenant IDs",
        ),
    ]


class SVSBaseTypedDict(TypedDict):
    graph_degree: Annotated[
        int | None,
        click.option(
            "--graph_degree",
            type=int,
            help="Vamana graph degree (R parameter); valid range 16-256, default 64",
        ),
    ]
    alpha: Annotated[
        int | None,
        click.option(
            "--alpha",
            type=int,
            help="Pruning alpha, encoded as alpha*100 (e.g. 120 = 1.2); "
            "-1 = SVS library default; valid range -1 or 0-200",
        ),
    ]
    compression_type: Annotated[
        int | None,
        click.option(
            "--compression_type",
            type=int,
            help="Internal vector compression: 0=none, 1=leanvec, 2=lvq; default 0",
        ),
    ]
    compression_primary: Annotated[
        int | None,
        click.option(
            "--compression_primary",
            type=int,
            help="Primary quantization width: 4=UINT4, -4=INT4, 8=UINT8, -8=INT8",
        ),
    ]
    compression_secondary: Annotated[
        int | None,
        click.option(
            "--compression_secondary",
            type=int,
            help="LeanVec secondary quantization / LVQ residual width: "
            "4=UINT4, -4=INT4, 8=UINT8, -8=INT8, 0=no residual (LVQ only)",
        ),
    ]
    build_window_size: Annotated[
        int | None,
        click.option(
            "--build_window_size",
            type=int,
            help="Build-time search window size; -1 = 2 * graph_degree (default)",
        ),
    ]
    search_window_size: Annotated[
        int | None,
        click.option(
            "--search_window_size",
            type=int,
            help="Query-time search window size, applied via the svs.search_window_size session "
            "setting (not forwarded to index build); valid range 10-10000, default 100 "
            "(no -1-means-default sentinel here, unlike build_window_size)",
            is_eager=True,
        ),
    ]
    use_search_history: Annotated[
        bool | None,
        click.option(
            "--use-search-history/--skip-use-search-history",
            type=bool,
            default=None,
            help="Maintain visited-node history during search; default true",
            show_default=True,
        ),
    ]
    leanvec_dims: Annotated[
        int | None,
        click.option(
            "--leanvec_dims",
            type=int,
            help="LeanVec reduced dimensions; -1 = dimensions/2 (default); "
            "ignored unless compression_type=1 (leanvec)",
            is_eager=True,
        ),
    ]
    maintenance_work_mem: Annotated[
        str | None,
        click.option(
            "--maintenance-work-mem",
            type=str,
            help="Sets the maximum memory to be used for maintenance operations (index creation). "
            "Can be entered as string with unit like '64GB' or as an integer number of KB."
            "This will set the parameters: max_parallel_maintenance_workers,"
            " max_parallel_workers & table(parallel_workers)",
            required=False,
        ),
    ]
    max_parallel_workers: Annotated[
        int | None,
        click.option(
            "--max-parallel-workers",
            type=int,
            help="Sets the maximum number of parallel processes per maintenance operation (index creation)",
            required=False,
        ),
    ]
    normalize_cosine: Annotated[
        bool,
        click.option(
            "--normalize-cosine/--skip-normalize-cosine",
            type=bool,
            default=False,
            help="Normalize vectors before insert/search when dataset metric is COSINE",
            show_default=True,
        ),
    ]


class HNSWBaseTypedDict(TypedDict):
    m: Annotated[int | None, click.option("--m", type=int, help="hnsw m")]
    ef_construction: Annotated[
        int | None,
        click.option("--ef-construction", type=int, help="hnsw ef-construction"),
    ]


class AutoIndexLevelTypedDict(TypedDict):
    level: Annotated[
        int | None,
        click.option(
            "--level",
            type=click.IntRange(1, 10),
            default=None,
            help="AutoIndex search level (1-10).",
        ),
    ]


class HNSWBaseRequiredTypedDict(TypedDict):
    m: Annotated[int | None, click.option("--m", type=int, help="hnsw m", required=True)]
    ef_construction: Annotated[
        int | None,
        click.option("--ef-construction", type=int, help="hnsw ef-construction", required=True),
    ]


class HNSWFlavor1(HNSWBaseTypedDict):
    ef_search: Annotated[
        int | None,
        click.option("--ef-search", type=int, help="hnsw ef-search", is_eager=True),
    ]


class HNSWFlavor2(HNSWBaseTypedDict):
    ef_runtime: Annotated[
        int | None,
        click.option("--ef-runtime", type=int, help="hnsw ef-runtime"),
    ]


class HNSWFlavor3(HNSWBaseRequiredTypedDict):
    ef_search: Annotated[
        int | None,
        click.option("--ef-search", type=int, help="hnsw ef-search", required=True),
    ]


class HNSWFlavor4(HNSWBaseRequiredTypedDict):
    ef_search: Annotated[
        int | None,
        click.option("--ef-search", type=int, help="hnsw ef-search", required=True),
    ]
    index_type: Annotated[
        str | None,
        click.option(
            "--index-type",
            type=click.Choice(["HNSW", "HNSW_SQ", "HNSW_BQ"], case_sensitive=False),
            help="Type of index to use. Supported values: HNSW, HNSW_SQ, HNSW_BQ",
            required=True,
        ),
    ]


class HNSWFlavor5(HNSWBaseRequiredTypedDict):
    ef_search: Annotated[
        int | None,
        click.option("--ef-search", type=int, help="hnsw ef-search", required=True),
    ]
    index_type: Annotated[
        str | None,
        click.option(
            "--index-type",
            type=click.Choice(["HGraph"], case_sensitive=True),
            help="Type of index to use. Supported values: HGraph",
            required=True,
        ),
    ]
    use_reorder: Annotated[
        bool,
        click.option(
            "--use-reorder/--no-use-reorder",
            is_flag=True,
            type=bool,
            help="use reorder index",
            default=True,
            show_default=True,
        ),
    ]


class IVFFlatTypedDict(TypedDict):
    lists: Annotated[int | None, click.option("--lists", type=int, help="ivfflat lists")]
    probes: Annotated[int | None, click.option("--probes", type=int, help="ivfflat probes")]


class IVFFlatTypedDictN(TypedDict):
    nlist: Annotated[
        int | None,
        click.option("--lists", "nlist", type=int, help="ivfflat lists", required=True),
    ]
    nprobe: Annotated[
        int | None,
        click.option("--probes", "nprobe", type=int, help="ivfflat probes", required=True),
    ]


class OceanBaseIVFTypedDict(TypedDict):
    index_type: Annotated[
        str | None,
        click.option(
            "--index-type",
            type=click.Choice(["IVF_FLAT", "IVF_SQ8", "IVF_PQ"], case_sensitive=False),
            help="Type of index to use. Supported values: IVF_FLAT, IVF_SQ8, IVF_PQ",
            required=True,
        ),
    ]
    nlist: Annotated[
        int | None,
        click.option("--nlist", "nlist", type=int, help="Number of cluster centers", required=True),
    ]
    nbits: Annotated[
        int | None,
        click.option(
            "--nbits",
            "nbits",
            type=int,
            help="Number of bits used to encode the index of a sub-vector's centroid in the compressed representation",
        ),
    ]
    sample_per_nlist: Annotated[
        int | None,
        click.option(
            "--sample_per_nlist",
            "sample_per_nlist",
            type=int,
            help="The cluster centers are calculated by total sampling sample_per_nlist * nlist vectors",
            required=True,
        ),
    ]
    ivf_nprobes: Annotated[
        int | None,
        click.option(
            "--ivf_nprobes",
            "ivf_nprobes",
            type=str,
            help="How many clustering centers to search during the query",
            required=True,
        ),
    ]
    m: Annotated[
        int | None,
        click.option(
            "--m", "m", type=int, help="The number of sub-vectors that each data vector is divided into during IVF-PQ"
        ),
    ]


@click.group()
def cli(): ...


def run(
    db: DB,
    db_config: DBConfig,
    db_case_config: DBCaseConfig,
    **parameters: Unpack[CommonTypedDict],
):
    """Builds a single VectorDBBench Task and runs it, awaiting the task until finished.

    Args:
        db (DB)
        db_config (DBConfig)
        db_case_config (DBCaseConfig)
        **parameters: expects keys from CommonTypedDict
    """

    db_config = db_config.model_copy(
        update={"note": resolve_db_note(parameters["note"], parameters["note_file"])},
    )

    task = TaskConfig(
        db=db,
        db_config=db_config,
        db_case_config=select_cli_db_case_config(db, db_case_config, parameters["case_type"], parameters),
        case_config=CaseConfig(
            case_id=CaseType[parameters["case_type"]],
            payload_profile=get_case_payload_profile(parameters),
            k=parameters["k"],
            nq=parameters.get("nq", 1),
            concurrency_search_config=ConcurrencySearchConfig(
                concurrency_duration=parameters["concurrency_duration"],
                num_concurrency=[int(s) for s in parameters["num_concurrency"]],
                concurrency_timeout=parameters["concurrency_timeout"],
                serial_cooldown=parameters["serial_cooldown"],
            ),
            custom_case=get_custom_case_config(parameters),
        ),
        stages=parse_task_stages(
            (False if not parameters["load"] else parameters["drop_old"]),  # only drop old data if loading new data
            parameters["load"],
            parameters["search_serial"],
            parameters["search_concurrent"],
        ),
        load_concurrency=parameters["load_concurrency"],
        insert_batch_size=parameters["insert_batch_size"],
    )
    task_label = parameters["task_label"]

    log.info(f"Task:\n{pformat(task)}\n")
    if not parameters["dry_run"]:
        benchmark_runner.run([task], task_label)
        try:
            while benchmark_runner.has_running():
                time.sleep(1)
        except KeyboardInterrupt:
            log.warning("Ctrl+C received, stopping benchmark...")
            benchmark_runner.stop_running()
