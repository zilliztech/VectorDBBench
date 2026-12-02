"""Turn one case of a generated fixture into a PerformanceCustomDataset config."""

import json
import pathlib

from .generator import MANIFEST_FILE
from .spec import FORMAT_VERSION

PARQUET = ".parquet"


def custom_case_config(
    fixture_dir: str | pathlib.Path, case_id: str, load_timeout: float, optimize_timeout: float | None
) -> dict:
    """The PerformanceCustomDataset `custom_case` for `case_id` of the fixture in `fixture_dir`.

    It holds everything the case needs (absolute dataset path, filter, ground-truth file), so a
    saved result can be rebuilt without reading manifest.json again.
    """
    root = pathlib.Path(fixture_dir).resolve()
    manifest_path = root / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format_version") != FORMAT_VERSION:
        msg = f"{manifest_path}: unsupported format_version {manifest.get('format_version')!r}"
        raise ValueError(msg)
    cases = {case["case_id"]: case for case in manifest["cases"]}
    if case_id not in cases:
        msg = f"{manifest_path} has no case {case_id!r}; available: {', '.join(cases)}"
        raise ValueError(msg)
    case = cases[case_id]
    spec = manifest["spec"]
    files = manifest["files"]
    fields = manifest["fields"]
    condition = case["condition"]
    if condition["op"] == "==":
        filter_config = {"type": "label_equal", "field": condition["field"], "value": condition["value"]}
    else:
        filter_config = {
            "type": "int_range",
            "field": condition["field"],
            "low": condition["low"],
            "high_exclusive": condition["high_exclusive"],
        }
    filter_config["gt_name"] = case["groundtruth_file"].removesuffix(PARQUET)
    filter_config["matching_rows"] = case["matching_rows"]
    return {
        "name": f"Filtered fixture {case_id} - {spec['name']}",
        "description": f"{case['expr']} (actual selectivity {case['actual_selectivity'] * 100:.2f}%)",
        "load_timeout": load_timeout,
        "optimize_timeout": optimize_timeout,
        "dataset_config": {
            "name": spec["name"],
            "dir": str(root),
            "size": spec["num_train"],
            "dim": spec["dim"],
            "metric_type": spec["metric_type"],
            "file_count": 1,
            "use_shuffled": False,
            "with_gt": True,
            "train_name": files["train"].removesuffix(PARQUET),
            "test_name": files["test"].removesuffix(PARQUET),
            "gt_name": files["groundtruth"].removesuffix(PARQUET),
            "scalar_labels_name": files["scalar_labels"].removesuffix(PARQUET),
            "train_id_name": fields["id"],
            "train_col_name": fields["vector"],
            "test_col_name": fields["vector"],
            "gt_col_name": fields["neighbors"],
        },
        "filter_config": filter_config,
        "filter_metadata": {
            "fixture": spec["name"],
            "case_id": case_id,
            "expr": case["expr"],
            "target_selectivity": case["target_selectivity"],
            "actual_selectivity": case["actual_selectivity"],
            "matching_rows": case["matching_rows"],
            "queries_with_fewer_than_k": case["queries_with_fewer_than_k"],
            "queries_with_no_unfiltered_match": case["queries_with_no_unfiltered_match"],
            "expected_queries_with_no_unfiltered_match_if_independent": case[
                "expected_queries_with_no_unfiltered_match_if_independent"
            ],
            "labels": spec["labels"],
            "int_attr": spec["int_attr"],
            "seed": spec["seed"],
        },
    }
