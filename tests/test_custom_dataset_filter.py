import pytest

from vectordb_bench.backend.cases import CaseType, PerformanceCustomDataset
from vectordb_bench.backend.filter import LabelFilter, NewIntFilter
from vectordb_bench.models import CaseConfig


def _custom_case_kwargs(**overrides):
    kwargs = {
        "name": "custom-ds",
        "description": "",
        "load_timeout": 1.0,
        "optimize_timeout": 1.0,
        "dataset_config": {
            "name": "custom-ds",
            "dir": "/tmp/custom-ds",
            "size": 1000,
            "dim": 128,
            "metric_type": "L2",
            "file_count": 1,
        },
    }
    kwargs.update(overrides)
    return kwargs


def test_custom_dataset_filter_sets_filter_rate_from_label_percentage():
    case = PerformanceCustomDataset(**_custom_case_kwargs(use_filter=True, label_percentage=0.01))
    assert case.filter_rate == pytest.approx(0.99)
    assert isinstance(case.filters, LabelFilter)
    assert case.filters.filter_rate == pytest.approx(0.99)


def test_custom_dataset_filter_matches_label_filter_formula():
    case = PerformanceCustomDataset(**_custom_case_kwargs(use_filter=True, label_percentage=0.2))
    assert case.filter_rate == pytest.approx(LabelFilter(label_percentage=0.2).filter_rate)


def test_custom_dataset_without_filter_leaves_filter_rate_unset():
    case = PerformanceCustomDataset(**_custom_case_kwargs(use_filter=False))
    assert case.filter_rate is None


def test_case_config_builds_custom_dataset_with_filter_rate():
    case = CaseConfig(
        case_id=CaseType.PerformanceCustomDataset,
        custom_case=_custom_case_kwargs(use_filter=True, label_percentage=0.5),
    ).case
    assert case.filter_rate == pytest.approx(0.5)


# 0.29 * 100, 0.57 * 100 and 0.58 * 100 all land just below the whole number in floating point
@pytest.mark.parametrize(("percentage", "expected"), [(0.29, 29), (0.57, 57), (0.58, 58), (0.2, 20), (0.125, 12)])
def test_label_filter_names_use_the_whole_percentage(percentage, expected):
    label_filter = LabelFilter(label_percentage=percentage)
    assert label_filter.label_value == f"label_{expected}p"
    assert label_filter.groundtruth_file == f"neighbors_labels_label_{expected}p.parquet"


@pytest.mark.parametrize(("filter_rate", "expected"), [(0.29, "29"), (0.57, "57"), (0.58, "58"), (0.9, "90")])
def test_int_filter_names_use_the_whole_percentage(filter_rate, expected):
    int_filter = NewIntFilter(filter_rate=filter_rate, int_value=0)
    assert int_filter.int_rate == f"int_{expected}p"
    assert int_filter.groundtruth_file == f"neighbors_int_{expected}p.parquet"


def test_filter_names_keep_fractional_percentages():
    assert LabelFilter(label_percentage=0.001).label_value == "label_0.1p"
    assert NewIntFilter(filter_rate=0.995, int_value=0).int_rate == "int_99.5p"
