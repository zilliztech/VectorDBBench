from enum import StrEnum
from typing import ClassVar

from ..base import BaseModel


class FilterOp(StrEnum):
    NumGE = "NumGE"  # test ">="
    StrEqual = "Label"  # test "=="
    NumRange = "NumRange"  # test "low <= value < high"
    NonFilter = "NonFilter"


def _to_percent(rate: float) -> float:
    # 0.29 * 100 is 28.999999999999996, which int() would cut down to 28
    return round(rate * 100, 6)


class Filter(BaseModel):
    type: FilterOp
    filter_rate: float = 0.0
    # An explicit filter's ground truth can be narrower than K when fewer rows match.
    allows_short_groundtruth: ClassVar[bool] = False

    @property
    def groundtruth_file(self) -> str:
        raise NotImplementedError


class NonFilter(Filter):
    type: FilterOp = FilterOp.NonFilter
    filter_rate: float = 0.0
    gt_file_name: str = "neighbors.parquet"

    @property
    def groundtruth_file(self) -> str:
        return self.gt_file_name


non_filter = NonFilter()


class IntFilter(Filter):
    """
    compatible with older int-filter cases
    filter expr: int_field >= int_value (dataset_size * filter_rate)
    """

    type: FilterOp = FilterOp.NumGE
    int_field: str = "id"
    int_value: int

    @property
    def groundtruth_file(self) -> str:
        if self.filter_rate == 0.01:
            return "neighbors_head_1p.parquet"
        if self.filter_rate == 0.99:
            return "neighbors_tail_1p.parquet"
        msg = f"Not Support Int Filter - {self.filter_rate}"
        raise RuntimeError(msg)


class NewIntFilter(Filter):
    type: FilterOp = FilterOp.NumGE
    int_field: str = "id"
    int_value: int

    @property
    def int_rate(self) -> str:
        r = _to_percent(self.filter_rate)
        if 1 <= r <= 99:
            return f"int_{int(r)}p"
        return f"int_{r:.1f}p"

    @property
    def groundtruth_file(self) -> str:
        return f"neighbors_{self.int_rate}.parquet"


class LabelFilter(Filter):
    """
    filter expr: label_field == label_value, like `color == "red"`
    """

    type: FilterOp = FilterOp.StrEqual
    label_field: str = "labels"
    label_percentage: float

    @property
    def label_value(self) -> str:
        p = _to_percent(self.label_percentage)
        if p >= 1:
            return f"label_{int(p)}p"  # such as 5p, 20p, 1p, ...
        return f"label_{p:.1f}p"  # such as 0.1p, 0.5p, ...

    def __init__(self, label_percentage: float, **kwargs):
        filter_rate = 1.0 - label_percentage
        super().__init__(filter_rate=filter_rate, label_percentage=label_percentage, **kwargs)

    @property
    def groundtruth_file(self) -> str:
        return f"neighbors_{self.label_field}_{self.label_value}.parquet"


class ExplicitLabelFilter(LabelFilter):
    """`label_field == label_value` with an explicit value and ground-truth file.

    Used by a custom dataset's filter (e.g. one case of a generated filtered fixture) instead of
    the `label_{p}p` naming, so any client that supports label filters runs it unchanged.
    """

    allows_short_groundtruth: ClassVar[bool] = True
    explicit_label_value: str
    gt_file_name: str
    # Ground-truth rows are min(K, matching_rows) wide; a narrower row means the ground truth's K is too small.
    matching_rows: int

    def __init__(self, label_value: str, selectivity: float, gt_file_name: str, matching_rows: int, **kwargs):
        super().__init__(
            label_percentage=selectivity,
            explicit_label_value=label_value,
            gt_file_name=gt_file_name,
            matching_rows=matching_rows,
            **kwargs,
        )

    @property
    def label_value(self) -> str:
        return self.explicit_label_value

    @property
    def groundtruth_file(self) -> str:
        return self.gt_file_name


class IntRangeFilter(Filter):
    """filter expr: low <= int_field < high_exclusive, with an explicit ground-truth file."""

    allows_short_groundtruth: ClassVar[bool] = True
    type: FilterOp = FilterOp.NumRange
    int_field: str = "int_attr"
    low: int
    high_exclusive: int
    gt_file_name: str
    matching_rows: int

    @property
    def groundtruth_file(self) -> str:
        return self.gt_file_name
