from unittest.mock import MagicMock

from vectordb_bench.frontend.components.qps_recall import charts


def test_peak_selection_keeps_ties_and_returns_every_other_run_once():
    data = [
        {"db_name": name, "recall": recall, "qps": qps, "run": i}
        for i, (name, recall, qps) in enumerate(
            [
                ("B", 0.80, 2),
                ("A", 0.81, 1),
                ("A", 0.82, 4),
                ("B", 0.83, 3),
                ("A", 0.84, 4),
                ("A", 0.85, 2),
                ("A", 0.85, 3),
                ("B", 0.86, 1),
            ]
        )
    ]

    selected, remaining = charts.drawBestperformance(data, "qps", "db_name")

    assert [row["run"] for row in selected] == [2, 4, 6, 3, 7]
    assert [row["run"] for row in remaining] == [0, 1, 5]


def test_chart_groups_non_peak_markers_without_connecting_them():
    data = [
        {"db_name": name, "recall": recall, "qps": qps}
        for name in ["A", "B"]
        for recall, qps in [(0.95, 9), (0.8, 1), (0.9, 2), (0.97, 7)]
    ]
    st = MagicMock()
    charts.drawlinechart(st, data, "qps", key="test")
    figure = st.plotly_chart.call_args.args[0]
    for name in ("A", "B"):
        traces = [trace for trace in figure.data if trace.name == name]
        assert len(traces) == 2
        line, markers = traces
        assert list(line.x) == [0.95, 0.97]
        assert list(line.y) == [9, 7]
        assert markers.mode == "markers"
        assert list(markers.x) == [0.8, 0.9]
        assert list(markers.y) == [1, 2]
        assert markers.marker.color == line.line.color
        assert not markers.showlegend
