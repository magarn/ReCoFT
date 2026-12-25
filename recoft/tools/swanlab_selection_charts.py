"""Native SwanLab charts for full-space SVD channel selection."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


QKV_PROJECTIONS = ("q_proj", "k_proj", "v_proj")
QKV_DISPLAY_NAMES = {
    "q_proj": "Q",
    "k_proj": "K",
    "v_proj": "V",
}


@dataclass(frozen=True)
class FullSpaceSelectionSummary:
    """Counts needed to visualize full-space Q/K/V channel selection."""

    layer_indices: Tuple[int, ...]
    layer_counts: Tuple[int, ...]
    qkv_counts_by_layer: Mapping[int, Mapping[str, int]]
    qkv_total_counts: Mapping[str, int]

    @property
    def total_selected_channels(self) -> int:
        return sum(self.layer_counts)


def _selected_count(result: Any) -> int:
    indices = getattr(result, "indices", result)
    numel = getattr(indices, "numel", None)
    if callable(numel):
        return int(numel())
    return int(len(indices))


def _matrix_key(key: Any, result: Any) -> Optional[Tuple[str, int]]:
    candidate = getattr(result, "matrix_key", key)
    if not isinstance(candidate, tuple) or len(candidate) != 2:
        return None
    return str(candidate[0]), int(candidate[1])


def _resolve_layer_indices(
    result_layers: Sequence[int],
    layer_range: Optional[Tuple[int, Optional[int]]],
) -> Tuple[int, ...]:
    layers = set(int(layer) for layer in result_layers)
    if layer_range is not None:
        start, end = int(layer_range[0]), layer_range[1]
        if end is not None:
            end = int(end)
            if end <= start:
                raise ValueError(
                    f"Invalid layer range for chart logging: [{start}, {end}).")
            layers.update(range(start, end))
    return tuple(sorted(layers))


def summarize_fullspace_selection(
    selection_results: Mapping[Any, Any],
    *,
    layer_range: Optional[Tuple[int, Optional[int]]] = None,
) -> FullSpaceSelectionSummary:
    """Aggregate Q/K/V selected-channel counts without touching activations."""
    qkv_counts_by_layer: Dict[int, Dict[str, int]] = {}

    for key, result in selection_results.items():
        matrix_key = _matrix_key(key, result)
        if matrix_key is None:
            continue
        projection_name, layer_index = matrix_key
        if projection_name not in QKV_PROJECTIONS:
            continue

        layer_counts = qkv_counts_by_layer.setdefault(
            layer_index, {projection: 0 for projection in QKV_PROJECTIONS})
        layer_counts[projection_name] += _selected_count(result)

    layer_indices = _resolve_layer_indices(
        tuple(qkv_counts_by_layer), layer_range)
    for layer_index in layer_indices:
        qkv_counts_by_layer.setdefault(
            layer_index, {projection: 0 for projection in QKV_PROJECTIONS})

    layer_counts = tuple(
        sum(qkv_counts_by_layer[layer_index][projection]
            for projection in QKV_PROJECTIONS)
        for layer_index in layer_indices)
    qkv_total_counts = {
        projection: sum(qkv_counts_by_layer[layer_index][projection]
                        for layer_index in layer_indices)
        for projection in QKV_PROJECTIONS
    }
    return FullSpaceSelectionSummary(
        layer_indices=layer_indices,
        layer_counts=layer_counts,
        qkv_counts_by_layer=qkv_counts_by_layer,
        qkv_total_counts=qkv_total_counts,
    )


def _bar_chart(title, labels, values, *, y_axis_name, charts, opts):
    chart = charts.Bar()
    chart.add_xaxis(list(labels))
    chart.add_yaxis("Selected channels", list(values), category_gap="30%")
    chart.set_global_opts(
        title_opts=opts.TitleOpts(title=title),
        tooltip_opts=opts.TooltipOpts(trigger="axis"),
        xaxis_opts=opts.AxisOpts(name="Layer"),
        yaxis_opts=opts.AxisOpts(name=y_axis_name, min_=0),
    )
    return chart


def _pie_or_bar_chart(title, labels, values, *, charts, opts):
    if sum(values) > 0:
        try:
            chart = charts.Pie()
            chart.add(
                "Selected channels",
                list(zip(labels, values)),
                radius=["35%", "65%"],
                label_opts=opts.LabelOpts(
                    is_show=len(labels) <= 8,
                    formatter="{b}: {c} ({d}%)",
                ),
            )
            chart.set_global_opts(
                title_opts=opts.TitleOpts(title=title),
                tooltip_opts=opts.TooltipOpts(trigger="item"),
                legend_opts=opts.LegendOpts(
                    type_="scroll",
                    orient="vertical",
                    pos_left="left",
                ),
            )
            return chart
        except Exception as error:
            logging.warning(
                "SwanLab pie chart failed (%s); using a bar chart.", error)

    return _bar_chart(
        title,
        labels,
        values,
        y_axis_name="Selected channels",
        charts=charts,
        opts=opts,
    )


def _layer_labels_and_counts(
    summary: FullSpaceSelectionSummary,
) -> Tuple[Sequence[str], Sequence[int]]:
    if summary.layer_indices:
        return (
            [str(layer_index) for layer_index in summary.layer_indices],
            list(summary.layer_counts),
        )
    return ["No selection"], [0]


def build_fullspace_selection_charts(
    summary: FullSpaceSelectionSummary,
) -> Dict[str, Any]:
    """Build pyecharts objects, preferring Pie and using Bar for zero totals."""
    from pyecharts import charts
    from pyecharts import options as opts

    layer_labels, layer_counts = _layer_labels_and_counts(summary)
    charts_by_name: Dict[str, Any] = {
        "channel_count_by_layer_distribution": _pie_or_bar_chart(
            "Selected channels by transformer layer",
            layer_labels,
            layer_counts,
            charts=charts,
            opts=opts,
        ),
    }

    line_chart = charts.Line()
    line_chart.add_xaxis(list(layer_labels))
    line_chart.add_yaxis(
        "Selected channels",
        list(layer_counts),
        is_symbol_show=True,
        symbol_size=7,
    )
    line_chart.set_global_opts(
        title_opts=opts.TitleOpts(
            title="Selected channels by transformer layer"),
        tooltip_opts=opts.TooltipOpts(trigger="axis"),
        xaxis_opts=opts.AxisOpts(name="Layer"),
        yaxis_opts=opts.AxisOpts(name="Selected channels", min_=0),
    )
    charts_by_name["channel_count_by_layer_line"] = line_chart

    qkv_labels = [
        QKV_DISPLAY_NAMES[projection] for projection in QKV_PROJECTIONS
    ]
    qkv_totals = [
        summary.qkv_total_counts[projection] for projection in QKV_PROJECTIONS
    ]
    charts_by_name["qkv_total_distribution"] = _pie_or_bar_chart(
        "All-layer Q/K/V selected-channel ratio",
        qkv_labels,
        qkv_totals,
        charts=charts,
        opts=opts,
    )

    for layer_index in summary.layer_indices:
        qkv_counts = summary.qkv_counts_by_layer[layer_index]
        values = [
            qkv_counts[projection] for projection in QKV_PROJECTIONS
        ]
        charts_by_name[
            f"qkv_by_layer/layer_{layer_index:02d}_distribution"
        ] = _pie_or_bar_chart(
            f"Layer {layer_index} Q/K/V selected-channel ratio",
            qkv_labels,
            values,
            charts=charts,
            opts=opts,
        )
    return charts_by_name


def _selection_scalar_metrics(
    summary: FullSpaceSelectionSummary,
) -> Dict[str, int]:
    metrics = {
        "selection/total_selected_channels": summary.total_selected_channels,
    }
    for projection in QKV_PROJECTIONS:
        metrics[f"selection/qkv_total/{projection}"] = (
            summary.qkv_total_counts[projection])
    for layer_index, layer_count in zip(
        summary.layer_indices, summary.layer_counts
    ):
        metrics[f"selection/layer_channel_count/layer_{layer_index:02d}"] = (
            layer_count)
    return metrics


def log_fullspace_selection_charts(
    selection_results: Mapping[Any, Any],
    *,
    swanlab_module: Any,
    enabled: bool,
    step: int,
    global_rank: int,
    layer_range: Optional[Tuple[int, Optional[int]]] = None,
) -> bool:
    """Upload one rank-0 event containing charts and scalar selection counts."""
    if not enabled or global_rank != 0:
        return enabled

    try:
        summary = summarize_fullspace_selection(
            selection_results, layer_range=layer_range)
        metrics: Dict[str, Any] = _selection_scalar_metrics(summary)
        for chart_name, chart in build_fullspace_selection_charts(
            summary
        ).items():
            metrics[f"selection/{chart_name}"] = swanlab_module.ECharts(chart)
        swanlab_module.log(metrics, step=int(step))
    except Exception as error:
        logging.warning("SwanLab selection-chart logging failed: %s", error)
        return False
    return True
