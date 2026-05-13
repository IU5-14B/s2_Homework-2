import csv
import math
import os

import numpy as np


MAJOR_VERTICAL_GRID_SECONDS = 60.0
OUTPUT_DT_SEC = 1.0


def calibrate_and_save(
    results_dir,
    input_name,
    image_shape,
    grid_geometry,
    segmentation_result,
):
    height, width = image_shape[:2]
    separator_y = segmentation_result["separator_y"]

    vertical_step_px = grid_geometry["vertical_step_px"]
    if not np.isfinite(vertical_step_px) or vertical_step_px <= 0.0:
        vertical_step_px = width / 17.0

    seconds_per_pixel = MAJOR_VERTICAL_GRID_SECONDS / vertical_step_px
    duration_sec = (width - 1) * seconds_per_pixel

    first_scale = build_first_graph_scale(grid_geometry["horizontal_positions"], separator_y)
    second_scale = build_second_graph_scale(grid_geometry["horizontal_positions"], separator_y, height)

    first_trace = trace_to_calibrated_rows(
        segmentation_result["first_points"],
        seconds_per_pixel,
        first_scale,
        "graph1_bpm",
    )
    second_trace = trace_to_calibrated_rows(
        segmentation_result["second_points"],
        seconds_per_pixel,
        second_scale,
        "graph2_value",
    )

    result_rows = build_regular_result(first_trace, second_trace, duration_sec)

    save_calibrated_trace(
        os.path.join(results_dir, "first_graph_timeseries.csv"),
        first_trace,
        "graph1_bpm",
    )
    save_calibrated_trace(
        os.path.join(results_dir, "second_graph_timeseries.csv"),
        second_trace,
        "graph2_value",
    )
    save_result_csv(os.path.join(results_dir, "result.csv"), result_rows)
    save_report(
        os.path.join(results_dir, "final_report.md"),
        input_name,
        width,
        height,
        grid_geometry,
        separator_y,
        seconds_per_pixel,
        duration_sec,
        first_scale,
        second_scale,
        first_trace,
        second_trace,
        result_rows,
    )

    return {
        "seconds_per_pixel": seconds_per_pixel,
        "duration_sec": duration_sec,
        "first_scale": first_scale,
        "second_scale": second_scale,
        "first_trace": first_trace,
        "second_trace": second_trace,
        "result_rows": result_rows,
    }


def build_first_graph_scale(horizontal_positions, separator_y):
    top_lines = [y for y in sorted(horizontal_positions) if y < separator_y - 25]

    if len(top_lines) >= 6:
        reference_y = top_lines[1] if len(top_lines) >= 2 else top_lines[0]
        reference_value = 210.0 if len(top_lines) >= 2 else 240.0
        spacing_px = _median_step(top_lines[:7])
    else:
        reference_y = separator_y * 0.145
        reference_value = 210.0
        spacing_px = separator_y / 7.0

    value_per_pixel = -30.0 / spacing_px

    return {
        "reference_y": float(reference_y),
        "reference_value": reference_value,
        "spacing_px": float(spacing_px),
        "value_per_pixel": float(value_per_pixel),
        "unit": "bpm",
        "description": "upper scale: 30 bpm per major horizontal grid cell",
    }


def build_second_graph_scale(horizontal_positions, separator_y, image_height):
    lower_lines = [y for y in sorted(horizontal_positions) if y >= separator_y - 8]

    if len(lower_lines) >= 4:
        reference_y = lower_lines[0]
        reference_value = 100.0
        spacing_px = _median_step(lower_lines[:5])
    else:
        reference_y = float(separator_y)
        reference_value = 100.0
        spacing_px = (image_height - separator_y) / 4.0

    value_per_pixel = -25.0 / spacing_px

    return {
        "reference_y": float(reference_y),
        "reference_value": reference_value,
        "spacing_px": float(spacing_px),
        "value_per_pixel": float(value_per_pixel),
        "unit": "visible scale units",
        "description": "lower scale: 25 units per major horizontal grid cell, 100..0",
    }


def trace_to_calibrated_rows(points, seconds_per_pixel, value_scale, value_column):
    rows = []
    for sample_idx, (x_px, y_px) in enumerate(points):
        time_sec = float(x_px) * seconds_per_pixel
        value = pixel_to_value(y_px, value_scale)
        rows.append(
            {
                "sample_idx": sample_idx,
                "x_px": float(x_px),
                "y_px": float(y_px),
                "time_sec": time_sec,
                value_column: value,
            }
        )
    return rows


def pixel_to_value(y_px, scale):
    return scale["reference_value"] + (float(y_px) - scale["reference_y"]) * scale["value_per_pixel"]


def build_regular_result(first_trace, second_trace, duration_sec):
    end_time = math.floor(duration_sec / OUTPUT_DT_SEC) * OUTPUT_DT_SEC
    time_grid = np.arange(0.0, end_time + OUTPUT_DT_SEC * 0.5, OUTPUT_DT_SEC)

    first_values = interpolate_rows(first_trace, time_grid, "graph1_bpm")
    second_values = interpolate_rows(second_trace, time_grid, "graph2_value")

    rows = []
    for sample_idx, time_sec in enumerate(time_grid):
        rows.append(
            {
                "sample_idx": sample_idx,
                "time_sec": float(time_sec),
                "graph1_bpm": float(first_values[sample_idx]),
                "graph2_value": float(second_values[sample_idx]),
            }
        )

    return rows


def interpolate_rows(rows, time_grid, value_column):
    if not rows:
        return np.full(time_grid.shape[0], np.nan, dtype=np.float64)

    times = np.array([row["time_sec"] for row in rows], dtype=np.float64)
    values = np.array([row[value_column] for row in rows], dtype=np.float64)
    order = np.argsort(times)
    times = times[order]
    values = values[order]

    unique_times, unique_indices = np.unique(times, return_index=True)
    unique_values = values[unique_indices]
    return np.interp(time_grid, unique_times, unique_values)


def save_points_csv(path, points):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["x_px", "y_px"])
        writer.writerows(points)


def save_calibrated_trace(path, rows, value_column):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as csv_file:
        fieldnames = ["sample_idx", "x_px", "y_px", "time_sec", value_column]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "sample_idx": row["sample_idx"],
                    "x_px": _format_float(row["x_px"]),
                    "y_px": _format_float(row["y_px"]),
                    "time_sec": _format_float(row["time_sec"]),
                    value_column: _format_float(row[value_column]),
                }
            )


def save_result_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as csv_file:
        fieldnames = ["sample_idx", "time_sec", "graph1_bpm", "graph2_value"]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "sample_idx": row["sample_idx"],
                    "time_sec": _format_float(row["time_sec"]),
                    "graph1_bpm": _format_float(row["graph1_bpm"]),
                    "graph2_value": _format_float(row["graph2_value"]),
                }
            )


def save_report(
    path,
    input_name,
    width,
    height,
    grid_geometry,
    separator_y,
    seconds_per_pixel,
    duration_sec,
    first_scale,
    second_scale,
    first_trace,
    second_trace,
    result_rows,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    first_values = np.array([row["graph1_bpm"] for row in first_trace], dtype=np.float64)
    second_values = np.array([row["graph2_value"] for row in second_trace], dtype=np.float64)

    with open(path, "w", encoding="utf-8") as report_file:
        report_file.write("# Финальные выводы\n\n")
        report_file.write(f"- Входное изображение: `{input_name}`.\n")
        report_file.write(f"- Размерность изображения: `{width}x{height}` px.\n")
        report_file.write(f"- Горизонтальная ориентация: изображение обработано как landscape.\n")
        report_file.write(f"- Разделитель графиков: `y={separator_y}` px.\n")
        report_file.write(
            f"- Вертикальная сетка: `{grid_geometry['vertical_step_px']:.3f}` px "
            "на одну крупную клетку.\n"
        )
        report_file.write(
            "- Длительность рассчитана по стандартной шкале КТГ: "
            "одна крупная вертикальная клетка = 60 секунд.\n"
        )
        report_file.write(
            f"- Длительность фрагмента: `{duration_sec:.2f}` sec "
            f"(`{duration_sec / 60.0:.2f}` min).\n"
        )
        report_file.write(f"- Строк в `result.csv`: `{len(result_rows)}`.\n")
        report_file.write(
            f"- Первый график: `{_format_range(first_values)}` {first_scale['unit']}.\n"
        )
        report_file.write(
            f"- Второй график: `{_format_range(second_values)}` {second_scale['unit']}.\n\n"
        )
        report_file.write("## Файлы результата\n\n")
        report_file.write("- `results/result.csv` — итоговый регулярный временной ряд с шагом 1 секунда.\n")
        report_file.write("- `results/first_graph_timeseries.csv` — точки первого графика в пикселях и значениях шкалы.\n")
        report_file.write("- `results/second_graph_timeseries.csv` — точки второго графика в пикселях и значениях шкалы.\n")
        report_file.write("- `results/debug/` — проверочные маски, панели и overlay-изображения.\n")


def _median_step(values):
    values = np.array(sorted(values), dtype=np.float64)
    if values.shape[0] < 2:
        return 1.0
    diffs = np.diff(values)
    diffs = diffs[diffs > 10.0]
    return float(np.median(diffs)) if diffs.shape[0] else 1.0


def _format_float(value):
    if not np.isfinite(value):
        return "NaN"
    if abs(value) < 0.5e-6:
        return "0.000000"
    return f"{float(value):.6f}"


def _format_range(values):
    finite = values[np.isfinite(values)]
    if finite.shape[0] == 0:
        return "NaN..NaN"
    return f"{float(np.min(finite)):.3f}..{float(np.max(finite)):.3f}"
