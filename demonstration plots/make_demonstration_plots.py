from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ModuleNotFoundError:
    HAS_MATPLOTLIB = False


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
DEBUG_DIR = RESULTS_DIR / "debug"

FIRST_PANEL_PATH = RESULTS_DIR / "first_graph.png"
SECOND_PANEL_PATH = RESULTS_DIR / "second_graph.png"
FIRST_POINTS_PATH = DEBUG_DIR / "first_graph_points.csv"
SECOND_POINTS_PATH = DEBUG_DIR / "second_graph_points.csv"
FIRST_TIMESERIES_PATH = RESULTS_DIR / "first_graph_timeseries.csv"
SECOND_TIMESERIES_PATH = RESULTS_DIR / "second_graph_timeseries.csv"
RESULT_CSV_PATH = RESULTS_DIR / "result.csv"

FIRST_TRACE_PATH = SCRIPT_DIR / "first_trace_from_coordinates.png"
SECOND_TRACE_PATH = SCRIPT_DIR / "second_trace_from_coordinates.png"
FIRST_OVERLAY_PATH = SCRIPT_DIR / "first_trace_overlay.png"
SECOND_OVERLAY_PATH = SCRIPT_DIR / "second_trace_overlay.png"
CALIBRATED_TIMESERIES_PATH = SCRIPT_DIR / "calibrated_timeseries.png"
SUMMARY_PATH = SCRIPT_DIR / "demonstration_summary.png"

TRACE_COLOR = (20, 20, 20)
FIRST_OVERLAY_COLOR = (20, 40, 230)
SECOND_OVERLAY_COLOR = (230, 80, 20)
GRID_COLOR = (235, 215, 215)
MAX_CONNECTED_X_GAP_PX = 3


def main() -> None:
    SCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    first_panel = load_image(FIRST_PANEL_PATH)
    second_panel = load_image(SECOND_PANEL_PATH)
    first_points = load_points(FIRST_POINTS_PATH)
    second_points_global = load_points(SECOND_POINTS_PATH)
    second_y_offset = first_panel.shape[0]
    second_points = translate_points(second_points_global, dy=-second_y_offset)

    first_trace = build_coordinate_trace_image(first_panel.shape, first_points)
    second_trace = build_coordinate_trace_image(second_panel.shape, second_points)
    first_overlay = build_overlay_image(first_panel, first_points, FIRST_OVERLAY_COLOR)
    second_overlay = build_overlay_image(second_panel, second_points, SECOND_OVERLAY_COLOR)

    save_image(FIRST_TRACE_PATH, first_trace)
    save_image(SECOND_TRACE_PATH, second_trace)
    save_image(FIRST_OVERLAY_PATH, first_overlay)
    save_image(SECOND_OVERLAY_PATH, second_overlay)

    save_calibrated_timeseries_plot()
    save_summary_image(first_trace, second_trace, first_overlay, second_overlay)

    print_saved(FIRST_TRACE_PATH)
    print_saved(SECOND_TRACE_PATH)
    print_saved(FIRST_OVERLAY_PATH)
    print_saved(SECOND_OVERLAY_PATH)
    print_saved(CALIBRATED_TIMESERIES_PATH)
    print_saved(SUMMARY_PATH)


def load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return image


def load_points(path: Path) -> np.ndarray:
    rows: list[tuple[int, int]] = []

    with path.open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            rows.append((int(round(float(row["x_px"]))), int(round(float(row["y_px"])))))

    if not rows:
        return np.empty((0, 2), dtype=np.int32)

    return np.array(rows, dtype=np.int32)


def translate_points(points: np.ndarray, dx: int = 0, dy: int = 0) -> np.ndarray:
    if points.shape[0] == 0:
        return points.copy()

    translated = points.copy()
    translated[:, 0] += dx
    translated[:, 1] += dy
    return translated


def build_coordinate_trace_image(panel_shape: tuple[int, int, int], points: np.ndarray) -> np.ndarray:
    height, width = panel_shape[:2]
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    draw_soft_grid(canvas)
    draw_trace(canvas, points, TRACE_COLOR, thickness=2)
    return canvas


def build_overlay_image(panel: np.ndarray, points: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    overlay = panel.copy()
    trace_layer = np.zeros_like(panel)
    draw_trace(trace_layer, points, color, thickness=3)
    mask = np.any(trace_layer > 0, axis=2)
    overlay[mask] = cv2.addWeighted(panel[mask], 0.30, trace_layer[mask], 0.70, 0)
    return overlay


def draw_soft_grid(image: np.ndarray) -> None:
    height, width = image.shape[:2]

    for x in range(0, width, 40):
        color = GRID_COLOR if x % 200 else (220, 185, 185)
        cv2.line(image, (x, 0), (x, height - 1), color, 1)

    for y in range(0, height, 40):
        color = GRID_COLOR if y % 200 else (220, 185, 185)
        cv2.line(image, (0, y), (width - 1, y), color, 1)


def draw_trace(image: np.ndarray, points: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
    if points.shape[0] == 0:
        return

    height, width = image.shape[:2]
    clipped = points.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0, width - 1)
    clipped[:, 1] = np.clip(clipped[:, 1], 0, height - 1)

    for segment in split_into_connected_segments(clipped):
        if segment.shape[0] == 1:
            x, y = segment[0]
            cv2.circle(image, (int(x), int(y)), max(1, thickness), color, -1, lineType=cv2.LINE_AA)
            continue

        cv2.polylines(
            image,
            [segment.reshape(-1, 1, 2)],
            isClosed=False,
            color=color,
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )


def split_into_connected_segments(points: np.ndarray) -> list[np.ndarray]:
    if points.shape[0] <= 1:
        return [points]

    segments = []
    start = 0

    for index in range(1, points.shape[0]):
        x_gap = abs(int(points[index, 0]) - int(points[index - 1, 0]))
        if x_gap > MAX_CONNECTED_X_GAP_PX:
            segments.append(points[start:index])
            start = index

    segments.append(points[start:])
    return segments


def save_calibrated_timeseries_plot() -> None:
    if RESULT_CSV_PATH.exists():
        rows = load_numeric_csv(RESULT_CSV_PATH, ["time_sec", "graph1_bpm", "graph2_value"])
        graph1_rows = rows[:, [0, 1]] if rows.shape[0] else np.empty((0, 2), dtype=np.float64)
        graph2_rows = rows[:, [0, 2]] if rows.shape[0] else np.empty((0, 2), dtype=np.float64)
    else:
        graph1_rows = load_numeric_csv(FIRST_TIMESERIES_PATH, ["time_sec", "graph1_bpm"])
        graph2_rows = load_numeric_csv(SECOND_TIMESERIES_PATH, ["time_sec", "graph2_value"])

    if HAS_MATPLOTLIB:
        save_calibrated_timeseries_plot_matplotlib(graph1_rows, graph2_rows)
    else:
        save_calibrated_timeseries_plot_cv2(graph1_rows, graph2_rows)


def load_numeric_csv(path: Path, fieldnames: list[str]) -> np.ndarray:
    rows = []

    with path.open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            values = []
            for field in fieldnames:
                raw_value = row[field]
                values.append(float(raw_value) if raw_value != "NaN" else np.nan)
            rows.append(tuple(values))

    if not rows:
        return np.empty((0, len(fieldnames)), dtype=np.float64)

    return np.array(rows, dtype=np.float64)


def save_calibrated_timeseries_plot_matplotlib(
    graph1_rows: np.ndarray,
    graph2_rows: np.ndarray,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    axes[0].plot(graph1_rows[:, 0] / 60.0, graph1_rows[:, 1], color="#111111", linewidth=1.1)
    axes[0].set_ylabel("graph 1, bpm")
    axes[0].set_ylim(auto_limits(graph1_rows[:, 1], lower_margin=8.0, upper_margin=8.0))
    style_axis(axes[0])

    axes[1].plot(graph2_rows[:, 0] / 60.0, graph2_rows[:, 1], color="#111111", linewidth=1.1)
    axes[1].set_xlabel("time, min")
    axes[1].set_ylabel("graph 2, scale units")
    axes[1].set_ylim(auto_limits(graph2_rows[:, 1], lower_margin=6.0, upper_margin=6.0))
    style_axis(axes[1])

    fig.tight_layout()
    fig.savefig(CALIBRATED_TIMESERIES_PATH, dpi=160)
    plt.close(fig)


def style_axis(axis) -> None:
    axis.grid(True, color="#e8b9b9", linewidth=0.7, alpha=0.75)
    axis.grid(True, which="minor", color="#f2dada", linewidth=0.45, alpha=0.8)
    axis.minorticks_on()
    axis.set_facecolor("#fffdfd")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def save_calibrated_timeseries_plot_cv2(graph1_rows: np.ndarray, graph2_rows: np.ndarray) -> None:
    width, height = 1600, 820
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    upper_rect = (90, 45, width - 40, 380)
    lower_rect = (90, 455, width - 40, height - 70)

    graph1_min, graph1_max = auto_limits(graph1_rows[:, 1], lower_margin=8.0, upper_margin=8.0)
    graph2_min, graph2_max = auto_limits(graph2_rows[:, 1], lower_margin=6.0, upper_margin=6.0)
    draw_series_cv2(canvas, graph1_rows, upper_rect, graph1_min, graph1_max, "graph 1, bpm")
    draw_series_cv2(canvas, graph2_rows, lower_rect, graph2_min, graph2_max, "graph 2, scale units")
    cv2.putText(
        canvas,
        "time, min",
        (width // 2 - 45, height - 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (40, 40, 40),
        1,
        cv2.LINE_AA,
    )
    save_image(CALIBRATED_TIMESERIES_PATH, canvas)


def draw_series_cv2(
    canvas: np.ndarray,
    rows: np.ndarray,
    rect: tuple[int, int, int, int],
    y_min: float,
    y_max: float,
    label: str,
) -> None:
    x0, y0, x1, y1 = rect
    plot_width = x1 - x0
    plot_height = y1 - y0

    cv2.rectangle(canvas, (x0, y0), (x1, y1), (40, 40, 40), 1)

    for index in range(1, 10):
        x = x0 + int(plot_width * index / 10)
        cv2.line(canvas, (x, y0), (x, y1), GRID_COLOR, 1)

    for index in range(1, 8):
        y = y0 + int(plot_height * index / 8)
        cv2.line(canvas, (x0, y), (x1, y), GRID_COLOR, 1)

    finite_rows = rows[np.isfinite(rows[:, 1])] if rows.shape[0] else rows
    if finite_rows.shape[0] > 1:
        x_values = finite_rows[:, 0] / 60.0
        y_values = finite_rows[:, 1]
        x_min = float(np.nanmin(x_values))
        x_max = float(np.nanmax(x_values))
        x_span = max(1e-9, x_max - x_min)
        y_span = max(1e-9, y_max - y_min)
        polyline = []

        for x_value, y_value in zip(x_values, y_values):
            x = x0 + int((x_value - x_min) / x_span * plot_width)
            y = y1 - int((y_value - y_min) / y_span * plot_height)
            polyline.append((x, y))

        cv2.polylines(
            canvas,
            [np.array(polyline, dtype=np.int32).reshape(-1, 1, 2)],
            False,
            TRACE_COLOR,
            2,
            lineType=cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        label,
        (12, y0 + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (40, 40, 40),
        1,
        cv2.LINE_AA,
    )


def save_summary_image(
    first_trace: np.ndarray,
    second_trace: np.ndarray,
    first_overlay: np.ndarray,
    second_overlay: np.ndarray,
) -> None:
    target_width = 1200
    margin = 24

    rows = [
        make_summary_row(
            "First graph: coordinates over source",
            first_overlay,
            "First graph: coordinates only",
            first_trace,
            target_width,
        ),
        make_summary_row(
            "Second graph: coordinates over source",
            second_overlay,
            "Second graph: coordinates only",
            second_trace,
            target_width,
        ),
    ]

    width = target_width * 2 + margin * 3
    height = sum(row.shape[0] for row in rows) + margin * (len(rows) + 1) + 20
    summary = np.full((height, width, 3), 255, dtype=np.uint8)

    cv2.putText(
        summary,
        "Coordinate reconstruction check: source overlays and reconstructed traces",
        (margin, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (35, 35, 35),
        1,
        cv2.LINE_AA,
    )

    y = margin + 20
    for row in rows:
        summary[y : y + row.shape[0], margin : margin + row.shape[1]] = row
        y += row.shape[0] + margin

    save_image(SUMMARY_PATH, summary)


def make_summary_row(
    left_label: str,
    left_image: np.ndarray,
    right_label: str,
    right_image: np.ndarray,
    target_width: int,
) -> np.ndarray:
    label_height = 34
    left = resize_to_width(left_image, target_width)
    right = resize_to_width(right_image, target_width)
    row_height = max(left.shape[0], right.shape[0]) + label_height
    row = np.full((row_height, target_width * 2 + 24, 3), 255, dtype=np.uint8)

    cv2.putText(row, left_label, (0, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (35, 35, 35), 1, cv2.LINE_AA)
    cv2.putText(
        row,
        right_label,
        (target_width + 24, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (35, 35, 35),
        1,
        cv2.LINE_AA,
    )

    row[label_height : label_height + left.shape[0], 0:target_width] = left
    row[label_height : label_height + right.shape[0], target_width + 24 : target_width * 2 + 24] = right
    return row


def resize_to_width(image: np.ndarray, target_width: int) -> np.ndarray:
    height, width = image.shape[:2]
    target_height = max(1, int(round(height * target_width / width)))
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)


def auto_limits(values: np.ndarray, lower_margin: float, upper_margin: float) -> tuple[float, float]:
    finite_values = values[np.isfinite(values)]
    if finite_values.shape[0] == 0:
        return 0.0, 1.0

    value_min = float(np.min(finite_values))
    value_max = float(np.max(finite_values))
    if value_min == value_max:
        value_min -= 1.0
        value_max += 1.0
    return value_min - lower_margin, value_max + upper_margin


def save_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not save image: {path}")


def print_saved(path: Path) -> None:
    print(f"[INFO] Saved: {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
