import os
import sys

from calibration import calibrate_and_save, save_points_csv
from preprocess import (
    draw_grid_debug,
    ensure_dir,
    load_image,
    run_preprocess,
    save_image,
)
from segmentation import analyze_graphs


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
DEBUG_DIR = os.path.join(RESULTS_DIR, "debug")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def main():
    input_path = resolve_input_path(sys.argv[1] if len(sys.argv) > 1 else None)
    if input_path is None:
        print("[ERROR] В корне проекта не найдено изображение для обработки")
        return 1

    ensure_dir(RESULTS_DIR)
    ensure_dir(DEBUG_DIR)

    image = load_image(input_path)
    if image is None:
        print(f"[ERROR] Не удалось прочитать изображение: {input_path}")
        return 1

    preprocess_result = run_preprocess(image)
    aligned_image = preprocess_result["aligned_image"]
    grid_geometry = preprocess_result["grid_geometry"]

    segmentation_result = analyze_graphs(
        aligned_image,
        grid_geometry["horizontal_positions"],
    )

    save_outputs(input_path, preprocess_result, segmentation_result)
    calibration_result = calibrate_and_save(
        RESULTS_DIR,
        os.path.basename(input_path),
        aligned_image.shape,
        grid_geometry,
        segmentation_result,
    )

    print_summary(input_path, preprocess_result, segmentation_result, calibration_result)
    return 0


def resolve_input_path(cli_path):
    if cli_path:
        candidate = os.path.abspath(cli_path)
        return candidate if os.path.exists(candidate) else None

    candidates = []
    for file_name in sorted(os.listdir(PROJECT_ROOT)):
        lower_name = file_name.lower()
        if lower_name.endswith(IMAGE_EXTENSIONS):
            candidates.append(os.path.join(PROJECT_ROOT, file_name))

    if not candidates:
        return None

    print("[INFO] Найдены изображения:")
    for index, path in enumerate(candidates, start=1):
        print(f"[INFO]   {index}. {os.path.basename(path)}")

    selected = candidates[0]
    print(f"[INFO] Выбрано изображение: {os.path.basename(selected)}")
    return selected


def save_outputs(input_path, preprocess_result, segmentation_result):
    save_image(os.path.join(RESULTS_DIR, "original.png"), preprocess_result["original_image"])
    save_image(os.path.join(RESULTS_DIR, "aligned.png"), preprocess_result["aligned_image"])
    save_image(
        os.path.join(DEBUG_DIR, "grid_lines.png"),
        draw_grid_debug(preprocess_result["aligned_image"], preprocess_result["grid_geometry"]),
    )
    save_image(os.path.join(DEBUG_DIR, "edges.png"), preprocess_result["grid_geometry"]["edges"])

    save_image(os.path.join(RESULTS_DIR, "first_graph.png"), segmentation_result["first_panel"])
    save_image(os.path.join(RESULTS_DIR, "second_graph.png"), segmentation_result["second_panel"])
    save_image(os.path.join(DEBUG_DIR, "first_graph_mask.png"), segmentation_result["first_mask"])
    save_image(os.path.join(DEBUG_DIR, "second_graph_mask.png"), segmentation_result["second_mask"])
    save_image(os.path.join(DEBUG_DIR, "first_graph_overlay.png"), segmentation_result["first_overlay"])
    save_image(os.path.join(DEBUG_DIR, "second_graph_overlay.png"), segmentation_result["second_overlay"])
    save_image(os.path.join(DEBUG_DIR, "combined_overlay.png"), segmentation_result["combined_overlay"])

    save_points_csv(
        os.path.join(DEBUG_DIR, "first_graph_points.csv"),
        segmentation_result["first_points"],
    )
    save_points_csv(
        os.path.join(DEBUG_DIR, "second_graph_points.csv"),
        segmentation_result["second_points"],
    )
    save_points_csv(
        os.path.join(DEBUG_DIR, "second_graph_points_without_baseline.csv"),
        segmentation_result["second_points_non_baseline"],
    )

    with open(os.path.join(DEBUG_DIR, "input_path.txt"), "w", encoding="utf-8") as path_file:
        path_file.write(os.path.abspath(input_path) + "\n")


def print_summary(input_path, preprocess_result, segmentation_result, calibration_result):
    aligned_image = preprocess_result["aligned_image"]
    height, width = aligned_image.shape[:2]
    grid = preprocess_result["grid_geometry"]

    print(f"[INFO] Размер изображения: {width}x{height} px")
    print(f"[INFO] Поворот к landscape: {preprocess_result['rotated_to_landscape']}")
    print(f"[INFO] Угол выравнивания: {preprocess_result['rotation_angle_deg']:.4f} deg")
    print(f"[INFO] Найдено горизонтальных линий сетки: {len(grid['horizontal_positions'])}")
    print(f"[INFO] Найдено вертикальных линий сетки: {len(grid['vertical_positions'])}")
    print(f"[INFO] Шаг вертикальной сетки: {grid['vertical_step_px']:.3f} px")
    print(f"[INFO] Разделитель графиков: y={segmentation_result['separator_y']} px")
    print(f"[INFO] Точек первого графика: {len(segmentation_result['first_points'])}")
    print(f"[INFO] Точек второго графика: {len(segmentation_result['second_points'])}")
    print(
        "[INFO] Длительность: "
        f"{calibration_result['duration_sec']:.2f} sec "
        f"({calibration_result['duration_sec'] / 60.0:.2f} min)"
    )
    print(f"[INFO] Итоговый CSV: {os.path.join(RESULTS_DIR, 'result.csv')}")
    print(f"[INFO] Финальные выводы: {os.path.join(RESULTS_DIR, 'final_report.md')}")


if __name__ == "__main__":
    raise SystemExit(main())
