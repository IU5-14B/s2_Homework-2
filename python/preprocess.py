import os

import cv2
import numpy as np


CANNY_LOW = 50
CANNY_HIGH = 150
HOUGH_THRESHOLD = 170
HOUGH_MIN_LINE_FRACTION = 0.25
HOUGH_MAX_LINE_GAP = 24
GRID_CLUSTER_TOLERANCE = 8.0


def ensure_dir(path):
    if path:
        os.makedirs(path, exist_ok=True)


def load_image(path):
    return cv2.imread(path, cv2.IMREAD_COLOR)


def save_image(path, image):
    ensure_dir(os.path.dirname(path))
    cv2.imwrite(path, image)


def normalize_angle(angle_deg):
    while angle_deg <= -90.0:
        angle_deg += 180.0
    while angle_deg > 90.0:
        angle_deg -= 180.0
    return angle_deg


def rotate_image(image, angle_deg):
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def rotate_to_landscape(image):
    height, width = image.shape[:2]
    if height <= width:
        return image, False
    return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), True


def detect_hough_lines(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    height, width = gray.shape[:2]
    min_line_length = int(min(width, height) * HOUGH_MIN_LINE_FRACTION)

    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=HOUGH_THRESHOLD,
        minLineLength=min_line_length,
        maxLineGap=HOUGH_MAX_LINE_GAP,
    )

    lines = []
    if raw_lines is None:
        return lines, edges

    for line in raw_lines[:, 0]:
        x1, y1, x2, y2 = [int(value) for value in line]
        angle = normalize_angle(float(np.degrees(np.arctan2(y2 - y1, x2 - x1))))
        length = float(np.hypot(x2 - x1, y2 - y1))
        lines.append(
            {
                "points": (x1, y1, x2, y2),
                "angle": angle,
                "length": length,
            }
        )

    return lines, edges


def compute_alignment_angle(image):
    lines, _ = detect_hough_lines(image)
    if not lines:
        return 0.0

    angle_values = []
    weights = []
    for line in lines:
        angle = line["angle"]
        length = line["length"]

        if abs(angle) <= 8.0:
            angle_values.append(angle)
            weights.append(length)
            continue

        if abs(abs(angle) - 90.0) <= 8.0:
            vertical_deviation = angle - 90.0 if angle > 0.0 else angle + 90.0
            angle_values.append(vertical_deviation)
            weights.append(length)

    if not angle_values:
        return 0.0

    angle = float(np.average(np.array(angle_values), weights=np.array(weights)))
    if abs(angle) < 0.03:
        return 0.0
    return angle


def cluster_positions(values, tolerance=GRID_CLUSTER_TOLERANCE):
    if not values:
        return []

    sorted_values = sorted(float(value) for value in values)
    clusters = [[sorted_values[0]]]

    for value in sorted_values[1:]:
        if value - clusters[-1][-1] <= tolerance:
            clusters[-1].append(value)
        else:
            clusters.append([value])

    return [float(np.median(cluster)) for cluster in clusters]


def estimate_grid_step(positions):
    if len(positions) < 2:
        return float("nan")

    diffs = np.diff(np.array(sorted(positions), dtype=np.float64))
    diffs = diffs[diffs > 10.0]
    if diffs.shape[0] == 0:
        return float("nan")

    rough_step = float(np.median(diffs))
    normal_diffs = diffs[diffs <= rough_step * 1.55]
    if normal_diffs.shape[0] == 0:
        return rough_step

    return float(np.median(normal_diffs))


def detect_grid_geometry(image):
    height, width = image.shape[:2]
    lines, edges = detect_hough_lines(image)

    horizontal_positions = []
    vertical_positions = []
    for line in lines:
        x1, y1, x2, y2 = line["points"]
        angle = line["angle"]
        length = line["length"]

        if abs(angle) <= 3.0 and length >= width * 0.85:
            horizontal_positions.append((y1 + y2) / 2.0)

        if abs(abs(angle) - 90.0) <= 3.0 and length >= height * 0.55:
            vertical_positions.append((x1 + x2) / 2.0)

    horizontal_positions = cluster_positions(horizontal_positions)
    vertical_positions = cluster_positions(vertical_positions)

    return {
        "edges": edges,
        "lines": lines,
        "horizontal_positions": horizontal_positions,
        "vertical_positions": vertical_positions,
        "horizontal_step_px": estimate_grid_step(horizontal_positions),
        "vertical_step_px": estimate_grid_step(vertical_positions),
    }


def draw_grid_debug(image, grid_geometry):
    debug = image.copy()

    for y_position in grid_geometry["horizontal_positions"]:
        y = int(round(y_position))
        cv2.line(debug, (0, y), (debug.shape[1] - 1, y), (0, 180, 255), 2)

    for x_position in grid_geometry["vertical_positions"]:
        x = int(round(x_position))
        cv2.line(debug, (x, 0), (x, debug.shape[0] - 1), (255, 80, 0), 2)

    return debug


def run_preprocess(image):
    landscape_image, rotated_to_landscape = rotate_to_landscape(image)
    angle = compute_alignment_angle(landscape_image)
    aligned_image = rotate_image(landscape_image, -angle) if angle != 0.0 else landscape_image.copy()
    grid_geometry = detect_grid_geometry(aligned_image)

    return {
        "original_image": image,
        "landscape_image": landscape_image,
        "aligned_image": aligned_image,
        "rotated_to_landscape": rotated_to_landscape,
        "rotation_angle_deg": angle,
        "grid_geometry": grid_geometry,
    }
