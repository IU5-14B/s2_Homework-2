import cv2
import numpy as np


DARK_THRESHOLD = 125
BASELINE_CLEAR_ROWS = 5
LOWER_BASELINE_MARGIN = 12


def split_panels(aligned_image, horizontal_positions):
    height = aligned_image.shape[0]
    separator_y = _find_separator_y(height, horizontal_positions)

    first_panel = aligned_image[:separator_y, :].copy()
    second_panel = aligned_image[separator_y:, :].copy()
    return first_panel, second_panel, separator_y


def analyze_graphs(aligned_image, horizontal_positions):
    first_panel, second_panel, separator_y = split_panels(aligned_image, horizontal_positions)

    first_mask = build_clean_mask(first_panel, "first")
    second_mask = build_clean_mask(second_panel, "second")

    first_points = extract_trace_points(first_mask, y_offset=0, panel_type="first")
    first_points = interpolate_small_gaps(first_points, max_gap=24)

    second_points_non_baseline = extract_trace_points(
        second_mask,
        y_offset=separator_y,
        panel_type="second",
    )
    second_points_non_baseline = interpolate_small_gaps(second_points_non_baseline, max_gap=36)
    second_points = build_second_graph_full_trace(
        second_points_non_baseline,
        width=aligned_image.shape[1],
        baseline_y=separator_y,
    )

    first_overlay = make_overlay(aligned_image, first_mask, first_points, 0, gap_limit=45)
    second_overlay = make_overlay(aligned_image, second_mask, second_points, separator_y, gap_limit=45)
    combined_overlay = aligned_image.copy()
    combined_overlay = draw_trace(combined_overlay, first_points, (0, 0, 255), gap_limit=45)
    combined_overlay = draw_trace(combined_overlay, second_points, (255, 0, 0), gap_limit=45)
    cv2.line(
        combined_overlay,
        (0, separator_y),
        (aligned_image.shape[1] - 1, separator_y),
        (0, 180, 255),
        2,
    )

    return {
        "separator_y": separator_y,
        "first_panel": first_panel,
        "second_panel": second_panel,
        "first_mask": first_mask,
        "second_mask": second_mask,
        "first_points": first_points,
        "second_points": second_points,
        "second_points_non_baseline": second_points_non_baseline,
        "first_overlay": first_overlay,
        "second_overlay": second_overlay,
        "combined_overlay": combined_overlay,
    }


def build_clean_mask(panel_image, panel_type):
    gray = cv2.cvtColor(panel_image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, DARK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)

    if panel_type == "first":
        mask[:4, :] = 0
        mask[-8:, :] = 0
    else:
        # The lower trace often lies exactly on the 100-line. The baseline is
        # restored later as a value, while this mask keeps only visible dips.
        mask[:BASELINE_CLEAR_ROWS, :] = 0
        mask[-3:, :] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return filter_components(mask, panel_type)


def filter_components(mask, panel_type):
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    filtered = np.zeros_like(mask)
    height, width = mask.shape[:2]

    for component_id in range(1, component_count):
        x = stats[component_id, cv2.CC_STAT_LEFT]
        y = stats[component_id, cv2.CC_STAT_TOP]
        component_width = stats[component_id, cv2.CC_STAT_WIDTH]
        component_height = stats[component_id, cv2.CC_STAT_HEIGHT]
        area = stats[component_id, cv2.CC_STAT_AREA]

        if should_remove_component(
            panel_type,
            width,
            height,
            x,
            y,
            component_width,
            component_height,
            area,
        ):
            continue

        filtered[labels == component_id] = 255

    return filtered


def should_remove_component(panel_type, panel_width, panel_height, x, y, width, height, area):
    if area < 18 or width < 2 or height < 2:
        return True

    if panel_type == "first":
        if area < 35 and width < 12 and height < 12:
            return True
        if y < panel_height * 0.06 and area < 1000:
            return True
        if y > panel_height * 0.94:
            return True
        return False

    if area < 24:
        return True
    if y > panel_height * 0.98:
        return True

    is_tiny_text_fragment = area < 60 and width < 14 and height < 14
    if is_tiny_text_fragment:
        return True

    is_far_right_edge_fragment = x > panel_width * 0.98 and width < 12 and area < 200
    return is_far_right_edge_fragment


def extract_trace_points(mask, y_offset, panel_type):
    points = []
    previous_y = None
    max_jump = 150 if panel_type == "first" else 190

    for x in range(mask.shape[1]):
        ys = np.where(mask[:, x] > 0)[0]

        if ys.shape[0] == 0:
            previous_y = None
            continue

        if previous_y is None:
            y = int(np.median(ys))
        else:
            y = int(ys[int(np.argmin(np.abs(ys - previous_y)))])
            if abs(y - previous_y) > max_jump:
                previous_y = None
                continue

        points.append((int(x), int(y + y_offset)))
        previous_y = y

    return points


def interpolate_small_gaps(points, max_gap):
    if len(points) < 2:
        return points

    interpolated = [points[0]]

    for point in points[1:]:
        previous_x, previous_y = interpolated[-1]
        x, y = point
        gap = x - previous_x

        if 1 < gap <= max_gap:
            for offset in range(1, gap):
                ratio = offset / gap
                filled_y = int(round(previous_y + (y - previous_y) * ratio))
                interpolated.append((previous_x + offset, filled_y))

        interpolated.append(point)

    return interpolated


def build_second_graph_full_trace(points, width, baseline_y):
    points_by_x = {}
    for x, y in points:
        if y <= baseline_y + LOWER_BASELINE_MARGIN:
            points_by_x[x] = baseline_y
        else:
            points_by_x[x] = y

    full_trace = []
    for x in range(width):
        full_trace.append((x, int(points_by_x.get(x, baseline_y))))

    return full_trace


def make_overlay(image, panel_mask, points, y_offset, gap_limit):
    overlay = image.copy()
    full_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    full_mask[y_offset:y_offset + panel_mask.shape[0], :] = panel_mask

    green = np.zeros_like(overlay)
    green[:, :] = (0, 255, 0)
    overlay = np.where(
        full_mask[:, :, None] > 0,
        cv2.addWeighted(overlay, 0.45, green, 0.55, 0),
        overlay,
    )
    return draw_trace(overlay, points, (0, 0, 255), gap_limit=gap_limit)


def draw_trace(image, points, color, gap_limit):
    if not points:
        return image

    previous = None
    for point in points:
        if previous is not None and point[0] - previous[0] <= gap_limit:
            cv2.line(image, previous, point, color, 2, lineType=cv2.LINE_AA)
        previous = point

    return image


def _find_separator_y(height, horizontal_positions):
    candidates = [
        y
        for y in horizontal_positions
        if height * 0.55 <= y <= height * 0.80
    ]

    if candidates:
        return int(round(min(candidates, key=lambda y: abs(y - height * 0.70))))

    return int(round(height * 0.70))
