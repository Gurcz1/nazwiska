import glob
import os

import cv2
import numpy as np

# Folder wejściowy
input_dir = os.path.dirname(os.path.abspath(__file__))

# Folder wyjściowy
output_dir = os.path.join(input_dir, "nazwiska")
os.makedirs(output_dir, exist_ok=True)

# Wyczyść poprzednie wyniki
for old_file in glob.glob(os.path.join(output_dir, "*.png")):
    os.remove(old_file)

# Pliki do pominięcia
SKIP_FILES = {}

jpg_files = sorted(glob.glob(os.path.join(input_dir, "doc*.jpg")))
print(f"Znaleziono {len(jpg_files)} plików JPG.\n")

total_count = 0

MIN_ROI_H = 35
MAX_ROI_H = 130

MIN_CANDIDATE_W = 34
MIN_CANDIDATE_H = 10
MAX_CANDIDATE_W_FRAC = 0.78
MAX_CANDIDATE_H_FRAC = 0.40

PAD_BOX = 8
PAD_INNER = 2

PENCIL_THRESHOLD = 215
MIN_COMPONENT_AREA = 8
MIN_TOTAL_SIG_AREA = 14
MIN_MAX_COMP_HEIGHT = 4
MIN_DARK_PIXELS = 16
MIN_INK_RATIO = 0.0010


def build_red_mask_bgr(image_bgr):
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0, 30, 50], dtype=np.uint8)
    upper_red1 = np.array([15, 255, 255], dtype=np.uint8)
    lower_red2 = np.array([160, 30, 50], dtype=np.uint8)
    upper_red2 = np.array([180, 255, 255], dtype=np.uint8)

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    return cv2.bitwise_or(mask1, mask2)


def prepare_roi_for_text(roi_bgr):
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    red_mask = build_red_mask_bgr(roi_bgr)

    roi_gray_clean = roi_gray.copy()
    roi_gray_clean[red_mask > 0] = 255

    _, thresh = cv2.threshold(
        roi_gray_clean, PENCIL_THRESHOLD, 255, cv2.THRESH_BINARY_INV
    )

    return roi_gray_clean, red_mask, thresh


def compute_content_stats(binary_inv):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_inv)

    max_comp_height = 0
    total_sig_area = 0

    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        h_comp = stats[lbl, cv2.CC_STAT_HEIGHT]

        if area > MIN_COMPONENT_AREA:
            total_sig_area += area
            if h_comp > max_comp_height:
                max_comp_height = h_comp

    dark_pixels = int(np.count_nonzero(binary_inv))
    ink_ratio = dark_pixels / float(binary_inv.shape[0] * binary_inv.shape[1])

    return {
        "max_comp_height": max_comp_height,
        "total_sig_area": total_sig_area,
        "dark_pixels": dark_pixels,
        "ink_ratio": ink_ratio,
    }


def has_meaningful_content(binary_inv):
    stats = compute_content_stats(binary_inv)
    return (
        stats["max_comp_height"] >= MIN_MAX_COMP_HEIGHT
        and stats["total_sig_area"] >= MIN_TOTAL_SIG_AREA
        and stats["dark_pixels"] >= MIN_DARK_PIXELS
        and stats["ink_ratio"] >= MIN_INK_RATIO
    )


def choose_best_vertical_crop(roi_bgr, max_h):
    if roi_bgr.shape[0] <= max_h:
        return roi_bgr

    best_score = -1.0
    best_y = 0
    step = max(4, max_h // 8)

    for y0 in range(0, roi_bgr.shape[0] - max_h + 1, step):
        window = roi_bgr[y0 : y0 + max_h]
        _, _, thresh = prepare_roi_for_text(window)
        stats = compute_content_stats(thresh)

        score = (
            stats["total_sig_area"] * 1.0
            + stats["dark_pixels"] * 0.35
            + stats["max_comp_height"] * 18.0
        )

        if score > best_score:
            best_score = score
            best_y = y0

    last_y = roi_bgr.shape[0] - max_h
    if last_y > 0 and last_y != best_y:
        window = roi_bgr[last_y : last_y + max_h]
        _, _, thresh = prepare_roi_for_text(window)
        stats = compute_content_stats(thresh)
        score = (
            stats["total_sig_area"] * 1.0
            + stats["dark_pixels"] * 0.35
            + stats["max_comp_height"] * 18.0
        )
        if score > best_score:
            best_y = last_y

    return roi_bgr[best_y : best_y + max_h]


for filepath in jpg_files:
    filename = os.path.basename(filepath)
    if filename in SKIP_FILES:
        continue

    image = cv2.imread(filepath)
    if image is None:
        continue

    # --- AUTO-OBRÓT (Automatyczna detekcja położenia na podstawie ramek) ---
    red_mask_test = build_red_mask_bgr(image)
    kernel_test = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    red_mask_closed_test = cv2.dilate(red_mask_test, kernel_test, iterations=1)

    contours_test, hierarchy_test = cv2.findContours(
        red_mask_closed_test, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )

    h_count, v_count = 0, 0
    for i, c in enumerate(contours_test):
        if hierarchy_test is None or hierarchy_test[0][i][3] == -1:
            continue

        x, y, w, h = cv2.boundingRect(c)
        if w * h < 500:
            continue

        if w > h * 1.2:
            h_count += 1
        elif h > w * 1.2:
            v_count += 1

    if v_count > h_count * 1.5 and v_count > 5:
        print(
            f"  [{filename}] Złe ułożenie skanu (pionowe ramki: {v_count}). Obracam automatycznie..."
        )
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    # ----------------------------------------------------

    original = image.copy()
    img_h, img_w = image.shape[:2]

    red_mask = build_red_mask_bgr(image)

    # Mocna dylatacja, by stworzyć jednolitą "siatkę" z przerwanych linii
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    red_mask_closed = cv2.dilate(red_mask, kernel, iterations=1)

    # Szukaj konturów: RETR_CCOMP pozwala oddzielić tło od wyciętych mniejszych "dziur"
    contours, hierarchy = cv2.findContours(
        red_mask_closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []
    for i, c in enumerate(contours):
        if hierarchy is None or hierarchy[0][i][3] == -1:
            continue

        x, y, w, h = cv2.boundingRect(c)

        rx = max(0, x - PAD_BOX)
        ry = max(0, y - PAD_BOX)
        rw = min(img_w - rx, w + 2 * PAD_BOX)
        rh = min(img_h - ry, h + 2 * PAD_BOX)

        area = rw * rh
        aspect_ratio = rw / float(rh)

        if rw < MIN_CANDIDATE_W or rh < MIN_CANDIDATE_H:
            continue
        if aspect_ratio < 0.60 or aspect_ratio > 18.0:
            continue
        if rw > img_w * MAX_CANDIDATE_W_FRAC or rh > img_h * MAX_CANDIDATE_H_FRAC:
            continue

        candidates.append((rx, ry, rw, rh, area))

    # Usuwanie zagnieżdżonych
    candidates.sort(key=lambda r: r[4])
    filtered = []
    for i, (x1, y1, w1, h1, a1) in enumerate(candidates):
        inside = False
        for j in range(i + 1, len(candidates)):
            x2, y2, w2, h2, a2 = candidates[j]
            m = 12
            if (
                x1 >= x2 - m
                and y1 >= y2 - m
                and x1 + w1 <= x2 + w2 + m
                and y1 + h1 <= y2 + h2 + m
            ):
                inside = True
                break
        if not inside:
            filtered.append((x1, y1, w1, h1))

    filtered.sort(key=lambda r: (r[1], r[0]))

    file_count = 0
    base_name = os.path.splitext(filename)[0]

    for x, y, w, h in filtered:
        x0 = x + PAD_INNER
        y0 = y + PAD_INNER
        x1 = x + w - PAD_INNER
        y1 = y + h - PAD_INNER

        if x1 <= x0 or y1 <= y0:
            continue

        roi = original[y0:y1, x0:x1]
        if roi.size == 0 or roi.shape[1] <= 22:
            continue

        if roi.shape[0] < 22:
            continue

        # Jeśli ROI jest wysokie, wybierz najbardziej "zapisane" okno pionowe
        if roi.shape[0] > MAX_ROI_H:
            roi = choose_best_vertical_crop(roi, MAX_ROI_H)

        roi_gray_clean, roi_red_mask, thresh = prepare_roi_for_text(roi)

        # Jeśli wewnątrz widać czerwone linie, nie pomijaj od razu.
        # Najpierw spróbuj ocenić, czy mimo to ROI zawiera sensowną treść.
        bh = max(6, roi.shape[0] // 6)
        bw = max(6, roi.shape[1] // 8)
        interior = roi_red_mask[bh:-bh, bw:-bw]

        has_internal_red = False
        if interior.size > 0:
            row_red = interior.sum(axis=1) / (interior.shape[1] * 255.0)
            col_red = interior.sum(axis=0) / (interior.shape[0] * 255.0)
            has_internal_red = bool(np.any(row_red > 0.20) or np.any(col_red > 0.20))

        if not has_meaningful_content(thresh):
            continue

        # Jeśli ROI wygląda na wielokomórkowe, ale ma treść,
        # zostawiamy je — ważniejsze jest zachowanie nazwiska niż idealny podział.
        # Jedyny twardy filtr to prawie pusty fragment.
        output_filename = f"{base_name}_nazwisko_{file_count}.png"
        output_path = os.path.join(output_dir, output_filename)
        cv2.imwrite(output_path, roi)
        file_count += 1

    if file_count > 0:
        print(f"  {filename}: {file_count} nazwisk")
    total_count += file_count

print(f"\n{'=' * 50}")
print(f"Łącznie wyeksportowano: {total_count} plików PNG")
print(f"Folder wyjściowy:       {output_dir}")
