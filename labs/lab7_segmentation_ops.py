import os
import cv2
import numpy as np


def process_lab7(image_path, output_dir, k_clusters=3, adaptive_block=11):
    os.makedirs(output_dir, exist_ok=True)

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError("Unable to load input image.")

    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = img_gray.shape

    # ─────────────────────────────────────────────────────────────
    # 1. THRESHOLDING SEGMENTATION
    # ─────────────────────────────────────────────────────────────
    # Global Otsu Thresholding
    otsu_val, thresh_otsu = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Adaptive Gaussian Thresholding
    block_size = max(3, int(adaptive_block))
    if block_size % 2 == 0:
        block_size += 1
    thresh_adaptive = cv2.adaptiveThreshold(
        img_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, 2
    )

    # ─────────────────────────────────────────────────────────────
    # 2. REGION-BASED SEGMENTATION (Watershed Algorithm)
    # ─────────────────────────────────────────────────────────────
    # Noise removal
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh_otsu, cv2.MORPH_OPEN, kernel, iterations=2)
    # Sure background area
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    # Finding sure foreground area via Distance Transform
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    # Unknown region
    unknown = cv2.subtract(sure_bg, sure_fg)
    # Marker labelling
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    # Apply Watershed
    img_watershed = img_bgr.copy()
    markers = cv2.watershed(img_watershed, markers)
    # Boundaries are marked with -1
    img_watershed[markers == -1] = [0, 0, 255]

    # Colorize watershed regions
    watershed_colored = np.zeros_like(img_bgr)
    num_markers = np.max(markers)
    np.random.seed(42)
    colors = np.random.randint(40, 255, size=(num_markers + 2, 3), dtype=np.uint8)
    for m_id in range(1, num_markers + 1):
        watershed_colored[markers == m_id] = colors[m_id]
    watershed_colored[markers == -1] = [0, 0, 255]

    # ─────────────────────────────────────────────────────────────
    # 3. EDGE-BASED SEGMENTATION (Canny + Closed Contours)
    # ─────────────────────────────────────────────────────────────
    blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)
    canny = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(canny.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edge_segmented = img_bgr.copy()
    # Draw filled contours with alpha blend
    overlay = img_bgr.copy()
    cv2.drawContours(overlay, contours, -1, (244, 80, 110), -1)
    cv2.drawContours(edge_segmented, contours, -1, (230, 55, 98), 2)
    edge_blended = cv2.addWeighted(overlay, 0.35, edge_segmented, 0.65, 0)

    # ─────────────────────────────────────────────────────────────
    # 4. COLOR / SEMANTIC SEGMENTATION (K-Means Clustering)
    # ─────────────────────────────────────────────────────────────
    k = max(2, min(int(k_clusters), 8))
    pixel_values = img_bgr.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.2)
    _, labels, centers = cv2.kmeans(pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    centers = np.uint8(centers)
    segmented_data = centers[labels.flatten()]
    kmeans_segmented = segmented_data.reshape(img_bgr.shape)

    # Save output images
    files = {
        "original": "lab7_original.png",
        "otsu": "lab7_otsu.png",
        "adaptive": "lab7_adaptive.png",
        "watershed": "lab7_watershed.png",
        "edge_contours": "lab7_edge_contours.png",
        "kmeans": "lab7_kmeans.png",
    }

    cv2.imwrite(os.path.join(output_dir, files["original"]), img_bgr)
    cv2.imwrite(os.path.join(output_dir, files["otsu"]), thresh_otsu)
    cv2.imwrite(os.path.join(output_dir, files["adaptive"]), thresh_adaptive)
    cv2.imwrite(os.path.join(output_dir, files["watershed"]), watershed_colored)
    cv2.imwrite(os.path.join(output_dir, files["edge_contours"]), edge_blended)
    cv2.imwrite(os.path.join(output_dir, files["kmeans"]), kmeans_segmented)

    return {
        "otsu_optimal_threshold": f"{int(otsu_val)} (computed dynamically)",
        "adaptive_block_size": f"{block_size} × {block_size} (Gaussian window)",
        "watershed_regions": f"{num_markers} isolated segments detected",
        "contours_found": f"{len(contours)} closed boundaries",
        "kmeans_k": f"{k} color clusters",
        "images": files,
    }
