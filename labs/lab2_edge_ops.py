import os
import cv2
import numpy as np


def process_lab2(image_path, output_dir, blur_ksize=3, canny_thresh1=100, canny_thresh2=200):
    os.makedirs(output_dir, exist_ok=True)

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError("Unable to load image. Check file format.")

    # Convert to grayscale
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Ensure blur kernel size is odd and at least 1
    k = max(1, int(blur_ksize))
    if k % 2 == 0:
        k += 1

    # Apply Gaussian Blur to reduce noise
    img_blur = cv2.GaussianBlur(img_gray, (k, k), 0)

    # 1. Sobel Edge Detection
    # Horizontal & Vertical gradients
    sobelx = cv2.Sobel(img_blur, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_blur, cv2.CV_64F, 0, 1, ksize=3)

    # Convert back to uint8 for visual output
    abs_sobelx = cv2.convertScaleAbs(sobelx)
    abs_sobely = cv2.convertScaleAbs(sobely)

    # Gradient magnitude
    sobel_mag = cv2.magnitude(sobelx, sobely)
    sobel_combined = np.uint8(np.clip(sobel_mag, 0, 255))

    # 2. Canny Edge Detection
    t1 = max(1, min(int(canny_thresh1), 500))
    t2 = max(1, min(int(canny_thresh2), 500))
    edges_canny = cv2.Canny(img_blur, t1, t2)

    # 3. Laplacian of Gaussian (additional informative edge representation)
    laplacian = cv2.Laplacian(img_blur, cv2.CV_64F)
    laplacian_display = cv2.convertScaleAbs(laplacian)

    # Save output files
    files = {
        "original": "lab2_original.png",
        "blurred": "lab2_blurred.png",
        "sobelx": "lab2_sobelx.png",
        "sobely": "lab2_sobely.png",
        "sobel_combined": "lab2_sobel_combined.png",
        "canny": "lab2_canny.png",
        "laplacian": "lab2_laplacian.png",
    }

    cv2.imwrite(os.path.join(output_dir, files["original"]), img_bgr)
    cv2.imwrite(os.path.join(output_dir, files["blurred"]), img_blur)
    cv2.imwrite(os.path.join(output_dir, files["sobelx"]), abs_sobelx)
    cv2.imwrite(os.path.join(output_dir, files["sobely"]), abs_sobely)
    cv2.imwrite(os.path.join(output_dir, files["sobel_combined"]), sobel_combined)
    cv2.imwrite(os.path.join(output_dir, files["canny"]), edges_canny)
    cv2.imwrite(os.path.join(output_dir, files["laplacian"]), laplacian_display)

    # Metrics
    sobel_edge_pixels = int(np.count_nonzero(sobel_combined > 50))
    canny_edge_pixels = int(np.count_nonzero(edges_canny > 0))
    total_pixels = img_gray.shape[0] * img_gray.shape[1]

    return {
        "dimensions": f"{img_gray.shape[1]} × {img_gray.shape[0]} px (W × H)",
        "gaussian_kernel": f"{k} × {k} (sigma=0)",
        "sobel_ksize": "3 × 3 aperture",
        "canny_thresholds": f"Lower: {t1}, Upper: {t2}",
        "sobel_edge_pct": f"{(sobel_edge_pixels / total_pixels) * 100:.2f}% ({sobel_edge_pixels:,} px)",
        "canny_edge_pct": f"{(canny_edge_pixels / total_pixels) * 100:.2f}% ({canny_edge_pixels:,} px)",
        "images": files,
    }
