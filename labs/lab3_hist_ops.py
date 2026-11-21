import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def process_lab3(image_path, output_dir, clip_limit=2.0, tile_grid=8):
    os.makedirs(output_dir, exist_ok=True)

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError("Unable to load image. Check file format.")

    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Grayscale Global Histogram Equalization
    gray_eq = cv2.equalizeHist(img_gray)

    # 2. Color Histogram Equalization (YUV luminance channel equalization)
    img_yuv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YUV)
    img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
    color_eq = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)

    # 3. Linear Contrast Adjustment (Min-Max Contrast Stretching)
    min_val, max_val = np.percentile(img_gray, (2, 98))
    if max_val > min_val:
        contrast_stretched = np.clip((img_gray - min_val) * (255.0 / (max_val - min_val)), 0, 255).astype(np.uint8)
    else:
        contrast_stretched = img_gray.copy()

    # 4. Contrast Limited Adaptive Histogram Equalization (CLAHE)
    clip = max(1.0, min(float(clip_limit), 10.0))
    grid = max(2, min(int(tile_grid), 32))
    clahe_obj = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    gray_clahe = clahe_obj.apply(img_gray)

    # Color CLAHE
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(img_lab)
    l_clahe = clahe_obj.apply(l)
    color_clahe = cv2.cvtColor(cv2.merge((l_clahe, a, b)), cv2.COLOR_LAB2BGR)

    # 5. Generate Matplotlib Histogram Charts
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    fig.patch.set_facecolor('#fff0f3')

    # Hist: Original Gray
    axes[0, 0].hist(img_gray.ravel(), bins=256, range=[0, 256], color='#ff6b8a', alpha=0.85)
    axes[0, 0].set_title("Original Grayscale", fontsize=11, fontweight='bold', color='#3a3a3a')
    axes[0, 0].set_xlim([0, 256])
    axes[0, 0].grid(True, linestyle='--', alpha=0.3)

    # Hist: Global Equalized
    axes[0, 1].hist(gray_eq.ravel(), bins=256, range=[0, 256], color='#7b2cbf', alpha=0.85)
    axes[0, 1].set_title("Global Histogram Equalized", fontsize=11, fontweight='bold', color='#3a3a3a')
    axes[0, 1].set_xlim([0, 256])
    axes[0, 1].grid(True, linestyle='--', alpha=0.3)

    # Hist: Contrast Stretched
    axes[1, 0].hist(contrast_stretched.ravel(), bins=256, range=[0, 256], color='#3a86ff', alpha=0.85)
    axes[1, 0].set_title("Contrast Stretched (2%-98%)", fontsize=11, fontweight='bold', color='#3a3a3a')
    axes[1, 0].set_xlim([0, 256])
    axes[1, 0].grid(True, linestyle='--', alpha=0.3)

    # Hist: CLAHE
    axes[1, 1].hist(gray_clahe.ravel(), bins=256, range=[0, 256], color='#38b000', alpha=0.85)
    axes[1, 1].set_title(f"CLAHE (clip={clip}, grid={grid}x{grid})", fontsize=11, fontweight='bold', color='#3a3a3a')
    axes[1, 1].set_xlim([0, 256])
    axes[1, 1].grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    hist_chart_path = os.path.join(output_dir, "lab3_histogram_chart.png")
    plt.savefig(hist_chart_path, dpi=120, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close(fig)

    # Save output images
    files = {
        "original": "lab3_original.png",
        "original_gray": "lab3_gray.png",
        "gray_equalized": "lab3_gray_eq.png",
        "color_equalized": "lab3_color_eq.png",
        "contrast_stretched": "lab3_contrast_stretched.png",
        "clahe_gray": "lab3_clahe_gray.png",
        "clahe_color": "lab3_clahe_color.png",
        "histogram_chart": "lab3_histogram_chart.png",
    }

    cv2.imwrite(os.path.join(output_dir, files["original"]), img_bgr)
    cv2.imwrite(os.path.join(output_dir, files["original_gray"]), img_gray)
    cv2.imwrite(os.path.join(output_dir, files["gray_equalized"]), gray_eq)
    cv2.imwrite(os.path.join(output_dir, files["color_equalized"]), color_eq)
    cv2.imwrite(os.path.join(output_dir, files["contrast_stretched"]), contrast_stretched)
    cv2.imwrite(os.path.join(output_dir, files["clahe_gray"]), gray_clahe)
    cv2.imwrite(os.path.join(output_dir, files["clahe_color"]), color_clahe)

    # Compute contrast stats (standard deviation of pixel intensity is a metric of contrast)
    std_orig = float(np.std(img_gray))
    std_eq = float(np.std(gray_eq))
    std_stretch = float(np.std(contrast_stretched))
    std_clahe = float(np.std(gray_clahe))

    return {
        "mean_brightness_orig": f"{np.mean(img_gray):.1f} / 255",
        "mean_brightness_eq": f"{np.mean(gray_eq):.1f} / 255",
        "std_orig": f"{std_orig:.2f} (Standard Deviation)",
        "std_eq": f"{std_eq:.2f} (+{((std_eq - std_orig)/std_orig)*100:.1f}%)",
        "std_stretch": f"{std_stretch:.2f} (+{((std_stretch - std_orig)/std_orig)*100:.1f}%)",
        "std_clahe": f"{std_clahe:.2f} (+{((std_clahe - std_orig)/std_orig)*100:.1f}%)",
        "clahe_params": f"Clip Limit: {clip}, Tile Grid: {grid}×{grid}",
        "images": files,
    }
