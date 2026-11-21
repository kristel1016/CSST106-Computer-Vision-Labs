import os
import cv2
import numpy as np


def process_lab1(image_path, output_dir, coord_x=50, coord_y=50, scale_percent=50):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load color image in BGR format (Part 1)
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError("Unable to load image. Check file format.")

    height, width, channels = img_bgr.shape

    # Clamp coordinates within image bounds
    x = max(0, min(int(coord_x), width - 1))
    y = max(0, min(int(coord_y), height - 1))

    # 2. Examine and modify pixel values at (y, x) (Part 1)
    original_pixel_bgr = img_bgr[y, x].tolist()  # [Blue, Green, Red]
    img_pixel_modified = img_bgr.copy()
    # Highlight a visible 15x15 marker at (y, x) in pure Red (BGR: [0, 0, 255]) so the change is observable
    y_end, x_end = min(y + 15, height), min(x + 15, width)
    img_pixel_modified[y:y_end, x:x_end] = [0, 0, 255]
    modified_pixel_bgr = img_pixel_modified[y, x].tolist()

    # 3. Convert to Grayscale (Part 1)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 4. Crop Region of Interest (ROI) - center 50% of the image (Part 2)
    start_y, end_y = int(height * 0.25), int(height * 0.75)
    start_x, end_x = int(width * 0.25), int(width * 0.75)
    img_cropped = img_bgr[start_y:end_y, start_x:end_x]

    # 5. Resize image based on scale percentage (Part 2)
    scale = max(10, min(int(scale_percent), 200)) / 100.0
    new_dim = (max(1, int(width * scale)), max(1, int(height * scale)))
    img_resized = cv2.resize(img_bgr, new_dim, interpolation=cv2.INTER_AREA)

    # 6. Rotate image by 90 degrees clockwise (Part 2)
    img_rotated = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)

    # Save outputs for Web UI display and report screenshots
    files = {
        "original": "lab1_original.png",
        "pixel_mod": "lab1_pixel_modified.png",
        "grayscale": "lab1_grayscale.png",
        "cropped": "lab1_cropped.png",
        "resized": "lab1_resized.png",
        "rotated": "lab1_rotated.png",
    }

    cv2.imwrite(os.path.join(output_dir, files["original"]), img_bgr)
    cv2.imwrite(os.path.join(output_dir, files["pixel_mod"]), img_pixel_modified)
    cv2.imwrite(os.path.join(output_dir, files["grayscale"]), img_gray)
    cv2.imwrite(os.path.join(output_dir, files["cropped"]), img_cropped)
    cv2.imwrite(os.path.join(output_dir, files["resized"]), img_resized)
    cv2.imwrite(os.path.join(output_dir, files["rotated"]), img_rotated)

    return {
        "shape": f"{height} × {width} × {channels} (Height × Width × Channels)",
        "color_order": "BGR (Blue, Green, Red)",
        "gray_shape": f"{img_gray.shape[0]} × {img_gray.shape[1]} (2D Single-Channel)",
        "coord": f"(x={x}, y={y})",
        "original_pixel": f"B={original_pixel_bgr[0]}, G={original_pixel_bgr[1]}, R={original_pixel_bgr[2]}",
        "modified_pixel": f"B={modified_pixel_bgr[0]}, G={modified_pixel_bgr[1]}, R={modified_pixel_bgr[2]}",
        "roi_bounds": f"Y[{start_y}:{end_y}], X[{start_x}:{end_x}]",
        "resized_dim": f"{new_dim[1]} × {new_dim[0]} (Height × Width at {int(scale*100)}%)",
        "rotated_dim": f"{img_rotated.shape[0]} × {img_rotated.shape[1]} (Height × Width)",
        "images": files,
    }
