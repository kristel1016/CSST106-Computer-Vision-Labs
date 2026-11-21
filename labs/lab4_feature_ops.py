import os
import time
import cv2
import numpy as np


def get_detector(name="ORB", n_features=500, hessian_thresh=400):
    """Factory to get SURF, SIFT, or ORB detector safely."""
    name_upper = name.upper()
    if "SURF" in name_upper:
        try:
            return cv2.xfeatures2d.SURF_create(hessianThreshold=float(hessian_thresh)), "SURF"
        except (AttributeError, cv2.error):
            # Fallback to SIFT if SURF is patented/unavailable
            try:
                return cv2.SIFT_create(nfeatures=int(n_features)), "SIFT (SURF Fallback)"
            except Exception:
                return cv2.ORB_create(nfeatures=int(n_features)), "ORB (SURF Fallback)"
    elif "SIFT" in name_upper:
        try:
            return cv2.SIFT_create(nfeatures=int(n_features)), "SIFT"
        except Exception:
            return cv2.ORB_create(nfeatures=int(n_features)), "ORB (SIFT Fallback)"
    else:
        return cv2.ORB_create(nfeatures=int(n_features)), "ORB"


def process_lab4(image_path1, output_dir, image_path2=None, detector_name="ORB", n_features=500, hessian_thresh=400):
    os.makedirs(output_dir, exist_ok=True)

    img1_bgr = cv2.imread(image_path1)
    if img1_bgr is None:
        raise ValueError("Unable to load primary image.")
    gray1 = cv2.cvtColor(img1_bgr, cv2.COLOR_BGR2GRAY)

    # If secondary image is not provided, generate a rotated & scaled version to demonstrate matching
    if image_path2 and os.path.exists(image_path2):
        img2_bgr = cv2.imread(image_path2)
        if img2_bgr is None:
            img2_bgr = _create_transformed_pair(img1_bgr)
    else:
        img2_bgr = _create_transformed_pair(img1_bgr)
    gray2 = cv2.cvtColor(img2_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Primary Feature Detection
    detector, actual_name = get_detector(detector_name, n_features, hessian_thresh)
    t0 = time.time()
    kp1, des1 = detector.detectAndCompute(gray1, None)
    t_det1 = (time.time() - t0) * 1000.0

    t0 = time.time()
    kp2, des2 = detector.detectAndCompute(gray2, None)
    t_det2 = (time.time() - t0) * 1000.0

    # Draw rich keypoints with size & orientation
    img1_kp = cv2.drawKeypoints(
        img1_bgr, kp1, None, color=(255, 107, 138),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    # 2. Compare with alternative detectors on Image 1
    # Check ORB
    orb = cv2.ORB_create(nfeatures=500)
    t0 = time.time()
    orb_kp, _ = orb.detectAndCompute(gray1, None)
    t_orb = (time.time() - t0) * 1000.0

    # Check SIFT
    try:
        sift = cv2.SIFT_create(nfeatures=500)
        t0 = time.time()
        sift_kp, _ = sift.detectAndCompute(gray1, None)
        t_sift = (time.time() - t0) * 1000.0
    except Exception:
        sift_kp = []
        t_sift = 0.0

    # Draw SIFT / ORB comparison visualization
    img_orb_kp = cv2.drawKeypoints(img1_bgr, orb_kp, None, color=(58, 134, 255), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    # 3. Feature Matching (BFMatcher)
    match_img = None
    num_matches = 0
    num_good_matches = 0
    if des1 is not None and des2 is not None and len(des1) > 0 and len(des2) > 0:
        is_binary = ("ORB" in actual_name)
        norm_type = cv2.NORM_HAMMING if is_binary else cv2.NORM_L2
        bf = cv2.BFMatcher(norm_type, crossCheck=False)

        try:
            raw_matches = bf.knnMatch(des1, des2, k=2)
            good_matches = []
            for m_n in raw_matches:
                if len(m_n) == 2:
                    m, n = m_n
                    # Lowe's ratio test
                    if m.distance < 0.75 * n.distance:
                        good_matches.append(m)

            num_matches = len(raw_matches)
            num_good_matches = len(good_matches)

            # Draw top matches (up to 50 for clean visualization)
            good_matches = sorted(good_matches, key=lambda x: x.distance)[:50]
            match_img = cv2.drawMatches(
                img1_bgr, kp1, img2_bgr, kp2, good_matches, None,
                matchColor=(0, 230, 118), singlePointColor=(255, 82, 82),
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            )
        except Exception:
            match_img = None

    if match_img is None:
        # Fallback side by side image if matching could not compute
        h1, w1 = img1_bgr.shape[:2]
        h2, w2 = img2_bgr.shape[:2]
        h_max = max(h1, h2)
        match_img = np.zeros((h_max, w1 + w2, 3), dtype=np.uint8)
        match_img[:h1, :w1] = img1_bgr
        match_img[:h2, w1:w1+w2] = img2_bgr

    # Save output images
    files = {
        "original": "lab4_original.png",
        "keypoints": "lab4_keypoints.png",
        "orb_comparison": "lab4_orb.png",
        "paired_image": "lab4_paired.png",
        "matches": "lab4_matches.png",
    }

    cv2.imwrite(os.path.join(output_dir, files["original"]), img1_bgr)
    cv2.imwrite(os.path.join(output_dir, files["keypoints"]), img1_kp)
    cv2.imwrite(os.path.join(output_dir, files["orb_comparison"]), img_orb_kp)
    cv2.imwrite(os.path.join(output_dir, files["paired_image"]), img2_bgr)
    cv2.imwrite(os.path.join(output_dir, files["matches"]), match_img)

    return {
        "detector_used": actual_name,
        "kp_count_img1": f"{len(kp1)} keypoints ({t_det1:.1f} ms)",
        "kp_count_img2": f"{len(kp2)} keypoints ({t_det2:.1f} ms)",
        "orb_count": f"{len(orb_kp)} keypoints ({t_orb:.1f} ms)",
        "sift_count": f"{len(sift_kp)} keypoints ({t_sift:.1f} ms)" if sift_kp else "N/A",
        "raw_matches": f"{num_matches}",
        "good_matches": f"{num_good_matches} (Lowe's ratio test < 0.75)",
        "images": files,
    }


def _create_transformed_pair(img):
    """Helper to rotate and scale the input image to test invariance."""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    # 25 degree rotation and 0.85 scaling
    M = cv2.getRotationMatrix2D(center, 25, 0.85)
    transformed = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    return transformed
