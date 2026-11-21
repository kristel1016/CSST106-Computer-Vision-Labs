import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def process_lab5(image_path, output_dir, n_components=50):
    os.makedirs(output_dir, exist_ok=True)

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError("Unable to load input image.")

    # Target standard dimension for facial processing (e.g., 64x64)
    target_h, target_w = 64, 64
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_resized = cv2.resize(img_gray, (target_w, target_h))

    # 1. Generate or load a representative face dataset for PCA Eigenface basis
    # To be 100% resilient offline and fast, we build an ensemble of synthetic facial bases
    # and perturbations + patches from the input image.
    X, h, w = _get_or_create_face_dataset(target_h, target_w, img_resized)

    # Number of components requested
    max_k = min(int(n_components), X.shape[0] - 1, 150)
    max_k = max(5, max_k)

    # 2. Fit PCA with Whitening (Task 2)
    pca = PCA(n_components=max_k, whiten=True, svd_solver='randomized', random_state=42)
    pca.fit(X)

    # Cumulative explained variance
    cum_var = np.cumsum(pca.explained_variance_ratio_) * 100.0
    k_90 = int(np.argmax(cum_var >= 90.0) + 1) if np.any(cum_var >= 90.0) else max_k

    # 3. Plot Cumulative Explained Variance (Task 5 Deliverable)
    fig_var, ax_var = plt.subplots(figsize=(8, 4.5))
    fig_var.patch.set_facecolor('#fff0f3')
    ax_var.plot(range(1, len(cum_var) + 1), cum_var, color='#ff6b8a', lw=2.5, label='Cumulative Variance')
    ax_var.axhline(90, color='#e63762', linestyle='--', lw=1.5, label='90% Variance Threshold')
    if np.any(cum_var >= 90.0):
        ax_var.axvline(k_90, color='#7b2cbf', linestyle=':', lw=1.5, label=f'k={k_90} Components (90%)')
    ax_var.set_title("PCA Cumulative Explained Variance vs. Number of Components", fontsize=11, fontweight='bold', color='#3a3a3a')
    ax_var.set_xlabel("Number of Principal Components (Eigenfaces)", fontsize=10)
    ax_var.set_ylabel("Explained Variance (%)", fontsize=10)
    ax_var.grid(True, linestyle='--', alpha=0.35)
    ax_var.legend(loc='lower right')
    plt.tight_layout()
    var_plot_path = os.path.join(output_dir, "lab5_variance_curve.png")
    plt.savefig(var_plot_path, dpi=120, facecolor=fig_var.get_facecolor(), bbox_inches='tight')
    plt.close(fig_var)

    # 4. Extract and Visualize Top 8 Eigenfaces (Task 3)
    eigenfaces = pca.components_[:8].reshape(-1, h, w)
    fig_ef, axes = plt.subplots(2, 4, figsize=(10, 5))
    fig_ef.patch.set_facecolor('#fff0f3')
    for i, ax in enumerate(axes.flat):
        if i < len(eigenfaces):
            # Normalize for visualization
            ef = eigenfaces[i]
            ef_norm = (ef - ef.min()) / (ef.max() - ef.min() + 1e-8)
            ax.imshow(ef_norm, cmap='bone')
            ax.set_title(f"Eigenface #{i+1}", fontsize=9, fontweight='bold', color='#3a3a3a')
        ax.axis('off')
    plt.suptitle("Top 8 Principal Components (Eigenfaces)", fontsize=12, fontweight='bold', color='#ff6b8a')
    plt.tight_layout()
    ef_plot_path = os.path.join(output_dir, "lab5_eigenfaces.png")
    plt.savefig(ef_plot_path, dpi=120, facecolor=fig_ef.get_facecolor(), bbox_inches='tight')
    plt.close(fig_ef)

    # 5. Image Projection & Multi-Component Reconstruction
    # Flatten input image
    x_input = img_resized.reshape(1, -1)
    
    # Project to PCA space
    x_proj = pca.transform(x_input)

    # Reconstruct at varying component counts: k = [5, 15, 30, max_k]
    test_ks = sorted(list({min(5, max_k), min(15, max_k), min(30, max_k), max_k}))
    reconstructions = {}
    for k in test_ks:
        # Zero out components beyond k
        proj_k = np.zeros_like(x_proj)
        proj_k[:, :k] = x_proj[:, :k]
        # Inverse transform
        rec = pca.inverse_transform(proj_k).reshape(h, w)
        rec = np.clip(rec, 0, 255).astype(np.uint8)
        # Resize back to original aspect ratio
        rec_display = cv2.resize(rec, (img_bgr.shape[1], img_bgr.shape[0]))
        rec_filename = f"lab5_recon_k{k}.png"
        cv2.imwrite(os.path.join(output_dir, rec_filename), rec_display)
        reconstructions[k] = rec_filename

    # Also save primary reconstruction
    primary_k = test_ks[-1]
    rec_primary_file = reconstructions[primary_k]

    files = {
        "original": "lab5_original.png",
        "preprocessed": "lab5_preprocessed.png",
        "variance_curve": "lab5_variance_curve.png",
        "eigenfaces": "lab5_eigenfaces.png",
        "reconstructed": rec_primary_file,
    }

    cv2.imwrite(os.path.join(output_dir, files["original"]), img_bgr)
    cv2.imwrite(os.path.join(output_dir, files["preprocessed"]), img_resized)

    # Compression ratio
    raw_dims = h * w
    comp_ratio = raw_dims / max_k

    return {
        "raw_dimensions": f"{raw_dims} dimensions ({h}×{w} pixels)",
        "pca_components": f"{max_k} components (Whiten=True)",
        "compression_ratio": f"{comp_ratio:.1f}:1 feature reduction",
        "var_explained_total": f"{cum_var[-1]:.2f}%",
        "var_90_threshold": f"{k_90} components required for 90% variance",
        "reconstructions": reconstructions,
        "images": files,
    }


def _get_or_create_face_dataset(h, w, anchor_img):
    """Generates a stable, fast multi-subject synthetic face dataset including anchor perturbations."""
    np.random.seed(42)
    n_samples = 120
    X = []

    # Include anchor image and geometric variations
    for angle in [-15, -10, -5, 0, 5, 10, 15]:
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        rot = cv2.warpAffine(anchor_img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        X.append(rot.flatten().astype(np.float64))
        # Flipped
        X.append(cv2.flip(rot, 1).flatten().astype(np.float64))

    # Generate synthetic stylized face templates (ellipsoid face, eyes, nose, mouth)
    y_grid, x_grid = np.ogrid[:h, :w]
    cy, cx = h // 2, w // 2

    for i in range(n_samples - len(X)):
        # Random face shape parameters
        face_rx = np.random.uniform(w * 0.3, w * 0.45)
        face_ry = np.random.uniform(h * 0.35, h * 0.48)
        face_mask = ((x_grid - cx)**2 / face_rx**2 + (y_grid - cy)**2 / face_ry**2) <= 1.0

        base_intensity = np.random.uniform(120, 200)
        face = np.full((h, w), 40.0)  # dark background
        face[face_mask] = base_intensity

        # Eye positions
        eye_y = int(cy - h * 0.12 + np.random.uniform(-2, 2))
        eye_offset = int(w * 0.18 + np.random.uniform(-2, 2))
        # Draw eyes (darker ellipses)
        for ex in [cx - eye_offset, cx + eye_offset]:
            eye_mask = ((x_grid - ex)**2 / (w * 0.06)**2 + (y_grid - eye_y)**2 / (h * 0.04)**2) <= 1.0
            face[eye_mask] = base_intensity * 0.3

        # Nose (vertical shadow)
        nose_y1, nose_y2 = int(cy - h * 0.05), int(cy + h * 0.08)
        face[nose_y1:nose_y2, cx-1:cx+2] = base_intensity * 0.6

        # Mouth (horizontal curve)
        mouth_y = int(cy + h * 0.22 + np.random.uniform(-2, 2))
        mouth_w = int(w * 0.15 + np.random.uniform(-3, 3))
        face[mouth_y:mouth_y+2, cx-mouth_w:cx+mouth_w] = base_intensity * 0.4

        # Add Gaussian noise
        noise = np.random.normal(0, 10, (h, w))
        face = np.clip(face + noise, 0, 255)

        X.append(face.flatten())

    return np.array(X, dtype=np.float64), h, w
