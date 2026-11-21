import os
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename

from labs.lab1_image_ops import process_lab1
from labs.lab2_edge_ops import process_lab2
from labs.lab3_hist_ops import process_lab3
from labs.lab4_feature_ops import process_lab4
from labs.lab5_pca_ops import process_lab5
from labs.lab6_yolo_ops import process_lab6
from labs.lab7_segmentation_ops import process_lab7

app = Flask(__name__)
UPLOAD_FOLDER = os.path.join("static", "uploads")
OUTPUT_FOLDER = os.path.join("static", "outputs")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ── Dynamic Lab Registry ───────────────────────────────────────
LABS = [
    {
        "id": "lab1",
        "pill": "Lab 1",
        "num": "01",
        "title": "Image Manipulation",
        "subtitle": "Matrix inspection, BGR channels, crop, scale & rotation",
        "tag": "Week 1-2",
        "outputs": "6 outputs",
        "svg": "M4 4h7v7H4zm9 0h7v7h-7zm-9 9h7v7H4zm9 0h7v7h-7z"
    },
    {
        "id": "lab2",
        "pill": "Lab 2",
        "num": "02",
        "title": "Edge Detection",
        "subtitle": "Gaussian blur, Sobel gradients & Canny hysteresis",
        "tag": "Week 3-4",
        "outputs": "6 outputs",
        "svg": "M19 3H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2V5c0-1.1-.9-2-2-2zm-7 14l-5-5 1.41-1.41L12 14.17l7.59-7.59L21 8l-9 9z"
    },
    {
        "id": "lab3",
        "pill": "Lab 3",
        "num": "03",
        "title": "Histogram & Contrast",
        "subtitle": "Global equalization, YUV color & adaptive CLAHE",
        "tag": "Week 4-5",
        "outputs": "7 outputs",
        "svg": "M5 9.2h3V19H5zM10.6 5h2.8v14h-2.8zm5.6 8H19v6h-2.8z"
    },
    {
        "id": "lab4",
        "pill": "Lab 4",
        "num": "04",
        "title": "Feature Matching",
        "subtitle": "SURF, SIFT & ORB rich keypoints and BF matching",
        "tag": "Week 6",
        "outputs": "5 outputs",
        "svg": "M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm1 17.93c-3.95-.49-7-3.85-7-7.93 0-.62.08-1.21.21-1.79L9 15v1c0 1.1.9 2 2 2v1.93zm6.9-2.54c-.26-.81-1-1.39-1.9-1.39h-1v-3c0-.55-.45-1-1-1H8v-2h2c.55 0 1-.45 1-1V7h2c1.1 0 2-.9 2-2v-.41c2.93 1.19 5 4.06 5 7.41 0 2.08-.8 3.97-2.1 5.39z"
    },
    {
        "id": "lab5",
        "pill": "Lab 5",
        "num": "05",
        "title": "PCA Eigenfaces",
        "subtitle": "Dimensionality reduction, variance curve & reconstruction",
        "tag": "Week 7-8",
        "outputs": "5 outputs",
        "svg": "M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm0 3c1.66 0 3 1.34 3 3s-1.34 3-3 3-3-1.34-3-3 1.34-3 3-3zm0 14.2c-2.5 0-4.71-1.28-6-3.22.03-1.99 4-3.08 6-3.08 1.99 0 5.97 1.09 6 3.08-1.29 1.94-3.5 3.22-6 3.22z"
    },
    {
        "id": "lab6",
        "pill": "Lab 6",
        "num": "06",
        "title": "YOLOv11 Detection",
        "subtitle": "Deep learning bounding box inference & coordinates",
        "tag": "Week 8-9",
        "outputs": "2 outputs",
        "svg": "M3 5v14c0 1.1.89 2 2 2h14c1.1 0 2-.9 2-2V5c0-1.1-.9-2-2-2H5c-1.11 0-2 .9-2 2zm12 4c0 1.66-1.34 3-3 3s-3-1.34-3-3 1.34-3 3-3 3 1.34 3 3z"
    },
    {
        "id": "lab7",
        "pill": "Lab 7",
        "num": "07",
        "title": "Image Segmentation",
        "subtitle": "Otsu threshold, watershed, contours & K-Means clustering",
        "tag": "Week 13",
        "outputs": "6 outputs",
        "svg": "M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-1 17.93c-3.95-.49-7-3.85-7-7.93 0-.62.08-1.21.21-1.79L9 15v1c0 1.1.9 2 2 2v1.93zm6.9-2.54c-.26-.81-1-1.39-1.9-1.39h-1v-3c0-.55-.45-1-1-1H8v-2h2c.55 0 1-.45 1-1V7h2c1.1 0 2-.9 2-2v-.41c2.93 1.19 5 4.06 5 7.41 0 2.08-.8 3.97-2.1 5.39z"
    },
]


@app.context_processor
def inject_labs():
    return {"labs": LABS}


@app.route("/")
def index():
    return render_template("index.html", active_lab="home")


# ── Lab 1: Image Manipulation ─────────────────────────────────
@app.route("/lab1", methods=["GET", "POST"])
def lab1():
    results = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")
        coord_x = request.form.get("coord_x", 50)
        coord_y = request.form.get("coord_y", 50)
        scale_percent = request.form.get("scale_percent", 50)

        if not file or file.filename == "":
            error = "Please upload a valid image file."
        else:
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            try:
                results = process_lab1(filepath, OUTPUT_FOLDER, coord_x, coord_y, scale_percent)
            except Exception as e:
                error = str(e)

    return render_template("lab1.html", active_lab="lab1", results=results, error=error)


# ── Lab 2: Edge Detection ──────────────────────────────────────
@app.route("/lab2", methods=["GET", "POST"])
def lab2():
    results = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")
        blur_ksize = request.form.get("blur_ksize", 3)
        canny_thresh1 = request.form.get("canny_thresh1", 100)
        canny_thresh2 = request.form.get("canny_thresh2", 200)

        if not file or file.filename == "":
            error = "Please upload an image file."
        else:
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            try:
                results = process_lab2(filepath, OUTPUT_FOLDER, blur_ksize, canny_thresh1, canny_thresh2)
            except Exception as e:
                error = str(e)

    return render_template("lab2.html", active_lab="lab2", results=results, error=error)


# ── Lab 3: Histogram Equalization & Contrast ───────────────────
@app.route("/lab3", methods=["GET", "POST"])
def lab3():
    results = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")
        clip_limit = request.form.get("clip_limit", 2.0)
        tile_grid = request.form.get("tile_grid", 8)

        if not file or file.filename == "":
            error = "Please upload an image file."
        else:
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            try:
                results = process_lab3(filepath, OUTPUT_FOLDER, clip_limit, tile_grid)
            except Exception as e:
                error = str(e)

    return render_template("lab3.html", active_lab="lab3", results=results, error=error)


# ── Lab 4: Feature Detection & Matching ────────────────────────
@app.route("/lab4", methods=["GET", "POST"])
def lab4():
    results = None
    error = None

    if request.method == "POST":
        file1 = request.files.get("image")
        file2 = request.files.get("image2")
        detector_name = request.form.get("detector_name", "ORB")
        n_features = request.form.get("n_features", 500)

        if not file1 or file1.filename == "":
            error = "Please upload at least a primary image."
        else:
            filename1 = secure_filename(file1.filename)
            filepath1 = os.path.join(UPLOAD_FOLDER, filename1)
            file1.save(filepath1)

            filepath2 = None
            if file2 and file2.filename != "":
                filename2 = secure_filename(file2.filename)
                filepath2 = os.path.join(UPLOAD_FOLDER, filename2)
                file2.save(filepath2)

            try:
                results = process_lab4(filepath1, OUTPUT_FOLDER, filepath2, detector_name, n_features)
            except Exception as e:
                error = str(e)

    return render_template("lab4.html", active_lab="lab4", results=results, error=error)


# ── Lab 5: PCA & Eigenfaces ───────────────────────────────────
@app.route("/lab5", methods=["GET", "POST"])
def lab5():
    results = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")
        n_components = request.form.get("n_components", 50)

        if not file or file.filename == "":
            error = "Please upload an image file."
        else:
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            try:
                results = process_lab5(filepath, OUTPUT_FOLDER, n_components)
            except Exception as e:
                error = str(e)

    return render_template("lab5.html", active_lab="lab5", results=results, error=error)


# ── Lab 6: YOLO Object Detection ───────────────────────────────
@app.route("/lab6", methods=["GET", "POST"])
def lab6():
    results = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")
        conf_threshold = request.form.get("conf_threshold", 0.25)
        model_choice = request.form.get("model_choice", "yolo11n.pt")

        if not file or file.filename == "":
            error = "Please upload an image file."
        else:
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            try:
                results = process_lab6(filepath, OUTPUT_FOLDER, conf_threshold, model_choice)
            except Exception as e:
                error = str(e)

    return render_template("lab6.html", active_lab="lab6", results=results, error=error)


# ── Lab 7: Image Segmentation ─────────────────────────────────
@app.route("/lab7", methods=["GET", "POST"])
def lab7():
    results = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")
        k_clusters = request.form.get("k_clusters", 3)
        adaptive_block = request.form.get("adaptive_block", 11)

        if not file or file.filename == "":
            error = "Please upload an image file."
        else:
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            try:
                results = process_lab7(filepath, OUTPUT_FOLDER, k_clusters, adaptive_block)
            except Exception as e:
                error = str(e)

    return render_template("lab7.html", active_lab="lab7", results=results, error=error)


if __name__ == "__main__":
    app.run(debug=True)
