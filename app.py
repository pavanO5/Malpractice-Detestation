from flask import Flask, render_template, request, redirect, url_for
from ultralytics import YOLO
import os
import cv2
import time
from werkzeug.utils import secure_filename

# ================== CONFIG ==================
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'static/results'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # Allow up to 500 MB uploads
MODEL_PATH = r"C:\Users\pavan\OneDrive\Desktop\Dlia Project\best (3).pt"
# ============================================

# Ensure upload & result folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Custom Jinja filter to get filename
@app.template_filter('basename')
def basename_filter(path):
    return os.path.basename(path)

# Load YOLO model once
model = YOLO(MODEL_PATH)

# Helper function to process detections
def process_detections(image_paths):
    detections = {}
    annotated_dir = os.path.join(app.config['OUTPUT_FOLDER'], "annotated")
    os.makedirs(annotated_dir, exist_ok=True)

    for img_path in image_paths:
        results = model(img_path, conf=0.25, verbose=False)
        annotated_frame = results[0].plot()
        save_path = os.path.join(annotated_dir, os.path.basename(img_path))
        cv2.imwrite(save_path, annotated_frame)

        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                cls_name = model.names[cls_id]

                if cls_name not in detections:
                    detections[cls_name] = []
                detections[cls_name].append((conf, save_path))

    # Sort top 5 per class
    for cls_name, preds in detections.items():
        preds.sort(reverse=True, key=lambda x: x[0])
        detections[cls_name] = preds[:5]

    return detections, annotated_dir

# ================== ROUTES ==================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    mode = request.form.get('mode')
    detections = {}

    # ---------- MODE 1: IMAGE FOLDER ----------
    if mode == 'image':
        files = request.files.getlist('images')
        if not files or files[0].filename == '':
            return "⚠️ No images selected. Please upload a folder with images.", 400

        upload_dir = os.path.join(app.config['UPLOAD_FOLDER'], 'images')
        os.makedirs(upload_dir, exist_ok=True)
        image_paths = []

        for file in files:
            filename = secure_filename(file.filename)
            file_path = os.path.join(upload_dir, filename)
            file.save(file_path)
            image_paths.append(file_path)

        detections, annotated_dir = process_detections(image_paths)

    # ---------- MODE 2: VIDEO UPLOAD ----------
    elif mode == 'video':
        video_file = request.files.get('video')
        if not video_file or video_file.filename == '':
            return "⚠️ No video selected.", 400

        upload_dir = os.path.join(app.config['UPLOAD_FOLDER'], 'videos')
        os.makedirs(upload_dir, exist_ok=True)
        video_path = os.path.join(upload_dir, secure_filename(video_file.filename))
        video_file.save(video_path)

        cap = cv2.VideoCapture(video_path)
        frame_dir = os.path.join(app.config['UPLOAD_FOLDER'], 'video_frames')
        os.makedirs(frame_dir, exist_ok=True)
        frame_paths = []
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            frame_filename = os.path.join(frame_dir, f"frame_{frame_count:05d}.jpg")
            cv2.imwrite(frame_filename, frame)
            frame_paths.append(frame_filename)

        cap.release()
        detections, annotated_dir = process_detections(frame_paths)

    # ---------- MODE 3: WEBCAM (1 minute) ----------
    elif mode == 'webcam':
        cap = cv2.VideoCapture(0)
        frame_dir = os.path.join(app.config['UPLOAD_FOLDER'], 'webcam_frames')
        os.makedirs(frame_dir, exist_ok=True)
        frame_paths = []
        frame_count = 0
        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            frame_filename = os.path.join(frame_dir, f"frame_{frame_count:05d}.jpg")
            cv2.imwrite(frame_filename, frame)
            frame_paths.append(frame_filename)

            # Stop after 60 seconds
            if time.time() - start_time > 60:
                break

        cap.release()
        detections, annotated_dir = process_detections(frame_paths)

    else:
        return redirect(url_for('index'))

    return render_template('result.html', detections=detections, annotated_dir=annotated_dir)

# ================== MAIN ==================
if __name__ == "__main__":
    app.run(debug=True)
