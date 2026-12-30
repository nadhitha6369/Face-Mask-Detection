
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template_string, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mask_detector.keras"

app = Flask(__name__)

model = tf.keras.models.load_model(MODEL_PATH) if MODEL_PATH.exists() else None
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

PAGE = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Face Mask Detection</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: #09111f; color: #eef6ff; font-family: Arial, sans-serif; }
    .card { width: min(720px, 94vw); text-align: center; }
    h1 { margin: 0 0 18px; }
    video, canvas { width: 100%; max-height: 70vh; border-radius: 14px; background: #111b2b; }
    .controls { display: flex; justify-content: center; gap: 10px; margin-top: 14px; }
    button, label { border: 0; border-radius: 8px; padding: 11px 16px; background: #38bdf8; color: #06111d; font-weight: 700; cursor: pointer; }
    input { display: none; }
    #status { min-height: 24px; margin-top: 12px; }
  </style>
</head>
<body>
  <main class="card">
    <h1>Face Mask Detection</h1>
    <video id="video" autoplay playsinline muted></video>
    <canvas id="canvas" hidden></canvas>
    <div class="controls">
      <button id="camera">Start Camera</button>
      <label for="upload">Upload Image</label>
      <input id="upload" type="file" accept="image/*">
    </div>
    <div id="status">Ready</div>
  </main>
  <script>
    const video = document.getElementById("video");
    const canvas = document.getElementById("canvas");
    const status = document.getElementById("status");
    let stream = null;
    let timer = null;

    async function startCamera() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: true });
        video.srcObject = stream;
        canvas.hidden = true;
        video.hidden = false;
        status.textContent = "Camera started";
        timer = setInterval(analyzeFrame, 700);
      } catch (error) {
        status.textContent = "Camera unavailable: " + error.message;
      }
    }

    async function analyzeFrame() {
      if (!video.videoWidth) return;
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext("2d").drawImage(video, 0, 0);
      const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.85));
      const form = new FormData();
      form.append("image", blob, "frame.jpg");
      sendImage(form);
    }

    async function sendImage(form) {
      try {
        const response = await fetch("/predict", { method: "POST", body: form });
        const data = await response.json();
        status.textContent = data.message || "No face detected";
      } catch (error) {
        status.textContent = "Analysis failed";
      }
    }

    document.getElementById("camera").onclick = startCamera;
    document.getElementById("upload").onchange = async event => {
      if (timer) clearInterval(timer);
      const file = event.target.files[0];
      if (!file) return;
      if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
      }
      const url = URL.createObjectURL(file);
      video.hidden = true;
      canvas.hidden = false;
      const image = new Image();
      image.onload = async () => {
        canvas.width = image.width;
        canvas.height = image.height;
        canvas.getContext("2d").drawImage(image, 0, 0);
        canvas.toBlob(blob => {
          const form = new FormData();
          form.append("image", blob, "upload.jpg");
          sendImage(form);
        }, "image/jpeg", 0.9);
      };
      image.src = url;
    };
  </script>
</body>
</html>
"""


def analyze_image(frame):
    if model is None:
        return "Model not trained yet. Run train_model.py first."

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    if len(faces) == 0:
        return "No face detected"

    results = []
    for x, y, w, h in faces:
        face = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224, 224))
        face = np.expand_dims(face, axis=0)
        face = tf.keras.applications.mobilenet_v2.preprocess_input(
            face.astype("float32")
        )
        score = float(model.predict(face, verbose=0)[0][0])
        label = "Without Mask" if score >= 0.5 else "With Mask"
        results.append(f"{label} ({max(score, 1-score):.1%})")

    return " | ".join(results)


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/predict")
def predict():
    uploaded = request.files.get("image")
    if uploaded is None:
        return jsonify(message="No image received"), 400

    file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(message="Invalid image"), 400

    return jsonify(message=analyze_image(frame))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
