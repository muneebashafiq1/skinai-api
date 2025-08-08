from flask import Flask, request, jsonify
from PIL import Image
import io
from ultralytics import YOLO

app = Flask(__name__)
model = YOLO("best.pt")  # Upload this model when deploying

@app.route("/predict", methods=["POST"])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400

    image_file = request.files['image']
    image = Image.open(io.BytesIO(image_file.read())).convert("RGB")
    image = image.resize((640, 640))

    results = model(image)
    output = []
    for box in results[0].boxes:
        label = model.names[int(box.cls[0])]
        confidence = float(box.conf[0])
        bbox = box.xyxy[0].tolist()
        output.append({
            "label": label,
            "confidence": round(confidence, 2),
            "bbox": bbox
        })

    return jsonify({"results": output})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
