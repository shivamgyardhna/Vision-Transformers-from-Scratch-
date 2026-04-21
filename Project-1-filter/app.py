from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
import numpy as np
import base64
import io

app = Flask(__name__)

def apply_kernel(image, kernel):
    img = np.array(image, dtype=np.float32)
    k = np.array(kernel, dtype=np.float32)
    out = np.zeros_like(img)
    h, w = img.shape[:2]
    for ky in range(3):
        for kx in range(3):
            dy, dx = ky - 1, kx - 1
            src = img[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
            dst_y = slice(max(0, -dy), h - max(0, dy))
            dst_x = slice(max(0, -dx), w - max(0, dx))
            out[dst_y, dst_x] += src * k[ky, kx]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/apply", methods=["POST"])
def apply():
    data = request.json
    img_data = base64.b64decode(data["image"].split(",")[1])
    image = Image.open(io.BytesIO(img_data)).convert("RGB")

    # Resize if too large
    image.thumbnail((600, 600))

    kernel = data["kernel"]
    result = apply_kernel(image, kernel)

    buf = io.BytesIO()
    result.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return jsonify({"image": "data:image/png;base64," + encoded})

if __name__ == "__main__":
    app.run(debug=True)
