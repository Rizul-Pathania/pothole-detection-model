from flask import Flask, render_template, Response, jsonify, request
import cv2
import supervision as sv
from ultralytics import YOLO
import time
import os
import math
from werkzeug.utils import secure_filename



app = Flask(__name__)


PR_MODEL_PATH = os.environ.get("POTHOLE_MODEL_PATH", "best.pt")
PR_CONFIDENCE = float(os.environ.get("POTHOLE_CONF", "0.25"))
PR_IOU = float(os.environ.get("POTHOLE_IOU", "0.5"))
PR_DEFAULT_IMAGE_PATH = os.environ.get("POTHOLE_DEFAULT_IMAGE", "test/test2.png")
PR_UPLOAD_DIR = os.path.join(app.root_path, "static", "uploads")
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("POTHOLE_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))  # 10MB default

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PR_DISPLAY_CONFIG = {
    'window_title': "Group no 270pip install  Pothole Computer Vision Project",
    'window_size': (1280, 720),
    'color_scheme': "PR_DARK_BLUE",
    'fps_display': True
}


detection_count = 0
current_image_path = PR_DEFAULT_IMAGE_PATH

class PyResearchVisualizer:
   
    
    def __init__(self):
        self._patch_ultralytics_attention_if_needed()
        self.model = YOLO(PR_MODEL_PATH)
        self.box_annotator = sv.RoundBoxAnnotator(
            thickness=2,
            color=sv.Color.from_hex("#0055FF")
        )
        self.label_annotator = sv.LabelAnnotator(
            text_scale=0.7,
            text_thickness=1,
            text_color=sv.Color.WHITE,
            text_padding=10
        )
    

    def _patch_ultralytics_attention_if_needed(self) -> None:
        """
        Some Ultralytics releases contain an AAttn forward() that expects `self.qkv`,
        while certain checkpoints instantiate AAttn modules with `self.qk` + `self.v`.
        That mismatch causes runtime errors and results in zero detections.

        This patch makes AAttn.forward() support both layouts.
        """
        try:
            import torch
            from ultralytics.nn.modules.block import AAttn
        except Exception:
            return

        original_forward = getattr(AAttn, "forward", None)
        if original_forward is None:
            return

        # Avoid double-patching
        if getattr(AAttn, "_pothole_patched", False):
            return

        def _forward_patched(self, x):  # type: ignore[no-redef]
            try:
                return original_forward(self, x)
            except AttributeError as e:
                # Fall back only for the known mismatch: qkv missing but qk exists
                if not (hasattr(self, "qk") and hasattr(self, "v")):
                    raise
                if "qkv" not in str(e):
                    raise

                b, c, h, w = x.shape
                n = h * w

                # Positional encoding (depthwise conv in Ultralytics)
                if hasattr(self, "pe"):
                    x = x + self.pe(x)

                qk = self.qk(x)  # [B, 2C, H, W]
                v = self.v(x)    # [B, C, H, W]

                qk = qk.flatten(2).transpose(1, 2)  # [B, N, 2C]
                v = v.flatten(2).transpose(1, 2)    # [B, N, C]

                q, k = qk.chunk(2, dim=-1)          # [B, N, C] each

                heads = int(getattr(self, "num_heads", 8))
                head_dim = c // heads if heads > 0 else c
                scale = 1.0 / math.sqrt(head_dim) if head_dim > 0 else 1.0

                q = q.view(b, n, heads, head_dim).transpose(1, 2)  # [B, H, N, D]
                k = k.view(b, n, heads, head_dim).transpose(1, 2)  # [B, H, N, D]
                v = v.view(b, n, heads, head_dim).transpose(1, 2)  # [B, H, N, D]

                attn = (q @ k.transpose(-2, -1)) * scale            # [B, H, N, N]
                attn = torch.softmax(attn, dim=-1)

                out = attn @ v                                      # [B, H, N, D]
                out = out.transpose(1, 2).contiguous().view(b, n, c) # [B, N, C]
                out = out.transpose(1, 2).view(b, c, h, w)          # [B, C, H, W]

                if hasattr(self, "proj"):
                    out = self.proj(out)
                return out

        AAttn.forward = _forward_patched  # type: ignore[assignment]
        AAttn._pothole_patched = True  # type: ignore[attr-defined]

        
    def process_frame(self, frame):
    
        global detection_count
        results = self.model.predict(frame, conf=PR_CONFIDENCE, iou=PR_IOU, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)

        print("Detections:", len(detections))
        
     
        detection_count = len(detections) 
        
       
        annotated_frame = self.box_annotator.annotate(
            scene=frame,
            detections=detections
        )
        annotated_frame = self.label_annotator.annotate(
            scene=annotated_frame,
            detections=detections
        )
        
        return annotated_frame

def _ensure_upload_dir() -> None:
    os.makedirs(PR_UPLOAD_DIR, exist_ok=True)

def _is_allowed_filename(filename: str) -> bool:
    _, ext = os.path.splitext(filename.lower())
    return ext in ALLOWED_EXTENSIONS

def _get_active_image_path() -> str:
    global current_image_path
    if current_image_path and os.path.exists(current_image_path):
        return current_image_path
    return PR_DEFAULT_IMAGE_PATH

def generate_frames():
    print("🔥 generate_frames started")

    visualizer = PyResearchVisualizer()
    
    frame = cv2.imread(_get_active_image_path())
    print("Frame loaded:", frame is not None)

    if frame is None:
        return
    
    while True:
        output_frame = visualizer.process_frame(frame)

        _, buffer = cv2.imencode('.jpg', output_frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    visualizer = PyResearchVisualizer()

    frame = cv2.imread(_get_active_image_path())

    if frame is None:
        return "Image not found", 404

    output_frame = visualizer.process_frame(frame)

    _, buffer = cv2.imencode('.jpg', output_frame)

    return Response(buffer.tobytes(), mimetype='image/jpeg')

@app.route('/detection_count')
def get_detection_count():
    return jsonify({'detections': detection_count})

@app.route('/upload', methods=['POST'])
def upload_image():
    global current_image_path
    _ensure_upload_dir()

    if "image" not in request.files:
        return jsonify({"ok": False, "error": "No file field 'image'"}), 400

    file = request.files["image"]
    if not file or not file.filename:
        return jsonify({"ok": False, "error": "No file selected"}), 400

    if not _is_allowed_filename(file.filename):
        return jsonify({"ok": False, "error": "Unsupported file type"}), 400

    safe_name = secure_filename(file.filename)
    root, ext = os.path.splitext(safe_name)
    filename = f"upload_{int(time.time())}{ext.lower()}"
    save_path = os.path.join(PR_UPLOAD_DIR, filename)
    file.save(save_path)

    # Store as relative path so cv2 can read it from project root too
    current_image_path = os.path.join("static", "uploads", filename)
    return jsonify({"ok": True, "path": current_image_path})

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0')