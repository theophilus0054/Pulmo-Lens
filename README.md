# Pulmo-Lens

Pulmo-Lens is a web application for **pneumonia opacity instance segmentation** on frontal chest radiographs using a **YOLOv8n-seg** model trained on the Roboflow `hpuos/pneumonia-segmentation` (v1) dataset.

Inference runs directly in the browser via **ONNX Runtime Web** (`onnxruntime-web`), so no Python backend server is required and uploaded chest radiographs stay on the user's device.

> **Research Notice:** Pulmo-Lens is an academic machine learning project and is not cleared or validated for clinical diagnosis or medical decision-making.

---

## Screenshots

### Segmentation Workspace (Light Mode)
Upload or drag-and-drop a chest X-ray, adjust confidence and NMS IoU thresholds, toggle mask/box/label overlays, and inspect per-region confidence and area coverage.

![Pulmo-Lens Segmentation Workspace - Light Mode](docs/screenshots/01-workspace-light.png)

### Segmentation Workspace (Dark Mode)
Dark theme option for inspecting grayscale chest radiographs with lower screen glare.

![Pulmo-Lens Segmentation Workspace - Dark Mode](docs/screenshots/04-workspace-dark.png)

### ONNX Model Configuration
Check ONNX Runtime Web status, load a `.onnx` file directly from your device, or auto-load a bundled model from `public/models/best.onnx`.

![Pulmo-Lens ONNX Model Dialog](docs/screenshots/02-weights-dialog.png)

### Training & Validation Metrics
Review validation performance, training/validation curves, and the confusion matrix generated from `notebook/pulmo_lens.ipynb`.

![Pulmo-Lens Training and Validation Metrics](docs/screenshots/03-training-metrics.png)

---

## Project Structure

```text
pulmo-lens/
├── app/                      # Next.js App Router layout, theme tokens, main page
├── components/
│   ├── ui/                   # shadcn/ui components
│   ├── pulmo-lens-app.tsx    # Main workstation interface
│   ├── radiograph-canvas.tsx # Interactive SVG overlay and PNG exporter
│   ├── weights-dialog.tsx    # Browser ONNX model loader dialog
│   └── metrics-view.tsx      # Validation tables and notebook plots
├── lib/
│   ├── yolo-onnx.ts          # Client-side YOLOv8n-seg ONNX Runtime Web pipeline
│   ├── types.ts              # Shared TypeScript interfaces
│   └── utils.ts              # Classname utility
├── scripts/
│   └── copy-ort-wasm.mjs     # Copies ONNX Runtime WASM files into public/ort on install
├── notebook/
│   └── pulmo_lens.ipynb      # Google Colab training & evaluation notebook
├── public/
│   ├── models/               # Place exported best.onnx here for automatic loading
│   └── metrics/              # Training curves & confusion matrix from notebook
├── docs/screenshots/         # Web interface screenshots
├── .gitignore
└── LICENSE                   # MIT License
```

---

## Model Summary

Trained in Google Colab (`notebook/pulmo_lens.ipynb`) on an NVIDIA Tesla T4 GPU for 25 epochs (`imgsz=640`, `batch=16`, `yolov8n-seg.pt` base checkpoint, `hpuos/pneumonia-segmentation` v1: 4,198 train / 1,202 validation / 601 test images).

| Evaluation Head | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: |
| Bounding Box (Val, 1,202 images / 1,911 instances) | 0.529 | 0.590 | 0.546 | 0.213 |
| Segmentation Mask (Val, 1,202 images / 1,911 instances) | 0.532 | 0.593 | 0.554 | 0.216 |

---

## Exporting `best.onnx` from the Notebook

After training in [`notebook/pulmo_lens.ipynb`](notebook/pulmo_lens.ipynb) and obtaining `best.pt`, export the model to FP32 ONNX format:

```python
from ultralytics import YOLO

model = YOLO("best.pt")
model.export(format="onnx", imgsz=640, simplify=True)
```

Place the resulting `best.onnx` inside `public/models/best.onnx` to bundle it with the app (recommended for Vercel deployment), or load it manually from the browser UI.

---

## Running Locally & Deploying

### Local Development

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). The `postinstall` script automatically copies the required ONNX Runtime WebAssembly files into `public/ort/`.

### Deploying to Vercel

1. Place your exported `best.onnx` at `public/models/best.onnx` and commit it to the repository.
2. Import the repository in Vercel with Next.js framework preset (no Python runtime or environment variables required).

---

## How to Use the Web App

1. **Load the ONNX Model**
   If `public/models/best.onnx` is present, it loads automatically on startup and the header badge switches to **ONNX Ready · WASM**. Otherwise, click **ONNX Model → Load .onnx File** to pick `best.onnx` from your computer.

2. **Upload a Chest Radiograph**
   Drag and drop a frontal chest X-ray (PNG, JPEG, or WebP) onto the viewer panel or click **Select Radiograph**.

3. **Run Segmentation**
   Adjust **Confidence Threshold** (default `0.25`) and **NMS IoU Threshold** (default `0.45`), then click **Run Segmentation**.

4. **Inspect Overlays & Findings**
   - Toggle **Masks**, **Boxes**, **Labels**, and **Opacity** from the viewer footer.
   - Click any region in the **Segmentation Findings** table or directly on the radiograph to isolate and highlight it.
   - Use the eye icon to compare against the original unannotated radiograph.

5. **Export Results**
   Download an **annotated PNG** (`*_segmented.png`) or a **JSON report** (`*_segmentation.json`) from the viewer header.

6. **Review Training & Validation Metrics**
   Switch to the **Training & Validation** tab to view validation metrics, loss/mAP curves, and the confusion matrix.

---

## License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.
