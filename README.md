# GeoIR — Image Upscaler & Restorer

**GeoIR** — Image Restoration desktop application based on finetuned for geological images **SwinIR real_sr** model.

---

## 💡 Main functions

* **SwinIR + ONNX Runtime**: Inference of SwinIR neural network models with support for hardware acceleration **NVIDIA CUDA** and CPU backup.
* **Tiling**: Splitting large images into overlapping patches (400x400 tiles), followed by smoothing seams using weighted average blending.
* **Batch processing**: Uploading both individual files ('.png', `.jpg`, `.jpeg`) and entire folders with images.
* **Interactive UI**: image preview, progress bars for the current file and the entire package.

---

## 🛠 Tech stack

* **GUI**: Python 3.x, `customtkinter`, `Pillow`
* **Inference Engine**: `onnxruntime-gpu` / `onnxruntime`
* **Image Processing**: `opencv-python` (OpenCV), `numpy`
* **Packaging**: PyInstaller, Git LFS

---