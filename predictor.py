# Copyright 2026 [Mileshkin Maksim]
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import sys
import site
import gc
import cv2
import numpy as np

os.environ["ORT_CPP_LOG_LEVEL"] = "3"

# DLL Registration
search_dirs = []

if hasattr(sys, '_MEIPASS'):
    search_dirs.append(sys._MEIPASS)
    nvidia_in_meipass = os.path.join(sys._MEIPASS, "nvidia")
    if os.path.exists(nvidia_in_meipass):
        search_dirs.append(nvidia_in_meipass)
else:
    for site_pkg in site.getsitepackages():
        nvidia_dir = os.path.join(site_pkg, "nvidia")
        if os.path.exists(nvidia_dir):
            search_dirs.append(nvidia_dir)

for s_dir in search_dirs:
    for root, _, files in os.walk(s_dir):
        if any(f.lower().endswith(".dll") for f in files):
            abs_path = os.path.abspath(root)
            os.environ["PATH"] = abs_path + os.path.pathsep + os.environ["PATH"]
            try:
                os.add_dll_directory(abs_path)
            except Exception:
                pass

import onnxruntime as ort


class Predictor:
    def __init__(self, model_path: str, use_gpu: bool = True):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Файл модели не найден по пути: {model_path}")

        available = ort.get_available_providers()
        providers = []
        if use_gpu and 'CUDAExecutionProvider' in available:
            providers.append('CUDAExecutionProvider')
        providers.append('CPUExecutionProvider')

        session_options = ort.SessionOptions()
        session_options.log_severity_level = 3

        self.session = ort.InferenceSession(
            model_path, 
            sess_options=session_options, 
            providers=providers
        )

        print("[INFO] Фактически используемые провайдеры:", self.session.get_providers())
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _run_onnx(self, img_rgb: np.ndarray) -> np.ndarray:
        # Sole tensor inference (HWC-RGB float32 -> NCHW -> HWC-RGB)
        x = np.transpose(img_rgb, (2, 0, 1))[None, ...].astype(np.float32)
        out = self.session.run([self.output_name], {self.input_name: x})[0]
        out = np.squeeze(out, axis=0)
        return np.transpose(out, (1, 2, 0))

    def predict(self, img: np.ndarray, scale: int = 4, tile: int = 400,
                tile_overlap: int = 32, window_size: int = 8, callback=None) -> np.ndarray:
        # Tiling prrediction func from original SwinIR
        if img is None or img.size == 0:
            raise ValueError("Передано пустое или некорректное изображение")

        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        h_old, w_old, c = img.shape

        # Preprocessing
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        h_pad = (window_size - h_old % window_size) % window_size
        w_pad = (window_size - w_old % window_size) % window_size
        if h_pad > 0 or w_pad > 0:
            img_rgb = cv2.copyMakeBorder(img_rgb, 0, h_pad, 0, w_pad, cv2.BORDER_REFLECT)

        h, w, _ = img_rgb.shape


        # Inference
        if tile is None or tile >= min(h, w):
            if callback: 
                callback(1, 1)
            output = self._run_onnx(img_rgb=img_rgb)
        else:
            assert tile % window_size == 0,  f"Размер тайла ({tile}) должен быть кратен window_size ({window_size})"
            stride = tile - tile_overlap

            h_idx_list = list(range(0, h - tile, stride)) + [h - tile]
            w_idx_list = list(range(0, w - tile, stride)) + [w - tile]

            total_tiles = len(h_idx_list) * len(w_idx_list)
            processed_tiles = 0

            E = np.zeros((h * scale, w * scale, c), dtype=np.float32)
            W = np.zeros((h * scale, w * scale, c), dtype=np.float32)

            for h_idx in h_idx_list:
                for w_idx in w_idx_list:
                    if callback and not callback(processed_tiles, total_tiles):
                        del E, W, img_rgb
                        gc.collect()
                        return None

                    tile_in = img_rgb[h_idx:h_idx + tile, w_idx:w_idx + tile, :]
                    tile_out = self._run_onnx(tile_in)

                    h_start_s, h_end_s = h_idx * scale, (h_idx + tile) * scale
                    w_start_s, w_end_s = w_idx * scale, (w_idx + tile) * scale

                    E[h_start_s:h_end_s, w_start_s:w_end_s, :] += tile_out
                    W[h_start_s:h_end_s, w_start_s:w_end_s, :] += 1.0

                    processed_tiles += 1

            if callback:
                callback(total_tiles, total_tiles)

            output = E / W
            del E, W

        output = output[:h_old * scale, :w_old * scale, :]
        output = np.clip(output * 255.0, 0, 255).round().astype(np.uint8)
        result_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
        
        del img_rgb, output
        gc.collect()

        return result_bgr