# Copyright 2026 [Ваше Имя / Название Компании]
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
import queue
import threading
import gc
import numpy as np

from tkinter import filedialog
import customtkinter as CTk
from PIL import Image
import cv2

from predictor import Predictor

def get_resource_path(relative_path: str) -> str:
    # Safe resource gathering
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), relative_path)

CTk.set_default_color_theme("dark-blue")

class GeoIRApp(CTk.CTk):
    def __init__(self):
        super().__init__()

        # App Title and main window sizes
        self.title("GeoIR Image Upscaler & Restorer")
        self.geometry("950x700")
        self.minsize(800, 600)

        # State variables
        self.image_paths = []
        self.current_img_idx = 0
        self.save_dir = os.path.join(os.path.expanduser("~"),
                                     "Pictures", "GeoIR_Results")
        self.is_processing = False
        self.stop_requested = False

        # Queue for secure and stabe communication between Thread and GUI
        self.ui_queue = queue.Queue()

        # GUI setup
        self._setup_ui()

        # Cycle that checks messages from background thread
        self.after(100, self._process_queue)


    # Gui setup function
    def _setup_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        #-------------------------------------
        # Sidebar for options and image upload
        #-------------------------------------
        self.sidebar = CTk.CTkFrame(master=self, width=200)
        self.sidebar.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        # Data loading and data saving
        self.loading_label = CTk.CTkLabel(master=self.sidebar, text="Загрузка файлов для обработки", 
                                          font=CTk.CTkFont(size=14, weight="bold"))
        self.loading_label.pack(anchor="w", padx=10, pady=5)

        self.btn_load_files = CTk.CTkButton(master=self.sidebar, text="Выбрать файлы", 
                                            command=self._load_files)
        self.btn_load_files.pack(fill="x", padx=10, pady=5)

        self.btn_load_folder = CTk.CTkButton(master=self.sidebar, text="Выбрать папку с файлами",
                                             command=self._load_folder, fg_color="transparent",
                                             text_color="gray", border_width=1)
        self.btn_load_folder.pack(fill="x", padx=10, pady=5)

        self.input_info_label = CTk.CTkLabel(master=self.sidebar, text="Выбрано файлов для обработки: 0",
                                             text_color="gray", font=CTk.CTkFont(size=12, weight="bold"), 
                                             wraplength=240)
        self.input_info_label.pack(anchor="w", fill="x", padx=10, pady=(0,10))

        self.btn_clear_choice =CTk.CTkButton(master=self.sidebar, text="Отменить выбор файлов",
                                             command=self._cancel_load, fg_color="#9ACEEB", 
                                             hover_color="#256D7B",  text_color="gray")
        self.btn_clear_choice.pack(fill="x", padx=10, pady=5)


        self.saving_label = CTk.CTkLabel(master=self.sidebar, text="Выбор папки для сохранения результатов",
                                         justify="center", font=CTk.CTkFont(size=14, weight="bold"),
                                         wraplength=240)
        self.saving_label.pack(anchor="center", padx=10, pady=(40, 5))

        self.btn_save_dir = CTk.CTkButton(master=self.sidebar, text="Выбрать папку для результатов", 
                                          command=self._select_save_dir)
        self.btn_save_dir.pack(fill="x", padx=10, pady=5)

        self.output_info_label = CTk.CTkLabel(master=self.sidebar, text="".join(["Выбранный путь:\n", self.save_dir]),
                                             text_color="gray", font=CTk.CTkFont(size=12, weight="bold"), 
                                             wraplength=240)
        self.output_info_label.pack(anchor="w", fill="x", padx=10, pady=(0,10))


        # Model options panel
        self.options_info_label = CTk.CTkLabel(master=self.sidebar, text="Настройки модели",
                                               font=CTk.CTkFont(size=14, weight="bold"))
        self.options_info_label.pack(anchor="center", padx=10, pady=(40, 5))

        self.scale_label = CTk.CTkLabel(master=self.sidebar, text="Масштаб увеличения (Scale):")
        self.scale_label.pack(anchor="w", padx=10)

        self.scale_option_menu = CTk.CTkOptionMenu(master=self.sidebar, values=["x4", "x2 (Placeholder)"])
        self.scale_option_menu.pack(fill="x", padx=10, pady=(0, 10))
        self.scale_option_menu.set("x4") # Default value


        self.model_label = CTk.CTkLabel(master=self.sidebar, text="Модель для генерации:")
        self.model_label.pack(anchor="w", padx=10)

        self.model_option_menu = CTk.CTkOptionMenu(master=self.sidebar, 
                                                   values=[
                                                    "SwinIR_real_sr_64_GAN.onnx",
                                                    "SwinIR_real_sr_64.onnx"])
        self.model_option_menu.pack(fill="x", padx=10, pady=(0, 15))
        self.model_option_menu.set("SwinIR_real_sr_64.onnx") # Default value


        # App appearance menu
        self.appearance_info_label = CTk.CTkLabel(master=self.sidebar, text="Настройка цветовой темы",
                                                 font=CTk.CTkFont(size=14, weight="bold"))
        self.appearance_info_label.pack(anchor="center", padx=10, pady=(40, 5))

        self.appearance_mode_option_menu = CTk.CTkOptionMenu(master=self.sidebar,
                                                 values=["System", "Light", "Dark"],
                                                 command=self._change_appearance_mode_option_event)
        self.appearance_mode_option_menu.pack(anchor="sw", fill="x", padx=10, pady=5)


        #--------------------------------------------------------
        # Main panel for preview progress and generation controls
        #--------------------------------------------------------
        self.main_content = CTk.CTkFrame(master=self)
        self.main_content.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self.main_content.grid_rowconfigure(0, weight=1)
        self.main_content.grid_columnconfigure(0, weight=1)


        # Image preview space
        self.preview_image_frame = CTk.CTkFrame(master=self.main_content, fg_color="black")
        self.preview_image_frame.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=10, pady=10)

        self.preview_image_label = CTk.CTkLabel(master=self.preview_image_frame, text="Изображение не выбрано")
        self.preview_image_label.pack(expand=True, fill="both")


        # Image navigation panel
        self.image_navigation_frame = CTk.CTkFrame(master=self.main_content, fg_color="transparent")
        self.image_navigation_frame.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 10))

        self.btn_prev = CTk.CTkButton(master=self.image_navigation_frame, text="◄ Назад", width=80,
                                     command=self._prev_image, state="disabled")
        self.btn_prev.pack(side="left", padx=5)

        self.counter_label = CTk.CTkLabel(master=self.image_navigation_frame, text="0 / 0",
                                         font=CTk.CTkFont(size=14, weight="bold"))
        self.counter_label.pack(side="left", expand=True)

        self.btn_next = CTk.CTkButton(master=self.image_navigation_frame, text="Вперед ►", width=80,
                                     command=self._next_image, state="disabled")
        self.btn_next.pack(side="right", padx=5)


        # Model generation progress bar
        self.progress_frame = CTk.CTkFrame(master=self.main_content)
        self.progress_frame.grid(row=2, column=0, columnspan=2, sticky="ew", padx=10, pady=10)

        # Current processed image progress
        self.progress_single_label = CTk.CTkLabel(master=self.progress_frame, text="Прогресс текущего файла: 0%",
                                                 anchor="w")
        self.progress_single_label.pack(fill="x", padx=10, pady=(5, 0))

        self.progress_single_bar = CTk.CTkProgressBar(master=self.progress_frame)
        self.progress_single_bar.set(0)
        self.progress_single_bar.pack(fill="x", padx=10, pady=(0, 10))

        # Whole batch process progress
        self.progress_batch_label = CTk.CTkLabel(master=self.progress_frame, text="Общий прогресс пакета: 0 / 0",
                                                 anchor="w")
        self.progress_batch_label.pack(fill="x", padx=10, pady=(5, 0))

        self.progress_batch_bar = CTk.CTkProgressBar(master=self.progress_frame)
        self.progress_batch_bar.set(0)
        self.progress_batch_bar.pack(fill="x", padx=10, pady=(0, 10))


        # Start generation and stop generation buttons
        self.control_frame = CTk.CTkFrame(master=self.main_content)
        self.control_frame.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=10, pady=10)

        self.btn_start = CTk.CTkButton(master=self.control_frame, text="Запустить обработку", fg_color="#9ACEEB",
                                        hover_color="#256D7B", state="disabled", command=self._start_processing, 
                                        text_color="gray", font=CTk.CTkFont(size=14, weight="bold"))
        self.btn_start.pack(fill="x", padx=10, pady=(10, 5))

        self.btn_stop = CTk.CTkButton(master=self.control_frame, text="Остановить обработку", fg_color="#62639B",
                                        hover_color="#531A50", state="disabled", command=self._stop_processing,
                                        font=CTk.CTkFont(size=14, weight="bold"))
        self.btn_stop.pack(fill="x", padx=10, pady=(10,20))


    def _load_files(self):
        paths = filedialog.askopenfilenames(filetypes=[("Изображения", "*.png *.jpg *.jpeg")])
        if paths:
            self.image_paths = sorted(paths)
            self.current_img_idx = 0
            self._update_file_info()

    def _load_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            valid_exts = (".png", ".jpg", ".jpeg")
            paths = [os.path.join(folder, f) for f in os.listdir(folder)
                     if f.lower().endswith(valid_exts)]
            if paths:
                self.image_paths = sorted(paths)
                self.current_img_idx = 0
                self._update_file_info()

    def _cancel_load(self):
        self.image_paths = []
        self.current_img_idx = 0
        self._update_file_info()

    def _update_file_info(self):
        total = len(self.image_paths)
        self.input_info_label.configure(text=f"Выбрано файлов для обработки: {total}")
        self.btn_start.configure(state="disabled")
        if total > 0:
            self._show_preview()
            self._update_nav_buttons()
            self.btn_start.configure(state="normal")
        else:
            self.preview_image_label.configure(image=None, text="Изображение не выбрано")
            self.counter_label.configure(text="0 / 0")
            self._update_nav_buttons()

    def _select_save_dir(self):
        dir_path = filedialog.askdirectory()
        if dir_path:
            self.save_dir = dir_path
            self.output_info_label.configure(text=f"Выбранный путь:\n {self.save_dir}")

    def _show_preview(self):
        if not self.image_paths:
            self.preview_image_label.configure(image=None, text="Изображение на выбрано")
            return

        img_path = self.image_paths[self.current_img_idx]
        try:
            pil_img = Image.open(img_path)
            max_w, max_h = 600, 400
            pil_img.thumbnail((max_w, max_h))
            curr_img = CTk.CTkImage(light_image=pil_img, dark_image=pil_img, size=pil_img.size)
            self.preview_image_label.configure(image=curr_img, text="")
        except Exception as e:
            self.preview_image_label.configure(image=None, text=f"Ошибка чтения файла:\n{os.path.basename(img_path)}")
            print(f"[ERROR] Не удалось предпросмотреть {img_path}: {e}")

        self.counter_label.configure(text=f"{self.current_img_idx + 1} / {len(self.image_paths)}")

    def _prev_image(self):
        if self.current_img_idx > 0:
            self.current_img_idx -= 1
            self._show_preview()
            self._update_nav_buttons()

    def _next_image(self):
        if self.current_img_idx < len(self.image_paths) - 1:
            self.current_img_idx += 1
            self._show_preview()
            self._update_nav_buttons()

    def _update_nav_buttons(self):
        total = len(self.image_paths)
        self.btn_prev.configure(state="normal" if self.current_img_idx > 0 else "disabled")
        self.btn_next.configure(state="normal" if self.current_img_idx < total - 1 else "disabled")

    def _toggle_controls(self, enable: bool):
        state = "normal" if enable else "disabled"
        self.btn_start.configure(state=state)
        self.btn_stop.configure(state="disabled" if enable else "normal")
        self.btn_load_files.configure(state=state)
        self.btn_load_folder.configure(state=state)
        self.btn_clear_choice.configure(state=state)
        self.btn_save_dir.configure(state=state)
        self.scale_option_menu.configure(state=state)
        self.model_option_menu.configure(state=state)

    def _start_processing(self):
        if not self.image_paths:
            return

        os.makedirs(self.save_dir, exist_ok=True)
        self.is_processing = True
        self.stop_requested = False
        self._toggle_controls(enable=False)

        self.worker_thread = threading.Thread(
            target=self._backend_worker, daemon=True
        )
        self.worker_thread.start()

    def _stop_processing(self):
        if self.is_processing:
            self.stop_requested = True
            self.progress_single_label.configure(text="Остановка... Ожидание завершения текущего тайла.")

    def _change_appearance_mode_option_event(self, new_appearance_mode):
        CTk.set_appearance_mode(new_appearance_mode)

    def _progress_callback(self, current_tile, total_tiles):
        if self.stop_requested:
            return False
        progress = current_tile / total_tiles if total_tiles > 0 else 0
        self.ui_queue.put(("UPDATE_SINGLE", progress,
                        f"Патч {current_tile}/{total_tiles} ({int(progress * 100)}%)"))
        return True

    def _backend_worker(self):
        total_files = len(self.image_paths)
        if total_files == 0:
            self.ui_queue.put(("FINISHED", None, None))
            return

        raw_scale = self.scale_option_menu.get()
        scale = 4 if "x2" in raw_scale else 4 # Change 2 to 4 when x2 SR is ready

        model_filename = self.model_option_menu.get()
        model_path = get_resource_path(model_filename)

        if not os.path.exists(model_path):
            err_msg = f"Файл модели не найден: {model_path}"
            print(f"[ERROR] {err_msg}")
            self.ui_queue.put(("ERROR", 0, err_msg))
            return

        os.makedirs(self.save_dir, exist_ok=True)

        try:
            predictor = Predictor(model_path=model_path, use_gpu=True)
        except Exception as e:
            err_msg = f"Ошибка инициализации модели: {e}"
            print(f"[ERROR] {err_msg}")
            self.ui_queue.put(("ERROR", 0, err_msg))
            return
        

        for b_idx, img_path in enumerate(self.image_paths):
            if self.stop_requested:
                break

            filename = os.path.basename(img_path)
            print(f"[INFO] Обработка ({b_idx+1}/{total_files}): {filename}")
            self.ui_queue.put(("UPDATE_BATCH", b_idx / total_files,
                               f"Обработка: {filename} ({b_idx+1}/{total_files})"))

            img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"[WARNING] Не удалось прочитать изображение: {img_path}")
                continue

            try:
                output_img = predictor.predict(
                    img=img,
                    scale=scale,
                    tile=400,
                    tile_overlap=32,
                    window_size=8,
                    callback=self._progress_callback
                )
            except Exception as e:
                print(f"[ERROR] Ошибка при обработке {filename}: {e}")
                output_img = None

            if output_img is not None and not self.stop_requested:
                save_path = os.path.join(self.save_dir, filename)
                ext = os.path.splitext(save_path)[1]
                is_success, buffer = cv2.imencode(ext, output_img)
                if is_success:
                    with open(save_path, "wb") as f:
                        f.write(buffer)
                    print(f"[SUCCESS] Сохранено: {save_path}")
                else:
                    print(f"[ERROR] Не удалось записать файл: {save_path}")

            del img, output_img
            gc.collect()
            
        self.ui_queue.put(("FINISHED", None, None))

    def _process_queue(self):
        try:
            while True:
                msg, val, text = self.ui_queue.get_nowait()

                if msg == "UPDATE_SINGLE":
                    self.progress_single_bar.set(val)
                    self.progress_single_label.configure(text=f"Прогресс текущего файла: {text}")
                elif msg == "UPDATE_BATCH":
                    self.progress_batch_bar.set(val)
                    self.progress_batch_label.configure(text=f"Общий прогресс: {text}")
                elif msg == "ERROR":
                    self.progress_single_bar.set(0)
                    self.progress_single_label.configure(text=f"Ошибка: {text}")
                    self._toggle_controls(enable=True)
                    self.is_processing = False
                elif msg == "FINISHED":
                    self._toggle_controls(enable=True)
                    self.is_processing = False

                    if self.stop_requested:
                        self.progress_single_label.configure(text="Обработка прервана")
                    else:
                        self.progress_single_bar.set(1.0)
                        self.progress_batch_bar.set(1.0)
                        self.progress_single_label.configure(text="Готово! Все файлы обработаны.")
                        self.progress_batch_label.configure(text="Общий прогресс: 100%")

        except queue.Empty:
            pass
        finally:
            self.after(100, self._process_queue)



if __name__ == "__main__":
    app = GeoIRApp()
    app.mainloop()
