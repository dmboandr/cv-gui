"""
lab6_gui.py

GUI интерфейс для программы детекции объектов на видео
"""

import cv2
import tkinter as tk  # tkinter
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk   # pillow
import os  # модуль для манипуляции директориями
import threading  # модуль для манипуляций над потоками
from ultralytics import solutions
import queue
# ЭТО МОЙ КОММЕНТАРИЙ

class VideoProcessorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Video Object Detection")
        self.root.geometry("1200x700")

        # Переменные для хранения параметров
        self.video_dir = "source"
        self.selected_video = tk.StringVar()
        self.model_var = tk.StringVar(value="yolo11n.pt")
        self.conf_var = tk.DoubleVar(value=0.1)
        self.classes_var = tk.StringVar()
        self.region_type_var = tk.StringVar(value="rectangle")
        self.processing = False

        # Очередь для обмена данными между потоками
        self.queue = queue.Queue()

        self.create_widgets()
        self.load_video_list()

        # Проверка очереди каждые 100 мс
        self.root.after(100, self.process_queue)

    def create_widgets(self):
        # Стиль
        style = ttk.Style()
        style.configure("Title.TLabel", font=("Arial", 14, "bold"))
        style.configure("Subtitle.TLabel", font=("Arial", 11, "bold"))

        # Основной контейнер
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Настройка расширения
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)

        # Левый фрейм - выбор видео и параметры
        left_frame = ttk.LabelFrame(main_frame, text="Параметры", padding="10")
        left_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))

        # 1. Выбор видео
        ttk.Label(left_frame, text="Выбор видео:", style="Subtitle.TLabel").grid(
            row=0, column=0, columnspan=2, pady=(0, 10), sticky=tk.W
        )

        # Кнопка выбора папки
        ttk.Button(
            left_frame,
            text="Выбрать папку с видео",
            command=self.select_video_dir
        ).grid(row=1, column=0, columnspan=2, pady=(0, 10), sticky=tk.EW)

        # Список видео
        self.video_listbox = tk.Listbox(left_frame, height=8, selectmode=tk.SINGLE)
        self.video_listbox.grid(row=2, column=0, columnspan=2, pady=(0, 10), sticky=tk.EW)
        self.video_listbox.bind('<<ListboxSelect>>', self.on_video_select)

        # Скроллбар для списка
        scrollbar = ttk.Scrollbar(left_frame, orient=tk.VERTICAL)
        scrollbar.grid(row=2, column=2, pady=(0, 10), sticky=(tk.N, tk.S))
        self.video_listbox.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.video_listbox.yview)

        # 2. Настройки модели
        ttk.Label(left_frame, text="Настройки модели:", style="Subtitle.TLabel").grid(
            row=3, column=0, columnspan=2, pady=(10, 5), sticky=tk.W
        )

        # Модель
        ttk.Label(left_frame, text="Модель:").grid(row=4, column=0, sticky=tk.W, pady=2)
        model_combo = ttk.Combobox(
            left_frame,
            textvariable=self.model_var,
            values=["yolo11n.pt", "yolo11n-obb.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt"],
            state="readonly",
            width=25
        )
        model_combo.grid(row=4, column=1, sticky=tk.W, pady=2, padx=(5, 0))

        # Коэффициент соответствия (confidence)
        ttk.Label(left_frame, text="Confidence:").grid(row=5, column=0, sticky=tk.W, pady=2)
        conf_scale = ttk.Scale(
            left_frame,
            from_=0.0,
            to=1.0,
            variable=self.conf_var,
            orient=tk.HORIZONTAL
        )
        conf_scale.grid(row=5, column=1, sticky=tk.EW, pady=2, padx=(5, 0))

        # Значение confidence
        conf_value_label = ttk.Label(left_frame, textvariable=self.conf_var)
        conf_value_label.grid(row=5, column=2, sticky=tk.W, pady=2, padx=(5, 0))

        # Классы объектов
        ttk.Label(left_frame, text="Классы (ID через запятую):").grid(
            row=6, column=0, sticky=tk.W, pady=2
        )
        ttk.Entry(left_frame, textvariable=self.classes_var, width=28).grid(
            row=6, column=1, columnspan=2, sticky=tk.W, pady=2, padx=(5, 0)
        )
        ttk.Label(
            left_frame,
            text="0:person, 2:car, 5:bus, 7:truck\nОставьте пустым для всех классов",
            font=("Arial", 8)
        ).grid(row=7, column=0, columnspan=3, sticky=tk.W, pady=(0, 10))

        # 3. Тип региона
        ttk.Label(left_frame, text="Тип региона:", style="Subtitle.TLabel").grid(
            row=8, column=0, columnspan=2, pady=(10, 5), sticky=tk.W
        )

        region_frame = ttk.Frame(left_frame)
        region_frame.grid(row=9, column=0, columnspan=3, sticky=tk.W, pady=(0, 20))

        ttk.Radiobutton(
            region_frame,
            text="Линия",
            variable=self.region_type_var,
            value="line"
        ).pack(anchor=tk.W)
        ttk.Radiobutton(
            region_frame,
            text="Прямоугольник",
            variable=self.region_type_var,
            value="rectangle"
        ).pack(anchor=tk.W)
        ttk.Radiobutton(
            region_frame,
            text="Полигон",
            variable=self.region_type_var,
            value="polygon"
        ).pack(anchor=tk.W)

        # 4. Кнопки управления
        button_frame = ttk.Frame(left_frame)
        button_frame.grid(row=10, column=0, columnspan=3, sticky=tk.EW, pady=(10, 0))

        self.process_button = ttk.Button(
            button_frame,
            text="Начать обработку",
            command=self.start_processing,
            state=tk.DISABLED
        )
        self.process_button.pack(side=tk.LEFT, padx=(0, 5))

        self.cancel_button = ttk.Button(
            button_frame,
            text="Отмена",
            command=self.cancel_processing,
            state=tk.DISABLED
        )
        self.cancel_button.pack(side=tk.LEFT)

        # Прогресс бар
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(
            left_frame,
            variable=self.progress_var,
            maximum=100
        )
        self.progress_bar.grid(row=11, column=0, columnspan=3, sticky=tk.EW, pady=(20, 0))

        self.status_label = ttk.Label(left_frame, text="Готов к работе")
        self.status_label.grid(row=12, column=0, columnspan=3, pady=(5, 0))

        # Правый фрейм - предпросмотр видео
        right_frame = ttk.LabelFrame(main_frame, text="Предпросмотр видео", padding="10")
        right_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        right_frame.columnconfigure(0, weight=1)
        right_frame.rowconfigure(0, weight=1)

        # Изображение предпросмотра
        self.preview_label = ttk.Label(right_frame, relief=tk.SUNKEN)
        self.preview_label.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Информация о видео
        self.video_info_label = ttk.Label(right_frame, text="Выберите видео для предпросмотра")
        self.video_info_label.grid(row=1, column=0, pady=(10, 0), sticky=tk.W)

    def select_video_dir(self):
        """Выбор папки с видеофайлами"""
        directory = filedialog.askdirectory(initialdir=self.video_dir)
        if directory:
            self.video_dir = directory
            self.load_video_list()

    def load_video_list(self):
        """Загрузка списка видеофайлов из папки"""
        self.video_listbox.delete(0, tk.END)

        if not os.path.exists(self.video_dir):
            messagebox.showwarning("Внимание", f"Папка '{self.video_dir}' не существует!")
            return

        # Поддерживаемые форматы видео
        video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv')

        try:
            video_files = []
            for file in os.listdir(self.video_dir):
                if file.lower().endswith(video_extensions):
                    video_files.append(file)

            if not video_files:
                messagebox.showinfo("Информация", "В папке нет видеофайлов")
                return

            for video in sorted(video_files):
                self.video_listbox.insert(tk.END, video)

        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить список видео: {str(e)}")

    def on_video_select(self, event):
        """Обработка выбора видео из списка"""
        selection = self.video_listbox.curselection()
        if not selection:
            return

        video_file = self.video_listbox.get(selection[0])
        video_path = os.path.join(self.video_dir, video_file)
        self.selected_video.set(video_path)

        # Включаем кнопку обработки
        self.process_button.config(state=tk.NORMAL)

        # Захватываем первый кадр для предпросмотра
        self.show_video_preview(video_path)

    def show_video_preview(self, video_path):
        """Отображение первого кадра видео"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                self.preview_label.config(image='')
                self.video_info_label.config(text="Не удалось открыть видео")
                return

            ret, frame = cap.read()
            if ret:
                # Получаем информацию о видео
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = int(cap.get(cv2.CAP_PROP_FPS))
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                duration = frame_count / fps if fps > 0 else 0

                # Преобразуем кадр для tkinter
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)

                # Масштабируем изображение под размер окна
                max_size = (600, 400)
                pil_image.thumbnail(max_size, Image.Resampling.LANCZOS)

                tk_image = ImageTk.PhotoImage(pil_image)
                self.preview_label.config(image=tk_image)
                self.preview_label.image = tk_image  # Сохраняем ссылку

                # Отображаем информацию о видео
                info_text = (f"Файл: {os.path.basename(video_path)}\n"
                             f"Размер: {width}x{height}\n"
                             f"FPS: {fps}\n"
                             f"Кадров: {frame_count}\n"
                             f"Длительность: {duration:.1f} сек")
                self.video_info_label.config(text=info_text)
            else:
                self.video_info_label.config(text="Не удалось прочитать первый кадр")

            cap.release()

        except Exception as e:
            self.video_info_label.config(text=f"Ошибка при загрузке видео: {str(e)}")

    def start_processing(self):
        """Запуск обработки видео в отдельном потоке"""
        if not self.selected_video.get():
            messagebox.showwarning("Внимание", "Сначала выберите видео!")
            return

        # Блокируем элементы интерфейса
        self.processing = True
        self.process_button.config(state=tk.DISABLED)
        self.cancel_button.config(state=tk.NORMAL)
        self.progress_var.set(0)
        self.status_label.config(text="Обработка начата...")

        # Запускаем обработку в отдельном потоке
        thread = threading.Thread(target=self.process_video, daemon=True)
        thread.start()

    def process_video(self):
        """Основная функция обработки видео"""
        try:
            video_path = self.selected_video.get()

            # Открываем видео для получения параметров
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                self.queue.put(("error", "Не удалось открыть видео файл"))
                return

            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            cap.release()

            # Определяем точки региона в зависимости от выбора
            region_type = self.region_type_var.get()
            if region_type == "line":
                region_points = [(20, 400), (1080, 400)]
            elif region_type == "rectangle":
                region_points = [(0, h), (w, h), (w, 0), (0, 0)]
            else:  # polygon
                region_points = [(20, 400), (1080, 400), (1080, 360), (20, 360), (20, 400)]

            # Парсим классы
            classes_str = self.classes_var.get().strip()
            if classes_str:
                try:
                    classes_list = [int(c.strip()) for c in classes_str.split(',')]
                except ValueError:
                    self.queue.put(("error", "Некорректный формат классов. Используйте числа через запятую"))
                    return
            else:
                classes_list = None

            # Создаем имя выходного файла
            base_name = os.path.splitext(os.path.basename(video_path))[0]
            output_path = f"{base_name}_processed.avi"

            # Запускаем обработку
            self.queue.put(("status", f"Обработка {os.path.basename(video_path)}..."))

            # Открываем видео снова для обработки
            cap = cv2.VideoCapture(video_path)
            video_writer = cv2.VideoWriter(
                output_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (w, h)
            )

            # Инициализируем счетчик объектов
            counter = solutions.ObjectCounter(
                show=False,
                region=region_points,
                model=self.model_var.get(),
                classes=classes_list,
                tracker="botsort.yaml",
                conf=float(self.conf_var.get())
            )

            # Обрабатываем кадры
            frame_count = 0
            while cap.isOpened() and self.processing:
                success, im0 = cap.read()
                if not success:
                    break

                results = counter(im0)
                video_writer.write(results.plot_im)

                frame_count += 1
                progress = (frame_count / total_frames) * 100
                self.queue.put(("progress", progress))

            cap.release()
            video_writer.release()

            if self.processing:
                self.queue.put(("success", f"Обработка завершена! Результат сохранен в {output_path}"))
            else:
                self.queue.put(("status", "Обработка отменена"))

        except Exception as e:
            self.queue.put(("error", f"Ошибка при обработке: {str(e)}"))

    def cancel_processing(self):
        """Отмена обработки"""
        self.processing = False
        self.cancel_button.config(state=tk.DISABLED)
        self.status_label.config(text="Отмена обработки...")

    def process_queue(self):
        """Обработка сообщений из очереди (для обновления GUI из другого потока)"""
        try:
            while True:
                msg_type, data = self.queue.get_nowait()

                if msg_type == "progress":
                    self.progress_var.set(data)
                    self.status_label.config(text=f"Обработка: {data:.1f}%")
                elif msg_type == "status":
                    self.status_label.config(text=data)
                elif msg_type == "success":
                    self.progress_var.set(100)
                    self.status_label.config(text=data)
                    self.process_button.config(state=tk.NORMAL)
                    self.cancel_button.config(state=tk.DISABLED)
                    self.processing = False
                    messagebox.showinfo("Успех", data)
                elif msg_type == "error":
                    self.status_label.config(text=f"Ошибка: {data}")
                    self.process_button.config(state=tk.NORMAL)
                    self.cancel_button.config(state=tk.DISABLED)
                    self.processing = False
                    messagebox.showerror("Ошибка", data)

        except queue.Empty:
            pass

        # Продолжаем проверять очередь
        self.root.after(100, self.process_queue)


def main():
    """Запуск приложения"""
    root = tk.Tk()
    app = VideoProcessorApp(root)

    # Центрирование окна
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')

    root.mainloop()


if __name__ == "__main__":
    main()