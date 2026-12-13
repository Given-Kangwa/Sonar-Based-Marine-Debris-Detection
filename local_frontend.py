"""Small local desktop interface for the MarineVision FastAPI backend."""

from __future__ import annotations

import base64
import io
import mimetypes
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import requests
from PIL import Image, ImageTk

from backend.app.config import get_settings


API_URL = "http://127.0.0.1:8000"
PANEL_BG = "#111827"
CANVAS_BG = "#0b1220"
TEXT = "#e5e7eb"
MUTED = "#9ca3af"
ACCENT = "#22d3ee"


class MarineVisionWindow:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("MarineVision AI · Local Detection Studio")
        self.root.geometry("1360x850")
        self.root.minsize(1050, 700)
        self.root.configure(bg=CANVAS_BG)

        self.settings = get_settings()
        self.api_key = self.settings.api_key
        self.image_path: Path | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.preview_image: Image.Image | None = None
        self.result_queue: queue.Queue = queue.Queue()

        self._style()
        self._build_layout()
        self.root.after(150, self._poll_results)
        self._check_backend()

    def _style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=PANEL_BG)
        style.configure("TLabel", background=PANEL_BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 22), foreground="#f9fafb")
        style.configure("Subtitle.TLabel", foreground=MUTED, font=("Segoe UI", 10))
        style.configure("Section.TLabel", font=("Segoe UI Semibold", 11), foreground="#f9fafb")
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("TButton", font=("Segoe UI Semibold", 10), padding=(12, 9))
        style.configure("Accent.TButton", background=ACCENT, foreground="#06202a")
        style.map("Accent.TButton", background=[("disabled", "#475569"), ("active", "#67e8f9")])
        style.configure("TCombobox", fieldbackground="#1f2937", background="#1f2937", foreground=TEXT)
        style.configure("Treeview", background="#111827", fieldbackground="#111827", foreground=TEXT, rowheight=30, borderwidth=0)
        style.configure("Treeview.Heading", background="#1f2937", foreground="#cbd5e1", font=("Segoe UI Semibold", 9), padding=7)
        style.map("Treeview", background=[("selected", "#164e63")])

    def _build_layout(self) -> None:
        shell = ttk.Frame(self.root, padding=22)
        shell.pack(fill="both", expand=True)

        header = ttk.Frame(shell)
        header.pack(fill="x", pady=(0, 18))
        title_group = ttk.Frame(header)
        title_group.pack(side="left", fill="x", expand=True)
        ttk.Label(title_group, text="MarineVision AI", style="Title.TLabel").pack(anchor="w")
        ttk.Label(title_group, text="Forward-Looking Sonar · Local Detection Studio", style="Subtitle.TLabel").pack(anchor="w", pady=(3, 0))
        self.health_label = ttk.Label(header, text="● Checking API", foreground="#fbbf24", font=("Segoe UI Semibold", 10))
        self.health_label.pack(side="right", padx=(12, 0), pady=8)

        body = ttk.Frame(shell)
        body.pack(fill="both", expand=True)
        controls = ttk.Frame(body, padding=18, width=305)
        controls.pack(side="left", fill="y", padx=(0, 16))
        controls.pack_propagate(False)
        results = ttk.Frame(body, padding=16)
        results.pack(side="left", fill="both", expand=True)

        ttk.Label(controls, text="New analysis", style="Section.TLabel").pack(anchor="w")
        ttk.Label(controls, text="Choose a sonar image, adjust inference settings, and run the local model.", style="Muted.TLabel", wraplength=260, justify="left").pack(anchor="w", pady=(7, 16))
        ttk.Button(controls, text="Choose image", command=self._choose_image).pack(fill="x")
        self.file_label = ttk.Label(controls, text="No image selected", style="Muted.TLabel", wraplength=260)
        self.file_label.pack(anchor="w", pady=(9, 18))

        ttk.Label(controls, text="Confidence threshold", style="Section.TLabel").pack(anchor="w")
        self.confidence = tk.DoubleVar(value=self.settings.default_confidence)
        confidence_row = ttk.Frame(controls)
        confidence_row.pack(fill="x", pady=(7, 15))
        self.confidence_slider = ttk.Scale(confidence_row, from_=0.05, to=0.95, variable=self.confidence, command=self._sync_confidence)
        self.confidence_slider.pack(side="left", fill="x", expand=True)
        self.confidence_value = ttk.Label(confidence_row, text=f"{self.confidence.get():.2f}", width=5, anchor="e")
        self.confidence_value.pack(side="right", padx=(8, 0))

        ttk.Label(controls, text="Image size", style="Section.TLabel").pack(anchor="w")
        self.image_size = tk.StringVar(value=str(self.settings.default_image_size))
        ttk.Combobox(controls, textvariable=self.image_size, values=("320", "480", "640", "800", "1024"), state="readonly").pack(fill="x", pady=(7, 18))

        self.run_button = ttk.Button(controls, text="Run detection", style="Accent.TButton", command=self._run_prediction)
        self.run_button.pack(fill="x")
        self.status_label = ttk.Label(controls, text="Select an image to begin.", style="Muted.TLabel", wraplength=260)
        self.status_label.pack(anchor="w", pady=(12, 0))

        ttk.Label(results, text="Annotated result", style="Section.TLabel").pack(anchor="w")
        ttk.Label(results, text="Model boxes and labels are drawn over the uploaded image.", style="Muted.TLabel").pack(anchor="w", pady=(4, 10))
        self.preview = tk.Canvas(results, bg=CANVAS_BG, highlightthickness=0, height=300)
        self.preview.pack(fill="both", expand=True)
        self.preview.create_text(20, 20, text="Choose a sonar image to preview", anchor="nw", fill=MUTED, font=("Segoe UI", 12), tags="placeholder")
        self.preview.bind("<Configure>", self._on_preview_resize)

        summary = ttk.Frame(results)
        summary.pack(fill="x", pady=(12, 10))
        self.count_label = ttk.Label(summary, text="Detections: —", style="Section.TLabel")
        self.count_label.pack(side="left")
        self.dimensions_label = ttk.Label(summary, text="Image: —", style="Muted.TLabel")
        self.dimensions_label.pack(side="left", padx=(20, 0))
        self.classes_label = ttk.Label(summary, text="Classes: —", style="Muted.TLabel")
        self.classes_label.pack(side="right")

        columns = ("id", "class", "confidence", "bbox")
        self.table = ttk.Treeview(results, columns=columns, show="headings", height=6)
        self.table.heading("id", text="#")
        self.table.heading("class", text="Object class")
        self.table.heading("confidence", text="Confidence")
        self.table.heading("bbox", text="Bounding box (pixels)")
        self.table.column("id", width=45, anchor="center", stretch=False)
        self.table.column("class", width=170)
        self.table.column("confidence", width=110, anchor="center")
        self.table.column("bbox", width=330)
        self.table.pack(fill="x")

    def _sync_confidence(self, _value: str) -> None:
        self.confidence_value.configure(text=f"{self.confidence.get():.2f}")

    def _check_backend(self) -> None:
        try:
            response = requests.get(f"{API_URL}/health", timeout=3)
            body = response.json()
            if response.ok and body.get("model_loaded"):
                self.health_label.configure(text="● API ready · 10 classes", foreground="#34d399")
            else:
                self.health_label.configure(text="● Model unavailable", foreground="#fb7185")
        except requests.RequestException:
            self.health_label.configure(text="● Start the FastAPI backend first", foreground="#fbbf24")

    def _choose_image(self) -> None:
        filename = filedialog.askopenfilename(
            title="Choose a sonar image",
            filetypes=(("Image files", "*.png *.jpg *.jpeg"), ("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg")),
        )
        if not filename:
            return
        self.image_path = Path(filename)
        self.file_label.configure(text=self.image_path.name, foreground=TEXT)
        self.status_label.configure(text="Ready to run inference.", foreground=MUTED)
        self.count_label.configure(text="Detections: —")
        self.dimensions_label.configure(text="Image: —")
        self.classes_label.configure(text="Classes: —")
        self._clear_table()
        try:
            self._show_image(self.image_path.read_bytes())
        except (OSError, Image.UnidentifiedImageError) as exc:
            self.preview_image = None
            self.preview.delete("all")
            self.preview.create_text(20, 20, text="Could not preview this image", anchor="nw", fill="#fb7185", font=("Segoe UI", 12))
            messagebox.showerror("Could not open image", str(exc))

    def _run_prediction(self) -> None:
        if self.image_path is None:
            messagebox.showinfo("Choose an image", "Select a PNG or JPEG sonar image first.")
            return
        if not self.api_key:
            messagebox.showerror("API key not configured", "Set INFERENCE_API_KEY in the project root .env, then restart this window.")
            return
        if not self.image_path.is_file():
            messagebox.showerror("Image not found", "The selected image is no longer available. Choose it again.")
            return

        self.run_button.configure(state="disabled")
        self.status_label.configure(text="Running local model…", foreground=ACCENT)
        self.health_label.configure(text="● Inference running", foreground=ACCENT)
        image_path = self.image_path
        confidence = self.confidence.get()
        image_size = self.image_size.get()
        worker = threading.Thread(target=self._prediction_worker, args=(image_path, confidence, image_size), daemon=True)
        worker.start()

    def _prediction_worker(self, image_path: Path, confidence: float, image_size: str) -> None:
        try:
            content_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
            with image_path.open("rb") as image_file:
                response = requests.post(
                    f"{API_URL}/predict",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    files={"file": (image_path.name, image_file, content_type)},
                    data={"confidence": f"{confidence:.2f}", "image_size": image_size},
                    timeout=self.settings.inference_timeout_seconds + 10,
                )
            if response.status_code == 401:
                raise RuntimeError("The local API rejected the configured key. Check INFERENCE_API_KEY in the project root .env.")
            response.raise_for_status()
            body = response.json()
            annotated = base64.b64decode(body["annotated_image_base64"], validate=True)
            self.result_queue.put(("success", body, annotated))
        except requests.RequestException as exc:
            self.result_queue.put(("error", f"Could not reach or use the local API: {exc}"))
        except (KeyError, ValueError) as exc:
            self.result_queue.put(("error", f"The API returned an unexpected image response: {exc}"))
        except RuntimeError as exc:
            self.result_queue.put(("error", str(exc)))

    def _poll_results(self) -> None:
        try:
            item = self.result_queue.get_nowait()
        except queue.Empty:
            self.root.after(150, self._poll_results)
            return

        self.run_button.configure(state="normal")
        if item[0] == "success":
            body, annotated = item[1], item[2]
            self._show_image(annotated)
            self.count_label.configure(text=f"Detections: {body['total_detections']}")
            self.dimensions_label.configure(text=f"Image: {body['image_width']} × {body['image_height']} px")
            classes = body.get("unique_classes", [])
            self.classes_label.configure(text="Classes: " + (", ".join(classes) if classes else "None"))
            self._clear_table()
            for detection in body["detections"]:
                box = detection["bbox"]
                bbox_text = "({x1:.1f}, {y1:.1f}) – ({x2:.1f}, {y2:.1f})".format(**box)
                self.table.insert("", "end", values=(detection["detection_id"] + 1, detection["class_name"], f"{detection['confidence']:.1%}", bbox_text))
            self.status_label.configure(text=f"Done · {body['inference_time_ms']:.0f} ms", foreground="#34d399")
            self.health_label.configure(text="● API ready · 10 classes", foreground="#34d399")
        else:
            message = item[1]
            self.status_label.configure(text=message, foreground="#fb7185")
            self._check_backend()
            messagebox.showerror("Prediction failed", message)

        self.root.after(150, self._poll_results)

    def _show_image(self, image_bytes: bytes) -> None:
        with Image.open(io.BytesIO(image_bytes)) as image:
            self.preview_image = image.convert("RGB").copy()
        self.dimensions_label.configure(text=f"Image: {self.preview_image.width} × {self.preview_image.height} px")
        self._render_preview()

    def _on_preview_resize(self, _event: tk.Event) -> None:
        self._render_preview()

    def _render_preview(self) -> None:
        if self.preview_image is None:
            return
        width = self.preview.winfo_width()
        height = self.preview.winfo_height()
        if width < 40 or height < 40:
            return

        # Fit the complete source image inside the available preview area.
        fitted = self.preview_image.copy()
        fitted.thumbnail((width - 24, height - 24), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(fitted)
        self.preview.delete("all")
        self.preview.create_image(width // 2, height // 2, image=self.photo, anchor="center")

    def _clear_table(self) -> None:
        for row in self.table.get_children():
            self.table.delete(row)


def main() -> None:
    root = tk.Tk()
    MarineVisionWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
