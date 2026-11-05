
import os
import json
import shutil
import stat
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import cv2
import numpy as np
from PIL import Image, ImageTk


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL_FILE = os.path.join(MODEL_DIR, "lbph_model.yml")
LABEL_FILE = os.path.join(MODEL_DIR, "labels.json")

IMAGE_SIZE = (200, 200)
DEFAULT_THRESHOLD = 70

CASCADE_FILE = (
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ==========================================
# FACE DETECTION
# ==========================================

face_detector = cv2.CascadeClassifier(CASCADE_FILE)

if face_detector.empty():
    raise RuntimeError("Haar Cascade could not be loaded!")


def detect_face(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50)
    )

    return gray, faces


def preprocess_face(gray, x, y, w, h):

    face = gray[y:y+h, x:x+w]

    face = cv2.resize(
        face,
        IMAGE_SIZE
    )

    face = cv2.equalizeHist(face)

    return face


def clean_name(name):

    name = name.strip()

    name = "".join(
        c for c in name
        if c.isalnum() or c in (" ", "_", "-")
    )

    return name.replace(" ", "_")


# ==========================================
# MAIN APPLICATION
# ==========================================

class FaceRecognitionApp:

    def __init__(self, root):

        self.root = root

        self.root.title(
            "AI Face Recognition System"
        )

        self.root.geometry("1100x750")

        self.root.minsize(900, 650)

        self.recognizer = None
        self.labels = {}

        self.model_ready = False

        self.camera = None
        self.webcam_running = False
        self.webcam_job = None

        self.photo = None
        self.gallery_photos = []

        self.threshold = tk.DoubleVar(
            value=DEFAULT_THRESHOLD
        )

        self.status = tk.StringVar(
            value="Welcome to Face Recognition System"
        )

        self.create_interface()

        self.load_existing_model()

        self.refresh_dataset()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close_application
        )

    # ======================================
    # GUI DESIGN
    # ======================================

    def create_interface(self):

        header = tk.Frame(
            self.root,
            bg="#172554",
            height=90
        )

        header.pack(fill="x")

        tk.Label(
            header,
            text="AI FACE RECOGNITION SYSTEM",
            font=("Arial", 22, "bold"),
            bg="#172554",
            fg="white"
        ).pack(pady=(15, 3))

        tk.Label(
            header,
            text="Python | OpenCV | Machine Learning | LBPH",
            font=("Arial", 10),
            bg="#172554",
            fg="white"
        ).pack()

        main = tk.Frame(
            self.root,
            padx=15,
            pady=15
        )

        main.pack(fill="both", expand=True)

        # LEFT PANEL

        left = tk.Frame(
            main,
            width=290,
            bg="#f1f5f9"
        )

        left.pack(
            side="left",
            fill="y",
            padx=(0, 15)
        )

        left.pack_propagate(False)

        tk.Label(
            left,
            text="CONTROL PANEL",
            font=("Arial", 14, "bold"),
            bg="#f1f5f9"
        ).pack(pady=15)

        self.create_button(
            left,
            "Upload Dataset Images",
            self.upload_dataset,
            "#2563eb"
        )

        self.create_button(
            left,
            "Add Person Using Webcam",
            self.add_person,
            "#7c3aed"
        )

        self.create_button(
            left,
            "Delete Person / Dataset",
            self.delete_person,
            "#dc2626"
        )

        self.create_button(
            left,
            "Train / Retrain Model",
            self.train_model,
            "#059669"
        )

        self.create_button(
            left,
            "Upload Image & Predict",
            self.upload_image,
            "#0891b2"
        )

        self.webcam_button = self.create_button(
            left,
            "Start Live Webcam",
            self.toggle_webcam,
            "#7c3aed"
        )

        self.create_button(
            left,
            "Refresh Dataset",
            self.refresh_dataset,
            "#475569"
        )

        tk.Label(
            left,
            text="DATASET PERSONS",
            font=("Arial", 11, "bold"),
            bg="#f1f5f9"
        ).pack(pady=(20, 5))

        self.person_list = tk.Listbox(
            left,
            height=9,
            font=("Arial", 10)
        )

        self.person_list.pack(
            fill="x",
            padx=12
        )

        tk.Label(
            left,
            text="LBPH DISTANCE THRESHOLD",
            font=("Arial", 9, "bold"),
            bg="#f1f5f9"
        ).pack(pady=(20, 5))

        self.threshold_scale = ttk.Scale(
            left,
            from_=30,
            to=120,
            variable=self.threshold,
            orient="horizontal",
            command=self.update_threshold
        )

        self.threshold_scale.pack(
            fill="x",
            padx=15
        )

        self.threshold_label = tk.Label(
            left,
            text="70",
            bg="#f1f5f9"
        )

        self.threshold_label.pack()

        # RIGHT PANEL

        right = tk.Frame(main)

        right.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.preview = tk.Label(
            right,
            text="IMAGE PREVIEW",
            font=("Arial", 16, "bold"),
            bg="#e2e8f0",
            relief="ridge"
        )

        self.preview.pack(
            fill="both",
            expand=True
        )

        # DATASET IMAGE GALLERY
        gallery_header = tk.Frame(right, bg="#f8fafc")
        gallery_header.pack(fill="x", pady=(10, 4))

        tk.Label(
            gallery_header,
            text="DATASET IMAGES",
            font=("Arial", 12, "bold"),
            bg="#f8fafc",
            fg="#172554"
        ).pack(side="left")

        self.gallery_count = tk.Label(
            gallery_header,
            text="0 images",
            font=("Arial", 9),
            bg="#f8fafc",
            fg="#475569"
        )
        self.gallery_toggle_button = tk.Button(
            gallery_header,
            text="Hide Images",
            command=self.toggle_dataset_gallery,
            font=("Arial", 8, "bold"),
            bg="#475569",
            fg="white",
            activebackground="#334155",
            activeforeground="white",
            relief="flat",
            cursor="hand2",
            padx=10,
            pady=4
        )
        self.gallery_toggle_button.pack(side="right", padx=(8, 0))

        self.gallery_count.pack(side="right")

        self.gallery_container = tk.Frame(
            right,
            bg="#f8fafc",
            height=175
        )
        self.gallery_container.pack(fill="x", pady=(0, 8))
        self.gallery_container.pack_propagate(False)

        self.gallery_canvas = tk.Canvas(
            self.gallery_container,
            bg="#f8fafc",
            highlightthickness=0
        )
        self.gallery_scrollbar = ttk.Scrollbar(
            self.gallery_container,
            orient="vertical",
            command=self.gallery_canvas.yview
        )
        self.gallery_inner = tk.Frame(
            self.gallery_canvas,
            bg="#f8fafc"
        )

        self.gallery_window = self.gallery_canvas.create_window(
            (0, 0),
            window=self.gallery_inner,
            anchor="nw"
        )
        self.gallery_inner.bind(
            "<Configure>",
            lambda event: self.gallery_canvas.configure(
                scrollregion=self.gallery_canvas.bbox("all")
            )
        )
        self.gallery_canvas.bind(
            "<Configure>",
            lambda event: self.gallery_canvas.itemconfigure(
                self.gallery_window,
                width=event.width
            )
        )
        self.gallery_canvas.configure(
            yscrollcommand=self.gallery_scrollbar.set
        )
        self.gallery_canvas.pack(side="left", fill="both", expand=True)
        self.gallery_scrollbar.pack(side="right", fill="y")

        # RESULT PANEL

        result = tk.LabelFrame(
            right,
            text="RECOGNITION RESULT",
            font=("Arial", 11, "bold"),
            padx=15,
            pady=12
        )

        result.pack(
            fill="x",
            pady=12
        )

        self.person_name = tk.StringVar(
            value="Person: Not detected"
        )

        self.prediction = tk.StringVar(
            value="Prediction: Waiting"
        )

        self.distance = tk.StringVar(
            value="LBPH Distance: --"
        )

        tk.Label(
            result,
            textvariable=self.person_name,
            font=("Arial", 15, "bold")
        ).pack(anchor="w")

        tk.Label(
            result,
            textvariable=self.prediction,
            font=("Arial", 11)
        ).pack(anchor="w", pady=5)

        tk.Label(
            result,
            textvariable=self.distance,
            font=("Arial", 11)
        ).pack(anchor="w")

        # STATUS BAR

        tk.Label(
            self.root,
            textvariable=self.status,
            bg="#172554",
            fg="white",
            anchor="w",
            padx=10,
            pady=7
        ).pack(fill="x", side="bottom")

    def create_button(self, parent, text, command, color="#2563eb"):

        button = tk.Button(
            parent,
            text=text,
            command=command,
            font=("Arial", 10, "bold"),
            bg=color,
            fg="white",
            activebackground=color,
            activeforeground="white",
            relief="flat",
            cursor="hand2",
            pady=10
        )

        button.pack(
            fill="x",
            padx=12,
            pady=5
        )

        return button

    def invalidate_model(self):

        """Mark the trained model as outdated after dataset changes."""
        self.recognizer = None
        self.labels = {}
        self.model_ready = False

        for model_path in (MODEL_FILE, LABEL_FILE):
            if os.path.exists(model_path):
                try:
                    os.remove(model_path)
                except OSError as error:
                    self.status.set(
                        f"Dataset changed; close any program using model files: {error}"
                    )

    def update_threshold(self, value):

        self.threshold_label.config(
            text=str(round(float(value)))
        )

    # ======================================
    # DELETE PERSON / DATASET
    # ======================================

    def delete_person(self):

        selected = self.person_list.curselection()

        if selected:
            selected_text = self.person_list.get(selected[0])
            name = selected_text.rsplit(" (", 1)[0]
        else:
            name = simpledialog.askstring(
                "Delete Person",
                "Select a person from the Dataset Persons list,\n"
                "or enter the exact person name:"
            )

        if not name:
            return

        name = clean_name(name)
        person_folder = os.path.join(DATASET_DIR, name)

        if not os.path.isdir(person_folder):
            messagebox.showerror(
                "Not Found",
                f"Person '{name}' was not found in the dataset."
            )
            return

        confirm = messagebox.askyesno(
            "Confirm Delete",
            f"Delete '{name}' and all images in their dataset folder?\n\n"
            "This action cannot be undone."
        )

        if not confirm:
            return

        def handle_remove_readonly(func, path, exc_info):
            # Windows may mark files read-only. Make them writable and retry.
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            func(path)

        try:
            shutil.rmtree(
                person_folder,
                onerror=handle_remove_readonly
            )

            self.invalidate_model()
            self.refresh_dataset()

            self.person_name.set("Person: Not detected")
            self.prediction.set("Prediction: Waiting")
            self.distance.set("LBPH Distance: --")
            self.status.set(f"Deleted dataset for {name}. Retrain the model.")

            messagebox.showinfo(
                "Delete Successful",
                f"'{name}' and their dataset images were deleted.\n\n"
                "Please train the model again before recognition."
            )

        except PermissionError as error:
            messagebox.showerror(
                "Access Denied",
                f"Windows could not delete this folder:\n{error}\n\n"
                "Close File Explorer previews, image viewers, or other programs "
                "using these files. If the folder is syncing with OneDrive, wait "
                "for syncing to finish and try again."
            )
        except OSError as error:
            messagebox.showerror(
                "Delete Error",
                f"Unable to delete dataset:\n{error}"
            )

    # ======================================
    # SHOW / HIDE DATASET IMAGE GALLERY
    # ======================================

    def toggle_dataset_gallery(self):

        """Show or hide the dataset thumbnail gallery without deleting images."""
        if self.gallery_container.winfo_manager():
            self.gallery_container.pack_forget()
            self.gallery_toggle_button.config(text="Show Images")
            self.status.set("Dataset image gallery hidden.")
        else:
            self.gallery_container.pack(
                fill="x",
                pady=(0, 8)
            )
            self.gallery_toggle_button.config(text="Hide Images")
            self.status.set("Dataset image gallery displayed.")

    # ======================================
    # REFRESH DATASET
    # ======================================

    def refresh_dataset(self):

        self.person_list.delete(0, tk.END)

        if not os.path.exists(DATASET_DIR):
            return

        for person in sorted(os.listdir(DATASET_DIR)):

            folder = os.path.join(
                DATASET_DIR,
                person
            )

            if not os.path.isdir(folder):
                continue

            count = len([
                f for f in os.listdir(folder)
                if f.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".bmp")
                )
            ])

            self.person_list.insert(
                tk.END,
                f"{person} ({count} images)"
            )

        self.refresh_gallery()

    def refresh_gallery(self):

        """Show thumbnails for every image currently stored in the dataset."""
        if not hasattr(self, "gallery_inner"):
            return

        for widget in self.gallery_inner.winfo_children():
            widget.destroy()

        self.gallery_photos.clear()
        image_paths = []

        valid_extensions = (".jpg", ".jpeg", ".png", ".bmp")
        for person in sorted(os.listdir(DATASET_DIR)):
            person_folder = os.path.join(DATASET_DIR, person)
            if not os.path.isdir(person_folder):
                continue

            for filename in sorted(os.listdir(person_folder)):
                if filename.lower().endswith(valid_extensions):
                    image_paths.append((person, os.path.join(person_folder, filename)))

        self.gallery_count.config(text=f"{len(image_paths)} images")

        if not image_paths:
            tk.Label(
                self.gallery_inner,
                text="No dataset images found. Upload images to display them here.",
                bg="#f8fafc",
                fg="#64748b",
                font=("Arial", 10)
            ).grid(row=0, column=0, padx=10, pady=20, sticky="w")
            return

        columns = 4
        for index, (person, image_path) in enumerate(image_paths):
            try:
                with Image.open(image_path) as source_image:
                    thumbnail = source_image.convert("RGB")
                    thumbnail.thumbnail((105, 85), Image.Resampling.LANCZOS)
                    photo = ImageTk.PhotoImage(thumbnail)

                self.gallery_photos.append(photo)
                tile = tk.Frame(
                    self.gallery_inner,
                    bg="white",
                    bd=1,
                    relief="solid",
                    padx=4,
                    pady=4
                )
                tile.grid(
                    row=index // columns,
                    column=index % columns,
                    padx=5,
                    pady=5,
                    sticky="n"
                )

                image_button = tk.Button(
                    tile,
                    image=photo,
                    command=lambda path=image_path, who=person: self.open_dataset_image(path, who),
                    relief="flat",
                    cursor="hand2",
                    bg="white",
                    activebackground="#dbeafe"
                )
                image_button.pack()

                tk.Label(
                    tile,
                    text=person,
                    bg="white",
                    fg="#172554",
                    font=("Arial", 8, "bold"),
                    wraplength=105
                ).pack(pady=(3, 0))
                tk.Label(
                    tile,
                    text=os.path.basename(image_path),
                    bg="white",
                    fg="#64748b",
                    font=("Arial", 7),
                    wraplength=105
                ).pack()

            except (OSError, tk.TclError) as error:
                print(f"Could not display dataset image {image_path}: {error}")

    def open_dataset_image(self, image_path, person):

        """Display the selected dataset thumbnail in the main preview."""
        image = cv2.imread(image_path)
        if image is None:
            messagebox.showerror("Image Error", "Unable to open the selected dataset image.")
            return

        self.show_image(image)
        self.person_name.set(f"Person: {person}")
        self.prediction.set("Prediction: Dataset image selected")
        self.distance.set("LBPH Distance: --")
        self.status.set(f"Showing dataset image: {os.path.basename(image_path)}")

    # ======================================
    # UPLOAD DATASET IMAGES
    # ======================================

    def upload_dataset(self):

        name = simpledialog.askstring(
            "Upload Dataset",
            "Enter Person Name:"
        )

        if not name:
            return

        name = clean_name(name)

        if not name:
            messagebox.showerror(
                "Error",
                "Invalid person name!"
            )
            return

        files = filedialog.askopenfilenames(
            title="Select Dataset Images",
            filetypes=[
                ("Image Files",
                 "*.jpg *.jpeg *.png *.bmp")
            ]
        )

        if not files:
            return

        person_folder = os.path.join(
            DATASET_DIR,
            name
        )

        os.makedirs(
            person_folder,
            exist_ok=True
        )

        copied = 0
        skipped = 0
        last_uploaded_image = None

        for source in files:

            image = cv2.imread(source)

            if image is None:
                skipped += 1
                continue

            extension = os.path.splitext(source)[1].lower()

            filename = clean_name(
                os.path.splitext(
                    os.path.basename(source)
                )[0]
            )

            destination = os.path.join(
                person_folder,
                filename + extension
            )

            count = 1

            while os.path.exists(destination):

                destination = os.path.join(
                    person_folder,
                    f"{filename}_{count}{extension}"
                )

                count += 1

            shutil.copy2(
                source,
                destination
            )

            copied += 1
            # Keep the latest successfully uploaded image for the GUI preview.
            last_uploaded_image = image.copy()

        if copied > 0:
            self.invalidate_model()

            # Display the uploaded dataset image in the right-side preview panel.
            if last_uploaded_image is not None:
                self.show_image(last_uploaded_image)
                self.person_name.set(f"Person: {name}")
                self.prediction.set("Prediction: Dataset image uploaded")
                self.distance.set("LBPH Distance: --")

        self.refresh_dataset()

        messagebox.showinfo(
            "Dataset Upload",
            f"Person: {name}\n"
            f"Uploaded: {copied}\n"
            f"Skipped: {skipped}\n\n"
            "Click Train / Retrain Model."
        )

        self.status.set(
            f"{copied} dataset images uploaded for {name}; latest image displayed in preview."
        )

    # ======================================
    # ADD PERSON USING WEBCAM
    # ======================================

    def add_person(self):

        name = simpledialog.askstring(
            "Add Person",
            "Enter Person Name:"
        )

        if not name:
            return

        name = clean_name(name)

        if not name:
            return

        folder = os.path.join(
            DATASET_DIR,
            name
        )

        os.makedirs(
            folder,
            exist_ok=True
        )

        camera = cv2.VideoCapture(0)

        if not camera.isOpened():

            messagebox.showerror(
                "Camera Error",
                "Unable to open webcam."
            )

            return

        count = 0
        target = 15

        while count < target:

            ret, frame = camera.read()

            if not ret:
                break

            gray, faces = detect_face(frame)

            display = frame.copy()

            if len(faces) > 0:

                x, y, w, h = max(
                    faces,
                    key=lambda f: f[2] * f[3]
                )

                cv2.rectangle(
                    display,
                    (x, y),
                    (x+w, y+h),
                    (0, 255, 0),
                    2
                )

            cv2.putText(
                display,
                f"SPACE: Capture {count}/{target} | Q: Exit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "Add Person Dataset",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == 32:

                if len(faces) == 0:
                    continue

                filename = os.path.join(
                    folder,
                    f"{name}_{count+1}.jpg"
                )

                cv2.imwrite(
                    filename,
                    frame
                )

                count += 1

        camera.release()
        cv2.destroyAllWindows()

        if count > 0:
            self.invalidate_model()

        self.refresh_dataset()

        messagebox.showinfo(
            "Capture Completed",
            f"Person: {name}\nImages captured: {count}\n\n"
            "Train the model before prediction."
        )

    # ======================================
    # TRAIN MODEL
    # ======================================

    def train_model(self):

        faces_data = []
        labels_data = []

        label_names = {}

        label_id = 0

        for person in sorted(
            os.listdir(DATASET_DIR)
        ):

            folder = os.path.join(
                DATASET_DIR,
                person
            )

            if not os.path.isdir(folder):
                continue

            accepted = 0

            for filename in os.listdir(folder):

                if not filename.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".bmp")
                ):
                    continue

                image_path = os.path.join(
                    folder,
                    filename
                )

                image = cv2.imread(image_path)

                if image is None:
                    continue

                gray, detected = detect_face(image)

                if len(detected) == 0:
                    continue

                x, y, w, h = max(
                    detected,
                    key=lambda f: f[2] * f[3]
                )

                face = preprocess_face(
                    gray,
                    x, y, w, h
                )

                faces_data.append(face)

                labels_data.append(label_id)

                accepted += 1

            if accepted > 0:

                label_names[str(label_id)] = person

                label_id += 1

        if len(faces_data) == 0:

            messagebox.showwarning(
                "Training Error",
                "No valid faces found in dataset!"
            )

            return

        try:

            self.recognizer = (
                cv2.face.LBPHFaceRecognizer_create(
                    radius=1,
                    neighbors=8,
                    grid_x=8,
                    grid_y=8
                )
            )

            self.recognizer.train(
                faces_data,
                np.array(
                    labels_data,
                    dtype=np.int32
                )
            )

            self.recognizer.write(
                MODEL_FILE
            )

            with open(
                LABEL_FILE,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    label_names,
                    file,
                    indent=4
                )

            self.labels = label_names

            self.model_ready = True

            messagebox.showinfo(
                "Training Completed",
                f"Total persons: {len(label_names)}\n"
                f"Total images: {len(faces_data)}"
            )

            self.status.set(
                "Model trained successfully!"
            )

        except Exception as error:

            messagebox.showerror(
                "Training Error",
                str(error)
            )

    # ======================================
    # LOAD EXISTING MODEL
    # ======================================

    def load_existing_model(self):

        if (
            os.path.exists(MODEL_FILE)
            and os.path.exists(LABEL_FILE)
        ):

            try:

                self.recognizer = (
                    cv2.face.LBPHFaceRecognizer_create()
                )

                self.recognizer.read(
                    MODEL_FILE
                )

                with open(
                    LABEL_FILE,
                    "r",
                    encoding="utf-8"
                ) as file:

                    self.labels = json.load(file)

                self.model_ready = True

                self.status.set(
                    "Existing model loaded successfully."
                )

            except Exception as error:

                self.model_ready = False

                print(
                    "Model loading error:",
                    error
                )

    # ======================================
    # PREDICTION
    # ======================================

    def predict_image(self, image):

        output = image.copy()

        gray, faces = detect_face(image)

        if len(faces) == 0:

            self.person_name.set(
                "Person: Not detected"
            )

            self.prediction.set(
                "Prediction: No face found"
            )

            self.distance.set(
                "LBPH Distance: --"
            )

            return output

        # Largest face in uploaded image

        x, y, w, h = max(
            faces,
            key=lambda f: f[2] * f[3]
        )

        face = preprocess_face(
            gray,
            x, y, w, h
        )

        label, distance = self.recognizer.predict(
            face
        )

        person = self.labels.get(
            str(label)
        )

        matched = (
            person is not None
            and distance <= self.threshold.get()
        )

        if matched:

            name = person

            result = "FACE MATCHED"

            color = (0, 200, 0)

        else:

            name = "Unknown"

            result = "NOT IN DATASET"

            color = (0, 0, 255)

        cv2.rectangle(
            output,
            (x, y),
            (x+w, y+h),
            color,
            3
        )

        cv2.putText(
            output,
            name,
            (x, max(y-10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

        self.person_name.set(
            f"Person: {name}"
        )

        self.prediction.set(
            f"Prediction: {result}"
        )

        self.distance.set(
            f"LBPH Distance: {distance:.2f}"
        )

        return output

    # ======================================
    # UPLOAD IMAGE FOR PREDICTION
    # ======================================

    def upload_image(self):

        if not self.model_ready:

            messagebox.showwarning(
                "Model Not Ready",
                "Please train the model first."
            )

            return

        path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[
                ("Image Files",
                 "*.jpg *.jpeg *.png *.bmp")
            ]
        )

        if not path:
            return

        image = cv2.imread(path)

        if image is None:

            messagebox.showerror(
                "Error",
                "Unable to read image."
            )

            return

        output = self.predict_image(image)

        self.show_image(output)

        self.status.set(
            "Image prediction completed."
        )

    # ======================================
    # DISPLAY IMAGE
    # ======================================

    def show_image(self, image):

        """Display an uploaded, predicted, or webcam image in the GUI preview."""

        if image is None or image.size == 0:
            return

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        pil_image = Image.fromarray(rgb)

        # Use the current preview-panel size, with a safe fallback
        # before Tkinter has completed the initial layout.
        self.preview.update_idletasks()

        preview_width = self.preview.winfo_width()
        preview_height = self.preview.winfo_height()

        if preview_width < 100:
            preview_width = 720

        if preview_height < 100:
            preview_height = 430

        pil_image.thumbnail(
            (preview_width - 20, preview_height - 20),
            Image.Resampling.LANCZOS
        )

        self.photo = ImageTk.PhotoImage(pil_image)

        # Keep a reference on the label as well, so Tkinter retains the image.
        self.preview.config(
            image=self.photo,
            text="",
            compound="center"
        )
        self.preview.image = self.photo
        self.preview.update_idletasks()

    # ======================================
    # LIVE WEBCAM
    # ======================================

    def toggle_webcam(self):

        if self.webcam_running:

            self.stop_webcam()

            return

        if not self.model_ready:

            messagebox.showwarning(
                "Model Not Ready",
                "Train the model first."
            )

            return

        self.camera = cv2.VideoCapture(0)

        if not self.camera.isOpened():

            self.camera.release()

            self.camera = None

            messagebox.showerror(
                "Camera Error",
                "Unable to open webcam."
            )

            return

        self.webcam_running = True

        self.webcam_button.config(
            text="Stop Live Webcam"
        )

        self.status.set(
            "Live webcam recognition started."
        )

        self.webcam_loop()

    def webcam_loop(self):

        if not self.webcam_running:
            return

        ret, frame = self.camera.read()

        if ret:

            gray, faces = detect_face(frame)

            output = frame.copy()

            if len(faces) == 0:

                self.person_name.set(
                    "Person: Not detected"
                )

                self.prediction.set(
                    "Prediction: No face found"
                )

                self.distance.set(
                    "LBPH Distance: --"
                )

            for (x, y, w, h) in faces:

                face = preprocess_face(
                    gray,
                    x, y, w, h
                )

                label, distance = (
                    self.recognizer.predict(face)
                )

                person = self.labels.get(
                    str(label)
                )

                matched = (
                    person is not None
                    and distance <= self.threshold.get()
                )

                if matched:

                    name = person

                    color = (0, 200, 0)

                    result = "MATCHED"

                else:

                    name = "Unknown"

                    color = (0, 0, 255)

                    result = "NOT IN DATASET"

                cv2.rectangle(
                    output,
                    (x, y),
                    (x+w, y+h),
                    color,
                    2
                )

                cv2.putText(
                    output,
                    f"{name} | {distance:.1f}",
                    (x, max(y-10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2
                )

                self.person_name.set(
                    f"Person: {name}"
                )

                self.prediction.set(
                    f"Prediction: {result}"
                )

                self.distance.set(
                    f"LBPH Distance: {distance:.2f}"
                )

            self.show_image(output)

        self.webcam_job = self.root.after(
            20,
            self.webcam_loop
        )

    # ======================================
    # STOP WEBCAM
    # ======================================

    def stop_webcam(self):

        self.webcam_running = False

        if self.webcam_job is not None:

            try:
                self.root.after_cancel(
                    self.webcam_job
                )
            except tk.TclError:
                pass

            self.webcam_job = None

        if self.camera is not None:

            self.camera.release()

            self.camera = None

        self.webcam_button.config(
            text="Start Live Webcam"
        )

        self.status.set(
            "Live webcam stopped."
        )

    # ======================================
    # CLOSE APPLICATION
    # ======================================

    def close_application(self):

        self.stop_webcam()

        cv2.destroyAllWindows()

        self.root.destroy()


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    root = tk.Tk()

    app = FaceRecognitionApp(root)

    root.mainloop()
