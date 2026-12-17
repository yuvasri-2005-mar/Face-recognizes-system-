# AI Face Recognition System

A desktop app that detects and recognizes faces using Python, OpenCV and the LBPH (Local Binary Patterns Histograms) algorithm, with a Tkinter interface.

## Features

- Add people by uploading images or capturing 15 photos with the webcam
- Delete a person and their images
- Train or retrain the recognition model
- Recognize a face in an uploaded image or a live webcam feed
- Adjustable LBPH distance threshold (30 to 120, default 70)
- Dataset gallery with thumbnails, which can be shown or hidden

## Requirements

- Python 3
- A webcam (for capture and live recognition)
- Tkinter (included with most Python installers)

```bash
pip install opencv-contrib-python numpy pillow
```

Use `opencv-contrib-python`, not `opencv-python`: the `cv2.face` module is only in the contrib package. If both are installed, uninstall both and reinstall the contrib one.

## Run

```bash
python main.py
```

## Project Structure

```
project/
├── main.py
├── dataset/              # created automatically
│   └── Person_Name/
│       └── image.jpg
└── models/               # created automatically
    ├── lbph_model.yml    # created by training
    └── labels.json       # created by training
```

## How to Use

1. Add a person with **Upload Dataset Images** or **Add Person Using Webcam** (press SPACE to capture, Q to exit).
2. Click **Train / Retrain Model**.
3. Click **Upload Image & Predict** or **Start Live Webcam**.

Adding or deleting images removes the old model, so train again afterwards.

## How It Works

1. A Haar Cascade detects faces in grayscale images.
2. Each face is cropped, resized to 200 × 200 and histogram equalized.
3. The LBPH recognizer compares the face with the training data and returns the closest person and a distance.
4. If the distance is within the threshold, the face is matched; otherwise it is shown as **Unknown**.

A lower distance means a closer match. It is not a percentage or an accuracy score.

## Limitations

- Results depend on lighting, face angle and image quality.
- The Haar Cascade is meant for front-facing faces.
- Training uses only the largest face in each image, so use photos with one person.
- Image upload recognizes only the largest face; the live webcam checks every detected face.
- There is no liveness detection, so a photo of a person may be accepted. Do not use it for security.

## Privacy

Face images are stored locally. Get each person's consent, and do not upload the `dataset` or `models` folders to a public repository.

## Author

**Yuvasri B**
