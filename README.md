AI Face Recognition System
A desktop-based face recognition application built with Python, Tkinter, OpenCV and LBPH (Local Binary Patterns Histograms).

The application provides a graphical interface for collecting face images, training an LBPH recognizer, predicting a person from an uploaded image, and performing real-time webcam recognition.
Features
- Upload Dataset Images – select multiple images and store them in a folder for a person.
- Add Person Using Webcam – capture face images through the webcam and add them to the dataset.
- Delete Person / Dataset – remove a person's dataset folder.
- Train / Retrain Model – detect and preprocess faces, then train the LBPH recognizer.
- Upload Image & Predict – select an image and identify a matching trained person when possible.
- Live Webcam Recognition – recognize faces from the webcam feed.
- Dataset Image Gallery – view dataset thumbnails and select an image for the main preview.
- Hide / Show Dataset Images – collapse or display the dataset gallery without deleting its images.
- Recognition threshold – adjust the LBPH distance threshold used by the application.
Technologies
- Python
- Tkinter – desktop graphical user interface
- OpenCV – face detection and image processing
- Haar Cascade – face detection
- LBPH Face Recognizer – face recognition
- NumPy – numerical and array operations
- Pillow – image display in Tkinter
Project Structure
After running the application, the dataset and models folders are created automatically if they do not already exist.
Face_Recognition_Tkinter/
│
├── main.py
├── requirements.txt
├── README.md
│
├── dataset/
│   ├── Person_1/
│   │   ├── image1.jpg
│   │   └── image2.jpg
│   └── Person_2/
│       ├── image1.jpg
│       └── image2.jpg
│
└── models/
    ├── lbph_model.yml
    └── labels.json
The folder names inside dataset/ are used as person labels. The model files in models/ are generated when training is completed.
Requirements
- Windows, Linux or macOS
- Python 3.10 or later (use a Python version supported by the installed OpenCV wheel)
- A webcam for webcam capture and live recognition
- Internet connection for installing Python packages
Note: Tkinter is included with many standard Python installations. On some Linux distributions, it must be installed separately (for example, the python3-tk system package).
Installation
1. Clone the repository
Replace YOUR-USERNAME and YOUR-REPOSITORY with your GitHub details.
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
Alternatively, download the repository ZIP file and extract it.
2. (Optional) Create a virtual environment
Windows:
python -m venv venv
venv\Scripts\activate
Linux / macOS:
python3 -m venv venv
source venv/bin/activate
3. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
OpenCV installation note: This project uses cv2.face.LBPHFaceRecognizer_create(), which is provided by opencv-contrib-python. Do not install opencv-python and opencv-contrib-python together in the same environment. If you previously installed multiple OpenCV packages, remove them before reinstalling:
python -m pip uninstall opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless -y
python -m pip install -r requirements.txt
4. Run the application
python main.py
How to Use
1. Add dataset images
1. Click Upload Dataset Images.
2. Enter or select the person's name when prompted.
3. Select one or more clear face photographs.
4. The images are copied into that person's folder under dataset/.
5. Refresh the gallery if required. Use Hide Images / Show Images to collapse or reopen the gallery.
Use images with one clearly visible face, good lighting and different natural facial angles. Keep the image files you want to use for training inside the correct person's folder.
2. Capture images using the webcam
1. Click Add Person Using Webcam.
2. Enter the person's name when prompted.
3. Follow the on-screen capture instructions.
4. Captured images are saved in that person's dataset folder.
3. Train the model
1. Add images for at least one person.
2. Click Train / Retrain Model.
3. Wait for training to finish.
4. The trained model and label mapping are saved in the models/ folder.
Retrain the model whenever you add or remove dataset images.
4. Predict from an image
1. Click Upload Image & Predict.
2. Select an image containing a face.
3. View the prediction and image in the application preview.
5. Live webcam recognition
1. Make sure a trained model is available.
2. Click Start Live Webcam.
3. Allow camera access if your operating system asks.
4. Use the webcam control to stop the live feed.
6. Manage dataset images
- Use the dataset gallery to browse saved images.
- Select a thumbnail to display that image in the main preview.
- Use Hide Images / Show Images to hide or display the gallery.
- Use Delete Person / Dataset to remove a person's stored images.
- Retrain after dataset changes.
How the Recognition Works
1. Face detection: OpenCV's Haar Cascade detects face regions in an image.
2. Preprocessing: The detected face is converted to grayscale, resized to 200 × 200, and histogram-equalized.
3. Training: The LBPH recognizer learns from the preprocessed face images and their person labels.
4. Prediction: The recognizer compares a detected face with learned patterns and returns a predicted label and distance.
5. Threshold: The application uses a configurable distance threshold to decide whether a prediction is accepted.
Important: LBPH returns a distance value, not a probability or percentage confidence score. A lower distance generally indicates a closer match. The threshold is a configurable heuristic and should be tested with separate known and unknown face images. Do not describe the distance as model accuracy.
Troubleshooting
module 'cv2' has no attribute 'face'
Install the contrib build of OpenCV and remove conflicting OpenCV packages:
python -m pip uninstall opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless -y
python -m pip install opencv-contrib-python
Check the installation:
python -c "import cv2; print(cv2.__version__); print(hasattr(cv2, 'face')); print(hasattr(cv2.face, 'LBPHFaceRecognizer_create'))"
The final two checks should print True.
Haar Cascade could not be loaded
Reinstall OpenCV contrib in the same Python environment used to run main.py, then check that cv2.data.haarcascades is available.
Webcam does not open
- Close other applications that may be using the camera.
- Check Windows camera privacy settings and allow desktop applications to access the camera.
- Check that the correct camera is connected and available.
No person is recognized
- Confirm that the model has been trained.
- Add more clear and varied images for each person.
- Ensure that the face is visible and well lit.
- Retrain after changing the dataset.
- Adjust the recognition threshold carefully and test with both known and unknown people.
Dataset and Privacy
Face photographs are biometric personal data. Collect and use them only with the informed permission of the people concerned. Store the dataset securely, restrict access, and delete images when they are no longer needed. Do not use this project as the sole basis for consequential identity or access decisions.
Limitations
- Haar Cascade detection and LBPH recognition can be affected by lighting, pose, image quality and facial occlusion.
- The application does not provide liveness detection or anti-spoofing.
- Recognition performance depends on the quality, size and diversity of the dataset.
- A successful prediction does not guarantee a person's identity.
License
Add a license file if you intend to distribute this project. Unless a license is included, all rights remain with the copyright holder.