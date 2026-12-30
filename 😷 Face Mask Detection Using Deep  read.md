 😷 Face Mask Detection Using Deep Learning

 📌 Project Overview

Face Mask Detection is a Deep Learning and Computer Vision project that detects whether a person is wearing a face mask or not.

The system uses a webcam to capture live video, detect human faces, and classify them into two categories:

- With Mask
- Without Mask

 🎯 Objective

The main objective of this project is to develop an automated face mask detection system using Deep Learning and OpenCV.

It helps identify people wearing or not wearing face masks through real-time camera detection.

 🛠️ Technologies Used

- Python
- Deep Learning
- TensorFlow
- Keras
- OpenCV
- NumPy
- MobileNetV2
- Visual Studio Code

✨ Features

- Real-time face detection.
- Face mask classification.
- Webcam integration.
- Detects faces with masks.
- Detects faces without masks.
- Displays colored bounding boxes.
- Easy-to-use application.

 📂 Project Structure

```text
Face_Mask_Detection/
│
├── dataset/
│   ├── with_mask/
│   └── without_mask/
│
├── train_model.py
├── app.py
├── requirements.txt
├── mask_detector.keras
└── README.md


 ⚙️ Installation and Setup

 Step 1: Clone the Repository

bash
git clone YOUR_GITHUB_REPOSITORY_LINK


Step 2: Open Project Folder

bash
cd Face_Mask_Detection


 Step 3: Install Required Libraries
bash
pip install -r requirements.txt


 Step 4: Train the Model

bash
python train_model.py

 Step 5: Run the Application

bash
python app.py


The webcam will open and start detecting faces.

Press **Q** to close the application.

🧠 Deep Learning Algorithm

 MobileNetV2

MobileNetV2 is a lightweight Convolutional Neural Network architecture used for image classification.

In this project, MobileNetV2 extracts image features and helps classify faces into mask and no-mask categories.

 OpenCV

OpenCV is used to capture webcam video, detect faces, and display the classification results.
 🔄 Project Workflow

1. Collect face mask images.
2. Organize images into two categories.
3. Load and preprocess the dataset.
4. Train the MobileNetV2 model.
5. Evaluate the trained model.
6. Save the trained model.
7. Capture live video using a webcam.
8. Detect faces using OpenCV.
9. Predict mask status.
10. Display the result on the screen.

📊 Expected Output

| Detection | Result |
|---|---|
| Person wearing a mask | With Mask |
| Person not wearing a mask | Without Mask |

- Green bounding box – With Mask
- Red bounding box – Without Mask

🚀 Future Enhancements

- Detect multiple faces simultaneously.
- Improve model accuracy using larger datasets.
- Add a graphical user interface.
- Add image upload functionality.
- Generate detection reports.
- Develop a web-based face mask detection application.

📝 Conclusion

The Face Mask Detection project demonstrates the use of Deep Learning and Computer Vision to identify whether a person is wearing a face mask. By combining MobileNetV2 and OpenCV, the system can perform real-time face mask classification through a webcam.

💻 Project Information

- **Project Title:** Face Mask Detection
- **Domain:** Deep Learning and Computer Vision
- **Programming Language:** Python
- **Development Environment:** Visual Studio Code
- **Model:** MobileNetV2
- **Application:** Real-Time Face Mask Detection