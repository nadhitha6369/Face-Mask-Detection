# 😷 Face Mask Detection Using Deep Learning

## 📌 Project Overview

Face Mask Detection is a Deep Learning and Computer Vision project that detects whether a person is wearing a face mask or not.

The system uses a webcam to capture live video, detect human faces, and classify them into two categories:

- With Mask
- Without Mask

## 🎯 Objective

To develop an automated face mask detection system using Deep Learning and OpenCV.

## 🛠️ Technologies Used

- Python
- TensorFlow and Keras
- Deep Learning
- OpenCV
- NumPy
- MobileNetV2
- VS Code

## 📥 Dataset Download

Download the Face Mask Dataset from Kaggle:

**Dataset Link:** https://www.kaggle.com/datasets/omkargurav/face-mask-dataset

After downloading, extract the dataset and organize the images into the following folders:

```text
dataset/
├── with_mask/
└── without_mask/
```

Make sure both folders contain their respective face images.

## ✨ Features

- Real-time face detection.
- Face mask classification.
- Webcam integration.
- Detects faces with masks.
- Detects faces without masks.
- Displays colored bounding boxes.

## 📂 Project Structure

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
```

## ⚙️ Installation and Setup

### Step 1: Clone Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### Step 2: Open Project Folder

```bash
cd Face_Mask_Detection
```

### Step 3: Install Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Train the Model

```bash
python train_model.py
```

### Step 5: Run the Application

```bash
python app.py
```

The webcam will open and start detecting faces.

Press **Q** to close the application.

## 🧠 Algorithms Used

**MobileNetV2:** Used for extracting image features and classifying faces into mask and no-mask categories.

**OpenCV:** Used for webcam access, face detection, and displaying prediction results.

## 🔄 Project Workflow

1. Download the face mask dataset.
2. Organize the images into two categories.
3. Load and preprocess images.
4. Train the MobileNetV2 model.
5. Save the trained model.
6. Capture live webcam video.
7. Detect faces using OpenCV.
8. Predict mask status.
9. Display the results.

## 📊 Expected Output

| Detection | Result |
|---|---|
| Person wearing a mask | With Mask |
| Person without a mask | Without Mask |

- Green box – With Mask
- Red box – Without Mask

## 🚀 Future Enhancements

- Detect multiple faces simultaneously.
- Improve model accuracy.
- Add image upload functionality.
- Generate detection reports.
- Develop a web-based application.

## 📝 Conclusion

This project demonstrates how Deep Learning and Computer Vision can be used to detect face masks in real time. MobileNetV2 and OpenCV work together to classify faces as With Mask or Without Mask.

## 💻 Project Information

- **Project Title:** Face Mask Detection
- **Domain:** Deep Learning and Computer Vision
- **Language:** Python
- **Model:** MobileNetV2
- **IDE:** Visual Studio Code
- **Application:** Real-Time Face Mask Detection
