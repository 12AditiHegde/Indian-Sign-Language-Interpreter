# Indian Sign Language Interpreter

## Abstract

The Indian Sign Language Interpreter is a webcam-based academic prototype that recognizes 10 isolated Indian Sign Language gestures. It uses MediaPipe Hands for landmark extraction, applies a shared 10-class preprocessing pipeline, and sends a 48-frame, 168-feature sequence to a trained Keras model.

The Streamlit application displays the predicted English word, confidence score, and top three predictions in real time.

## Problem Statement

Indian Sign Language users need simple ways to communicate their gestures as readable English words. This project demonstrates an end-to-end computer vision system that captures hand movements through a webcam and predicts the corresponding English word.

## Objectives

- Access a webcam and capture hand movements.
- Extract 21 landmarks for each detected hand.
- Apply the same 48-frame, 168-feature preprocessing used during training.
- Predict an English word using the trained 10-class model.
- Display prediction confidence and the top three predictions.
- Provide a simple and user-friendly Streamlit interface.

## Dataset

The project uses a selected dataset of 10 isolated Indian Sign Language gestures for model training and evaluation.

The original dataset, training videos, and intermediate processing files are not included in this GitHub repository.

The model's class label mapping is included at:

`data/processed/label_classes_10class.json`

This file is required for loading the model and displaying the correct predicted words.

## Technologies Used

- Python 3.12.10
- TensorFlow 2.18.1
- Keras 3.8.0
- NumPy 1.26.4
- MediaPipe 0.10.21
- OpenCV 4.11.0
- Scikit-learn 1.9.1
- Pandas 2.2.3
- Matplotlib 3.11.2
- Streamlit 1.51.0
- Streamlit-WebRTC 0.79.1

## System Architecture

1. The browser webcam captures hand movements through WebRTC.
2. OpenCV converts the captured frames into RGB format.
3. MediaPipe Hands detects and tracks up to two hands.
4. The shared preprocessing pipeline stabilizes hand positions, trims active motion, interpolates short gaps, and resamples the sequence into 48 frames.
5. The system extracts 168 features per frame.
6. The trained Keras model receives the processed input with shape `(1, 48, 168)`.
7. The model predicts probabilities for the 10 supported gestures.
8. The Streamlit interface displays the predicted English word, confidence score, and top three predictions.

## Model Architecture

The selected trained model is:

`models/isl_10class_best.keras`

Model details:

- Input shape: `(48, 168)`
- Output: 10 gesture classes
- Architecture: Conv1D + Bidirectional GRU

The model input and output shapes were verified:

- Input: `(None, 48, 168)`
- Output: `(None, 10)`

The class label order is stored in:

`data/processed/label_classes_10class.json`

## Evaluation Results

The existing 10-class model achieved 88.10% accuracy on an offline test set containing 42 videos.

The evaluation results are:

| Metric | Result |
|---|---:|
| Test Accuracy | 88.10% |
| Macro F1-score | 85.75% |
| Weighted F1-score | 87.43% |

The Sit gesture showed lower test recall (33.3%).

These results represent offline evaluation and do not guarantee the same accuracy during live webcam recognition.

The model is an academic prototype and should not be considered a complete or guaranteed sign language translation system.

## Installation

### Prerequisites

- Python 3.12.10
- Git
- A working webcam
- Internet connection for installing dependencies

### Step 1: Clone the Repository

```bash
git clone https://github.com/12AditiHegde/Indian-Sign-Language-Interpreter.git
```

Navigate to the project directory:

```bash
cd "Sign Language Interpreter"
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

**Note:** NumPy is pinned to version 1.26.4 for compatibility with the TensorFlow and MediaPipe environment used during development.

## Running the Application

After installing the dependencies, start the Streamlit application:

```bash
streamlit run app.py
```

Open the following address in your browser:

`http://localhost:8501`

On the Live Recognition page:

1. Allow browser camera access.
2. Click the Start capture button.
3. Keep your hand movements clearly visible.
4. Wait for the prediction sequence to fill.
5. View the predicted English word,
