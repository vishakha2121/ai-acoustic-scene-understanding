# ai-acoustic-scene-understanding
# 🎧 AI Acoustic Scene Understanding System

### Deep Learning-Based Environmental Sound Classification and Intelligent Audio Analysis

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange.svg)](https://www.tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-Frontend-61DAFB.svg)](https://react.dev/)
[![SQLite](https://img.shields.io/badge/Database-SQLite-003B57.svg)](https://sqlite.org/)
[![Gemini](https://img.shields.io/badge/AI-Gemini%20API-8E75B2.svg)](https://ai.google.dev/)

---

## 1. Project Overview

The **AI Acoustic Scene Understanding System** is an intelligent audio classification platform designed to identify and understand real-world acoustic environments using deep learning and digital audio signal processing.

The system analyzes uploaded audio recordings, extracts meaningful acoustic features, and predicts the environment in which the audio was recorded.

It can recognize different acoustic environments such as:

- Urban streets
- Public transportation
- Metro stations
- Restaurants
- Offices
- Parks
- Forests
- Beaches
- Residential areas
- Shopping environments

The platform combines Mel-Frequency Cepstral Coefficients (MFCC), Mel-Spectrogram representations, and a Convolutional Neural Network (CNN) to identify environmental sound patterns.

A FastAPI backend manages audio processing and model inference, while a React-based dashboard provides an interactive interface for uploading recordings and visualizing predictions.

The Gemini API optionally generates natural-language explanations to make classification results easier to understand.

## 2. Problem Statement

Traditional audio analysis systems often focus on identifying individual sounds rather than understanding the overall acoustic environment.

For example, a recording may contain traffic noise, human conversations, vehicle horns, and background movement simultaneously.

Identifying individual sounds does not necessarily explain the environment in which they occur.

This project addresses that challenge by developing an acoustic scene classification system capable of learning patterns from combined environmental audio signals.

## 3. Project Objectives

- Develop an intelligent environmental audio classification system.
- Extract meaningful acoustic features from audio recordings.
- Implement a CNN-based deep learning classification model.
- Identify different real-world acoustic environments.
- Provide confidence scores for classification predictions.
- Generate Mel-Spectrogram visualizations.
- Develop REST APIs using FastAPI.
- Build an interactive React dashboard.
- Store prediction history and metadata using SQLite.
- Integrate Gemini API for human-readable prediction explanations.
- Create a modular and scalable architecture.

## 4. Key Features

### 4.1 Audio Upload and Processing

Users can upload supported audio recordings through the web dashboard.

The backend performs:
- Audio file validation.
- Format conversion where necessary.
- Sample-rate normalization.
- Mono-channel conversion.
- Audio duration validation.
- Signal preprocessing.

### 4.2 Acoustic Feature Extraction

The system extracts important audio features using Librosa.

**MFCC Features**

MFCCs represent the short-term spectral characteristics of audio and help identify distinctive acoustic patterns.

**Mel-Spectrogram**

Mel-Spectrograms represent the distribution of audio energy across perceptually relevant frequency bands over time.

**Additional Features**

- Zero Crossing Rate
- Spectral Centroid
- Spectral Rolloff
- Root Mean Square Energy
- Chroma Features

### 4.3 Deep Learning Classification

A custom Convolutional Neural Network processes extracted acoustic representations and predicts the most likely acoustic scene category.

The model learns spatial and frequency-related patterns from Mel-Spectrogram inputs.

The classification pipeline includes:

1. Audio preprocessing.
2. Feature extraction.
3. Feature normalization.
4. CNN inference.
5. Prediction probability calculation.
6. Final scene classification.

### 4.4 Prediction Confidence

The system provides prediction confidence scores to indicate how strongly the model supports its classification.

Users can view the predicted scene and associated probability distribution.

### 4.5 Audio Visualization

The dashboard provides visual representations of processed audio, including:

- Waveform visualization.
- Mel-Spectrogram visualization.
- Audio duration.
- Sample rate.
- Classification results.

### 4.6 Gemini AI Explanations

The Gemini API can generate natural-language explanations based on the model's classification output and relevant acoustic observations.

For example:

**Predicted Scene:** Metro Station

**AI Explanation:** The classification suggests a public transportation environment characterized by background human activity, mechanical noise, and potentially reverberant acoustic patterns.

The explanation is supplementary and does not independently verify the recording location.

### 4.7 Prediction History

SQLite stores relevant classification information, including:

- Prediction ID.
- Audio filename.
- Predicted scene.
- Confidence score.
- Processing timestamp.
- Classification metadata.

### 4.8 Interactive Dashboard

The React frontend provides:

- Audio upload interface.
- Prediction result cards.
- Confidence visualization.
- Spectrogram display.
- Prediction history.
- AI-generated explanations.
- Responsive user interface.

## 5. System Architecture

```text
                  USER
                    |
                    v
          REACT WEB APPLICATION
                    |
             Audio Upload
                    |
                    v
              FASTAPI SERVER
                    |
                    v
           AUDIO PREPROCESSING
                    |
          +---------+---------+
          |                   |
          v                   v
      MFCC             MEL-SPECTROGRAM
          |                   |
          +---------+---------+
                    |
                    v
             FEATURE PIPELINE
                    |
                    v
           CNN CLASSIFICATION
                    |
                    v
           PREDICTION ENGINE
                    |
          +---------+---------+
          |                   |
          v                   v
       SQLITE             GEMINI API
      DATABASE          AI EXPLANATION
          |                   |
          +---------+---------+
                    |
                    v
             FASTAPI RESPONSE
                    |
                    v
             REACT DASHBOARD
                    |
                    v
             RESULTS DISPLAYED
```

## 6. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Deep Learning | TensorFlow / Keras |
| Audio Processing | Librosa, SoundFile |
| Numerical Computing | NumPy |
| Data Processing | Pandas |
| Feature Extraction | MFCC, Mel-Spectrogram |
| Backend | FastAPI |
| API Server | Uvicorn |
| Frontend | React.js |
| Styling | Tailwind CSS |
| Database | SQLite |
| AI Explanation | Gemini API |
| Visualization | Matplotlib, Chart.js |
| Version Control | Git, GitHub |

## 7. Dataset

The project can use the **ESC-50 Environmental Sound Classification Dataset** as a starting point for environmental audio experimentation.

Dataset repository:

https://github.com/karolpiczak/ESC-50

ESC-50 contains 2,000 labeled environmental audio recordings distributed across 50 sound categories.

The dataset includes categories such as:

- Animals
- Natural soundscapes
- Human sounds
- Domestic sounds
- Exterior and urban noises

**Important:** ESC-50 is an environmental sound classification dataset, not a dedicated acoustic scene dataset. For more realistic scene-level classification, the system can additionally use datasets such as TAU Urban Acoustic Scenes or the DCASE acoustic scene datasets.

Dataset selection and class mapping should be documented according to the actual training configuration.

## 8. Model Development Workflow

### Step 1: Dataset Collection

Collect labeled audio recordings from supported environmental sound datasets.

### Step 2: Audio Preprocessing

- Load audio files.
- Resample audio.
- Convert stereo recordings to mono.
- Normalize audio signals.
- Apply consistent input duration.

### Step 3: Feature Extraction

Extract MFCC and Mel-Spectrogram features using Librosa.

### Step 4: Model Training

Train a CNN using labeled audio feature representations.

### Step 5: Model Evaluation

Evaluate the trained model using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Use a proper train-validation-test split to evaluate generalization.

### Step 6: Model Deployment

Save the trained model and load it into the FastAPI backend for inference.

### Step 7: Frontend Integration

Connect the React dashboard to backend endpoints for audio uploads and classification results.

## 9. Project Folder Structure

```text
ai-acoustic-scene-understanding/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   │
│   │   ├── api/
│   │   │   ├── routes.py
│   │   │   └── audio_routes.py
│   │   │
│   │   ├── services/
│   │   │   ├── audio_processor.py
│   │   │   ├── feature_extractor.py
│   │   │   ├── prediction_service.py
│   │   │   └── gemini_service.py
│   │   │
│   │   ├── models/
│   │   │   └── acoustic_cnn.py
│   │   │
│   │   ├── database/
│   │   │   ├── db.py
│   │   │   └── schemas.py
│   │   │
│   │   └── utils/
│   │       └── audio_utils.py
│   │
│   ├── saved_models/
│   │   └── .gitkeep
│   │
│   ├── uploads/
│   │   └── .gitkeep
│   │
│   ├── requirements.txt
│   └── .env.example
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   ├── hooks/
│   │   ├── assets/
│   │   ├── App.jsx
│   │   └── main.jsx
│   │
│   ├── package.json
│   └── index.html
│
├── dataset/
│   └── README.md
│
├── notebooks/
│   └── model_experiments.ipynb
│
├── tests/
│   ├── test_audio.py
│   └── test_prediction.py
│
├── docs/
│   └── architecture.md
│
├── .gitignore
├── README.md
└── LICENSE
```

## 10. Installation and Setup

### Prerequisites

Install the following:

- Python 3.11+
- Node.js 20+
- npm
- Git
- VS Code

### Step 1: Clone Repository

```bash
git clone https://github.com/vishakha2121/ai-acoustic-scene-understanding.git

cd ai-acoustic-scene-understanding
```

### Step 2: Backend Setup

```bash
cd backend

python -m venv venv
```

Activate the environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Step 3: Environment Configuration

Create a `.env` file inside the backend directory.

```env
GEMINI_API_KEY=your_gemini_api_key
DATABASE_URL=sqlite:///./acoustic_scene.db
MODEL_PATH=saved_models/acoustic_cnn.keras
```

Never commit your actual `.env` file or API credentials.

### Step 4: Start Backend

```bash
uvicorn app.main:app --reload
```

Backend URL:

http://127.0.0.1:8000

FastAPI Swagger Documentation:

http://127.0.0.1:8000/docs

### Step 5: Frontend Setup

Open another terminal:

```bash
cd frontend

npm install

npm run dev
```

Open the frontend URL displayed in your terminal, commonly:

http://localhost:5173

## 11. API Endpoints

The following endpoints describe the intended API interface. Implemented routes may differ depending on the backend version.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Backend health information |
| GET | `/health` | Service health check |
| POST | `/api/audio/upload` | Upload audio |
| POST | `/api/audio/predict` | Classify audio scene |
| GET | `/api/audio/history` | Retrieve prediction history |
| GET | `/api/audio/{id}` | Retrieve prediction details |
| POST | `/api/audio/explain` | Generate AI explanation |

## 12. Expected Prediction Response

Example JSON response:

```json
{
  "success": true,
  "filename": "sample_audio.wav",
  "predicted_scene": "urban_environment",
  "confidence": 0.94,
  "top_predictions": [
    {
      "scene": "urban_environment",
      "confidence": 0.94
    },
    {
      "scene": "public_transport",
      "confidence": 0.04
    },
    {
      "scene": "restaurant",
      "confidence": 0.02
    }
  ],
  "ai_explanation": "The model identifies acoustic patterns consistent with an urban environment."
}
```

*Illustrative response only; actual values depend on model predictions.*

## 13. Model Evaluation

The model should be evaluated using a held-out test dataset.

Recommended evaluation metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Correctness of positive predictions |
| Recall | Coverage of actual classes |
| F1-score | Balance between precision and recall |
| Confusion Matrix | Analysis of classification errors |

Actual evaluation scores should be added after training and testing the model.

## 14. Security and Reliability

The system should implement:

- Audio file type validation.
- Maximum upload size restrictions.
- API error handling.
- Secure environment variable management.
- Input sanitization.
- Controlled file storage.
- Database transaction handling.
- Model loading validation.
- Gemini API error handling.
- Appropriate CORS configuration.

## 15. Future Enhancements

Potential improvements include:

- Real-time acoustic scene recognition.
- Continuous microphone-based audio monitoring.
- Transformer-based audio classification.
- Audio event detection.
- Multi-label environmental sound recognition.
- Attention-based deep learning architectures.
- Explainable AI for audio classification.
- Edge deployment for low-resource devices.
- Model quantization and optimization.
- Cloud-based inference deployment.
- Support for multilingual AI explanations.

## 16. Applications

This technology can support several real-world applications:

**Smart Cities:** Understand urban acoustic environments and monitor environmental noise.

**Smart Buildings:** Identify office, residential, and public-space acoustic conditions.

**Transportation:** Analyze transportation-related sound environments.

**Environmental Monitoring:** Study natural and urban soundscape characteristics.

**Public Safety Research:** Support acoustic environment analysis as one component of broader monitoring systems.

**Assistive Technologies:** Help users understand surrounding acoustic environments.

## 17. Limitations

- Background noise can affect prediction quality.
- Similar environments may produce overlapping acoustic patterns.
- Model performance depends on dataset diversity and quality.
- Predictions do not establish an exact geographic location.
- Gemini-generated explanations may contain inaccuracies.
- Real-world performance requires testing across different microphones and recording conditions.

## 18. Contribution

Contributions, suggestions, and improvements are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Implement your changes.
4. Test your implementation.
5. Submit a pull request.

## 19. Author

**Vishakha Katmore**

AI/ML Engineer | Generative AI | Deep Learning | Full-Stack Development

GitHub: https://github.com/vishakha2121

## 20. License

This project is available under the MIT License. See the `LICENSE` file for details.

---

**AI Acoustic Scene Understanding System**

*Turning environmental audio into meaningful acoustic intelligence using Deep Learning and Generative AI.*