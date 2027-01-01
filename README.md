# Smart Waste Sorting

An intelligent waste classification platform powered by Deep Learning. Users can upload an image of waste and automatically identify its category using a trained computer vision model.

## Project Objective

The goal of **Smart Waste Sorting** is to help users identify and sort waste more efficiently through image classification.

The application classifies uploaded images into six categories:

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

## Machine Learning Model

The classification model is based on **MobileNetV3-Small**, using Transfer Learning with PyTorch.

### Dataset

- **Dataset:** TrashNet
- **Total images:** 2,527
- **Number of classes:** 6
- **Input image size:** 224 × 224 pixels

### Model Performance

| Metric              | Result |
| ------------------- | -----: |
| Validation Accuracy | 85.75% |
| Test Accuracy       | 84.47% |

## Technologies

| Category             | Technologies         |
| -------------------- | -------------------- |
| Programming Language | Python               |
| Deep Learning        | PyTorch, Torchvision |
| Model Architecture   | MobileNetV3-Small    |
| Backend              | FastAPI              |
| Frontend             | Streamlit            |
| Data Versioning      | DVC                  |
| Experiment Tracking  | MLflow               |
| Containerization     | Docker               |
| CI/CD                | GitHub Actions       |
| Cloud Storage        | AWS S3               |

## Project Structure

```text
smart-waste-sorting/
│
├── ml/
│   ├── notebooks/
│   ├── src/
│   └── models/
│
├── backend/
│   └── app/
│       ├── routes/
│       ├── services/
│       └── main.py
│
├── frontend/
│
├── data/
│   └── raw/
│       ├── .gitignore
│       └── dataset-resized.dvc
│
├── monitoring/
├── infrastructure/
├── docs/
│
├── .dvc/
├── .gitignore
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/im-asmae/smart-waste-sorting
cd smart-waste-sorting
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```powershell
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset using DVC

```bash
dvc pull
```

This retrieves the versioned dataset from the configured remote storage.

### 5. Run the API

```bash
uvicorn backend.app.main:app --reload
```

The API documentation is available at:

`http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Endpoint   | Description                                       |
| ------ | ---------- | ------------------------------------------------- |
| GET    | `/`        | API information                                   |
| GET    | `/health`  | Health check                                      |
| POST   | `/predict` | Predict the waste category from an uploaded image |

The prediction endpoint returns:

- Uploaded filename
- Predicted waste category
- Prediction confidence
- Waste sorting recommendation

## MLOps Workflow

The project aims to implement an end-to-end MLOps workflow:

1. Dataset management and versioning with DVC.
2. Model training and evaluation with PyTorch.
3. Experiment tracking with MLflow.
4. Model serving through FastAPI.
5. User interaction through Streamlit.
6. Containerization using Docker.
7. Automated CI/CD with GitHub Actions.
8. Infrastructure deployment and monitoring.
