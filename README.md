# BantayDose ML API

A machine learning API for **BantayDose**, a shared medication coordination platform designed to help family caregivers monitor medication schedules and identify dose records that may remain unconfirmed.

The API uses a trained Decision Tree Classifier to estimate whether a scheduled medication dose may become unconfirmed based on scheduling information and historical caregiver activity.

## Overview

BantayDose aims to make medication coordination easier by allowing multiple caregivers to coordinate responsibilities and record medication administration.

This ML component provides an additional layer of predictive monitoring by identifying dose records that may need attention.

### Key Features

- Decision Tree classification model.
- Predictive monitoring of potentially unconfirmed medication doses.
- Probability estimates for the unconfirmed class.
- REST API built with FastAPI.
- Input validation using Pydantic.
- Pre-trained model loaded using Joblib.
- Interactive API documentation through Swagger UI.

## Machine Learning

### Algorithm

**Decision Tree Classifier**

The model was developed using Scikit-learn.

### Input Features

| Feature                       | Description                                                          |
| ----------------------------- | -------------------------------------------------------------------- |
| `scheduled_hour`              | Scheduled hour of medication (0–23).                                 |
| `day_of_week`                 | Day of the week (0–6).                                               |
| `is_claimed`                  | Whether a caregiver has claimed responsibility for the dose.         |
| `caregiver_completion_rate`   | Historical caregiver completion rate.                                |
| `caregiver_unconfirmed_count` | Historical count of unconfirmed doses associated with the caregiver. |
| `caregiver_avg_delay`         | Average caregiver confirmation delay.                                |

### Prediction Output

The model produces two possible classifications:

| Class | Meaning                       |
| ----- | ----------------------------- |
| `0`   | Not predicted as unconfirmed. |
| `1`   | Potentially unconfirmed.      |

It also returns an estimated probability for class `1`.

**Important:** A prediction of class `0` does not mean that medication was administered. Actual medication status must always come from caregiver confirmation within the BantayDose application.

### Model Configuration

```python
DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    min_samples_split=20,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42
)
```

### Dataset

The model was trained using a synthetic medication dose dataset.

The dataset is intended for demonstration and experimentation. Its patterns do not establish real-world caregiver behavior or clinically validated medication risks.

## API Documentation

### Base URL

Local development:

```text
http://127.0.0.1:8000
```

### Endpoints

| Method | Endpoint   | Description                                            |
| ------ | ---------- | ------------------------------------------------------ |
| GET    | `/`        | Checks whether the API is running.                     |
| POST   | `/predict` | Predicts whether a dose record may remain unconfirmed. |
| GET    | `/docs`    | Opens interactive Swagger API documentation.           |

### Example Prediction Request

`POST /predict`

```json
{
  "scheduled_hour": 7,
  "day_of_week": 2,
  "is_claimed": true,
  "caregiver_completion_rate": 0.75,
  "caregiver_unconfirmed_count": 3,
  "caregiver_avg_delay": 12.5
}
```

### Example Response

```json
{
  "prediction": 1,
  "label": "potentially_unconfirmed",
  "unconfirmed_probability": 0.7231
}
```

The probability shown is illustrative. Actual results depend on the loaded model and input features.

## Project Structure

```text
bantaydose_ml/
├── api/
│   ├── __init__.py
│   └── main.py
├── data/
│   └── medication_dose_dataset.csv
├── models/
│   └── bantaydose_model.pkl
├── decision_tree.png
├── ml_notebook.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Local Development

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd bantaydose_ml
```

### 2. Install dependencies

It is recommended to use a Python environment with the required dependencies.

```bash
pip install -r requirements.txt
```

### 3. Run the API

From the repository root:

```bash
uvicorn api.main:app --reload
```

### 4. Access the API

Open the following URLs:

- API root: http://127.0.0.1:8000/
- Swagger documentation: http://127.0.0.1:8000/docs

You can test the `/predict` endpoint directly through Swagger UI.

## Deployment

The API can be deployed as a Python web service using [Render](https://render.com/).

Suggested configuration:

| Setting       | Value                                              |
| ------------- | -------------------------------------------------- |
| Runtime       | Python 3                                           |
| Build Command | `pip install -r requirements.txt`                  |
| Start Command | `uvicorn api.main:app --host 0.0.0.0 --port $PORT` |

The trained model artifact must be included in the repository so the API can load it during startup.

## Technology Stack

- **Python** – Primary programming language.
- **Pandas** – Data manipulation.
- **Scikit-learn** – Machine learning model.
- **Joblib** – Model serialization and loading.
- **FastAPI** – REST API framework.
- **Pydantic** – Request validation.
- **Uvicorn** – ASGI server.

## Limitations

- The training dataset is synthetic.
- Predictions are estimates based on learned dataset patterns.
- Model probabilities are not necessarily calibrated real-world risk probabilities.
- The model cannot verify whether medication was actually taken.
- Caregiver confirmation remains the source of truth for actual dose status.

This project is a hackathon prototype and is not intended to replace professional medical judgment or medication management systems.

---

**BantayDose — Every dose. Every caregiver. In sync.**
