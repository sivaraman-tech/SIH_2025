# Bharat Pashudhan AI

**Image-assisted cattle analysis and productivity prediction**  
Smart India Hackathon 2025 project

Bharat Pashudhan AI is a prototype intended to support cattle data analysis by combining an uploaded cattle image with basic animal information. The repository contains a Flask-based web interface, a YOLOv8-based cow image detector, and a multi-task machine-learning pipeline for estimating selected cattle attributes.

> **Project status:** Prototype / hackathon project. Model outputs should be treated as experimental estimates, not veterinary, breeding, or financial advice. Validate predictions against reliable field data before using them in real decisions.

---

## Project objectives

The project explores prediction of four cattle-related attributes:

- **Longevity:** estimated productive lifespan.
- **Milk productivity:** estimated milk production.
- **Reproductive efficiency:** estimated reproductive performance.
- **Elite dam classification:** a binary classification with an associated probability.

The multi-task pipeline also calculates an **ATP score** from the model outputs. The score is a project-defined composite and should not be interpreted as a standardized livestock-industry metric.

## Current repository structure

The application and project assets are currently stored inside `SIH_2025-main/`.

```text
SIH_2025/
└── SIH_2025-main/
    ├── cow_classifier.py
    ├── multi_task_atc_pipeline.py
    ├── server.py
    ├── requirements.txt
    ├── yolov8n.pt
    ├── data/
    │   ├── cow_data.csv
    │   └── cow_data2.csv
    ├── models/
    │   ├── elite_dam_model.pkl
    │   ├── longevity_model.pkl
    │   ├── milk_productivity_model.pkl
    │   └── reproductive_efficiency_model.pkl
    ├── templates/
    │   ├── index.html
    │   └── predict.html
    ├── static/
    │   ├── css/
    │   ├── images/
    │   └── uploads/
    ├── uploads/
    └── flagged/
```

The repository also contains Python bytecode under `__pycache__/` and image assets used by the prototype.

## Technology stack

| Area | Technology |
|---|---|
| Programming language | Python |
| Web application | Flask |
| Object detection | Ultralytics YOLOv8 |
| Machine learning | scikit-learn |
| Data processing | NumPy, pandas |
| Model persistence | joblib |
| Image processing | Pillow |
| Optional image features | TensorFlow / Keras with ResNet50 |
| Front end | HTML, Bootstrap 5 |

## Dataset

The current tabular dataset is `SIH_2025-main/data/cow_data.csv`. It includes the following columns:

| Feature | Description |
|---|---|
| `age` | Cattle age |
| `body_weight` | Body weight |
| `height_at_withers` | Height at the withers |
| `body_length` | Body length |
| `chest_width` | Chest width |
| `parity` | Number of calvings |
| `historical_milk_yield` | Historical milk yield |
| `longevity` | Longevity target |
| `milk_productivity` | Milk productivity target |
| `reproductive_efficiency` | Reproductive efficiency target |
| `elite_dam` | Elite-dam target label |

**Dataset note:** The checked-in CSV is a small sample and should not be assumed to represent a validated or sufficiently large training dataset. The pipeline can generate a synthetic dataset when its configured CSV path is missing. Synthetic data is useful for exercising a workflow, but it cannot establish real-world model accuracy.

## Model pipeline

The multi-task pipeline in `multi_task_atc_pipeline.py` is designed to:

1. Load a CSV dataset and impute missing numeric values using the median.
2. Use tabular cattle measurements as model inputs.
3. Train separate Random Forest models for longevity, milk productivity, reproductive efficiency, and elite-dam classification.
4. Save the trained models under `models/`.
5. Accept optional image input and derive image-related features where the required image libraries and model weights are available.
6. Produce model outputs and, when all required outputs are present, calculate the ATP composite score.

The separate `cow_classifier.py` module uses the included `yolov8n.pt` weights to check whether an image contains a detected COCO `cow` class. Its `predict_cow()` function currently returns randomized placeholder values; it is **not** the trained multi-task prediction pipeline.

## Setup

The project is Python-based. The commands below are a starting point; use a virtual environment so the dependencies do not affect other Python projects.

```bash
cd SIH_2025-main

# Create a virtual environment
python -m venv .venv

# Activate it on Windows
.venv\Scripts\activate

# Or activate it on Linux / macOS
source .venv/bin/activate

# Install the listed dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Some entries in the existing `requirements.txt` may not be installable package names (for example, standard-library module names). Dependency installation may therefore require a curated requirements file in a future code-maintenance change. TensorFlow and its supported Python versions can also require environment-specific installation choices.

## Running the web application

The Flask entry point is `server.py`:

```bash
python server.py
```

The current web application code is an in-progress prototype. Before expecting an end-to-end upload-and-predict workflow, the route, HTML form action and field names, image-validation implementation, and prediction function need to be aligned. The README documents the checked-in implementation; it does not claim that the web workflow has been fully tested.

## Training the multi-task models

The pipeline has a command-line training mode:

```bash
python multi_task_atc_pipeline.py train --csv data/cow_data.csv
```

Run this command from `SIH_2025-main/`. It trains the available tabular targets and writes model files into `models/`.

## Running a tabular prediction

After the model files have been trained, use:

```bash
python multi_task_atc_pipeline.py predict \
  --age 5 \
  --body_weight 450 \
  --parity 2 \
  --historical_milk_yield 3500
```

To include an image, add:

```bash
--image path/to/cattle-image.jpg
```

The image pipeline depends on the optional image dependencies and compatible model weights. The current code includes fallback/default image measurements in some paths; do not assume that image-derived measurements are calibrated or clinically accurate.

## Important limitations

- The standalone `cow_classifier.py` prediction function generates random placeholder outputs.
- The multi-task training script may create synthetic sample data if the configured dataset file is absent.
- The checked-in sample dataset is small; robust generalization has not been demonstrated.
- Image landmark positions and pixel-to-centimetre calibration are currently heuristic/configuration-based, not a validated measurement system.
- The Flask form and server routes/field names are not currently consistent.
- The checked-in requirements file includes entries that are not standard pip-installable dependencies.
- No benchmark metrics, independent test-set results, or field validation evidence are documented in this repository.

## Future improvements

- Align the Flask routes, form field names, and prediction backend.
- Replace placeholder outputs with the trained and evaluated prediction pipeline.
- Curate and document a representative, properly labelled cattle dataset.
- Add reproducible train/validation/test splits and task-appropriate evaluation metrics.
- Validate image detection and measurement using calibrated images and ground-truth annotations.
- Add input validation, upload-size limits, safer secret management, and production deployment configuration.
- Add automated tests and document reproducible environment versions.

## Disclaimer

This repository is an educational and hackathon prototype. It is not a substitute for veterinary examination, professional livestock assessment, or validated breeding decisions. Predictions may be inaccurate, particularly when using synthetic or limited training data.

## Repository

[View the source code on GitHub](https://github.com/sivaraman-tech/SIH_2025)
