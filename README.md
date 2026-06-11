# Predictive Maintenance for Machines

A machine learning project that predicts **machine failure** from sensor readings, trained on the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI ML Repository).

The project includes a training script and a Streamlit web app for interactive predictions.

## Features

- Random Forest classifier for binary failure prediction (no failure vs. failure likely)
- Data preprocessing with label encoding and MinMax scaling
- Streamlit web interface with probability scores and feature importance chart
- Saved model and preprocessing artifacts for deployment

## Project Structure

```
├── main.py                          # Train model and save artifacts
├── app.py                           # Streamlit web app
├── requirements.txt                 # Python dependencies
├── predictive_maintenance_model.pkl # Trained Random Forest model
├── preprocessing_artifacts.pkl      # Label encoder and scaler (for inference)
└── model_artifacts.pkl              # Model + preprocessors (created after retraining)
```

## Dataset

The model uses six input features:

| Feature | Description |
|---------|-------------|
| Type | Product type: L (low), M (medium), H (high) |
| Air temperature | Ambient temperature (Kelvin) |
| Process temperature | Process temperature (Kelvin) |
| Rotational speed | Rotational speed (rpm) |
| Torque | Torque (Nm) |
| Tool wear | Tool wear (minutes) |

**Target:** Machine failure (0 = no failure, 1 = failure)

## Setup

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
```

**Windows (PowerShell):**

```powershell
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Train the model

Downloads the dataset from UCI, preprocesses the data, trains a Random Forest, and saves the outputs:

```bash
python main.py
```

This creates:

- `predictive_maintenance_model.pkl` — trained model only
- `model_artifacts.pkl` — model plus label encoder, scaler, and feature metadata

### Run the web app

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`). Enter machine sensor readings and click **Predict failure risk** to see the result and probability.

The app loads `model_artifacts.pkl` if available; otherwise it uses `predictive_maintenance_model.pkl` with `preprocessing_artifacts.pkl`.

## Model Details

- **Algorithm:** Random Forest Classifier (`n_estimators=100`)
- **Preprocessing:**
  - `LabelEncoder` for product type (L/M/H → numeric)
  - `MinMaxScaler` for numeric features (scaled to [0, 1])
- **Split:** 80% train / 20% test (`random_state=42`)

## Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- ucimlrepo
- streamlit

## License

Dataset source: UCI Machine Learning Repository — AI4I 2020 Predictive Maintenance Dataset.
