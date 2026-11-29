# Maintenova – Machine Learning-Based Predictive Maintenance

> **Predict. Prevent. Perform.**

**Problem Statement No. 39 — Predictive Maintenance of Industrial Machinery**  
Mechanical Engineering ML Project | IBM Cloud Lite Edition

---

## Overview

Maintenova is a professional industrial SaaS dashboard for predictive maintenance of industrial machinery. It uses traditional Machine Learning (Gradient Boosting, Random Forest) to classify machine failure types from sensor data, providing real-time predictions and analytics.

**This project uses traditional Machine Learning models (Scikit-learn). It does not use Generative AI or AI chatbots.**

---

## Application Pages

| Page | URL | Description |
|------|-----|-------------|
| Dashboard | `/` | Industrial Monitoring Center with KPI cards and charts |
| Machine Monitoring | `/machines` | Browse 10,000 machine sensor records |
| Failure Prediction | `/predict-page` | Interactive ML prediction form |
| Failure Analytics | `/analytics` | Feature importance, distributions, model metrics |
| Maintenance History | `/history` | Browser-stored prediction records with CSV export |
| IBM Cloud | `/ibm-cloud` | IBM Watson ML + COS integration status |

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| `POST` | `/predict` | JSON prediction from sensor inputs |
| `GET` | `/health` | Application health check |
| `GET` | `/metrics` | Model performance metrics |
| `GET` | `/api/dashboard` | Aggregated dashboard statistics |
| `GET` | `/api/machines` | Paginated machine dataset records |
| `GET` | `/api/analytics` | Analytics data for charts |
| `GET` | `/api/ibm-status` | IBM Cloud service connection status |

---

## Tech Stack

- **Backend**: Python 3.x, Flask
- **ML**: Scikit-learn (GradientBoosting, RandomForest, KNN, LogisticRegression)
- **Model Storage**: Joblib
- **Frontend**: Jinja2 templates, Chart.js 4, custom CSS design system
- **Dataset**: [Kaggle AI4I 2020 Predictive Maintenance Dataset](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020)
- **Cloud**: IBM Watson Machine Learning + IBM Cloud Object Storage (Lite tier)

---

## Model Performance

| Model | Accuracy | F1-Weighted | CV Mean |
|-------|----------|-------------|---------|
| **GradientBoosting** ★ | **98.65%** | **0.9834** | **0.9860** |
| RandomForest | 97.65% | 0.9781 | 0.9719 |
| KNN | 97.30% | 0.9648 | 0.9736 |
| LogisticRegression | 59.75% | 0.7276 | 0.6154 |

Tuned model (SMOTE + GridSearchCV): Accuracy **98.30%**, ROC-AUC **0.9088**

---

## Failure Classification

| Class | Code | Label | Type |
|-------|------|-------|------|
| 0 | — | No Failure | Normal |
| 1 | HDF | Heat Dissipation Failure | Thermal |
| 2 | OSF | Overstrain Failure | Mechanical |
| 3 | PWF | Power Failure | Electrical |
| 4 | TWF | Tool Wear Failure | Wear |
| 5 | RNF | Random Failures | Unclassified |

---

## Setup & Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model (if not already trained)

```bash
python main.py --pipeline train
```

### 3. Start the web application

```bash
python app.py
```

Access at: **http://localhost:5000**

---

## IBM Cloud Setup

Set the following in your `.env` file:

```env
# Watson Machine Learning
IBM_WML_API_KEY=your-api-key
IBM_WML_URL=https://us-south.ml.cloud.ibm.com
IBM_WML_SPACE_ID=your-space-id

# Cloud Object Storage
IBM_COS_API_KEY=your-cos-api-key
IBM_COS_INSTANCE_CRN=crn:v1:bluemix:public:...
IBM_COS_ENDPOINT=https://s3.us-south.cloud-object-storage.appdomain.cloud
IBM_COS_BUCKET_NAME=predictive-maintenance-bucket
```

Deploy model to IBM Watson ML:

```bash
python main.py --pipeline deploy
python main.py --pipeline upload_cos
```

The IBM Cloud setup guide is also available in the app at `/ibm-cloud`.

---

## Project Structure

```
Predictive-Maintenance/
├── app.py                    # Flask web application (all routes + APIs)
├── main.py                   # ML pipeline entry point
├── templates/
│   ├── base.html             # Maintenova base layout + sidebar
│   ├── dashboard.html        # Industrial Monitoring Center
│   ├── machines.html         # Machine Monitoring
│   ├── predict.html          # Failure Prediction
│   ├── analytics.html        # Failure Analytics
│   ├── history.html          # Maintenance History
│   └── ibm_cloud.html        # IBM Cloud Integration
├── static/
│   ├── css/maintenova.css    # Design system CSS
│   └── js/maintenova.js      # Frontend logic
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── evaluate.py
│   └── ibm_watson_ml.py
├── models/
│   ├── best_model.joblib     # Trained GradientBoosting model
│   ├── scaler.joblib         # StandardScaler
│   └── *.joblib              # All trained models
├── data/
│   └── predictive_maintenance.csv
├── outputs/
│   ├── metrics_summary.json
│   ├── evaluation_report.json
│   └── *.png                 # Analysis charts
└── notebooks/
    └── predictive_maintenance_analysis.ipynb
```

---

## Feature Engineering

Derived features added to raw sensor inputs:

| Feature | Formula | Purpose |
|---------|---------|---------|
| `temp_diff` | `proc_temp_k − air_temp_k` | Heat dissipation indicator |
| `power_kw` | `(RPM × Torque × 2π / 60) / 1000` | Mechanical power (kW) |
| `tool_wear_rate` | `tool_wear_min / torque` | Wear per unit torque |
| `speed_torque_ratio` | `RPM / torque` | Power failure risk |

---

*Maintenova v1.0 — Mechanical Engineering ML Project — Problem Statement No. 39*
