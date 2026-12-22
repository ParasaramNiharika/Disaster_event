# 🌪️ Major Disaster Prediction Using Artificial Neural Network (ANN)

## 📌 Project Overview

This project uses an Artificial Neural Network (ANN) to predict whether a disaster event is a **Major Disaster** or **Not a Major Disaster** based on disaster-related information.

The model is trained using the Synthetic Disaster Events 2025 dataset and deployed as an interactive web application using Streamlit.

## 🎯 Project Objectives

- Analyze disaster-related information.
- Predict major disaster events using an ANN model.
- Apply data preprocessing and feature engineering.
- Optimize model performance.
- Develop an interactive web application for disaster prediction.

## 📂 Project Structure

```text
Disaster_events/
│
├── app.py
├── model.keras
├── preprocessor.pkl
├── README.md
│
└── synthetic_disaster_events_2025(1).xls
```

## 📊 Dataset Information

**Dataset:** Synthetic Disaster Events 2025

Important features include:

- Event ID
- Date
- Disaster Type
- Location
- Latitude
- Longitude
- Severity Level
- Affected Population
- Estimated Economic Loss (USD)
- Response Time (Hours)
- Aid Provided
- Infrastructure Damage Index

**Target Variable:** `is_major_disaster`

- `1` – Major Disaster
- `0` – Not a Major Disaster

## 🛠️ Technologies Used

- Python
- Google Colab
- TensorFlow / Keras
- Artificial Neural Network (ANN)
- Pandas
- NumPy
- Scikit-learn
- Optuna
- Streamlit
- Pickle

## 🧠 Model Development

The ANN model development process includes:

1. Data loading and exploration.
2. Data cleaning and preprocessing.
3. Handling categorical and numerical features.
4. Feature scaling and encoding.
5. Train-test splitting.
6. Handling class imbalance, if required.
7. ANN model construction.
8. Hyperparameter tuning using Optuna.
9. Model training and evaluation.
10. Saving the trained model and preprocessor.

## 💾 Model Saving

The trained model and preprocessing object are saved as:

- `model.keras` – Trained ANN model.
- `preprocessor.pkl` – Fitted preprocessing pipeline.

These files are loaded by the Streamlit application to generate predictions.

## 🚀 Installation and Execution

### 1. Clone or download the project

Open the project folder in VS Code.

### 2. Create a virtual environment

```bash
python -m venv disaster_env
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\disaster_env\Scripts\Activate.ps1
```

### 4. Install required packages

```bash
pip install streamlit tensorflow pandas numpy scikit-learn
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your web browser.

## 🌐 Streamlit Application Features

- User-friendly interface.
- Disaster information input form.
- Major disaster probability prediction.
- Adjustable decision threshold.
- Prediction result display.
- Computed feature summary.

## 📈 Expected Output

The application predicts one of the following:

- **Major Disaster:** The model predicts that the event is a major disaster.
- **Not a Major Disaster:** The model predicts that the event is not a major disaster.

The application also displays the predicted probability.

## ⚠️ Disclaimer

This project is developed for educational and research purposes using a synthetic dataset. Predictions should not be used as the sole basis for real-world emergency response or disaster management decisions.

## 👩‍💻 Project Information

**Project Title:** Major Disaster Prediction Using ANN

**Domain:** Machine Learning / Deep Learning

**Deployment:** Streamlit Web Application
