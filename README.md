# 🩺 Disease Prediction System

A Machine Learning web application developed using **Python**, **Scikit-learn**, and **Streamlit** to predict the likelihood of diabetes based on medical information provided by the user.

## 📌 Project Overview

This project uses the **Pima Indians Diabetes Dataset** to train multiple machine learning models and predicts whether a patient is at a high or low risk of diabetes. The best-performing model is saved and integrated into a user-friendly Streamlit web application.

## ✨ Features

* Predicts diabetes risk using patient medical data.
* Trained using multiple machine learning algorithms.
* Interactive web interface built with Streamlit.
* Displays prediction confidence.
* Saves the trained model for future use.
* Easy to use and beginner-friendly.

## 🛠 Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Joblib

## 📂 Project Structure

```
CodeAlpha_Disease_Prediction/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── dataset/
│   └── diabetes.csv
├── model/
│   └── disease_model.pkl
└── screenshots/
```

## 📊 Machine Learning Models

The following models were trained and compared:

* Logistic Regression
* Decision Tree Classifier
* Random Forest Classifier

The best-performing model was saved as:

```
model/disease_model.pkl
```

## 🚀 Installation

1. Clone the repository:

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/CodeAlpha_Disease_Prediction.git
```

2. Navigate to the project folder:

```bash
cd CodeAlpha_Disease_Prediction
```

3. Install the required packages:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Then open the local URL displayed in the terminal (usually `http://localhost:8501`).

## 📈 Sample Prediction

**Input**

* Pregnancies: 1
* Glucose: 120
* Blood Pressure: 70
* Skin Thickness: 20
* Insulin: 79
* BMI: 25
* Diabetes Pedigree Function: 0.50
* Age: 30

**Output**

* Prediction: Low Risk of Diabetes
* Confidence: 94%

## 📸 Screenshots

Add screenshots of the application inside the `screenshots/` folder and display them here.

## 📚 Dataset

* Pima Indians Diabetes Dataset

## 👨‍💻 Developed By

**B.N. Sandhya**

CodeAlpha Machine Learning Internship Project
