# Machine-Learning-End-To-End-PlayTennis-ML-Project

# 🎾 PlayTennis: End-to-End Machine Learning Web Application
This project contains a complete machine learning project that predicts whether it's a good day to play tennis based on weather conditions. It transitions from a Jupyter Notebook exploratory phase to a Flask-powered web application.

# 🚀 Overview
The project uses the classic "PlayTennis" dataset to build a classification model. The goal was to process categorical weather data and provide a user-friendly interface for real-time predictions.

# 🛠️ Tech Stack
Machine Learning: Python, Scikit-Learn, Pandas, NumPy.
Models: Logistic Regression & Decision Tree Classifiers.
Deployment: Flask (Web Framework).
Frontend: HTML5 & CSS3 with a modern, responsive design.
Data Processing: One-Hot Encoding, Ordinal Encoding, and Feature Scaling (StandardScaler).

# 📂 Project Structure
EDA.ipynb: Data cleaning, Exploratory Data Analysis, and model training.
application.py: The Flask backend that loads the pickled models and handles user requests.
Models/: Contains serialized .pkl files for the trained model and the scaler.
templates/: HTML files for the web interface.

# 📊 Model Performance
The models were evaluated using a train-test split strategy.
Logistic Regression: Achieved an accuracy of ~80% on initial testing.
Decision Tree: Visualized using plot_tree to understand the hierarchical decision logic.














