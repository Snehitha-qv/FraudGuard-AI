FraudGuard AI — Bank Fraud Detection System

FraudGuard AI is a machine learning-based web application designed to analyse financial transactions and identify potentially fraudulent activity.

The project uses an XGBoost classification model integrated with a Flask web application. It provides transaction risk predictions, model performance information, and explainability through SHAP.

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Features

Machine learning-based transaction fraud prediction.
XGBoost classification model.
Interactive web dashboard.
Transaction risk assessment.
SHAP-based model explainability.
REST API for transaction predictions.
Input validation and error handling.
Model performance statistics.

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Technologies Used

Technology	Purpose
Python	Backend and machine learning
Flask	Web application and API
XGBoost	Fraud classification
Pandas	Data processing
NumPy	Numerical operations
Scikit_learn	Model evaluation
SHAP	Model explainability
Joblib	Model persistence
HTML, CSS. JavaScript	Frontend development

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Project Structure

FraudGuard-AI/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
├── start_fraudguard.bat
│
├── data/
├── models/
├── static/
└── templates/

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Transaction Features

The model analyses the following transaction-related features:

Transaction amount
Transaction hour
Day of the week
Transaction type
Merchant category
Country
Device risk score
IP risk score
Account age
Number of transactions in the last 24 hours

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Machine Learning Model

The project uses an XGBoost classifier trained on a synthetic transaction dataset.

The dataset contains approximately 37,399 transactions, with a fraud rate of approximately 2.14%.

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Model Evaluation

The latest recorded evaluation results are:

Metric	Result
ROC-AUC	0.6745
PR-AUC	0.0497
Recall	10.83%
Precision	6.05%
False Positive Rate	3.68%
F1 Score	0.0776
Classification Threshold	0.50


**Note:** These results are from an educational prototype trained on synthetic data. The model has limited fraud-detection performance and is not suitable for real-world banking decisions without further development, testing, and validation.

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Installation and Setup

1. Clone the repository
	git clone https://github.com/Snehitha-qv/FraudGuard-AI.git
	cd FraudGuard-AI


2. Install dependencies
	pip install -r requirements.txt


3. Run the application
	python app.py


4. Open the website
	Visit:
		htp://127.0.0.1:5000


On Windows, you can also double-click `start\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\_fraudguard.bat` to launch the application.

**Important:** The trained model files inside the `models/` folder are required to run predictions. This repository should include those files.

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

API Endpoints

Endpoint	Method	Description
/	GET	Opens the web application
/api/health	GET	Checks application and model status
/api/stats	GET	Returns model and dataset statistics
/api/predict	POST	Predicts transaction fraud risk

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Dataset Information

This project uses synthetically generated transaction data for educational and experimental purposes.

The dataset does not represent actual bank customer transactions or real banking records.

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Future Improvements

- Train and evaluate the model using more realistic, representative datasets.
- Improve fraud recall while controlling false positives.
- Explore additional machine learning algorithms.
- Improve model generalisation and performance.
- Deploy the application to a cloud platform.
- Add monitoring and model retraining capabilities.

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Project Purpose

This project was developed as part of an internship training project to explore machine learning, fraud detection, model evaluation, explainable AI, and web application development.

------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


Developer

Snehitha

GitHub: https://github.com/Snehitha-qv

-----

*FraudGuard AI — Exploring Machine Learning for Financial Transaction Security.*