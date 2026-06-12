# Capstone Project: Sales Forecasting

* **Author**: Tanish Kuppan
* **Enrollment Number**: 24CS002925

## Overview
This project focuses on predicting store sales using the Rossmann Store Sales dataset from Kaggle. The analysis and modeling are performed primarily on the train.csv dataset. The project encompasses data preprocessing, exploratory data analysis, and the training of multiple machine learning models to identify the most accurate sales predictor.

## Data Preprocessing
To prepare the train.csv data for machine learning algorithms, several preprocessing steps were executed:
* Converted the `Date` column to datetime objects to extract `Year`, `Month`, and `Day` features, subsequently dropping the original `Date` column.
* Applied `LabelEncoder` to the categorical `StateHoliday` column to convert it into a numerical format.
* Separated the target variable (`Sales`) from the feature set (`X`).
* Split the dataset into training (80%) and testing (20%) sets using a random state of 43, resulting in 813,767 training samples and 203,442 testing samples.
* Scaled the feature variables using `StandardScaler`.

## Modeling & Performance
Two distinct machine learning algorithms were trained and evaluated using Root Mean Squared Error (RMSE) and R-squared metrics:

* **Linear Regression**
    * RMSE: 1463.17
    * R-squared: 0.8550

* **Random Forest Regressor**
    * Configured with 10 estimators, a maximum depth of 8, and evaluated using 50% of the features per split (`max_features=0.5`).
    * RMSE: 1325.71
    * R-squared: 0.8810

## Conclusion
The **Random Forest** model outperformed the Linear Regression model, making it the best-performing algorithm for this forecasting task with an R-squared score of 0.8810. 

## Saved Artifacts
For future inference and deployment, the project exports two key components using `joblib`:
* `train.pkl`: The trained Random Forest model.
* `scaler.pkl`: The fitted StandardScaler used for feature normalization.
