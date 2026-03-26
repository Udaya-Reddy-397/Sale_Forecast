## Sale Forecast

 Overview:
Sale Forecast is a time series forecasting project that predicts future sales using Machine Learning and Deep Learning techniques. The project transforms raw sales
data into a supervised learning problem and applies multiple models to capture trends and patterns.
 Features:
-  Time series aggregation (daily → monthly)
-  Data transformation using differencing
-  Lag feature creation (previous 12 months)
-  Multiple models implemented:
- Linear Regression
- Random Forest
- XGBoost
- LSTM (Deep Learning)
-  Visualization of actual vs predicted sales
-  Performance evaluation using standard metrics

 Dataset:

The dataset ("train.csv") includes:

- Date
- Store ID
- Item ID
- Sales

Data Processing Steps:

- Remove unnecessary columns ("store", "item")
- Convert date column to datetime format
- Aggregate sales data monthly
- Apply differencing to make data stationary
- Create lag features for past 12 months

 Installation:

git clone https://github.com/Udaya-Reddy-397/sale-forecast.git
cd sale-forecast
pip install -r requirements.txt

 Requirements:

- Python 3.x
- pandas
- numpy
- matplotlib
- scikit-learn
- xgboost
- tensorflow / keras

 Models Used:

🔹 Linear Regression

- Baseline model
- Fast and simple
- Limited in capturing seasonality

🔹 Random Forest

- Handles non-linear relationships
- Reduces overfitting with ensemble learning

🔹 XGBoost

- Powerful gradient boosting algorithm
- High performance on structured datasets

🔹 LSTM

- Deep learning model for sequential data
- Captures temporal dependencies effectively
- 
 Evaluation Metrics:

- MAE (Mean Absolute Error) → Average error
- RMSE (Root Mean Squared Error) → Penalizes large errors
- R² Score → Measures model accuracy

Results:

- Linear Regression shows weaker performance due to inability to capture seasonality
- Tree-based models (Random Forest, XGBoost) improve predictions
- LSTM provides better results by learning time dependencies


 Visualization:

The project includes graphs comparing:

- Actual Sales 
- Predicted Sales 

This helps in understanding model performance visually.

 Key Learnings:

- Time series forecasting requires proper preprocessing
- Feature engineering plays a crucial role
- Linear models are not suitable for complex seasonal data
- Advanced models significantly improve accuracy

 Future Improvements:

- Implement ARIMA / SARIMA / Prophet models
- Hyperparameter tuning
- Time series cross-validation
- Deploy as a web app or API

 Contributing:

Contributions are welcome! Feel free to fork the repository and submit pull requests.


 License:

This project is open-source and available under the MIT License.

