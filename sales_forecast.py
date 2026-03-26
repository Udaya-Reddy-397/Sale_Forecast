import os
import tensorflow as tf
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.callbacks import EarlyStopping,ModelCheckpoint

store_sales = pd.read_csv("train.csv")
store_sales=store_sales.drop(['store','item'],axis=1)
#converting date from object datatype to datetime datatype
store_sales['date'] = pd.to_datetime(store_sales['date'])


#converting data to Month period, and then sum the number of items in each month
store_sales['date']=store_sales['date'].dt.to_period("M")
monthly_sales=store_sales.groupby('date').sum().reset_index()

#convert the resulting date to timestamp datatype
monthly_sales['date']=monthly_sales['date'].dt.to_timestamp()


#visualizatin
plt.figure(figsize=(15,5))
plt.plot(monthly_sales['date'],monthly_sales['sales'])
plt.xlabel("Date")
plt.ylabel("Sales")
plt.title("Monthly Customer Sales")


#call the difference on the sales columns to make the sales data sa=tationery
monthly_sales['sales_diff']=monthly_sales['sales'].diff()
monthly_sales=monthly_sales.dropna()


#visualizatin
plt.figure(figsize=(15,5))
plt.plot(monthly_sales['date'],monthly_sales['sales'])
plt.xlabel("Date")
plt.ylabel("Sales")
plt.title("Monthly Customer Sales Difference")


#Dropping off sales and date
supervised_data = monthly_sales.drop(['date','sales'], axis=1)

#preparing the supervised data
for i in range(1,13):
    col_name = 'month_' + str(i)
    supervised_data[col_name]=supervised_data['sales_diff'].shift(i)
supervised_data=supervised_data.dropna().reset_index(drop=True)


#split the date into Train and Test
train_data=supervised_data[:-12]
test_data=supervised_data[-12:]

scaler = MinMaxScaler(feature_range=(-1,1))
scaler.fit(train_data)
train_data = scaler.transform(train_data)
test_data = scaler.transform(test_data)

x_train,y_train = train_data[:,1:],train_data[:,0:1]
x_test,y_test = test_data[:,1:],test_data[:,0:1]
y_train=y_train.ravel()
y_test= y_test.ravel()


#Make prediction data prame to merge the predicted sales prices of all trained algs
sales_dates=monthly_sales['date'][-12:].reset_index(drop=True)
predict_df=pd.DataFrame(sales_dates)

act_sales = monthly_sales['sales'][-13:].to_list()


#To create the linear regression model, and predicted output
lr_model=LinearRegression()
lr_model.fit(x_train,y_train)
lr_pre=lr_model.predict(x_test)

lr_pre=lr_pre.reshape(-1,1)
#This is a set matrix- contains the input featuresof the test date, and also the predicted output
lr_pre_test_set=np.concatenate([lr_pre,x_test],axis=1)
lr_pre_test_set=scaler.inverse_transform(lr_pre_test_set)

result_list=[]
for index in range(min(len(lr_pre_test_set),len(act_sales))):
    result_list.append(lr_pre_test_set[index][0]+act_sales[index])
lr_pre_series=pd.Series(result_list,name="Linear prediction")
predict_df=predict_df.merge(lr_pre_series,left_index=True,right_index=True)
lr_mse=np.sqrt(mean_absolute_error(predict_df['Linear prediction'],monthly_sales['sales'][-12:]))
lr_mae=mean_absolute_error(predict_df['Linear prediction'],monthly_sales['sales'][-12:])
lr_r2=r2_score(predict_df['Linear prediction'],monthly_sales['sales'][-12:])
print("Linear Regression MSE: ",lr_mse)
print("Linear Regression MAE: ",lr_mae)
print("Linear Regression R2: ",lr_r2)



#Visulisation of the prediction against eh actual sales
plt.figure(figsize=(15,5))
#Actual sales
plt.plot(monthly_sales['date'],monthly_sales['sales'])
#predict sales
plt.plot(predict_df['date'],predict_df['Linear prediction'])
plt.title("Customer sales Forecast using LR Model")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend(['Actual Sales','Predicted sales'])
plt.show()
