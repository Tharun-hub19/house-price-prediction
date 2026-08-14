
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestRegressor

import joblib
df = pd.read_csv("house-price-data.csv")
#print(df.head(20))


#feature engineering
X=["BHK","Area_SqFt","Bathrooms","Balconies","Property_Age_Yrs"]
y="Price_Lakhs_INR"

x_train, x_test, y_train, y_test = train_test_split(df[X],df[y],test_size=0.2,random_state=42)

model=RandomForestRegressor()
result=model.fit(x_train,y_train)

y_pred =model.predict(x_test)
#print(y_pred)

joblib.dump(result,"House-price-prediction-model.joblib")

print("Model saved")

