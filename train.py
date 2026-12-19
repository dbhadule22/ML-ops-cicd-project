import pandas as pd
import joblib #automatically saves the model we have made
from sklearn.linear_model import LinearRegression


df = pd.read_csv("data.csv")

x = df[['hours']]
y = df['marks']

model = LinearRegression()

model.fit(x,y)

#joblib is used to SAVE MODEL
joblib.dump(model,"model.pkl")

print("Model trained successfully")