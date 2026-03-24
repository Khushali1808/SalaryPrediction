import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

data = {
    "experience": [1, 2, 3, 4, 5],
    "Salary": [20000, 30000, 40000, 50000, 60000]
}

df = pd.DataFrame(data)

x = df[['experience']]   # double brackets
y = df['Salary']         # single bracket is fine for target

model = LinearRegression()
model.fit(x, y)

pickle.dump(model, open("model.pkl", "wb"))
