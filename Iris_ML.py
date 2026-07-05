import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("IRIS.csv")

# Create a X and y 

X = df.drop(["species"], axis=1)
y = df["species"]
print(X)


