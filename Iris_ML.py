import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("IRIS.csv")

# Create a X and y 

X = df.drop(["species"], axis=1)
y = df["species"]

# Split the Dataset into Train and Test

X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y , 
    test_size=0.2, 
    random_state=42)

# Train Model 

model = RandomForestClassifier()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

# Accuarcy of Model

accuracy = accuracy_score(y_test, predictions)
print(accuracy)



