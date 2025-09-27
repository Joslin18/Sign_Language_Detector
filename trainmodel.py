# train_model.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pickle

df = pd.read_csv("gesture_data.csv", header=None)
X = df.iloc[:, 1:]  # landmark coords
y = df.iloc[:, 0]   # labels

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Model accuracy:", model.score(X_test, y_test))

# Save model
with open("gesture_model.pkl", "wb") as f:
    pickle.dump(model, f)