"""Model Training and saving"""
import os
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier


X,y=load_breast_cancer(return_X_y=True)
model=RandomForestClassifier()

model.fit(X,y)

os.makedirs('model',exist_ok=True)
joblib.dump(model,'model/model.joblib')
