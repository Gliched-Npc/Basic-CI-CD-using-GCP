"""_summary_"""
import joblib
import numpy as np

from fastapi import FastAPI
from pydantic import BaseModel


app=FastAPI()
model=joblib.load('model/model.joblib')

class CancerModel(BaseModel):
    """Getting the values for prediction"""
    features:list[float]

@app.get('/')
def root():
    """Health checkup"""
    return {'Health':'OK'}

@app.post('/predict')
def prediction(data:CancerModel):
    """
    Docstring for prediction

    :param data: Description
    :type data: CancerModel
    """
    x=np.array([data.features])
    pred=int(model.predict(x)[0])
    return {
        'class_index':pred
    }
