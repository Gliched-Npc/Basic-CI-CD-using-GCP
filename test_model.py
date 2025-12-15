"""Unit test"""
import os 

def test_model():
    """Checks if Model Exists """
    assert os.path.exists('model/model.joblib'),'Model is missing'