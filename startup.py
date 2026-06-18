"""
Streamlit Cloud startup script.
This runs BEFORE app.py to ensure model.pkl exists.
Streamlit Cloud calls this automatically.
"""
import os
import subprocess
import sys

# If model doesn't exist, train it first
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
if not os.path.exists(model_path):
    print("model.pkl not found — training now...")
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "train_model.py")])
    print("Model ready!")
