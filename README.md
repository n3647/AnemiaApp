# AnemiaScreen AI 🩺

> Non-invasive anemia screening via smartphone image analysis
> Science Fair Research Demo — NOT a medical device

---

## ⚡ Quick Start (3 steps)

```bash
# Step 1: Navigate to app folder
cd AnemiaApp

# Step 2: One-click launch (installs everything + trains model + starts app)
python run_app.py
```
Then open **http://localhost:8501** in your browser!

---

## 📱 Access on Your Smartphone

1. Make sure your phone is on the **same WiFi** as your computer
2. Find your computer's IP address:
   - **Mac:** System Preferences → Network → shows IP (e.g., 192.168.1.5)
   - **Windows:** `ipconfig` in terminal → IPv4 Address
3. On your phone's browser, go to: **http://192.168.1.5:8501** (use your actual IP)
4. Done! The app works on any phone browser — no app install needed 📱

---

## 🌐 Deploy FREE Online (Share Anywhere)

Make it accessible from **any phone anywhere** via Streamlit Cloud:

1. Create a free account at [share.streamlit.io](https://share.streamlit.io)
2. Push this folder to a GitHub repository
3. Connect your repo on Streamlit Cloud → click Deploy
4. Get a public URL like: `https://yourname-anemiascreen.streamlit.app`
5. Share this link — anyone can use it from their phone!

---

## 📁 File Structure

```
AnemiaApp/
├── app.py              ← Main Streamlit app (full UI)
├── train_model.py      ← Generates synthetic data + trains model
├── run_app.py          ← One-click setup & launch script
├── requirements.txt    ← Python dependencies
├── model.pkl           ← Trained model (created by train_model.py)
└── README.md           ← This file
```

---

## 🔬 How It Works

```
📸 Photo Upload
      ↓
🖼️  Preprocess (resize, crop ROI)
      ↓
🎨  Extract 15 Color Features
    RGB → R, G, B, R/G ratio, R/B ratio
    L*a*b* → L*, a* (KEY), b*
    HSV → Saturation
    YCrCb → Cr (red chrominance)
    Custom → Pallor index, red fraction, std dev
      ↓
🤖  Random Forest Model predicts Hgb
      ↓
📊  Display result + risk level
```

---

## ⚠️ Important Limitations

- Current model trained on **SYNTHETIC data** (not real patients)
- For real accuracy, collect clinical data via a clinic study
- NOT FDA approved — research and education only
- Always consult a physician for actual medical diagnosis

---

## 🏆 Science Fair Context

This app is part of a state-level science fair project on:
**"Non-Invasive Anemia Detection Using Smartphone Computer Vision & Machine Learning"**

Inspired by research from:
- Mannino et al., *JAMA Internal Medicine* (2018) — AUC 0.91
- HemaApp by University of Washington (2016)
- Mithra et al., *Biomedical Signal Processing* (2020)

---

*Built with Python • Streamlit • OpenCV • scikit-learn*
*Science Fair Demo — June 2026*
