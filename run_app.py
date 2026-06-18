#!/usr/bin/env python3
"""
run_app.py
==========
One-click launcher: installs dependencies, trains model, starts app.
Just run:  python run_app.py
"""
import subprocess, sys, os

APP_DIR = os.path.dirname(os.path.abspath(__file__))

def run(cmd, **kwargs):
    print(f"\n>>> {' '.join(cmd)}")
    result = subprocess.run(cmd, **kwargs)
    if result.returncode != 0:
        print(f"ERROR: Command failed with code {result.returncode}")
        sys.exit(1)

print("=" * 60)
print("  AnemiaScreen AI — Auto Setup & Launch")
print("=" * 60)

# Step 1: Install requirements
print("\n[1/3] Installing requirements...")
run([sys.executable, "-m", "pip", "install", "-r",
     os.path.join(APP_DIR, "requirements.txt"), "-q"])
print("      ✅ Dependencies installed")

# Step 2: Train model if not exists
model_path = os.path.join(APP_DIR, "model.pkl")
if not os.path.exists(model_path):
    print("\n[2/3] Training demo model (first run only)...")
    run([sys.executable, os.path.join(APP_DIR, "train_model.py")])
else:
    print("\n[2/3] Model already exists — skipping training ✅")

# Step 3: Launch Streamlit
print("\n[3/3] Launching AnemiaScreen AI...")
print("\n  📱 Open on your smartphone:")
print("     1. Connect phone to same WiFi as this computer")
print("     2. Open browser on phone")
print("     3. Go to: http://[YOUR_COMPUTER_IP]:8501")
print("     4. Find your IP: System Preferences > Network\n")
print("  💻 Opens automatically in your browser at:")
print("     http://localhost:8501\n")
print("  Press Ctrl+C to stop the app\n")
print("=" * 60)

run(["streamlit", "run",
     os.path.join(APP_DIR, "app.py"),
     "--server.port=8501",
     "--server.address=0.0.0.0",        # Allow phone access on local network
     "--server.headless=false",
     "--browser.gatherUsageStats=false",
     "--theme.base=dark",
     "--theme.primaryColor=#e74c3c",
     "--theme.backgroundColor=#0f1117",
     "--theme.secondaryBackgroundColor=#1a1a2e",
     "--theme.textColor=#ffffff",
     ])
