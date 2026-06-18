"""
train_model.py
==============
Generates a synthetic training dataset and trains the demo ML model.
Run this ONCE before starting the app:

    python train_model.py

This creates model.pkl which app.py loads automatically.
"""

import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error

print("=" * 55)
print("  AnemiaScreen AI — Model Trainer")
print("  Generating synthetic dataset & training model...")
print("=" * 55)

np.random.seed(42)

# ── STEP 1: Generate Synthetic Dataset ───────────────────────
print("\n[1/4] Generating synthetic patient data...")

N_NORMAL = 80    # Normal Hgb participants
N_ANEMIA = 40    # Anemic participants
N = N_NORMAL + N_ANEMIA

# Hemoglobin values — bimodal distribution
hgb_normal = np.random.normal(13.8, 1.4, N_NORMAL).clip(12.0, 18.0)
hgb_anemia = np.random.normal(9.2,  1.3, N_ANEMIA).clip(4.5, 11.9)
hgb = np.concatenate([hgb_normal, hgb_anemia])
np.random.shuffle(hgb)

# Helper: create correlated feature
def feat(hgb, slope, intercept, noise_sd, lo, hi):
    signal = slope * hgb + intercept
    noisy  = signal + np.random.normal(0, noise_sd, len(hgb))
    return np.clip(noisy, lo, hi)

# Generate 15 correlated color features
# Higher Hgb → more red → lower pallor, higher a*, higher R values
df = pd.DataFrame({
    'hemoglobin_gdl': np.round(hgb, 1),
    'anemia':         (hgb < 12.0).astype(int),
    # RGB
    'R':          feat(hgb,  5.2, 138, 10,  130, 225),
    'G':          feat(hgb, -2.8, 175,  9,  100, 175),
    'B':          feat(hgb, -2.1, 168,  8,   95, 170),
    'RG_ratio':   feat(hgb,  0.06, 0.98, 0.12, 0.80, 2.00),
    'RB_ratio':   feat(hgb,  0.07, 0.90, 0.13, 0.80, 2.10),
    # L*a*b*
    'L_star':     feat(hgb, -3.5, 210,  9,  100, 220),   # paler = higher L*
    'a_star':     feat(hgb,  2.1,  75,  6,   55, 155),   # KEY feature
    'b_star':     feat(hgb,  0.8,  95,  5,   80, 135),
    # HSV
    'Sat':        feat(hgb,  5.5, 105, 12,   40, 210),   # saturation drops
    # YCrCb
    'Cr':         feat(hgb,  3.8, 125,  8,  110, 200),
    # Custom
    'pallor':     feat(hgb, -0.045, 1.48, 0.09, 0.50, 1.05),
    'R_std':      feat(hgb,  0.5,  28,   4,   15,  55),
    'a_std':      feat(hgb,  0.3,  18,   3,   10,  38),
    'brightness': feat(hgb,  0.8, 148,   8,  110, 190),
    'red_frac':   feat(hgb,  0.008, 0.32, 0.02, 0.24, 0.46),
})

print(f"   Generated {N} participants ({N_ANEMIA} anemia, {N_NORMAL} normal)")

# Validate correlations
print("\n   Feature correlations with hemoglobin (should be > 0.55):")
feat_cols = ['R','G','B','RG_ratio','RB_ratio','L_star','a_star','b_star',
             'Sat','pallor','Cr','R_std','a_std','brightness','red_frac']
for col in ['a_star','RG_ratio','Sat','pallor','R']:
    r = np.corrcoef(df['hemoglobin_gdl'], df[col])[0,1]
    print(f"   {col:12s}: r = {r:.3f}  {'✓' if abs(r) > 0.55 else '⚠'}")

# ── STEP 2: Prepare Data ──────────────────────────────────────
print("\n[2/4] Preparing training data...")
X = df[feat_cols].values
y_reg = df['hemoglobin_gdl'].values
y_clf = df['anemia'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── STEP 3: Train & Evaluate ──────────────────────────────────
print("\n[3/4] Training models with 10-fold cross-validation...")
kf = KFold(n_splits=10, shuffle=True, random_state=42)

# Regression model
reg = RandomForestRegressor(n_estimators=300, max_depth=8,
                            min_samples_leaf=2, random_state=42)
mae_scores = -cross_val_score(reg, X_scaled, y_reg, cv=kf,
                               scoring='neg_mean_absolute_error')
r2_scores  =  cross_val_score(reg, X_scaled, y_reg, cv=kf, scoring='r2')
print(f"\n   Regression (Hemoglobin prediction):")
print(f"   MAE:  {mae_scores.mean():.3f} +/- {mae_scores.std():.3f} g/dL")
print(f"   R2:   {r2_scores.mean():.3f} +/- {r2_scores.std():.3f}")

# Classifier
clf = RandomForestClassifier(n_estimators=300, max_depth=8,
                              min_samples_leaf=2, random_state=42)
auc_scores = cross_val_score(clf, X_scaled, y_clf, cv=kf, scoring='roc_auc')
print(f"\n   Classification (Anemia yes/no):")
print(f"   AUC:  {auc_scores.mean():.3f} +/- {auc_scores.std():.3f}")

# ── STEP 4: Fit Final Models & Save ──────────────────────────
print("\n[4/4] Saving model...")
reg.fit(X_scaled, y_reg)
clf.fit(X_scaled, y_clf)

save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")
with open(save_path, "wb") as f:
    pickle.dump((reg, clf, scaler, feat_cols), f)

import os as _os
size_kb = _os.path.getsize(save_path) / 1024
print(f"\n   Saved: {save_path}")
print(f"   Size:  {size_kb:.0f} KB")

print("\n" + "=" * 55)
print("  ✅ Model trained and saved successfully!")
print("  ⚠️  NOTE: This model uses SYNTHETIC data.")
print("       Real clinical accuracy requires real patient data.")
print(f"\n  Expected performance on real data (from literature):")
print(f"  MAE ~ 1.1-1.5 g/dL  |  AUC ~ 0.85-0.91")
print("=" * 55)
print("\n  Now run:  streamlit run app.py")
print("  Or:       python run_app.py\n")
