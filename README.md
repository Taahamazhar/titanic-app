# 🚢 Titanic Survival Predictor — Streamlit App

A complete data science web app based on the Kaggle Titanic dataset.
Built for: Certification in Data Science & AI | Bilal Ahmad Zafar Amin

---

## 📁 Project Structure

```
titanic_app/
├── app.py              ← Main Streamlit application
├── requirements.txt    ← Python dependencies
└── README.md           ← This file
```

---

## 🚀 Deployment Steps

### Option A — Deploy on Streamlit Cloud (FREE, Recommended)

1. **Create a GitHub account** at https://github.com if you don't have one.

2. **Create a new repository** (e.g. `titanic-app`) and upload these 3 files:
   - `app.py`
   - `requirements.txt`
   - `README.md`

3. **Go to** https://share.streamlit.io and sign in with GitHub.

4. Click **"New app"** → Select your repository → Set:
   - Branch: `main`
   - Main file path: `app.py`

5. Click **"Deploy!"** — Your app will be live in ~2 minutes at:
   `https://your-username-titanic-app-app-xxxxx.streamlit.app`

---

### Option B — Run Locally on Your Computer

**Step 1: Install Python 3.9+** from https://python.org

**Step 2: Open terminal / command prompt** and navigate to the project folder:
```bash
cd titanic_app
```

**Step 3: Install dependencies:**
```bash
pip install -r requirements.txt
```

**Step 4: Run the app:**
```bash
streamlit run app.py
```

**Step 5:** Your browser will automatically open at `http://localhost:8501`

---

## 🌐 App Features

| Page | Description |
|------|-------------|
| 🏠 Overview | Dataset summary, KPIs, feature descriptions |
| 📊 EDA & Insights | Gender, class, distributions, correlation heatmap |
| 🤖 Model & Metrics | Accuracy, confusion matrix, feature importance |
| 🔮 Predict Survival | Interactive form — enter details, get prediction |

---

## 📊 Model Details

- **Algorithm:** Random Forest Classifier
- **Accuracy:** 82.7%
- **Precision:** 79.3%
- **Recall:** 75.5%
- **F1 Score:** 77.4%

---

## 🔑 Key Findings

1. Gender was the strongest predictor — females were 3.9× more likely to survive
2. 1st class: 63% survival vs 3rd class: 24%
3. Higher fare correlated with higher survival
4. Children (<12) had highest evacuation priority
5. Illustrates SDG 10 — structural inequalities are visible in life-or-death situations
