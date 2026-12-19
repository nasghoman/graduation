# 🌱 Nasgh — Smart Irrigation & Fertigation System

An AI and machine learning system tailored for Omani agricultural conditions, analyzing real-time soil telemetry to estimate irrigation water and fertilizer requirements and generate actionable field advice.

---

## ⚙️ Data & ML Pipeline

1. **Outlier Filtering (`IQR` — Interquartile Range):** Detects and removes anomalous readings caused by sensor noise or field glitches (supports dynamic batch inspection in `app.py`).
2. **Signal Smoothing (`EMA` — Exponential Moving Average):** Reduces high-frequency noise and extracts stable temporal trends across configurable window spans.
3. **Demand & Policy Models (`Linear Regression` & `Decision Tree`):**
   - **Linear Regression:** Predicts continuous water and nutrient demand (`irrigation_liters`, `fertilizer_N_g`, `fertilizer_P_g`, `fertilizer_K_g`).
   - **Decision Tree:** Classifies the agronomic policy from smoothed soil state and predicted demand.
4. **Field Advisor (`LLM / RAG`):** Generates farmer-facing guidance in English or Arabic using the pipeline output (external API usage is restricted to the LLM layer).

---

## 📊 Inputs & Outputs

- **Inputs (7 Soil Sensors):**
  - Nutrients: Nitrogen (`N`), Phosphorus (`P`), Potassium (`K`) in `mg/kg`
  - Soil properties: Acidity (`pH`), Temperature (`T`, `°C`), Moisture (`M`, `%`), Salinity (`S`, `dS/m`)
- **Outputs (4 Demand Targets + Policy):**
  - Irrigation water demand: `irrigation_liters` (`L/m²`)
  - Fertilizer demand: `fertilizer_N_g`, `fertilizer_P_g`, `fertilizer_K_g` (`g/m²`)
  - Policy & advice: Decision Tree recommendation + English/Arabic field guidance

---

## 📡 ESP32 & Firebase RTDB Integration

- **Status endpoint:** `/nasgh/status.json` (tracks active scan state, progress `0–30`, total count, and timestamp).
- **Batch endpoint:** `/sensor_batch.json` (stores the 30-reading soil telemetry buffer uploaded by the ESP32).
- **Node/legacy endpoint:** `/nasgh/1.json` (single-node telemetry reference).
- **Scan behavior:** While a live scan is active, `app.py` resets step states, locks stage execution until the batch completes, and auto-refreshes every 2 seconds.

---

## 🖥️ Streamlit App Highlights (`app.py`)

- **Pipeline Demo:** Live Firebase / ESP32 batch polling (with scan-status lock and auto-refresh), simulated 30-reading stream + glitch injector, editable batch table, **CSV batch export**, step-by-step execution (`IQR` → `EMA` → `Linear Regression` → `Decision Tree` → `Advisor`), and interactive Decision Tree path visualization.
- **Model Benchmarks:** Interactive `EMA` chart, per-target `Linear Regression` metrics (`R²`, `MAE`, `MSE`) + R² bar chart + scatter/best-fit plots, `Decision Tree` metrics (`Accuracy`, weighted `Precision`, `Recall`, `F1`), dataset/pipeline specs table, and **Section 4: Overall Score** (`Linear Regression R²`, `Decision Tree Accuracy`, `Weighted F1-Score`, and `Total System Score`).

---

## 📁 Project Structure

```text
graduation/
├── .devcontainer/         # Dev Container configuration
├── rag_docs/              # Local reference documents for RAG
├── __pycache__/           # Cached Python bytecode (recommend ignoring in Git)
├── training_data.csv      # Training dataset (550 readings)
├── test_data.csv          # Independent test dataset (150 readings)
├── preprocessing.py       # IQR bounds/filtering, EMA features, dataset prep
├── models.py              # Linear Regression & Decision Tree training/inference
├── rag_engine.py          # Local retrieval over rag_docs/
├── llm_advisor.py         # Farmer advice generator (English / Arabic)
├── app.py                 # Interactive Streamlit dashboard & benchmarks
├── requirements.txt       # Python dependencies
├── .gitignore             # Ignored files for Git
└── README.md              # Project documentation
