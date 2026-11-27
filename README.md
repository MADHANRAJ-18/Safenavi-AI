# SafeRoute AI 🗺️🛡️

[![React](https://img.shields.io/badge/React-18-blue.svg)](https://reactjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange.svg)](https://xgboost.readthedocs.io/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind-CSS-38B2AC.svg)](https://tailwindcss.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**SafeRoute AI** is an intelligent navigation and route-safety decision system designed for high-density, complex urban traffic environments (currently trained and optimized for Bengaluru, India).

While traditional navigation engines focus strictly on the *fastest* route, SafeRoute AI goes a step further by evaluating the **safest** route. It combines an **XGBoost machine learning model**, **Bayes probability calibration**, **Local SHAP TreeExplainer**, live traffic flow, verified road incidents, hyper-local weather, and an **LLM Safety Assistant (Groq / GPT-OSS 120B)** to explain route risks and guide drivers along lower-risk corridors.

---

## 🌟 Core Features & Modules

SafeRoute AI is built as a modular navigation and safety architecture:

- ✅ **Module 1: Location & Search** — Geocoding, reverse geocoding, and autocomplete via TomTom Search API.
- ✅ **Module 2: Traffic-Aware Routing** — Core multi-route navigation powered by TomTom Routing API, generating candidate routes with real-time ETAs and geometry.
- ✅ **Module 3: Live Traffic Flow** — Real-time congestion ratio, free-flow vs current speeds, and delay tracking.
- ✅ **Module 4: Live Incidents & Closures** — Detection and radius buffering of verified accidents, road hazards, and active road closures.
- ✅ **Module 5: Weather Integration** — Real-time weather monitoring (precipitation intensity, visibility, wind) along the journey via OpenWeather.
- ✅ **Module 6: Historical Accident Analysis** — Spatial ETL pipeline using `GeoPandas` and `DBSCAN` clustering to extract historical crash clusters from Bengaluru traffic police records.
- ✅ **Module 7: Spatial Feature Engineering & OSM Matching** — High-performance R-tree spatial index matching route polyline geometry to OpenStreetMap road edges (`osm_roads_with_accidents.gpkg`) using lateral buffer tolerances (15m buffer, 25m max snap distance), strictly scoring original training-edge lengths.
- ✅ **Module 8: ML Safety Risk Engine & Bayes Calibration** — Trained XGBoost classifier predicting historical crash risk across road segments, followed by theoretical Bayes probability calibration and a length-weighted 0–100 Safety Score.
- ✅ **Module 9: Explainable AI & Safety Assistant** — Local SHAP TreeExplainer for individual road segment interpretability and a Groq-powered AI Assistant (`openai/gpt-oss-120b`) delivering context-aware route comparisons and Q&A.

---

## 🧠 ML Model Specification & Geographic Scope

### 1. Six Structural Model Features
The XGBoost risk model (`backend/models/xgboost_baseline.json` / `xgboost_geo_split.json`) is trained strictly on **six structural road attributes** to prevent data leakage and guarantee consistent physical evaluation:

| Feature | Type | Description |
| :--- | :--- | :--- |
| **`highway_enc`** | Categorical (0–13) | Road classification hierarchy (`residential`=0, `secondary`=7, `primary`=9, `trunk`=12, `motorway`=13). |
| **`oneway`** | Binary (0 / 1) | Street directionality (one-way vs two-way flow). |
| **`length_km`** | Continuous (km) | Segment exposure length of the original training road edge. |
| **`junction`** | Binary (0 / 1) | Intersection or roundabout complexity. |
| **`bridge`** | Binary (0 / 1) | Elevated bridge or flyover infrastructure bottleneck. |
| **`tunnel`** | Binary (0 / 1) | Enclosed roadway or underpass structure. |

### 2. Theoretical Bayes Probability Calibration
Because training utilized `scale_pos_weight = 67.53` to prioritize detecting rare crash segments (high recall: 77%), raw model probabilities undergo exact Bayes unbiasing on held-out test data:

$$p_{\text{cal}} = \frac{p_{\text{raw}}}{p_{\text{raw}} + (1 - p_{\text{raw}}) \times 67.53}$$

The **Historical Safety Score** (0–100) is then derived non-linearly:

$$\text{Safety Score} = 100 - \text{round}\left(\sqrt{p_{\text{cal}}} \times 100\right)$$

*Higher score indicates lower modeled historical crash risk.*

### 3. Strict Separation of Concerns
Dynamic live conditions (traffic congestion, active incident hazards, heavy rainfall, low visibility) are tracked separately and do **not** modify or recalculate the historical baseline Safety Score.

### 4. Geographic Scope
* **Current Boundary:** Exclusively trained and spatialized for the **Bengaluru metropolitan area** (~12.83° to 13.14° N, ~77.46° to 77.78° E).
* Routes within Bengaluru undergo full OSM R-tree matching against ~300,000 road edges. Trips queried outside this boundary gracefully fall back to baseline estimates.

---

## 🏗️ Architecture & Tech Stack

The project is structured as a decoupled monorepo.

### Frontend
- **Framework:** React 18 + Vite
- **Styling:** Tailwind CSS + Lucide React Icons
- **Mapping:** React-Leaflet + Leaflet (OpenStreetMap Tiles)
- **State & Custom Hooks:** `useRoute`, `useTraffic`, `useIncidents`, `useWeather`, `useFeatures`

### Backend
- **Framework:** FastAPI (Python 3.10+)
- **Machine Learning & Explainability:** XGBoost, SHAP (TreeExplainer), Scikit-learn
- **Geospatial Processing:** GeoPandas, Shapely, PyProj, R-tree
- **LLM Assistance:** Groq Cloud API (`openai/gpt-oss-120b`)
- **Data Validation:** Pydantic V2 schemas with strict typing

### External APIs
- **TomTom**: Routing API, Search API, Traffic Flow API, Incident API
- **OpenWeather**: Live weather metrics and forecast snapshots
- **Groq**: High-throughput LLM reasoning and explanation layer

---

## 🚀 Getting Started

Follow these instructions to run the application locally for development or demonstration.

### Prerequisites
- **Node.js** (v18+ recommended)
- **Python** (v3.10 to v3.13)
- A **TomTom Developer Account** (for routing and traffic APIs)
- An **OpenWeather Account** (for weather APIs)
- A **Groq Cloud Account** (for the AI Safety Assistant)

### 1. Configure Environment Variables

Create or update the unified `.env` file in the project root (`saferoute_AI/.env`):

```env
# Backend External API Keys
TOMTOM_API_KEY=your_tomtom_api_key_here
OPENWEATHER_API_KEY=your_openweather_api_key_here
GROQ_API_KEY=your_groq_api_key_here

# Frontend Configuration
VITE_TOMTOM_API_KEY=your_tomtom_api_key_here
VITE_API_BASE_URL=http://localhost:8000
```

### 2. Start the Backend (FastAPI)

```bash
cd backend
python -m venv venv

# Activate virtual environment
# Windows:
.\venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run backend test suite
pytest tests

# Start FastAPI server
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```
* Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

### 3. Start the Frontend (React + Vite)

Open a **new** terminal window:

```bash
cd frontend
npm install
npm run dev
```
* The web application will launch at `http://localhost:5173`.

---

## 🧪 Testing & Verification

The backend includes a comprehensive unit and integration test suite covering all core modules:

```bash
pytest backend/tests
```

**Verified Test Coverage (119 / 119 Passed):**
- `test_calibration.py` (10 tests): Monotonicity, probability boundaries, and Bayes calibration factor.
- `test_risk_engine.py` (14 tests): XGBoost model loading, scoring, and length weighting.
- `test_shap_explainer.py` (20 tests): TreeExplainer initialization, caching, and directional log-odds attribution.
- `test_heatmap.py` (7 tests): OSM edge risk classification and Leaflet serialization.
- `test_module7.py` (23 tests): R-tree spatial matching, lateral buffering, and segment features.
- `test_snapshot_service.py` (22 tests): Snapshot collection, cache freshness windows, and fallback storage.
- `test_ai_assistant.py` (23 tests): LLM prompt defense, route comparisons, missing data handling, and timeouts.

---

## 🔮 Roadmap

- [x] Module 7: Spatial R-tree Feature Engineering & OSM Matching pipeline.
- [x] Module 8: XGBoost safety scoring model with Bayes calibration.
- [x] Module 9: Local SHAP explanations and interactive Groq LLM Assistant.
- [x] Historical Risk Heatmap layer with popups and road classification styling.
- [x] Multi-route candidate comparison with trade-off analysis.
- [ ] Connect raw DBSCAN circular cluster markers to the frontend map layer controls.
- [ ] Expansion to additional metropolitan areas beyond Bengaluru.
