# GazeAd – Complete Academic MVP

## Stack
React + Vite, FastAPI, SQLite, WebGazer.js, scikit-learn Logistic Regression.

## Run backend
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```
API docs: http://127.0.0.1:8000/docs

## Run frontend (new terminal)
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173. Add ads in Admin, then use the User page. Webcam access works on localhost or HTTPS.

## Features
- Admin add/list/activate/deactivate/delete ads and CSV bulk upload
- Four corner ad slots
- WebGazer webcam gaze estimation and five-point click calibration UI
- Bounding-box hit testing and dwell accumulation
- Dynamic swaps after 4 seconds, 6-second cooldown
- Gaze logs and explicit Yes/No feedback
- Logistic Regression predict_proba ranking when enough labelled data exists; weighted scoring fallback otherwise
- Evaluation endpoint with engagement summaries and diagnostic ML metrics

## Research/ethics notes
This is an academic prototype, not a precision eye tracker. Webcam accuracy varies with lighting, camera placement, glasses, and calibration. Video is processed in the browser and is not uploaded; only gaze-derived ad events are sent to the API. Users must opt in to camera access. The five-point calibration is a teaching/demo implementation; collect repeated calibration samples and validate gaze error before reporting research results. ML metrics returned by this MVP are training diagnostics, not unbiased test metrics; use a held-out user/session split for final evaluation. Admin authentication is not included; add authentication before deployment. SQLite is used for easy local setup.
