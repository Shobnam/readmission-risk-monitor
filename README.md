# Post-Discharge Readmission & Severity Monitor

A Streamlit web application for post-discharge patient monitoring that evaluates symptom logs, clinical diagnoses, alert counts, and care-team follow-up status to assess severity and readmission risk, prioritize high-risk cases, and send email reports with an Excel attachment via SendGrid.

## Key Features

- **Flexible File Upload:** Supports TSV, CSV, TXT, and Excel (`.xlsx`, `.xls`) patient files with automatic delimiter handling and column normalization.
- **Hybrid Risk & Severity Scoring:** Uses Gemini (`google-genai`) for structured severity, readmission risk, score (`0–100`), and rationale generation, with a deterministic fallback scoring function when no API key is provided or if an API call fails.
- **Interactive Filters & Priority Queue:** Filter patients by priority level, severity, readmission risk, engagement status, HC/LCM name, or search text (`Patient Id`, `Patient Name`, `Diagnoses`, `ICD Codes`), and export priority lists as CSV.
- **Patient Drill-Down:** Inspect individual patient metrics, risk rationale, recommended follow-up action, and grouped sections (`Profile & Plan`, `Admission, Discharge & Diagnosis`, `Symptoms & Alerts`, `HC & LCM Care Follow-up`).
- **SendGrid Email & Excel Report:** Preview an HTML summary digest, download a multi-sheet Excel report (`High_Priority_Patients` and `All_Assessed_Patients`), and send the report with attachment via SendGrid SMTP (`To`, `CC`, and `BCC` support).

## Project Structure

- `app.py` — Main Streamlit application
- `requirements.txt` — Python dependencies

## Setup & Local Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
