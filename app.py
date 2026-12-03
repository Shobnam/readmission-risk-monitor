import io
import json
import os
import smtplib
from datetime import date, datetime
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr, parseaddr
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

try:
    from google import genai
except ImportError:
    genai = None

try:
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

APP_VERSION = "2026-12-03-keep-selected-pid-v7"
SMTP_SERVER, SMTP_PORT = "smtp.sendgrid.net", 587
DEFAULT_SENDER = "shobnambegum@lupindigitalhealth.com"
DEFAULT_TO = "operationsteam@lupindigitalhealth.com"
DEFAULT_BCC = "shobnambegum@lupindigitalhealth.com"
ACTIONABLE = {"ON_TRACK", "DELAYED", "PENDING_ONBOARDING", "PENDING_ONBOARDING_HC"}
NON_ACTIONABLE = {"JOURNEY_STOPPED", "ONBOARDING_ABORTED"}
EXCLUDED = {"DECEASED"}
DATE_COLS = [
    "Profile Creation Date", "LCM Onboarding Date", "HC Onboarding Date",
    "First Admission Date", "Latest Admission Date", "First Discharge Date",
    "Latest Discharge Date", "First Symptom Date", "Latest Symptom Date",
    "First Alert Date", "Latest Alert Date", "First Alert Closed Date",
    "Latest Alert Closed Date", "HC First Call Attempt", "HC First Call Completed",
    "LCM First Call Attempt", "LCM First Call Completed",
]
NUM_FEATURES = [
    "Age", "Total Admissions", "Total Symptoms", "Total Alerts", "Total Critical Alerts",
    "Total Non Critical Alerts", "Total Resolved Alerts", "Total Unresolved Alerts",
    "Total OPD Suggested", "Total Emergency Suggested", "HC Total Call Attempts",
    "HC Total Calls Completed", "LCM Total Call Attempts", "LCM Total Calls Completed",
    "Hours To HC First Attempt", "Hours To LCM First Attempt", "Hospital Stay Days",
    "Days Discharge To First Symptom", "Days Discharge To First Alert",
]
CAT_FEATURES = [
    "Gender", "Plan Name", "Patient Type", "Engagement Status", "Specialties",
    "Diagnoses", "ICD Codes", "HC Call Completion Status", "LCM Call Completion Status",
]

st.set_page_config(page_title="Post-Discharge Readmission & Severity Monitor", page_icon="🩺", layout="wide")
st.title("🩺 Post-Discharge Readmission & Severity Monitor")
st.caption("Clear clinical explanations + post-event call & symptom gap tracking + Logistic Regression + actionable queue")


def get_secret(key, default=""):
    try:
        return str(st.secrets[key]) if key in st.secrets else os.getenv(key, default)
    except Exception:
        return os.getenv(key, default)


def clean_text(value):
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return ""
    return " ".join(str(value).replace("\xa0", " ").replace("\r", " ").replace("\n", " ").split())


def patient_cache_key(row, fallback_idx=0):
    pid = clean_text(row.get("Patient Id", ""))
    return pid if pid else f"ROW_{fallback_idx}"


def parse_date_series(series):
    numeric = pd.to_numeric(series, errors="coerce")
    excel = pd.to_datetime(numeric.where(numeric > 20000), unit="D", origin="1899-12-30", errors="coerce")
    normal = pd.to_datetime(series.where(numeric.isna() | (numeric <= 20000)), errors="coerce")
    return excel.fillna(normal)


def format_dates(df):
    out = df.copy()
    for col in DATE_COLS:
        if col in out.columns:
            parsed = parse_date_series(out[col])
            out[col] = parsed.dt.strftime("%Y-%m-%d").fillna(out[col].apply(clean_text))
    return out


@st.cache_data(show_spinner=False)
def load_file(file_bytes, file_name, cache_version):
    bio, name = io.BytesIO(file_bytes), file_name.lower()
    if name.endswith(".xlsx"):
        df = pd.read_excel(bio, engine="openpyxl")
    elif name.endswith(".xls"):
        df = pd.read_excel(bio)
    else:
        raw = file_bytes.decode("utf-8", errors="replace")
        sep = "\t" if "\t" in (raw.splitlines()[0] if raw.splitlines() else "") else ","
        df = pd.read_csv(io.BytesIO(file_bytes), sep=sep, low_memory=False)
    df.columns = [clean_text(c) for c in df.columns]
    return format_dates(df.loc[:, ~df.columns.duplicated()].copy())


def num_value(row, column, default=0.0):
    value = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
    return default if pd.isna(value) else float(value)


def engagement_status(row):
    return clean_text(row.get("Engagement Status", "")).upper()


def add_operational_fields(df):
    out = df.copy()
    s = out.get("Engagement Status", pd.Series("", index=out.index)).fillna("").astype(str).str.strip().str.upper()
    out["Operational Status"] = np.select(
        [s.isin(ACTIONABLE), s.isin(NON_ACTIONABLE), s.isin(EXCLUDED), s.eq("")],
        ["ACTIONABLE", "NON_ACTIONABLE", "EXCLUDED", "STATUS_MISSING"],
        default="REVIEW_STATUS",
    )
    out["Actionable for Call"] = out["Operational Status"].eq("ACTIONABLE")
    return out


def add_timeline_fields(df):
    out = df.copy()
    pairs = [
        ("Latest Admission Date", "Latest Discharge Date", "Hospital Stay Days"),
        ("Latest Discharge Date", "First Symptom Date", "Days Discharge To First Symptom"),
        ("Latest Discharge Date", "Latest Symptom Date", "Days Discharge To Latest Symptom"),
        ("Latest Discharge Date", "First Alert Date", "Days Discharge To First Alert"),
        ("Latest Discharge Date", "Latest Alert Date", "Days Discharge To Latest Alert"),
    ]
    for start, end, result in pairs:
        out[result] = (parse_date_series(out[end]) - parse_date_series(out[start])).dt.days if start in out and end in out else np.nan
    return out


def readmission_target(value):
    text = clean_text(value).lower()
    if not text or text in {"nan", "none", "null", "<na>"}:
        return np.nan
    if text.startswith("yes"):
        return 1.0
    if text.startswith("no"):
        return 0.0
    return np.nan


def extract_member_id(value):
    text, low = clean_text(value), clean_text(value).lower()
    return text[low.find("member id") + len("member id"):].strip().upper() if low.startswith("yes") and "member id" in low else ""


def fallback_assessment(row, status="FALLBACK", error=""):
    eng = engagement_status(row)
    if eng in EXCLUDED:
        return {
            "AI Severity": "N/A", "Readmission Risk": "N/A", "Risk Score": np.nan,
            "Priority Level": "EXCLUDED", "Risk Rationale": "Patient marked DECEASED and excluded from scoring.",
            "Peak Severity": "N/A", "Latest Documented Severity": "N/A", "Clinical Trend": "Insufficient data",
            "Clinical Course": "No LLM clinical course was generated.",
            "LLM Assessment": "No LLM clinical assessment was generated.",
            "LLM Status": "EXCLUDED", "LLM Error": "",
        }
    age = num_value(row, "Age")
    critical = num_value(row, "Total Critical Alerts")
    unresolved = num_value(row, "Total Unresolved Alerts")
    emergency = num_value(row, "Total Emergency Suggested")
    symptom_count = num_value(row, "Total Symptoms")
    admissions = num_value(row, "Total Admissions", 1)
    symptoms = clean_text(row.get("All Symptoms", "")).lower()
    diagnosis = clean_text(row.get("Diagnoses", "")).lower()
    red = ["chest pain", "shortness of breath", "breathless", "bleeding", "severe pain", "fever", "syncope", "fainting", "confusion", "swelling", "fluid overload"]
    high_dx = ["ckd", "kidney", "heart", "cardiac", "respiratory", "sepsis", "stroke"]
    score, reasons = 15, []
    if critical > 0 or emergency > 0:
        score += 45
        reasons.append("Critical or emergency alert present")
    if unresolved > 0:
        score += 20
        reasons.append(f"{int(unresolved)} unresolved alert(s)")
    if any(x in symptoms for x in red):
        score += 35
        reasons.append("High-concern symptom logged")
    elif symptom_count > 0 and "fine" not in symptoms:
        score += 15
        reasons.append("Symptoms logged post-discharge")
    if any(x in diagnosis for x in high_dx):
        score += 20
        reasons.append("High-acuity diagnosis in record")
    if age >= 65:
        score += 15
        reasons.append(f"Age {int(age)} (65+)")
    if admissions > 1:
        score += 10
        reasons.append(f"Multiple admissions ({int(admissions)})")
    if eng == "DELAYED" or "PENDING" in eng:
        score += 10
        reasons.append(f"Engagement status: {eng}")
    score = min(100, int(score))
    severity, risk, priority = ("High", "High", "HIGH") if score >= 65 else (("Moderate", "Medium", "MODERATE") if score >= 38 else ("Low", "Low", "LOW"))
    return {
        "AI Severity": severity, "Readmission Risk": risk, "Risk Score": score, "Priority Level": priority,
        "Risk Rationale": "; ".join(reasons or ["No acute documented signal"]),
        "Peak Severity": severity, "Latest Documented Severity": severity, "Clinical Trend": "Not assessed by LLM",
        "Clinical Course": "Click 'Generate LLM Clinical Assessment' to see the step-by-step timeline, call history, and symptom updates.",
        "LLM Assessment": "On-demand LLM clinical assessment has not been generated yet.",
        "LLM Status": status, "LLM Error": error,
    }


def compact_record(index, row):
    fields = [
        "Patient Id", "Age", "Gender", "Engagement Status", "Profile Creation Date",
        "First Admission Date", "Latest Admission Date", "All Admission Dates",
        "First Discharge Date", "Latest Discharge Date", "All Discharge Dates",
        "Admission Discharge Details", "Total Admissions", "Hospital Names",
        "Specialties", "Diagnoses", "ICD Codes",
        "First Symptom Date", "Latest Symptom Date", "All Symptoms",
        "All Symptom Dates", "Symptoms With Dates", "Symptom Sources",
        "First Alert Date", "Latest Alert Date", "All Alert Dates", "Alert Details",
        "Total Alerts", "Total Critical Alerts", "Total Resolved Alerts", "Total Unresolved Alerts",
        "Total OPD Suggested", "Total Emergency Suggested",
        "HC Onboarding Date", "HC First Call Attempt", "HC First Call Completed",
        "HC Total Call Attempts", "HC Total Calls Completed",
        "HC Call Attempt Status", "HC Call Completion Status", "HC Call Details",
        "LCM Onboarding Date", "LCM First Call Attempt", "LCM First Call Completed",
        "LCM Total Call Attempts", "LCM Total Calls Completed",
        "LCM Call Attempt Status", "LCM Call Completion Status", "LCM Call Details",
    ]
    return {"row_idx": int(index), **{field: row.get(field, "") for field in fields}}


def llm_assess_batch(items, client, model_name):
    fallback = {item["row_idx"]: fallback_assessment(item["row"]) for item in items}
    if not items:
        return fallback
    if client is None:
        return {i: {**v, "LLM Status": "CLIENT_NOT_AVAILABLE", "LLM Error": "Gemini client was not initialized."} for i, v in fallback.items()}
    records = [compact_record(item["row_idx"], item["row"]) for item in items]
    prompt = """You are a clinical post-discharge triage assistant. Assess every supplied patient independently using ONLY the record. Do not diagnose or invent dates, symptoms, calls, improvement, deterioration, or negative findings.

Always check and state clearly from the record:
1. Why this risk/priority level applies (specific symptoms, alerts, diagnoses, post-discharge day, or missing follow-up).
2. Chronology after discharge: admission, discharge, length of stay, and each dated symptom/alert with calendar days after discharge.
3. Post-event follow-up & symptom status (strictly from the record):
   - State whether an HC or LCM call attempt/completion occurred after the symptom/alert, or if NO call / call attempt / call completion is documented in the record.
   - State whether any subsequent symptom or improvement/recovery entry (such as Better, Fine, Improved, Stable) is documented after that event, or if NO subsequent symptom/update is recorded.
4. Separate Peak Severity from Latest Documented Severity. Clinical Trend must be one of: Improving, Stable, Worsening, Fluctuating, No subsequent update, Insufficient data.
5. Keep Engagement Status separate from clinical severity.

Return only a JSON array. Every item must contain:
- row_idx (int)
- severity ("Low" | "Moderate" | "High" | "Critical")
- readmission_risk ("Low" | "Medium" | "High")
- risk_score (int 0-100)
- rationale (clear 1-2 sentence explanation of WHY the patient has this priority/severity)
- peak_severity ("Low" | "Moderate" | "High" | "Critical")
- latest_documented_severity ("Low" | "Moderate" | "High" | "Critical" | "Insufficient data")
- clinical_trend ("Improving" | "Stable" | "Worsening" | "Fluctuating" | "No subsequent update" | "Insufficient data")
- clinical_course (clean structured lines using this format):
Admission: [date or Not documented]
Discharge: [date or Not documented]
Stay Duration: [days or Not calculable]
Timeline:
- Day [X] post-discharge: [event & concern]
Follow-up & Post-Event Status:
- Calls (HC/LCM): [exact call dates/counts/status from record, or No call attempt/completion documented]
- Subsequent Symptoms / Recovery: [later symptoms/updates from record, or No subsequent symptom/improvement documented]
Peak Severity: [value] | Latest Severity: [value] | Trend: [value]
- llm_assessment (clear structured summary):
Why Flagged: [clear reason based strictly on record]
Follow-up & Symptom Gap: [explicitly note if no call went out after the event and/or no improvement/subsequent symptom was recorded]

Records:\n""" + json.dumps(records, default=str)
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config={"response_mime_type": "application/json", "temperature": 0.1},
        )
        text = getattr(response, "text", None)
        if not text:
            return {i: {**v, "LLM Status": "EMPTY_RESPONSE", "LLM Error": "Gemini returned an empty response."} for i, v in fallback.items()}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as e:
            msg = f"Gemini JSON parsing failed: {e}. Preview: {text[:500]}"
            return {i: {**v, "LLM Status": "JSON_ERROR", "LLM Error": msg} for i, v in fallback.items()}
        if isinstance(parsed, dict):
            parsed = parsed.get("patients") or parsed.get("results") or [parsed]
        if not isinstance(parsed, list):
            return {i: {**v, "LLM Status": "INVALID_RESPONSE_FORMAT", "LLM Error": "Gemini response was not a JSON array."} for i, v in fallback.items()}
        out = dict(fallback)
        returned = set()
        valid_sev = {"Low", "Moderate", "High", "Critical"}
        valid_risk = {"Low", "Medium", "High"}
        trend_map = {x.lower(): x for x in ["Improving", "Stable", "Worsening", "Fluctuating", "No subsequent update", "Insufficient data"]}
        for entry in parsed:
            if not isinstance(entry, dict) or "row_idx" not in entry:
                continue
            try:
                idx = int(entry["row_idx"])
            except Exception:
                continue
            if idx not in fallback:
                continue
            returned.add(idx)
            base = fallback[idx]
            try:
                score = max(0, min(100, int(float(entry.get("risk_score", base["Risk Score"])))))
            except Exception:
                score = int(base["Risk Score"])
            severity = str(entry.get("severity", base["AI Severity"])).strip().title()
            severity = severity if severity in valid_sev else base["AI Severity"]
            risk = str(entry.get("readmission_risk", base["Readmission Risk"])).strip().title()
            risk = risk if risk in valid_risk else base["Readmission Risk"]
            peak = str(entry.get("peak_severity", severity)).strip().title()
            peak = peak if peak in valid_sev else severity
            latest = str(entry.get("latest_documented_severity", "Insufficient data")).strip().title()
            latest = "Insufficient data" if latest == "Insufficient Data" else latest
            if latest not in valid_sev | {"Insufficient data"}:
                latest = "Insufficient data"
            trend = trend_map.get(str(entry.get("clinical_trend", "Insufficient data")).strip().lower(), "Insufficient data")
            priority = "HIGH" if severity in {"High", "Critical"} or risk == "High" or score >= 65 else ("MODERATE" if severity == "Moderate" or risk == "Medium" or score >= 38 else "LOW")
            course = str(entry.get("clinical_course", "")).strip() or "Gemini returned no clinical-course text."
            assessment = str(entry.get("llm_assessment", "")).strip() or "Gemini returned no assessment text."
            out[idx] = {
                "AI Severity": severity, "Readmission Risk": risk, "Risk Score": score, "Priority Level": priority,
                "Risk Rationale": clean_text(entry.get("rationale", base["Risk Rationale"])), "Peak Severity": peak,
                "Latest Documented Severity": latest, "Clinical Trend": trend, "Clinical Course": course,
                "LLM Assessment": assessment, "LLM Status": "SUCCESS", "LLM Error": "",
            }
        for idx in set(fallback) - returned:
            out[idx]["LLM Status"] = "PATIENT_MISSING_FROM_RESPONSE"
            out[idx]["LLM Error"] = "Gemini did not return this patient's row_idx."
        return out
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        return {i: {**v, "LLM Status": "API_ERROR", "LLM Error": msg} for i, v in fallback.items()}


def train_logistic(df, threshold):
    out = add_timeline_fields(df)
    target_col = next((c for c in out.columns if clean_text(c).lower() == "multiple readmission identifier"), None)
    raw = out[target_col] if target_col else pd.Series("", index=out.index)
    out["Actual Multiple Readmission"] = raw.apply(readmission_target)
    out["Readmission Member ID"] = raw.apply(extract_member_id)
    out["Logistic Readmission Probability"] = np.nan
    out["Logistic Prediction"] = "Not scored"
    out["Logistic Model Basis"] = ""
    yes = int(out["Actual Multiple Readmission"].eq(1).sum())
    no = int(out["Actual Multiple Readmission"].eq(0).sum())
    unknown = int(out["Actual Multiple Readmission"].isna().sum())
    info = {"yes": yes, "no": no, "unknown": unknown, "status": "unavailable"}
    if not target_col:
        info["message"] = "Multiple Readmission Identifier column not found."
        return out, info
    if not SKLEARN_AVAILABLE:
        info["message"] = "Install scikit-learn: pip install scikit-learn"
        return out, info
    status = out.get("Engagement Status", pd.Series("", index=out.index)).fillna("").astype(str).str.upper()
    mask = out["Actual Multiple Readmission"].notna() & ~status.isin(EXCLUDED)
    y = out.loc[mask, "Actual Multiple Readmission"].astype(int)
    if mask.sum() < 20 or y.nunique() < 2 or y.value_counts().min() < 2:
        info["message"] = f"Target check: Yes={yes}, No={no}, Blank/Unknown={unknown}. Need at least 20 labeled rows and minimum 2 Yes and 2 No rows."
        return out, info
    nums = [c for c in NUM_FEATURES if c in out]
    cats = [c for c in CAT_FEATURES if c in out]
    X = out[nums + cats].copy()
    for c in nums:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in cats:
        X[c] = X[c].fillna("Missing").astype(str).str.slice(0, 250)
    transforms = []
    if nums:
        transforms.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), nums))
    if cats:
        transforms.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=2))]), cats))
    pipe = Pipeline([("prep", ColumnTransformer(transforms)), ("model", LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear"))])
    groups = out.get("Patient Id", pd.Series("", index=out.index)).fillna("").astype(str).str.upper().str.strip()
    groups.loc[out["Readmission Member ID"].ne("")] = out.loc[out["Readmission Member ID"].ne(""), "Readmission Member ID"]
    missing = groups.eq("") | groups.isin({"NAN", "NONE", "<NA>"})
    groups.loc[missing] = [f"ROW_{i}" for i in groups.index[missing]]
    train_groups = groups.loc[mask]
    folds = min(5, int(y.value_counts().min()), int(train_groups.nunique()))
    if folds < 2:
        info["message"] = "Not enough distinct patient/member groups for validation."
        return out, info
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    oof = cross_val_predict(pipe, X.loc[mask], y, cv=cv, groups=train_groups, method="predict_proba")[:, 1]
    prediction = (oof >= threshold).astype(int)
    pipe.fit(X.loc[mask], y)
    probability = pipe.predict_proba(X)[:, 1]
    out["Logistic Readmission Probability"] = np.round(probability * 100, 1)
    out.loc[mask, "Logistic Readmission Probability"] = np.round(oof * 100, 1)
    out.loc[mask, "Logistic Model Basis"] = f"{folds}-fold grouped out-of-fold probability"
    out.loc[~mask, "Logistic Model Basis"] = "Full-model probability for unlabeled row"
    out["Logistic Prediction"] = np.where(out["Logistic Readmission Probability"] >= threshold * 100, "Likely Yes", "Likely No")
    out.loc[status.isin(EXCLUDED), ["Logistic Readmission Probability", "Logistic Prediction"]] = [np.nan, "Excluded"]
    try:
        feat_names = pipe.named_steps["prep"].get_feature_names_out()
        coefs = pipe.named_steps["model"].coef_[0]
        top_features = (
            pd.DataFrame({"Feature": feat_names, "Coefficient": coefs})
            .assign(AbsCoef=lambda d: d["Coefficient"].abs())
            .sort_values("AbsCoef", ascending=False)
            .drop(columns=["AbsCoef"])
            .head(25)
            .to_dict(orient="records")
        )
    except Exception:
        top_features = []
    info.update({
        "status": "trained", "rows": int(mask.sum()), "groups": int(train_groups.nunique()), "folds": folds,
        "auc": float(roc_auc_score(y, oof)), "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)), "f1": float(f1_score(y, prediction, zero_division=0)),
        "top_features": top_features,
    })
    return out, info


def care_owner(row):
    if row.get("Operational Status") != "ACTIONABLE":
        return "No Active Follow-up"
    hc, lcm = clean_text(row.get("HC Name", "")), clean_text(row.get("LCM Name", ""))
    return lcm if num_value(row, "Total Unresolved Alerts") > 0 and lcm else (hc or lcm or "Unassigned")


def recommended_action(row):
    eng = engagement_status(row)
    name = clean_text(row.get("Patient Name", "patient")) or "patient"
    if eng == "DECEASED":
        return "No follow-up; the patient is marked DECEASED."
    if eng in NON_ACTIONABLE:
        return f"No outbound call; engagement status is {eng}. Retain the clinical course for historical review only."
    if row.get("Operational Status") != "ACTIONABLE":
        return f"Verify the engagement status before outreach ({eng or 'blank'})."
    if row.get("AI Severity") in {"High", "Critical"}:
        return f"Arrange an urgent care-team review for {name}; verify the latest symptoms and unresolved alerts."
    if row.get("AI Severity") == "Moderate":
        return f"Prioritize follow-up with {name} and verify the latest documented clinical status."
    return f"Continue routine post-discharge follow-up with {name}."


@st.cache_data(show_spinner=False)
def score_data(df_json, api_key, use_llm, model_name, batch_size, only_elevated, use_logistic, threshold, cache_version):
    df = add_operational_fields(pd.read_json(io.StringIO(df_json), orient="split"))
    rows = [row for _, row in df.iterrows()]
    results = [fallback_assessment(row, status="ON_DEMAND") for row in rows]
    scored = pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)
    if use_logistic:
        scored, model_info = train_logistic(scored, threshold)
    else:
        scored = add_timeline_fields(scored)
        raw = scored.get("Multiple Readmission Identifier", pd.Series("", index=scored.index))
        scored["Actual Multiple Readmission"] = raw.apply(readmission_target)
        scored["Readmission Member ID"] = raw.apply(extract_member_id)
        scored["Logistic Readmission Probability"] = np.nan
        scored["Logistic Prediction"] = "Disabled"
        scored["Logistic Model Basis"] = ""
        model_info = {"status": "disabled", "message": "Logistic Regression disabled.", "yes": 0, "no": 0, "unknown": len(scored)}
    model_info["llm_mode"] = "On-demand per selected patient"
    scored["Care Owner"] = scored.apply(care_owner, axis=1)
    scored["Recommended Action"] = scored.apply(recommended_action, axis=1)
    return format_dates(scored), model_info


def generate_selected_patient_llm(patient, api_key, model_name):
    if genai is None:
        return fallback_assessment(patient, status="PACKAGE_MISSING", error="Install google-genai: pip install google-genai")
    if not api_key:
        return fallback_assessment(patient, status="API_KEY_MISSING", error="Gemini API key is missing.")
    if engagement_status(patient) in EXCLUDED:
        return fallback_assessment(patient, status="EXCLUDED")
    client = genai.Client(api_key=api_key)
    result = llm_assess_batch([{"row_idx": 0, "row": patient}], client, model_name)
    return result.get(0, fallback_assessment(patient, status="PATIENT_MISSING_FROM_RESPONSE", error="No selected-patient response returned."))


def apply_cached_llm_updates(df, cache):
    if not cache:
        return df
    out = df.copy()
    llm_cols = [
        "AI Severity", "Readmission Risk", "Risk Score", "Priority Level",
        "Risk Rationale", "Peak Severity", "Latest Documented Severity",
        "Clinical Trend", "Clinical Course", "LLM Assessment",
        "LLM Status", "LLM Error",
    ]
    for idx, row in out.iterrows():
        pkey = patient_cache_key(row, idx)
        res = cache.get(pkey) or cache.get(idx)
        if res:
            for col in llm_cols:
                if col in res:
                    out.at[idx, col] = res[col]
            out.at[idx, "Recommended Action"] = recommended_action(out.loc[idx])
    return out


def valid_email(value):
    email = parseaddr(clean_text(value))[1]
    return bool(email and "@" in email and "." in email.split("@")[-1])


def email_list(value):
    return list(dict.fromkeys(x.strip() for x in str(value or "").replace(";", ",").split(",") if valid_email(x)))


def excel_report(priority, all_df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        priority.to_excel(writer, sheet_name="Actionable_High_Priority", index=False)
        all_df.to_excel(writer, sheet_name="All_Assessed_Patients", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
    return output.getvalue()


def html_report(priority, all_df, run_time):
    rows = "".join(
        "<tr>" + "".join(
            f"<td>{escape(str(r.get(c, '')))}</td>"
            for c in ["Patient Id", "Patient Name", "AI Severity", "Peak Severity", "Latest Documented Severity", "Clinical Trend", "LLM Status", "Risk Score", "Care Owner"]
        ) + "</tr>"
        for _, r in priority.head(100).iterrows()
    )
    return f"<html><body style='font-family:Arial'><h2>Actionable Post-Discharge High-Risk Report</h2><p>{escape(run_time)} | Total: {len(all_df)} | Actionable High: {len(priority)}</p><table border='1' cellpadding='5'><tr><th>Patient ID</th><th>Name</th><th>Severity</th><th>Peak</th><th>Latest</th><th>Trend</th><th>LLM Status</th><th>Score</th><th>Owner</th></tr>{rows or '<tr><td colspan=\"9\">No actionable high-priority patients.</td></tr>'}</table><p>AI and model outputs support triage and require care-team review.</p></body></html>"


def create_email(sender, recipients, cc, bcc, body, attachment, attachment_name):
    message = MIMEMultipart("mixed")
    message["From"] = formataddr(("Post-Discharge Care Monitor", sender))
    message["To"] = ", ".join(recipients)
    message["Subject"] = f"Post-Discharge Actionable High-Risk Report - {date.today().isoformat()}"
    if cc:
        message["Cc"] = ", ".join(cc)
    if bcc:
        message["Bcc"] = ", ".join(bcc)
    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText("The post-discharge report is attached.", "plain", "utf-8"))
    alt.attach(MIMEText(body, "html", "utf-8"))
    message.attach(alt)
    part = MIMEApplication(attachment, _subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    part.add_header("Content-Disposition", "attachment", filename=attachment_name)
    message.attach(part)
    return message


TODAY = date.today().isoformat()
for key, value in {
    "uploaded_bytes": None, "uploaded_name": None, "uploaded_date": None,
    "scored": None, "model_info": None, "signature": None, "run_time": None,
    "app_version": None, "patient_llm_cache": {}, "active_drilldown_pid": None,
}.items():
    st.session_state.setdefault(key, value)
if st.session_state.app_version != APP_VERSION:
    st.session_state.scored = None
    st.session_state.model_info = None
    st.session_state.signature = None
    st.session_state.patient_llm_cache = {}
    st.session_state.active_drilldown_pid = None
    st.session_state.app_version = APP_VERSION
    st.cache_data.clear()
if st.session_state.uploaded_bytes is not None and st.session_state.uploaded_date != TODAY:
    for key in ["uploaded_bytes", "uploaded_name", "uploaded_date", "scored", "model_info"]:
        st.session_state[key] = None
    st.session_state.patient_llm_cache = {}
    st.session_state.active_drilldown_pid = None

with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("Gemini API Key", value=get_secret("GEMINI_API_KEY"), type="password")
    use_llm = True
    selected_model = st.selectbox("Gemini Model", ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash", "gemini-2.5-pro"], index=0)
    custom_model = st.text_input("Custom Model ID (optional)", value="").strip()
    model_name = custom_model or selected_model
    batch_size = 1
    only_elevated = True
    st.caption("Gemini runs on-demand when you click Generate LLM Clinical Assessment for a patient.")
    st.divider()
    st.subheader("📈 Logistic Regression")
    use_logistic = st.checkbox("Use Multiple Readmission model", value=True)
    threshold = st.slider("Likely Yes threshold", 0.30, 0.80, 0.50, 0.05)
    st.divider()
    st.subheader("✉️ SendGrid")
    sendgrid_key = st.text_input("SendGrid API Key", value=get_secret("SENDGRID_API_KEY") or get_secret("SENDER_PASSWORD"), type="password")
    sender_email = st.text_input("Verified Sender", value=get_secret("SENDER_EMAIL", DEFAULT_SENDER))
    to_raw = st.text_input("To", value=get_secret("REPORT_TO_EMAILS", DEFAULT_TO))
    cc_raw = st.text_input("CC")
    bcc_raw = st.text_input("BCC", value=get_secret("REPORT_BCC_EMAILS", DEFAULT_BCC))

if st.session_state.uploaded_bytes is None:
    uploaded = st.file_uploader("Upload patient file", type=["csv", "tsv", "txt", "xlsx", "xls"])
    if uploaded is None:
        st.info("Upload the patient data file to begin.")
        st.stop()
    st.session_state.uploaded_bytes = uploaded.getvalue()
    st.session_state.uploaded_name = uploaded.name
    st.session_state.uploaded_date = TODAY
    st.session_state.patient_llm_cache = {}
    st.session_state.active_drilldown_pid = None
    st.rerun()
else:
    c1, c2, c3 = st.columns([4, 2, 1])
    c1.success(st.session_state.uploaded_name)
    c2.info(TODAY)
    if c3.button("Remove"):
        for key in ["uploaded_bytes", "uploaded_name", "uploaded_date", "scored", "model_info"]:
            st.session_state[key] = None
        st.session_state.patient_llm_cache = {}
        st.session_state.active_drilldown_pid = None
        st.rerun()

try:
    raw_df = load_file(st.session_state.uploaded_bytes, st.session_state.uploaded_name, APP_VERSION)
except Exception as error:
    st.exception(error)
    st.stop()

target_col = next((c for c in raw_df.columns if clean_text(c).lower() == "multiple readmission identifier"), None)
if target_col:
    check = raw_df[target_col].apply(readmission_target)
    st.info(f"Uploaded file target check → Yes: {int(check.eq(1).sum())} | No: {int(check.eq(0).sum())} | Blank/Unknown: {int(check.isna().sum())}")
else:
    st.warning("Multiple Readmission Identifier column was not found. Clinical-course assessment can still run.")

signature = (APP_VERSION, use_llm, model_name, batch_size, only_elevated, use_logistic, threshold)
if st.button("🚀 Run Assessment", type="primary") or st.session_state.scored is None or signature != st.session_state.signature:
    with st.spinner("Running regression and preparing actionable queue..."):
        scored, model_info = score_data(raw_df.to_json(orient="split", date_format="iso"), api_key, use_llm, model_name, batch_size, only_elevated, use_logistic, threshold, APP_VERSION)
        st.session_state.scored = scored
        st.session_state.model_info = model_info
        st.session_state.signature = signature
        st.session_state.run_time = datetime.now().strftime("%d-%b-%Y %I:%M %p")

scored = apply_cached_llm_updates(st.session_state.scored, st.session_state.patient_llm_cache)
model_info = st.session_state.model_info or {}
run_time = st.session_state.run_time or datetime.now().strftime("%d-%b-%Y %I:%M %p")

if model_info.get("status") == "trained":
    st.success(f"Logistic model trained on {model_info['rows']} rows using {model_info['folds']}-fold grouped validation.")
    boxes = st.columns(5)
    for box, (label, key) in zip(boxes, [("ROC-AUC", "auc"), ("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")]):
        box.metric(label, f"{model_info[key]:.3f}")
elif use_logistic:
    st.warning(model_info.get("message", "Logistic model unavailable."))

filtered = scored.copy()
specs = [
    ("Priority Level", "Priority"),
    ("AI Severity", "Severity"),
    ("Clinical Trend", "Clinical Trend"),
    ("LLM Status", "LLM Status"),
    ("Engagement Status", "Engagement"),
    ("Operational Status", "Actionability"),
]
for box, (column, label) in zip(st.columns(6), specs):
    options = sorted(filtered[column].dropna().astype(str).unique()) if column in filtered else []
    selected = box.multiselect(label, options)
    if selected:
        filtered = filtered[filtered[column].astype(str).isin(selected)]

query = st.text_input("Search Patient ID, Name, Diagnosis or ICD").strip().lower()
if query:
    mask = pd.Series(False, index=filtered.index)
    for column in ["Patient Id", "Patient Name", "Diagnoses", "ICD Codes"]:
        if column in filtered:
            mask |= filtered[column].astype(str).str.lower().str.contains(query, regex=False)
    filtered = filtered[mask]

priority = filtered[filtered["Actionable for Call"].fillna(False) & filtered["Priority Level"].eq("HIGH")].sort_values(
    ["Risk Score", "Logistic Readmission Probability"], ascending=False, na_position="last"
)
boxes = st.columns(7)
values = [
    len(filtered),
    len(priority),
    int(filtered["Priority Level"].eq("MODERATE").sum()),
    int(filtered["Priority Level"].eq("LOW").sum()),
    int(filtered["Operational Status"].eq("NON_ACTIONABLE").sum()),
    int(filtered["Operational Status"].eq("EXCLUDED").sum()),
    int(pd.to_numeric(filtered.get("Total Unresolved Alerts", 0), errors="coerce").fillna(0).sum()),
]
for box, label, value in zip(boxes, ["Filtered", "Actionable High", "Moderate", "Low", "Stopped/Aborted", "Excluded", "Unresolved"], values):
    box.metric(label, value)

summary_cols = [
    c for c in [
        "Patient Id", "Patient Name", "Age", "Gender", "Phone No", "Engagement Status",
        "Priority Level", "AI Severity", "Risk Score",
        "Logistic Readmission Probability", "Logistic Prediction",
        "Risk Rationale", "Clinical Trend", "Peak Severity", "Latest Documented Severity",
        "Clinical Course", "LLM Assessment", "LLM Status",
        "Hospital Stay Days", "Days Discharge To First Symptom", "Days Discharge To Latest Symptom",
        "Care Owner", "Recommended Action",
    ]
    if c in filtered
]

t1, t2, t3, t4, t5 = st.tabs(["🚨 Actionable High", "👤 Patient Drill-down", "📊 All Patients", "📈 Model", "✉️ Report"])

with t1:
    if priority.empty:
        st.info("No actionable high-priority patients.")
    else:
        st.dataframe(priority[summary_cols], use_container_width=True, hide_index=True, height=520)
    st.download_button("Download Priority CSV", priority.to_csv(index=False).encode("utf-8-sig"), f"actionable_high_{TODAY}.csv", "text/csv")

with t2:
    if filtered.empty:
        st.info("No matching patients found.")
    else:
        option_pairs = []
        seen_labels = set()
        for pos, (df_idx, r) in enumerate(filtered.iterrows()):
            pid = clean_text(r.get("Patient Id", ""))
            pname = clean_text(r.get("Patient Name", ""))
            prio = clean_text(r.get("Priority Level", ""))
            prob = r.get("Logistic Readmission Probability", "N/A")
            base_lbl = f"{pid} | {pname} | {prio} | Readm: {prob}%"
            lbl = base_lbl if base_lbl not in seen_labels else f"{base_lbl} (#{pos + 1})"
            seen_labels.add(lbl)
            option_pairs.append((lbl, df_idx, patient_cache_key(r, df_idx)))

        option_labels = [p[0] for p in option_pairs]
        label_to_meta = {p[0]: (p[1], p[2]) for p in option_pairs}
        pkey_to_label = {p[2]: p[0] for p in option_pairs}

        current_pid = st.session_state.active_drilldown_pid
        default_idx = 0
        if current_pid and current_pid in pkey_to_label:
            default_idx = option_labels.index(pkey_to_label[current_pid])

        chosen_label = st.selectbox("Select patient", option_labels, index=default_idx)
        patient_idx, pkey = label_to_meta[chosen_label]
        st.session_state.active_drilldown_pid = pkey
        patient = filtered.loc[patient_idx]

        top_l, top_r = st.columns([2, 5])
        with top_l:
            if st.button("✨ Generate LLM Clinical Assessment", type="primary", key=f"llm_btn_{pkey}"):
                with st.spinner("Analyzing timeline, call history, and clinical signals..."):
                    st.session_state.active_drilldown_pid = pkey
                    llm_res = generate_selected_patient_llm(patient, api_key, model_name)
                    st.session_state.patient_llm_cache[pkey] = llm_res
                    st.rerun()
        with top_r:
            st.caption(
                f"Patient: **{clean_text(patient.get('Patient Name', ''))}** (`{clean_text(patient.get('Patient Id', ''))}`) · "
                f"Engagement: **{clean_text(patient.get('Engagement Status', 'N/A'))}** · "
                f"LLM: **{clean_text(patient.get('LLM Status', 'ON_DEMAND'))}** (`{model_name}`)"
            )

        if clean_text(patient.get("LLM Error", "")):
            st.error(f"LLM Error: {patient.get('LLM Error')}")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Priority / Severity", f"{patient.get('Priority Level', 'N/A')} · {patient.get('AI Severity', 'N/A')}")
        prob_val = patient.get("Logistic Readmission Probability")
        m2.metric("Readmission Prob", f"{prob_val}%" if pd.notna(prob_val) else "N/A")
        m3.metric("Peak → Latest", f"{patient.get('Peak Severity', 'N/A')} → {patient.get('Latest Documented Severity', 'N/A')}")
        m4.metric("Clinical Trend", patient.get("Clinical Trend", "N/A"))
        m5.metric("Care Owner", patient.get("Care Owner", "Unassigned"))

        why_text = clean_text(patient.get("Risk Rationale", ""))
        if patient.get("Priority Level") == "HIGH":
            st.error(f"**Why High Priority:** {why_text}")
        elif patient.get("Priority Level") == "MODERATE":
            st.warning(f"**Why Moderate Priority:** {why_text}")
        else:
            st.info(f"**Assessment Summary:** {why_text}")

        st.success(f"**Recommended Action:** {clean_text(patient.get('Recommended Action', ''))}")

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown("### 📋 Chronology, Calls & Clinical Course")
                st.markdown(str(patient.get("Clinical Course", "")).replace("\n", "  \n"))
        with c2:
            with st.container(border=True):
                st.markdown("### 🩺 Clear Clinical Explanation & Gaps")
                st.markdown(str(patient.get("LLM Assessment", "")).replace("\n", "  \n"))

        detail_sections = {
            "👤 Profile & Engagement": [
                "Patient Id", "Patient Name", "Gender", "Age", "Phone No", "Alternate No",
                "Email Id", "Profile Creation Date", "Status", "Engagement Status",
                "Operational Status", "Patient Type", "Plan Name",
            ],
            "🏥 Admission, Discharge & Readmission Model": [
                "Total Admissions", "First Admission Date", "Latest Admission Date", "All Admission Dates",
                "First Discharge Date", "Latest Discharge Date", "All Discharge Dates",
                "Hospital Stay Days", "Admission Discharge Details", "Hospital Names",
                "Specialties", "Diagnoses", "ICD Codes",
                "Multiple Readmission Identifier", "Actual Multiple Readmission",
                "Logistic Readmission Probability", "Logistic Prediction", "Logistic Model Basis",
            ],
            "🩺 Symptoms & Alerts": [
                "Total Symptoms", "First Symptom Date", "Latest Symptom Date",
                "Days Discharge To First Symptom", "Days Discharge To Latest Symptom",
                "All Symptoms", "Symptoms With Dates", "Symptom Sources",
                "Total Alerts", "Total Critical Alerts", "Total Non Critical Alerts",
                "Total Resolved Alerts", "Total Unresolved Alerts",
                "Total OPD Suggested", "Total Emergency Suggested",
                "First Alert Date", "Latest Alert Date", "Alert Details",
            ],
            "📞 HC & LCM Care Follow-up": [
                "LCM Name", "LCM Onboarding Date", "LCM First Call Attempt", "LCM First Call Completed",
                "LCM Total Call Attempts", "LCM Total Calls Completed", "LCM Call Attempt Status", "LCM Call Completion Status",
                "HC Name", "HC Onboarding Date", "HC First Call Attempt", "HC First Call Completed",
                "HC Total Call Attempts", "HC Total Calls Completed", "HC Call Attempt Status", "HC Call Completion Status",
            ],
        }
        for sec_title, sec_fields in detail_sections.items():
            present = [f for f in sec_fields if f in patient.index]
            if present:
                with st.expander(sec_title, expanded=(sec_title in {"🩺 Symptoms & Alerts", "📞 HC & LCM Care Follow-up"})):
                    sec_df = pd.DataFrame({"Field": present, "Value": [clean_text(patient[f]) for f in present]})
                    st.dataframe(sec_df, use_container_width=True, hide_index=True)

with t3:
    st.dataframe(filtered[summary_cols], use_container_width=True, hide_index=True, height=520)

with t4:
    st.subheader("📈 Logistic Regression Model Summary")
    st.json({k: v for k, v in model_info.items() if k != "top_features"})
    top_feats = model_info.get("top_features", [])
    if top_feats:
        st.markdown("**Top Logistic Regression Feature Coefficients**")
        st.dataframe(pd.DataFrame(top_feats), use_container_width=True, hide_index=True)

with t5:
    excel_bytes = excel_report(priority, filtered)
    body_html = html_report(priority, filtered, run_time)
    attachment_name = f"Post_Discharge_Actionable_Report_{TODAY}.xlsx"

    st.download_button(
        "📥 Download Excel Report",
        data=excel_bytes,
        file_name=attachment_name,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.components.v1.html(body_html, height=420, scrolling=True)

    if st.button("📤 Send Report via SendGrid", type="primary"):
        to_list = email_list(to_raw)
        cc_list = email_list(cc_raw)
        bcc_list = email_list(bcc_raw)
        all_rcpts = list(dict.fromkeys(to_list + cc_list + bcc_list))

        if not sendgrid_key.strip():
            st.error("SendGrid API Key is missing.")
        elif not valid_email(sender_email):
            st.error("Enter a valid Verified Sender Email.")
        elif not all_rcpts:
            st.error("Enter at least one valid To, CC, or BCC email address.")
        else:
            try:
                msg = create_email(
                    sender=sender_email.strip(),
                    recipients=to_list or all_rcpts,
                    cc=cc_list,
                    bcc=bcc_list,
                    body=body_html,
                    attachment=excel_bytes,
                    attachment_name=attachment_name,
                )
                with smtplib.SMTP(SMTP_SERVER, SMTP_PORT, timeout=60) as server:
                    server.ehlo()
                    server.starttls()
                    server.ehlo()
                    server.login("apikey", sendgrid_key.strip())
                    server.sendmail(sender_email.strip(), all_rcpts, msg.as_string())
                st.success(f"Report sent via SendGrid at {datetime.now().strftime('%d-%b-%Y %I:%M %p')}")
            except Exception as err:
                st.error(f"SendGrid send failed: {err}")
