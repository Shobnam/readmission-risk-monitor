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

APP_VERSION = "2026-12-01-clinical-course-v1"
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
st.caption("Formal LLM clinical course + Logistic Regression multiple-readmission probability + actionable calling queue")


def get_secret(key, default=""):
    try:
        return str(st.secrets[key]) if key in st.secrets else os.getenv(key, default)
    except Exception:
        return os.getenv(key, default)


def clean_text(value):
    if pd.isna(value):
        return ""
    return " ".join(str(value).replace("\xa0", " ").replace("\r", " ").replace("\n", " ").split())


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
            fallback = out[col].apply(clean_text)
            out[col] = parsed.dt.strftime("%Y-%m-%d").fillna(fallback)
    return out


@st.cache_data(show_spinner=False)
def load_file(file_bytes, file_name, cache_version):
    name = file_name.lower()
    bio = io.BytesIO(file_bytes)
    if name.endswith(".xlsx"):
        df = pd.read_excel(bio, engine="openpyxl")
    elif name.endswith(".xls"):
        df = pd.read_excel(bio)
    else:
        raw = file_bytes.decode("utf-8", errors="replace")
        sep = "\t" if "\t" in (raw.splitlines()[0] if raw.splitlines() else "") else ","
        df = pd.read_csv(io.BytesIO(file_bytes), sep=sep, low_memory=False)
    df.columns = [clean_text(c) for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()].copy()
    return format_dates(df)


def num_value(row, column, default=0.0):
    value = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
    return default if pd.isna(value) else float(value)


def engagement_status(row):
    return clean_text(row.get("Engagement Status", "")).upper()


def add_operational_fields(df):
    out = df.copy()
    status = out.get("Engagement Status", pd.Series("", index=out.index)).fillna("").astype(str).str.strip().str.upper()
    out["Operational Status"] = np.select(
        [status.isin(ACTIONABLE), status.isin(NON_ACTIONABLE), status.isin(EXCLUDED), status.eq("")],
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
        if start in out.columns and end in out.columns:
            out[result] = (parse_date_series(out[end]) - parse_date_series(out[start])).dt.days
        else:
            out[result] = np.nan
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
    text = clean_text(value)
    low = text.lower()
    if low.startswith("yes") and "member id" in low:
        return text[low.find("member id") + len("member id"):].strip().upper()
    return ""


def fallback_assessment(row):
    status = engagement_status(row)
    empty_timeline = {
        "Peak Severity": "N/A", "Latest Documented Severity": "N/A",
        "Clinical Trend": "Insufficient data", "Clinical Course": "No LLM clinical course was generated.",
        "LLM Assessment": "No LLM clinical assessment was generated.",
    }
    if status in EXCLUDED:
        return {
            "AI Severity": "N/A", "Readmission Risk": "N/A", "Risk Score": np.nan,
            "Priority Level": "EXCLUDED", "Risk Rationale": "Patient marked DECEASED and excluded from scoring.",
            **empty_timeline,
        }
    age = num_value(row, "Age")
    critical = num_value(row, "Total Critical Alerts")
    unresolved = num_value(row, "Total Unresolved Alerts")
    emergency = num_value(row, "Total Emergency Suggested")
    symptoms_count = num_value(row, "Total Symptoms")
    admissions = num_value(row, "Total Admissions", 1)
    symptoms = clean_text(row.get("All Symptoms", "")).lower()
    diagnosis = clean_text(row.get("Diagnoses", "")).lower()
    red_flags = ["chest pain", "shortness of breath", "breathless", "bleeding", "severe pain", "fever", "syncope", "fainting", "confusion", "swelling", "fluid overload"]
    high_diagnoses = ["ckd", "kidney", "heart", "cardiac", "respiratory", "sepsis", "stroke"]
    score, reasons = 15, []
    if critical > 0 or emergency > 0:
        score += 45; reasons.append("Critical or emergency alert")
    if unresolved > 0:
        score += 20; reasons.append(f"{int(unresolved)} unresolved alert(s)")
    if any(term in symptoms for term in red_flags):
        score += 35; reasons.append("Red-flag symptom")
    elif symptoms_count > 0 and "fine" not in symptoms:
        score += 15; reasons.append("Active symptom")
    if any(term in diagnosis for term in high_diagnoses):
        score += 20; reasons.append("High-acuity recorded diagnosis")
    if age >= 65:
        score += 15; reasons.append("Age 65+")
    if admissions > 1:
        score += 10; reasons.append("Repeat admission history")
    if status == "DELAYED" or "PENDING" in status:
        score += 10; reasons.append(f"Engagement status: {status}")
    score = min(100, int(score))
    severity, risk, priority = ("High", "High", "HIGH") if score >= 65 else (("Moderate", "Medium", "MODERATE") if score >= 38 else ("Low", "Low", "LOW"))
    return {
        "AI Severity": severity, "Readmission Risk": risk, "Risk Score": score,
        "Priority Level": priority, "Risk Rationale": "; ".join(reasons or ["No acute documented signal"]),
        "Peak Severity": severity, "Latest Documented Severity": severity,
        "Clinical Trend": "Not assessed by LLM",
        "Clinical Course": "Enable Gemini LLM to generate the formal patient-specific clinical course.",
        "LLM Assessment": "Enable Gemini LLM to generate the formal patient-specific assessment.",
    }


def compact_record(index, row):
    fields = [
        "Patient Id", "Age", "Gender", "Engagement Status", "Profile Creation Date",
        "First Admission Date", "Latest Admission Date", "All Admission Dates",
        "First Discharge Date", "Latest Discharge Date", "All Discharge Dates",
        "Admission Discharge Details", "Total Admissions", "Hospital Names", "Specialties",
        "Diagnoses", "ICD Codes", "First Symptom Date", "Latest Symptom Date",
        "All Symptoms", "All Symptom Dates", "Symptoms With Dates", "Symptom Sources",
        "First Alert Date", "Latest Alert Date", "All Alert Dates", "Alert Details",
        "Total Alerts", "Total Critical Alerts", "Total Resolved Alerts",
        "Total Unresolved Alerts", "Total OPD Suggested", "Total Emergency Suggested",
        "HC Call Details", "LCM Call Details", "HC Call Completion Status", "LCM Call Completion Status",
    ]
    return {"row_idx": int(index), **{field: row.get(field, "") for field in fields}}


def llm_assess_batch(items, client, model_name):
    fallback = {item["row_idx"]: fallback_assessment(item["row"]) for item in items}
    if not items or client is None:
        return fallback
    records = [compact_record(item["row_idx"], item["row"]) for item in items]
    prompt = """
You are a clinical post-discharge triage assistant. Assess each patient independently using only the supplied record.
Do not diagnose, invent dates, invent improvement, or treat missing data as a negative finding.

Reconstruct the chronological course in formal English:
1. State the latest relevant admission date and discharge date.
2. Calculate and state the documented length of stay in calendar days when both dates are available.
3. For every clearly dated symptom or alert, calculate the number of calendar days after the relevant discharge.
4. Describe each event in order, for example: "Day 9 after discharge: Shortness of breath was reported. Based on the available record, this represents a High clinical concern."
5. If a later entry says Better, Fine, Improved, Same, Persistent, Worse, or similar, explicitly compare it with the previous documented event.
6. Separate Peak Severity from Latest Documented Severity.
7. Set Clinical Trend to one of: Improving, Stable, Worsening, Fluctuating, No subsequent update, Insufficient data.
8. The latest documented status is not the patient's real-time condition.
9. Engagement status must not determine clinical severity. JOURNEY_STOPPED and ONBOARDING_ABORTED are non-callable but may retain historical severity.
10. Use formal, concise English.

Return only a valid JSON array. Each object must contain:
row_idx, severity (Low/Moderate/High/Critical), readmission_risk (Low/Medium/High), risk_score (0-100),
rationale (one concise evidence-based sentence), peak_severity (Low/Moderate/High/Critical),
latest_documented_severity (Low/Moderate/High/Critical/Insufficient data),
clinical_trend (Improving/Stable/Worsening/Fluctuating/No subsequent update/Insufficient data),
clinical_course (formal multi-line text beginning with "Clinical Course:" and including Admission, Discharge, Length of Stay, and each dated event),
llm_assessment (a concise formal paragraph summarizing what occurred, when it occurred, and the documented direction of change).

Patient records:
""" + json.dumps(records, default=str)
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        parsed = json.loads(response.text)
        if not isinstance(parsed, list):
            return fallback
        output = dict(fallback)
        for entry in parsed:
            if not isinstance(entry, dict) or "row_idx" not in entry:
                continue
            idx = int(entry["row_idx"])
            if idx not in fallback:
                continue
            base = fallback[idx]
            score = max(0, min(100, int(entry.get("risk_score", base["Risk Score"]))))
            severity = str(entry.get("severity", base["AI Severity"])).title()
            risk = str(entry.get("readmission_risk", base["Readmission Risk"])).title()
            priority = "HIGH" if severity in {"High", "Critical"} or risk == "High" or score >= 65 else ("MODERATE" if severity == "Moderate" or risk == "Medium" or score >= 38 else "LOW")
            output[idx] = {
                "AI Severity": severity,
                "Readmission Risk": risk,
                "Risk Score": score,
                "Priority Level": priority,
                "Risk Rationale": clean_text(entry.get("rationale", base["Risk Rationale"])),
                "Peak Severity": str(entry.get("peak_severity", severity)).title(),
                "Latest Documented Severity": str(entry.get("latest_documented_severity", severity)).title(),
                "Clinical Trend": str(entry.get("clinical_trend", "Insufficient data")),
                "Clinical Course": str(entry.get("clinical_course", base["Clinical Course"])).strip(),
                "LLM Assessment": str(entry.get("llm_assessment", base["LLM Assessment"])).strip(),
            }
        return output
    except Exception:
        return fallback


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
    numeric = [c for c in NUM_FEATURES if c in out.columns]
    categorical = [c for c in CAT_FEATURES if c in out.columns]
    X = out[numeric + categorical].copy()
    for col in numeric:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in categorical:
        X[col] = X[col].fillna("Missing").astype(str).str.slice(0, 250)
    transforms = []
    if numeric:
        transforms.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric))
    if categorical:
        transforms.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2))]), categorical))
    pipeline = Pipeline([("prep", ColumnTransformer(transforms)), ("model", LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear"))])
    patient_group = out.get("Patient Id", pd.Series("", index=out.index)).fillna("").astype(str).str.upper().str.strip()
    groups = patient_group.copy()
    groups.loc[out["Readmission Member ID"].ne("")] = out.loc[out["Readmission Member ID"].ne(""), "Readmission Member ID"]
    missing = groups.eq("") | groups.isin({"NAN", "NONE", "<NA>"})
    groups.loc[missing] = [f"ROW_{i}" for i in groups.index[missing]]
    train_groups = groups.loc[mask]
    folds = min(5, int(y.value_counts().min()), int(train_groups.nunique()))
    if folds < 2:
        info["message"] = "Not enough distinct patient/member groups for validation."
        return out, info
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    oof = cross_val_predict(pipeline, X.loc[mask], y, cv=cv, groups=train_groups, method="predict_proba")[:, 1]
    prediction = (oof >= threshold).astype(int)
    pipeline.fit(X.loc[mask], y)
    probability = pipeline.predict_proba(X)[:, 1]
    out["Logistic Readmission Probability"] = np.round(probability * 100, 1)
    out.loc[mask, "Logistic Readmission Probability"] = np.round(oof * 100, 1)
    out.loc[mask, "Logistic Model Basis"] = f"{folds}-fold grouped out-of-fold probability"
    out.loc[~mask, "Logistic Model Basis"] = "Full-model probability for unlabeled row"
    out["Logistic Prediction"] = np.where(out["Logistic Readmission Probability"] >= threshold * 100, "Likely Yes", "Likely No")
    out.loc[status.isin(EXCLUDED), ["Logistic Readmission Probability", "Logistic Prediction"]] = [np.nan, "Excluded"]
    info.update({
        "status": "trained", "rows": int(mask.sum()), "groups": int(train_groups.nunique()), "folds": folds,
        "auc": float(roc_auc_score(y, oof)), "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)), "f1": float(f1_score(y, prediction, zero_division=0)),
    })
    return out, info


def care_owner(row):
    if row.get("Operational Status") != "ACTIONABLE":
        return "No Active Follow-up"
    hc, lcm = clean_text(row.get("HC Name", "")), clean_text(row.get("LCM Name", ""))
    return lcm if num_value(row, "Total Unresolved Alerts") > 0 and lcm else (hc or lcm or "Unassigned")


def recommended_action(row):
    status = engagement_status(row)
    name = clean_text(row.get("Patient Name", "patient")) or "patient"
    if status == "DECEASED":
        return "No follow-up; the patient is marked DECEASED."
    if status in NON_ACTIONABLE:
        return f"No outbound call; engagement status is {status}. Retain the clinical course for historical review only."
    if row.get("Operational Status") != "ACTIONABLE":
        return f"Verify the engagement status before outreach ({status or 'blank'})."
    if row.get("AI Severity") in {"High", "Critical"}:
        return f"Arrange an urgent care-team review for {name}; verify the latest symptoms and unresolved alerts."
    if row.get("AI Severity") == "Moderate":
        return f"Prioritize follow-up with {name} and verify the latest documented clinical status."
    return f"Continue routine post-discharge follow-up with {name}."


@st.cache_data(show_spinner=False)
def score_data(df_json, api_key, use_llm, model_name, batch_size, only_elevated, use_logistic, threshold, cache_version):
    df = add_operational_fields(pd.read_json(io.StringIO(df_json), orient="split"))
    rows = [row for _, row in df.iterrows()]
    results = [fallback_assessment(row) for row in rows]
    if use_llm and api_key and genai is not None:
        client = genai.Client(api_key=api_key)
        candidates = []
        for idx, row in enumerate(rows):
            if engagement_status(row) in EXCLUDED:
                continue
            signal = results[idx]["Risk Score"] >= 30 or num_value(row, "Total Symptoms") > 0 or num_value(row, "Total Alerts") > 0 or engagement_status(row) in ACTIONABLE
            if not only_elevated or signal:
                candidates.append({"row_idx": idx, "row": row})
        for start in range(0, len(candidates), batch_size):
            batch_result = llm_assess_batch(candidates[start:start + batch_size], client, model_name)
            for idx, value in batch_result.items():
                results[idx] = value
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
    scored["Care Owner"] = scored.apply(care_owner, axis=1)
    scored["Recommended Action"] = scored.apply(recommended_action, axis=1)
    return format_dates(scored), model_info


def valid_email(value):
    email = parseaddr(clean_text(value))[1]
    return bool(email and "@" in email and "." in email.split("@")[-1])


def email_list(value):
    return list(dict.fromkeys(item.strip() for item in str(value or "").replace(";", ",").split(",") if valid_email(item)))


def excel_report(priority_df, all_df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        priority_df.to_excel(writer, sheet_name="Actionable_High_Priority", index=False)
        all_df.to_excel(writer, sheet_name="All_Assessed_Patients", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
    return output.getvalue()


def html_report(priority_df, all_df, run_time):
    rows = ""
    for _, row in priority_df.head(100).iterrows():
        rows += "<tr>" + "".join(f"<td>{escape(str(row.get(col, '')))}</td>" for col in ["Patient Id", "Patient Name", "AI Severity", "Peak Severity", "Latest Documented Severity", "Clinical Trend", "Risk Score", "Care Owner"]) + "</tr>"
    return f"""<html><body style='font-family:Arial'><h2>Actionable Post-Discharge High-Risk Report</h2><p>{escape(run_time)} | Total: {len(all_df)} | Actionable High: {len(priority_df)}</p><table border='1' cellpadding='5' cellspacing='0'><tr><th>Patient ID</th><th>Name</th><th>Severity</th><th>Peak</th><th>Latest</th><th>Trend</th><th>Score</th><th>Owner</th></tr>{rows or '<tr><td colspan="8">No actionable high-priority patients.</td></tr>'}</table><p>AI and model outputs support triage and require care-team review.</p></body></html>"""


def create_email(sender, recipients, cc, bcc, body, attachment, attachment_name):
    message = MIMEMultipart("mixed")
    message["From"] = formataddr(("Post-Discharge Care Monitor", sender))
    message["To"] = ", ".join(recipients)
    if cc: message["Cc"] = ", ".join(cc)
    if bcc: message["Bcc"] = ", ".join(bcc)
    message["Subject"] = f"Post-Discharge Actionable High-Risk Report - {date.today().isoformat()}"
    alternative = MIMEMultipart("alternative")
    alternative.attach(MIMEText("The post-discharge report is attached.", "plain", "utf-8"))
    alternative.attach(MIMEText(body, "html", "utf-8"))
    message.attach(alternative)
    file_part = MIMEApplication(attachment, _subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    file_part.add_header("Content-Disposition", "attachment", filename=attachment_name)
    message.attach(file_part)
    return message


TODAY = date.today().isoformat()
for key, value in {"uploaded_bytes": None, "uploaded_name": None, "uploaded_date": None, "scored": None, "model_info": None, "signature": None, "run_time": None, "app_version": None}.items():
    st.session_state.setdefault(key, value)
if st.session_state.app_version != APP_VERSION:
    st.session_state.scored = None
    st.session_state.model_info = None
    st.session_state.signature = None
    st.session_state.app_version = APP_VERSION
    st.cache_data.clear()
if st.session_state.uploaded_bytes is not None and st.session_state.uploaded_date != TODAY:
    for key in ["uploaded_bytes", "uploaded_name", "uploaded_date", "scored", "model_info"]:
        st.session_state[key] = None

with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("Gemini API Key", value=get_secret("GEMINI_API_KEY"), type="password")
    use_llm = st.checkbox("Use Gemini clinical-course assessment", value=bool(api_key))
    model_name = st.selectbox("Gemini Model", ["gemini-2.5-flash", "gemini-2.5-pro"])
    batch_size = st.slider("Patients per batch", 5, 30, 15, 5)
    only_elevated = st.checkbox("LLM only on active/elevated rows", value=True)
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
    st.rerun()
else:
    col1, col2, col3 = st.columns([4, 2, 1])
    col1.success(st.session_state.uploaded_name)
    col2.info(TODAY)
    if col3.button("Remove"):
        for key in ["uploaded_bytes", "uploaded_name", "uploaded_date", "scored", "model_info"]:
            st.session_state[key] = None
        st.rerun()

try:
    raw_df = load_file(st.session_state.uploaded_bytes, st.session_state.uploaded_name, APP_VERSION)
except Exception as error:
    st.exception(error)
    st.stop()

target_col = next((c for c in raw_df.columns if clean_text(c).lower() == "multiple readmission identifier"), None)
if target_col:
    target_check = raw_df[target_col].apply(readmission_target)
    raw_yes = int(target_check.eq(1).sum())
    raw_no = int(target_check.eq(0).sum())
    raw_unknown = int(target_check.isna().sum())
    st.info(f"Uploaded file target check → Yes: {raw_yes} | No: {raw_no} | Blank/Unknown: {raw_unknown}")
else:
    raw_yes = raw_no = 0
    raw_unknown = len(raw_df)
    st.warning("Multiple Readmission Identifier column was not found. Clinical-course assessment can still run.")

signature = (APP_VERSION, use_llm, model_name, batch_size, only_elevated, use_logistic, threshold)
if st.button("🚀 Run Assessment", type="primary") or st.session_state.scored is None or signature != st.session_state.signature:
    with st.spinner("Generating formal clinical courses and readmission probabilities..."):
        scored, model_info = score_data(raw_df.to_json(orient="split", date_format="iso"), api_key, use_llm, model_name, batch_size, only_elevated, use_logistic, threshold, APP_VERSION)
        st.session_state.scored = scored
        st.session_state.model_info = model_info
        st.session_state.signature = signature
        st.session_state.run_time = datetime.now().strftime("%d-%b-%Y %I:%M %p")

scored = st.session_state.scored
model_info = st.session_state.model_info or {}
run_time = st.session_state.run_time or datetime.now().strftime("%d-%b-%Y %I:%M %p")
if use_llm and not api_key:
    st.warning("Gemini API Key is missing. Formal Clinical Course fields currently contain fallback text.")
if model_info.get("status") == "trained":
    st.success(f"Logistic model trained on {model_info['rows']} rows using {model_info['folds']}-fold grouped validation.")
    boxes = st.columns(5)
    for box, (label, key) in zip(boxes, [("ROC-AUC", "auc"), ("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")]):
        box.metric(label, f"{model_info[key]:.3f}")
elif use_logistic:
    st.warning(model_info.get("message", "Logistic model unavailable."))

filtered = scored.copy()
filter_specs = [("Priority Level", "Priority"), ("AI Severity", "Severity"), ("Clinical Trend", "Clinical Trend"), ("Engagement Status", "Engagement"), ("Operational Status", "Actionability")]
for box, (column, label) in zip(st.columns(5), filter_specs):
    options = sorted(filtered[column].dropna().astype(str).unique()) if column in filtered.columns else []
    selected = box.multiselect(label, options)
    if selected:
        filtered = filtered[filtered[column].astype(str).isin(selected)]
query = st.text_input("Search Patient ID, Name, Diagnosis or ICD").strip().lower()
if query:
    mask = pd.Series(False, index=filtered.index)
    for column in ["Patient Id", "Patient Name", "Diagnoses", "ICD Codes"]:
        if column in filtered.columns:
            mask |= filtered[column].astype(str).str.lower().str.contains(query, regex=False)
    filtered = filtered[mask]

priority_df = filtered[filtered["Actionable for Call"].fillna(False) & filtered["Priority Level"].eq("HIGH")].sort_values(["Risk Score", "Logistic Readmission Probability"], ascending=False, na_position="last")
metric_boxes = st.columns(7)
metric_values = [len(filtered), len(priority_df), int(filtered["Priority Level"].eq("MODERATE").sum()), int(filtered["Priority Level"].eq("LOW").sum()), int(filtered["Operational Status"].eq("NON_ACTIONABLE").sum()), int(filtered["Operational Status"].eq("EXCLUDED").sum()), int(pd.to_numeric(filtered.get("Total Unresolved Alerts", 0), errors="coerce").fillna(0).sum())]
for box, label, value in zip(metric_boxes, ["Filtered", "Actionable High", "Moderate", "Low", "Stopped/Aborted", "Excluded", "Unresolved"], metric_values):
    box.metric(label, value)

summary_cols = [c for c in [
    "Patient Id", "Patient Name", "Age", "Gender", "Phone No", "Engagement Status",
    "AI Severity", "Peak Severity", "Latest Documented Severity", "Clinical Trend",
    "Risk Score", "Priority Level", "Clinical Course", "LLM Assessment", "Risk Rationale",
    "Hospital Stay Days", "Days Discharge To First Symptom", "Days Discharge To Latest Symptom",
    "Days Discharge To First Alert", "Days Discharge To Latest Alert",
    "Logistic Readmission Probability", "Logistic Prediction", "Care Owner", "Recommended Action",
] if c in filtered.columns]

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🚨 Actionable High", "👤 Patient Drill-down", "📊 All Patients", "📈 Model", "✉️ Report"])
with tab1:
    if priority_df.empty:
        st.info("No actionable high-priority patients.")
    else:
        st.dataframe(priority_df[summary_cols], use_container_width=True, hide_index=True, height=520)
    st.download_button("Download Priority CSV", priority_df.to_csv(index=False).encode("utf-8-sig"), f"actionable_high_{TODAY}.csv", "text/csv")

with tab2:
    if filtered.empty:
        st.info("No patients found.")
    else:
        labels = filtered.apply(lambda row: f"{row.get('Patient Id', '')} | {row.get('Patient Name', '')} | {row.get('AI Severity', '')} | {row.get('Clinical Trend', '')}", axis=1).tolist()
        selected_index = st.selectbox("Select patient", range(len(labels)), format_func=lambda i: labels[i])
        patient = filtered.iloc[selected_index]
        cards = st.columns(6)
        values = [patient.get("Peak Severity", "N/A"), patient.get("Latest Documented Severity", "N/A"), patient.get("Clinical Trend", "N/A"), patient.get("Risk Score", "N/A"), patient.get("Logistic Readmission Probability", "N/A"), patient.get("Care Owner", "N/A")]
        for box, label, value in zip(cards, ["Peak Severity", "Latest Severity", "Trend", "Risk Score", "Logistic %", "Owner"], values):
            box.metric(label, value)
        st.markdown("### 🤖 LLM Clinical Assessment")
        clinical_course = str(patient.get("Clinical Course", "No clinical course available."))
        st.markdown(clinical_course.replace("\n", "  \n"))
        st.markdown("**LLM Assessment:**")
        st.write(patient.get("LLM Assessment", ""))
        st.info(f"Recommended Action: {patient.get('Recommended Action', '')}")
        details = [
            "Patient Id", "Patient Name", "Engagement Status", "First Admission Date", "Latest Admission Date",
            "All Admission Dates", "First Discharge Date", "Latest Discharge Date", "All Discharge Dates",
            "Admission Discharge Details", "Symptoms With Dates", "All Symptom Dates", "All Symptoms",
            "Alert Details", "Diagnoses", "ICD Codes", "HC Call Details", "LCM Call Details",
            "Multiple Readmission Identifier", "Logistic Readmission Probability", "Logistic Prediction",
        ]
        present = [field for field in details if field in patient.index]
        with st.expander("Source data used for the assessment"):
            st.dataframe(pd.DataFrame({"Field": present, "Value": [str(patient[field]) for field in present]}), use_container_width=True, hide_index=True)

with tab3:
    st.dataframe(filtered[summary_cols], use_container_width=True, hide_index=True, height=560)

with tab4:
    st.code("Yes - Member ID... = 1\nNo = 0\nBlank/other = excluded from training")
    st.write("The model uses grouped validation so repeated patient/member records stay within the same fold. The target and member ID are not predictors.")
    st.json(model_info)

with tab5:
    report_bytes = excel_report(priority_df, filtered)
    report_html = html_report(priority_df, filtered, run_time)
    report_name = f"Post_Discharge_Risk_Report_{TODAY}.xlsx"
    st.download_button("Download Excel Report", report_bytes, report_name, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.components.v1.html(report_html, height=420, scrolling=True)
    if st.button("Send via SendGrid", type="primary"):
        to_list, cc_list, bcc_list = email_list(to_raw), email_list(cc_raw), email_list(bcc_raw)
        all_recipients = list(dict.fromkeys(to_list + cc_list + bcc_list))
        if not sendgrid_key.strip():
            st.error("SendGrid API Key is missing.")
        elif not valid_email(sender_email):
            st.error("Enter a valid verified sender email.")
        elif not all_recipients:
            st.error("Enter at least one valid recipient.")
        else:
            try:
                message = create_email(sender_email, to_list or all_recipients, cc_list, bcc_list, report_html, report_bytes, report_name)
                server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT, timeout=60)
                server.ehlo(); server.starttls(); server.ehlo(); server.login("apikey", sendgrid_key.strip())
                server.sendmail(sender_email, all_recipients, message.as_string()); server.quit()
                st.success("Report sent successfully.")
            except Exception as error:
                st.error(f"Send failed: {error}")
