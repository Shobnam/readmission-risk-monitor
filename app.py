import io
import json
import os
import smtplib
from datetime import date, datetime
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr, parseaddr

import pandas as pd
import streamlit as st

try:
    from google import genai
except ImportError:
    genai = None

st.set_page_config(
    page_title="Post-Discharge Readmission & Severity Monitor",
    page_icon="🩺",
    layout="wide",
)
st.title("🩺 Post-Discharge Readmission & Severity Monitor")
st.caption("Patient file upload → Batch AI symptom & readmission risk scoring → Priority queue, drill-down & SendGrid alert report")

SMTP_SERVER = "smtp.sendgrid.net"
SMTP_PORT = 587
DEFAULT_SENDER = "shobnambegum@lupindigitalhealth.com"
DEFAULT_RECIPIENTS = "operationsteam@lupindigitalhealth.com"
DEFAULT_BCC = "shobnambegum@lupindigitalhealth.com"

DATE_COLS = [
    "Profile Creation Date",
    "LCM Onboarding Date",
    "HC Onboarding Date",
    "First Admission Date",
    "Latest Admission Date",
    "First Discharge Date",
    "Latest Discharge Date",
    "First Symptom Date",
    "Latest Symptom Date",
    "Latest Alert Date",
]


def get_secret(key, default=""):
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


def clean_df(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()].copy()
    return df


def format_date_columns(df):
    df = df.copy()
    for col in DATE_COLS:
        if col not in df.columns:
            continue
        s = df[col]
        num = pd.to_numeric(s, errors="coerce")
        excel_dates = pd.to_datetime(num.where(num > 20000), unit="D", origin="1899-12-30", errors="coerce")
        other_dates = pd.to_datetime(s.where(num.isna() | (num <= 20000)), errors="coerce")
        parsed = excel_dates.fillna(other_dates)
        cleaned_fallback = (
            s.astype(str)
            .str.strip()
            .replace({"None": "", "nan": "", "NaN": "", "NaT": "", "<NA>": ""})
        )
        df[col] = parsed.dt.strftime("%Y-%m-%d").fillna(cleaned_fallback)
    return df


@st.cache_data(show_spinner=False)
def parse_file_bytes(file_bytes, file_name):
    name = (file_name or "").lower()
    buf = io.BytesIO(file_bytes)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        df = pd.read_excel(buf, engine="openpyxl")
    else:
        raw = file_bytes.decode("utf-8", errors="replace")
        first_line = raw.splitlines()[0] if raw.splitlines() else ""
        sep = "\t" if "\t" in first_line else ","
        df = pd.read_csv(io.BytesIO(file_bytes), sep=sep, low_memory=False)
    df = clean_df(df)
    return format_date_columns(df)


def num_val(row, col, default=0.0):
    val = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
    return default if pd.isna(val) else float(val)


def fallback_assess_row(row):
    age = num_val(row, "Age", 0.0)
    crit_alerts = num_val(row, "Total Critical Alerts", 0.0)
    unres_alerts = num_val(row, "Total Unresolved Alerts", 0.0)
    emerg_sugg = num_val(row, "Total Emergency Suggested", 0.0)
    total_sym = num_val(row, "Total Symptoms", 0.0)
    admissions = num_val(row, "Total Admissions", 1.0)

    symptoms_txt = str(row.get("All Symptoms", "") or "").lower()
    diag_txt = str(row.get("Diagnoses", "") or "").lower()
    eng_status = str(row.get("Engagement Status", "") or "").upper()
    multi_readm = str(row.get("Multiple Readmission Identifier", "") or "").lower()

    high_sym_keywords = [
        "chest pain", "chest congestion", "shortness of breath", "breathless",
        "bleeding", "pain at op site", "severe pain", "fever", "syncope",
        "fainting", "confusion", "swelling", "fluid overload",
    ]
    has_red_flag_sym = any(k in symptoms_txt for k in high_sym_keywords)
    high_risk_diag = any(
        k in diag_txt for k in [
            "ckd", "kidney", "pancreas", "hepatitis", "cord compression",
            "heart", "cardiac", "respiratory", "sepsis", "stroke",
        ]
    )

    score = 15
    reasons = []

    if crit_alerts > 0 or emerg_sugg > 0:
        score += 45
        reasons.append("Critical/Emergency alert triggered")
    if unres_alerts > 0:
        score += 20
        reasons.append(f"{int(unres_alerts)} unresolved alert(s)")
    if has_red_flag_sym:
        score += 35
        reasons.append("High-risk post-discharge symptoms logged")
    elif total_sym > 0 and "fine" not in symptoms_txt:
        score += 15
        reasons.append("Active symptoms reported")
    if high_risk_diag:
        score += 20
        reasons.append("High-acuity clinical diagnosis")
    if age >= 65:
        score += 15
        reasons.append("Elderly patient (65+)")
    if admissions > 1 or "yes" in multi_readm:
        score += 10
        reasons.append("Repeat/multiple admission signal")
    if "pending" in eng_status:
        score += 10
        reasons.append(f"Engagement status: {eng_status}")

    score = min(100, int(score))

    if score >= 65:
        severity = "High"
        readmission_risk = "High"
        possibility = "HIGH"
    elif score >= 38:
        severity = "Moderate"
        readmission_risk = "Medium"
        possibility = "MODERATE"
    else:
        severity = "Low"
        readmission_risk = "Low"
        possibility = "LOW"

    if not reasons:
        reasons.append("No acute symptoms/alerts; routine post-discharge follow-up")

    return {
        "AI Severity": severity,
        "Readmission Risk": readmission_risk,
        "Risk Score": score,
        "Priority Level": possibility,
        "Risk Rationale": "; ".join(reasons),
    }


def compact_patient_record(idx, row):
    return {
        "row_idx": int(idx),
        "patient_id": row.get("Patient Id", ""),
        "age": row.get("Age", ""),
        "gender": row.get("Gender", ""),
        "plan_name": row.get("Plan Name", ""),
        "engagement_status": row.get("Engagement Status", ""),
        "first_discharge_date": row.get("First Discharge Date", ""),
        "latest_discharge_date": row.get("Latest Discharge Date", ""),
        "total_admissions": row.get("Total Admissions", ""),
        "diagnoses": row.get("Diagnoses", ""),
        "icd_codes": row.get("ICD Codes", ""),
        "total_symptoms": row.get("Total Symptoms", ""),
        "latest_symptom_date": row.get("Latest Symptom Date", ""),
        "all_symptoms": row.get("All Symptoms", ""),
        "symptoms_with_dates": row.get("Symptoms With Dates", ""),
        "total_critical_alerts": row.get("Total Critical Alerts", ""),
        "total_unresolved_alerts": row.get("Total Unresolved Alerts", ""),
        "total_emergency_suggested": row.get("Total Emergency Suggested", ""),
        "alert_details": row.get("Alert Details", ""),
        "hc_call_completion_status": row.get("HC Call Completion Status", ""),
        "lcm_call_completion_status": row.get("LCM Call Completion Status", ""),
        "multiple_readmission_identifier": row.get("Multiple Readmission Identifier", ""),
    }


def llm_assess_batch(batch_items, client, model_name="gemini-2.5-flash"):
    fallback_map = {item["row_idx"]: fallback_assess_row(item["row"]) for item in batch_items}
    if client is None or genai is None or not batch_items:
        return fallback_map

    records = [compact_patient_record(item["row_idx"], item["row"]) for item in batch_items]
    prompt = f"""
You are a clinical post-discharge risk triage assistant for a healthcare care team.
Assess symptom/clinical severity and readmission risk independently for EACH patient record below.
Do NOT invent facts not present in the record.
Return ONLY a valid JSON array where each element has:
- "row_idx": integer matching input "row_idx"
- "severity": one of ["Low", "Moderate", "High", "Critical"]
- "readmission_risk": one of ["Low", "Medium", "High"]
- "risk_score": integer 0 to 100
- "rationale": concise 1-sentence clinical & operational reason

Patient Records:
{json.dumps(records, default=str)}
"""
    try:
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
        parsed = json.loads(resp.text)
        if not isinstance(parsed, list):
            return fallback_map

        out = dict(fallback_map)
        for entry in parsed:
            if not isinstance(entry, dict) or "row_idx" not in entry:
                continue
            r_idx = int(entry["row_idx"])
            if r_idx not in fallback_map:
                continue
            fb = fallback_map[r_idx]
            score = max(0, min(100, int(entry.get("risk_score", fb["Risk Score"]))))
            sev = str(entry.get("severity", fb["AI Severity"]))
            risk = str(entry.get("readmission_risk", fb["Readmission Risk"]))
            prio = (
                "HIGH"
                if (sev in ["High", "Critical"] or risk == "High" or score >= 65)
                else ("MODERATE" if (sev == "Moderate" or risk == "Medium" or score >= 38) else "LOW")
            )
            out[r_idx] = {
                "AI Severity": sev,
                "Readmission Risk": risk,
                "Risk Score": score,
                "Priority Level": prio,
                "Risk Rationale": str(entry.get("rationale", fb["Risk Rationale"])),
            }
        return out
    except Exception:
        return fallback_map


@st.cache_data(show_spinner=False)
def score_dataframe_cached(df_json, api_key, use_llm, model_name, batch_size, only_elevated):
    df = pd.read_json(io.StringIO(df_json), orient="split")
    rows_list = [row for _, row in df.iterrows()]
    results = [fallback_assess_row(r) for r in rows_list]

    if use_llm and api_key and genai is not None and len(rows_list) > 0:
        client = genai.Client(api_key=api_key)
        candidates = []
        for idx, r in enumerate(rows_list):
            fb = results[idx]
            has_signal = (
                fb["Risk Score"] >= 30
                or num_val(r, "Total Symptoms", 0) > 0
                or num_val(r, "Total Unresolved Alerts", 0) > 0
                or num_val(r, "Total Critical Alerts", 0) > 0
                or "pending" in str(r.get("Engagement Status", "") or "").lower()
            )
            if (not only_elevated) or has_signal:
                candidates.append({"row_idx": idx, "row": r})

        step = max(1, int(batch_size))
        for start in range(0, len(candidates), step):
            chunk = candidates[start : start + step]
            batch_res = llm_assess_batch(chunk, client, model_name=model_name)
            for k, v in batch_res.items():
                results[k] = v

    scored = pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)
    scored["Care Owner"] = scored.apply(decide_owner, axis=1)
    scored["Recommended Action"] = scored.apply(suggested_action, axis=1)
    return format_date_columns(scored)


def decide_owner(row):
    hc = str(row.get("HC Name", "") or "").strip()
    lcm = str(row.get("LCM Name", "") or "").strip()
    unres = num_val(row, "Total Unresolved Alerts", 0)
    if unres > 0 and lcm:
        return lcm
    return hc or lcm or "Unassigned"


def suggested_action(row):
    name = str(row.get("Patient Name", "patient") or "patient").strip()
    diag = str(row.get("Diagnoses", "recent discharge") or "recent discharge").strip()
    sym = str(row.get("All Symptoms", "") or "").strip()
    sev = str(row.get("AI Severity", "Low") or "Low")
    if sev in ["High", "Critical"]:
        return f"Urgent care check-in for {name} ({diag}). Review reported symptoms ({sym or 'none logged'}) and verify unresolved alerts immediately."
    if sev == "Moderate":
        return f"Prioritize follow-up with {name} regarding {diag} recovery, symptom tracking, and pending onboarding/call completion."
    return f"Continue routine post-discharge check-in for {name} ({diag})."


def is_valid_email(value):
    parsed = parseaddr(str(value or "").strip())[1]
    return bool(parsed and "@" in parsed and "." in parsed.split("@")[-1])


def parse_email_list(value):
    parts = str(value or "").replace(";", ",").split(",")
    return list(dict.fromkeys(x.strip() for x in parts if is_valid_email(x.strip())))


def connect_sendgrid(api_key):
    server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT, timeout=60)
    server.ehlo()
    server.starttls()
    server.ehlo()
    server.login("apikey", api_key.strip())
    return server


def build_report_excel(priority_df, all_df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        priority_df.to_excel(writer, sheet_name="High_Priority_Patients", index=False)
        all_df.to_excel(writer, sheet_name="All_Assessed_Patients", index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
    return output.getvalue()


def build_report_html(priority_df, all_df, run_ts):
    high_cnt = int(priority_df.shape[0])
    mod_cnt = int(all_df.get("Priority Level", pd.Series(dtype=str)).eq("MODERATE").sum())
    low_cnt = int(all_df.get("Priority Level", pd.Series(dtype=str)).eq("LOW").sum())
    unres_cnt = int(pd.to_numeric(all_df.get("Total Unresolved Alerts", 0), errors="coerce").fillna(0).sum())

    rows_html = ""
    for _, r in priority_df.iterrows():
        rows_html += (
            f"<tr>"
            f"<td>{r.get('Patient Id', '')}</td>"
            f"<td>{r.get('Patient Name', '')}</td>"
            f"<td>{r.get('Age', '')}/{r.get('Gender', '')}</td>"
            f"<td>{r.get('Phone No', '')}</td>"
            f"<td>{r.get('Diagnoses', '')}</td>"
            f"<td>{r.get('All Symptoms', '')}</td>"
            f"<td><b>{r.get('AI Severity', '')}</b> ({r.get('Risk Score', 0)})</td>"
            f"<td>{r.get('HC Call Completion Status', '')} / {r.get('LCM Call Completion Status', '')}</td>"
            f"</tr>"
        )

    return f"""<html><body style='font-family:Arial;background:#f5f7fb;padding:20px'>
    <div style='background:white;padding:24px;border-radius:12px;max-width:1050px;margin:auto'>
    <h2 style='color:#b4235a'>Post-Discharge Readmission &amp; Severity Alert Report</h2>
    <p>Evaluated at: {run_ts}</p>
    <table cellpadding='10' cellspacing='6'>
      <tr>
        <td><b>{len(all_df)}</b><br>Total Patients</td>
        <td><b>{high_cnt}</b><br>High Priority</td>
        <td><b>{mod_cnt}</b><br>Moderate</td>
        <td><b>{low_cnt}</b><br>Low</td>
        <td><b>{unres_cnt}</b><br>Unresolved Alerts</td>
      </tr>
    </table>
    <h3>High-Priority Patients</h3>
    <table border='1' cellpadding='6' cellspacing='0' style='border-collapse:collapse;width:100%;font-size:13px'>
      <tr style='background:#f0f2f6'>
        <th>Patient Id</th><th>Name</th><th>Age/Sex</th><th>Phone</th>
        <th>Diagnosis</th><th>Symptoms</th><th>Severity (Score)</th><th>HC / LCM Status</th>
      </tr>
      {rows_html if rows_html else "<tr><td colspan='8'>No high-priority patients flagged.</td></tr>"}
    </table>
    <p style='margin-top:16px'>Full report is attached as an Excel workbook.</p>
    <p>Regards,<br>Post-Discharge Care Monitor</p>
    </div></body></html>"""


def create_report_email(sender, recipients, cc_list, bcc_list, subject, html_body, attachment_bytes, attachment_name):
    message = MIMEMultipart("mixed")
    message["From"] = formataddr(("Post-Discharge Care Monitor", sender))
    message["To"] = ", ".join(recipients)
    if cc_list:
        message["Cc"] = ", ".join(cc_list)
    if bcc_list:
        message["Bcc"] = ", ".join(bcc_list)
    message["Subject"] = subject

    alternative = MIMEMultipart("alternative")
    alternative.attach(MIMEText("Post-discharge high-risk report is attached.", "plain", "utf-8"))
    alternative.attach(MIMEText(html_body, "html", "utf-8"))
    message.attach(alternative)

    attachment = MIMEApplication(
        attachment_bytes,
        _subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    attachment.add_header("Content-Disposition", "attachment", filename=attachment_name)
    message.attach(attachment)
    return message


TODAY = date.today().isoformat()
for k, v in {
    "uploaded_bytes": None,
    "uploaded_name": None,
    "uploaded_date": None,
    "scored_df": None,
    "last_run_ts": None,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

if st.session_state.uploaded_bytes is not None and st.session_state.uploaded_date != TODAY:
    st.session_state.uploaded_bytes = None
    st.session_state.uploaded_name = None
    st.session_state.uploaded_date = None
    st.session_state.scored_df = None

default_api_key = get_secret("GEMINI_API_KEY", "")
default_sendgrid_key = get_secret("SENDGRID_API_KEY", "") or get_secret("SENDER_PASSWORD", "")
default_sender = get_secret("SENDER_EMAIL", DEFAULT_SENDER)
default_to = get_secret("REPORT_TO_EMAILS", DEFAULT_RECIPIENTS)
default_bcc = get_secret("REPORT_BCC_EMAILS", DEFAULT_BCC)

with st.sidebar:
    st.header("⚙️ Model & Speed Settings")
    api_key = st.text_input("Gemini API Key", value=default_api_key, type="password")
    use_llm = st.checkbox("Use Batch LLM for Severity & Risk", value=bool(api_key))
    model_name = st.selectbox("Gemini Model", ["gemini-2.5-flash", "gemini-2.5-pro"], index=0)
    batch_size = st.slider("Patients per LLM Batch", min_value=5, max_value=30, value=15, step=5)
    only_elevated = st.checkbox("LLM only on active/elevated rows (faster)", value=True)

    st.divider()
    st.subheader("✉️ SendGrid Email Settings")
    sendgrid_key = st.text_input("SendGrid API Key", value=default_sendgrid_key, type="password")
    sender_email = st.text_input("Verified Sender Email", value=default_sender)
    to_emails_raw = st.text_input("To Emails (comma-separated)", value=default_to)
    cc_emails_raw = st.text_input("CC Emails (comma-separated)", value="")
    bcc_emails_raw = st.text_input("BCC Emails (comma-separated)", value=default_bcc)

if st.session_state.uploaded_bytes is None:
    up = st.file_uploader("📂 Upload today's patient file (CSV, TSV, or Excel)", type=["csv", "tsv", "txt", "xlsx", "xls"])
    if up is None:
        st.info("Patient data file (CSV, TSV, ya Excel) upload karein. Large files ke liye CSV/TSV sabse fast hota hai.")
        st.stop()
    st.session_state.uploaded_bytes = up.getvalue()
    st.session_state.uploaded_name = up.name
    st.session_state.uploaded_date = TODAY
    st.session_state.scored_df = None
    st.rerun()
else:
    col_a, col_b, col_c = st.columns([4, 2, 1])
    col_a.success(f"📂 {st.session_state.uploaded_name}")
    col_b.info(f"Upload date: {TODAY}")
    if col_c.button("🗑️ Remove"):
        st.session_state.uploaded_bytes = None
        st.session_state.uploaded_name = None
        st.session_state.scored_df = None
        st.rerun()

try:
    raw_df = parse_file_bytes(st.session_state.uploaded_bytes, st.session_state.uploaded_name)
except Exception as e:
    st.exception(e)
    st.stop()

if st.button("🚀 Run Risk & Severity Assessment", type="primary") or st.session_state.scored_df is None:
    with st.spinner("Scoring patients (cached + batch LLM)..."):
        df_json = raw_df.to_json(orient="split", date_format="iso")
        st.session_state.scored_df = score_dataframe_cached(
            df_json=df_json,
            api_key=api_key,
            use_llm=use_llm,
            model_name=model_name,
            batch_size=batch_size,
            only_elevated=only_elevated,
        )
        st.session_state.last_run_ts = datetime.now().strftime("%d-%b-%Y %I:%M %p")

scored_df = st.session_state.scored_df
run_ts = st.session_state.last_run_ts or datetime.now().strftime("%d-%b-%Y %I:%M %p")

st.markdown("### 🔎 Filters")
filtered = scored_df.copy()
f_cols = st.columns(6)
filter_specs = [
    ("Priority Level", "⚡ Priority"),
    ("AI Severity", "🩺 Severity"),
    ("Readmission Risk", "📈 Readmission Risk"),
    ("Engagement Status", "📋 Engagement"),
    ("HC Name", "👩‍⚕️ HC Name"),
    ("LCM Name", "🧑‍💼 LCM Name"),
]
for box, (col_name, label) in zip(f_cols, filter_specs):
    opts = sorted(filtered[col_name].dropna().astype(str).unique()) if col_name in filtered.columns else []
    sel = box.multiselect(label, opts)
    if sel:
        filtered = filtered[filtered[col_name].astype(str).isin(sel)]

search_q = st.text_input("Search by Patient Id, Patient Name, or Diagnosis").strip().lower()
if search_q:
    mask = pd.Series(False, index=filtered.index)
    for col_name in ["Patient Id", "Patient Name", "Diagnoses", "ICD Codes"]:
        if col_name in filtered.columns:
            mask = mask | filtered[col_name].astype(str).str.lower().str.contains(search_q, regex=False)
    filtered = filtered[mask]

m_cols = st.columns(5)
m_cols[0].metric("Filtered Patients", len(filtered))
m_cols[1].metric("High Priority", int(filtered.get("Priority Level", pd.Series(dtype=str)).eq("HIGH").sum()))
m_cols[2].metric("Moderate", int(filtered.get("Priority Level", pd.Series(dtype=str)).eq("MODERATE").sum()))
m_cols[3].metric("Low", int(filtered.get("Priority Level", pd.Series(dtype=str)).eq("LOW").sum()))
m_cols[4].metric("Unresolved Alerts", int(pd.to_numeric(filtered.get("Total Unresolved Alerts", 0), errors="coerce").fillna(0).sum()))

priority_df = filtered[filtered["Priority Level"] == "HIGH"].sort_values("Risk Score", ascending=False)

summary_cols = [
    c for c in [
        "Patient Id", "Patient Name", "Age", "Gender", "Phone No", "Plan Name",
        "AI Severity", "Readmission Risk", "Risk Score", "Priority Level", "Risk Rationale",
        "Diagnoses", "ICD Codes", "All Symptoms", "Latest Symptom Date",
        "Total Unresolved Alerts", "HC Call Completion Status", "LCM Call Completion Status",
        "Profile Creation Date", "LCM Onboarding Date", "First Discharge Date", "Latest Discharge Date",
        "Care Owner", "Recommended Action",
    ] if c in filtered.columns
]

t1, t2, t3, t4 = st.tabs(["🚨 High-Priority Queue", "👤 Patient Drill-down", "📊 All Patients", "✉️ SendGrid Email Report"])

with t1:
    st.dataframe(
        priority_df[summary_cols] if not priority_df.empty else filtered[summary_cols],
        use_container_width=True,
        hide_index=True,
        height=520,
    )
    st.download_button(
        "Download Priority CSV",
        (priority_df if not priority_df.empty else filtered).to_csv(index=False).encode("utf-8-sig"),
        file_name=f"high_priority_patients_{TODAY}.csv",
    )

with t2:
    if filtered.empty:
        st.info("No matching patients found.")
    else:
        choices = filtered.apply(
            lambda r: f"{r.get('Patient Id', '')} | {r.get('Patient Name', '')} | {r.get('AI Severity', '')} ({r.get('Risk Score', 0)})",
            axis=1,
        ).tolist()
        selected = st.selectbox("Select patient", choices)
        row = filtered.iloc[choices.index(selected)]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("AI Severity", row.get("AI Severity", "N/A"))
        k2.metric("Readmission Risk", row.get("Readmission Risk", "N/A"))
        k3.metric("Risk Score", row.get("Risk Score", 0))
        k4.metric("Care Owner", row.get("Care Owner", "Unassigned"))

        st.markdown(f"**Risk Rationale:** {row.get('Risk Rationale', '')}")
        st.info(f"💬 **Recommended Action:** {row.get('Recommended Action', '')}")

        detail_sections = {
            "👤 Profile & Plan": [
                "Patient Id", "Patient Name", "Gender", "Age", "Phone No", "Alternate No",
                "Email Id", "Profile Creation Date", "Status", "Engagement Status",
                "Patient Type", "Blood Group", "Plan Name", "Insurance Provider", "Insurance Policy Number",
            ],
            "🏥 Admission, Discharge & Diagnosis": [
                "Total Admissions", "First Admission Date", "Latest Admission Date", "All Admission Dates",
                "First Discharge Date", "Latest Discharge Date", "All Discharge Dates",
                "Hospital Names", "Hospital Cities", "Specialties", "Diagnoses", "ICD Codes",
                "Multiple Readmission Identifier", "Approved Distinct Claims",
            ],
            "🩺 Symptoms & Alerts": [
                "Total Symptoms", "First Symptom Date", "Latest Symptom Date", "All Symptoms",
                "Symptoms With Dates", "Symptom Sources",
                "Total Alerts", "Total Critical Alerts", "Total Non Critical Alerts",
                "Total Resolved Alerts", "Total Unresolved Alerts",
                "Total OPD Suggested", "Total Emergency Suggested",
                "Latest Alert Date", "Alert Details",
            ],
            "📞 HC & LCM Care Follow-up": [
                "LCM Name", "LCM Onboarding Date", "LCM First Call Attempt", "LCM First Call Completed",
                "LCM Total Call Attempts", "LCM Total Calls Completed", "LCM Call Details",
                "LCM Call Attempt Status", "LCM Call Completion Status",
                "HC Name", "HC Onboarding Date", "HC First Call Attempt", "HC First Call Completed",
                "HC Total Call Attempts", "HC Total Calls Completed", "HC Call Details",
                "HC Call Attempt Status", "HC Call Completion Status",
            ],
        }
        for sec_title, sec_fields in detail_sections.items():
            present = [f for f in sec_fields if f in row.index]
            if present:
                with st.expander(sec_title, expanded=(sec_title == "🩺 Symptoms & Alerts")):
                    sec_df = pd.DataFrame({"Field": present, "Value": [str(row[f]) for f in present]})
                    st.dataframe(sec_df, use_container_width=True, hide_index=True)

with t3:
    st.dataframe(filtered[summary_cols], use_container_width=True, hide_index=True, height=520)

with t4:
    excel_bytes = build_report_excel(priority_df, filtered)
    html_body = build_report_html(priority_df, filtered, run_ts)
    attachment_name = f"Post_Discharge_Risk_Report_{TODAY}.xlsx"

    st.download_button(
        "📥 Download Excel Report",
        data=excel_bytes,
        file_name=attachment_name,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.components.v1.html(html_body, height=420, scrolling=True)

    if st.button("📤 Send Report via SendGrid", type="primary"):
        to_list = parse_email_list(to_emails_raw)
        cc_list = parse_email_list(cc_emails_raw)
        bcc_list = parse_email_list(bcc_emails_raw)
        all_rcpts = list(dict.fromkeys(to_list + cc_list + bcc_list))

        if not sendgrid_key.strip():
            st.error("SendGrid API Key missing hai.")
        elif not is_valid_email(sender_email):
            st.error("Valid Verified Sender Email enter karein.")
        elif not all_rcpts:
            st.error("Kam se kam ek valid To / CC / BCC email enter karein.")
        else:
            try:
                subject = f"Post-Discharge High-Risk Report - {TODAY}"
                msg = create_report_email(
                    sender=sender_email.strip(),
                    recipients=to_list or all_rcpts,
                    cc_list=cc_list,
                    bcc_list=bcc_list,
                    subject=subject,
                    html_body=html_body,
                    attachment_bytes=excel_bytes,
                    attachment_name=attachment_name,
                )
                with connect_sendgrid(sendgrid_key) as server:
                    server.sendmail(sender_email.strip(), all_rcpts, msg.as_string())
                st.success(f"Report sent via SendGrid at {datetime.now().strftime('%d-%b-%Y %I:%M %p')}")
            except Exception as e:
                st.error(f"SendGrid send failed: {e}")
