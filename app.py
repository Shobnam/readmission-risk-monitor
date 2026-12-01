import io, json, os, smtplib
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
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

st.set_page_config(page_title="Post-Discharge Readmission & Severity Monitor", page_icon="🩺", layout="wide")
st.title("🩺 Post-Discharge Readmission & Severity Monitor")
st.caption("LLM clinical severity + Logistic Regression multiple-readmission probability + actionable calling queue")

APP_VERSION = "2026-12-01-target-fix-v3"

SMTP_SERVER, SMTP_PORT = "smtp.sendgrid.net", 587
DEFAULT_SENDER = "shobnambegum@lupindigitalhealth.com"
DEFAULT_RECIPIENTS = "operationsteam@lupindigitalhealth.com"
DEFAULT_BCC = "shobnambegum@lupindigitalhealth.com"
ACTIONABLE = {"ON_TRACK", "DELAYED", "PENDING_ONBOARDING", "PENDING_ONBOARDING_HC"}
NON_ACTIONABLE = {"JOURNEY_STOPPED", "ONBOARDING_ABORTED"}
EXCLUDED = {"DECEASED"}
DATE_COLS = ["Profile Creation Date","LCM Onboarding Date","HC Onboarding Date","First Admission Date","Latest Admission Date","First Discharge Date","Latest Discharge Date","First Documents Received Date","Latest Documents Received Date","First Symptom Date","Latest Symptom Date","First Alert Date","Latest Alert Date","First Alert Closed Date","Latest Alert Closed Date","First Symptom or Alert Date","HC First Call Attempt","HC First Call Completed","LCM First Call Attempt","LCM First Call Completed"]
NUM_FEATURES = ["Age","Total Admissions","Total Symptoms","Total Alerts","Total Critical Alerts","Total Non Critical Alerts","Total Resolved Alerts","Total Unresolved Alerts","Total OPD Suggested","Total Emergency Suggested","HC Total Call Attempts","HC Total Calls Completed","LCM Total Call Attempts","LCM Total Calls Completed","Hours To HC First Attempt","Hours To LCM First Attempt","Days Profile To First Admission","Days Admission To Discharge","Days Discharge To First Symptom","Days Discharge To First Alert"]
CAT_FEATURES = ["Gender","Plan Name","Patient Type","Engagement Status","Specialties","Diagnoses","ICD Codes","HC Call Attempt Status","HC Call Completion Status","LCM Call Attempt Status","LCM Call Completion Status"]


def secret(key, default=""):
    try:
        return str(st.secrets[key]) if key in st.secrets else os.getenv(key, default)
    except Exception:
        return os.getenv(key, default)


def parse_dates(s):
    n = pd.to_numeric(s, errors="coerce")
    a = pd.to_datetime(n.where(n > 20000), unit="D", origin="1899-12-30", errors="coerce")
    b = pd.to_datetime(s.where(n.isna() | (n <= 20000)), errors="coerce")
    return a.fillna(b)


def format_dates(df):
    df = df.copy()
    for c in DATE_COLS:
        if c in df:
            p = parse_dates(df[c])
            fallback = df[c].astype(str).str.strip().replace({"None":"","nan":"","NaN":"","NaT":"","<NA>":""})
            df[c] = p.dt.strftime("%Y-%m-%d").fillna(fallback)
    return df


@st.cache_data(show_spinner=False)
def load_file(data, name):
    bio = io.BytesIO(data); name = name.lower()
    if name.endswith(".xlsx"):
        df = pd.read_excel(bio, engine="openpyxl")
    elif name.endswith(".xls"):
        df = pd.read_excel(bio)
    else:
        raw = data.decode("utf-8", errors="replace")
        sep = "\t" if "\t" in (raw.splitlines()[0] if raw.splitlines() else "") else ","
        df = pd.read_csv(io.BytesIO(data), sep=sep, low_memory=False)
    df.columns = [str(x).replace("\xa0", " ").replace("\n", " ").replace("\r", " ").strip() for x in df.columns]
    df.columns = [" ".join(str(x).split()) for x in df.columns]
    df = df.loc[:, ~df.columns.duplicated()].copy()
    return format_dates(df)


def nval(row, col, default=0.0):
    x = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
    return default if pd.isna(x) else float(x)


def status(row):
    return str(row.get("Engagement Status", "") or "").strip().upper()


def add_operations(df):
    out = df.copy()
    s = out.get("Engagement Status", pd.Series("", index=out.index)).fillna("").astype(str).str.strip().str.upper()
    out["Operational Status"] = np.select([s.isin(ACTIONABLE),s.isin(NON_ACTIONABLE),s.isin(EXCLUDED),s.eq("")],["ACTIONABLE","NON_ACTIONABLE","EXCLUDED","STATUS_MISSING"],default="REVIEW_STATUS")
    out["Actionable for Call"] = out["Operational Status"].eq("ACTIONABLE")
    return out


def add_timeline(df):
    out = df.copy()
    pairs = [("Profile Creation Date","First Admission Date","Days Profile To First Admission"),("Latest Admission Date","Latest Discharge Date","Days Admission To Discharge"),("Latest Discharge Date","First Symptom Date","Days Discharge To First Symptom"),("Latest Discharge Date","First Alert Date","Days Discharge To First Alert")]
    for a,b,c in pairs:
        out[c] = (parse_dates(out[b])-parse_dates(out[a])).dt.days if a in out and b in out else np.nan
    return out


def target(v):
    if pd.isna(v):
        return np.nan
    x = str(v).replace("\xa0", " ").strip().lower()
    x = " ".join(x.split())
    if not x or x in {"nan", "none", "null", "<na>"}:
        return np.nan
    if x.startswith("yes"):
        return 1.0
    if x.startswith("no"):
        return 0.0
    return np.nan


def extract_member_id(v):
    if pd.isna(v):
        return ""
    x = str(v).replace("\xa0", " ").strip()
    low = x.lower()
    if low.startswith("yes") and "member id" in low:
        pos = low.find("member id") + len("member id")
        return x[pos:].strip().upper()
    return ""


def fallback(row):
    s = status(row)
    if s in EXCLUDED:
        return {"AI Severity":"N/A","Readmission Risk":"N/A","Risk Score":np.nan,"Priority Level":"EXCLUDED","Risk Rationale":"Patient marked DECEASED; excluded from scoring and follow-up."}
    age=nval(row,"Age"); crit=nval(row,"Total Critical Alerts"); unr=nval(row,"Total Unresolved Alerts"); em=nval(row,"Total Emergency Suggested"); sy=nval(row,"Total Symptoms"); adm=nval(row,"Total Admissions",1)
    symptoms=str(row.get("All Symptoms","") or "").lower(); diag=str(row.get("Diagnoses","") or "").lower()
    red=["chest pain","shortness of breath","breathless","bleeding","severe pain","fever","syncope","fainting","confusion","swelling","fluid overload"]
    acuity=["ckd","kidney","heart","cardiac","respiratory","sepsis","stroke"]
    score=15; why=[]
    if crit>0 or em>0: score+=45; why.append("Critical/Emergency alert")
    if unr>0: score+=20; why.append(f"{int(unr)} unresolved alert(s)")
    if any(k in symptoms for k in red): score+=35; why.append("Red-flag symptom")
    elif sy>0 and "fine" not in symptoms: score+=15; why.append("Active symptom")
    if any(k in diag for k in acuity): score+=20; why.append("High-acuity recorded diagnosis")
    if age>=65: score+=15; why.append("Age 65+")
    if adm>1: score+=10; why.append("Repeat admission history")
    if s=="DELAYED" or "PENDING" in s: score+=10; why.append(f"Engagement {s}")
    score=min(100,int(score))
    sev,risk,prio=("High","High","HIGH") if score>=65 else (("Moderate","Medium","MODERATE") if score>=38 else ("Low","Low","LOW"))
    return {"AI Severity":sev,"Readmission Risk":risk,"Risk Score":score,"Priority Level":prio,"Risk Rationale":"; ".join(why or ["No acute documented signal"])}


def llm_record(i,row):
    cols=["Patient Id","Age","Gender","Plan Name","Profile Creation Date","Engagement Status","First Admission Date","Latest Admission Date","All Admission Dates","First Discharge Date","Latest Discharge Date","All Discharge Dates","Admission Discharge Details","Total Admissions","Specialties","Diagnoses","ICD Codes","Total Symptoms","First Symptom Date","Latest Symptom Date","All Symptoms","All Symptom Dates","Symptoms With Dates","Symptom Sources","Total Alerts","Total Critical Alerts","Total Non Critical Alerts","Total Resolved Alerts","Total Unresolved Alerts","Total OPD Suggested","Total Emergency Suggested","First Alert Date","Latest Alert Date","All Alert Dates","All Alert Closed Dates","Alert Details","HC Call Completion Status","LCM Call Completion Status"]
    return {"row_idx":int(i), **{c:row.get(c,"") for c in cols}}


def llm_batch(items, client, model):
    fb={x["row_idx"]:fallback(x["row"]) for x in items}
    if not client or not items: return fb
    records=[llm_record(x["row_idx"],x["row"]) for x in items]
    prompt=("Assess each post-discharge record independently. Use chronology from profile creation, admission, discharge, symptoms, alerts and calls. "
            "Consider timing after discharge, progression, diagnoses, age, repeat admissions, critical/unresolved alerts. Engagement status alone must not determine clinical severity. "
            "JOURNEY_STOPPED and ONBOARDING_ABORTED are historical/non-callable. Do not diagnose or invent facts. Return only JSON array with row_idx, severity Low/Moderate/High/Critical, readmission_risk Low/Medium/High, risk_score 0-100, rationale one sentence. Records: "+json.dumps(records,default=str))
    try:
        r=client.models.generate_content(model=model,contents=prompt,config={"response_mime_type":"application/json"}); parsed=json.loads(r.text); out=dict(fb)
        for e in parsed:
            i=int(e["row_idx"])
            if i not in fb: continue
            score=max(0,min(100,int(e.get("risk_score",fb[i]["Risk Score"])))); sev=str(e.get("severity",fb[i]["AI Severity"])).title(); risk=str(e.get("readmission_risk",fb[i]["Readmission Risk"])).title()
            prio="HIGH" if sev in {"High","Critical"} or risk=="High" or score>=65 else ("MODERATE" if sev=="Moderate" or risk=="Medium" or score>=38 else "LOW")
            out[i]={"AI Severity":sev,"Readmission Risk":risk,"Risk Score":score,"Priority Level":prio,"Risk Rationale":str(e.get("rationale",fb[i]["Risk Rationale"]))}
        return out
    except Exception:
        return fb


def logistic(df, threshold):
    out = add_timeline(df)

    target_col = next(
        (c for c in out.columns if str(c).strip().lower() == "multiple readmission identifier"),
        None,
    )
    out["Actual Multiple Readmission"] = np.nan
    out["Readmission Member ID"] = ""
    out["Logistic Readmission Probability"] = np.nan
    out["Logistic Prediction"] = "Not scored"
    out["Logistic Model Basis"] = ""

    if target_col is None:
        return out, {
            "status": "unavailable",
            "message": "Column 'Multiple Readmission Identifier' was not found.",
            "yes": 0, "no": 0, "unknown": len(out),
        }

    raw_target = out[target_col]
    out["Actual Multiple Readmission"] = raw_target.apply(target)
    out["Readmission Member ID"] = raw_target.apply(extract_member_id)

    yes_count = int(out["Actual Multiple Readmission"].eq(1).sum())
    no_count = int(out["Actual Multiple Readmission"].eq(0).sum())
    unknown_count = int(out["Actual Multiple Readmission"].isna().sum())
    base_info = {
        "yes": yes_count,
        "no": no_count,
        "unknown": unknown_count,
        "target_column": target_col,
    }

    if not SKLEARN_AVAILABLE:
        return out, {**base_info, "status": "unavailable", "message": "Install scikit-learn: pip install scikit-learn"}

    engagement = out.get("Engagement Status", pd.Series("", index=out.index)).fillna("").astype(str).str.strip().str.upper()
    train_mask = out["Actual Multiple Readmission"].notna() & ~engagement.isin(EXCLUDED)
    y = out.loc[train_mask, "Actual Multiple Readmission"].astype(int)

    if int(train_mask.sum()) < 20 or y.nunique() < 2 or int(y.value_counts().min()) < 2:
        return out, {
            **base_info,
            "status": "unavailable",
            "message": f"Target check: Yes={yes_count}, No={no_count}, Blank/Unknown={unknown_count}. Need at least 20 labeled rows and minimum 2 Yes and 2 No rows.",
        }

    nums = [c for c in NUM_FEATURES if c in out.columns]
    cats = [c for c in CAT_FEATURES if c in out.columns]
    X = out[nums + cats].copy()
    for c in nums:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in cats:
        X[c] = X[c].fillna("Missing").astype(str).str.slice(0, 250)

    transformers = []
    if nums:
        transformers.append(("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), nums))
    if cats:
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
        ]), cats))

    pipe = Pipeline([
        ("prep", ColumnTransformer(transformers)),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear")),
    ])

    # Keep every patient's rows in one fold. For Yes rows use extracted member ID;
    # otherwise use Patient Id. Row fallback is used only when both are missing.
    patient_group = out.get("Patient Id", pd.Series("", index=out.index)).fillna("").astype(str).str.strip().str.upper()
    groups = patient_group.copy()
    has_readmission_member = out["Readmission Member ID"].ne("")
    groups.loc[has_readmission_member] = out.loc[has_readmission_member, "Readmission Member ID"]
    missing_group = groups.eq("") | groups.isin({"NAN", "NONE", "<NA>"})
    groups.loc[missing_group] = [f"ROW_{i}" for i in groups.index[missing_group]]
    train_groups = groups.loc[train_mask]

    min_class = int(y.value_counts().min())
    unique_groups = int(train_groups.nunique())
    folds = min(5, min_class, unique_groups)
    if folds < 2:
        return out, {**base_info, "status": "unavailable", "message": "Not enough distinct patient/member groups for validation."}

    try:
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
        oof = cross_val_predict(
            pipe, X.loc[train_mask], y,
            cv=cv, groups=train_groups,
            method="predict_proba",
        )[:, 1]
        validation = "StratifiedGroupKFold"
    except Exception:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
        oof = cross_val_predict(pipe, X.loc[train_mask], y, cv=cv, method="predict_proba")[:, 1]
        validation = "StratifiedKFold fallback"

    predicted = (oof >= threshold).astype(int)
    info = {
        **base_info,
        "status": "trained",
        "rows": int(train_mask.sum()),
        "folds": folds,
        "groups": unique_groups,
        "validation": validation,
        "auc": float(roc_auc_score(y, oof)),
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
    }

    pipe.fit(X.loc[train_mask], y)
    probabilities = pipe.predict_proba(X)[:, 1]
    out["Logistic Readmission Probability"] = np.round(probabilities * 100, 1)
    out.loc[train_mask, "Logistic Readmission Probability"] = np.round(oof * 100, 1)
    out.loc[train_mask, "Logistic Model Basis"] = f"{folds}-fold {validation} out-of-fold"
    out.loc[~train_mask, "Logistic Model Basis"] = "Full-model probability for unlabeled row"
    out["Logistic Prediction"] = np.where(
        out["Logistic Readmission Probability"] >= threshold * 100,
        "Likely Yes", "Likely No",
    )
    out.loc[engagement.isin(EXCLUDED), ["Logistic Readmission Probability", "Logistic Prediction"]] = [np.nan, "Excluded"]
    return out, info


def owner(row):
    if row.get("Operational Status")!="ACTIONABLE": return "No Active Follow-up"
    hc=str(row.get("HC Name","") or "").strip(); lcm=str(row.get("LCM Name","") or "").strip()
    return lcm if nval(row,"Total Unresolved Alerts")>0 and lcm else (hc or lcm or "Unassigned")


def action(row):
    s=status(row); name=str(row.get("Patient Name","patient") or "patient")
    if s=="DECEASED": return "No follow-up; patient is marked DECEASED."
    if s in NON_ACTIONABLE: return f"No outbound call; {s}. Keep severity for historical review only."
    if row.get("Operational Status")!="ACTIONABLE": return f"Verify engagement status before outreach ({s or 'blank'})."
    if row.get("AI Severity") in {"High","Critical"}: return f"Urgent care-team check-in for {name}; review symptoms and unresolved alerts."
    if row.get("AI Severity")=="Moderate": return f"Prioritize follow-up with {name}; review recovery and pending calls."
    return f"Continue routine post-discharge check-in for {name}."


@st.cache_data(show_spinner=False)
def score_cached(js,api_key,use_llm,model,batch,only_elevated,use_lr,threshold,cache_version):
    df=add_operations(pd.read_json(io.StringIO(js),orient="split")); rows=[r for _,r in df.iterrows()]; results=[fallback(r) for r in rows]
    if use_llm and api_key and genai is not None:
        client=genai.Client(api_key=api_key); candidates=[]
        for i,r in enumerate(rows):
            if status(r) in EXCLUDED: continue
            signal=results[i]["Risk Score"]>=30 or nval(r,"Total Symptoms")>0 or nval(r,"Total Unresolved Alerts")>0 or status(r) in ACTIONABLE
            if not only_elevated or signal: candidates.append({"row_idx":i,"row":r})
        for start in range(0,len(candidates),batch):
            for i,v in llm_batch(candidates[start:start+batch],client,model).items(): results[i]=v
    scored=pd.concat([df.reset_index(drop=True),pd.DataFrame(results)],axis=1)
    if use_lr: scored,info=logistic(scored,threshold)
    else: scored=add_timeline(scored); scored["Actual Multiple Readmission"]=scored.get("Multiple Readmission Identifier",pd.Series("",index=scored.index)).apply(target); scored["Logistic Readmission Probability"]=np.nan; scored["Logistic Prediction"]="Disabled"; scored["Logistic Model Basis"]=""; info={"status":"disabled","message":"Disabled"}
    scored["Care Owner"]=scored.apply(owner,axis=1); scored["Recommended Action"]=scored.apply(action,axis=1)
    return format_dates(scored),info


def emails(x): return list(dict.fromkeys(v.strip() for v in str(x or "").replace(";",",").split(",") if "@" in parseaddr(v.strip())[1]))
def valid_email(x):
    e=parseaddr(str(x or "").strip())[1]; return bool(e and "@" in e and "." in e.split("@")[-1])

def excel_report(priority,all_df):
    bio=io.BytesIO()
    with pd.ExcelWriter(bio,engine="openpyxl") as w:
        priority.to_excel(w,sheet_name="Actionable_High_Priority",index=False); all_df.to_excel(w,sheet_name="All_Assessed_Patients",index=False)
        for ws in w.book.worksheets: ws.freeze_panes="A2"; ws.auto_filter.ref=ws.dimensions
    return bio.getvalue()

def html_report(priority,all_df,ts):
    rows="".join("<tr>"+"".join(f"<td>{escape(str(r.get(c,'')))}</td>" for c in ["Patient Id","Patient Name","Engagement Status","AI Severity","Risk Score","Logistic Readmission Probability","Diagnoses","Care Owner"])+"</tr>" for _,r in priority.head(100).iterrows())
    return f"<html><body style='font-family:Arial'><h2>Actionable Post-Discharge High-Risk Report</h2><p>{escape(ts)} | Total {len(all_df)} | Actionable High {len(priority)}</p><table border='1' cellpadding='5'><tr><th>Patient ID</th><th>Name</th><th>Engagement</th><th>Severity</th><th>Score</th><th>Logistic %</th><th>Diagnosis</th><th>Owner</th></tr>{rows or '<tr><td colspan=8>No actionable high-priority patients</td></tr>'}</table><p>AI/model outputs support triage and require care-team review.</p></body></html>"

def send_message(sender,to,cc,bcc,subject,body,attachment,name):
    m=MIMEMultipart("mixed"); m["From"]=formataddr(("Post-Discharge Care Monitor",sender)); m["To"]=", ".join(to); m["Subject"]=subject
    if cc: m["Cc"]=", ".join(cc)
    alt=MIMEMultipart("alternative"); alt.attach(MIMEText("Report attached.","plain","utf-8")); alt.attach(MIMEText(body,"html","utf-8")); m.attach(alt); a=MIMEApplication(attachment,_subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet"); a.add_header("Content-Disposition","attachment",filename=name); m.attach(a); return m

TODAY=date.today().isoformat()
for k,v in {"uploaded_bytes":None,"uploaded_name":None,"uploaded_date":None,"scored":None,"info":None,"run_ts":None,"signature":None,"app_version":None}.items(): st.session_state.setdefault(k,v)
if st.session_state.app_version != APP_VERSION:
    st.session_state.scored = None
    st.session_state.info = None
    st.session_state.signature = None
    st.session_state.app_version = APP_VERSION
    st.cache_data.clear()
if st.session_state.uploaded_bytes is not None and st.session_state.uploaded_date!=TODAY:
    for k in ["uploaded_bytes","uploaded_name","uploaded_date","scored","info"]: st.session_state[k]=None

with st.sidebar:
    st.header("⚙️ Settings"); api_key=st.text_input("Gemini API Key",value=secret("GEMINI_API_KEY"),type="password"); use_llm=st.checkbox("Use Batch LLM",value=bool(api_key)); model=st.selectbox("Gemini Model",["gemini-2.5-flash","gemini-2.5-pro"]); batch=st.slider("Patients per batch",5,30,15,5); only_elevated=st.checkbox("LLM only active/elevated",True)
    st.divider(); st.subheader("📈 Logistic Regression"); use_lr=st.checkbox("Use Multiple Readmission Logistic Model",True); threshold=st.slider("Likely Yes threshold",0.30,0.80,0.50,0.05); st.caption("Yes*=1, No=0, blanks excluded")
    st.divider(); st.subheader("✉️ SendGrid"); sg=st.text_input("SendGrid API Key",value=secret("SENDGRID_API_KEY") or secret("SENDER_PASSWORD"),type="password"); sender=st.text_input("Verified Sender",value=secret("SENDER_EMAIL",DEFAULT_SENDER)); to_raw=st.text_input("To",value=secret("REPORT_TO_EMAILS",DEFAULT_RECIPIENTS)); cc_raw=st.text_input("CC"); bcc_raw=st.text_input("BCC",value=secret("REPORT_BCC_EMAILS",DEFAULT_BCC))

if st.session_state.uploaded_bytes is None:
    up=st.file_uploader("Upload patient file",type=["csv","tsv","txt","xlsx","xls"])
    if up is None: st.info("Patient file upload karein."); st.stop()
    st.session_state.uploaded_bytes=up.getvalue(); st.session_state.uploaded_name=up.name; st.session_state.uploaded_date=TODAY; st.rerun()
else:
    a,b,c=st.columns([4,2,1]); a.success(st.session_state.uploaded_name); b.info(TODAY)
    if c.button("Remove"):
        for k in ["uploaded_bytes","uploaded_name","uploaded_date","scored","info"]: st.session_state[k]=None
        st.rerun()

try: raw=load_file(st.session_state.uploaded_bytes,st.session_state.uploaded_name)
except Exception as e: st.exception(e); st.stop()

target_column = next((c for c in raw.columns if " ".join(str(c).replace("\xa0", " ").split()).lower() == "multiple readmission identifier"), None)
if target_column is None:
    st.error("Multiple Readmission Identifier column not found. Available columns are shown below.")
    st.code("\n".join(map(str, raw.columns)))
    raw_yes = raw_no = 0
    raw_unknown = len(raw)
else:
    raw_target_check = raw[target_column].apply(target)
    raw_yes = int(raw_target_check.eq(1).sum())
    raw_no = int(raw_target_check.eq(0).sum())
    raw_unknown = int(raw_target_check.isna().sum())
    st.info(f"Uploaded file target check → Yes: {raw_yes} | No: {raw_no} | Blank/Unknown: {raw_unknown} | Column: {target_column}")

sig=(APP_VERSION,use_llm,model,batch,only_elevated,use_lr,threshold)
if st.button("🚀 Run Assessment",type="primary") or st.session_state.scored is None or sig!=st.session_state.signature:
    with st.spinner("Running LLM and Logistic Regression..."):
        st.session_state.scored,st.session_state.info=score_cached(raw.to_json(orient="split",date_format="iso"),api_key,use_llm,model,batch,only_elevated,use_lr,threshold,APP_VERSION); st.session_state.run_ts=datetime.now().strftime("%d-%b-%Y %I:%M %p"); st.session_state.signature=sig
scored=st.session_state.scored; info=st.session_state.info or {}; run_ts=st.session_state.run_ts
st.caption(f"Model target → Yes: {info.get('yes', raw_yes)} | No: {info.get('no', raw_no)} | Blank/Unknown: {info.get('unknown', raw_unknown)}")
if info.get("status")=="trained":
    st.success(f"Model trained: {info['rows']} rows | Yes {info['yes']} | No {info['no']} | {info['folds']}-fold {info.get('validation', 'CV')} | Groups {info.get('groups', 'N/A')}")
    cols=st.columns(5)
    for box,(label,key) in zip(cols,[("ROC-AUC","auc"),("Accuracy","accuracy"),("Precision","precision"),("Recall","recall"),("F1","f1")]): box.metric(label,f"{info[key]:.3f}")
elif use_lr: st.warning(info.get("message"))

filtered=scored.copy(); specs=[("Priority Level","Priority"),("AI Severity","Severity"),("Logistic Prediction","Logistic"),("Engagement Status","Engagement"),("Operational Status","Actionability")]
for box,(col,label) in zip(st.columns(5),specs):
    opts=sorted(filtered[col].dropna().astype(str).unique()) if col in filtered else []; selected=box.multiselect(label,opts)
    if selected: filtered=filtered[filtered[col].astype(str).isin(selected)]
q=st.text_input("Search Patient ID, Name, Diagnosis or ICD").strip().lower()
if q:
    mask=pd.Series(False,index=filtered.index)
    for col in ["Patient Id","Patient Name","Diagnoses","ICD Codes"]:
        if col in filtered: mask|=filtered[col].astype(str).str.lower().str.contains(q,regex=False)
    filtered=filtered[mask]
priority=filtered[filtered["Actionable for Call"].fillna(False)&filtered["Priority Level"].eq("HIGH")].sort_values(["Risk Score","Logistic Readmission Probability"],ascending=False,na_position="last")
mc=st.columns(7); vals=[len(filtered),len(priority),int(filtered["Priority Level"].eq("MODERATE").sum()),int(filtered["Priority Level"].eq("LOW").sum()),int(filtered["Operational Status"].eq("NON_ACTIONABLE").sum()),int(filtered["Operational Status"].eq("EXCLUDED").sum()),int(pd.to_numeric(filtered.get("Total Unresolved Alerts",0),errors="coerce").fillna(0).sum())]
for b,l,v in zip(mc,["Filtered","Actionable High","Moderate","Low","Stopped/Aborted","Excluded","Unresolved"],vals): b.metric(l,v)
summary=[c for c in ["Patient Id","Patient Name","Age","Gender","Phone No","Plan Name","Engagement Status","Operational Status","Actionable for Call","AI Severity","Readmission Risk","Risk Score","Priority Level","Risk Rationale","Multiple Readmission Identifier","Actual Multiple Readmission","Readmission Member ID","Logistic Readmission Probability","Logistic Prediction","Logistic Model Basis","Diagnoses","ICD Codes","All Symptoms","Latest Symptom Date","Total Unresolved Alerts","HC Call Completion Status","LCM Call Completion Status","Profile Creation Date","First Admission Date","Latest Admission Date","First Discharge Date","Latest Discharge Date","Days Discharge To First Symptom","Days Discharge To First Alert","Care Owner","Recommended Action"] if c in filtered]

t1,t2,t3,t4,t5=st.tabs(["🚨 Actionable High","👤 Drill-down","📊 All Patients","📈 Model","✉️ Report"])
with t1:
    if priority.empty: st.info("No actionable high-priority patients.")
    else: st.dataframe(priority[summary],use_container_width=True,hide_index=True,height=520)
    st.download_button("Download Priority CSV",priority.to_csv(index=False).encode("utf-8-sig"),f"actionable_high_{TODAY}.csv")
with t2:
    if filtered.empty: st.info("No patients")
    else:
        labels=filtered.apply(lambda r:f"{r.get('Patient Id','')} | {r.get('Patient Name','')} | {r.get('AI Severity','')} | LR {r.get('Logistic Readmission Probability','N/A')}%",axis=1).tolist(); idx=st.selectbox("Select patient",range(len(labels)),format_func=lambda i:labels[i]); row=filtered.iloc[idx]
        cc=st.columns(6)
        for b,l,v in zip(cc,["Severity","Clinical Risk","Risk Score","Logistic %","Actionable","Owner"],[row.get("AI Severity"),row.get("Readmission Risk"),row.get("Risk Score"),row.get("Logistic Readmission Probability"),row.get("Actionable for Call"),row.get("Care Owner")]): b.metric(l,v)
        st.write("**Risk rationale:**",row.get("Risk Rationale")); st.info(row.get("Recommended Action"))
        detail=["Patient Id","Patient Name","Engagement Status","Total Admissions","All Admission Dates","All Discharge Dates","Admission Discharge Details","Diagnoses","ICD Codes","All Symptoms","Symptoms With Dates","Alert Details","HC Call Details","LCM Call Details","Multiple Readmission Identifier","Readmission Member ID","Logistic Readmission Probability","Logistic Prediction"]
        st.dataframe(pd.DataFrame({"Field":[x for x in detail if x in row.index],"Value":[str(row[x]) for x in detail if x in row.index]}),use_container_width=True,hide_index=True)
with t3: st.dataframe(filtered[summary],use_container_width=True,hide_index=True,height=560)
with t4:
    st.code("Yes - Member ID... = 1\nNo = 0\nBlank/other = excluded from training"); st.write("Target and direct identifiers are not predictors. Labeled rows show out-of-fold probabilities."); st.json(info)
with t5:
    xls=excel_report(priority,filtered); body=html_report(priority,filtered,run_ts); name=f"Post_Discharge_Risk_Report_{TODAY}.xlsx"; st.download_button("Download Excel Report",xls,name,"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"); st.components.v1.html(body,height=420,scrolling=True)
    if st.button("Send via SendGrid",type="primary"):
        to,cc,bcc=emails(to_raw),emails(cc_raw),emails(bcc_raw); all_to=list(dict.fromkeys(to+cc+bcc))
        if not sg.strip(): st.error("SendGrid API key missing")
        elif not valid_email(sender): st.error("Invalid verified sender")
        elif not all_to: st.error("No valid recipients")
        else:
            try:
                msg=send_message(sender,to or all_to,cc,bcc,f"Post-Discharge Actionable High-Risk Report - {TODAY}",body,xls,name); server=smtplib.SMTP(SMTP_SERVER,SMTP_PORT,timeout=60); server.ehlo(); server.starttls(); server.ehlo(); server.login("apikey",sg.strip()); server.sendmail(sender,all_to,msg.as_string()); server.quit(); st.success("Report sent")
            except Exception as e: st.error(f"Send failed: {e}")
