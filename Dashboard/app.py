import os
import glob
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="MediMind | Hospital Intelligence",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_CLASS_PATH = os.path.join(ROOT, "Models", "Classification", "Random_Forest_Tuned.pkl")
MODEL_REG_PATH = os.path.join(ROOT, "Models", "Regression", "Random_Forest_Tuned.pkl")

# =========================================================
# PREMIUM UI
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #08111f;
    --panel: #101d30;
    --panel2: #14243a;
    --line: rgba(148, 163, 184, .16);
    --muted: #9fb0c7;
    --text: #edf5ff;
    --cyan: #38d9f5;
    --blue: #668cff;
    --purple: #a78bfa;
    --green: #34d399;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp {
    background:
      radial-gradient(circle at 12% 0%, rgba(56,217,245,.10), transparent 28%),
      radial-gradient(circle at 90% 10%, rgba(102,140,255,.12), transparent 25%),
      linear-gradient(135deg, #07101d 0%, #0b1728 55%, #091322 100%);
    color: var(--text);
}
[data-testid="stHeader"] { background: rgba(7,16,29,.75); }
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1500px; }
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1a2c 0%, #101f34 100%);
    border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] * { color: #eaf3ff; }
h1,h2,h3 { font-family: 'Space Grotesk', sans-serif !important; color: #f3f8ff !important; }
p, label, .stCaption { color: #c1cee0; }
.hero {
    padding: 28px 32px; border: 1px solid rgba(104,174,255,.22);
    border-radius: 24px; margin-bottom: 22px;
    background: linear-gradient(115deg, rgba(18,43,69,.96), rgba(21,35,66,.88) 55%, rgba(44,37,83,.82));
    box-shadow: 0 18px 55px rgba(0,0,0,.22);
    position: relative; overflow: hidden;
}
.hero:after {
    content:""; position:absolute; width:240px; height:240px; right:-55px; top:-100px;
    border-radius:50%; background:rgba(56,217,245,.12); filter:blur(5px);
}
.hero-kicker { color:#62e4f5; font-size:.78rem; letter-spacing:2px; font-weight:800; text-transform:uppercase; }
.hero-title { font-family:'Space Grotesk'; font-size:2.25rem; font-weight:800; color:#fff; margin:7px 0 4px; }
.hero-sub { color:#b7c8df; font-size:1rem; }
.section-label { color:#64dff2; font-size:.75rem; font-weight:800; letter-spacing:1.8px; text-transform:uppercase; margin:8px 0 12px; }
.metric-card {
    padding: 19px 20px; border-radius: 18px; min-height: 128px;
    background: linear-gradient(145deg, rgba(22,42,66,.98), rgba(15,29,48,.98));
    border: 1px solid rgba(148,183,225,.18); box-shadow: 0 12px 28px rgba(0,0,0,.18);
}
.metric-top { display:flex; justify-content:space-between; align-items:center; color:#a9bad0; font-size:.86rem; font-weight:600; }
.metric-icon { font-size:1.35rem; }
.metric-value { color:#f5f9ff; font-family:'Space Grotesk'; font-size:1.9rem; font-weight:800; margin-top:9px; }
.metric-note { color:#7f94b0; font-size:.75rem; margin-top:3px; }
.panel {
    background: linear-gradient(145deg, rgba(17,32,52,.94), rgba(13,26,44,.96));
    border:1px solid var(--line); border-radius:20px; padding:18px 20px;
}
div[data-testid="stPlotlyChart"] { background: transparent; }
.stButton > button, .stDownloadButton > button {
    border: 1px solid rgba(56,217,245,.35); border-radius: 12px;
    background: linear-gradient(100deg, #176b91, #465db4);
    color: white; font-weight:700; min-height:42px;
    transition: all .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color:#6deaff; color:white; transform:translateY(-1px);
    box-shadow:0 8px 22px rgba(56,217,245,.16);
}
div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input {
    background:#13243a !important; color:#edf5ff !important; border-color:#2a405d !important;
}
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
[data-testid="stChatMessage"] { background:rgba(20,36,58,.8); border:1px solid var(--line); border-radius:16px; }
hr { border-color:rgba(148,163,184,.16); }
.small-muted { color:#8fa4bf; font-size:.82rem; }
div[data-testid="stMetric"] { background:#12243a; padding:16px; border:1px solid var(--line); border-radius:16px; }
div[data-testid="stMetric"] label, div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:#eef6ff; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# DATA + MODEL LOADING
# =========================================================
@st.cache_data
def load_data():
    expected = os.path.join(ROOT, "Data", "Processed", "diabetic_data_feature_engineered.csv")
    candidates = [expected] if os.path.exists(expected) else []
    candidates += glob.glob(os.path.join(ROOT, "**", "*.csv"), recursive=True)
    seen = set()
    for path in candidates:
        path = os.path.abspath(path)
        if path in seen or any(x in path.lower() for x in ("venv", ".venv", "__pycache__")):
            continue
        seen.add(path)
        try:
            data = pd.read_csv(path, low_memory=False)
            if {"readmission_target", "los_target"}.issubset(data.columns):
                return data, path
        except Exception:
            continue
    return None, None

@st.cache_resource
def load_model(path):
    return joblib.load(path) if os.path.exists(path) else None

df, dataset_path = load_data()
classification_model = load_model(MODEL_CLASS_PATH)
regression_model = load_model(MODEL_REG_PATH)

if df is None:
    st.error("Dataset not found. Expected a CSV containing readmission_target and los_target.")
    st.code(ROOT)
    st.stop()
if classification_model is None:
    st.error("Classification model not found.")
    st.code(MODEL_CLASS_PATH)
    st.stop()
if regression_model is None:
    st.error("Regression model not found.")
    st.code(MODEL_REG_PATH)
    st.stop()

# Work on numeric target copies safely
df = df.copy()
df["readmission_target"] = pd.to_numeric(df["readmission_target"], errors="coerce").fillna(0)
df["los_target"] = pd.to_numeric(df["los_target"], errors="coerce")

# =========================================================
# HELPERS
# =========================================================
def metric_card(icon, label, value, note):
    st.markdown(
        f'<div class="metric-card"><div class="metric-top"><span>{label}</span><span class="metric-icon">{icon}</span></div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True
    )

def style_chart(fig, height=350):
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#dce9f8", family="DM Sans"),
        margin=dict(l=15, r=15, t=55, b=15),
        title_font=dict(size=16, color="#f4f8ff"),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,.10)", zerolinecolor="rgba(148,163,184,.10)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.10)", zerolinecolor="rgba(148,163,184,.10)")
    return fig

def safe_rate(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    return float(s.mean() * 100) if len(s) else 0.0

def chatbot_answer(question, data):
    q = question.lower().strip()
    total = len(data)
    readmit = pd.to_numeric(data["readmission_target"], errors="coerce").fillna(0)
    los = pd.to_numeric(data["los_target"], errors="coerce").dropna()

    if not q:
        return "Type a question about the hospital dataset."
    if any(x in q for x in ["hello", "hi", "hey"]):
        return "Hello! I'm your hospital data assistant. Ask me about readmission, length of stay, patient groups, missing values, or dataset patterns."
    if any(x in q for x in ["help", "what can you do", "examples"]):
        return "I can explore record counts, readmission rates, average/median stay, columns, missing values, age groups, gender, race, correlations, and group comparisons. Try: **Compare readmission by age group**."
    if any(x in q for x in ["column", "feature", "variable"]):
        return f"There are **{len(data.columns)} columns**:\n\n" + ", ".join(map(str, data.columns))
    if any(x in q for x in ["missing", "null", "empty"]):
        miss = data.isna().sum()
        miss = miss[miss.gt(0)].sort_values(ascending=False)
        if miss.empty:
            return "There are no missing values in the loaded dataset."
        return "Missing values by column:\n\n" + "\n".join(f"- **{k}**: {v:,} ({v/total*100:.2f}%)" for k,v in miss.head(20).items())
    if "readmi" in q and any(x in q for x in ["rate", "percentage", "percent"]):
        return f"Readmission rate: **{safe_rate(readmit):.2f}%** ({int(readmit.sum()):,} of {total:,} records)."
    if any(x in q for x in ["how many", "number of", "total", "count", "records", "patients"]):
        if "readmi" in q:
            return f"**{int(readmit.sum()):,}** records have readmission target 1."
        return f"The dataset contains **{total:,} patient records** and **{len(data.columns)} columns**."
    if any(x in q for x in ["average stay", "mean stay", "length of stay", "hospital stay", "los", "median stay"]):
        if los.empty:
            return "Length-of-stay values are unavailable."
        return f"Average stay: **{los.mean():.2f} days**. Median stay: **{los.median():.2f} days**. Longest recorded stay: **{los.max():.0f} days**."
    if "age" in q and any(x in q for x in ["group", "most", "highest", "readmi", "compare"]):
        if "age" not in data:
            return "There is no age column in this dataset."
        if "readmi" in q or "compare" in q:
            g = data.groupby("age")["readmission_target"].mean().mul(100).sort_values(ascending=False)
            return "Readmission rate by age group (highest first):\n\n" + "\n".join(f"- **{k}**: {v:.2f}%" for k,v in g.head(10).items())
        counts = data["age"].astype(str).value_counts()
        return f"The largest age group is **{counts.index[0]}** with **{counts.iloc[0]:,} records**."
    if "gender" in q or "male" in q or "female" in q:
        if "gender" not in data:
            return "There is no gender column in this dataset."
        g = data.groupby("gender")["readmission_target"].mean().mul(100)
        return "Readmission rate by gender:\n\n" + "\n".join(f"- **{k}**: {v:.2f}%" for k,v in g.items())
    if "race" in q:
        if "race" not in data:
            return "There is no race column in this dataset."
        counts = data["race"].fillna("Unknown").astype(str).value_counts().head(10)
        return "Patient records by race:\n\n" + "\n".join(f"- **{k}**: {v:,}" for k,v in counts.items())
    if any(x in q for x in ["correlation", "relationship", "related"]):
        corr = data[["los_target", "readmission_target"]].corr().iloc[0,1]
        return f"Correlation between length of stay and readmission target: **{corr:.3f}**. Correlation does not prove causation."
    if "target" in q:
        return "`readmission_target` represents the readmission label used by this project. `los_target` represents the length-of-stay value used by the regression model."
    return "I don't have a matching answer for that yet. Try asking about **readmission rate, average stay, age group, gender, race, missing values, columns, or correlation**."

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown("## 🏥 MediMind")
    st.markdown('<div class="small-muted">HOSPITAL INTELLIGENCE PLATFORM</div>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "WORKSPACE",
        ["✨ Overview", "📊 Explore Data", "🔮 Patient Prediction", "🤖 AI Assistant"],
        label_visibility="visible"
    )
    st.markdown("---")
    st.markdown("**DATA SNAPSHOT**")
    st.caption(f"📁 {os.path.basename(dataset_path)}")
    st.caption(f"👥 {len(df):,} patient records")
    st.caption(f"🧩 {len(df.columns)} data features")
    st.markdown("---")
    st.caption("Built for hospital readmission analytics")

# =========================================================
# HERO
# =========================================================
st.markdown(
    '<div class="hero"><div class="hero-kicker">SMART HEALTHCARE • MACHINE LEARNING</div>'
    '<div class="hero-title">Hospital Intelligence Center</div>'
    '<div class="hero-sub">Understand patient patterns, explore hospital outcomes, and estimate readmission risk.</div></div>',
    unsafe_allow_html=True
)

# =========================================================
# OVERVIEW
# =========================================================
if page == "✨ Overview":
    st.markdown('<div class="section-label">LIVE DATA OVERVIEW</div>', unsafe_allow_html=True)
    total = len(df)
    readmit_count = int(df["readmission_target"].sum())
    rate = safe_rate(df["readmission_target"])
    avg_stay = df["los_target"].mean()
    c1,c2,c3,c4 = st.columns(4)
    with c1: metric_card("👥","PATIENT RECORDS",f"{total:,}","Records in loaded dataset")
    with c2: metric_card("⚠️","READMISSIONS",f"{readmit_count:,}","Target label = 1")
    with c3: metric_card("📈","READMISSION RATE",f"{rate:.2f}%","Across all loaded records")
    with c4: metric_card("🛏️","AVERAGE STAY",f"{avg_stay:.2f} days","Mean length of stay")
    st.markdown("")
    left,right = st.columns([1.15, .85])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("📊 Readmission snapshot")
        counts = df["readmission_target"].map({0:"No readmission",1:"Readmission"}).value_counts().rename_axis("Status").reset_index(name="Patients")
        fig = px.pie(counts, names="Status", values="Patients", hole=.68, color="Status",
                     color_discrete_map={"No readmission":"#38d9f5","Readmission":"#a78bfa"})
        fig.update_traces(textposition="inside", textinfo="percent+label", hole=.68)
        style_chart(fig, 340)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar":False})
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("🛏️ Length-of-stay pattern")
        fig = px.histogram(df, x="los_target", nbins=18, color_discrete_sequence=["#38d9f5"])
        fig.update_traces(marker_line_width=0)
        style_chart(fig, 340)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar":False})
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("")
    st.markdown('<div class="section-label">PATIENT GROUP INSIGHTS</div>', unsafe_allow_html=True)
    a,b = st.columns(2)
    with a:
        if "age" in df:
            age = df["age"].astype(str).value_counts().reset_index()
            age.columns = ["Age group","Patients"]
            fig = px.bar(age, x="Age group", y="Patients", color="Patients", color_continuous_scale=["#245c85","#38d9f5"])
            style_chart(fig, 320)
            st.plotly_chart(fig, width="stretch")
    with b:
        if "gender" in df:
            gender = df.groupby("gender")["readmission_target"].mean().mul(100).reset_index(name="Readmission rate (%)")
            fig = px.bar(gender, x="gender", y="Readmission rate (%)", color="gender",
                         color_discrete_sequence=["#668cff","#a78bfa","#38d9f5"])
            style_chart(fig, 320)
            st.plotly_chart(fig, width="stretch")
    st.info("Use **Explore Data** for interactive filters, **Patient Prediction** for model estimates, or **AI Assistant** to ask questions about the dataset.")

# =========================================================
# EXPLORE DATA
# =========================================================
elif page == "📊 Explore Data":
    st.markdown('<div class="section-label">INTERACTIVE DATA EXPLORER</div>', unsafe_allow_html=True)
    st.subheader("Explore patient records")
    filtered = df.copy()
    f1,f2,f3 = st.columns(3)
    with f1:
        if "gender" in filtered:
            opts = sorted(filtered["gender"].dropna().astype(str).unique())
            chosen = st.multiselect("Gender", opts, key="explore_gender")
            if chosen: filtered = filtered[filtered["gender"].astype(str).isin(chosen)]
    with f2:
        if "race" in filtered:
            opts = sorted(filtered["race"].dropna().astype(str).unique())
            chosen = st.multiselect("Race", opts, key="explore_race")
            if chosen: filtered = filtered[filtered["race"].astype(str).isin(chosen)]
    with f3:
        if "age" in filtered:
            opts = sorted(filtered["age"].dropna().astype(str).unique())
            chosen = st.multiselect("Age group", opts, key="explore_age")
            if chosen: filtered = filtered[filtered["age"].astype(str).isin(chosen)]
    total = len(filtered)
    rate = safe_rate(filtered["readmission_target"]) if total else 0
    avg = filtered["los_target"].mean() if total else 0
    x1,x2,x3 = st.columns(3)
    with x1: metric_card("🔎","FILTERED RECORDS",f"{total:,}","After selected filters")
    with x2: metric_card("📈","READMISSION RATE",f"{rate:.2f}%","Filtered patient group")
    with x3: metric_card("🛏️","AVERAGE STAY",f"{avg:.2f} days" if pd.notna(avg) else "N/A","Filtered patient group")
    st.markdown("---")
    tab1,tab2,tab3 = st.tabs(["📊 Outcomes","👥 Patient groups","📋 Records"])
    with tab1:
        l,r = st.columns(2)
        with l:
            counts = filtered["readmission_target"].map({0:"No readmission",1:"Readmission"}).value_counts().rename_axis("Status").reset_index(name="Patients")
            fig = px.pie(counts,names="Status",values="Patients",hole=.55,color="Status",color_discrete_sequence=["#38d9f5","#a78bfa"])
            style_chart(fig)
            st.plotly_chart(fig,width="stretch")
        with r:
            fig = px.histogram(filtered,x="los_target",nbins=20,color_discrete_sequence=["#668cff"])
            style_chart(fig)
            st.plotly_chart(fig,width="stretch")
    with tab2:
        l,r = st.columns(2)
        with l:
            if "age" in filtered:
                age = filtered.groupby("age")["readmission_target"].mean().mul(100).reset_index(name="Rate (%)")
                fig = px.bar(age,x="age",y="Rate (%)",color="Rate (%)",color_continuous_scale=["#245c85","#38d9f5"])
                style_chart(fig)
                st.plotly_chart(fig,width="stretch")
        with r:
            if "gender" in filtered:
                gen = filtered.groupby("gender")["readmission_target"].mean().mul(100).reset_index(name="Rate (%)")
                fig = px.bar(gen,x="gender",y="Rate (%)",color="gender",color_discrete_sequence=["#38d9f5","#a78bfa","#668cff"])
                style_chart(fig)
                st.plotly_chart(fig,width="stretch")
    with tab3:
        st.dataframe(filtered.head(500),width="stretch",height=420)
        st.download_button("⬇️ Download filtered CSV",filtered.to_csv(index=False).encode("utf-8"),
                           "filtered_hospital_patient_data.csv","text/csv",width="stretch")

# =========================================================
# PATIENT PREDICTION
# =========================================================
elif page == "🔮 Patient Prediction":
    st.markdown('<div class="section-label">MACHINE LEARNING WORKSPACE</div>', unsafe_allow_html=True)
    st.subheader("Patient outcome estimator")
    st.write("Enter patient details to estimate the readmission label and length of stay.")
    st.warning("For academic demonstration only. These estimates are not medical advice or clinical decisions.")
    def get_features(model):
        if hasattr(model,"feature_names_in_"):
            return list(model.feature_names_in_)
        raise ValueError("Model feature names are unavailable. Check the model training code.")
    def default_value(series):
        if pd.api.types.is_numeric_dtype(series):
            v = pd.to_numeric(series,errors="coerce").median()
            return int(round(v)) if pd.api.types.is_integer_dtype(series) else float(v)
        mode = series.mode(dropna=True)
        return mode.iloc[0] if not mode.empty else "Unknown"
    try:
        class_features = get_features(classification_model)
        reg_features = get_features(regression_model)
        required = ["age","gender","race","time_in_hospital","number_inpatient","number_outpatient","number_emergency","medication_changed"]
        missing = [x for x in required if x not in df.columns]
        if missing:
            st.error("Dataset is missing input columns: " + ", ".join(missing))
            st.stop()
        with st.form("patient_prediction_form"):
            st.markdown('<div class="panel">',unsafe_allow_html=True)
            st.markdown("#### 👤 Patient profile")
            c1,c2 = st.columns(2)
            values = {}
            values["age"] = c1.selectbox("Age group",sorted(df["age"].dropna().astype(str).unique()))
            values["gender"] = c2.selectbox("Gender",sorted(df["gender"].dropna().unique(),key=str))
            values["race"] = c1.selectbox("Race",sorted(df["race"].dropna().unique(),key=str))
            values["medication_changed"] = c2.selectbox("Medication changed?",sorted(df["medication_changed"].dropna().unique(),key=str))
            st.markdown("#### 🏥 Hospital visits")
            numeric = [("time_in_hospital","Current hospital stay (days)",1),
                       ("number_inpatient","Previous inpatient visits",0),
                       ("number_outpatient","Previous outpatient visits",0),
                       ("number_emergency","Previous emergency visits",0)]
            ncols = st.columns(2)
            for i,(feature,label,minimum) in enumerate(numeric):
                s = pd.to_numeric(df[feature],errors="coerce").dropna()
                maximum = max(int(s.max()),minimum+1) if not s.empty else minimum+30
                default = int(round(s.median())) if not s.empty else minimum
                with ncols[i%2]:
                    values[feature] = st.number_input(label,min_value=minimum,max_value=maximum,
                                                      value=max(minimum,min(default,maximum)),step=1)
            st.markdown("</div>",unsafe_allow_html=True)
            submitted = st.form_submit_button("✨ Generate prediction",width="stretch")
        if submitted:
            def make_input(features):
                row={}
                for feature in features:
                    if feature in values: row[feature]=values[feature]
                    elif feature in df.columns: row[feature]=default_value(df[feature])
                    else: raise ValueError("Dataset is missing model feature: "+feature)
                return pd.DataFrame([row],columns=features)
            class_input=make_input(class_features)
            reg_input=make_input(reg_features)
            prediction=classification_model.predict(class_input)[0]
            stay=float(regression_model.predict(reg_input)[0])
            st.markdown("---")
            st.markdown('<div class="section-label">MODEL OUTPUT</div>',unsafe_allow_html=True)
            r1,r2=st.columns(2)
            with r1:
                if prediction==1:
                    st.error("⚠️ Model result: Readmission predicted")
                else:
                    st.success("✅ Model result: No readmission predicted")
                if hasattr(classification_model,"predict_proba"):
                    try:
                        probability=float(classification_model.predict_proba(class_input)[0][1])*100
                        st.metric("Model readmission probability",f"{probability:.1f}%")
                    except Exception:
                        pass
            with r2:
                metric_card("🛏️","ESTIMATED LENGTH OF STAY",f"{max(0,stay):.1f} days","Regression model estimate")
    except Exception as error:
        st.error("Prediction error: "+str(error))

# =========================================================
# AI ASSISTANT
# =========================================================
elif page == "🤖 AI Assistant":
    st.markdown('<div class="section-label">ASK YOUR DATA</div>', unsafe_allow_html=True)
    st.subheader("🤖 MediMind data assistant")
    st.write("Ask questions in everyday English and get answers calculated from the loaded project dataset.")
    st.info("This is a local rule-based data assistant, not a generative AI model. Patient data stays within this app; no external AI API is used.")
    examples = ["How many patient records are there?","What is the readmission rate?",
                "Compare readmission by age group","Show readmission by gender",
                "What is the average hospital stay?","Which columns have missing values?",
                "What is the correlation between stay and readmission?","List all dataset columns"]
    st.markdown("#### ⚡ Try a question")
    cols=st.columns(2)
    for i,example in enumerate(examples):
        with cols[i%2]:
            if st.button(example,key=f"assistant_example_{i}",width="stretch"):
                st.session_state["assistant_pending"]=example
    st.markdown("---")
    if "assistant_messages" not in st.session_state:
        st.session_state.assistant_messages=[{"role":"assistant","content":"Welcome! I can help explore your hospital dataset. Ask me about readmission, stay duration, patient groups, missing values, or correlations. Type **help** to see what I can do."}]
    for msg in st.session_state.assistant_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    pending=st.session_state.pop("assistant_pending",None)
    question=st.chat_input("Ask about your hospital dataset...")
    if pending or question:
        q=pending if pending else question
        st.session_state.assistant_messages.append({"role":"user","content":q})
        st.session_state.assistant_messages.append({"role":"assistant","content":chatbot_answer(q,df)})
        st.rerun()
    if st.button("🧹 Clear chat"):
        st.session_state.assistant_messages=[]
        st.rerun()

# =========================================================
# FOOTER
# =========================================================
st.markdown("---")
st.markdown('<div class="small-muted">MEDIMIND • HOSPITAL READMISSION ANALYTICS &nbsp; | &nbsp; Machine Learning Project</div>',unsafe_allow_html=True)
