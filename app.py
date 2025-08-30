# app.py
# MoneyMind – Streamlit personal finance assistant
# Features: Auth, Dashboard, Chat (history), Analytics, Goals & Budgets, Tax Center, Settings, Downloads
# LLM: Hugging Face Inference (OpenAI-compatible router) + strict finance-only guard

import os
import io
import re
import sqlite3
from datetime import datetime, date, timedelta

import pandas as pd
import streamlit as st
import plotly.express as px

# =========================
# LLM (HuggingFace via OpenAI-compatible router)
# =========================
HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_MODEL = os.getenv("HF_MODEL", "deepseek-ai/DeepSeek-V3.1:fireworks-ai")
USE_LLM = bool(HF_TOKEN)

hf_client = None
if USE_LLM:
    try:
        from openai import OpenAI  # type: ignore
        hf_client = OpenAI(base_url="https://router.huggingface.co/v1", api_key=HF_TOKEN)
    except Exception:
        USE_LLM = False
        hf_client = None

# =========================
# App Config + Styles
# =========================
st.set_page_config(
    page_title="MoneyMind – Finance Assistant",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """

<style>
/* Make chat input fixed at bottom */
[data-testid="stChatInput"] {
    position: fixed;
    bottom: 1rem;
    left: 20%;
    right: 25%;
    max-width: 800px;
    margin: auto;
    z-index: 999;
    border-radius: 12px !important;
    box-shadow: 0 -2px 8px rgba(0,0,0,.08);
}

:root { --radius: 16px; }
.block-container { padding-top: 1.5rem; }
.card { border-radius: var(--radius); padding: 1rem 1.25rem; border: 1px solid rgba(120,120,120,.15); }
.metric { border-radius: var(--radius); padding: 1rem; border: 1px solid rgba(120,120,120,.12); }
.small { font-size: 0.88rem; opacity: .85; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace; }
hr { border: none; border-top: 1px solid rgba(120,120,120,.18); margin: .75rem 0 1rem; }
.sidebar .sidebar-content { background: transparent !important; }
.stButton>button { border-radius: 999px; }
.chat-history { border-left: 1px dashed rgba(120,120,120,.25); padding-left: 0.75rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# =========================
# SQLite Helpers
# =========================
DB_PATH = os.getenv("FINAPP_DB", "finapp.db")

def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_conn()
    cur = conn.cursor()
    # users
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            email TEXT,
            password_hash TEXT,
            account_type TEXT DEFAULT 'student',
            created_at TEXT
        )
    """)
    # transactions
    cur.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            tdate TEXT,
            ttype TEXT,            -- 'expense' | 'saving'
            category TEXT,
            amount REAL,
            note TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)
    # chats
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            title TEXT,
            created_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id INTEGER,
            role TEXT,             -- 'system' | 'user' | 'assistant'
            content TEXT,
            created_at TEXT,
            FOREIGN KEY(chat_id) REFERENCES chats(id)
        )
    """)
    # goals
    cur.execute("""
        CREATE TABLE IF NOT EXISTS goals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            name TEXT,
            estimated_price REAL,
            target_date TEXT,
            created_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)
    # budgets
    cur.execute("""
        CREATE TABLE IF NOT EXISTS budgets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            category TEXT,
            monthly_limit REAL,
            created_at TEXT,
            UNIQUE(user_id, category)
        )
    """)
    conn.commit()
    conn.close()

init_db()

# =========================
# Auth Utilities
# =========================
import hashlib
def hash_pwd(p: str) -> str:
    return hashlib.sha256(p.encode()).hexdigest()

if "auth" not in st.session_state:
    st.session_state.auth = {"user_id": None, "username": None, "account_type": None}

# =========================
# Data Access
# =========================
def get_user_by_username(username: str):
    conn = get_conn(); cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE username=?", (username,))
    row = cur.fetchone(); conn.close(); return row

def create_user(username, email, password, account_type="student"):
    conn = get_conn(); cur = conn.cursor()
    cur.execute(
        "INSERT INTO users (username,email,password_hash,account_type,created_at) VALUES (?,?,?,?,?)",
        (username, email, hash_pwd(password), account_type, datetime.now().isoformat()),
    )
    conn.commit(); conn.close()

def add_tx(user_id, tdate, ttype, category, amount, note):
    conn = get_conn(); cur = conn.cursor()
    cur.execute(
        "INSERT INTO transactions (user_id,tdate,ttype,category,amount,note) VALUES (?,?,?,?,?,?)",
        (user_id, tdate, ttype, category, amount, note),
    )
    conn.commit(); conn.close()

def load_tx_df(user_id, start=None, end=None):
    conn = get_conn()
    base = "SELECT tdate, ttype, category, amount, note FROM transactions WHERE user_id=?"
    params = [user_id]
    if start:
        base += " AND date(tdate) >= date(?)"; params.append(start)
    if end:
        base += " AND date(tdate) <= date(?)"; params.append(end)
    base += " ORDER BY date(tdate) DESC"
    df = pd.read_sql_query(base, conn, params=params)
    conn.close()
    if not df.empty:
        df["tdate"] = pd.to_datetime(df["tdate"]).dt.date
    return df

def new_chat(user_id, title=None):
    conn = get_conn(); cur = conn.cursor()
    if not title:
        title = datetime.now().strftime("Chat %Y-%m-%d %H:%M")
    cur.execute("INSERT INTO chats (user_id,title,created_at) VALUES (?,?,?)",
                (user_id, title, datetime.now().isoformat()))
    chat_id = cur.lastrowid
    system_msg = (
        "You are MoneyMind, a personal finance mentor. "
        "ONLY answer questions related to personal finance: budgeting, tracking expenses, savings, "
        "investments, Indian taxation, financial goals, debt/loans, income/salary, insurance, "
        "and general financial planning. "
        "If the user asks for anything unrelated to finance, politely refuse and explain you only "
        "assist with financial guidance. Keep answers short, clear, and encouraging. "
        "Adjust tone based on whether the user is a student or a professional."
    )
    cur.execute("INSERT INTO messages (chat_id,role,content,created_at) VALUES (?,?,?,?)",
                (chat_id, "system", system_msg, datetime.now().isoformat()))
    conn.commit(); conn.close(); return chat_id

def get_chats(user_id):
    conn = get_conn(); cur = conn.cursor()
    cur.execute("SELECT * FROM chats WHERE user_id=? ORDER BY datetime(created_at) DESC", (user_id,))
    rows = cur.fetchall(); conn.close(); return rows

def get_messages(chat_id):
    conn = get_conn(); cur = conn.cursor()
    cur.execute("SELECT role, content FROM messages WHERE chat_id=? ORDER BY id ASC", (chat_id,))
    rows = cur.fetchall(); conn.close()
    return [{"role": r["role"], "content": r["content"]} for r in rows]

def add_message(chat_id, role, content):
    conn = get_conn(); cur = conn.cursor()
    cur.execute("INSERT INTO messages (chat_id,role,content,created_at) VALUES (?,?,?,?)",
                (chat_id, role, content, datetime.now().isoformat()))
    conn.commit(); conn.close()

def get_goals(user_id):
    conn = get_conn(); cur = conn.cursor()
    cur.execute("SELECT * FROM goals WHERE user_id=? ORDER BY datetime(created_at) DESC", (user_id,))
    rows = cur.fetchall(); conn.close(); return rows

def upsert_goal(user_id, name, estimated_price, target_date):
    conn = get_conn(); cur = conn.cursor()
    cur.execute("INSERT INTO goals (user_id,name,estimated_price,target_date,created_at) VALUES (?,?,?,?,?)",
                (user_id, name, estimated_price, target_date, datetime.now().isoformat()))
    conn.commit(); conn.close()

def get_budgets(user_id):
    conn = get_conn(); cur = conn.cursor()
    cur.execute("SELECT category, monthly_limit FROM budgets WHERE user_id=?", (user_id,))
    rows = cur.fetchall(); conn.close(); return rows

def upsert_budget(user_id, category, monthly_limit):
    conn = get_conn(); cur = conn.cursor()
    cur.execute(
        "INSERT OR REPLACE INTO budgets (id,user_id,category,monthly_limit,created_at) "
        "VALUES ((SELECT id FROM budgets WHERE user_id=? AND category=?),?,?,?,?)",
        (user_id, category, user_id, category, monthly_limit, datetime.now().isoformat()),
    )
    conn.commit(); conn.close()

# =========================
# Finance-only Guard
# =========================
FINANCE_KEYWORDS = {
    "budget","budgeting","expense","expenses","spend","spending","save","savings","saving",
    "investment","invest","investing","mutual fund","sip","nav","stock","share","equity","debt",
    "loan","emi","mortgage","credit","card","debt","liability","asset","pf","ppf","nps","elss",
    "insurance","term","health","tax","itr","tds","tds","80c","80d","80tta","huf","gst","income",
    "salary","ctc","hike","appraisal","bonus","cashflow","cash flow","net worth","portfolio",
    "goal","retire","retirement","pension","fd","rd","fixed deposit","recurring deposit",
    "gold","sovereign gold bond","sgb","real estate","rent","house","home loan","interest",
    "capital gain","short term","long term","indexation","rebalance","rebalance","ufc",  # keep wide net
}
FINANCE_REGEXES = [
    r"₹\s*\d",        # rupee amounts
    r"\b\d{1,3}(?:,\d{2})*(?:\.\d+)?\b",  # amounts like 10,000 or 1000.50
    r"\b\d+%(\s*(pa|p\.a\.|annual|return|roi))?\b",  # percentages / returns
]

def is_finance_query(text: str) -> bool:
    t = text.lower().strip()
    if any(k in t for k in FINANCE_KEYWORDS):
        return True
    for rgx in FINANCE_REGEXES:
        if re.search(rgx, t):
            return True
    return False

# =========================
# Screens
# =========================
def login_screen():
    st.title("Sign in to personal finance assistant")
    col1, col2 = st.columns([2, 1])
    with col1:
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.button("Log In", use_container_width=True):
            row = get_user_by_username(username)
            if row and row["password_hash"] == hash_pwd(password):
                st.session_state.auth = {
                    "user_id": row["id"],
                    "username": row["username"],
                    "account_type": row["account_type"],
                }
                st.success("Welcome back!")
                st.rerun()
            else:
                st.error("Invalid credentials")
    with col2:
        st.write("**New here?**\nCreate an account below")
        with st.form("register"):
            r_user = st.text_input("New username")
            r_email = st.text_input("Email")
            r_pwd = st.text_input("Create password", type="password")
            r_acc = st.selectbox("Account type", ["student", "professional"])
            submitted = st.form_submit_button("Create account", use_container_width=True)
            if submitted:
                try:
                    create_user(r_user, r_email, r_pwd, r_acc)
                    st.success("Account created. Please log in.")
                except sqlite3.IntegrityError:
                    st.error("Username already exists.")

def show_dashboard(user_id):
    st.subheader("Dashboard")
    today = date.today()
    start_month = today.replace(day=1)
    df_month = load_tx_df(user_id, start=start_month.isoformat(), end=today.isoformat())
    total_exp = float(df_month[df_month["ttype"]=="expense"]["amount"].sum()) if not df_month.empty else 0.0
    total_sav = float(df_month[df_month["ttype"]=="saving"]["amount"].sum()) if not df_month.empty else 0.0
    net = total_sav - total_exp

    m1, m2, m3 = st.columns(3)
    m1.metric("This Month – Expenses", f"₹{total_exp:,.0f}")
    m2.metric("This Month – Savings", f"₹{total_sav:,.0f}")
    m3.metric("Net (S - E)", f"₹{net:,.0f}")
    # Reset button
    if st.button("Reset All Transactions"):
        conn = get_conn()
        cur = conn.cursor()
        cur.execute("DELETE FROM transactions WHERE user_id=?", (user_id,))
        conn.commit()
        conn.close()
        st.success("All transactions cleared.")
        st.rerun()


    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.write("### Add Entry (Manual)")
    c1, c2, c3, c4 = st.columns([1.2,1,1,2])
    with c1:
        ttype = st.selectbox("Type", ["expense", "saving"], index=0)
    with c2:
        tdate = st.date_input("Date", value=today)
    with c3:
        amount = st.number_input("Amount (₹)", min_value=0.0, step=100.0, value=0.0)
    with c4:
        category = st.text_input("Category (e.g., Food, Rent, Income)")
    note = st.text_input("Note (optional)")
    if st.button("Add", type="primary"):
        if amount > 0 and category.strip():
            add_tx(user_id, tdate.isoformat(), ttype, category.strip(), amount, note.strip())
            st.success("Entry added.")
            st.rerun()
        else:
            st.warning("Please enter amount and category.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("### Recent Activity")
    df_all = load_tx_df(user_id, start=(today - timedelta(days=60)).isoformat(), end=today.isoformat())
    if df_all.empty:
        st.info("No transactions yet.")
    else:
        st.dataframe(df_all, use_container_width=True, hide_index=True)

def show_chat(user_id, account_type):
    st.subheader("Finance Chatbot")

    left, right = st.columns([3, 1])

    # Right: history
    with right:
        st.markdown("### Chat History")
        if st.button("New Chat", use_container_width=True):
            cid = new_chat(user_id)
            st.session_state["active_chat"] = cid
            st.rerun()
        chats = get_chats(user_id)
        q = st.text_input("Search", placeholder="Search titles…")
        for ch in chats:
            title = ch["title"] or f"Chat {ch['id']}"
            if q and q.lower() not in title.lower():
                continue
            if st.button(f"{title}", key=f"chat-{ch['id']}", use_container_width=True):
                st.session_state["active_chat"] = ch["id"]
                st.rerun()

    # Left: active chat
    with left:
        cid = st.session_state.get("active_chat")
        if not cid:
            st.info("Start by creating a new chat →")
            return

        msgs = get_messages(cid)
        # Render history (skip system)
        for m in msgs:
            if m["role"] == "system":
                continue
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

        prompt = st.chat_input("Ask about budgets, taxes, savings, investments…")
        if not prompt:
            return

        # Store user message
        add_message(cid, "user", prompt)
        with st.chat_message("user"):
            st.markdown(prompt)

        
        # Guard: finance-only
        if not is_finance_query(prompt):
            refusal = (
                "⚠️ I can only help with **personal finance** questions. "
                "Try asking about budgeting, expenses, savings, investments, or Indian tax."
            )
            add_message(cid, "assistant", refusal)
            with st.chat_message("assistant"):
                st.markdown(refusal)
            return

        # Compose messages (system + history)
        history = get_messages(cid)

        # Call LLM (or fallback)
        if USE_LLM and hf_client:
            try:
                completion = hf_client.chat.completions.create(
                    model=HF_MODEL,
                    messages=history,
                    temperature=0.4,
                    max_tokens=600,
                )
                reply = (completion.choices[0].message.content or "").strip()
                if not reply:
                    reply = "I’m here for finance topics like budgeting, investments, and taxes. How can I help?"
            except Exception as e:
                reply = (
                    "LLM error, but here’s a quick tip while I recover: "
                    "Track your top 3 expense categories and cap each at 20% of income.\n\n"
                    f"Details: {e}"
                )
        else:
            reply = (
                "LLM offline. Tip: Use the 50/30/20 rule — 50% needs, 30% wants, 20% savings. "
                "Set category budgets and review weekly."
            )

        add_message(cid, "assistant", reply)
        with st.chat_message("assistant"):
            st.markdown(reply)

def show_analytics(user_id):
    st.subheader("Analytics & Suggestions")

    start = st.date_input("From", value=date.today().replace(day=1))
    end = st.date_input("To", value=date.today())
    df = load_tx_df(user_id, start.isoformat(), end.isoformat())

    if df.empty:
        st.info("No data in selected range.")
        return

    colA, colB = st.columns(2)
    with colA:
        by_day = df.groupby(["tdate", "ttype"], as_index=False)["amount"].sum()
        fig1 = px.line(by_day, x="tdate", y="amount", color="ttype", markers=True, title="Daily Flow")
        st.plotly_chart(fig1, use_container_width=True)
    with colB:
        exp = df[df["ttype"]=="expense"]
        if not exp.empty:
            fig2 = px.pie(exp, names="category", values="amount", title="Expense Breakdown")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No expenses in range.")

    # Suggestions
    st.markdown("### Suggestions")
    tips = []
    # 1) Top overspend category
    if not df[df["ttype"]=="expense"].empty:
        top_cat = df[df["ttype"]=="expense"].groupby("category")["amount"].sum().sort_values(ascending=False).head(1)
        cat_name = top_cat.index[0]
        cat_val = float(top_cat.iloc[0])
        tips.append(
            f"Your largest expense category is **{cat_name}** (₹{cat_val:,.0f}). "
            "Try capping it at 15–20% of monthly income or switch to a weekly envelope."
        )
    # 2) Savings rate
    total_exp = float(df[df["ttype"]=="expense"]["amount"].sum())
    total_sav = float(df[df["ttype"]=="saving"]["amount"].sum())
    if total_exp + total_sav > 0:
        rate = (total_sav / (total_exp + total_sav)) * 100
        if rate < 20:
            tips.append("Savings rate is below **20%**. Aim for at least 20% by trimming wants or automating a SIP on payday.")
        else:
            tips.append("Nice! Your savings rate is **healthy**. Consider moving surplus into an emergency fund (3–6 months of expenses).")
    # 3) Budget compliance
    budgets = get_budgets(user_id)
    if budgets:
        bdf = pd.DataFrame(budgets, columns=["category","monthly_limit"])
        expm = df[(df["ttype"]=="expense") & (pd.to_datetime(df["tdate"]).dt.to_period('M')==pd.to_datetime(date.today()).to_period('M'))]
        if not expm.empty:
            used = expm.groupby("category")["amount"].sum().reset_index()
            merged = used.merge(bdf, on="category", how="left")
            blown = merged[(merged["monthly_limit"].notnull()) & (merged["amount"] > merged["monthly_limit"])]
            for _, r in blown.iterrows():
                tips.append(
                    f"Budget exceeded in **{r['category']}** "
                    f"(₹{r['amount']:,.0f} > limit ₹{r['monthly_limit']:,.0f}). Reduce spend next week."
                )
    if not tips:
        tips.append("Everything looks steady. Keep logging daily and review on Sundays.")
    for t in tips:
        st.markdown(f"- {t}")

def price_estimate_from_name(name: str) -> float:
    name_l = name.lower()
    presets = {
        "iphone": 70000,
        "bike": 60000,
        "laptop": 55000,
        "trip": 40000,
        "emergency": 100000,
        "course": 15000,
    }
    for k,v in presets.items():
        if k in name_l:
            return float(v)
    return 25000.0

def show_goals_and_plans(user_id):
    st.subheader("Goals, Budget & Investments")

    with st.expander("Create Goal", expanded=True):
        g1, g2, g3 = st.columns([2,1,1])
        with g1:
            gname = st.text_input("Goal name", placeholder="e.g., New laptop, Goa trip, Emergency fund")
        with g2:
            est_default = st.session_state.get("_est_default", 0.0)
            est = st.number_input("Estimated price (₹)", min_value=0.0, step=1000.0, value=float(est_default))
            if st.button("Estimate Price"):
                est_suggest = price_estimate_from_name(gname or "")
                st.session_state["_est_default"] = est_suggest
                st.experimental_rerun()
        with g3:
            tgt = st.date_input("Target date", value=date.today() + timedelta(days=120))
        if st.button("Save Goal", type="primary"):
            if gname and tgt:
                upsert_goal(user_id, gname, float(est), tgt.isoformat())
                st.success("Goal saved.")
                st.rerun()
            else:
                st.warning("Enter goal name and target date.")

    goals = get_goals(user_id)
    if goals:
        st.write("### Your Goals")
        today = date.today()
        df = load_tx_df(user_id)
        total_sav = float(df[df["ttype"]=="saving"]["amount"].sum()) if not df.empty else 0.0
        total_exp = float(df[df["ttype"]=="expense"]["amount"].sum()) if not df.empty else 0.0
        surplus = max(total_sav - total_exp, 0.0)
        for g in goals:
            with st.container():
                left, right = st.columns([3,1])
                with left:
                    st.markdown(f"**{g['name']}** · Target: ₹{g['estimated_price']:,.0f} by {g['target_date']}")
                    progress = min(surplus / max(g['estimated_price'], 1), 1.0)
                    st.progress(progress, text=f"Progress: {progress*100:,.1f}% (using net savings)")
                    months_left = max((pd.to_datetime(g['target_date']).date() - today).days // 30, 1)
                    monthly_needed = max(g['estimated_price'] / months_left, 1)
                    st.markdown(
                        f"_You need about **₹{monthly_needed:,.0f}/month** for **{months_left} months** to reach this goal. "
                        "Consider auto-saving on salary day._"
                    )
                with right:
                    st.caption("Plan")
                    st.write("SIP Suggestion")
                    sip = max(min(surplus * 0.3, g['estimated_price']), 500.0)
                    st.code(f"Suggested SIP: ₹{sip:,.0f}/month", language="")

    st.write("---")
    st.write("### Monthly Budgets")
    bc1, bc2 = st.columns([2,1])
    with bc1:
        cat = st.text_input("Category (e.g., Food, Transport, Shopping)")
        lim = st.number_input("Monthly limit (₹)", min_value=0.0, step=500.0)
        if st.button("Save Budget"):
            if cat and lim > 0:
                upsert_budget(user_id, cat.strip(), float(lim))
                st.success("Budget saved.")
                st.rerun()
    with bc2:
        b = get_budgets(user_id)
        if b:
            st.dataframe(pd.DataFrame(b, columns=["category","monthly_limit"]), hide_index=True, use_container_width=True)
        else:
            st.info("No budgets yet.")

    st.write("### Investment Nudges (generic)")
    st.markdown(
        "- Build an emergency fund first (3–6 months of expenses).\n"
        "- Automate a monthly SIP on payday.\n"
        "- Diversify across equity, debt, and cash; avoid over-concentration."
    )

def show_tax_center():
    st.subheader("Tax Center – India (Quick Reference)")
    st.caption("Helpful overview. Always verify against official portals before filing.")
    with st.expander("Income Tax Basics", expanded=True):
        st.markdown("""
- Residential status determines tax scope (Indian residents taxed on global income; NRIs on India income only).
- Heads of income: Salary, House Property, Business/Profession, Capital Gains, Other Sources.
- New vs Old Regime slabs: choose based on deductions available to you.
- Common deductions: 80C (PF/ELSS/LIC), 80D (Health Insurance), 80TTA/80TTB (Savings interest), HRA, Home loan interest (Sec 24), Education loan interest (80E).
        """)
    with st.expander("TDS & Advance Tax"):
        st.markdown("- Employers deduct TDS on salary; freelancers may have TDS from clients.\n- If tax liability > ₹10,000, pay advance tax quarterly.")
    with st.expander("Capital Gains – Cheat Sheet"):
        st.markdown("- Different rates for equity, debt, gold, real estate.\n- Keep purchase dates, costs, and indexation records.")
    with st.expander("Filing & Portals"):
        st.markdown("- e-Filing: https://www.incometax.gov.in\n- Review AIS/TIS before filing. Save proofs for 6+ years.")

def generate_excel(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False, sheet_name="Report")
    buf.seek(0)
    return buf.read()

def show_settings(user_id):
    st.subheader("Settings & Reports")

    # Account type
    conn = get_conn(); cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE id=?", (user_id,))
    row = cur.fetchone(); conn.close()
    acc = "student" if (row and row["account_type"]=="student") else "professional"
    idx = 0 if acc == "student" else 1
    acc_sel = st.selectbox("Account type", ["student", "professional"], index=idx)
    if st.button("Save account type"):
        conn = get_conn(); cur = conn.cursor()
        cur.execute("UPDATE users SET account_type=? WHERE id=?", (acc_sel, user_id))
        conn.commit(); conn.close()
        st.success("Saved.")
        st.session_state.auth["account_type"] = acc_sel

    st.write("---")
    st.write("### Theme")
    theme = st.radio("Appearance", ["Light", "Dark"], horizontal=True)
    if theme == "Dark":
        st.markdown("""
            <style>
            html, body, [data-testid="stAppViewContainer"] { background: #0e0f12; color: #e7e7e7; }
            .card, .metric { border-color: rgba(255,255,255,.15); }
            </style>
        """, unsafe_allow_html=True)

    st.write("---")
    st.write("### Daily Financial Report (Download)")
    rep_date = st.date_input("Report date", value=date.today())
    df = load_tx_df(user_id, start=rep_date.isoformat(), end=rep_date.isoformat())
    if df.empty:
        st.info("No entries for selected date.")
    else:
        csv = df.to_csv(index=False).encode()
        xlsx = generate_excel(df)
        st.download_button("Download CSV", csv, file_name=f"report_{rep_date}.csv")
        st.download_button("Download Excel", xlsx, file_name=f"report_{rep_date}.xlsx")
        html = df.to_html(index=False).encode("utf-8")
        st.download_button("Download HTML (print to PDF)", html, file_name=f"report_{rep_date}.html")

    st.write("---")
    if st.button("Logout", type="primary"):
        st.session_state.auth = {"user_id": None, "username": None, "account_type": None}
        st.session_state.pop("active_chat", None)
        st.success("Logged out.")
        st.rerun()

# =========================
# Router
# =========================
def main_app():
    user = st.session_state.auth
    with st.sidebar:
        st.title("MoneyMind")
        st.caption(f"Hello, {user['username']}")
        nav = st.radio("Navigate", ["Dashboard", "Chatbot", "Analytics", "Goals & Plans", "Tax Center", "Settings"], index=0)
    if nav == "Dashboard":
        show_dashboard(user["user_id"])
    elif nav == "Chatbot":
        show_chat(user["user_id"], user["account_type"])
    elif nav == "Analytics":
        show_analytics(user["user_id"])
    elif nav == "Goals & Plans":
        show_goals_and_plans(user["user_id"])
    elif nav == "Tax Center":
        show_tax_center()
    elif nav == "Settings":
        show_settings(user["user_id"])

# =========================
# Entry Point
# =========================
if st.session_state.auth["user_id"] is None:
    login_screen()
else:
    main_app()
