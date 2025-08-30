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

# =========================
# Login & Register (Tabs UI)
# =========================
def login_screen():
    st.title("🔐 Welcome to MoneyMind")
    st.caption("Your personal finance mentor")

    tab1, tab2 = st.tabs(["Login", "Register"])

    with tab1:
        st.subheader("Sign In")
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pwd")
        if st.button("Log In", use_container_width=True, key="login_btn"):
            row = get_user_by_username(username)
            if row and row["password_hash"] == hash_pwd(password):
                st.session_state.auth = {
                    "user_id": row["id"],
                    "username": row["username"],
                    "account_type": row["account_type"],
                }
                st.success(f"Welcome back, {username} 👋")
                st.rerun()
            else:
                st.error("Invalid username or password")

    with tab2:
        st.subheader("Create Account")
        r_user = st.text_input("Choose a username", key="reg_user")
        r_email = st.text_input("Email", key="reg_email")
        r_pwd = st.text_input("Password", type="password", key="reg_pwd")
        r_acc = st.selectbox("Account type", ["student", "professional"], key="reg_acc")
        if st.button("Register", use_container_width=True, key="reg_btn"):
            try:
                create_user(r_user, r_email, r_pwd, r_acc)
                st.success("✅ Account created successfully! Please login.")
            except sqlite3.IntegrityError:
                st.error("⚠️ Username already exists. Try another one.")

# =========================
# (The rest of your existing dashboard, chatbot, analytics, etc. remain unchanged)
# =========================

# Router & Entry Point stay the same
