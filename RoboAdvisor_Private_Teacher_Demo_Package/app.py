# -*- coding: utf-8 -*-
"""Robo-Advisor Final Project v2.3.3: Shiba assistant, calm UI, and animated calculation panels."""
from __future__ import annotations

from pathlib import Path
import json
import time
import platform
import io
import zipfile
import base64
import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import sklearn

import robo_core as core
from chart_fonts import configure_chinese_font

# Set a Traditional Chinese font globally before any Matplotlib figure is created.
CHINESE_FONT_NAME = configure_chinese_font()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_DATA = DATA_DIR / "ETF_merged_daily_clean_2015-2026.csv"
DEFAULT_RF = DATA_DIR / "央行無風險利率_理財機器人匯入版.csv"
SAVED_RUNS_DIR = BASE_DIR / "saved_runs"
PRIVATE_DEMO = (BASE_DIR / "PRIVATE_DEMO_MODE").exists()
ACTIVE_ASSET_NAMES = {
    "006208": "富邦台50", "00646": "元大 S&P 500", "00713": "元大台灣高息低波",
    "00697B": "元大美債 7–10 年", "00754B": "群益 AAA–AA 公司債",
}
EQUITY_TICKERS = {"006208", "00646", "00713"}
EQUITY_BOUNDS_BY_PROFILE = {
    "偏保守型": (0.20, 0.35),
    "保守型": (0.30, 0.45),
    "穩健型": (0.45, 0.60),
    "成長型": (0.60, 0.75),
    "積極型": (0.70, 0.85),
}

st.set_page_config(page_title="理財小幫手｜和柴柴一起慢慢理財", page_icon="🐕", layout="wide")

SHIBA_IMAGE_PATH = BASE_DIR / "shiba_assistant.webp"
if not SHIBA_IMAGE_PATH.exists():
    SHIBA_IMAGE_PATH = BASE_DIR / "shiba_assistant.png"
try:
    SHIBA_BYTES = SHIBA_IMAGE_PATH.read_bytes()
    SHIBA_MIME = "image/webp" if SHIBA_IMAGE_PATH.suffix.lower() == ".webp" else "image/png"
    SHIBA_DATA_URI = f"data:{SHIBA_MIME};base64,{base64.b64encode(SHIBA_BYTES).decode('ascii')}"
except OSError:
    SHIBA_DATA_URI = ""

st.markdown("""
<style>
:root {
  --ink: #34433b;
  --muted: #718078;
  --sage: #789383;
  --sage-dark: #527363;
  --sage-soft: #eaf1e9;
  --cream: #faf8f1;
  --paper: #fffefa;
  --line: #e6e9df;
  --sand: #f2eadb;
  --peach: #f7e8dc;
}
.stApp {
  background: linear-gradient(180deg, #faf9f4 0%, #f6f8f3 52%, #faf8f2 100%);
  color: var(--ink);
  font-family: "Microsoft JhengHei", "Noto Sans TC", "PingFang TC", sans-serif;
}
.block-container {padding-top: 1.25rem; padding-bottom: 2.4rem; max-width: 1280px;}
[data-testid="stHeader"] {background: rgba(250,249,244,.82);}
[data-testid="stSidebar"] {background: #f0f4ed; border-right: 1px solid #e2e9df;}
[data-testid="stSidebar"] .block-container {padding-top: 1.4rem;}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {color: #425a4d;}
.hero {
  position: relative; display: flex; align-items: center; justify-content: space-between;
  min-height: 174px; overflow: hidden; padding: 1.55rem 1.8rem;
  border-radius: 24px; border: 1px solid #dfe9dc;
  background: linear-gradient(112deg, #e8f1e7 0%, #f5f3e7 65%, #f7ecdf 100%);
  box-shadow: 0 8px 24px rgba(71, 97, 79, .055); margin-bottom: 1.35rem;
}
.hero-copy {position: relative; z-index: 2; max-width: 76%;}
.hero-kicker {display: inline-block; padding: .28rem .68rem; border-radius: 999px; background: rgba(255,255,255,.68); color: #627c6e; font-size: .82rem; font-weight: 650; letter-spacing: .04em; margin-bottom: .55rem;}
.hero h1 {margin: 0 0 .45rem 0; color: #385247; font-size: 2rem; line-height: 1.22; font-weight: 780;}
.hero p {margin: 0; color: #64776c; font-size: 1rem; line-height: 1.7;}
.hero-dog {width: 158px; height: 158px; object-fit: contain; align-self: flex-end; margin: -10px 2px -24px 1rem; filter: drop-shadow(0 8px 8px rgba(85,73,46,.12)); animation: dogFloat 3.2s ease-in-out infinite;}
@keyframes dogFloat {0%,100%{transform:translateY(0) rotate(-1deg)}50%{transform:translateY(-7px) rotate(1deg)}}
.assistant-note {background: #f5f0e5; border: 1px solid #eee4d2; color: #665d4e; padding: .85rem 1rem; border-radius: 16px; line-height: 1.7;}
.assistant-note strong {color: #4e695b;}
[data-testid="stMetric"] {background: rgba(255,254,250,.92); border: 1px solid var(--line); padding: 14px 16px; border-radius: 17px; box-shadow: 0 3px 12px rgba(70,85,70,.035);}
[data-testid="stMetricLabel"] {color: #718078;}
[data-testid="stMetricValue"] {color: #3f5d4e; font-weight: 750;}
.stButton > button, .stFormSubmitButton > button, [data-testid="stDownloadButton"] > button {
  border-radius: 13px; min-height: 2.75rem; font-weight: 650; border: 1px solid #d9e4d8;
  transition: transform .15s ease, box-shadow .15s ease, background .15s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover, [data-testid="stDownloadButton"] > button:hover {transform: translateY(-1px); box-shadow: 0 5px 14px rgba(75,102,83,.10);}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {background: #668572; border-color: #668572; color: white;}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {background: #557663; border-color: #557663;}
[data-baseweb="input"] > div, [data-baseweb="select"] > div, [data-testid="stNumberInput"] input, [data-testid="stTextInput"] input {background: #fffefa; border-radius: 12px; border-color: #dfe6dc;}
[data-testid="stTabs"] [data-baseweb="tab-list"] {gap: .35rem; border-bottom: 1px solid #e4e9df;}
[data-testid="stTabs"] button[role="tab"] {border-radius: 12px 12px 0 0; color: #718078; padding: .65rem .85rem;}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {color: #456b57; background: #edf3eb; font-weight: 700;}
[data-testid="stAlert"] {border-radius: 15px; border-width: 1px;}
[data-testid="stExpander"] {border: 1px solid #e4e9df; border-radius: 14px; background: rgba(255,254,250,.64);}
[data-testid="stDataFrame"] {border: 1px solid #e6e9df; border-radius: 14px; overflow: hidden;}
hr {border-color: #e6e9df;}
.small-note {font-size: .93rem; color: var(--muted);}
.calc-panel {
  display: flex; align-items: center; gap: 1.25rem; padding: 1rem 1.35rem;
  border-radius: 20px; border: 1px solid #dce8db;
  background: linear-gradient(105deg, #eef5ed 0%, #fffdf6 72%, #fbf0e5 100%);
  box-shadow: 0 8px 24px rgba(71,97,79,.06); margin: .55rem 0 1rem 0;
}
.calc-dog {width: 116px; height: 116px; object-fit: contain; flex: 0 0 116px; filter: drop-shadow(0 5px 7px rgba(85,73,46,.10)); animation: dogFloat 2s ease-in-out infinite;}
.calc-title {font-size: 1.12rem; color: #3f5d4e; font-weight: 760; margin-bottom: .24rem;}
.calc-line {color: #668071; font-size: 1rem; font-weight: 700; margin-bottom: .55rem;}
.calc-dots b {display: inline-block; animation: dotHop 1.15s infinite ease-in-out; font-size: 1.25rem; margin-left: 2px;}
.calc-dots b:nth-child(2) {animation-delay: .16s;} .calc-dots b:nth-child(3) {animation-delay: .32s;}
@keyframes dotHop {0%,60%,100%{transform:translateY(0); opacity:.42}30%{transform:translateY(-5px); opacity:1}}
.calc-track {height: 7px; width: min(100%, 440px); background: #e1eadd; border-radius: 99px; overflow: hidden; margin: .35rem 0 .45rem;}
.calc-track span {display: block; width: 36%; height: 100%; border-radius: 99px; background: linear-gradient(90deg,#9db8a1,#628773,#9db8a1); animation: progressSlide 1.8s ease-in-out infinite;}
@keyframes progressSlide {0%{transform:translateX(-110%)}100%{transform:translateX(300%)}}
.calc-detail {font-size: .86rem; color: #7a887f; line-height: 1.55;}
@media (max-width: 760px) {
  .block-container {padding-top: .8rem;}
  .hero {min-height: 145px; padding: 1.05rem 1rem; border-radius: 18px;}
  .hero h1 {font-size: 1.55rem;} .hero p {font-size: .9rem; max-width: 95%;}
  .hero-dog {width: 108px; height: 108px; margin-right: -8px;}
  .hero-copy {max-width: 78%;}
  .calc-panel {gap: .7rem; padding: .8rem;} .calc-dog {width: 82px; height: 82px; flex-basis: 82px;}
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {animation-duration: .01ms !important; animation-iteration-count: 1 !important; scroll-behavior: auto !important;}
}
</style>
""", unsafe_allow_html=True)

_dog_tag = f'<img class="hero-dog" src="{SHIBA_DATA_URI}" alt="柴柴理財小助手">' if SHIBA_DATA_URI else '<div class="hero-dog">🐕</div>'
st.markdown(f"""
<div class="hero">
  <div class="hero-copy">
    <div class="hero-kicker">你的日常理財小幫手</div>
    <h1>理財小幫手</h1>
    <p>嗨，我是柴柴 🐾 陪你慢慢整理投資方向。<br>不用先懂投資，先從了解自己的生活和想法開始。</p>
  </div>
  {_dog_tag}
</div>
""", unsafe_allow_html=True)
if CHINESE_FONT_NAME is None:
    st.warning("這台電腦目前找不到可用的中文字型，圖表中的中文可能會顯示成方框。Windows 建議確認已安裝「微軟正黑體（Microsoft JhengHei）」，安裝後重新啟動本系統即可。")

@st.cache_data(show_spinner=False)
def load_default_dataset(path: str):
    return core.load_teJ_long(path)


@st.cache_data(show_spinner=False)
def load_default_rf(path: str):
    return core.load_risk_free(path)


def _json_default(value):
    """Convert numpy/pandas values into JSON-safe Python values."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def list_saved_runs():
    """Local desktop history only. Public deployments never read shared server folders."""
    if PRIVATE_DEMO:
        return []
    records = []
    if not SAVED_RUNS_DIR.exists():
        return records
    for manifest_path in SAVED_RUNS_DIR.glob("*/run_record.json"):
        try:
            record = json.loads(manifest_path.read_text(encoding="utf-8"))
            record["folder"] = str(manifest_path.parent)
            records.append(record)
        except Exception:
            continue
    return sorted(records, key=lambda x: x.get("saved_at", ""), reverse=True)


def save_run_snapshot(run_id: str, config: dict, bt: dict, elapsed_seconds: float = 0.0) -> Path:
    """Save a local snapshot in desktop mode only; public mode must not write user data to shared disk."""
    if PRIVATE_DEMO:
        raise RuntimeError("私人雲端展示版不會把個人問卷或回測紀錄寫入共用伺服器，請使用下載備份功能。")
    SAVED_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    saved_at = datetime.now().astimezone()
    folder_name = f"{saved_at.strftime('%Y%m%d_%H%M%S')}_{run_id[:8]}"
    folder = SAVED_RUNS_DIR / folder_name
    folder.mkdir(parents=True, exist_ok=False)

    record = {
        "schema_version": 1,
        "run_id": run_id,
        "saved_at": saved_at.isoformat(timespec="seconds"),
        "investor_type": config.get("investor_profile", {}).get("type", "未分類"),
        "rebalance_frequency": config.get("rebalance_frequency", "季"),
        "initial_capital_twd": config.get("initial_capital_twd", 0),
        "config": config,
        "elapsed_seconds": float(elapsed_seconds or 0.0),
    }
    (folder / "run_record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8"
    )

    performance = bt.get("performance", pd.DataFrame())
    if isinstance(performance, pd.DataFrame):
        performance.to_csv(folder / "績效比較.csv", encoding="utf-8-sig")
    for key, filename in [
        ("trades", "交易明細.csv"),
        ("predictions", "模型估計紀錄.csv"),
        ("signal_eval", "模型訊號檢查.csv"),
        ("bootstrap", "策略差異檢查.csv"),
    ]:
        frame = bt.get(key, pd.DataFrame())
        if isinstance(frame, pd.DataFrame):
            frame.to_csv(folder / filename, index=False, encoding="utf-8-sig")

    instructions = f"""理財小幫手｜這次模擬的備份

設定編號：{run_id}
保存時間：{record['saved_at']}
投資風格：{record['investor_type']}
試算金額：NT${float(record['initial_capital_twd']):,.0f}

這個資料夾保存了本次模擬的設定、績效比較、交易明細及模型估計紀錄。
要重做同一次模擬：開啟理財小幫手，在左側「之前保存的結果」選擇這筆紀錄，按「套用並重新跑一次」。

提醒：要完全核對結果，請使用相同版本的程式、內建資料及套件版本。若程式或資料已更新，系統會提醒你結果只能作為參考比較。
"""
    (folder / "如何使用這份備份.txt").write_text(instructions, encoding="utf-8")
    return folder


def make_run_backup_zip(folder_path: str | Path) -> bytes:
    """Create a portable ZIP backup with config, performance and detailed records."""
    folder = Path(folder_path)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(folder.rglob("*")):
            if file_path.is_file():
                arcname = f"RoboAdvisor_Run_Backup/{file_path.relative_to(folder).as_posix()}"
                zf.write(file_path, arcname=arcname)
    return buffer.getvalue()


def make_public_run_backup_zip(run_id: str, config: dict, bt: dict, repro_payload: dict, elapsed_seconds: float = 0.0) -> bytes:
    """Build a per-visitor backup in memory; never writes personal data to server disk."""
    buffer = io.BytesIO()
    saved_at = datetime.now().astimezone().isoformat(timespec="seconds")
    record = {
        "schema_version": 1,
        "run_id": run_id,
        "saved_at": saved_at,
        "investor_type": config.get("investor_profile", {}).get("type", "未分類"),
        "initial_capital_twd": config.get("initial_capital_twd", 0),
        "config": config,
        "elapsed_seconds": float(elapsed_seconds or 0.0),
    }
    readme = """理財小幫手｜這次模擬備份\n\n這份 ZIP 只包含本次使用者自行下載的設定與結果。公開網站不會把個別問卷或回測紀錄寫入所有訪客共用的伺服器資料夾。\n\n若要重跑：重新開啟理財小幫手，在「結果與設定」頁面匯入本次備份中的「backtest_reproducibility.json」。系統會套用問卷答案與模擬條件，並使用網站固定的 ETF 資料重新計算。\n\n注意：只有在程式版本、內建資料與套件環境相同時，才適合進行完全一致的核對。\n"""
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        root = "RoboAdvisor_Run_Backup/"
        zf.writestr(root + "run_record.json", json.dumps(record, ensure_ascii=False, indent=2, default=_json_default))
        zf.writestr(root + "backtest_reproducibility.json", json.dumps(repro_payload, ensure_ascii=False, indent=2, default=_json_default))
        zf.writestr(root + "如何使用這份備份.txt", readme)
        performance = bt.get("performance", pd.DataFrame())
        if isinstance(performance, pd.DataFrame):
            zf.writestr(root + "績效比較.csv", performance.to_csv(encoding="utf-8-sig"))
        for key, filename in [
            ("trades", "交易明細.csv"),
            ("predictions", "模型估計紀錄.csv"),
            ("signal_eval", "模型訊號檢查.csv"),
            ("bootstrap", "策略差異檢查.csv"),
        ]:
            frame = bt.get(key, pd.DataFrame())
            if isinstance(frame, pd.DataFrame):
                zf.writestr(root + filename, frame.to_csv(index=False, encoding="utf-8-sig"))
    return buffer.getvalue()


def _restore_public_settings_from_json(uploaded_file):
    """Safely restore only whitelisted settings from a user-supplied JSON backup."""
    raw_bytes = uploaded_file.getvalue()
    if len(raw_bytes) > 1_000_000:
        raise ValueError("設定檔超過 1 MB，請選擇理財小幫手下載的設定 JSON。")
    payload = json.loads(raw_bytes.decode("utf-8-sig"))
    config = payload.get("config")
    if not isinstance(config, dict):
        raise ValueError("找不到設定內容。請選擇本系統下載的 backtest_reproducibility.json。")
    answers = config.get("investor_questionnaire_answers")
    if not isinstance(answers, dict):
        raise ValueError("這份設定沒有完整問卷答案，無法還原。")
    allowed_answers = {
        "age": {"30 歲以下", "31～45 歲", "46～60 歲", "60 歲以上"},
        "income": {"目前沒有固定收入", "收入固定，但每個月剩下不多", "收入穩定，也有一些結餘", "收入穩定，手邊資金也充裕"},
        "liquidity": {"這 1～2 年可能會用到一大筆錢", "需要先留好緊急預備金", "這筆錢短期內用不到"},
        "liabilities": {"目前負擔比較重", "有一些貸款或分期", "負債不多或沒有負債"},
        "experience": {"還沒投資過", "投資約 1～3 年", "投資約 3～5 年", "投資超過 5 年"},
        "horizon": {"不到 1 年", "大約 1～3 年", "大約 3～5 年", "5 年以上"},
        "risk_tolerance": {"希望本金盡量不要減少", "短期少 5%～10% 還可以接受", "短期少 10%～20% 還能接受", "短期跌超過 20% 也能承受"},
        "loss_response": {"會很擔心，想先全部賣掉", "可能先賣掉一部分", "先冷靜觀察，照原本計畫走", "如果確認是好機會，可能會分批加碼"},
        "herding": {"大家都在買時，我也容易心動", "會先做一點功課，再決定要不要買", "通常照自己的計畫，不太跟風", "不太追熱門題材"},
    }
    for key, choices in allowed_answers.items():
        if answers.get(key) not in choices:
            raise ValueError(f"問卷答案「{key}」格式不正確，請使用本系統下載的備份。")

    score, investor_type, gamma_value, advice = profile_from_answers(
        answers["age"], answers["income"], answers["liquidity"], answers["liabilities"],
        answers["experience"], answers["horizon"], answers["risk_tolerance"],
        answers["loss_response"], answers["herding"]
    )

    # Restore only known widget settings and clamp them to supported ranges.
    capital = int(float(config.get("initial_capital_twd", 1_000_000)))
    if not 10_000 <= capital <= 100_000_000:
        raise ValueError("試算金額超出可接受範圍。")
    rebalance = config.get("rebalance_frequency", "季")
    if rebalance not in {"月", "季"}:
        raise ValueError("再平衡頻率格式不正確。")
    fallback_pct = float(config.get("fallback_risk_free_rate_annual", 0.015)) * 100
    if not -2.0 <= fallback_pct <= 10.0:
        raise ValueError("備用利率超出可接受範圍。")
    training_window = int(config.get("training_window_trading_days", 504))
    horizon = int(config.get("forecast_horizon_trading_days", 20))
    if training_window not in {252, 378, 504, 630, 756} or horizon not in {5, 10, 20, 40}:
        raise ValueError("模型訓練或預測期間設定不支援。")
    transaction_cost = float(config.get("transaction_cost_one_way_bps", 15.0))
    max_weight = float(config.get("max_asset_weight", 0.40))
    tau_value = float(config.get("black_litterman_tau", 0.05))
    seed = int(config.get("random_state", 42))
    if not 0 <= transaction_cost <= 100 or not 0.40 <= max_weight <= 0.80 or not 0.01 <= tau_value <= 0.20 or not 0 <= seed <= 999999:
        raise ValueError("進階設定超出系統可接受範圍。")

    st.session_state["profile"] = {"score": score, "type": investor_type, "gamma": gamma_value, "advice": advice}
    st.session_state["profile_answers"] = answers
    st.session_state["cfg_initial_capital"] = capital
    st.session_state["cfg_rebalance"] = rebalance
    st.session_state["cfg_fallback_rf"] = fallback_pct
    st.session_state["cfg_training_window"] = training_window
    st.session_state["cfg_horizon"] = horizon
    st.session_state["cfg_transaction_cost"] = transaction_cost
    st.session_state["cfg_max_weight"] = int(round(max_weight * 100 / 5) * 5)
    st.session_state["cfg_tau"] = round(tau_value, 2)
    st.session_state["cfg_seed"] = seed
    st.session_state.pop("bt_result", None)
    st.session_state.pop("bt_config_id", None)
    st.session_state["public_replay_reference"] = payload
    st.session_state["auto_run_backtest"] = True
    st.session_state["restore_message"] = "已讀取你上次下載的設定，正在用網站目前的固定資料重新模擬。"


def process_public_settings_upload():
    """Process a JSON settings backup before widgets are instantiated."""
    if not PRIVATE_DEMO:
        return
    uploaded = st.session_state.get("public_settings_restore_upload")
    if uploaded is None:
        return
    digest = hashlib.sha256(uploaded.getvalue()).hexdigest()
    if st.session_state.get("public_settings_restore_hash") == digest:
        return
    try:
        _restore_public_settings_from_json(uploaded)
        st.session_state["public_settings_restore_hash"] = digest
    except Exception as exc:
        st.session_state["public_settings_restore_hash"] = digest
        st.session_state["public_settings_restore_error"] = str(exc)


def apply_saved_run(folder_path: str):
    """Streamlit callback: restore a saved profile and all replay-relevant controls."""
    folder = Path(folder_path)
    record = json.loads((folder / "run_record.json").read_text(encoding="utf-8"))
    cfg = record.get("config", {})
    profile = cfg.get("investor_profile")
    answers = cfg.get("investor_questionnaire_answers")
    if not profile or not answers:
        st.session_state["restore_error"] = "這份舊紀錄沒有完整問卷資料，無法自動還原。"
        return

    st.session_state["profile"] = profile
    st.session_state["profile_answers"] = answers
    st.session_state["cfg_initial_capital"] = int(cfg.get("initial_capital_twd", 1_000_000))
    st.session_state["cfg_rebalance"] = cfg.get("rebalance_frequency", "季")
    st.session_state["cfg_fallback_rf"] = float(cfg.get("fallback_risk_free_rate_annual", 0.015) * 100.0)
    st.session_state["cfg_training_window"] = int(cfg.get("training_window_trading_days", 504))
    st.session_state["cfg_horizon"] = int(cfg.get("forecast_horizon_trading_days", 20))
    st.session_state["cfg_transaction_cost"] = float(cfg.get("transaction_cost_one_way_bps", 15.0))
    st.session_state["cfg_max_weight"] = int(round(float(cfg.get("max_asset_weight", 0.40)) * 100))
    st.session_state["cfg_tau"] = float(cfg.get("black_litterman_tau", 0.05))
    st.session_state["cfg_seed"] = int(cfg.get("random_state", 42))
    st.session_state.pop("bt_result", None)
    st.session_state.pop("bt_config_id", None)
    st.session_state["replay_reference_folder"] = str(folder)
    st.session_state["auto_run_backtest"] = True
    st.session_state["restore_message"] = f"已載入 {record.get('saved_at', '')} 保存的設定，現在會用相同條件重新模擬。"


def saved_run_label(record: dict) -> str:
    saved_at = str(record.get("saved_at", ""))[:16].replace("T", " ")
    profile = record.get("investor_type", "未分類")
    capital = float(record.get("initial_capital_twd", 0) or 0)
    return f"{saved_at}｜{profile}｜NT${capital:,.0f}｜編號 {str(record.get('run_id',''))[:8]}"


@st.cache_data(show_spinner=False)
def latest_ai_prediction(returns: pd.DataFrame, training_window: int, horizon: int, seed: int):
    store = core.feature_and_target_data(returns, horizon)
    return core.train_ai_views(returns, store, len(returns)-1, training_window, horizon, seed)


@st.cache_data(show_spinner=False)
def execute_backtest(returns: pd.DataFrame, prices: pd.DataFrame, rf_daily: pd.Series,
                     training_window: int, horizon: int, frequency: str, cost_bps: float,
                     max_weight: float, gamma: float, tau: float, seed: int, initial_capital: float,
                     equity_mask_tuple: tuple, equity_bounds_tuple: tuple):
    # Use 1/N consistently because the active five-ETF universe does not have a complete same-date AUM snapshot.
    equal_prior = np.repeat(1.0/returns.shape[1], returns.shape[1])
    return core.walk_forward_backtest(
        returns, prices, rf_daily, training_window, horizon, frequency,
        cost_bps, max_weight, gamma, tau, equal_prior, seed, initial_capital,
        np.asarray(equity_mask_tuple, dtype=bool), tuple(equity_bounds_tuple)
    )


def profile_from_answers(age, income, liquidity, liabilities, experience, horizon, risk_tolerance, loss_response, herding):
    """Convert everyday questionnaire answers into a transparent risk-profile score."""
    maps = {
        "age": {"30 歲以下":4,"31～45 歲":3,"46～60 歲":2,"60 歲以上":1},
        "income": {"目前沒有固定收入":1,"收入固定，但每個月剩下不多":2,"收入穩定，也有一些結餘":3,"收入穩定，手邊資金也充裕":4},
        "liquidity": {"這 1～2 年可能會用到一大筆錢":1,"需要先留好緊急預備金":2,"這筆錢短期內用不到":4},
        "liabilities": {"目前負擔比較重":1,"有一些貸款或分期":2,"負債不多或沒有負債":4},
        "experience": {"還沒投資過":1,"投資約 1～3 年":2,"投資約 3～5 年":3,"投資超過 5 年":4},
        "horizon": {"不到 1 年":1,"大約 1～3 年":2,"大約 3～5 年":3,"5 年以上":4},
        "risk": {"希望本金盡量不要減少":1,"短期少 5%～10% 還可以接受":2,"短期少 10%～20% 還能接受":3,"短期跌超過 20% 也能承受":4},
        "loss": {"會很擔心，想先全部賣掉":1,"可能先賣掉一部分":2,"先冷靜觀察，照原本計畫走":3,"如果確認是好機會，可能會分批加碼":4},
        "herding": {"大家都在買時，我也容易心動":1,"會先做一點功課，再決定要不要買":2,"通常照自己的計畫，不太跟風":3,"不太追熱門題材":4},
    }
    financial = np.mean([maps["age"][age],maps["income"][income],maps["liquidity"][liquidity],maps["liabilities"][liabilities]])
    preference = np.mean([maps["experience"][experience],maps["horizon"][horizon],maps["risk"][risk_tolerance]])
    behavior = np.mean([maps["loss"][loss_response],maps["herding"][herding]])
    score = float((financial*.4+preference*.35+behavior*.25)*5)
    if score <= 7: return score,"偏保守型",15.0,"你比較重視資金安全與隨時能用得到。投資時可以先求穩，別讓短期波動影響生活安排。"
    if score <= 11: return score,"保守型",6.0,"你希望資產慢慢累積，也不想承受太大的起伏。保留緊急預備金、分散投資會比較安心。"
    if score <= 14: return score,"穩健型",2.5,"你願意接受一些市場起伏，換取長期成長的機會。分散配置、定期檢視會是合適的做法。"
    if score <= 17: return score,"成長型",1.0,"你對市場波動有一定心理準備，也願意讓資產有成長空間。仍建議分散投資，不把資金集中在單一標的。"
    return score,"積極型",0.2,"你比較能接受資產上下波動，重視長期成長。即使如此，也建議保留生活預備金，並替單一標的設定上限。"

def format_pct_df(df: pd.DataFrame, columns):
    return df.style.format({c:"{:.2%}" for c in columns if c in df.columns})


def show_shiba_loading(placeholder, title: str, detail: str):
    """Render a gentle Shiba + animated '計算中...' panel while synchronous work runs."""
    dog = f'<img class="calc-dog" src="{SHIBA_DATA_URI}" alt="柴柴正在幫忙計算">' if SHIBA_DATA_URI else '<div class="calc-dog">🐕</div>'
    placeholder.markdown(f"""
    <div class="calc-panel">
      {dog}
      <div style="flex:1; min-width:0;">
        <div class="calc-title">{title}</div>
        <div class="calc-line">計算中<span class="calc-dots"><b>・</b><b>・</b><b>・</b></span></div>
        <div class="calc-track"><span></span></div>
        <div class="calc-detail">{detail}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    # Give the browser a brief moment to paint the animation before Python starts the heavy task.
    time.sleep(0.18)


def fig_cumulative(bt):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for name, result in bt["results"].items():
        ax.plot(result["wealth"].index, result["wealth"].values, label=name, linewidth=1.8)
    display_names = {"1/N 等權":"平均分配", "MPT":"依歷史風險調整", "BL-動能觀點":"加入市場趨勢判斷", "AI＋BL":"模型輔助配置"}
    for line in ax.get_lines():
        line.set_label(display_names.get(line.get_label(), line.get_label()))
    ax.set_title("不同投資方式的資產變化")
    ax.set_ylabel("資產變化（起始資金 = 1）")
    ax.grid(alpha=.25)
    ax.legend(ncol=4)
    fig.tight_layout()
    return fig




def require_completed_questionnaire():
    """A friendly onboarding flow. No calculations are shown before submission."""
    if st.session_state.get("profile") and st.session_state.get("profile_answers"):
        return

    st.markdown("## 先讓柴柴認識一下你吧！")
    st.write("我們先聊聊你的生活、用錢習慣和面對漲跌時的感受。沒有標準答案，也不用有投資經驗，照平常的自己回答就好。")
    st.markdown('<div class="assistant-note"><strong>柴柴：</strong>放心，我不會考你金融知識！大約 2～3 分鐘，回答 9 個小問題，我就能先幫你整理投資方向。</div>', unsafe_allow_html=True)
    if PRIVATE_DEMO:
        st.caption("隱私小提醒：不需要填姓名、身分證字號、銀行帳號或聯絡方式。問卷答案只用於目前這次瀏覽操作，不會寫入所有訪客共用的紀錄資料夾；重新整理或關閉頁面後，這次問卷狀態就會清除。")

    # Returning users can restore a saved run before answering the onboarding form again.
    first_page_saved = list_saved_runs()
    if first_page_saved:
        with st.expander("以前有保存過？直接使用之前的設定", expanded=False):
            st.caption("不用重新填問卷。選一筆之前保存的紀錄，就會自動還原當時的答案並重新跑一次。")
            first_page_labels = [saved_run_label(r) for r in first_page_saved]
            first_page_idx = st.selectbox("選擇以前的紀錄", range(len(first_page_saved)),
                                          format_func=lambda i: first_page_labels[i],
                                          key="saved_run_selector_onboarding")
            st.button("載入這份紀錄並重新跑一次", type="primary", use_container_width=True,
                      on_click=apply_saved_run, args=(first_page_saved[int(first_page_idx)]["folder"],))

    age_options = ["30 歲以下", "31～45 歲", "46～60 歲", "60 歲以上"]
    income_options = ["目前沒有固定收入", "收入固定，但每個月剩下不多", "收入穩定，也有一些結餘", "收入穩定，手邊資金也充裕"]
    liquidity_options = ["這 1～2 年可能會用到一大筆錢", "需要先留好緊急預備金", "這筆錢短期內用不到"]
    liabilities_options = ["目前負擔比較重", "有一些貸款或分期", "負債不多或沒有負債"]
    experience_options = ["還沒投資過", "投資約 1～3 年", "投資約 3～5 年", "投資超過 5 年"]
    horizon_options = ["不到 1 年", "大約 1～3 年", "大約 3～5 年", "5 年以上"]
    risk_options = ["希望本金盡量不要減少", "短期少 5%～10% 還可以接受", "短期少 10%～20% 還能接受", "短期跌超過 20% 也能承受"]
    loss_options = ["會很擔心，想先全部賣掉", "可能先賣掉一部分", "先冷靜觀察，照原本計畫走", "如果確認是好機會，可能會分批加碼"]
    herding_options = ["大家都在買時，我也容易心動", "會先做一點功課，再決定要不要買", "通常照自己的計畫，不太跟風", "不太追熱門題材"]

    with st.form("mandatory_investor_profile", clear_on_submit=False):
        st.markdown("**先聊聊你目前的生活狀況**")
        left, right = st.columns(2)
        with left:
            age = st.selectbox("1. 你的年齡大約在哪個區間？", ["請選擇"] + age_options, key="onboard_age")
            income = st.selectbox("2. 目前收入狀況比較接近哪一種？", ["請選擇"] + income_options, key="onboard_income")
            liquidity = st.selectbox("3. 這筆準備投資的錢，近期會用到嗎？", ["請選擇"] + liquidity_options, key="onboard_liquidity")
            liabilities = st.selectbox("4. 目前有沒有貸款、分期等負擔？", ["請選擇"] + liabilities_options, key="onboard_liabilities")
            experience = st.selectbox("5. 你對投資熟悉嗎？", ["請選擇"] + experience_options, key="onboard_experience")
        with right:
            horizon_q = st.selectbox("6. 這筆錢預計放多久？", ["請選擇"] + horizon_options, key="onboard_horizon")
            risk_tolerance = st.selectbox("7. 如果投資暫時下跌，你大概能接受多少？", ["請選擇"] + risk_options, key="onboard_risk")
            loss_response = st.selectbox("8. 假設投資的錢一個月少了 20%，你可能會？", ["請選擇"] + loss_options, key="onboard_loss")
            herding = st.selectbox("9. 看到大家都在討論某個熱門標的，你通常會？", ["請選擇"] + herding_options, key="onboard_herding")
        st.caption("小提醒：請以自己的真實狀況作答，不需要選看起來最厲害的答案。")
        accepted = st.checkbox("我知道這是課程研究與理財規劃參考工具，模擬結果不代表未來一定會獲利。", key="onboard_disclaimer")
        submitted = st.form_submit_button("填好了！讓柴柴幫我看看", type="primary", use_container_width=True)

    if submitted:
        answers = {
            "age": age, "income": income, "liquidity": liquidity, "liabilities": liabilities,
            "experience": experience, "horizon": horizon_q, "risk_tolerance": risk_tolerance,
            "loss_response": loss_response, "herding": herding,
        }
        missing = [k for k, v in answers.items() if v == "請選擇"]
        if missing or not accepted:
            st.error("還有題目沒有選，或尚未勾選下方說明。確認一下就可以繼續囉！")
        else:
            score, investor_type, gamma_value, advice = profile_from_answers(
                age, income, liquidity, liabilities, experience, horizon_q,
                risk_tolerance, loss_response, herding
            )
            st.session_state["profile"] = {
                "score": score, "type": investor_type, "gamma": gamma_value, "advice": advice
            }
            st.session_state["profile_answers"] = answers
            st.session_state.pop("bt_result", None)
            st.session_state.pop("bt_config_id", None)
            st.rerun()

    st.markdown("---")
    st.caption("本系統使用課程專案內建的五檔 ETF 歷史資料。你不需要準備或上傳任何檔案。")
    st.stop()

process_public_settings_upload()
if PRIVATE_DEMO and st.session_state.get("public_settings_restore_error"):
    st.error("設定備份讀取失敗：" + st.session_state.pop("public_settings_restore_error"))
require_completed_questionnaire()

# ----------------------------- Sidebar: user-friendly settings -----------------------------
profile = st.session_state["profile"]
with st.sidebar:
    st.header("你的設定")
    st.markdown("**剛才問卷整理出的投資風格**")
    st.write(f"{profile['type']}｜依照剛才的問卷整理")
    if st.button("重新填寫問卷", use_container_width=True):
        for key in list(st.session_state.keys()):
            if key.startswith("onboard_") or key in {"profile", "profile_answers", "bt_result", "bt_config_id", "bt_config", "replay_reference_folder"}:
                st.session_state.pop(key, None)
        st.rerun()

    saved_records = list_saved_runs()
    if saved_records:
        with st.expander("之前保存的結果｜想再做一次？", expanded=False):
            st.caption("選一筆以前保存的模擬，系統會自動帶回當時的問卷與設定，再幫你重跑。")
            option_labels = [saved_run_label(r) for r in saved_records]
            selected_idx = st.selectbox("選擇之前的紀錄", range(len(saved_records)),
                                        format_func=lambda i: option_labels[i], key="saved_run_selector")
            selected_record = saved_records[int(selected_idx)]
            st.button("套用並重新跑一次", type="primary", use_container_width=True,
                      on_click=apply_saved_run, args=(selected_record["folder"],))
    if st.session_state.get("restore_message"):
        st.success(st.session_state.pop("restore_message"))
    if st.session_state.get("restore_error"):
        st.error(st.session_state.pop("restore_error"))

    st.divider()
    initial_capital = st.number_input("想用多少錢試算？（新台幣）", 10000, 100000000, 1000000, 100000,
                                      help="這只是模擬金額，不會真的扣款或下單。", key="cfg_initial_capital")
    rebalance = st.radio("多久檢查一次投資比例？", ["季", "月"], index=0, horizontal=True,
                         help="每月調整比較頻繁；每季調整比較不容易一直買進賣出。", key="cfg_rebalance")
    with st.expander("進階設定（一般使用可以先不用調整）"):
        st.caption("這些設定主要用來做課堂研究與不同條件的回測比較。平常使用保留預設值即可。")
        fallback_rf_pct = st.number_input("無風險利率缺值時的備用年利率（%）", -2.0, 10.0, 1.5, 0.1, key="cfg_fallback_rf")
        training_window = st.select_slider("模型參考多久的歷史資料", options=[252, 378, 504, 630, 756], value=504,
                                            help="252 個交易日約為一年。", key="cfg_training_window")
        horizon = st.select_slider("模型估計未來多久", options=[5, 10, 20, 40], value=20,
                                   help="20 個交易日約為一個月。", key="cfg_horizon")
        transaction_cost_bps = st.number_input("單邊交易成本（bps）", 0.0, 100.0, 15.0, 1.0,
                                                help="15 bps 約等於每次買進或賣出金額的 0.15%。", key="cfg_transaction_cost")
        max_weight_pct = st.slider("單一 ETF 最高配置比例（%）", 40, 80, 40, 5, key="cfg_max_weight")
        tau = st.slider("BL 先驗不確定性 τ", 0.01, 0.20, 0.05, 0.01, key="cfg_tau")
        random_seed = st.number_input("模型隨機種子", 0, 999999, 42, 1, key="cfg_seed")
    st.caption("資料固定使用專案內建的 TEJ 與央行資料。保存後可一鍵重跑，不需要自己記錄參數。")
gamma = float(profile["gamma"])

# The dataset is bundled with the project and is the only permitted data source.
try:
    returns, prices, raw = load_default_dataset(str(DEFAULT_DATA))
    data_source = f"專案固定 TEJ 資料：{DEFAULT_DATA.name}"
    data_hash = core.sha256_file(DEFAULT_DATA)
except Exception as exc:
    st.error(f"專案內建 TEJ 市場資料載入失敗：{exc}")
    st.stop()

if len(returns) < 300 or returns.shape[1] < 2:
    st.error("有效共同交易日或 ETF 數量不足，請檢查專案內建資料。")
    st.stop()
returns = returns.reindex(columns=list(ACTIVE_ASSET_NAMES))
prices = prices.reindex(columns=list(ACTIVE_ASSET_NAMES))
assets = list(returns.columns)
asset_names = raw.drop_duplicates("ETF代碼").set_index("ETF代碼")["ETF名稱"].to_dict() if "ETF代碼" in raw.columns else {}
asset_names.update(ACTIVE_ASSET_NAMES)
if set(assets) != set(ACTIVE_ASSET_NAMES):
    st.error(f"專案固定 ETF 資料與設定的資產池不一致。預期：{list(ACTIVE_ASSET_NAMES)}；實際：{assets}。")
    st.stop()
max_weight = max(float(max_weight_pct)/100.0, 1.0/len(assets))
equity_mask = np.asarray([ticker in EQUITY_TICKERS for ticker in assets], dtype=bool)
equity_bounds = EQUITY_BOUNDS_BY_PROFILE[profile["type"]]
equity_lower, equity_upper = equity_bounds

try:
    rf_monthly = load_default_rf(str(DEFAULT_RF))
    rf_data_hash = core.sha256_file(DEFAULT_RF)
    rf_source_label = f"專案固定資料：{DEFAULT_RF.name}"
except Exception as exc:
    st.warning(f"內建無風險利率資料讀取失敗，使用設定的備援利率：{exc}")
    rf_monthly = None
    rf_data_hash = "fallback_only"
    rf_source_label = "備援年利率"
rf_daily = core.align_risk_free(returns.index, rf_monthly, fallback_rf_pct/100.0)
rf_current = float(rf_daily.iloc[-1])

pending_replay = st.session_state.get("replay_reference_folder")
if pending_replay:
    try:
        replay_record = json.loads((Path(pending_replay) / "run_record.json").read_text(encoding="utf-8"))
        replay_cfg = replay_record.get("config", {})
        replay_data_hash = replay_cfg.get("dataset_sha256", replay_cfg.get("data_sha256"))
        if replay_data_hash and replay_data_hash != data_hash:
            st.warning("你載入的舊紀錄使用不同版本的 ETF 資料。系統已帶回設定，但這次結果不能視為完全相同資料下的重現。")
        expected_app = replay_cfg.get("app_sha256")
        expected_core = replay_cfg.get("robo_core_sha256")
        current_app = core.sha256_file(BASE_DIR / "app.py")
        current_core = core.sha256_file(BASE_DIR / "robo_core.py")
        if (expected_app and expected_app != current_app) or (expected_core and expected_core != current_core):
            st.info("這份舊紀錄來自不同版本的程式。系統會套用原設定重跑，但程式更新可能讓結果有所不同。")
    except Exception:
        st.warning("找不到完整的舊紀錄資訊，這次只會套用可讀取的設定。")

current_market_weights = np.repeat(1.0/len(assets), len(assets))
current_prior_label = "等權重代理（1/N）"

periods = core.TRADING_DAYS
mu = returns.mean().to_numpy()*periods
cov = returns.cov().to_numpy()*periods + np.eye(len(assets))*1e-8

# ----------------------------- Current AI / MPT / BL estimate -----------------------------
# Keep the latest prediction in the current browser session so normal tab/widget reruns
# do not flash the waiting animation repeatedly. Changed model settings trigger a new run.
prediction_cache_key = f"{data_hash}:{int(training_window)}:{int(horizon)}:{int(random_seed)}"
session_prediction = st.session_state.get("latest_prediction_bundle")
if st.session_state.get("latest_prediction_key") == prediction_cache_key and session_prediction is not None:
    latest_pred, ai_q, ai_omega = session_prediction
    ai_available = True
else:
    prediction_loader = st.empty()
    show_shiba_loading(
        prediction_loader,
        "柴柴正在幫你整理投資資料…",
        "正在讀取 ETF 歷史表現、整理近期走勢，並估計不同標的的可能變化。"
    )
    try:
        latest_pred, ai_q, ai_omega = latest_ai_prediction(returns, int(training_window), int(horizon), int(random_seed))
        ai_available = True
        st.session_state["latest_prediction_bundle"] = (latest_pred, ai_q, ai_omega)
        st.session_state["latest_prediction_key"] = prediction_cache_key
    except Exception as exc:
        latest_pred, ai_q, ai_omega = pd.DataFrame(), mu.copy(), np.diag(np.maximum(np.diag(tau*cov),1e-4))
        ai_available = False
        ai_error = str(exc)
    finally:
        prediction_loader.empty()

w_mvp = core.optimize_weights(mu,cov,rf_current,"mvp",gamma,max_weight,equity_mask,equity_bounds)
w_mpt = core.optimize_weights(mu,cov,rf_current,"utility",gamma,max_weight,equity_mask,equity_bounds)
current_regime, current_market_vol, vol_q33, vol_q67, current_omega_scale = core.volatility_regime(returns, len(returns)-1, int(training_window))
ai_omega_current = ai_omega * current_omega_scale
bl_mu, bl_cov, pi, delta = core.black_litterman(mu,cov,current_market_weights,rf_current,tau,ai_q,ai_omega_current)
w_ai_bl = core.optimize_weights(bl_mu,bl_cov,rf_current,"utility",gamma,max_weight,equity_mask,equity_bounds)
st_mpt = core.portfolio_stats(w_mpt,mu,cov,rf_current)
st_bl = core.portfolio_stats(w_ai_bl,bl_mu,bl_cov,rf_current)

# Main tabs
tabs = st.tabs(["🌱 你的投資整理", "📚 投資資料", "🔎 模型怎麼看", "🧩 怎麼分配", "📈 過去表現", "🧾 結果與設定"])

with tabs[0]:
    st.subheader("你的投資整理")
    st.markdown(
        f'<div class="assistant-note"><strong>柴柴：</strong>問卷填好了！看起來你比較接近「{profile["type"]}」。我先幫你整理一個可以參考的方向，慢慢看就好，不用急著做決定 🐾</div>',
        unsafe_allow_html=True
    )
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("你的投資風格", profile["type"])
    c2.metric("預計投資多久", st.session_state["profile_answers"].get("horizon", "尚未設定"))
    c3.metric("這次參考的標的", f"{len(assets)} 檔 ETF")
    c4.metric("參考歷史", f"{len(returns):,} 個交易日")
    st.markdown(f"**給你的提醒：** {profile['advice']}")
    st.caption("這份整理不是要你照單全收，而是幫你先看懂不同配置可能帶來的好處與風險。")
    st.caption(f"參考資料期間：{returns.index.min().date()} ～ {returns.index.max().date()}｜固定資料來源：{data_source}。所有使用者共用此專案資料版本。")
    if not ai_available:
        st.error("這次模型沒有順利完成計算，請檢查內建資料或進階設定。")
        st.caption(f"技術訊息：{ai_error}")
    else:
        regime_words = {"低波動":"最近市場起伏較小", "中波動":"最近市場起伏普通", "高波動":"最近市場起伏比較大"}
        st.info(f"{regime_words.get(current_regime, '系統已檢查近期市場狀況')}。市場起伏比較大時，系統會讓配置保守一點，不會只因為模型看好就大幅加碼。")
    st.write("**目前試算的配置方向**")
    alloc = pd.DataFrame({"ETF 代號":assets,"名稱":[asset_names.get(a,a) for a in assets],
                          "類型":["股票型" if a in EQUITY_TICKERS else "債券型" for a in assets],
                          "參考比例":w_ai_bl,"大約分配金額（元）":w_ai_bl*float(initial_capital)})
    st.write(f"**假設這次拿 NT${initial_capital:,.0f} 來安排**")
    st.dataframe(alloc.style.format({"參考比例":"{:.1%}","大約分配金額（元）":"NT${:,.0f}"}),use_container_width=True,hide_index=True)
    g1,g2=st.columns(2)
    g1.metric("股票型 ETF 合計",f"{float(w_ai_bl[equity_mask].sum()):.0%}")
    g2.metric("債券型 ETF 合計",f"{float(w_ai_bl[~equity_mask].sum()):.0%}")
    st.caption("比例是模型依照歷史資料估算的參考值，不是保證獲利的配方。投資前也要先確認這筆錢短期內不會影響生活開銷。")
    st.caption(f"依照你的問卷，股票型 ETF 的合計比例會控制在 {equity_lower:.0%}～{equity_upper:.0%}；其餘配置於債券型 ETF。單一 ETF 預設不超過 {max_weight:.0%}。這是課程研究中的風險限制，不代表一定適合所有人的真實需求。")
    with st.expander("想知道系統背後做了什麼？（課程研究說明）"):
        st.markdown("""
        - 先用問卷了解你的資金需求、投資期限與面對虧損時的反應。
        - 再從五檔 ETF 的歷史價格與報酬，整理出漲跌趨勢及波動程度。
        - 模型估計未來一段期間的可能報酬，但預測會有誤差。
        - 最後比較傳統投資組合與加入模型觀點後的配置，再用歷史資料測試。
        """)

with tabs[1]:
    st.subheader("我們參考了哪些投資資料？")
    q1,q2,q3,q4 = st.columns(4)
    q1.metric("共同可比較交易日",f"{len(returns):,}")
    q2.metric("起始日期",str(returns.index.min().date()))
    q3.metric("最後日期",str(returns.index.max().date()))
    q4.metric("短期利率參考值",f"{rf_current:.2%}")
    st.info("系統固定使用五檔 ETF 的 TEJ 歷史資料，以及央行的短期利率資料。績效依 TEJ 報酬率欄位計算；收盤價用來估算交易價格。")
    st.caption("目前資產池包含台灣股票、美國大型股、台灣高股息低波動策略、美國中期公債及投資等級公司債。五檔共同樣本從 2018/10/22 開始。")
    st.write("**每檔 ETF 有多少歷史資料？**")
    coverage = raw.groupby("ETF代碼").agg(資料筆數=("交易日期","count"),資料起日=("交易日期","min"),資料迄日=("交易日期","max")).reset_index()
    coverage["ETF名稱"] = coverage["ETF代碼"].map(asset_names)
    st.dataframe(coverage[["ETF代碼","ETF名稱","資料筆數","資料起日","資料迄日"]],use_container_width=True,hide_index=True)
    st.write("**最近幾天的漲跌情況**")
    st.dataframe(returns.tail(12).style.format("{:.4%}"),use_container_width=True)
    st.write("**系統會留意的市場變化**")
    feature_store_display = core.feature_and_target_data(returns, int(horizon))
    last_features = []
    for ticker in assets:
        row = feature_store_display[ticker]["X"].iloc[-1].to_dict()
        row["ETF"] = ticker
        last_features.append(row)
    feat_df = pd.DataFrame(last_features).set_index("ETF")
    st.dataframe(feat_df.style.format("{:.4f}"),use_container_width=True)
    st.caption("簡單來說，系統會觀察最近漲跌趨勢、價格起伏大小、下跌時的幅度，以及不同 ETF 之間是不是常常一起漲跌。")
    # Check raw close-to-close simple returns against TEJ returns, mainly to flag corporate-action or data-definition differences.
    simple_ret = prices.pct_change(fill_method=None)
    diff = (simple_ret-returns).abs()*100
    diffs = diff.stack().rename("差異(百分點)").reset_index()
    diffs.columns = ["交易日期","ETF","差異(百分點)"]
    flagged = diffs[diffs["差異(百分點)"]>0.10].sort_values("差異(百分點)",ascending=False).head(20)
    with st.expander(f"資料小檢查：收盤價與報酬率差異（查看前 20 筆；共 {int((diff>0.10).sum().sum())} 筆）"):
        st.dataframe(flagged,use_container_width=True,hide_index=True)
    st.caption("價格和報酬率有時會因配息、除權息或資料定義而不同。系統保留 TEJ 原始報酬率，沒有自行改寫；正式研究時仍要向 TEJ 確認資料定義。")

with tabs[2]:
    st.subheader("模型怎麼看這幾檔 ETF？")
    st.caption(f"系統會參考過去的漲跌和市場變化，估計未來約 {horizon} 個交易日的可能表現。這是根據歷史資料做出的推估，不是知道未來會怎麼走。")
    if ai_available:
        d1,d2,d3 = st.columns(3)
        d1.metric("資料更新到",str(returns.index[-1].date()))
        d2.metric("這次估計期間",f"約 {horizon} 個交易日")
        d3.metric("模型參考歷史",f"{training_window} 個交易日")
        pred_view = latest_pred.copy()
        pred_view["ETF名稱"] = pred_view["ETF"].map(asset_names)
        prior_var = np.diag(tau*cov)
        pred_view["BL相對信心代理"] = prior_var/(prior_var+np.diag(ai_omega_current))
        pred_view["市場波動狀態"] = current_regime
        friendly_pred = pred_view[["ETF","ETF名稱","校準後持有期報酬","AI年化預期報酬","BL相對信心代理"]].rename(columns={
            "ETF":"代號", "校準後持有期報酬":"模型估計這段期間可能漲跌", "AI年化預期報酬":"換算成年化參考值", "BL相對信心代理":"模型參考程度"
        })
        st.dataframe(friendly_pred.style.format({"模型估計這段期間可能漲跌":"{:+.2%}","換算成年化參考值":"{:+.2%}","模型參考程度":"{:.0%}"}),use_container_width=True,hide_index=True)
        fig,ax=plt.subplots(figsize=(9,4))
        ax.bar(pred_view["ETF"],pred_view["AI年化預期報酬"]*100)
        ax.axhline(0,color="black",linewidth=.8)
        ax.set_ylabel("模型估計的年化漲跌幅（%）")
        ax.set_title("模型對各 ETF 的估計")
        ax.grid(axis="y",alpha=.25)
        st.pyplot(fig,use_container_width=True)
        plt.close(fig)
        st.download_button("下載模型估計明細 CSV",pred_view.to_csv(index=False).encode("utf-8-sig"),"latest_ai_views.csv","text/csv")
        st.warning("這只是模型根據過去資料做的估計，實際結果可能差很多，也可能出現虧損。不要只因為某檔顯示正報酬就決定買進。")
    else:
        st.error(f"模型訓練未成功：{ai_error}")
    st.info(f"最近市場狀況：{ {'低波動':'起伏較小','中波動':'起伏普通','高波動':'起伏比較大'}.get(current_regime, current_regime) }。如果市場最近比較不穩，系統就會降低模型預測對配置的影響。")
    with st.expander("想知道這個模型怎麼學習？（進階說明）"):
        st.markdown("""
        1. 系統把 ETF 過去的漲跌、動能、波動和回撤整理成模型可以讀取的資料。
        2. 使用 Random Forest 與 Gradient Boosting 兩種方法，分別估計未來一段時間的報酬，再綜合兩者結果。
        3. 訓練與測試按照日期先後進行，不會把未來資料拿來預測過去。
        4. 會先檢查過去預測和實際結果差多少，再決定模型的估計在投資配置中應該占多少影響力。
        """)
        st.caption("這屬於監督式學習中的迴歸問題：用過去資料作為輸入，估計未來一段期間的報酬。")
    st.info("目前這個版本主要是觀察 ETF 過去的價格和漲跌，還沒有分析 ETF 成分公司的營收、獲利或財報。也就是說，它可以比較市場走勢，但還不是完整的公司基本面分析工具。")

with tabs[3]:
    st.subheader("怎麼分配，可能比較符合你的需求？")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("傳統配置的估計年報酬",f"{st_mpt['年化預期報酬']:.1%}")
    c2.metric("傳統配置可能的年起伏",f"{st_mpt['年化預期波動']:.1%}")
    c3.metric("模型輔助配置的估計年報酬",f"{st_bl['年化預期報酬']:.1%}")
    c4.metric("風險與報酬的平衡指標",f"{st_bl['預期Sharpe']:.2f}")
    alloc = pd.DataFrame({"ETF 代號":assets,"ETF 名稱":[asset_names.get(a,a) for a in assets],
                          "類型":["股票型" if a in EQUITY_TICKERS else "債券型" for a in assets],
                          "一般分散配置":current_market_weights,
                          "降低波動配置":w_mvp,"依問卷調整":w_mpt,"模型輔助參考":w_ai_bl,
                          "依問卷配置金額（元）":w_mpt*float(initial_capital),"模型參考金額（元）":w_ai_bl*float(initial_capital)})
    st.write(f"**目前分配比例的參考基準：{current_prior_label}**")
    st.info(f"你的問卷結果是「{profile['type']}」。系統會先將股票型 ETF 合計比例限制在 {equity_lower:.0%}～{equity_upper:.0%}，再於股票與債券類別內進行最佳化。")
    st.dataframe(alloc.style.format({"一般分散配置":"{:.1%}","降低波動配置":"{:.1%}","依問卷調整":"{:.1%}","模型輔助參考":"{:.1%}",
                                     "依問卷配置金額（元）":"NT${:,.0f}","模型參考金額（元）":"NT${:,.0f}"}),use_container_width=True,hide_index=True)
    st.caption("比例是每檔 ETF 大約占多少；金額則依左側輸入的試算資金換算。實際買進前仍要考慮整股／零股、交易成本與資金需求。")
    col1,col2=st.columns(2)
    with col1:
        fig,ax=plt.subplots(figsize=(8,4))
        x=np.arange(len(assets)); width=.24
        ax.bar(x-width,w_mvp*100,width,label="降低波動")
        ax.bar(x,w_mpt*100,width,label="依問卷調整")
        ax.bar(x+width,w_ai_bl*100,width,label="模型輔助")
        ax.set_xticks(x,assets,rotation=20); ax.set_ylabel("資金比例（%）"); ax.legend(); ax.grid(axis="y",alpha=.25)
        fig.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
    with col2:
        ef_vol,ef_ret=core.efficient_frontier(mu,cov,max_weight,equity_mask=equity_mask,equity_bounds=equity_bounds)
        fig,ax=plt.subplots(figsize=(8,4))
        ax.plot(ef_vol*100,ef_ret*100,"--",label="不同風險下的配置組合")
        ax.scatter(st_mpt["年化預期波動"]*100,st_mpt["年化預期報酬"]*100,marker="*",s=150,label="依問卷調整")
        ax.scatter(st_bl["年化預期波動"]*100,st_bl["年化預期報酬"]*100,marker="D",s=70,label="模型輔助")
        ax.set_xlabel("可能的年起伏（%）"); ax.set_ylabel("估計年報酬（%）"); ax.legend(); ax.grid(alpha=.25)
        fig.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
    bl_details=pd.DataFrame({"ETF":assets,"歷史平均年化報酬":mu,"市場均衡報酬 Π":pi,"AI View Q":ai_q,
                             "BL 後驗報酬":bl_mu,"AI View Omega(調整後)":np.diag(ai_omega_current)})
    with st.expander("想看更詳細的計算內容？（進階說明）"):
        st.write("系統先參考市場過去的平均表現，再加入模型對未來的估計。如果模型對自己的預測沒有把握，就不會讓這個預測大幅改變原本的配置。")
        st.dataframe(bl_details.style.format({c:"{:.2%}" for c in ["歷史平均年化報酬","市場均衡報酬 Π","AI View Q","BL 後驗報酬"]}|{"AI View Omega(調整後)":"{:.4f}"}),use_container_width=True,hide_index=True)
        st.caption(f"Black–Litterman δ = {delta:.3f}｜τ = {tau:.2f}｜個人風險係數 γ = {gamma:.2f}｜單一 ETF 上限 = {max_weight:.0%}｜市場波動狀態 = {current_regime}。")
    st.caption("目前沒有齊備的五檔 ETF 同日 AUM 快照，因此 BL 目前配置與歷史回測皆使用透明的 1/N 等權重代理，不混用不完整的規模資料。")

with tabs[4]:
    st.subheader("如果過去照這些方式投資，結果會怎麼樣？")
    st.markdown("這裡會把不同投資方式放到同一段歷史期間比較。系統會依照設定定期調整比例，並把估計交易成本算進去。這是歷史模擬，不代表未來照做也會得到一樣的結果。")
    current_config={
        "dataset_sha256":data_hash,"risk_free_data_sha256":rf_data_hash,"risk_free_source":rf_source_label,
        "fallback_risk_free_rate_annual":float(fallback_rf_pct/100.0),
        "assets":assets,"asset_classes":{a:("equity" if a in EQUITY_TICKERS else "bond") for a in assets},
        "questionnaire_equity_bounds":list(equity_bounds),"equity_mask":equity_mask.astype(int).tolist(),
        "sample_start":str(returns.index.min().date()),"sample_end":str(returns.index.max().date()),
        "investor_profile":profile,"investor_questionnaire_answers":st.session_state.get("profile_answers", {}),
        "return_field":"TEJ報酬率(小數)","training_window_trading_days":int(training_window),"forecast_horizon_trading_days":int(horizon),
        "rebalance_frequency":rebalance,"transaction_cost_one_way_bps":float(transaction_cost_bps),"max_asset_weight":float(max_weight),
        "risk_aversion_gamma":float(gamma),"black_litterman_tau":float(tau),"initial_capital_twd":float(initial_capital),
        "market_prior":"1/N; no complete AUM snapshot for all active ETFs",
        "random_state":int(random_seed),"model":"RandomForestRegressor + HistGradientBoostingRegressor",
        "seed_note":"fixed random_state; chronological validation; no shuffled split",
        "python_version":platform.python_version(),"pandas_version":pd.__version__,"numpy_version":np.__version__,
        "sklearn_version":sklearn.__version__,"robo_core_sha256":core.sha256_file(BASE_DIR / "robo_core.py"),
        "app_sha256":core.sha256_file(BASE_DIR / "app.py"),
        "volatility_regime_rule":"trailing 60d equal-weight basket volatility; historical 33/67 percentile; low Omega x0.75, neutral x1.0, high x2.0",
        "trading_price_note":"TEJ 收盤價僅作交易價格參考，調整權息狀態尚待 TEJ 確認",
        "python_sklearn_version":sklearn.__version__,
    }
    config_id=core.config_hash(current_config,data_hash)
    st.caption(f"這次模擬的設定編號：{config_id}｜市場權重使用 1/N 等權代理，避免使用不完整的 AUM 資料。")
    run_from_saved_record = bool(st.session_state.pop("auto_run_backtest", False))
    start_clicked = st.button("▶ 開始模擬過去的投資結果",type="primary",use_container_width=True)
    if start_clicked or run_from_saved_record:
        backtest_loader = st.empty()
        try:
            show_shiba_loading(
                backtest_loader,
                "柴柴正在幫你回頭檢查每一步…",
                "正在依照日期逐段訓練模型、調整投資比例、模擬買賣與交易成本。過程可能需要一點時間。"
            )
            started=time.time()
            result=execute_backtest(returns,prices,rf_daily,int(training_window),int(horizon),rebalance,
                                    float(transaction_cost_bps),float(max_weight),float(gamma),float(tau),int(random_seed),float(initial_capital),
                                    tuple(equity_mask.astype(bool).tolist()),tuple(equity_bounds))
            elapsed=time.time()-started
            st.session_state["bt_result"]=result
            st.session_state["bt_config_id"]=config_id
            st.session_state["bt_config"]=current_config
            st.session_state["bt_elapsed"]=elapsed
            st.success(f"模擬完成！柴柴花了 {elapsed:.1f} 秒幫你整理好囉。")
        except Exception as exc:
            st.exception(exc)
        finally:
            backtest_loader.empty()
    bt=st.session_state.get("bt_result")
    if bt is not None:
        if st.session_state.get("bt_config_id") != config_id:
            st.warning("你剛剛調整了設定，下面仍是上一輪的結果。請重新執行模擬，才會更新成目前條件。")
        else:
            st.success(f"這份結果符合目前設定。模擬從 {bt['first_oos_date'].date()} 開始。")
        replay_folder = st.session_state.get("replay_reference_folder")
        if replay_folder:
            try:
                old_record = json.loads((Path(replay_folder) / "run_record.json").read_text(encoding="utf-8"))
                old_perf_path = Path(replay_folder) / "績效比較.csv"
                old_perf = pd.read_csv(old_perf_path, index_col=0) if old_perf_path.exists() else pd.DataFrame()
                replay_id_matches = old_record.get("run_id") == config_id
                if replay_id_matches and not old_perf.empty:
                    new_perf = bt["performance"]
                    common_rows = [x for x in old_perf.index if x in new_perf.index]
                    common_cols = [x for x in old_perf.columns if x in new_perf.columns]
                    old_values = old_perf.loc[common_rows, common_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
                    new_values = new_perf.loc[common_rows, common_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
                    same = old_values.shape == new_values.shape and np.allclose(old_values, new_values, rtol=1e-9, atol=1e-10, equal_nan=True)
                    if same:
                        st.success("重跑核對完成：主要績效數字與之前保存的結果一致。")
                    else:
                        st.warning("設定編號相同，但績效數字與舊紀錄不同。建議檢查套件版本或電腦環境。")
                elif not replay_id_matches:
                    st.info("本次程式或資料版本與舊紀錄不同，因此只還原設定，不進行完全一致的數字核對。")
            except Exception:
                st.info("已使用舊紀錄的設定重跑；目前無法讀取原績效作逐項核對。")
        public_replay_ref = st.session_state.pop("public_replay_reference", None) if PRIVATE_DEMO else None
        if public_replay_ref:
            replay_config = public_replay_ref.get("config", {}) if isinstance(public_replay_ref, dict) else {}
            old_run_id = public_replay_ref.get("run_id") if isinstance(public_replay_ref, dict) else None
            if old_run_id == config_id and isinstance(public_replay_ref.get("performance"), dict):
                try:
                    old_perf = pd.DataFrame.from_dict(public_replay_ref["performance"], orient="index")
                    new_perf = bt["performance"]
                    rows = [x for x in old_perf.index if x in new_perf.index]
                    cols = [x for x in old_perf.columns if x in new_perf.columns]
                    old_values = old_perf.loc[rows, cols].apply(pd.to_numeric, errors="coerce").to_numpy()
                    new_values = new_perf.loc[rows, cols].apply(pd.to_numeric, errors="coerce").to_numpy()
                    same = old_values.shape == new_values.shape and np.allclose(old_values, new_values, rtol=1e-9, atol=1e-10, equal_nan=True)
                    if same:
                        st.success("重跑核對完成：主要績效數字與你上次下載的設定備份一致。")
                    else:
                        st.warning("設定編號相同，但績效數字與備份不同。請檢查網站程式版本及套件環境。")
                except Exception:
                    st.info("已還原設定並完成重跑，但備份中的績效格式無法自動逐項比對。")
            else:
                old_data_hash = replay_config.get("dataset_sha256", replay_config.get("data_sha256")) if isinstance(replay_config, dict) else None
                if old_data_hash and old_data_hash != data_hash:
                    st.info("已還原上次的問卷與設定；不過固定資料版本不同，因此這次只還原條件，不宣稱完全一致。")
                else:
                    st.info("已還原上次設定並重新模擬。若程式版本或套件環境不同，結果可能略有差異。")
        perf=bt["performance"].copy()
        strategy_names = {"1/N 等權":"平均分配", "MPT":"依歷史風險調整", "BL-動能觀點":"加入市場趨勢判斷", "AI＋BL":"模型輔助配置"}
        perf_display = perf.rename(index=strategy_names, columns={
            "累積報酬率":"這段期間資產增加／減少", "年化報酬率":"平均每年變化", "年化波動率":"每年起伏程度",
            "Sharpe Ratio":"風險調整後表現", "最大回撤":"曾經最深下跌", "平均單邊換手率":"平均調整幅度",
            "累計交易成本率":"估計交易成本", "交易日數":"模擬交易日數",
            "累積報酬率_未扣成本":"未扣成本的資產變化", "年化報酬率_未扣成本":"未扣成本的年化變化",
            "Sharpe_未扣成本":"未扣成本的風險調整表現", "成本拖累_累積報酬差":"成本造成的差異"
        })
        pct_cols=["這段期間資產增加／減少","平均每年變化","每年起伏程度","曾經最深下跌","平均調整幅度","估計交易成本",
                  "未扣成本的資產變化","未扣成本的年化變化","成本造成的差異"]
        st.write("**四種方式放在同一段歷史期間比較**")
        st.dataframe(perf_display.style.format({c:"{:.1%}" for c in pct_cols if c in perf_display.columns}|{"風險調整後表現":"{:.2f}","未扣成本的風險調整表現":"{:.2f}","模擬交易日數":"{:.0f}"}),use_container_width=True)
        st.caption("例如『這段期間資產增加 20%』，代表模擬期間結束時，資產比一開始多了約 20%；這不是每年都會增加 20%。")
        if not bt.get("signal_eval",pd.DataFrame()).empty:
            signal_eval=bt["signal_eval"]
            with st.expander("模型每次判斷的紀錄（進階）"):
                sm1,sm2=st.columns(2)
                sm1.metric("模型排序與實際表現的接近程度",f"{signal_eval['Rank IC'].mean():.3f}" if signal_eval['Rank IC'].notna().any() else "N/A")
                sm2.metric("模型偏好標的與其他標的的平均差距",f"{signal_eval['Top1-Bottom1報酬差'].mean():.2%}" if signal_eval['Top1-Bottom1報酬差'].notna().any() else "N/A")
                st.dataframe(signal_eval,use_container_width=True,hide_index=True)
        if not bt.get("bootstrap",pd.DataFrame()).empty:
            with st.expander("這些績效差異可靠嗎？（進階統計檢查）"):
                st.dataframe(bt["bootstrap"].style.format({c:"{:.3f}" for c in ["Sharpe差","CI下限","CI上限","p值"]}),use_container_width=True)
                st.caption("這項檢查是想確認策略差異是否可能只是剛好遇到某段好行情。結果仍僅供課程研究參考。")
        fig=fig_cumulative(bt); st.pyplot(fig,use_container_width=True); plt.close(fig)
        k1,k2,k3=st.columns(3)
        k1.metric("這次模擬從哪天開始",str(bt["first_oos_date"].date()))
        k2.metric("買賣紀錄筆數",f"{len(bt['trades']):,}")
        k3.metric("每次模型估計紀錄",f"{len(bt['predictions']):,}")
        if not bt["trades"].empty:
            st.write("**最近幾筆買進、賣出紀錄**")
            st.dataframe(bt["trades"].tail(30),use_container_width=True,hide_index=True)
            st.download_button("下載完整買賣明細 CSV",bt["trades"].to_csv(index=False).encode("utf-8-sig"),"walk_forward_trading_records.csv","text/csv")
        if not bt["predictions"].empty:
            with st.expander("查看每次調整前的模型估計（進階）"):
                st.dataframe(bt["predictions"],use_container_width=True,hide_index=True)
            st.download_button("下載各次模型估計紀錄 CSV",bt["predictions"].to_csv(index=False).encode("utf-8-sig"),"walk_forward_ai_predictions.csv","text/csv")
        cfg_payload={"run_id":st.session_state.get("bt_config_id"),"config":st.session_state.get("bt_config"),
                     "performance":perf.to_dict(orient="index"),"first_oos_date":str(bt["first_oos_date"].date()),
                     "signal_eval":bt.get("signal_eval",pd.DataFrame()).to_dict(orient="records"),
                     "bootstrap":bt.get("bootstrap",pd.DataFrame()).to_dict(orient="index"),
                     "notes":["以 TEJ 日報酬率欄位計算投資績效。","目前配置與回測使用 1/N BL 市場先驗，因新資產池缺少完整且同日的五檔 AUM。",
                              "交易價格使用 TEJ 收盤價作參考；股數為估計值，非券商實際成交回報。",
                              "交易成本使用固定單邊 bps 假設，未額外模擬稅費、買賣價差、滑價與 ETF 申贖費用。"]}
        st.session_state["last_reproducibility_payload"] = cfg_payload
        st.download_button("下載回測設定與結果 JSON",json.dumps(cfg_payload,ensure_ascii=False,indent=2,default=str).encode("utf-8-sig"),"backtest_reproducibility.json","application/json")
        st.warning("提醒：這些買賣價格和數量是用歷史收盤價估算出來的模擬資料，不是真正下單成交。交易成本目前採固定比例估算，還沒有逐筆模擬所有稅費與滑價。")
    else:
        st.info("還沒有開始模擬。按下上方按鈕後，系統會用歷史資料一段一段往前測試，並整理出績效和每次買賣明細。")

with tabs[5]:
    if PRIVATE_DEMO:
        st.subheader("把這次結果帶走，下次也能重新跑")
        st.write("私人展示版不會把每位使用者的問卷或回測紀錄存進共用伺服器。完成模擬後，可以把備份下載到自己的電腦；下次回來再匯入設定 JSON，就能用網站目前的固定資料重新計算。")
        bt = st.session_state.get("bt_result")
        current_result_matches = bt is not None and st.session_state.get("bt_config_id") == config_id
        if current_result_matches:
            st.success(f"這次結果已準備好，設定編號：{config_id[:8]}")
            st.caption(f"投資風格：{profile['type']}｜試算金額：NT${initial_capital:,.0f}｜再平衡：每{'季' if rebalance == '季' else '月'}")
            repro_payload = st.session_state.get("last_reproducibility_payload", {
                "run_id": config_id, "config": current_config,
                "performance": bt["performance"].to_dict(orient="index")
            })
            backup_bytes = make_public_run_backup_zip(config_id, current_config, bt, repro_payload,
                                                       st.session_state.get("bt_elapsed", 0.0))
            st.download_button("⬇️ 下載本次完整備份（設定＋績效＋交易紀錄）", data=backup_bytes,
                               file_name=f"RoboAdvisor_Run_Backup_{config_id[:8]}.zip",
                               mime="application/zip", type="primary", use_container_width=True)
            st.download_button("下載可重跑的設定 JSON",
                               data=json.dumps(repro_payload, ensure_ascii=False, indent=2, default=str).encode("utf-8-sig"),
                               file_name="backtest_reproducibility.json", mime="application/json",
                               use_container_width=True)
            st.caption("備份只會下載到你的裝置，不會留在所有訪客共用的伺服器資料夾。請自行保存 ZIP 或 JSON。")
        else:
            st.info("先到「過去表現」完成一次模擬，這裡就會出現下載備份的按鈕。")

        st.divider()
        st.markdown("### 以前有下載過設定嗎？")
        st.caption("選擇之前下載的 backtest_reproducibility.json，柴柴會先檢查內容，再還原問卷與模擬條件。網站仍固定使用內建 TEJ 資料，不接受價格 CSV 上傳。")
        st.file_uploader("匯入之前的設定備份（僅接受 JSON）", type=["json"], key="public_settings_restore_upload",
                         help="只會讀取問卷答案及模型設定，不會執行檔案中的程式，也不會把它存到伺服器。")
        if st.session_state.get("restore_message"):
            st.success(st.session_state.pop("restore_message"))
        with st.expander("想知道私人展示版如何保護你的資料？"):
            st.markdown("""
            - 不需要建立帳號，也不會要求姓名、電話、身分證字號、銀行帳號或券商帳號。
            - 問卷答案只在目前瀏覽 session 中運作，不寫入共用的 `saved_runs` 資料夾。
            - 關閉或重新整理頁面後，當次 session 狀態可能重置；需要保存時請下載備份。
            - 固定 ETF 資料與模型快取供網站運算使用，但不會提供原始價格 CSV 上傳入口。
            - 請勿在問卷或任何文字欄位輸入可識別身分的敏感資訊。
            """)
        with st.expander("想了解這份備份會保存什麼？（進階說明）"):
            st.json({
                "設定編號": config_id,
                "資料期間": f"{returns.index.min().date()} ～ {returns.index.max().date()}",
                "投資風格": profile["type"],
                "固定 ETF": assets,
                "模型": "RandomForestRegressor + HistGradientBoostingRegressor",
                "資料 SHA-256": data_hash,
                "程式版本": "Robo-Advisor Private Teacher Demo",
                "說明": "完整設定與輸出包含於下載的 JSON / ZIP，不在公開伺服器保存個人紀錄。"
            })
    else:
        st.subheader("把這次結果存起來，下次可以直接重做")
        st.write("不用自己抄設定，也不用記得模型參數。完成一次模擬後，按一下保存；下次開啟系統，就能從左側選回這份紀錄。")

        bt = st.session_state.get("bt_result")
        current_result_matches = bt is not None and st.session_state.get("bt_config_id") == config_id
        if current_result_matches:
            st.success(f"目前有一份可保存的結果，設定編號：{config_id[:8]}")
            st.caption(f"投資風格：{profile['type']}｜試算金額：NT${initial_capital:,.0f}｜再平衡：每{'季' if rebalance == '季' else '月'}")
            if st.button("📌 保存這次結果（下次可一鍵重跑）", type="primary", use_container_width=True):
                try:
                    saved_folder = save_run_snapshot(config_id, st.session_state.get("bt_config", current_config),
                                                     bt, st.session_state.get("bt_elapsed", 0.0))
                    st.session_state["last_saved_run_path"] = str(saved_folder)
                    st.session_state["last_saved_run_id"] = config_id
                    st.rerun()
                except FileExistsError:
                    st.error("這份紀錄的資料夾已存在，請再按一次保存，系統會以新的時間建立紀錄。")
                except Exception as exc:
                    st.error(f"保存時遇到問題：{exc}")

            last_saved_path = st.session_state.get("last_saved_run_path")
            if last_saved_path and Path(last_saved_path).exists():
                zip_name = f"RoboAdvisor_Run_Backup_{st.session_state.get('last_saved_run_id', config_id)[:8]}.zip"
                st.download_button("⬇️ 下載完整備份（設定＋績效＋交易紀錄）",
                                   data=make_run_backup_zip(last_saved_path), file_name=zip_name,
                                   mime="application/zip", use_container_width=True)
                st.caption("完整備份可以留在自己的電腦，也可以交給組員或老師查看。裡面有這次的設定、績效、買賣明細和模型估計紀錄。")
        else:
            st.info("先到「過去表現」完成一次模擬，這裡就會出現保存按鈕。")

        st.divider()
        st.markdown("### 之前保存的紀錄")
        saved_records = list_saved_runs()
        if saved_records:
            st.caption("紀錄會保存在這個專案資料夾的 saved_runs 裡。只要不要刪掉這個資料夾，下次開啟仍然找得到。")
            show_records = []
            for rec in saved_records:
                show_records.append({
                    "保存時間": str(rec.get("saved_at", ""))[:19].replace("T", " "),
                    "投資風格": rec.get("investor_type", "未分類"),
                    "試算金額": f"NT${float(rec.get('initial_capital_twd', 0) or 0):,.0f}",
                    "設定編號": str(rec.get("run_id", ""))[:8],
                })
            st.dataframe(pd.DataFrame(show_records), use_container_width=True, hide_index=True)
            st.info("想重跑其中一筆：到左側「你的設定」→「之前保存的結果」，選擇紀錄後按「套用並重新跑一次」。系統會自動帶回當時的問卷答案和設定。")
            backup_idx = st.selectbox("要下載哪一份舊紀錄？", range(len(saved_records)),
                                      format_func=lambda i: saved_run_label(saved_records[i]), key="saved_backup_selector")
            selected_backup_folder = saved_records[int(backup_idx)]["folder"]
            selected_backup_id = str(saved_records[int(backup_idx)].get("run_id", "backup"))[:8]
            st.download_button("下載選取紀錄的完整備份", data=make_run_backup_zip(selected_backup_folder),
                               file_name=f"RoboAdvisor_Run_Backup_{selected_backup_id}.zip",
                               mime="application/zip", use_container_width=True)
        else:
            st.info("目前還沒有保存過的紀錄。完成回測後，按上方的保存按鈕就會建立第一筆。")

        with st.expander("想了解這份紀錄會保存什麼？（進階說明）"):
            reproducibility = {
                "data_source":data_source,"data_sha256":data_hash,"return_field":"TEJ報酬率(小數)",
                "investor_profile":profile,"investor_questionnaire_answers":st.session_state.get("profile_answers", {}),
                "assets":assets,"asset_classes":{a:("equity" if a in EQUITY_TICKERS else "bond") for a in assets},
                "questionnaire_equity_bounds":list(equity_bounds),"equity_mask":equity_mask.astype(int).tolist(),
                "sample_start":str(returns.index.min().date()),"sample_end":str(returns.index.max().date()),
                "training_window":int(training_window),"horizon":int(horizon),"rebalance":rebalance,
                "transaction_cost_bps":float(transaction_cost_bps),"initial_capital_twd":float(initial_capital),
                "max_weight":float(max_weight),"risk_aversion_gamma":float(gamma),"tau":float(tau),
                "random_state":int(random_seed),"model":"RandomForestRegressor + HistGradientBoostingRegressor",
                "sklearn_version":sklearn.__version__,"risk_free_data_sha256":rf_data_hash,
                "python_version":platform.python_version(),"pandas_version":pd.__version__,"numpy_version":np.__version__,
                "robo_core_sha256":core.sha256_file(BASE_DIR / "robo_core.py"),
                "app_sha256":core.sha256_file(BASE_DIR / "app.py"),
            }
            st.json(reproducibility)

        st.caption("小提醒：同一份備份在相同版本的程式、資料與套件環境下，才能做最嚴格的一致性核對。如果之後更新了資料或程式，系統會提醒你版本不同。")
st.divider()
if PRIVATE_DEMO:
    st.caption("老師專用私人展示版｜這是課程研究與投資教育模擬工具，不會連接券商或替你下單，也不保證獲利。問卷答案只在當次瀏覽 session 使用；請勿輸入姓名、身分證字號、銀行或券商帳號等敏感資訊。")
else:
    st.caption("這是課程研究與投資認識工具，不會連接券商或替你下單，也不保證獲利。投資前請先留好生活費與緊急預備金；如果對任何標的不熟悉，先了解再決定。")
