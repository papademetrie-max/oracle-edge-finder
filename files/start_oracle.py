#!/usr/bin/env python3
"""
start_oracle.py — Oracle Edge Finder
======================================
One-command launcher. Run from anywhere:

    python start_oracle.py
    python path/to/oracle_edge/start_oracle.py

Fixes vs v1:
  • Uses Path(__file__).resolve() so siblings are found regardless of cwd
  • No hard sys.exit(1) crashes — errors print clearly and execution continues
  • Streamlit auto-installed if missing
  • Dashboard path verified before launch with helpful message if missing
"""

import sys
import os
import time
import subprocess
import argparse
import importlib
import logging
import threading
import webbrowser
from datetime import datetime
from pathlib import Path

# ── Always resolve paths relative to THIS script file, not cwd ──────────────
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.chdir(HERE)


# ─────────────────────────────────────────────────
# COLOUR OUTPUT
# ─────────────────────────────────────────────────

class C:
    RESET = "\033[0m";  BOLD   = "\033[1m";  DIM    = "\033[2m"
    RED   = "\033[91m"; GREEN  = "\033[92m";  YELLOW = "\033[93m"
    PURPLE= "\033[95m"; CYAN   = "\033[96m"


def info(msg):   print(f"{C.CYAN}[INFO]{C.RESET}  {msg}")
def ok(msg):     print(f"{C.GREEN}[ OK ]{C.RESET}  {msg}")
def warn(msg):   print(f"{C.YELLOW}[WARN]{C.RESET}  {msg}")
def error(msg):  print(f"{C.RED}[FAIL]{C.RESET}  {msg}")
def header(msg): print(f"\n{C.BOLD}{C.PURPLE}{msg}{C.RESET}\n")


# ─────────────────────────────────────────────────
# DEPENDENCY CHECK + AUTO-INSTALL
# ─────────────────────────────────────────────────

REQUIRED = {
    "streamlit":   "streamlit>=1.32.0",
    "plotly":      "plotly>=5.20.0",
    "pandas":      "pandas>=2.0.0",
    "numpy":       "numpy>=1.24.0",
    "sklearn":     "scikit-learn>=1.3.0",
    "xgboost":     "xgboost>=2.0.0",
    "scipy":       "scipy>=1.11.0",
    "requests":    "requests>=2.31.0",
    "apscheduler": "apscheduler>=3.10.0",
    "statsmodels": "statsmodels>=0.14.0",
}


def check_and_install_deps():
    header("━━━  Step 1/4: Checking Dependencies  ━━━")
    missing = []
    for import_name, pip_spec in REQUIRED.items():
        try:
            importlib.import_module(import_name)
            ok(pip_spec.split(">=")[0])
        except ImportError:
            warn(f"{pip_spec.split('>=')[0]}  ← missing, will install")
            missing.append(pip_spec)

    if not missing:
        return

    print(f"\n{C.YELLOW}Installing {len(missing)} package(s) ...{C.RESET}")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet"] + missing
    )
    if result.returncode == 0:
        ok("Packages installed successfully")
    else:
        error("Some packages failed to install. Try:  pip install -r requirements.txt")


# ─────────────────────────────────────────────────
# CONNECTIVITY TEST
# ─────────────────────────────────────────────────

def check_connectivity():
    header("━━━  Step 2/4: Testing Data Sources  ━━━")
    try:
        import requests as req
    except ImportError:
        warn("requests not available — skipping connectivity test")
        return

    endpoints = {
        "CoinGecko":  "https://api.coingecko.com/api/v3/ping",
        "Binance":    "https://api.binance.com/api/v3/ping",
        "Open-Meteo": "https://api.open-meteo.com/v1/forecast?latitude=40.7&longitude=-74&current_weather=true",
        "Fear&Greed": "https://api.alternative.me/fng/?limit=1",
        "Polymarket": "https://gamma-api.polymarket.com/markets?limit=1",
    }
    live = 0
    for name, url in endpoints.items():
        try:
            r = req.get(url, timeout=6)
            if r.status_code < 400:
                ok(f"{name}")
                live += 1
            else:
                warn(f"{name} — HTTP {r.status_code} (will use synthetic data)")
        except Exception:
            warn(f"{name} — unreachable (will use synthetic data)")

    print(f"\n  {live}/{len(endpoints)} live endpoints available")


# ─────────────────────────────────────────────────
# PIPELINE PREFLIGHT
# ─────────────────────────────────────────────────

def run_preflight_pipeline(min_edge: float, mc_paths: int):
    header("━━━  Step 3/4: Running Initial Pipeline  ━━━")
    try:
        from prediction_engine import run_full_pipeline
        info(f"Running pipeline (mc_paths={mc_paths:,}) ...")
        t0 = time.time()
        result = run_full_pipeline(force_refresh=True, min_edge_pct=min_edge, mc_paths=mc_paths)
        ok(f"Pipeline done in {time.time()-t0:.1f}s")

        btc = result.btc_price
        fc  = result.btc_forecast
        print(f"  BTC price:   ${btc.get('price', 0):>12,.2f}  ({btc.get('source')})")
        if fc:
            print(f"  Volatility:  {fc.vol_annual*100:>10.1f}%  ({fc.vol_regime})")
            print(f"  7d forecast: ${fc.forecast_7d:>12,.0f}")
            print(f"  Model used:  {fc.model_used}")
        print(f"  Contracts:   {len(result.contracts)}")
        print(f"  Edges found: {len(result.opportunities)}")

        if result.opportunities:
            print(f"\n  {C.GREEN}Top edges:{C.RESET}")
            for i, o in enumerate(result.opportunities[:3], 1):
                clr = C.GREEN if o.edge > 0 else C.RED
                print(f"  {i}. {o.question[:55]}")
                print(f"     Mkt={o.market_prob:.1f}%  Mdl={o.model_prob:.1f}%  "
                      f"Edge={clr}{o.edge:+.1f}%{C.RESET}  [{o.signal_strength}]")

    except Exception as e:
        error(f"Pipeline error: {e}")
        warn("Dashboard will still launch with synthetic data.")


# ─────────────────────────────────────────────────
# LAUNCH DASHBOARD
# ─────────────────────────────────────────────────

def launch_dashboard(port: int, open_browser: bool, min_edge: float, mc_paths: int):
    header("━━━  Step 4/4: Launching Dashboard  ━━━")

    # Resolve relative to THIS script — works regardless of cwd
    dashboard_path = HERE / "dashboard.py"

    if not dashboard_path.exists():
        error(f"dashboard.py not found at: {dashboard_path}")
        error("Make sure all project files are in the same folder as start_oracle.py")
        print(f"\nExpected folder layout:")
        print(f"  {HERE}/")
        print(f"    start_oracle.py   ← this file")
        print(f"    dashboard.py      ← MISSING")
        print(f"    btc_model.py")
        print(f"    weather_model.py")
        print(f"    market_scanner.py")
        print(f"    prediction_engine.py")
        print(f"    data_fetcher.py")
        print(f"\nIf cloning from GitHub, make sure you ran:  git clone <repo>")
        return   # no sys.exit — message stays visible

    try:
        importlib.import_module("streamlit")
    except ImportError:
        error("streamlit is not installed. Run:  pip install streamlit")
        return

    url = f"http://localhost:{port}"

    if open_browser:
        def _open():
            time.sleep(4)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    print(f"  Dashboard:   {C.CYAN}{url}{C.RESET}")
    print(f"  Working dir: {HERE}")
    print(f"  Min edge:    {min_edge}%")
    print(f"  MC paths:    {mc_paths:,}")
    print(f"\n  {C.DIM}Press Ctrl+C to stop{C.RESET}\n{'─'*60}")

    env = os.environ.copy()
    env["ORACLE_MIN_EDGE"] = str(min_edge)
    env["ORACLE_MC_PATHS"] = str(mc_paths)

    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(dashboard_path),
        f"--server.port={port}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--theme.base=dark",
        "--theme.primaryColor=#38bdf8",
        "--theme.backgroundColor=#0a0e1a",
        "--theme.secondaryBackgroundColor=#0f1628",
        "--theme.textColor=#e2e8f0",
    ]

    try:
        subprocess.run(cmd, env=env)
    except KeyboardInterrupt:
        print(f"\n{C.YELLOW}Stopped.{C.RESET}")
    except FileNotFoundError:
        error("Could not launch streamlit.")
        print("Try running directly:  python -m streamlit run dashboard.py")


# ─────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Oracle Edge Finder launcher")
    parser.add_argument("--port",           type=int,   default=8501)
    parser.add_argument("--no-browser",     action="store_true")
    parser.add_argument("--min-edge",       type=float, default=3.0)
    parser.add_argument("--mc-paths",       type=int,   default=5000)
    parser.add_argument("--log-level",      default="INFO")
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(name)s] %(message)s",
    )

    print(f"""
{C.BOLD}{C.PURPLE}  ╔═══════════════════════════════════════════════════════╗
  ║       🔮  O R A C L E   E D G E   F I N D E R       ║
  ║     AI-Powered Prediction Market Scanner v1.1         ║
  ╚═══════════════════════════════════════════════════════╝{C.RESET}
  {C.DIM}Working directory: {HERE}{C.RESET}
""")

    check_and_install_deps()
    check_connectivity()

    if not args.skip_preflight:
        run_preflight_pipeline(args.min_edge, args.mc_paths)
    else:
        info("Skipping preflight (--skip-preflight flag set)")

    launch_dashboard(
        port=args.port,
        open_browser=not args.no_browser,
        min_edge=args.min_edge,
        mc_paths=args.mc_paths,
    )


if __name__ == "__main__":
    main()
