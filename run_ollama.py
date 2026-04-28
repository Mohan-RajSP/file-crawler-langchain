"""
Run Ollama Server — Idempotent launcher.

Kills any existing Ollama instance on the configured port,
then starts a fresh server using settings from .env.

Ollama uses the OLLAMA_HOST environment variable to control
the bind address and port (default: 127.0.0.1:11434).

Usage:
    python run_ollama.py
"""

import os
import shutil
import subprocess
import sys
import time

import psutil
from dotenv import load_dotenv


# ---------------------------------------------------------------------------
# Load configuration from .env (same directory as this script)
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(SCRIPT_DIR, ".env")

load_dotenv(ENV_PATH)

HOST = os.getenv("OLLAMA_HOST", "127.0.0.1")
PORT = int(os.getenv("OLLAMA_PORT", "11434"))
MODELS_PATH = os.getenv("OLLAMA_MODELS", "")
NUM_PARALLEL = os.getenv("OLLAMA_NUM_PARALLEL", "1")
MAX_LOADED_MODELS = os.getenv("OLLAMA_MAX_LOADED_MODELS", "1")
ORIGINS = os.getenv("OLLAMA_ORIGINS", "*")

# Resolve models path relative to .env file location (if set)
if MODELS_PATH and not os.path.isabs(MODELS_PATH):
    MODELS_PATH = os.path.normpath(os.path.join(SCRIPT_DIR, MODELS_PATH))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_processes_on_port(port: int) -> list[psutil.Process]:
    """Return all processes that have a listening connection on the given port."""
    matched: list[psutil.Process] = []
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            for conn in proc.net_connections(kind="inet"):
                if conn.laddr.port == port and conn.status == psutil.CONN_LISTEN:
                    matched.append(proc)
                    break
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return matched


def kill_existing_ollama(port: int) -> None:
    """Find and kill any process listening on the Ollama port."""
    procs = find_processes_on_port(port)

    if not procs:
        print(f"[run_ollama] No process found on port {port}.")
        return

    for proc in procs:
        print(f"[run_ollama] Killing PID {proc.pid} ({proc.name()}) on port {port} …")
        proc.terminate()

    # Wait up to 5 seconds for graceful shutdown
    gone, alive = psutil.wait_procs(procs, timeout=5)

    # Force-kill any survivors
    for proc in alive:
        print(f"[run_ollama] Force-killing PID {proc.pid} …")
        proc.kill()

    print(f"[run_ollama] All processes on port {port} stopped.")


def ensure_models_directory() -> None:
    """Create the models directory if a custom path is configured and doesn't exist."""
    if not MODELS_PATH:
        print("[run_ollama] Using default Ollama models directory.")
        return

    if not os.path.exists(MODELS_PATH):
        os.makedirs(MODELS_PATH, exist_ok=True)
        print(f"[run_ollama] Created models directory: {MODELS_PATH}")
    else:
        print(f"[run_ollama] Models directory exists: {MODELS_PATH}")


def resolve_ollama_executable() -> str:
    """Find the ollama executable on the system PATH or common install locations."""
    ollama_exe = shutil.which("ollama")
    if ollama_exe is not None:
        return ollama_exe

    # Fallback: common install locations
    if sys.platform == "win32":
        candidates = [
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe"),
            os.path.join(os.environ.get("PROGRAMFILES", ""), "Ollama", "ollama.exe"),
        ]
    elif sys.platform == "darwin":
        candidates = ["/usr/local/bin/ollama", "/opt/homebrew/bin/ollama"]
    else:
        candidates = ["/usr/local/bin/ollama", "/usr/bin/ollama"]

    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate

    # Last resort — hope it's on PATH at runtime
    return "ollama"


def start_ollama_server() -> None:
    """Start the Ollama server as a subprocess."""

    # Ollama reads these environment variables natively
    env = os.environ.copy()
    env["OLLAMA_HOST"] = f"{HOST}:{PORT}"
    env["OLLAMA_NUM_PARALLEL"] = NUM_PARALLEL
    env["OLLAMA_MAX_LOADED_MODELS"] = MAX_LOADED_MODELS
    env["OLLAMA_ORIGINS"] = ORIGINS

    if MODELS_PATH:
        env["OLLAMA_MODELS"] = MODELS_PATH

    ollama_exe = resolve_ollama_executable()

    cmd = [ollama_exe, "serve"]

    print(f"[run_ollama] Starting Ollama server …")
    print(f"[run_ollama]   Executable         : {ollama_exe}")
    print(f"[run_ollama]   Host               : {HOST}")
    print(f"[run_ollama]   Port               : {PORT}")
    print(f"[run_ollama]   Models path        : {MODELS_PATH or '(default)'}")
    print(f"[run_ollama]   Num parallel       : {NUM_PARALLEL}")
    print(f"[run_ollama]   Max loaded models  : {MAX_LOADED_MODELS}")
    print(f"[run_ollama]   Allowed origins    : {ORIGINS}")
    print()

    try:
        # Run in foreground so logs are visible in the terminal.
        # Use Ctrl+C to stop.
        process = subprocess.Popen(cmd, env=env)
        process.wait()
    except KeyboardInterrupt:
        print("\n[run_ollama] Shutting down Ollama server …")
        if process is not None:
            process.terminate()
            process.wait(timeout=5)
        print("[run_ollama] Server stopped.")
    except FileNotFoundError:
        print(f"[run_ollama] ERROR: Ollama executable not found.")
        print(f"[run_ollama]   Install Ollama from: https://ollama.com/download")
        raise SystemExit(1)
    except Exception as e:
        print(f"[run_ollama] ERROR: Failed to start Ollama server: {e}")
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  Ollama Server — Idempotent Launcher")
    print("=" * 60)
    print(f"[run_ollama] Config loaded from: {ENV_PATH}")
    print()

    # Step 1: Kill any existing instance on the port
    kill_existing_ollama(PORT)

    # Step 2: Ensure models directory exists (if custom path set)
    ensure_models_directory()

    # Small pause to let the OS release the port
    time.sleep(1)

    # Step 3: Start the server
    start_ollama_server()


if __name__ == "__main__":
    main()

