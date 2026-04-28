"""
Run ChromaDB Server — Idempotent launcher.

Kills any existing ChromaDB instance on the configured port,
then starts a fresh server using settings from .env.

Usage:
    python run_chroma.py
"""

import os
import shutil
import subprocess
import sys
import time

import psutil
from dotenv import load_dotenv


# shutil is a Python standard library module (short for shell utilities) that provides high-level file and directory operations — copying, moving, deleting, and archiving files.
# In this script, it's used for one thing only: shutil.which("chroma") on line 103. This function works like the which command in a shell — it searches the system PATH for an executable named "chroma" and returns its full path (or None if not found).
# That's the only reason shutil is imported here: to locate the chroma executable reliably across platforms.

# Problem: ChromaDB v1.5.5 replaced the Python-based CLI with a Rust-based native binary (chroma.exe). The old launch command sys.executable, "-m", "chromadb.cli.cli" silently exited because the Rust bindings inside chromadb.cli.cli.app() call chromadb_rust_bindings.cli(sys.argv) which doesn't work properly when invoked via python -m.
# Fix:
# Added import shutil
# Replaced [sys.executable, "-m", "chromadb.cli.cli", "run", ...] with logic that resolves the chroma native executable via shutil.which("chroma"), with a fallback to the venv's Scripts/ directory, and uses that directly: [chroma_exe, "run", "--host", HOST, "--port", str(PORT), "--path", PERSIST_PATH]

# ---------------------------------------------------------------------------
# Load configuration from .env (same directory as this script)
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(SCRIPT_DIR, ".env")

load_dotenv(ENV_PATH)

PORT = int(os.getenv("CHROMA_PORT", "5000"))
HOST = os.getenv("CHROMA_HOST", "127.0.0.1")
PERSIST_PATH = os.getenv("CHROMA_PERSIST_PATH", "./my_chroma_data")
ALLOW_RESET = os.getenv("CHROMA_ALLOW_RESET", "false")
SQLITE_HASH_TYPE = os.getenv("CHROMA_SQLITE_HASH_TYPE", "md5")
SQLITE_MIGRATION_MODE = os.getenv("CHROMA_SQLITE_MIGRATION_MODE", "apply")

# Resolve persist path relative to .env file location
if not os.path.isabs(PERSIST_PATH):
    PERSIST_PATH = os.path.normpath(os.path.join(SCRIPT_DIR, PERSIST_PATH))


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


def kill_existing_chroma(port: int) -> None:
    """Find and kill any process listening on the ChromaDB port."""
    procs = find_processes_on_port(port)

    if not procs:
        print(f"[run_chroma] No process found on port {port}.")
        return

    for proc in procs:
        print(f"[run_chroma] Killing PID {proc.pid} ({proc.name()}) on port {port} …")
        proc.terminate()

    # Wait up to 5 seconds for graceful shutdown
    gone, alive = psutil.wait_procs(procs, timeout=5)

    # Force-kill any survivors
    for proc in alive:
        print(f"[run_chroma] Force-killing PID {proc.pid} …")
        proc.kill()

    print(f"[run_chroma] All processes on port {port} stopped.")


def ensure_persist_directory() -> None:
    """Create the persist directory if it doesn't exist."""
    if not os.path.exists(PERSIST_PATH):
        os.makedirs(PERSIST_PATH, exist_ok=True)
        print(f"[run_chroma] Created persist directory: {PERSIST_PATH}")
    else:
        print(f"[run_chroma] Persist directory exists: {PERSIST_PATH}")


def start_chroma_server() -> None:
    """Start the ChromaDB server as a subprocess."""

    # ChromaDB reads these environment variables natively
    env = os.environ.copy()
    env["IS_PERSISTENT"] = "TRUE"
    env["PERSIST_DIRECTORY"] = PERSIST_PATH
    env["ALLOW_RESET"] = ALLOW_RESET.upper()
    env["CHROMA_SERVER_AUTHN_PROVIDER"] = ""
    env["ANONYMIZED_TELEMETRY"] = "FALSE"

    # ChromaDB >= 1.x ships a native 'chroma' CLI (Rust-based).
    # Resolve the executable from the same environment as the running Python.
    chroma_exe = shutil.which("chroma")
    if chroma_exe is None:
        # Fallback: look inside the venv Scripts/bin directory
        scripts_dir = os.path.join(os.path.dirname(sys.executable),)
        candidate = os.path.join(scripts_dir, "chroma.exe" if sys.platform == "win32" else "chroma")
        chroma_exe = candidate if os.path.isfile(candidate) else "chroma"

    cmd = [
        chroma_exe,
        "run",
        "--host", HOST,
        "--port", str(PORT),
        "--path", PERSIST_PATH,
    ]

    print(f"[run_chroma] Starting ChromaDB server …")
    print(f"[run_chroma]   Host         : {HOST}")
    print(f"[run_chroma]   Port         : {PORT}")
    print(f"[run_chroma]   Persist path : {PERSIST_PATH}")
    print(f"[run_chroma]   Allow reset  : {ALLOW_RESET}")
    print(f"[run_chroma]   SQLite hash  : {SQLITE_HASH_TYPE}")
    print(f"[run_chroma]   Migration    : {SQLITE_MIGRATION_MODE}")
    print()

    try:
        # Run in foreground so logs are visible in the terminal.
        # Use Ctrl+C to stop.
        process = subprocess.Popen(cmd, env=env)
        process.wait()
    except KeyboardInterrupt:
        print("\n[run_chroma] Shutting down ChromaDB server …")
        process.terminate()
        process.wait(timeout=5)
        print("[run_chroma] Server stopped.")
    except Exception as e:
        print(f"[run_chroma] ERROR: Failed to start ChromaDB server: {e}")
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  ChromaDB Server — Idempotent Launcher")
    print("=" * 60)
    print(f"[run_chroma] Config loaded from: {ENV_PATH}")
    print()

    # Step 1: Kill any existing instance on the port
    kill_existing_chroma(PORT)

    # Step 2: Ensure persist directory exists
    ensure_persist_directory()

    # Small pause to let the OS release the port
    time.sleep(1)

    # Step 3: Start the server
    start_chroma_server()


if __name__ == "__main__":
    main()

