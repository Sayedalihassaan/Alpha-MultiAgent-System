"""
run_crew.py
───────────
Subprocess entry point launched by app.py.

CrewAI's telemetry registers SIGTERM/SIGINT signal handlers which Python
only allows in the main thread.  Streamlit spawns threads, so we must run
the crew in a fresh subprocess — this script is that subprocess.

Communication with app.py (via files in ./output/):
  run_status.json  ← written here, polled by app.py
  crew_log.txt     ← stdout/stderr mirrored here, displayed in Agent Logs tab
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

# ── Resolve project root ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

# ── Directory bootstrap ───────────────────────────────────────────────────────
Path("./output").mkdir(exist_ok=True)
Path("./memory_store").mkdir(exist_ok=True)

STATUS_FILE = Path("./output/run_status.json")
LOG_FILE    = Path("./output/crew_log.txt")


def write_status(status: str, message: str = "", elapsed: float = 0.0):
    STATUS_FILE.write_text(json.dumps({
        "status":  status,
        "message": message,
        "elapsed": round(elapsed, 1),
        "ts":      time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))


class TeeStream:
    """Writes to both the real stream and crew_log.txt simultaneously."""
    def __init__(self, real_stream, log_path: Path):
        self._real = real_stream
        self._log  = open(log_path, "w", encoding="utf-8", buffering=1)

    def write(self, data):
        self._real.write(data); self._real.flush()
        self._log.write(data);  self._log.flush()

    def flush(self):
        self._real.flush(); self._log.flush()

    def close(self):
        self._log.close()

    def fileno(self):  return self._real.fileno()
    def isatty(self):  return False
    def readable(self): return False
    def writable(self): return True
    def seekable(self): return False


def main():
    parser = argparse.ArgumentParser(description="Alpha MAS crew runner (Ollama)")
    parser.add_argument("--timeframe",    default="2 hours")
    parser.add_argument("--ollama-model", default="ollama/llama3.2:3b")
    parser.add_argument("--ollama-url",   default="http://localhost:11434")
    parser.add_argument("--serper-key",   default="")
    parser.add_argument("--finnhub-key",  default="")
    args = parser.parse_args()

    # Inject keys (Ollama itself needs no API key)
    if args.serper_key:  os.environ["SERPER_API_KEY"]  = args.serper_key
    if args.finnhub_key: os.environ["FINNHUB_API_KEY"] = args.finnhub_key

    # Mirror output to log file
    tee_out = TeeStream(sys.stdout, LOG_FILE)
    tee_err = TeeStream(sys.stderr, LOG_FILE)
    sys.stdout = tee_out
    sys.stderr = tee_err

    t0 = time.time()
    write_status("running", "Agents initialising…")

    try:
        from dotenv import load_dotenv
        load_dotenv()

        from crew         import build_crew
        from memory_utils import memory_stats

        print(f"\n{'═'*60}")
        print(f"  Alpha MAS  —  {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  Model    : {args.ollama_model}")
        print(f"  URL      : {args.ollama_url}")
        print(f"  Timeframe: {args.timeframe}")
        print(f"{'═'*60}\n")

        write_status("running", "Building crew…", time.time() - t0)
        crew = build_crew(
            timeframe=args.timeframe,
            ollama_model=args.ollama_model,
            ollama_url=args.ollama_url,
        )

        write_status("running", "Crew running — agents are working…", time.time() - t0)
        results = crew.kickoff()

        elapsed = time.time() - t0
        stats   = memory_stats()

        print(f"\n{'═'*60}")
        print("  RESULTS")
        print(f"{'═'*60}")
        print(results)
        print(f"\n  Memory : {stats['total']} entries | {stats['by_category']}")
        print(f"  Time   : {elapsed:.1f}s")
        print(f"{'═'*60}\n")

        write_status("done", str(results)[:2000], elapsed)

    except Exception:
        elapsed = time.time() - t0
        tb      = traceback.format_exc()
        print(tb, file=sys.stderr)
        write_status("error", tb[:2000], elapsed)
        sys.exit(1)

    finally:
        tee_out.close()
        tee_err.close()


if __name__ == "__main__":
    main()
