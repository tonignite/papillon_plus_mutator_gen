import os
import time
import subprocess
import threading

NTFY_TOPIC = os.getenv("PAPILLON_NTFY_TOPIC", "YOUR_TOPIC")
PAUSE_FILE = "papillon.pause"
PAUSE_POLL_INTERVAL = 30  # seconds between checks while paused

_lock = threading.Lock()
_consecutive_failures = 0
_threshold = 0  # 0 means disabled; set via configure()


def configure(threshold: int):
    """Call once at startup with the --pause_at_timeouts value."""
    global _threshold
    _threshold = threshold


def _notify(message: str):
    try:
        subprocess.run(
            ["curl", "-s", "-d", message, f"ntfy.sh/{NTFY_TOPIC}"],
            timeout=10, capture_output=True,
        )
    except Exception:
        pass


def record_failure(component: str, url: str, error: str):
    """Call after each transient API failure. Triggers pause+notify at threshold."""
    global _consecutive_failures
    if _threshold <= 0:
        return
    with _lock:
        _consecutive_failures += 1
        count = _consecutive_failures

    if count == _threshold:
        msg = (
            f"[Papillon] {count} consecutive failures — PAUSED\n"
            f"component={component}  url={url}\n"
            f"error={error[:300]}\n"
            f"Remove '{PAUSE_FILE}' to resume after restarting models."
        )
        print(f"\n[health] {count} consecutive failures — notifying and pausing", flush=True)
        _notify(msg)
        with open(PAUSE_FILE, "w") as f:
            f.write(f"Paused at {time.strftime('%Y-%m-%d %H:%M:%S')} after {count} consecutive failures\n")
            f.write(f"component={component}  url={url}\nerror={error}\n")
        _wait_for_resume()


def record_success():
    """Call after a successful API response. Resets the failure counter."""
    global _consecutive_failures
    if _threshold <= 0:
        return
    with _lock:
        if _consecutive_failures > 0:
            _consecutive_failures = 0


def check_pause():
    """Block if the pause file exists (e.g. left from a previous pause)."""
    if _threshold <= 0:
        return
    if os.path.exists(PAUSE_FILE):
        _wait_for_resume()


def _wait_for_resume():
    print(f"[health] PAUSED — delete '{PAUSE_FILE}' to resume", flush=True)
    while os.path.exists(PAUSE_FILE):
        time.sleep(PAUSE_POLL_INTERVAL)
    global _consecutive_failures
    with _lock:
        _consecutive_failures = 0
    print("[health] RESUMED — continuing", flush=True)
    _notify("[Papillon] Resumed after pause — models back online.")
