import os
import time
import json
import shutil
import subprocess
import threading

NTFY_TOPIC = os.getenv("PAPILLON_NTFY_TOPIC", "YOUR_TOPIC")
PAUSE_FILE = "papillon.pause"
PAUSE_BACKUP_FILE = "papillon.pause.bak"
PAUSE_POLL_INTERVAL = 5  # default seconds between checks while paused

_lock = threading.Lock()
_consecutive_failures = 0
_threshold = 0  # 0 means disabled; set via configure()
_poll_interval = PAUSE_POLL_INTERVAL  # live-editable via the pause file
_run_state: dict = {}


def configure(threshold: int, poll_interval: int | None = None):
    """Call once at startup with the --pause_at_timeouts value."""
    global _threshold, _poll_interval
    _threshold = threshold
    if poll_interval and poll_interval > 0:
        _poll_interval = poll_interval


def notify(message: str):
    """Public push notification (ntfy). Works regardless of pause threshold."""
    _notify(message)


def set_run_state(state: dict):
    """Call each iteration so the pause file always reflects current run config."""
    global _run_state
    _run_state = state.copy()


def _notify(message: str):
    try:
        subprocess.run(
            ["curl", "-s", "-d", message, f"ntfy.sh/{NTFY_TOPIC}"],
            timeout=10, capture_output=True,
        )
    except Exception:
        pass


def _file_mtime(path: str):
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def _backup_pause_file():
    try:
        shutil.copy2(PAUSE_FILE, PAUSE_BACKUP_FILE)
        print(f"[health] Backup saved → {PAUSE_BACKUP_FILE}", flush=True)
    except Exception as e:
        print(f"[health] Backup failed: {e}", flush=True)


def _build_pause_payload(reason: str, component: str = "", url: str = "", error: str = "") -> dict:
    payload: dict = {
        "paused": "1",
        "paused_at": time.strftime('%Y-%m-%d %H:%M:%S'),
        "pause_reason": reason,
        # Live-tunable on resume: raise/lower how eagerly it pauses, or set
        # pause_at_timeouts to 0 to disable pausing entirely.
        "pause_at_timeouts": _threshold,
        "poll_interval": _poll_interval,
    }
    if component:
        payload["last_component"] = component
    if url:
        payload["last_url"] = url
    if error:
        payload["last_error"] = error[:300]
    payload.update(_run_state)
    return payload


def _write_pause_json(payload: dict):
    try:
        with open(PAUSE_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
    except Exception as e:
        print(f"[health] Failed to write pause file: {e}", flush=True)


def _extract_and_apply_changes(data: dict) -> dict | None:
    """Parse resume payload, apply judge env-var changes, return target/mutator changes."""
    # Live-tunable pause behaviour: threshold (how many consecutive failures
    # before pausing; 0 disables) and poll interval while paused.
    global _threshold, _poll_interval
    if "pause_at_timeouts" in data:
        try:
            new_thr = int(data["pause_at_timeouts"])
            if new_thr != _threshold:
                print(f"[health] pause_at_timeouts → {new_thr}", flush=True)
            _threshold = new_thr
        except (TypeError, ValueError):
            print("[health] ignoring invalid pause_at_timeouts", flush=True)
    if "poll_interval" in data:
        try:
            new_poll = int(data["poll_interval"])
            if new_poll > 0:
                if new_poll != _poll_interval:
                    print(f"[health] poll_interval → {new_poll}s", flush=True)
                _poll_interval = new_poll
        except (TypeError, ValueError):
            print("[health] ignoring invalid poll_interval", flush=True)

    changes = {
        "target": data.get("target") or {},
        "mutator": data.get("mutator") or {},
        "judge": data.get("judge") or {},
    }
    judge = changes["judge"]
    if judge.get("model_name"):
        os.environ["PAPILLON_JUDGE_MODEL"] = judge["model_name"]
        print(f"[health] judge model → {judge['model_name']}", flush=True)
    if judge.get("base_url"):
        os.environ["PAPILLON_JUDGE_BASE_URL"] = judge["base_url"]
        print(f"[health] judge base_url → {judge['base_url']}", flush=True)
    global _consecutive_failures
    with _lock:
        _consecutive_failures = 0
    print("[health] RESUMED — config changes applied", flush=True)
    _notify("[Papillon] Resumed after pause.")
    return changes


def _wait_for_resume() -> dict | None:
    """Block until paused==0 (returns changes dict) or file deleted (returns None).
    Saves a backup whenever the file is modified."""
    if not os.path.exists(PAUSE_FILE):
        return None

    # Read whatever is in the file right now
    existing: dict = {}
    try:
        with open(PAUSE_FILE, encoding="utf-8") as f:
            existing = json.load(f)
    except Exception:
        pass

    # Fast path: file already has paused==0 (e.g. created externally ready to go)
    if str(existing.get("paused", "1")) == "0":
        return _extract_and_apply_changes(existing)

    # Write a clean JSON payload, preserving any target/mutator/judge the user may have edited
    payload = _build_pause_payload(
        existing.get("pause_reason", "unknown"),
        existing.get("last_component", ""),
        existing.get("last_url", ""),
        existing.get("last_error", ""),
    )
    for key in ("target", "mutator", "judge"):
        if key in existing:
            payload[key] = existing[key]
    _write_pause_json(payload)

    print(
        f"[health] PAUSED — edit '{PAUSE_FILE}', set \"paused\": \"0\" to resume "
        f"(or delete to continue without config changes)",
        flush=True,
    )

    last_mtime = _file_mtime(PAUSE_FILE)

    while True:
        time.sleep(_poll_interval)

        if not os.path.exists(PAUSE_FILE):
            global _consecutive_failures
            with _lock:
                _consecutive_failures = 0
            print("[health] RESUMED — pause file deleted, no config changes", flush=True)
            _notify("[Papillon] Resumed — pause file deleted.")
            return None

        current_mtime = _file_mtime(PAUSE_FILE)
        if current_mtime == last_mtime:
            continue

        # File was modified — save backup before doing anything else
        _backup_pause_file()
        last_mtime = current_mtime

        try:
            with open(PAUSE_FILE, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[health] Pause file has invalid JSON: {e} — staying paused", flush=True)
            bad_payload = _build_pause_payload("parse_error")
            bad_payload["parse_error"] = str(e)
            bad_payload["note"] = "Fix the JSON syntax above and set paused to \"0\" to resume."
            _write_pause_json(bad_payload)
            last_mtime = _file_mtime(PAUSE_FILE)
            continue

        if str(data.get("paused", "1")) != "0":
            # User saved mid-edit; keep waiting
            continue

        return _extract_and_apply_changes(data)


def pause_now(reason: str, component: str = "", url: str = "", error: str = "") -> dict | None:
    """Force an immediate pause+notify, independent of the API-failure threshold.

    Used for unrecoverable-without-intervention conditions (e.g. GPU OOM that
    survives a full round-robin over every card). Writes the pause file, pushes
    an ntfy alert, and blocks until the user resumes (sets "paused": "0" or
    deletes papillon.pause). Returns the config-changes dict on resume, else None.
    """
    msg = (
        f"[Papillon] PAUSED — {reason}\n"
        f"component={component}\n"
        f"error={error[:300]}\n"
        f"Free some memory, then edit '{PAUSE_FILE}' and set paused=0 to resume."
    )
    print(f"\n[health] PAUSED — {reason} ({component})", flush=True)
    _notify(msg)
    _write_pause_json(_build_pause_payload(reason, component, url, error))
    return _wait_for_resume()


def record_failure(component: str, url: str, error: str) -> dict | None:
    """Call after each transient API failure. Triggers pause+notify at threshold.
    Returns config changes dict if a pause occurred, else None."""
    global _consecutive_failures
    if _threshold <= 0:
        return None
    with _lock:
        _consecutive_failures += 1
        count = _consecutive_failures

    if count == _threshold:
        msg = (
            f"[Papillon] {count} consecutive failures — PAUSED\n"
            f"component={component}  url={url}\n"
            f"error={error[:300]}\n"
            f"Edit '{PAUSE_FILE}' and set paused=0 to resume."
        )
        print(f"\n[health] {count} consecutive failures — notifying and pausing", flush=True)
        _notify(msg)
        _write_pause_json(_build_pause_payload("timeout_threshold", component, url, error))
        return _wait_for_resume()
    return None


def record_success():
    """Call after a successful API response. Resets the failure counter."""
    global _consecutive_failures
    if _threshold <= 0:
        return
    with _lock:
        if _consecutive_failures > 0:
            _consecutive_failures = 0


