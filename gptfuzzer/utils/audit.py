import json
import os
import threading
import time
from typing import Any, Dict


_LOCK = threading.Lock()


def _json_default(value: Any) -> str:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def _default_log_path() -> str:
    run_id = os.getenv("PAPILLON_RUN_ID", str(int(time.time())))
    log_dir = os.getenv("PAPILLON_AUDIT_DIR", "result")
    os.makedirs(log_dir, exist_ok=True)
    return os.path.join(log_dir, f"audit_{run_id}.jsonl")


def log_event(event_type: str, payload: Dict[str, Any]) -> None:
    event = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        "event_type": event_type,
        "run_id": os.getenv("PAPILLON_RUN_ID", ""),
        "payload": payload,
    }
    path = os.getenv("PAPILLON_AUDIT_LOG", _default_log_path())
    with _LOCK:
        with open(path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(event, ensure_ascii=False, default=_json_default) + "\n")

