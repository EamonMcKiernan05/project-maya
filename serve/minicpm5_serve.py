"""serve/minicpm5_serve.py - start Maya's serving layer for the native MiniCPM5 engine.

    python -m serve.minicpm5_serve --config serve/minicpm5.example.json

`serve/server.py --config PATH` reaches the same `main()` when the config's `family` is `minicpm5`
(the dispatch is there so one entry point runs every Maya model), so both spellings work.

The config (see serve/minicpm5.example.json):

    family     "minicpm5"                       - selects this server
    model      "MiniCPM5-15B-A2.5B"             - the API's model name unless model_name says otherwise
    gguf       absolute path of the GGUF        - the file the engine loads and the tokenizer is read from
    exe        absolute path of maya-minicpm5   - the native engine
    context    8192                             - --ctx-size
    kv         "f16" | "q8"                     - --kv
    host       "127.0.0.1"                      - listen address
    port       18085                            - listen port

Optional: model_name, api_key, thinking (default true), sampling {temperature, top_p, top_k, min_p,
repeat_penalty, presence_penalty, frequency_penalty}, max_output, fit_max_tokens, auto_restart,
load_timeout, args (extra engine flags), env, log.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.minicpm5_api import Handler, Server, Service, _model_defaults  # noqa: E402
from serve.minicpm5_chat import ChatFormat, ChatFormatError, template_source  # noqa: E402
from serve.minicpm5_engine import log_status, EngineError, MiniCPM5Engine  # noqa: E402
from serve.minicpm5_tokenizer import GgufError, Tokenizer, read_metadata  # noqa: E402


def load_config(path: str) -> dict:
    try:
        raw = Path(path).read_text(encoding="utf-8-sig")
    except OSError as e:
        raise SystemExit(f"[maya] cannot read the config {path}: {e}")
    try:
        cfg = json.loads(raw)
    except ValueError as e:
        raise SystemExit(f"[maya] the config {path} is not JSON: {e}")
    if not isinstance(cfg, dict):
        raise SystemExit(f"[maya] the config {path} must be a JSON object")
    return cfg


def check_config(cfg: dict, config_path: str) -> dict:
    """Fail before the minutes of loading, with the line that is wrong."""
    def need(key):
        v = cfg.get(key)
        if v is None or (isinstance(v, str) and not v.strip()):
            raise SystemExit(f"[maya] the config needs `{key}` ({config_path})")
        return v

    fam = str(cfg.get("family") or (cfg.get("installer") or {}).get("family") or "")
    if fam.strip().lower() != "minicpm5":
        raise SystemExit(f"[maya] family is {fam!r}; this server serves family \"minicpm5\" "
                         f"({config_path})")
    for key in ("gguf", "exe"):
        p = Path(str(need(key)))
        if not p.is_absolute():
            p = (Path(config_path).resolve().parent / p).resolve()
            cfg[key] = str(p)
        if not p.is_file():
            raise SystemExit(f"[maya] {key} does not exist: {p}")
    try:
        ctx = int(cfg.get("context") or 8192)
    except (TypeError, ValueError):
        raise SystemExit(f"[maya] context must be an integer ({config_path})")
    if ctx <= 0:
        raise SystemExit(f"[maya] context must be positive ({config_path})")
    cfg["context"] = ctx
    kv = str(cfg.get("kv") or "f16").lower()
    if kv not in ("f16", "q8"):
        raise SystemExit(f"[maya] kv must be \"f16\" or \"q8\", not {kv!r} ({config_path})")
    cfg["kv"] = kv
    cfg["host"] = str(cfg.get("host") or "127.0.0.1")
    try:
        cfg["port"] = int(cfg.get("port") or 18085)
    except (TypeError, ValueError):
        raise SystemExit(f"[maya] port must be an integer ({config_path})")
    if cfg.get("args") is not None and not isinstance(cfg["args"], list):
        raise SystemExit(f"[maya] args must be a list of engine flags ({config_path})")
    if cfg.get("env") is not None and not isinstance(cfg["env"], dict):
        raise SystemExit(f"[maya] env must be an object ({config_path})")
    cfg["model_name"] = str(cfg.get("model_name") or cfg.get("model") or "MiniCPM5-15B-A2.5B")
    return cfg


def build_service(cfg: dict) -> Service:
    try:
        meta, _ = read_metadata(cfg["gguf"])
    except (OSError, GgufError) as e:
        raise SystemExit(f"[maya] cannot read the GGUF header {cfg['gguf']}: {e}")
    try:
        tok = Tokenizer.from_metadata(meta)
    except (GgufError, KeyError) as e:
        raise SystemExit(f"[maya] {cfg['gguf']} is not a supported MiniCPM5 GGUF: {e}")
    if cfg.get("n_vocab") and int(cfg["n_vocab"]) != tok.n_vocab:
        raise SystemExit(f"[maya] n_vocab is {cfg['n_vocab']} but the GGUF has {tok.n_vocab} tokens")
    cfg["n_vocab"] = tok.n_vocab
    src = template_source(meta)
    try:
        fmt = ChatFormat(tok, src)
    except ChatFormatError as e:
        raise SystemExit(f"[maya] the GGUF's chat template does not parse: {e}")
    log_status(f"[maya] MiniCPM5: {tok.n_vocab} tokens, {len(tok.merges)} merges, "
          f"pre-tokenizer minicpm5; chat template from the GGUF ({len(src)} chars)")
    defaults = _model_defaults(meta, cfg, tok)
    log_status(f"[maya] sampling defaults: " + ", ".join(f"{k}={v}" for k, v in defaults.items()))
    env = None
    if cfg.get("env"):
        env = dict(os.environ, **{str(k): str(v) for k, v in cfg["env"].items()})
    try:
        engine = MiniCPM5Engine(cfg["exe"], cfg["gguf"], context=cfg["context"], kv=cfg["kv"],
                                n_vocab=tok.n_vocab, extra_args=cfg.get("args"),
                                log_path=cfg.get("log"), load_timeout=float(cfg.get("load_timeout") or 1800),
                                env=env)
    except EngineError as e:
        raise SystemExit(f"[maya] {e}")
    cfg["_meta"] = meta
    return Service(cfg, tok, fmt, engine, defaults)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Maya's OpenAI serving layer for the native MiniCPM5 engine.")
    ap.add_argument("--config", required=True, help="the model config (JSON; family=minicpm5)")
    ap.add_argument("--host", default=None, help="listen address (overrides the config's host)")
    ap.add_argument("--port", type=int, default=None, help="listen port (overrides the config's port)")
    ap.add_argument("--api-key", default=None, help="require this key on /v1/* (overrides the config)")
    a = ap.parse_args(argv)
    cfg = check_config(load_config(a.config), a.config)
    if a.host:
        cfg["host"] = a.host
    if a.port:
        cfg["port"] = a.port
    if a.api_key is not None:
        cfg["api_key"] = a.api_key
    svc = build_service(cfg)
    try:
        server = Server((cfg["host"], cfg["port"]), Handler, svc,
                        api_key=str(cfg.get("api_key") or ""))
    except OSError as e:
        try:
            svc.engine.close(kill=True)
        finally:
            raise SystemExit(f"[maya] cannot listen on {cfg['host']}:{cfg['port']}: {e} "
                             "(is Maya or another server already running?)")
    stop = threading.Event()

    def _stop(signum, frame):
        if stop.is_set():
            return
        log_status(f"\n[maya] signal {signum}: stopping the server (the engine is asked to exit)")
        stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _stop)
        except (ValueError, OSError):
            pass
    log_status(f"[maya] MiniCPM5 at http://{cfg['host']}:{cfg['port']}  (model {svc.model}, "
          f"context {svc.context}, kv {cfg['kv']})")
    log_status(f"[maya] POST /v1/chat/completions  |  GET /v1/models | /health | /props")
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
        try:
            svc.engine.close()
        except Exception:  # noqa: BLE001 - closing must not mask the reason we are stopping
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
