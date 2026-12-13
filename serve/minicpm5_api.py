"""serve/minicpm5_api.py - OpenAI-compatible HTTP over the native MiniCPM5 engine.

Endpoints (the subset a chat client or agent needs, in Maya's shape):

    POST /v1/chat/completions   OpenAI Chat Completions, stream and non-stream, tools, thinking,
                                logprobs, stop, seeds
    POST /v1/completions        the legacy text completion (prompt -> text), stream and non-stream
    POST /tokenize              {"content": "..."} or {"messages": [...]} -> ids (exact GGUF tokenizer)
    POST /detokenize            {"tokens": [...]} -> text
    GET  /v1/models             the served model
    GET  /health                liveness, context, engine facts
    GET  /props                 model path, tokenizer, template, stop ids (llama.cpp's /props shape)

One sequence at a time: requests wait on the engine's lock (Maya's FIFO is a lock for a single
sequence).  Sampling is Python's (serve/minicpm5_engine.py); nothing is delegated to llama.cpp.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from serve.minicpm5_chat import ChatFormat, ChatFormatError, Splitter, ToolCall
from serve.minicpm5_engine import log_status, EngineDied, EngineError
from serve.minicpm5_tokenizer import Utf8Stream

MAX_BODY = 32 << 20


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400, kind: str = "invalid_request_error",
                 param: str | None = None, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.kind = kind
        self.param = param
        self.code = code


class StopTail:
    """Holds back the tail of the stream that could still become a client `stop` string, and cuts the
    text there when one is complete (across token boundaries, as llama.cpp does)."""

    def __init__(self, stops):
        if isinstance(stops, str):
            stops = [stops]
        self.stops = [s for s in (stops or []) if isinstance(s, str) and s]
        self.keep = max((len(s) for s in self.stops), default=0) - 1
        self.buf = ""
        self.hit = False

    def push(self, text: str) -> str:
        if not self.stops:
            return text
        self.buf += text
        at = -1
        for s in self.stops:
            i = self.buf.find(s)
            if i >= 0 and (at < 0 or i < at):
                at = i
        if at >= 0:
            out = self.buf[:at]
            self.buf = ""
            self.hit = True
            return out
        if self.keep > 0 and len(self.buf) > self.keep:
            out, self.buf = self.buf[:-self.keep], self.buf[-self.keep:]
            return out
        return ""

    def flush(self) -> str:
        out, self.buf = self.buf, ""
        return out


def _model_defaults(meta: dict, cfg: dict, tokenizer) -> dict:
    """Sampling defaults: the GGUF's own hints, then the config's overrides."""
    out = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
           "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}
    temp = meta.get("general.sampling.temp")
    top_p = meta.get("general.sampling.top_p")
    if isinstance(temp, (int, float)) and temp >= 0:
        out["temperature"] = float(temp)
    if isinstance(top_p, (int, float)) and 0 < top_p <= 1:
        out["top_p"] = float(top_p)
    out.update({k: v for k, v in (cfg.get("sampling") or {}).items() if v is not None})
    return out


class Service:
    """The model, the tokenizer/template and the resident engine, shared by every handler thread."""

    def __init__(self, cfg: dict, tokenizer, fmt: ChatFormat, engine, model_defaults: dict):
        self.cfg = cfg
        self.tok = tokenizer
        self.fmt = fmt
        self.engine = engine
        self.model = cfg.get("model_name") or cfg.get("model") or "MiniCPM5-15B-A2.5B"
        self.context = int(cfg.get("context") or engine.context)
        self.max_output = int(cfg.get("max_output") or 2048)
        self.defaults = model_defaults
        self.default_thinking = cfg.get("thinking", True)
        self.fit_max_tokens = bool(cfg.get("fit_max_tokens", True))
        self.auto_restart = bool(cfg.get("auto_restart", True))
        self._engine_lock = threading.Lock()
        self.started = time.time()

    # -- engine lifecycle
    def engine_alive(self) -> bool:
        return self.engine is not None and self.engine.alive()

    def ensure_engine(self):
        if self.engine_alive():
            return
        with self._engine_lock:
            if self.engine_alive():
                return
            if not self.auto_restart:
                raise ApiError("the engine is not running", 503, "server_error")
            log_status("[maya] the MiniCPM5 engine is not running: starting it again")
            old = self.engine
            if old is not None:
                try:
                    old.close(kill=True)
                except Exception:  # noqa: BLE001 - it is already gone; the new one is what matters
                    pass
            self.engine = _make_engine(self.cfg)

    # -- request shaping
    def thinking_of(self, req: dict):
        kwargs = req.get("chat_template_kwargs") or req.get("template_kwargs") or {}
        if isinstance(kwargs, dict) and "enable_thinking" in kwargs:
            return kwargs["enable_thinking"]
        for key in ("thinking", "enable_thinking"):
            if key in req and req[key] is not None:
                return req[key]
        if req.get("reasoning_effort") is not None:
            effort = str(req["reasoning_effort"]).strip().lower()
            return effort not in ("none", "off", "no", "false", "0")
        return self.default_thinking

    def sampling_of(self, req: dict) -> dict:
        s = dict(self.defaults)
        for key in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty",
                    "presence_penalty", "frequency_penalty", "seed", "logit_bias"):
            if key in req and req[key] is not None:
                s[key] = req[key]
        if req.get("top_logprobs") is not None:
            s["top_logprobs"] = int(req["top_logprobs"])
        # OpenAI's ranges: a bad number is this request's error, not the sampler's exception
        try:
            if s.get("temperature") is not None and not 0 <= float(s["temperature"]) <= 2:
                raise ApiError("temperature must be between 0 and 2", param="temperature")
            if s.get("top_p") is not None and not 0 < float(s["top_p"]) <= 1:
                raise ApiError("top_p must be in (0, 1]", param="top_p")
            if s.get("top_k") is not None and int(s["top_k"]) < 0:
                raise ApiError("top_k must be >= 0", param="top_k")
            for key in ("presence_penalty", "frequency_penalty"):
                if s.get(key) is not None and not -2 <= float(s[key]) <= 2:
                    raise ApiError(f"{key} must be between -2 and 2", param=key)
            if s.get("top_logprobs") is not None and not 0 <= int(s["top_logprobs"]) <= 20:
                raise ApiError("top_logprobs must be between 0 and 20", param="top_logprobs")
            if s.get("logit_bias"):
                if not isinstance(s["logit_bias"], dict):
                    raise ApiError("logit_bias must be an object", param="logit_bias")
                for k, v in s["logit_bias"].items():
                    int(k)
                    if not -100 <= float(v) <= 100:
                        raise ApiError(f"logit_bias[{k}] must be between -100 and 100",
                                       param="logit_bias")
        except (TypeError, ValueError):
            raise ApiError("a sampling parameter is not a number", param="temperature") from None
        return s

    def budget(self, prompt_tokens: int, req: dict) -> int:
        asked = req.get("max_completion_tokens", req.get("max_tokens"))
        if asked is None:
            asked = self.max_output
        try:
            asked = int(asked)
        except (TypeError, ValueError):
            raise ApiError("max_tokens must be an integer", param="max_tokens")
        if asked <= 0:
            asked = self.context - prompt_tokens
        left = self.context - prompt_tokens
        if left <= 0:
            raise ApiError(f"the prompt is {prompt_tokens} tokens and the context is {self.context}: "
                           "nothing is left to answer with", 400, "invalid_request_error",
                           param="messages")
        if asked > left:
            if not self.fit_max_tokens:
                raise ApiError(f"prompt ({prompt_tokens}) + max_tokens ({asked}) exceeds the context "
                               f"({self.context})", 400, "invalid_request_error", param="max_tokens")
            asked = left
        return asked

    # -- the turn
    def prepare(self, req: dict) -> dict:
        """Everything that can be refused with a 400, before any stream byte or engine work."""
        messages = req.get("messages")
        if messages is None:
            raise ApiError("messages is required", param="messages")
        tools = req.get("tools")
        try:
            rendered = self.fmt.render(messages, tools, enable_thinking=self.thinking_of(req),
                                       tool_choice=req.get("tool_choice"))
        except ChatFormatError as e:
            raise ApiError(str(e), 400, "invalid_request_error", param="messages") from None
        return {"rendered": rendered, "ids": rendered.prompt_ids, "tools": tools,
                "max_new": self.budget(len(rendered.prompt_ids), req),
                "sampling": self.sampling_of(req),
                "logprobs": bool(req.get("logprobs")) or req.get("top_logprobs") is not None,
                "stops": req.get("stop")}

    def turn(self, req: dict, cancel: threading.Event, plan: dict | None = None):
        """Yield ("reasoning"|"content", text), ("tool_call", ToolCall) and finally ("finish", reason)."""
        plan = plan or self.prepare(req)
        rendered = plan["rendered"]
        tools = plan["tools"]
        ids = plan["ids"]
        max_new = plan["max_new"]
        sampling = plan["sampling"]
        logprobs = plan["logprobs"]
        stops = plan["stops"]
        splitter = (Splitter(state="tool", tool_buf=rendered.forced_prefix, tools=tools)
                    if rendered.forced_prefix else
                    Splitter(state="reasoning" if rendered.opens_thinking else "content", tools=tools))
        utf8 = Utf8Stream()
        stop_tail = StopTail(stops)
        reason = "length"
        produced = 0
        gen = None
        try:
            try:
                self.ensure_engine()
            except EngineError as e:
                raise ApiError(f"cannot start the engine: {e}", 503, "server_error") from None
            gen = self.engine.generate(ids, max_new, sampling, cancel,
                                       stop_ids=self.fmt.stop_ids, logprobs=logprobs)
            for item in gen:
                token, lp, top = item if logprobs else (item, None, None)
                produced += 1
                text = utf8.push_token(self.tok, token)
                if logprobs:
                    yield ("logprob", _lp_entry(self.tok, token, lp, top))
                if text:
                    safe = stop_tail.push(text)
                    if safe:
                        yield from splitter.feed(safe)
                    if stop_tail.hit:
                        reason = "stop"
                        break
                if cancel.is_set():
                    reason = "stop"
                    break
            else:
                stopped = bool((getattr(self.engine, "last", {}) or {}).get("stopped"))
                reason = "stop" if stopped or produced < max_new else "length"
            tail = utf8.flush()
            if tail and not stop_tail.hit:
                safe = stop_tail.push(tail)
                if safe:
                    yield from splitter.feed(safe)
            if not stop_tail.hit:
                rest = stop_tail.flush()
                if rest:
                    yield from splitter.feed(rest)
            for ev in splitter.finish():
                yield ev
        except EngineDied as e:
            raise ApiError(f"the engine stopped answering: {e}", 503, "server_error") from None
        except EngineError as e:
            raise ApiError(str(e), 400, "invalid_request_error") from None
        finally:
            if gen is not None:
                gen.close()            # releases the engine's lock even when the client goes away
            self.last_usage = {"prompt_tokens": len(ids), "completion_tokens": produced,
                               "total_tokens": len(ids) + produced}
            self.last_timings = dict(getattr(self.engine, "last", {}) or {})
        yield ("usage", dict(self.last_usage))
        yield ("finish", reason)


def _lp_entry(tok, token: int, lp, top) -> dict:
    def one(i, p):
        return {"token": tok.token_text(i), "logprob": float(p),
                "bytes": list(tok.token_bytes(i))}
    return {"token": tok.token_text(token), "logprob": float(lp) if lp is not None else None,
            "bytes": list(tok.token_bytes(token)),
            "top_logprobs": [one(i, p) for i, p in (top or [])]}


def _make_engine(cfg: dict):
    from serve.minicpm5_engine import MiniCPM5Engine
    return MiniCPM5Engine(
        cfg["exe"], cfg["gguf"], context=int(cfg.get("context") or 8192),
        kv=str(cfg.get("kv") or "f16"), n_vocab=int(cfg.get("n_vocab") or 130560),
        extra_args=list(cfg.get("args") or []), log_path=cfg.get("log"),
        load_timeout=float(cfg.get("load_timeout") or 1800), env=cfg.get("env"))


def _completion_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex[:24]


def _chunk(model: str, cid: str, created: int, delta: dict, finish=None, logprobs=None) -> dict:
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    if logprobs is not None:
        choice["logprobs"] = logprobs
    return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [choice]}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "Maya-MiniCPM5/0.1"

    @property
    def svc(self) -> Service:
        return self.server.svc

    # -- plumbing
    def log_message(self, fmt, *args):
        log_status(f"[maya] {self.address_string()} {fmt % args}")

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers",
                         "Content-Type, Authorization, x-api-key, anthropic-version")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _authorized(self) -> bool:
        want = self.server.api_key
        if not want:
            return True
        got = self.headers.get("Authorization", "")
        if got.lower().startswith("bearer "):
            got = got[7:].strip()
        got = got or (self.headers.get("x-api-key") or "").strip()
        return got in {k.strip() for k in want.split(",") if k.strip()}

    def _json(self, obj, status: int = 200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _error(self, e: ApiError):
        self._json({"error": {"message": str(e), "type": e.kind, "param": e.param,
                              "code": e.code}}, e.status)

    def _body(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n <= 0:
            raise ApiError("a JSON body is required")
        if n > MAX_BODY:
            raise ApiError("the request body is too large", 413)
        raw = self.rfile.read(n)
        try:
            body = json.loads(raw)
        except ValueError as e:
            raise ApiError(f"the body is not JSON: {e}") from None
        if not isinstance(body, dict):
            raise ApiError("the body must be a JSON object")
        return body

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._cors()
        self.end_headers()
        self.close_connection = True

    def _sse(self, obj) -> bool:
        """Write one SSE data line; False when the client is gone (the caller cancels)."""
        try:
            self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, ValueError, OSError):
            return False

    # -- routes
    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = urlsplit(self.path).path
        if not self._authorized():
            return self._error(ApiError("invalid or missing API key", 401, "authentication_error"))
        if path in ("/health", "/healthz"):
            eng = self.svc.engine
            return self._json({"status": "ok" if self.svc.engine_alive() else "error",
                               "model": self.svc.model, "context": self.svc.context,
                               "kv": self.svc.cfg.get("kv"), "engine": "maya-minicpm5",
                               "uptime_s": round(time.time() - self.svc.started, 1),
                               "info": dict(getattr(eng, "info", {}) or {})})
        if path == "/v1/models":
            return self._json({"object": "list", "data": [
                {"id": self.svc.model, "object": "model", "created": int(self.svc.started),
                 "owned_by": "maya"}]})
        if path == "/props":
            meta = self.svc.cfg.get("_meta") or {}
            return self._json({"model_path": self.svc.cfg.get("gguf"),
                               "model_name": self.svc.model,
                               "n_ctx": self.svc.context,
                               "n_vocab": self.svc.tok.n_vocab,
                               "bos_token": self.svc.tok.token_text(self.svc.tok.bos_id),
                               "eos_token": self.svc.tok.token_text(self.svc.tok.eos_id),
                               "stop_ids": list(self.svc.fmt.stop_ids),
                               "chat_template": self.svc.fmt.source,
                               "architecture": meta.get("general.architecture"),
                               "kv_cache": self.svc.cfg.get("kv")})
        if path == "/":
            return self._json({"maya": "minicpm5", "model": self.svc.model,
                               "endpoints": ["/v1/chat/completions", "/v1/completions",
                                             "/v1/models", "/tokenize", "/detokenize",
                                             "/health", "/props"]})
        return self._error(ApiError("not found", 404, "invalid_request_error"))

    def do_POST(self):
        path = urlsplit(self.path).path
        if not self._authorized():
            return self._error(ApiError("invalid or missing API key", 401, "authentication_error"))
        try:
            body = self._body()
            if path == "/v1/chat/completions":
                return self._chat(body)
            if path == "/v1/completions":
                return self._completion(body)
            if path == "/tokenize":
                return self._tokenize(body)
            if path == "/detokenize":
                return self._detokenize(body)
            return self._error(ApiError("not found", 404, "invalid_request_error"))
        except ApiError as e:
            return self._error(e)
        except ChatFormatError as e:
            return self._error(ApiError(str(e), 400, "invalid_request_error"))
        except EngineError as e:
            return self._error(ApiError(str(e), 503, "server_error"))
        except Exception as e:  # noqa: BLE001 - never drop the connection without an answer
            traceback.print_exc()
            return self._error(ApiError(f"internal error: {e}", 500, "server_error"))

    # -- chat
    def _chat(self, req: dict):
        stream = bool(req.get("stream"))
        if req.get("n") not in (None, 1):
            raise ApiError("n > 1 is not supported by this engine (one sequence at a time)",
                           param="n")
        cancel = threading.Event()
        cid, created = _completion_id(), int(time.time())
        include_usage = bool((req.get("stream_options") or {}).get("include_usage"))
        plan = self.svc.prepare(req)            # a bad request is a 400 before the first byte
        logprobs_wanted = plan["logprobs"]
        if not stream:
            return self._chat_once(req, cancel, cid, created, logprobs_wanted, plan)
        self._sse_start()
        ok = self._sse(_chunk(self.svc.model, cid, created, {"role": "assistant"}))
        if not ok:
            cancel.set()
        content, reasoning, calls, finish = [], [], [], None
        lp_entries = []
        usage = {}
        turn = self.svc.turn(req, cancel, plan)
        try:
            for kind, value in turn:
                if kind == "usage":
                    usage = value
                elif kind == "logprob":
                    lp_entries.append(value)
                    if logprobs_wanted and not self._sse(_chunk(self.svc.model, cid, created, {},
                                                               logprobs={"content": [value]})):
                        cancel.set()
                        break
                elif kind == "reasoning":
                    reasoning.append(value)
                    ok = self._sse(_chunk(self.svc.model, cid, created,
                                          {"reasoning_content": value}))
                    if not ok:
                        cancel.set()
                        break
                elif kind == "content":
                    content.append(value)
                    ok = self._sse(_chunk(self.svc.model, cid, created, {"content": value}))
                    if not ok:
                        cancel.set()
                        break
                elif kind == "tool_call":
                    calls.append(value)
                    delta = {"tool_calls": [value.to_openai(index=len(calls) - 1)]}
                    if not self._sse(_chunk(self.svc.model, cid, created, delta)):
                        cancel.set()
                        break
                elif kind == "finish":
                    finish = "tool_calls" if calls else value
        except ApiError as e:
            self._sse({"error": {"message": str(e), "type": e.kind, "code": e.code}})
            finish = finish or "stop"
        finally:
            turn.close()
        if finish is None:
            finish = "tool_calls" if calls else "stop"
        if ok:
            self._sse(_chunk(self.svc.model, cid, created, {}, finish=finish))
            if include_usage and usage:
                self._sse({"id": cid, "object": "chat.completion.chunk", "created": created,
                           "model": self.svc.model, "choices": [], "usage": usage})
            self._sse_bytes(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _sse_bytes(self, data: bytes):
        try:
            self.wfile.write(data)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ValueError, OSError):
            pass

    def _chat_once(self, req: dict, cancel: threading.Event, cid: str, created: int,
                   logprobs_wanted: bool, plan: dict):
        content, reasoning, calls = [], [], []
        finish = None
        lp_entries = []
        usage = {}
        for kind, value in self.svc.turn(req, cancel, plan):
            if kind == "usage":
                usage = value
            elif kind == "reasoning":
                reasoning.append(value)
            elif kind == "content":
                content.append(value)
            elif kind == "tool_call":
                calls.append(value)
            elif kind == "logprob":
                lp_entries.append(value)
            elif kind == "finish":
                finish = value
        finish = finish or ("tool_calls" if calls else "stop")
        message = {"role": "assistant", "content": "".join(content)}
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        if calls:
            message["tool_calls"] = [c.to_openai() for c in calls]
            message["content"] = "".join(content) or None
            finish = "tool_calls"
        out = {"id": cid, "object": "chat.completion", "created": created, "model": self.svc.model,
               "choices": [{"index": 0, "message": message, "finish_reason": finish}],
               "usage": usage}
        if logprobs_wanted:
            out["choices"][0]["logprobs"] = {"content": lp_entries}
        self._json(out)

    # -- legacy completion
    def _completion(self, req: dict):
        prompt = req.get("prompt")
        if isinstance(prompt, list):
            prompt = "".join(p if isinstance(p, str) else str(p) for p in prompt)
        if not isinstance(prompt, str):
            raise ApiError("prompt must be a string", param="prompt")
        stream = bool(req.get("stream"))
        ids = self.svc.tok.encode(prompt, parse_special=True, add_bos=False)
        max_new = self.svc.budget(len(ids), req)
        sampling = self.svc.sampling_of(req)
        logprobs = bool(req.get("logprobs")) or req.get("top_logprobs") is not None
        cancel = threading.Event()
        cid, created = "cmpl-" + uuid.uuid4().hex[:24], int(time.time())
        self.svc.ensure_engine()
        if not stream:
            text, entries = [], []
            produced = 0
            utf8 = Utf8Stream()
            stop_tail = StopTail(req.get("stop"))
            for item in self.svc.engine.generate(ids, max_new, sampling, cancel,
                                                 stop_ids=self.svc.fmt.stop_ids, logprobs=logprobs):
                token, lp, top = item if logprobs else (item, None, None)
                produced += 1
                if logprobs:
                    entries.append(_lp_entry(self.svc.tok, token, lp, top))
                out = stop_tail.push(utf8.push_token(self.svc.tok, token))
                text.append(out)
                if stop_tail.hit:
                    break
            if not stop_tail.hit:
                text.append(stop_tail.flush())
            produced = getattr(self.svc.engine, "last", {}).get("generated", produced)
            stopped = bool(getattr(self.svc.engine, "last", {}).get("stopped"))
            finish = "stop" if stop_tail.hit or stopped or produced < max_new else "length"
            out = {"id": cid, "object": "text_completion", "created": created,
                   "model": self.svc.model,
                   "choices": [{"index": 0, "text": "".join(text), "finish_reason": finish,
                                **({"logprobs": {"tokens": entries,
                                                 "token_logprobs": [e["logprob"] for e in entries],
                                                 "top_logprobs": [e["top_logprobs"] for e in entries]}
                                    } if logprobs else {})}],
                   "usage": {"prompt_tokens": len(ids), "completion_tokens": produced,
                             "total_tokens": len(ids) + produced}}
            return self._json(out)
        self._sse_start()
        stop_tail = StopTail(req.get("stop"))
        utf8 = Utf8Stream()
        for item in self.svc.engine.generate(ids, max_new, sampling, cancel,
                                             stop_ids=self.svc.fmt.stop_ids, logprobs=logprobs):
            token = item[0] if logprobs else item
            piece = stop_tail.push(utf8.push_token(self.svc.tok, token))
            if piece and not self._sse({"id": cid, "object": "text_completion", "created": created,
                                        "model": self.svc.model,
                                        "choices": [{"index": 0, "text": piece,
                                                     "finish_reason": None}]}):
                cancel.set()
                break
            if stop_tail.hit:
                break
        tail = stop_tail.flush()
        if tail and not stop_tail.hit:
            self._sse({"id": cid, "object": "text_completion", "created": created,
                       "model": self.svc.model,
                       "choices": [{"index": 0, "text": tail, "finish_reason": None}]})
        produced = getattr(self.svc.engine, "last", {}).get("generated", 0)
        stopped = bool(getattr(self.svc.engine, "last", {}).get("stopped"))
        finish = "stop" if stop_tail.hit or stopped or produced < max_new else "length"
        self._sse({"id": cid, "object": "text_completion", "created": created,
                   "model": self.svc.model,
                   "choices": [{"index": 0, "text": "", "finish_reason": finish}]})
        self._sse_bytes(b"data: [DONE]\n\n")

    # -- tokenizer
    def _tokenize(self, body: dict):
        if "messages" in body:
            thinking = self.svc.thinking_of(body)
            try:
                rendered = self.svc.fmt.render(body["messages"], body.get("tools"),
                                               enable_thinking=thinking,
                                               tool_choice=body.get("tool_choice"))
            except ChatFormatError as e:
                raise ApiError(str(e)) from None
            return self._json({"tokens": rendered.prompt_ids, "count": len(rendered.prompt_ids),
                               "prompt": rendered.prompt})
        content = body.get("content", body.get("prompt", body.get("text")))
        if not isinstance(content, str):
            raise ApiError("content (a string) or messages is required", param="content")
        ids = self.svc.tok.encode(content, parse_special=body.get("parse_special", True),
                                  add_bos=body.get("add_bos"))
        return self._json({"tokens": ids, "count": len(ids)})

    def _detokenize(self, body: dict):
        ids = body.get("tokens", body.get("ids"))
        if not isinstance(ids, list) or not all(isinstance(i, int) for i in ids):
            raise ApiError("tokens must be a list of integer ids", param="tokens")
        return self._json({"content": self.svc.tok.decode(ids,
                                                          skip_specials=bool(body.get("skip_specials")))})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, svc: Service, api_key: str = ""):
        super().__init__(addr, handler)
        self.svc = svc
        self.api_key = api_key
