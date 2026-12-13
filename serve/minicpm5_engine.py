"""serve/minicpm5_engine.py - the native `maya-minicpm5` engine, spoken to over stdin/stdout.

Contract (the engine is C++/CUDA; this file is the only place that assumes it):

    maya-minicpm5 --model /abs/model.gguf --ctx-size N [--kv f16|q8]
    stdout: "READY\\n" once loaded
    stdin : one line of space-separated decimal token ids -> append them to the KV cache and write
            exactly n_vocab little-endian float32 logits for the last position to stdout (flushed)
    stdin : "RESET\\n" clears the KV cache, writes nothing
    EOF   : the engine exits

Sampling is Python's, from the returned logits, so every OpenAI parameter (temperature, top_p, top_k,
min_p, repetition penalty, logit bias, logprobs, seeds) is exact rather than an engine flag.  The server
holds the engine for a whole request (one sequence, one GPU, as the port plan says); Maya's FIFO is this
class's `lock`.

KV reuse is prefix reuse: Maya re-sends the whole conversation on every turn, and the engine can only
append, so the longest common prefix with what is already cached is kept and only the new suffix is
evaluated.  Anything else (an edited turn, a different conversation) RESETs first.  There is no
rewind/truncate op in the protocol, so a request that diverges mid-conversation re-reads its suffix.
"""
from __future__ import annotations

import collections
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

LOGIT_BYTES_PER_TOKEN = 4
DEFAULT_N_VOCAB = 130560          # MiniCPM5-15B-A2.5B's vocabulary: exactly this many logits a line


def log_status(message):
    # The original SSH client may have closed its output pipe.
    try:
        print(message, flush=True)
    except (OSError, ValueError):
        pass


class EngineError(RuntimeError):
    """The engine died, or answered something other than the contract's logits."""


class EngineDied(EngineError):
    pass


def _now() -> float:
    return time.monotonic()


class Sampler:
    """llama.cpp-shaped sampling over one logits row: penalties, temperature, top_k, top_p, min_p.

    The return value is (token, logprob, [(id, logprob), ...]) - logprob of the chosen token and the
    top-N rows of the distribution that was actually sampled (OpenAI's `logprobs`).
    """

    def __init__(self, params: dict | None = None, seed: int | None = None):
        p = params or {}
        self.temperature = float(p.get("temperature", 1.0) or 0.0)
        self.top_p = float(p.get("top_p", 1.0) if p.get("top_p") is not None else 1.0)
        self.top_k = int(p.get("top_k", 0) or 0)
        self.min_p = float(p.get("min_p", 0.0) or 0.0)
        self.repeat_penalty = float(p.get("repeat_penalty", p.get("repetition_penalty", 1.0)) or 1.0)
        self.presence_penalty = float(p.get("presence_penalty", 0.0) or 0.0)
        self.frequency_penalty = float(p.get("frequency_penalty", 0.0) or 0.0)
        self.repeat_last_n = int(p.get("repeat_last_n", 64) or 64)
        self.logit_bias = p.get("logit_bias") or {}
        self.top_logprobs = p.get("top_logprobs")
        if seed is None:
            seed = p.get("seed")
        self.seed = seed
        self._rng = np.random.RandomState(int(seed)) if seed is not None else np.random.RandomState()
        self._recent: collections.deque = collections.deque(maxlen=max(0, self.repeat_last_n))
        self._gen_counts: dict[int, int] = {}

    def see_prompt(self, ids) -> None:
        """The prompt's tail: repetition penalty sees it, OpenAI's presence/frequency do not."""
        self._recent.extend(int(i) for i in ids)

    def see(self, token: int) -> None:
        self._recent.append(int(token))
        self._gen_counts[token] = self._gen_counts.get(token, 0) + 1

    def reset_history(self) -> None:
        self._recent.clear()
        self._gen_counts.clear()

    def _penalize(self, logits: np.ndarray) -> None:
        if self.repeat_penalty != 1.0:
            for t in set(self._recent):
                if t >= logits.shape[0]:
                    continue
                v = float(logits[t])
                logits[t] = v / self.repeat_penalty if v > 0 else v * self.repeat_penalty
        if self.presence_penalty or self.frequency_penalty:
            for t, n in self._gen_counts.items():
                if t < logits.shape[0]:
                    logits[t] -= self.presence_penalty + self.frequency_penalty * n

    def __call__(self, logits: np.ndarray) -> tuple[int, float, list[tuple[int, float]]]:
        x = np.array(logits, dtype=np.float64)              # a copy: penalties must not touch the raw row
        if self.logit_bias:
            for k, v in self.logit_bias.items():
                i = int(k)
                if 0 <= i < x.shape[0]:
                    x[i] += float(v)
        self._penalize(x)

        if self.temperature <= 0:
            token = int(np.argmax(x))
            m = float(np.max(x))
            logp = x - (m + float(np.log(np.sum(np.exp(x - m)))))
            return token, float(logp[token]), self._top_dist(logp, token)

        x = x / self.temperature
        # log-softmax once; everything below is on probabilities
        m = float(np.max(x))
        if not np.isfinite(m):
            token = int(np.argmax(logits))
            return token, 0.0, self._top(np.array(logits, dtype=np.float64), token)
        logp = x - (m + np.log(np.sum(np.exp(x - m))))
        if self.top_k and 0 < self.top_k < logp.shape[0]:
            cut = np.partition(logp, -self.top_k)[-self.top_k]
            logp[logp < cut] = -np.inf
        if 0.0 < self.top_p < 1.0:
            order = np.argsort(-logp)
            p = np.exp(logp[order])
            cum = np.cumsum(p)
            # keep the shortest prefix whose mass reaches top_p, and always at least one token
            keep = int(np.searchsorted(cum, self.top_p, side="left")) + 1
            keep = max(1, min(keep, order.shape[0]))
            drop = order[keep:]
            logp[drop] = -np.inf
        if self.min_p > 0.0:
            top = float(np.max(logp))
            logp[logp < top + np.log(self.min_p)] = -np.inf

        p = np.exp(logp - np.max(logp))
        total = float(np.sum(p))
        if not np.isfinite(total) or total <= 0:
            token = int(np.argmax(logits))
            return token, 0.0, self._top(np.array(logits, dtype=np.float64), token)
        # normalise in log space too, so the chosen token's logprob and the top rows agree exactly
        logp = logp - float(np.log(total)) - float(np.max(logp))
        p = p / total
        token = int(self._rng.choice(p.shape[0], p=p))
        return token, float(logp[token]), self._top_dist(logp, token)

    # -- logprobs
    def _top(self, logits: np.ndarray, chosen: int) -> list[tuple[int, float]]:
        n = self.top_logprobs or 0
        if not n:
            return []
        order = np.argsort(-logits)[:n]
        return [(int(i), float(logits[i])) for i in order]

    def _top_dist(self, logp: np.ndarray, chosen: int) -> list[tuple[int, float]]:
        n = self.top_logprobs or 0
        if not n:
            return []
        order = np.argsort(-logp)[:n]
        return [(int(i), float(logp[i])) for i in order]


def common_prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class MiniCPM5Engine:
    """One resident `maya-minicpm5` process, one sequence at a time.

    `generate()` is Maya's engine boundary: prompt ids in, sampled ids out.  It holds `lock` for the
    whole answer so two requests can never interleave lines; the HTTP layer waits on the same lock.
    """

    def __init__(self, exe: str, model: str, *, context: int = 8192, kv: str = "f16",
                 n_vocab: int = DEFAULT_N_VOCAB, extra_args: list[str] | None = None,
                 log_path: str | None = None, load_timeout: float = 1800.0, env: dict | None = None):
        self.exe = exe
        self.model = model
        self.context = int(context)
        self.kv = kv or ""
        self.n_vocab = int(n_vocab)
        self.extra_args = list(extra_args or [])
        self.load_timeout = float(load_timeout)
        self.env = env
        self.lock = threading.RLock()
        self.last: dict = {}
        self.info: dict = {}
        self.cached: list[int] = []          # exactly what the engine's KV holds (prompt + generated)
        self._dirty = False                  # a failed row: the cache no longer describes the KV
        self._proc: subprocess.Popen | None = None
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        self._log = open(log_path, "ab", buffering=0) if log_path else None
        self._stderr_thread: threading.Thread | None = None
        self._start()

    # ------------------------------------------------------------------ process
    def _command(self) -> list[str]:
        cmd = [self.exe, "--model", self.model, "--ctx-size", str(self.context)]
        if self.kv:
            cmd += ["--kv", str(self.kv)]
        return cmd + self.extra_args

    def _start(self) -> None:
        cmd = self._command()
        log_status(f"[maya] starting the MiniCPM5 engine: {' '.join(cmd)}")
        try:
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, bufsize=0, env=self.env)
        except OSError as e:
            raise EngineError(f"cannot start {self.exe}: {e}") from None
        self._stderr_thread = threading.Thread(target=self._pump_stderr, args=(self._proc,), daemon=True)
        self._stderr_thread.start()
        t0 = _now()
        ready = False
        while True:
            if self._proc.poll() is not None:
                raise EngineError(f"the engine exited during load (status {self._proc.returncode}); "
                                  "see the engine log")
            line = self._proc.stdout.readline()
            if not line:
                raise EngineError("the engine closed its stdout before READY")
            text = line.decode("utf-8", "replace").strip()
            if text.startswith("READY"):
                f = text.split()
                if len(f) > 1 and f[1].isdigit():
                    reported = int(f[1])
                    if reported != self.n_vocab:
                        raise EngineError(f"the engine reports {reported} logits a token; the tokenizer has "
                                          f"{self.n_vocab}")
                self.info["version"] = next((x[8:] for x in f[1:] if x.startswith("version=")), None)
                ready = True
                break
            if text:
                log_status(f"[maya-minicpm5] {text}")
            if _now() - t0 > self.load_timeout:
                self.close(kill=True)
                raise EngineError(f"the engine did not say READY in {self.load_timeout:.0f}s")
        if ready:
            self.info.update({"exe": self.exe, "model": self.model, "context": self.context,
                              "kv": self.kv, "n_vocab": self.n_vocab,
                              "load_s": round(_now() - t0, 1)})
            log_status("[maya] MiniCPM5 engine ready ("
                  + ", ".join(f"{k}={v}" for k, v in self.info.items() if v is not None) + ")")

    def _pump_stderr(self, proc) -> None:
        for line in proc.stderr:
            if self._log is not None:
                self._log.write(line)
            else:
                try:
                    sys.stderr.write(line.decode("utf-8", "replace"))
                    sys.stderr.flush()
                except (ValueError, OSError):
                    pass

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def close(self, kill: bool = False) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if not kill:
                proc.stdin.close()            # EOF: the engine exits by itself
            proc.wait(timeout=30 if not kill else 5)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            try:
                proc.kill()
                proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if self._log is not None:
            self._log.close()
            self._log = None

    # ------------------------------------------------------------------ io
    def _write(self, line: str) -> None:
        if not self.alive():
            raise EngineDied("the engine is not running")
        try:
            self._proc.stdin.write(line.encode("ascii") + b"\n")
            self._proc.stdin.flush()
        except (OSError, ValueError) as e:
            raise EngineDied(f"the engine's stdin closed: {e}") from None

    def _read_logits(self) -> np.ndarray:
        want = self.n_vocab * LOGIT_BYTES_PER_TOKEN
        chunks = []
        got = 0
        while got < want:
            chunk = self._proc.stdout.read(want - got)
            if not chunk:
                raise EngineDied("the engine closed its stdout mid-row (it died?)")
            chunks.append(chunk)
            got += len(chunk)
        row = np.frombuffer(b"".join(chunks), dtype="<f4")
        if row.shape[0] != self.n_vocab:
            raise EngineError(f"the engine wrote {row.shape[0]} logits, expected {self.n_vocab}")
        if not np.all(np.isfinite(row)):
            # a NaN row would make every sampler produce garbage; say so instead of emitting it
            raise EngineError("the engine's logits contain NaN/Inf")
        return row

    def _evaluate(self, ids: list[int]) -> np.ndarray:
        if not ids:
            raise EngineError("no token ids to evaluate")
        try:
            self._write(" ".join(str(int(i)) for i in ids))
            row = self._read_logits()
        except BaseException:
            # the line may have been written and the KV advanced without a row we accepted: the
            # cache and the engine now disagree, so the next request starts from an empty KV
            self._dirty = True
            raise
        return row

    def reset(self) -> None:
        """Clear the engine's KV without a logits row."""
        self._write("RESET")
        self.cached = []
        self._dirty = False

    def prefill(self, ids: list[int]) -> np.ndarray:
        """Make `ids` the engine's cached sequence and return the last position's logits."""
        ids = [int(i) for i in ids]
        if len(ids) > self.context:
            raise EngineError(f"the prompt is {len(ids)} tokens; the engine's context is {self.context}")
        if self._dirty:
            self.reset()
        keep = common_prefix(self.cached, ids)
        if keep < len(self.cached):
            self.reset()
            keep = 0
        tail = ids[keep:]
        if not tail:
            # the prompt is exactly what the cache holds: there is no logits row for "nothing new",
            # and the protocol has no rewind, so read it again from an empty cache
            self.reset()
            keep, tail = 0, ids
        t0 = _now()
        row = self._evaluate(tail)
        self.cached = ids
        self.last = {"prompt_ms": (_now() - t0) * 1000, "prompt_tokens": len(tail),
                     "reused": keep, "prompt_total": len(ids)}
        return row

    # ------------------------------------------------------------------ generation
    def generate(self, prompt_ids: list[int], max_new: int, sampling: dict | None = None,
                 cancel: threading.Event | None = None, *, stop_ids: tuple[int, ...] = (),
                 logprobs: bool = False):
        """Maya's engine boundary: yield sampled token ids for this prompt.

        Every evaluation writes one line and reads one row, so a cancelled request still drains its
        row before giving the engine back - the next request's lines can never be read as this one's.
        """
        cancel = cancel or threading.Event()
        stop = set(stop_ids)
        with self.lock:
            row = self.prefill(prompt_ids)
            sampler = Sampler(sampling, seed=(sampling or {}).get("seed"))
            if not logprobs:
                sampler.top_logprobs = None
            sampler.see_prompt(prompt_ids)
            t_start = _now()
            produced = 0
            self.last.update({"generated": 0, "decode_ms": 0.0, "stopped": False})
            while produced < max_new:
                if cancel.is_set():
                    break
                token, lp, top = sampler(row)
                if token in stop:
                    self.last["stopped"] = True
                    break
                produced += 1
                sampler.see(token)
                self.last.update({"generated": produced})
                yield (token, lp, top) if logprobs else token
                if produced >= max_new:
                    break
                row = self._evaluate([token])      # one more KV position, one more row
                self.cached.append(token)          # (only after it really is in the KV)
                self.last["decode_ms"] = (_now() - t_start) * 1000
            self.last.update({"generated": produced, "decode_ms": (_now() - t_start) * 1000})
