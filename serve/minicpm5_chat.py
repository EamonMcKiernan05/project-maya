"""serve/minicpm5_chat.py - MiniCPM5's chat format: the model file's own Jinja template, thinking on/off,
the `# Tools` XML block, and the stream parser that takes `<think>` and `<function ...>` apart.

The template is the one inside the GGUF (`tokenizer.chat_template`), not a copy from the Hub: llama.cpp
(the engine's reference) renders that same string, so the prompt the native engine sees is the prompt the
model was published with.  `serve/minicpm5_chat_template.jinja` is a fallback for a pack whose header
carries none, and is byte-identical to openbmb/MiniCPM5-15B-A2.5B's.

Vocabulary of the format (ids from the GGUF):

    <|im_start|>role\n ... <|im_end|>\n     turns                  (130072 / 130073)
    <think>\n reasoning \n</think>\n\n       thinking, or <think>\n\n</think>\n\n when off
    <tools>\\n{json}\\n</tools>               tool definitions (OpenAI objects, one per line)
    <function name="f"><param name="x">v</param></function>   a call, CDATA for <, & or newlines
    <tool_response>...</tool_response>        results, grouped in one user turn
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[1]
FALLBACK_TEMPLATE = Path(__file__).resolve().with_name("minicpm5_chat_template.jinja")

# ids fixed by the published vocabulary; the server reads them from the GGUF tokenizer too and keeps
# these only as the documented defaults for logs and configs.
IM_START, IM_END = 130072, 130073
BOS, EOS = 0, 1
THINK_OPEN, THINK_CLOSE = 8, 9


class ChatFormatError(ValueError):
    """A request the model's template cannot render (a malformed message, an unknown role)."""


def template_source(meta: dict) -> str:
    """The template the GGUF carries, else the copy shipped beside this file."""
    src = meta.get("tokenizer.chat_template")
    if isinstance(src, str) and src.strip():
        return src
    return FALLBACK_TEMPLATE.read_text(encoding="utf-8")


def _environment() -> ImmutableSandboxedEnvironment:
    """HF's settings: trim/lstrip blocks on, `tojson` with ensure_ascii=False, `raise_exception`."""
    def raise_exception(message):
        raise ChatFormatError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent,
                          separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env


def _text_of(content) -> str:
    """OpenAI message content -> the text the template expects.  A list of parts contributes its text
    parts; images are refused by the API layer before this (this build is text only)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type") in ("text", "input_text", None):
                out.append(str(part.get("text") or ""))
        return "".join(out)
    if isinstance(content, dict) and "text" in content:
        return str(content["text"])
    return str(content)


def _arguments_dict(arguments) -> dict:
    """A tool call's arguments as a dict: OpenAI sends a JSON string, the template iterates `.items()`."""
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        s = arguments.strip()
        if not s:
            return {}
        try:
            v = json.loads(s)
        except ValueError as e:
            raise ChatFormatError(f"a tool call's arguments are not JSON: {e}") from None
        if isinstance(v, dict):
            return v
        raise ChatFormatError("a tool call's arguments must be a JSON object")
    if arguments is None:
        return {}
    raise ChatFormatError("a tool call's arguments must be a JSON object")


def _normalize_messages(messages) -> list[dict]:
    """OpenAI messages -> the form this template reads, with every field the template touches present."""
    if not isinstance(messages, list) or not messages:
        raise ChatFormatError("messages must be a non-empty list")
    out = []
    for m in messages:
        if not isinstance(m, dict):
            raise ChatFormatError("each message must be an object")
        role = m.get("role")
        if role in ("system", "developer"):
            role = "system"
        elif role not in ("user", "assistant", "tool"):
            raise ChatFormatError(f"unknown message role {role!r}")
        msg = {"role": role, "content": _text_of(m.get("content"))}
        if role == "assistant":
            rc = m.get("reasoning_content")
            if isinstance(rc, str):
                msg["reasoning_content"] = rc
            calls = m.get("tool_calls")
            if calls:
                norm = []
                for c in calls:
                    if not isinstance(c, dict):
                        raise ChatFormatError("a tool call must be an object")
                    fn = c.get("function") if isinstance(c.get("function"), dict) else c
                    name = fn.get("name") if isinstance(fn, dict) else None
                    if not isinstance(name, str) or not name:
                        raise ChatFormatError("a tool call has no function name")
                    norm.append({"function": {"name": name,
                                              "arguments": _arguments_dict(fn.get("arguments"))}})
                msg["tool_calls"] = norm
        if role == "tool":
            msg["tool_call_id"] = m.get("tool_call_id") or ""
            msg["name"] = m.get("name") or ""
        out.append(msg)
    return out


def _normalize_tools(tools) -> list[dict] | None:
    """OpenAI tools -> the objects the template's `tool | tojson` writes into <tools>."""
    if not tools:
        return None
    out = []
    for t in tools:
        if not isinstance(t, dict):
            raise ChatFormatError("each tool must be an object")
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise ChatFormatError("each tool needs a function name")
        schema = {"name": name, "description": fn.get("description") or ""}
        if isinstance(fn.get("parameters"), dict):
            schema["parameters"] = fn["parameters"]
        out.append({"type": "function", "function": schema})
    return out


def _thinking_flag(value) -> bool | None:
    """thinking on / off / the template's own default (None).  Accepts the spellings clients use."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("1", "true", "on", "yes", "thinking", "enabled", "auto"):
        return True if s != "auto" else None
    if s in ("0", "false", "off", "no", "none", "disabled", "nothink", "no_think"):
        return False
    return None


@dataclass
class Rendered:
    prompt: str
    prompt_ids: list[int]
    thinking: bool | None          # what the template was told (None: its own default)
    opens_thinking: bool           # the assistant turn leaves a <think> open
    forced_prefix: str = ""        # a tool_choice's opening, already in the prompt (the model continues it)


class ChatFormat:
    """MiniCPM5's template plus the tokenizer it renders for."""

    def __init__(self, tokenizer, source: str | None = None):
        self.tok = tokenizer
        self.source = source or FALLBACK_TEMPLATE.read_text(encoding="utf-8")
        self.env = _environment()
        try:
            self.template = self.env.from_string(self.source)
        except jinja2.TemplateError as e:
            raise ChatFormatError(f"the chat template does not parse: {e}") from None
        # The template writes `{{- bos_token }}` itself; the tokenizer must not add a second one.
        self.bos_token = tokenizer.token_text(tokenizer.bos_id) or "<s>"
        self.stop_ids = tuple(dict.fromkeys([tokenizer.eos_id, IM_END]))

    def render(self, messages, tools=None, *, enable_thinking=None, add_generation_prompt=True,
               tool_choice=None, **template_kwargs) -> Rendered:
        msgs = _normalize_messages(messages)
        thinking = _thinking_flag(enable_thinking)
        tdefs = _normalize_tools(tools)
        if tdefs and tool_choice in ("none", {"type": "none"}):
            tdefs = None
        if tool_choice in ("required",) or (isinstance(tool_choice, dict)
                                            and tool_choice.get("type") == "function"):
            if not tdefs:
                raise ChatFormatError("tool_choice asks for a call but the request has no tools")
        kwargs = {}
        if thinking is not None:
            kwargs["enable_thinking"] = thinking
        kwargs.update(template_kwargs or {})
        try:
            prompt = self.template.render(messages=msgs, tools=tdefs,
                                          add_generation_prompt=add_generation_prompt,
                                          bos_token=self.bos_token, **kwargs)
        except ChatFormatError:
            raise
        except jinja2.TemplateError as e:
            raise ChatFormatError(f"the chat template refused this request: {e}") from None
        # tool_choice required / a named function: the template has no switch, so the generation turn is
        # opened the way the model writes a call - it only has to name it or continue the XML.
        forced = None
        if tool_choice == "required":
            forced = '<function name="'
        elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            name = (tool_choice.get("function") or {}).get("name")
            if isinstance(name, str) and name:
                forced = f'<function name="{name}">'
        if forced and add_generation_prompt:
            prompt += forced
        ids = self.tok.encode(prompt, parse_special=True, add_bos=False)
        opens = bool(thinking) if thinking is not None else prompt.rstrip().endswith("<think>")
        if forced and thinking is not False and prompt.rstrip().endswith("<think>"):
            opens = False               # the forced call's prompt no longer ends in the open think
        return Rendered(prompt=prompt, prompt_ids=ids, thinking=thinking,
                        opens_thinking=bool(opens) and not forced,
                        forced_prefix=forced or "")


# --------------------------------------------------------------------------------------------- tools out
_FUNC = re.compile(r"<function\s+name\s*=\s*\"([^\"]*)\"\s*>(.*?)</function\s*>", re.S)
_FUNC_ANY = re.compile(r"<function\s+name\s*=\s*\"([^\"]*)\"\s*>(.*?)(?:</function\s*>|\Z)", re.S)
_PARAM = re.compile(r"<param\s+name\s*=\s*\"([^\"]*)\"\s*>(.*?)</param\s*>", re.S)


def _param_value(raw: str) -> str:
    raw = raw.strip("\n")
    if "<![CDATA[" in raw and "]]>" in raw:
        # the whole value may be one CDATA block, or a CDATA block inside text (a value that itself
        # contains "<![CDATA[" keeps what surrounds the block)
        return re.sub(r"<!\[CDATA\[(.*?)\]\]>", lambda m: m.group(1), raw, flags=re.S)
    return raw


def _coerce(value: str, schema: dict | None):
    """A `<param>` value in the type the tool's own JSON schema names (the XML carries no types)."""
    t = (schema or {}).get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), None)
    s = value.strip()
    try:
        if t == "integer":
            return int(s)
        if t == "number":
            return float(s)
        if t == "boolean":
            low = s.lower()
            if low in ("true", "1", "yes"):
                return True
            if low in ("false", "0", "no"):
                return False
            raise ValueError(s)
        if t in ("array", "object"):
            v = json.loads(s)
            if (t == "array" and isinstance(v, list)) or (t == "object" and isinstance(v, dict)):
                return v
            raise ValueError(s)
    except (ValueError, json.JSONDecodeError):
        pass
    return value


def _schemas(tools) -> dict:
    out = {}
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            out[fn["name"]] = (fn.get("parameters") or {}).get("properties") or {}
    return out


@dataclass
class ToolCall:
    name: str
    arguments: dict
    raw: str = ""

    def to_openai(self, index: int | None = None) -> dict:
        d = {"id": f"call_{_short_id(self.name, self.raw)}", "type": "function",
             "function": {"name": self.name,
                          "arguments": json.dumps(self.arguments, ensure_ascii=False)}}
        if index is not None:
            d["index"] = index
        return d


def _short_id(name: str, raw: str) -> str:
    import hashlib
    return hashlib.sha1((name + "\x00" + raw).encode("utf-8")).hexdigest()[:20]


def parse_tool_calls(text: str, tools=None) -> tuple[str, list[ToolCall]]:
    """The visible text before the calls, and the calls a complete answer carries."""
    props = _schemas(tools)
    calls: list[ToolCall] = []
    for m in _FUNC.finditer(text):
        name, body = m.group(1), m.group(2)
        args = {}
        for pm in _PARAM.finditer(body):
            key = pm.group(1)
            args[key] = _coerce(_param_value(pm.group(2)), (props.get(name) or {}).get(key))
        calls.append(ToolCall(name, args, m.group(0)))
    if not calls:      # a call the model left unclosed (it hit the length limit mid-XML)
        for m in _FUNC_ANY.finditer(text):
            if "</function" in text[m.start():m.end()]:
                continue
            name, body = m.group(1), m.group(2)
            args = {}
            for pm in _PARAM.finditer(body):
                key = pm.group(1)
                args[key] = _coerce(_param_value(pm.group(2)), (props.get(name) or {}).get(key))
            calls.append(ToolCall(name, args, m.group(0)))
    head = text[:text.find("<function")] if calls else text
    head = re.sub(r"</?tool_call\s*>", "", head)
    return head, calls


# --------------------------------------------------------------------------------------------- stream out
_MARKERS = ("<think>", "</think>", "<function", "</function>", "<tool_call>", "</tool_call>")
_HOLDBACK = max(len(m) for m in _MARKERS) - 1


@dataclass
class Splitter:
    """Takes the generated text apart as it arrives: reasoning, visible text, and finished tool calls.

    A partial tag is never emitted: up to len(longest marker)-1 trailing characters that could still
    become one are held until the next delta or finish().  With thinking on the answer starts inside
    `<think>` (the template opened it), so `state` starts at "reasoning".
    """
    state: str = "content"          # "reasoning" | "content" | "tool"
    buf: str = ""
    tool_buf: str = ""
    tool_name: str = ""
    nl_skip: int = 0                 # newlines to drop after a closed think block (the template's "\n\n")
    tools: list | None = None         # the request's tools (their schemas type the parsed parameters)
    events: list = field(default_factory=list)

    def feed(self, text: str) -> list[tuple[str, object]]:
        return self._run(text, final=False)

    def finish(self) -> list[tuple[str, object]]:
        out = self._run("", final=True)
        if self.state == "tool":
            head, calls = parse_tool_calls(self.tool_buf if "<function" in self.tool_buf
                                           else (f'<function name="{self.tool_name}">' + self.tool_buf),
                                           self.tools)
            if head:
                out.append(("content", head))
            out += [("tool_call", c) for c in calls]
            self.state, self.tool_buf = "content", ""
        elif self.buf:
            self._emit(out, self.buf)
            self.buf = ""
        return out

    # -- internals
    def _run(self, text: str, final: bool) -> list[tuple[str, object]]:
        out: list[tuple[str, object]] = []
        self.buf += text
        while self.buf:
            if self.state == "tool":
                end = self.buf.find("</function>")
                alt = self.buf.find("</tool_call>")
                if alt >= 0 and (end < 0 or alt < end):
                    end = alt
                if end < 0:
                    if final:
                        self.tool_buf += self.buf
                        self.buf = ""
                        return out
                    self.tool_buf += self.buf
                    self.buf = ""
                    return out
                cut = end + (len("</tool_call>") if self.buf[end:end + 12] == "</tool_call>" else len("</function>"))
                self.tool_buf += self.buf[:cut]
                self.buf = self.buf[cut:]
                head, calls = parse_tool_calls(self.tool_buf, self.tools)
                if head.strip():
                    out.append(("content", head))
                out += [("tool_call", c) for c in calls]
                self.tool_buf, self.state = "", "content"
                continue
            idx, marker = self._next_marker()
            if idx < 0:
                # no complete tag; emit all but a possible partial tag's prefix
                keep = 0 if final else self._partial_prefix()
                emit = self.buf[:len(self.buf) - keep] if keep else self.buf
                if emit:
                    self._emit(out, emit)
                self.buf = self.buf[len(self.buf) - keep:] if keep else ""
                return out
            if idx:
                self._emit(out, self.buf[:idx])
            self.buf = self.buf[idx + len(marker):]
            if marker == "<think>":
                if self.state == "reasoning":
                    pass                     # a tag the template already opened: not a second thought
                else:
                    self.state = "reasoning"
            elif marker == "</think>":
                self.state = "content"
                self.nl_skip = 2             # the template writes </think>\n\n before the answer
            elif marker in ("<function", "<tool_call>"):
                if self.state == "reasoning":
                    self.state = "content"   # a call ends the thinking; it is not part of the answer
                self.state = "tool"
                self.tool_buf = marker
            # "</function>" / "</tool_call>" without an open call: drop the stray tag
        return out

    def _emit(self, out: list, text: str) -> None:
        if self.state == "content" and self.nl_skip:
            k = 0
            while k < min(self.nl_skip, len(text)) and text[k] == "\n":
                k += 1
            self.nl_skip -= k
            text = text[k:]
        if text:
            out.append((self.state, text))

    def _next_marker(self) -> tuple[int, str]:
        best, which = -1, ""
        for m in _MARKERS:
            i = self.buf.find(m)
            if i >= 0 and (best < 0 or i < best or (i == best and len(m) > len(which))):
                best, which = i, m
        return best, which

    def _partial_prefix(self) -> int:
        """How many trailing characters could still be the start of a marker."""
        n = min(len(self.buf), _HOLDBACK)
        for k in range(n, 0, -1):
            tail = self.buf[-k:]
            if any(m.startswith(tail) for m in _MARKERS):
                return k
        return 0
