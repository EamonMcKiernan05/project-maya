# MiniCPM5 in Maya's serving layer

The native `maya-minicpm5` engine speaks token ids in, one logits row out; Python does the sampling.
This directory holds that serving layer.  It is reached through Maya's own entry point:

    python serve/server.py --config serve/minicpm5.example.json

`serve/server.py` sees `"family": "minicpm5"` and hands the config to `serve/minicpm5_serve.py`
(13 lines at the top of `main()`); every other family keeps the old path.  There is no second model
server and no llama.cpp backend.

## Files

| file | what it is |
| --- | --- |
| `minicpm5_tokenizer.py` | GGUF header reader + MiniCPM5's exact GPT-2 byte-level BPE (`tokenizer.ggml.pre = minicpm5`, `ignore_merges`), streaming UTF-8 decoder |
| `minicpm5_chat.py` | the GGUF's own Jinja chat template, thinking on/off, tools in/out, `<think>`/`<function>` stream splitter |
| `minicpm5_engine.py` | the native process, the line protocol, KV prefix reuse, and the sampler (temperature, top-k/p, min-p, penalties, logit bias, seeds, logprobs) |
| `minicpm5_api.py` | OpenAI Chat Completions + legacy Completions, stream and non-stream, `/tokenize`, `/detokenize`, `/v1/models`, `/health`, `/props` |
| `minicpm5_serve.py` | `--config` entry point, validation, signals |
| `minicpm5.example.json` | a complete config |
| `minicpm5_requirements.txt` | numpy, jinja2, regex (HTTP is stdlib `http.server`) |
| `minicpm5_chat_template.jinja` | fallback copy of the template, byte-identical to the GGUF's |

## Engine contract assumed

    maya-minicpm5 --model PATH --ctx-size N [--kv f16|q8]
    stdout: "READY\n" once loaded
    stdin : "1 2 3\n"  -> append those positions, write 130560 little-endian float32 logits
    stdin : "RESET\n"  -> clear the KV, write nothing
    EOF   : exit

`n_vocab` must equal the tokenizer's (130560); the tokenizer is read from the same GGUF the engine
is given, so the two cannot disagree.  Because the protocol can only append (no rewind), a request
whose prompt is not a prefix of the cached sequence starts with `RESET`; an identical prefix is reused.

## Model facts (from the GGUF header)

- architecture `minicpm5_moe`, 28 blocks, hidden 2048, 32 query / 2 KV heads of width 128, RoPE base 5e6
- `tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = minicpm5`, 130560 tokens, 129794 merges
- BOS 0 (`<s>`), EOS 1 (`</s>`), `<|im_start|>` 130072, `<|im_end|>` 130073
- the template is `tokenizer.chat_template` from the same file

## Features

- Chat Completions: stream/non-stream, `messages` (system/user/assistant/tool), `tools`,
  `tool_choice` (`none` / `auto` / `required` / a named function), `stop` (strings, across token
  boundaries), `max_tokens` / `max_completion_tokens`, `stream_options.include_usage`,
  `seed`, `temperature`, `top_p`, `top_k` (extension), `min_p` (extension), presence/frequency/
  repetition penalties, `logit_bias`, `logprobs` + `top_logprobs`
- thinking: `thinking`, `enable_thinking`, `chat_template_kwargs.enable_thinking`, or
  `reasoning_effort` (`none`/`off` = off, anything else = on); reasoning comes back as
  `message.reasoning_content` and `delta.reasoning_content`
- replies split into `content`, `reasoning_content` and OpenAI `tool_calls`; tool parameters are
  typed from the tool's JSON schema and CDATA values are unwrapped

## One known gap outside `serve/`

`tools/maya_quants.py:family_of()` does not yet map a MiniCPM5 config to `"minicpm5"` (it returns
`"glm"`), so `maya.py`/the dashboard would label the model as GLM.  The server does not depend on it;
the installer/catalogue owner needs one line:

    if inst.get("family") == "minicpm5" or exe.startswith("maya-minicpm5"):
        return "minicpm5"
