"""serve/minicpm5_tokenizer.py - MiniCPM5's own tokenizer, read from the GGUF header.

MiniCPM5's vocabulary is GPT-2 byte-level BPE with `tokenizer.ggml.pre = "minicpm5"`: two pre-tokenizer
splits (digit runs of 1-3 first, then the GPT-2 split with MiniCPM5's own case-insensitive contraction
group) followed by byte encoding and merges, and llama.cpp's `ignore_merges` rule for this pre type (a
whole pre-token that is in the vocabulary is one token, without asking the merges).

No tokenizer.json, no `tokenizers`/`transformers` package and no network: the vocabulary, merges, special
token ids and the chat template all come out of the model file the engine loads, so the server and the
engine can never disagree about which file they are serving.
"""
from __future__ import annotations

import struct
from typing import Iterable

import regex  # \p{L} / \p{N} with PCRE semantics (the Rust regex the tokenizers library uses)

GGUF_MAGIC = 0x46554747
# ggml_type values only matter here for naming a tensor; the tokenizer never touches tensor data.
_META_FIXED = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
               6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}
_META_STRING, _META_ARRAY = 8, 9

TOKEN_TYPE_NORMAL = 1
TOKEN_TYPE_UNKNOWN = 2
TOKEN_TYPE_CONTROL = 3
TOKEN_TYPE_USER_DEFINED = 4
TOKEN_TYPE_UNUSED = 5
TOKEN_TYPE_BYTE = 6


class GgufError(ValueError):
    """The file is not a GGUF v3 file this reader understands."""


def read_metadata(path: str):
    """(metadata, version) from a GGUF v3 header.  Tensor data is never read: the caller passes the path of
    the model the engine loads, and only its header is needed."""
    meta: dict = {}
    with open(path, "rb") as fh:
        magic = struct.unpack("<I", fh.read(4))[0]
        if magic != GGUF_MAGIC:
            raise GgufError(f"{path}: not a GGUF file (magic {magic:#x})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
        if version != 3:
            raise GgufError(f"{path}: GGUF v{version}; this reader handles v3")

        def string():
            (n,) = struct.unpack("<Q", fh.read(8))
            b = fh.read(n)
            if len(b) != n:
                raise GgufError(f"{path}: the header ends inside a string")
            return b.decode("utf-8", "replace")

        def value():
            (t,) = struct.unpack("<I", fh.read(4))
            if t == _META_STRING:
                return string()
            if t == _META_ARRAY:
                (et,) = struct.unpack("<I", fh.read(4))
                (count,) = struct.unpack("<Q", fh.read(8))
                if et == _META_STRING:
                    return [string() for _ in range(count)]
                fmt, size = _META_FIXED[et]
                raw = fh.read(size * count)
                if len(raw) != size * count:
                    raise GgufError(f"{path}: the header ends inside an array")
                return list(struct.unpack(f"<{count}{fmt}", raw))
            fmt, size = _META_FIXED[t]
            return struct.unpack(f"<{fmt}", fh.read(size))[0]

        for _ in range(n_kv):
            key = string()          # (Python evaluates an assignment's right side before its target:
            meta[key] = value()     #  `meta[string()] = value()` would read the value first and drift)
        # The tensor directory follows the metadata; it is skipped over (names/shapes are the loader's
        # business, not the tokenizer's), but its strings still have to be walked to stay in sync.
        for _ in range(n_tensors):
            string()
            (n_dims,) = struct.unpack("<I", fh.read(4))
            fh.read(8 * n_dims + 12)
    return meta, version


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte <-> printable-unicode table (the same one llama.cpp and HF's ByteLevel use)."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1))
          + list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_ENCODER = bytes_to_unicode()
BYTE_DECODER = {v: k for k, v in BYTE_ENCODER.items()}

# tokenizer.ggml.pre = "minicpm5" (llama.cpp llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_MINICPM5: two splits,
# applied in this order; each match is kept - the tokenizers library's Split(..., "Isolated")).
_PRE_SPLITS = (
    regex.compile(r"\p{N}{1,3}"),
    regex.compile(r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
                  r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*"
                  r"|\s*[\r\n]+|\s+(?!\S)|\s+"),
)

# What the HTTP layer must never render as visible text: the turn markers a chat template writes.
CHAT_MARKERS = ("<|im_start|>", "<|im_end|>", "<|im_sep|>", "<s>", "</s>", "<|endoftext|>")


class Tokenizer:
    """MiniCPM5's GPT-2 byte-level BPE over the GGUF's own vocabulary.

    `encode()` is the llama.cpp/exact path: specials are matched literally when `parse_special` is on
    (the chat template writes `<s>`, `<|im_start|>`, `<think>` and the tool tags as text), and every other
    span goes through the pre-tokenizer, `ignore_merges` and the merges.
    """

    def __init__(self, tokens: list[str], token_types: list[int] | None, merges: list[str], *,
                 bos_id: int = 0, eos_id: int = 1, unk_id: int | None = None, add_bos: bool = False):
        self.tokens = list(tokens)
        self.types = list(token_types) if token_types else [TOKEN_TYPE_NORMAL] * len(tokens)
        if len(self.types) != len(self.tokens):
            raise GgufError("token_type and tokens differ in length")
        self.vocab = {tok: i for i, tok in enumerate(self.tokens)}
        # first occurrence wins, as in llama.cpp's token_to_id map
        self.merges: dict[tuple[str, str], int] = {}
        for rank, merge in enumerate(merges):
            first, sep, second = merge.rpartition(" ")
            if not sep:
                continue
            self.merges.setdefault((first, second), rank)
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.unk_id = unk_id if unk_id is not None and unk_id >= 0 else None
        self.add_bos = add_bos
        self.n_vocab = len(self.tokens)
        # Specials, longest first: HF's AddedToken matching is leftmost-longest, and MiniCPM5's set has
        # overlapping spellings (`<tool_call>` vs `<tool_response>`, `<function` vs `</function>`).
        specials = sorted(((t, i) for i, t in enumerate(self.tokens) if self.is_special_id(i)),
                          key=lambda p: -len(p[0]))
        self.specials = specials
        self._special_re = (regex.compile("|".join(regex.escape(t) for t, _ in specials))
                            if specials else None)
        self._special_ids = {i for _, i in specials}
        self._cache: dict[str, tuple[int, ...]] = {}
        self._cache_cap = 200_000

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_gguf(cls, path: str) -> "Tokenizer":
        meta, _ = read_metadata(path)
        arch = meta.get("general.architecture")
        if arch != "minicpm5_moe":
            raise GgufError(f"{path}: general.architecture is {arch!r}, expected 'minicpm5_moe'")
        model = meta.get("tokenizer.ggml.model")
        if model != "gpt2":
            raise GgufError(f"{path}: tokenizer.ggml.model is {model!r}, expected 'gpt2' (BPE)")
        pre = meta.get("tokenizer.ggml.pre")
        if pre != "minicpm5":
            raise GgufError(f"{path}: tokenizer.ggml.pre is {pre!r}, expected 'minicpm5'")
        tokens = meta.get("tokenizer.ggml.tokens")
        merges = meta.get("tokenizer.ggml.merges")
        if not isinstance(tokens, list) or not isinstance(merges, list):
            raise GgufError(f"{path}: the GGUF has no tokenizer.ggml.tokens / merges")
        types = meta.get("tokenizer.ggml.token_type")
        return cls(tokens, types if isinstance(types, list) else None, merges,
                   bos_id=int(meta.get("tokenizer.ggml.bos_token_id", 0)),
                   eos_id=int(meta.get("tokenizer.ggml.eos_token_id", 1)),
                   unk_id=meta.get("tokenizer.ggml.unknown_token_id"),
                   add_bos=bool(meta.get("tokenizer.ggml.add_bos_token", False)))

    @classmethod
    def from_metadata(cls, meta: dict) -> "Tokenizer":
        return cls(meta["tokenizer.ggml.tokens"], meta.get("tokenizer.ggml.token_type"),
                   meta["tokenizer.ggml.merges"],
                   bos_id=int(meta.get("tokenizer.ggml.bos_token_id", 0)),
                   eos_id=int(meta.get("tokenizer.ggml.eos_token_id", 1)),
                   unk_id=meta.get("tokenizer.ggml.unknown_token_id"),
                   add_bos=bool(meta.get("tokenizer.ggml.add_bos_token", False)))

    # ------------------------------------------------------------------ facts
    def is_special_id(self, i: int) -> bool:
        return self.types[i] in (TOKEN_TYPE_CONTROL, TOKEN_TYPE_USER_DEFINED)

    def is_special(self, token_id: int) -> bool:
        return 0 <= token_id < self.n_vocab and self.is_special_id(token_id)

    def token_text(self, token_id: int) -> str:
        return self.tokens[token_id] if 0 <= token_id < self.n_vocab else ""

    def token_bytes(self, token_id: int) -> bytes:
        """A token's bytes: the byte-level inverse of its vocabulary spelling.  Specials spell
        themselves (`<|im_end|>` -> those ASCII bytes), ordinary tokens give their UTF-8 bytes."""
        text = self.token_text(token_id)
        try:
            return bytes(BYTE_DECODER[ch] for ch in text)
        except KeyError:                    # (a spelling outside the byte table: keep its text)
            return text.encode("utf-8")

    # ------------------------------------------------------------------ encode
    def _symbols(self, word: str) -> list[str]:
        """Byte-encode a pre-tokenized span into byte-unicode symbols (one per UTF-8 byte)."""
        return [BYTE_ENCODER[b] for b in word.encode("utf-8")]

    def _bpe(self, word: str) -> tuple[int, ...]:
        """Merge a byte-encoded span.  `ignore_merges` (llama.cpp's rule for this pre type) first: a
        span that is itself a vocabulary entry is one token, without consulting the merges."""
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        direct = self.vocab.get(word)
        if direct is not None:
            out: tuple[int, ...] = (direct,)
        else:
            syms = list(word)
            if not syms:
                out = ()
            else:
                while len(syms) > 1:
                    best, best_rank = None, None
                    for i in range(len(syms) - 1):
                        rank = self.merges.get((syms[i], syms[i + 1]))
                        if rank is not None and (best_rank is None or rank < best_rank):
                            best, best_rank = i, rank
                    if best is None:
                        break
                    merged = syms[best] + syms[best + 1]
                    syms[best:best + 2] = [merged]
                ids = []
                for sym in syms:
                    i = self.vocab.get(sym)
                    if i is not None:
                        ids.append(i)
                        continue
                    # A byte with no entry of its own (a malformed vocabulary): keep it as UNK rather
                    # than dropping text silently.
                    if self.unk_id is None:
                        raise GgufError(f"the vocabulary has no token for {sym!r}")
                    ids.append(self.unk_id)
                out = tuple(ids)
        if len(self._cache) >= self._cache_cap:
            self._cache.clear()
        self._cache[word] = out
        return out

    def encode(self, text: str, *, parse_special: bool = True, add_bos: bool | None = None) -> list[int]:
        if not text:
            ids: list[int] = []
        else:
            ids = []
            pos = 0
            if parse_special and self._special_re is not None:
                for m in self._special_re.finditer(text):
                    if m.start() > pos:
                        ids += self._plain(text[pos:m.start()])
                    ids.append(self.vocab[m.group(0)])
                    pos = m.end()
            if pos < len(text):
                ids += self._plain(text[pos:])
        if add_bos is None:
            add_bos = self.add_bos
        if add_bos and (not ids or ids[0] != self.bos_id):
            ids = [self.bos_id] + ids
        return ids

    def _plain(self, text: str) -> list[int]:
        """Non-special text: the two pre-tokenizer splits, byte encoding, then BPE per span."""
        out: list[int] = []
        for piece in _split_isolated(_PRE_SPLITS[0], text):
            for word in _split_isolated(_PRE_SPLITS[1], piece):
                out += self._bpe("".join(self._symbols(word)))
        return out

    # ------------------------------------------------------------------ decode
    def decode(self, ids: Iterable[int], *, skip_specials: bool = False) -> str:
        buf = bytearray()
        for i in ids:
            if skip_specials and self.is_special(i):
                continue
            buf += self.token_bytes(i)
        return buf.decode("utf-8", "replace")


def _split_isolated(pattern, text: str) -> list[str]:
    """regex.Split(..., behavior="isolated"): every match is kept, in order, with the gaps between."""
    out: list[str] = []
    last = 0
    for m in pattern.finditer(text):
        if m.start() > last:
            out.append(text[last:m.start()])
        if m.end() > m.start():
            out.append(m.group(0))
        last = m.end()
    if last < len(text):
        out.append(text[last:])
    return out


class Utf8Stream:
    """Incremental detokenization for streams: a token's bytes may end inside a UTF-8 character, so the
    bytes are buffered and decoded only once a character is complete (never emit U+FFFD for a half one)."""

    def __init__(self):
        import codecs
        self._dec = codecs.getincrementaldecoder("utf-8")("strict")
        self._buf = bytearray()

    def push(self, data: bytes) -> str:
        self._buf += data
        out = []
        while self._buf:
            try:
                out.append(self._dec.decode(bytes(self._buf)))
                self._buf.clear()
                break
            except UnicodeDecodeError as e:
                if e.end >= len(self._buf):
                    # an incomplete character: keep the valid prefix, wait for the rest
                    head = bytes(self._buf[:e.start])
                    self._buf = self._buf[e.start:]
                    if head:
                        out.append(head.decode("utf-8", "replace"))
                    break
                out.append(bytes(self._buf[:e.end]).decode("utf-8", "replace"))
                del self._buf[:e.end]
        return "".join(out)

    def flush(self) -> str:
        tail = self._buf.decode("utf-8", "replace")
        self._buf.clear()
        return tail

    def push_token(self, tokenizer: Tokenizer, token_id: int) -> str:
        return self.push(tokenizer.token_bytes(token_id))
