#!/usr/bin/env python3
"""Generate local test fixtures and golden files for the tokenizers package.

Everything here is synthetic and offline. The reference encoder below is an
independent Python implementation (Python's `re` for the GPT-2 pre-tokenizer and
a naive leftmost BPE loop) used only to produce golden id files; tests in Blood
never call Python.
"""
import copy
import json
import os
import random
import re
import shutil
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "tokenizers", "fixtures")
UNSUP = os.path.join(FIX, "unsupported")


def gpt2_byte_map():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2c = {b: chr(c) for b, c in zip(bs, cs)}
    c2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2c, c2b


B2C, C2B = gpt2_byte_map()


def gpt2_merges():
    pairs = [
        ("o", "\u0120"),      # crosses word boundaries only when regex splitting is disabled
        ("h", "e"),
        ("l", "l"),
        ("he", "ll"),
        ("hell", "o"),
        ("w", "o"),
        ("wo", "r"),
        ("wor", "l"),
        ("worl", "d"),
        ("\u0120", "world"),
        ("t", "he"),
        ("\u0120", "the"),
        ("a", "n"),
        ("an", "d"),
        ("\u0120", "and"),
        ("i", "s"),
        ("\u0120", "is"),
        ("\u00c3", "\u00a9"),            # UTF-8 bytes of é, as two byte symbols -> one token
        ("\u00f0", "\u0141"),            # first two bytes of 😀 (F0 9F) -> partial token
        ("\u0120", "\u00f0\u0141"),      # space + partial emoji
        ("!", "!"),
        ("1", "2"),
        ("12", "3"),
    ]
    return [(a, b) for a, b in pairs]


def build_gpt2(add_prefix_space=False, use_regex=True):
    merges = gpt2_merges()
    vocab = {}
    for b in range(256):
        vocab[B2C[b]] = b
    next_id = 256
    merged_tokens = []
    for a, b in merges:
        t = a + b
        assert t not in vocab, t
        assert t not in merged_tokens, t
        merged_tokens.append(t)
        vocab[t] = next_id
        next_id += 1
    # One added token lives in the model vocabulary (like GPT-2's <|endoftext|>).
    end_id = next_id
    vocab["<|end|>"] = end_id
    next_id += 1
    added = [
        {"id": end_id, "content": "<|end|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": next_id, "content": "<|pad|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": next_id + 1, "content": "<|sep|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True, "special": False},
        {"id": next_id + 2, "content": "<|end|>!", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True, "special": False},
    ]
    doc = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": add_prefix_space, "trim_offsets": True, "use_regex": use_regex},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [[a, b] for a, b in merges],
        },
    }
    return doc


def build_chars():
    tokens = ["<unk>", "a", "b", "c", "d", "e", "h", "l", "o", "r", "w", " ", "é", "!", "?", "ab", "abc", "he", "hel", "hell", "hello", "wo", "wor", "worl", "world", "éé", "!?", "aa", "aaa"]
    vocab = {t: i for i, t in enumerate(tokens)}
    merges = [
        "a b",
        ["ab", "c"],
        "h e",
        ["he", "l"],
        "hel l",
        ["hell", "o"],
        "w o",
        ["wo", "r"],
        "wor l",
        ["worl", "d"],
        "é é",
        "! ?",
        ["a", "a"],
        ["aa", "a"],
    ]
    for m in merges:
        a, b = m.split(" ") if isinstance(m, str) else m
        assert a in vocab and b in vocab and a + b in vocab, m
    doc = {
        "version": "1.0",
        "added_tokens": [
            {"id": 100, "content": "<|end|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 101, "content": "<|sep|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True, "special": False},
        ],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    return doc


def lfm3_merges():
    pairs = [
        ("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"),
        ("w", "o"), ("wo", "r"), ("wor", "l"), ("worl", "d"), ("\u0120", "world"),
        ("t", "he"), ("\u0120", "the"), ("a", "n"), ("an", "d"), ("\u0120", "and"),
        ("i", "s"), ("\u0120", "is"), ("\u00c3", "\u00a9"),
        ("\u00f0", "\u0141"), ("\u0120", "\u00f0\u0141"), ("!", "!"),
    ]
    return pairs


def build_lfm3(ignore_merges=True, reorder=False):
    merges = lfm3_merges()
    vocab = {B2C[b]: b for b in range(256)}
    next_id = 256
    for a, b in merges:
        t = a + b
        assert t not in vocab, t
        vocab[t] = next_id
        next_id += 1
    # Whole-piece tokens that are not produced by any merge path: these only win
    # when ignore_merges is true.
    for tok in ["graceful", "Bonjour", "123", "\u0120Fran\u00c3\u00a7ais"]:
        assert tok not in vocab, tok
        vocab[tok] = next_id
        next_id += 1
    added = [
        {"id": next_id, "content": "<|pad|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": next_id + 1, "content": "<|im_start|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": next_id + 2, "content": "<|im_end|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": next_id + 3, "content": "<|sep|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True, "special": False},
        {"id": next_id + 4, "content": "<|im_start|>!", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True, "special": False},
    ]
    model = {
        "type": "BPE",
        "dropout": None,
        "unk_token": None,
        "continuing_subword_prefix": None,
        "end_of_word_suffix": None,
        "fuse_unk": False,
        "byte_fallback": False,
        "ignore_merges": ignore_merges,
        "vocab": vocab,
        "merges": [[a, b] for a, b in merges],
    }
    if reorder:
        model = {
            "merges": model["merges"],
            "type": "BPE",
            "ignore_merges": model["ignore_merges"],
            "vocab": model["vocab"],
            "unk_token": None,
            "dropout": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
        }
    pre = {
        "type": "Sequence",
        "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": CL100K_REGEX}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        ],
    }
    doc = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": pre,
        "post_processor": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": model,
    }
    if reorder:
        doc = {
            "model": doc["model"],
            "decoder": doc["decoder"],
            "added_tokens": doc["added_tokens"],
            "pre_tokenizer": doc["pre_tokenizer"],
            "post_processor": doc["post_processor"],
            "normalizer": None,
            "padding": None,
            "truncation": None,
            "version": "1.0",
        }
    return doc


# --- Independent reference encoder ---------------------------------------

def char_class(cps):
    # Build an explicit regex character class from sorted code points/ranges.
    ranges = []
    start = prev = None
    for cp in cps:
        if prev is not None and cp == prev + 1:
            prev = cp
            continue
        if start is not None:
            ranges.append((start, prev))
        start = prev = cp
    if start is not None:
        ranges.append((start, prev))

    def esc(ch):
        return re.escape(ch)

    parts = []
    for a, b in ranges:
        if a == b:
            parts.append(esc(chr(a)))
        else:
            parts.append(esc(chr(a)) + "-" + esc(chr(b)))
    return "".join(parts)


def compile_gpt2_regex():
    letters = [cp for cp in range(0x110000) if unicodedata.category(chr(cp)).startswith("L")]
    numbers = [cp for cp in range(0x110000) if unicodedata.category(chr(cp)).startswith("N")]
    ws = [0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
    L = char_class(letters)
    N = char_class(numbers)
    S = char_class(ws)
    pat = "'s|'t|'re|'ve|'m|'ll|'d| ?[" + L + "]+| ?[" + N + "]+| ?[^" + S + L + N + "]+|[" + S + "]+(?![^" + S + "])|[" + S + "]+"
    return re.compile(pat)


GPT2_RE = compile_gpt2_regex()

CL100K_REGEX = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"


def compile_cl100k_regex():
    letters = [cp for cp in range(0x110000) if unicodedata.category(chr(cp)).startswith("L")]
    numbers = [cp for cp in range(0x110000) if unicodedata.category(chr(cp)).startswith("N")]
    ws = [0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
    L = char_class(letters)
    N = char_class(numbers)
    S = char_class(ws)
    pat = ("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n" + L + N + "]?[" + L + "]+|[" + N + "]{1,3}| ?[^" + S + L + N + "]+[\\r\\n]*|[" + S + "]*[\\r\\n]+|[" + S + "]+(?![^" + S + "])|[" + S + "]+")
    return re.compile(pat)


CL100K_RE = compile_cl100k_regex()


def ref_bpe_symbols(symbols, vocab, merges):
    syms = list(symbols)
    while len(syms) > 1:
        best_rank = None
        best_pos = None
        for i in range(len(syms) - 1):
            pair = (syms[i], syms[i + 1])
            r = merges.get(pair)
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
                best_pos = i
        if best_pos is None:
            break
        syms[best_pos:best_pos + 2] = [syms[best_pos] + syms[best_pos + 1]]
    return [vocab[s] for s in syms]


def ref_encode(text, doc, byte_level):
    model = doc["model"]
    vocab = model["vocab"]
    merges = {}
    for rank, m in enumerate(model["merges"]):
        a, b = m.split(" ") if isinstance(m, str) else m
        merges[(a, b)] = rank
    added = sorted(doc.get("added_tokens") or [], key=lambda t: -len(t["content"]))
    pre = doc.get("pre_tokenizer")
    cl100k = bool(pre and pre.get("type") == "Sequence")
    if pre and pre.get("type") == "Sequence":
        bl = pre["pretokenizers"][1]
        add_prefix_space = bool(bl.get("add_prefix_space", False))
        use_regex = bool(bl.get("use_regex", True))
    elif pre:
        add_prefix_space = bool(pre.get("add_prefix_space", False))
        use_regex = bool(pre.get("use_regex", True))
    else:
        add_prefix_space = False
        use_regex = True
    ignore_merges = bool(model.get("ignore_merges", False))
    unk = model.get("unk_token")

    def encode_byte_piece(piece, out):
        mapped = "".join(B2C[b] for b in piece.encode("utf-8"))
        if ignore_merges and mapped in vocab:
            out.append(vocab[mapped])
            return
        out.extend(ref_bpe_symbols(list(mapped), vocab, merges))

    def encode_byte_segment(seg, out):
        if not seg:
            return
        if add_prefix_space and not seg.startswith(" "):
            seg = " " + seg
        pieces = GPT2_RE.findall(seg) if use_regex else [seg]
        for piece in pieces:
            encode_byte_piece(piece, out)

    def encode_plain(seg, out):
        if not seg:
            return
        if byte_level:
            if cl100k:
                for piece in CL100K_RE.findall(seg):
                    if add_prefix_space and not piece.startswith(" "):
                        piece = " " + piece
                    inner = GPT2_RE.findall(piece) if use_regex else [piece]
                    for ip in inner:
                        encode_byte_piece(ip, out)
            else:
                encode_byte_segment(seg, out)
        else:
            if ignore_merges and seg in vocab:
                out.append(vocab[seg])
                return
            syms = []
            for ch in seg:
                if ch in vocab:
                    syms.append(ch)
                elif unk is not None:
                    syms.append(unk)
                else:
                    raise ValueError("missing char")
            out.extend(ref_bpe_symbols(syms, vocab, merges))

    out = []
    start = 0
    pos = 0
    while pos < len(text):
        best = None
        for t in added:
            c = t["content"]
            if text.startswith(c, pos):
                best = t
                break
        if best is not None:
            encode_plain(text[start:pos], out)
            out.append(best["id"])
            pos += len(best["content"])
            start = pos
        else:
            pos += 1
    encode_plain(text[start:], out)
    return out


# --- Fixture writing ------------------------------------------------------

def write_json(name, doc):
    path = os.path.join(FIX, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_golden(name, texts, ids_per_line):
    with open(os.path.join(FIX, name + ".txt"), "w", encoding="utf-8") as f:
        for t in texts:
            f.write(t + "\n")
    with open(os.path.join(FIX, name + ".ids"), "w", encoding="utf-8") as f:
        for ids in ids_per_line:
            f.write(" ".join(str(i) for i in ids) + "\n")


GPT2_TEXTS = [
    "hello world",
    "hello  world",
    "Hello, world!",
    "the quick brown fox",
    "'hello' isn't 't'",
    "we're we've we'll we'd I'm",
    "123 456.78 1,000",
    "a  b   c",
    "hello ",
    "hello   ",
    "hello, 世界! 😀",
    "café naïve",
    "emoji 😀😀 ok",
    "tab\tseparated",
    "Ω≈ç√∫˜µ≤≥÷",
    "مرحبا بالعالم",
    "a\u0301 e\u0301",
    "hello <|end|> world",
    "<|end|>",
    "a<|pad|>b<|sep|>c<|end|><|pad|>",
    "<|sep|>hello<|end|>",
    "<|end|>!",
    "<|end|>x<|end|>!",
    "123123 ! !! 123!",
]

CHARS_TEXTS = [
    "hello world",
    "abc ab a",
    "éé!",
    "<|end|>hello<|sep|>world",
    "wo",
    "aab abc aaaa aaa aaaaa",
    "!!? !?",
    "hello hello",
    "ééé",
]


LFM3_TEXTS = [
    "Hello, world!",
    "hello world",
    "Bonjour, monde !",
    "Bonjour",
    "graceful graceful",
    "graceful, hello world!",
    "Les élèves étudient l'histoire de France.",
    "Ça va très bien, merci !",
    "123 12345 0 12 1234 007",
    "I'm we're we've we'll we'd I'm 'S 'T 'RE 'VE 'M 'LL 'D 's 't 're 've 'm 'll 'd",
    "'sX 'SX 'reX 'REX 'llX 'LLX 'ſX x'ſ x'ſy 'l 'L",
    "a1b2c3 (hello) [world] {test} <tag>",
    "chat: <|im_start|>user Bonjour<|im_end|><|im_start|>assistant Salut !<|im_end|>",
    "<|sep|>graceful<|im_start|>hello<|im_end|>",
    "café naïve — 世界 😀",
    "tabs\tand  spaces ",
    "  leading",
    "punctuation: !!! ??? ...,,, ;:()[]{}<>/\\|~`@#$%^&*-_=+",
    "numbers 3.14159 -42 +7 1,000 50%",
]


def check_ascii_regex():
    ascii_re = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")
    samples = [
        "hello world", "hello  world", "Hello, world!", "the quick brown fox",
        "'hello' isn't 't'", "we're we've we'll we'd I'm", "123 456.78 1,000",
        "a  b   c", "hello ", "hello   ", "tab\tseparated", "hello\r\nworld",
        "123123 ! !! 123!", "a1b2", "  leading", "trailing  ", "'S 'T 'RE",
        "x 's y", "!!??..", "\n\n", " \t\n x",
    ]
    for s in samples:
        if GPT2_RE.findall(s) != ascii_re.findall(s):
            raise AssertionError((s, GPT2_RE.findall(s), ascii_re.findall(s)))


def main():
    if os.path.isdir(UNSUP):
        shutil.rmtree(UNSUP)
    os.makedirs(UNSUP, exist_ok=True)
    check_ascii_regex()

    gpt2 = build_gpt2()
    gpt2_noregex = build_gpt2(use_regex=False)
    gpt2_prefix = build_gpt2(add_prefix_space=True)
    chars = build_chars()
    chars_nounk = copy.deepcopy(chars)
    chars_nounk["model"]["unk_token"] = None
    # Also exercise omitted optional stages: null pre_tokenizer/decoder and null
    # normalizer/post_processor default to the same behavior.
    for k in ("normalizer", "pre_tokenizer", "post_processor", "decoder"):
        chars_nounk.pop(k, None)
    write_json("synthetic_gpt2.json", gpt2)
    write_json("synthetic_gpt2_noregex.json", gpt2_noregex)
    write_json("synthetic_gpt2_prefix.json", gpt2_prefix)
    write_json("synthetic_chars.json", chars)
    write_json("synthetic_chars_nounk.json", chars_nounk)
    lfm3 = build_lfm3(ignore_merges=True)
    lfm3_noignore = build_lfm3(ignore_merges=False)
    lfm3_reordered = build_lfm3(ignore_merges=True, reorder=True)
    write_json("synthetic_lfm3.json", lfm3)
    write_json("synthetic_lfm3_noignore.json", lfm3_noignore)
    write_json("synthetic_lfm3_reordered.json", lfm3_reordered)

    # Minimal-fields variant: defaults must match the full synthetic GPT-2 model.
    minimal = copy.deepcopy(gpt2)
    for k in ("truncation", "padding", "normalizer", "post_processor"):
        minimal.pop(k, None)
    minimal["pre_tokenizer"] = {"type": "ByteLevel"}
    minimal["decoder"] = {"type": "ByteLevel"}
    for k in ("dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix", "fuse_unk", "byte_fallback", "ignore_merges"):
        minimal["model"].pop(k, None)
    write_json("synthetic_gpt2_minimal.json", minimal)

    # Deterministic mixed-script corpus for broader byte-level coverage.
    rng = random.Random(20261223)
    alphabet = ["a", "b", "h", "e", "l", "o", "t", "w", "r", "d", "i", "s", "n", "1", "2", "3", " ",
                "!", "?", "'", ".", ",", "é", "中", "😀", "\u0301", "ß", "Ω", "\t", "\u3000", "\u00a0",
                "<|end|>", "<|pad|>", "<|sep|>", "<|end|>!", "s", "re", "ll", "ve", "m", "don", "x", "Z", "9"]
    mixed_texts = []
    while len(mixed_texts) < 80:
        n = rng.randint(1, 26)
        text = "".join(rng.choice(alphabet) for _ in range(n))
        if "\n" in text or "\r" in text or text.strip() == "":
            continue
        mixed_texts.append(text)
    mixed_ids = [ref_encode(t, gpt2, True) for t in mixed_texts]
    mixed_noregex_ids = [ref_encode(t, gpt2_noregex, True) for t in mixed_texts]
    write_golden("gpt2_mixed_golden", mixed_texts, mixed_ids)
    with open(os.path.join(FIX, "gpt2_mixed_noregex_golden.ids"), "w", encoding="utf-8") as f:
        for ids in mixed_noregex_ids:
            f.write(" ".join(str(i) for i in ids) + "\n")

    gpt2_ids = [ref_encode(t, gpt2, True) for t in GPT2_TEXTS]
    write_golden("gpt2_golden", GPT2_TEXTS, gpt2_ids)
    noregex_ids = [ref_encode(t, gpt2_noregex, True) for t in GPT2_TEXTS]
    write_golden("gpt2_noregex_golden", GPT2_TEXTS, noregex_ids)
    assert gpt2_ids != noregex_ids
    chars_ids = [ref_encode(t, chars, False) for t in CHARS_TEXTS]
    write_golden("chars_golden", CHARS_TEXTS, chars_ids)
    lfm3_ids = [ref_encode(t, lfm3, True) for t in LFM3_TEXTS]
    write_golden("lfm3_golden", LFM3_TEXTS, lfm3_ids)
    lfm3_noignore_ids = [ref_encode(t, lfm3_noignore, True) for t in LFM3_TEXTS]
    with open(os.path.join(FIX, "lfm3_noignore_golden.ids"), "w", encoding="utf-8") as f:
        for ids in lfm3_noignore_ids:
            f.write(" ".join(str(i) for i in ids) + "\n")
    assert lfm3_ids != lfm3_noignore_ids

    # --- unsupported / malformed configuration fixtures -------------------
    def put(name, doc):
        with open(os.path.join(UNSUP, name), "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
            f.write("\n")

    d = copy.deepcopy(chars); d["normalizer"] = {"type": "NFC"}; put("normalizer_nfc.json", d)
    d = copy.deepcopy(chars); d["truncation"] = {"max_length": 8, "strategy": "LongestFirst"}; put("truncation.json", d)
    d = copy.deepcopy(chars); d["padding"] = {"strategy": "BatchLongest"}; put("padding.json", d)

    d = copy.deepcopy(chars); d["pre_tokenizer"] = {"type": "Whitespace"}; put("pre_tokenizer_whitespace.json", d)
    d = copy.deepcopy(chars); d["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": []}; put("pre_tokenizer_sequence.json", d)
    # Sequence(Split, ByteLevel) variant rejections based on the supported LFM3 layout.
    d = copy.deepcopy(lfm3); d["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = "(?i:'s)|\\p{L}+"; put("sequence_wrong_regex.json", d)
    d = copy.deepcopy(lfm3); d["pre_tokenizer"]["pretokenizers"][0]["behavior"] = "Removed"; put("sequence_wrong_behavior.json", d)
    d = copy.deepcopy(lfm3); d["pre_tokenizer"]["pretokenizers"][0]["invert"] = True; put("sequence_invert.json", d)
    d = copy.deepcopy(lfm3); del d["pre_tokenizer"]["pretokenizers"][0]["behavior"]; put("sequence_missing_behavior.json", d)
    d = copy.deepcopy(lfm3); d["pre_tokenizer"]["pretokenizers"][0]["pattern"] = {}; put("sequence_missing_regex.json", d)
    d = copy.deepcopy(lfm3); d["pre_tokenizer"]["pretokenizers"][0]["pattern"] = "regex"; put("sequence_pattern_not_object.json", d)
    d = copy.deepcopy(lfm3); d["pre_tokenizer"]["pretokenizers"].append(copy.deepcopy(d["pre_tokenizer"]["pretokenizers"][1])); put("sequence_extra_stage.json", d)
    d = copy.deepcopy(lfm3); d["pre_tokenizer"]["pretokenizers"] = list(reversed(d["pre_tokenizer"]["pretokenizers"])); put("sequence_reversed.json", d)
    d = copy.deepcopy(lfm3); d["pre_tokenizer"]["pretokenizers"].pop(); put("sequence_missing_bytelevel.json", d)
    d = copy.deepcopy(lfm3); d["pre_tokenizer"]["pretokenizers"][1] = {"type": "Metaspace", "replacement": "_", "prepend_scheme": "always"}; put("sequence_bytelevel_wrong_type.json", d)
    d = copy.deepcopy(lfm3); d["pre_tokenizer"]["extra"] = True; put("sequence_unknown_field.json", d)
    d = copy.deepcopy(lfm3); del d["pre_tokenizer"]["pretokenizers"][0]["type"]; put("sequence_split_missing_type.json", d)
    d = copy.deepcopy(lfm3); d["pre_tokenizer"]["pretokenizers"][0]["extra"] = True; put("sequence_split_unknown_field.json", d)
    d = copy.deepcopy(lfm3); d["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Extra"] = "x"; put("sequence_pattern_unknown_field.json", d)
    d = copy.deepcopy(chars); d["pre_tokenizer"] = {"type": "ByteLevel", "add_prefix_space": False}; d["decoder"] = None; put("decoder_missing_for_bytelevel.json", d)
    d = copy.deepcopy(chars); d["decoder"] = {"type": "ByteLevel", "add_prefix_space": True}; put("decoder_without_bytelevel.json", d)

    d = copy.deepcopy(gpt2); d["post_processor"] = {"type": "TemplateProcessing", "single": [], "pair": [], "special_tokens": {}}; put("post_processor_template.json", d)
    d = copy.deepcopy(chars); d["decoder"] = {"type": "WordPiece", "prefix": "##", "cleanup": True}; put("decoder_wordpiece.json", d)
    d = copy.deepcopy(chars); d["model"]["type"] = "WordPiece"; put("model_wordpiece.json", d)
    d = copy.deepcopy(chars); d["model"]["type"] = "Unigram"; put("model_unigram.json", d)

    for fname, key, val, expect in [
        ("bpe_dropout.json", "dropout", {"p": 0.1}, "dropout"),
        ("bpe_continuing_prefix.json", "continuing_subword_prefix", "##", "continuing_subword_prefix"),
        ("bpe_end_suffix.json", "end_of_word_suffix", "</w>", "end_of_word_suffix"),
        ("bpe_fuse_unk.json", "fuse_unk", True, "fuse_unk"),
        ("bpe_byte_fallback.json", "byte_fallback", True, "byte_fallback"),
        ("bpe_ignore_merges_bad_type.json", "ignore_merges", "yes", "ignore_merges"),
    ]:
        d = copy.deepcopy(chars); d["model"][key] = val; put(fname, d)
    d = copy.deepcopy(lfm3); del d["model"]["vocab"]; put("lfm3_missing_vocab.json", d)
    d = copy.deepcopy(lfm3); d["model"]["merges"][0] = ["h", "missing"]; put("lfm3_bad_merge.json", d)

    d = copy.deepcopy(chars); d["version"] = "2.0"; put("bad_version.json", d)
    d = copy.deepcopy(chars); del d["version"]; put("missing_version.json", d)
    d = copy.deepcopy(chars); d["extra"] = 1; put("unknown_top_field.json", d)
    d = copy.deepcopy(chars); d["model"]["extra"] = 1; put("unknown_model_field.json", d)
    d = copy.deepcopy(chars); del d["model"]["vocab"]; put("missing_vocab.json", d)
    d = copy.deepcopy(chars); del d["model"]["merges"]; put("missing_merges.json", d)
    d = copy.deepcopy(chars); d["model"]["unk_token"] = "<missing>"; put("unk_not_in_vocab.json", d)
    d = copy.deepcopy(chars); d["model"]["vocab"]["a"] = d["model"]["vocab"]["b"]; put("duplicate_vocab_id.json", d)
    d = copy.deepcopy(chars); d["model"]["vocab"]["b"] = -1; put("negative_vocab_id.json", d)
    d = copy.deepcopy(chars); d["model"]["vocab"]["b"] = 1.5; put("fraction_vocab_id.json", d)
    d = copy.deepcopy(chars); d["model"]["vocab"]["b"] = 4294967296; put("overflow_vocab_id.json", d)
    d = copy.deepcopy(chars); d["model"]["vocab"]["b"] = "1"; put("string_vocab_id.json", d)
    d = copy.deepcopy(chars); d["model"]["vocab"][""] = 500; put("empty_vocab_token.json", d)
    d = copy.deepcopy(chars); d["model"]["merges"].append("a z"); put("merge_missing_part.json", d)
    d = copy.deepcopy(chars); d["model"]["merges"].append(["h", "a"]); put("merge_missing_result.json", d)
    d = copy.deepcopy(chars); d["model"]["merges"].append("a b"); put("duplicate_merge.json", d)
    d = copy.deepcopy(chars); d["model"]["merges"].append("a b c"); put("ambiguous_merge_string.json", d)
    d = copy.deepcopy(chars); d["model"]["merges"].append(["a", "b", "c"]); put("merge_pair_arity.json", d)
    d = copy.deepcopy(chars); d["model"]["merges"].append(["a"]); put("merge_pair_short.json", d)
    d = copy.deepcopy(chars); d["model"]["merges"].append(7); put("merge_bad_type.json", d)

    d = copy.deepcopy(gpt2); d["model"]["vocab"].pop(B2C[0x41]); put("bytelevel_missing_byte.json", d)

    d = copy.deepcopy(chars); d["added_tokens"][0]["single_word"] = True; put("added_single_word.json", d)
    d = copy.deepcopy(chars); d["added_tokens"][0]["lstrip"] = True; put("added_lstrip.json", d)
    d = copy.deepcopy(chars); d["added_tokens"][0]["rstrip"] = True; put("added_rstrip.json", d)
    d = copy.deepcopy(chars); d["added_tokens"][0]["content"] = ""; put("added_empty_content.json", d)
    d = copy.deepcopy(chars); d["added_tokens"].append({"id": 102, "content": "<|end|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False}); put("added_duplicate_content.json", d)
    d = copy.deepcopy(chars); d["added_tokens"].append({"id": 100, "content": "<|other|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False}); put("added_duplicate_id.json", d)
    d = copy.deepcopy(chars); d["added_tokens"].append({"id": 3, "content": "<|other|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False}); put("added_id_collides_vocab.json", d)
    d = copy.deepcopy(chars); d["added_tokens"].append({"id": 300, "content": "a", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False}); put("added_content_collides_vocab.json", d)
    d = copy.deepcopy(chars); d["added_tokens"][0]["extra"] = True; put("added_unknown_field.json", d)
    d = copy.deepcopy(chars); del d["added_tokens"][0]["id"]; put("added_missing_id.json", d)
    d = copy.deepcopy(chars); del d["added_tokens"][0]["content"]; put("added_missing_content.json", d)
    d = copy.deepcopy(chars); del d["model"]["vocab"]["a"]; put("merge_part_not_in_vocab.json", d)

    with open(os.path.join(UNSUP, "malformed.json"), "w", encoding="utf-8") as f:
        f.write("{\"version\": \"1.0\", \"model\": {\"type\": \"BPE\", ")
    with open(os.path.join(UNSUP, "trailing.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(chars, ensure_ascii=False, separators=(",", ":")) + " {}")
    with open(os.path.join(UNSUP, "root_array.json"), "w", encoding="utf-8") as f:
        f.write("[]\n")
    with open(os.path.join(UNSUP, "duplicate_top_field.json"), "w", encoding="utf-8") as f:
        f.write('{"version":"1.0","version":"1.0"}\n')
    # Raw duplicate vocab key.
    raw = json.dumps(chars, ensure_ascii=False, separators=(",", ":"))
    needle = '"vocab":{'
    idx = raw.index(needle) + len(needle)
    dup = raw[:idx] + '"a":' + str(chars["model"]["vocab"]["a"]) + ',' + raw[idx:]
    with open(os.path.join(UNSUP, "duplicate_vocab_token.json"), "w", encoding="utf-8") as f:
        f.write(dup + "\n")

    print("GPT-2 regex compile + ASCII checks ok")
    print("gpt2 golden lines:", len(GPT2_TEXTS), "first:", gpt2_ids[0])
    print("chars golden lines:", len(CHARS_TEXTS), "first:", chars_ids[0])
    print("lfm3 golden lines:", len(LFM3_TEXTS), "first:", lfm3_ids[0])


if __name__ == "__main__":
    main()
