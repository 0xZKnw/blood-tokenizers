# blood-tokenizers

A reusable, offline tokenizer package for Blood 0.0.19. It loads a strict, clearly
bounded subset of Hugging Face `tokenizer.json` BPE models (GPT-2-style byte-level
BPE and character-level BPE), encodes UTF-8 text to `u32` ids, and decodes ids back
to text, including incremental UTF-8 detokenization for streamed output. Anything
outside the supported subset is rejected with an explicit error instead of being
silently approximated.

The repository is a Blood workspace:

- `tokenizers/` — the library package and namespace `tokenizers` (no dependencies,
  no network, no FFI).
- `examples/` — a tiny CLI that loads a local `tokenizer.json`, encodes one string,
  and prints the ids, decoded text and round-trip status.
- `tools/` — maintainer-only Python scripts that regenerate the checked-in Unicode
  tables and synthetic fixtures. They are not needed to build or test.

## Quick start

Requirements: Blood 0.0.19 (`~/.blood/bin/blood`, or override `BLOOD=...`).

```sh
make check       # blood check tokenizers examples
make test        # blood test tokenizers --release (26 tests)
make test-debug  # same tests without --release
make lint        # blood lint tokenizers examples
make demo        # build examples/ and run it on tokenizers/fixtures/synthetic_gpt2.json
make clean
```

The demo accepts an optional model path and text:

```sh
./tokenizers_demo tokenizers/fixtures/synthetic_gpt2.json 'Hello, 世界! 😀'
./tokenizers_demo tokenizers/fixtures/synthetic_chars.json 'hello <|end|>world'
```

## Public API

```blood
namespace tokenizers

pub struct Error { pub message: str }

pub fn parse(json: str) -> Tokenizer fails { Error }

// Methods on Tokenizer:
pub fn Tokenizer.encode(t: Tokenizer, text: str) -> Vec<u32> fails { Error }
pub fn Tokenizer.decode(t: Tokenizer, ids: [u32]) -> str fails { Error }

// Extras:
@derive(Copy) pub struct DecodeOptions { pub skip_special: bool = false }
pub fn Tokenizer.decode_with(t: Tokenizer, ids: [u32], options: DecodeOptions) -> str fails { Error }
pub fn Tokenizer.vocab_size(t: Tokenizer) -> u64
pub fn Tokenizer.token_to_id(t: Tokenizer, token: str) -> Option<u32>
pub fn Tokenizer.id_to_token(t: Tokenizer, id: u32) -> Option<str>
pub fn Tokenizer.is_special(t: Tokenizer, id: u32) -> bool
pub fn Tokenizer.merge_rank(t: Tokenizer, left: str, right: str) -> Option<u64>

// Incremental UTF-8 detokenization for streamed output:
pub struct Decoder
pub fn Decoder.new() -> Decoder
pub fn Decoder.push(mut d: Decoder, t: Tokenizer, id: u32) -> str fails { Error }
pub fn Decoder.finish(mut d: Decoder) -> str
```

Usage from another package (add `Dep { name: "tokenizers" }` to its `deps`):

```blood
namespace demo

pub fn main() -> u8 needs { std.sys.Stdio } {
    provide { std.sys.Host } {
        try {
            let json = std.sys.Fs.read_text("tokenizers/fixtures/synthetic_gpt2.json")?
            let tok = tokenizers.parse(json)?
            let ids = tok.encode("Hello, 世界! 😀")?
            let text = tok.decode(ids)?
            std.sys.Stdio.write_out("ids: ${std.text.show(ids)}\ndecoded: $text\n")?
            0u8
        } catch {
            tokenizers.Error { message } => {
                std.sys.Stdio.eprintln("tokenizer error: $message")
                1u8
            }
            std.sys.IoError { .. } | std.Malformed { .. } => 2u8,
        }
    }
}
```

`parse` owns all parsed data; the input `json` string is not retained. `Tokenizer`
is a normal owned value passed by borrow to its methods.

## Contract

### Parsed format

`parse` accepts a single RFC 8259 JSON object (no trailing content, nesting up to
`std.json`'s depth limit of 128 levels) with these fields:

| Field | Accepted values |
|---|---|
| `version` | required, string `"1.0"` |
| `truncation`, `padding` | omitted or `null`; any object is rejected |
| `normalizer` | omitted or `null`; any normalizer object is rejected |
| `pre_tokenizer` | omitted/`null`; `{"type":"ByteLevel"}` with optional booleans `add_prefix_space` (default `false`), `trim_offsets` (default `true`, ignored because offsets are not exposed), `use_regex` (default `true`); or `{"type":"Sequence","pretokenizers":[Split, ByteLevel]}` where Split uses the exact cl100k/Llama-3 regex with `"behavior":"Isolated"`, `"invert":false` and ByteLevel has the same optional booleans and no regex split (`use_regex: false` in this stage; `true` is accepted and applies the GPT-2 regex inside each Split piece) |
| `post_processor` | omitted/`null`, or a `ByteLevel` object (validated, treated as a no-op: it changes only offsets and never token ids) |
| `decoder` | omitted/`null`, or a `ByteLevel` object with the same optional boolean fields (values are validated and ignored) |
| `added_tokens` | omitted/`null`, or an array of added-token objects |
| `model` | required BPE object (see below) |

Unknown top-level fields and unknown fields inside any of these objects are
rejected. Duplicate keys in any consumed JSON object are rejected.

`model` must be an object with `"type":"BPE"`. Its fields:

| Field | Accepted values |
|---|---|
| `type` | required, `"BPE"` |
| `vocab` | required object: token string -> unsigned integer id in `0..=4294967295`; no empty token, no duplicate token, no duplicate id |
| `merges` | required array of merge entries, ranked from index 0 upward |
| `unk_token` | `null`/omitted or a string that exists in `vocab` |
| `dropout` | `null`/omitted only |
| `continuing_subword_prefix`, `end_of_word_suffix` | `null`/omitted only |
| `fuse_unk`, `byte_fallback` | omitted or `false` only |
| `ignore_merges` | optional boolean (default `false`): when `true`, a pretokenized piece that is itself a vocabulary token is emitted directly before BPE merges |

Each merge entry is either:

- a string `"left right"` containing exactly one ASCII space with non-empty
  `left` and `right` (the legacy HF form), or
- a two-element array `["left", "right"]` (use this when a symbol contains a space).

Both symbols and their concatenation must exist in `vocab`, and a merge pair may
appear only once. Merge validation makes every BPE result decodable. For a
byte-level model, `vocab` must additionally contain all 256 byte-mapped symbols
(extras such as special tokens in `vocab` are fine).

The pre-tokenizer and decoder pairing is strict: a byte-level pre-tokenizer (`ByteLevel` or the cl100k `Sequence`) requires a `ByteLevel` decoder and vice versa. A missing/mismatched decoder is rejected
instead of decoding byte-mapped symbols literally.

`added_tokens` entries are objects with:

- `id`: required integer in `u32` range; unique among added tokens, and may be
  outside the model vocabulary;
- `content`: required non-empty string, unique among added tokens;
- `special`: optional boolean (default `false`);
- `normalized`: optional boolean (validated, has no effect because normalization is
  the identity here);
- `single_word`, `lstrip`, `rstrip`: optional booleans that must be `false` (or
  omitted).

If an added token's `content` is also in `model.vocab`, both must use the same id.
If its id is in the vocabulary, that vocabulary id must name the same content.
This keeps encoding and decoding unambiguous.

### Encoding semantics

1. **Added tokens first.** The input is scanned left to right; at each position the
   longest matching added-token `content` is taken literally (no case folding, no
   normalization). Plain segments between added tokens go through the model, and
   each added token emits its own id. Flags that would alter matching
   (`single_word`, `lstrip`, `rstrip`) are rejected at parse time.
2. **ByteLevel pre-tokenizer (standalone).**
   - For each non-empty plain segment, if `add_prefix_space` is true and the segment
     does not start with ASCII space, one ASCII space is prepended. This applies per
     plain segment (after added-token splitting), so encoding can add a space before
     the first BPE piece and after a leading added token.
   - If `use_regex` is true, the segment is split with the classic GPT-2 regex
     (leftmost-first, greedy):
     `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
     with Unicode Letter categories, Number categories, and Unicode `White_Space`.
     If `use_regex` is false, the whole segment is one piece.
3. **cl100k `Sequence` pre-tokenizer** (`Sequence(Split, ByteLevel)`; the layout used
   by LFM3-style files): the plain segment is split with the exact regex
   `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
   and `Isolated` behavior. The first contraction group is case-insensitive
   (including ASCII case and `ſ` for `s`); the rest is case-sensitive. Each Split
   piece is then handed to the ByteLevel stage independently: optional per-piece
   `add_prefix_space`, optional GPT-2 regex split when the stage sets
   `use_regex: true` (the common LFM3 setting is `false`, meaning the whole Split
   piece is one BPE unit), then byte mapping. Matches the reference cl100k pieces
   for contractions, up to three digits per number piece, punctuation with
   optional leading space and trailing CR/LF, newline runs, and whitespace runs.
4. **Byte mapping.** Every UTF-8 byte maps to exactly one Unicode scalar using the
   GPT-2 byte-to-unicode table (printable bytes 33–126, 161–172 and 174–255 map to
   themselves; the remaining 68 bytes map to `U+0100` through `U+0143`).
5. **`ignore_merges`.** After pre-tokenization and byte mapping, if the whole piece
   string is already a `vocab` token and `ignore_merges` is true, that token id is
   emitted directly before any merge is tried. Otherwise normal BPE runs.
6. **Character-level model** (`pre_tokenizer` null/omitted): the whole plain segment
   is one piece whose initial symbols are its Unicode scalar values. A scalar absent
   from `vocab` becomes the `unk_token` id when one is configured; otherwise
   `encode` fails with an error (characters are never silently dropped). With
   `unk_token` configured and `fuse_unk` false, each unknown scalar yields one unk
   id (it is not fused). `ignore_merges` also applies to the whole segment string
   before scalar splitting.
7. **BPE merges.** Repeatedly merge the adjacent symbol pair with the lowest merge
   rank; ties go to the leftmost position. A merged symbol is the concatenation of
   its two symbols. Merging stops when no adjacent pair has a rank, and the final
   symbols map to vocabulary ids. Merges are stored as packed token-id pairs, so
   merging works on `u32` ids rather than repeated strings.
8. **Errors.** `encode` fails with `Error { message }` for inputs that cannot be
   represented (for example an unknown character without `unk_token`). Tokenizer
   state is not mutated, so it remains usable after an error.

### Decoding semantics

- `decode(ids)` resolves added-token ids to their literal `content` first, otherwise
  looks up model vocabulary ids. It never drops tokens, so for supported inputs
  `decode(encode(text)) == text`.
- `decode_with(ids, DecodeOptions { skip_special: true })` drops only added tokens
  whose entry has `special: true`. Added tokens with `special: false` still decode
  literally. (HF's Python `decode` skips special tokens by default; this API's
  `decode` keeps them, so use `decode_with` when that is what you want.)
- With the **ByteLevel decoder**, model tokens are converted character by character
  back to bytes through the inverse byte table (scalars outside the table, such as
  literal characters in a non-byte special token that is in `vocab`, contribute
  their own UTF-8 bytes). Bytes accumulate across tokens, so one UTF-8 scalar may
  span several tokens. Accumulated bytes are validated as UTF-8 whenever a
  non-skipped added token interrupts the run and at the end; invalid UTF-8 fails
  with `Error` (no replacement characters are substituted by `decode`/`decode_with`).
  Skipped special tokens do not break the byte run. Use `Decoder` for streamed
  output with replacement characters.
- With **no decoder** (character-level models), model token strings and added-token
  contents are concatenated in order.
- Any id that is neither an added-token id nor a vocabulary id fails with
  `Error { message: "unknown token id ..." }`.

### Incremental decoding (streamed output)

`Decoder` is a reusable incremental UTF-8 detokenizer. It retains only an
unfinished trailing UTF-8 prefix (at most 3 bytes) between calls; it never stores
the tokenizer, token history or previously emitted text.

```blood
let d = tokenizers.Decoder.new()
let out = ""
for id in ids {
    out.push(d.push(tok, id)?)
}
out.push(d.finish())
```

- `Decoder.new()` creates an empty decoder. `decoder.push(tokenizer, id)` resolves
  one token id with the same rules as `decode` (added tokens literally, model tokens
  through the byte mapping), returns only newly completed UTF-8 text, and preserves
  an unfinished byte prefix for the next call. Complete scalars are emitted
  immediately; a token may emit nothing until later tokens complete its bytes.
- `decode`/`decode_with` reject invalid UTF-8; `Decoder` instead replaces invalid
  sequences with `U+FFFD` using the standard maximal-subpart rule (one replacement
  per ill-formed subsequence, matching `std.text.from_utf8_lossy`). An incomplete
  trailing prefix is kept until more bytes arrive or `finish` is called, so a
  multibyte scalar split across tokens is never replaced prematurely.
- Added tokens are emitted literally and interrupt the pending byte run: any
  unfinished prefix is flushed as `U+FFFD` before the added token's content, so
  bytes on opposite sides of an added token never combine.
- Unknown ids fail with `Error { message: "unknown token id ..." }` and leave the
  decoder state unchanged.
- `decoder.finish()` flushes an unfinished trailing prefix as one `U+FFFD` (or
  returns `""` if none), then resets the decoder for reuse on a new stream.
- For valid token streams (including added tokens), concatenating every `push`
  result and `finish()` equals `tokenizer.decode(ids)`. The decoder shares token
  resolution and `scalar_byte` mapping with `decode_with`.

### Explicitly unsupported (rejected by `parse` or `encode`)

- Versions other than `1.0`.
- Any non-null `truncation`, `padding` or `normalizer` (NFC/NFD/NFKC/NFKD,
  lowercase, Sequence, Replace, ...). Callers must normalize text themselves.
- Any pre-tokenizer other than `ByteLevel` or the exact
  `Sequence(Split(cl100k regex, Isolated, invert:false), ByteLevel)` layout. This
  rejects other `Sequence` layouts, every other `Split` regex, `Split` with
  `Removed`/`MergedWithPrevious`/`MergedWithNext`/`Contiguous` behavior,
  `invert: true`, missing/extra stages, `Whitespace`, `Metaspace`, `Punctuation`,
  `Digits`, etc. Note that Llama 3 / Qwen `tokenizer.json` files use a different
  Split regex from the LFM3/cl100k pattern above and are rejected explicitly.
- Any post-processor other than `null`/`ByteLevel`, including `TemplateProcessing`
  and `RobertaProcessing` (so no automatic BOS/EOS/CLS/SEP insertion).
- Any decoder other than `null`/`ByteLevel` (`WordPiece`, `Metaspace`, `BPEDecoder`,
  `Fuse`, `Sequence`, `Replace`, ...).
- Any model type other than `BPE` (`WordPiece`, `Unigram`, `WordLevel`).
- BPE `dropout`, `continuing_subword_prefix`, `end_of_word_suffix`,
  `fuse_unk: true` and `byte_fallback: true`. (`ignore_merges` `true`/`false` is
  supported.)
- Added tokens with `single_word: true`, `lstrip: true` or `rstrip: true`.
- Ambiguous legacy merge strings (not exactly one space), duplicate merges, merges
  whose symbols or concatenation are not in `vocab`, byte-level vocabularies
  missing any of the 256 byte symbols.
- Tokenizer files that are malformed JSON, have duplicate keys, non-integer or
  out-of-range ids, conflicting added-token ids/contents, or unknown configuration
  fields.
- Token offsets, type ids, attention masks, truncation, padding, incremental
  *encoding*, `tokenizer_config.json`, `special_tokens_map.json`, and downloading
  models. (Incremental *decoding* is available through `Decoder`.)

Consequences for common models: GPT-2-style `tokenizer.json` files with a
`ByteLevel` pre-tokenizer fit, and LFM3-style files using
`Sequence(Split(cl100k regex, Isolated), ByteLevel)`, `ignore_merges: true`,
null normalizer, `ByteLevel` post-processor/decoder and added tokens outside the
vocabulary fit. Files that use a different `Split` regex, an NFC normalizer, or
`TemplateProcessing` are rejected with an error naming the unsupported part.

### Unicode and algorithm notes

- Both pre-tokenizer regexes' Letter/Number classification tables and `White_Space`
  list are generated from Unicode 17.0 (`tools/gen_unicode.py`, checked-in
  `tokenizers/unicode.blood`). A given Hugging Face build may embed a different
  Unicode version, so segmentation of characters added or reclassified after the
  two versions could differ; common text matches. No normalization is performed.
- BPE per piece uses a binary heap over adjacent pairs with stale-entry validation,
  giving `O(n log n)` merges per piece instead of a quadratic scan, with the same
  lowest-rank/leftmost-tie result. Merge pairs map packed `u64` keys to packed
  `(rank, merged_id)` values.
- `parse` streams the JSON with `std.json.Pull` (single pass, zero-allocation
  scanning) and builds the vocabulary, id map and merge table directly; it never
  materializes the value tree (`decode_value_bytes`) or scans repeated `get_field`
  lookups. Field order is independent: if `merges` appears before `vocab`, the pairs
  are buffered and validated after the vocabulary is read. Invalid input never
  traps.
- Release performance measured on the local LFM3-style file (17 MB JSON, 124,893
  vocabulary entries, 293,320 merges, 140 added tokens): `parse` took about
  37–68 ms across 120 runs (typical 40–50 ms), encoding a 25 KB mixed text took
  about 3.4 ms, and decoding about 0.1 ms. No model file is shipped in this repo.

## Tests and fixtures

`make test` runs 26 release-mode tests in `tokenizers/tokenizers_tests.blood`:

- Golden id files and decode round-trips for:
  - `synthetic_gpt2.json` — 24 curated lines, plus an 80-line deterministic
    mixed-script corpus; exact ids and `decode(encode(line)) == line`.
  - `synthetic_gpt2_noregex.json` — same corpora with `use_regex: false`.
  - `synthetic_chars.json` — 9 character-level lines.
  - `synthetic_lfm3.json` — 19 lines for the cl100k `Sequence` pre-tokenizer,
    `ignore_merges: true`, ByteLevel decoder/post-processor and added tokens.
  - `synthetic_lfm3_reordered.json` — same model with reversed top-level fields and
    `merges` before `vocab`; must produce the same golden ids.
  - `synthetic_lfm3_noignore.json` — same layout with `ignore_merges: false`; golden
    ids differ where whole pieces are direct vocabulary tokens.
- Independent byte-map bijection checks for all 256 bytes and outside scalars.
- Direct GPT-2 pre-tokenizer split checks for ASCII, Unicode, contractions,
  whitespace, combining marks, emoji, CJK, RTL, etc.
- Direct cl100k Split checks for numbers (max 3 digits per piece), case-insensitive
  contractions including `ſ`, punctuation attachment, CR/LF and whitespace runs,
  plus a multi-line chat round-trip and `skip_special` decode on the LFM3 fixture.
- `ignore_merges` on/off behavior, direct whole-piece tokens, added-token
  longest-match (`<|im_start|>!`), merge ranks, leftmost ties, stale heap entries,
  Unicode round-trips (NUL, controls, ZWJ emoji, flags), invalid-UTF-8 and
  unknown-id decode errors, character-level `unk` handling, and encodings without
  `unk_token` failing instead of dropping text.
- Incremental `Decoder` behavior: multibyte emoji bytes split across pushes with
  only complete text emitted, `finish` flushing unfinished prefixes as `U+FFFD`
  and resetting for reuse, added tokens interrupting byte runs and staying literal,
  invalid-UTF-8 replacement matching `std.text.from_utf8_lossy`, unknown ids
  leaving state unchanged, and streamed output matching full `decode` on valid
  GPT-2, character-level and LFM3 fixtures.
- 71 `tokenizers/fixtures/unsupported/*.json` cases, each asserted to fail with the
  expected error substring: normalizers, truncation, padding, unsupported
  pre-tokenizers and Sequence variants (wrong regex, behavior, invert, stage count,
  stage order, missing/extra fields), TemplateProcessing, WordPiece, dropout,
  prefixes/suffixes, fuse_unk, byte_fallback, invalid `ignore_merges`, versions,
  unknown fields, duplicate ids/tokens/merges, bad ids, bad merges, missing byte
  symbols, added-token flags/conflicts, malformed JSON, trailing content, duplicate
  keys, and more.

Synthetic fixture details:

- `synthetic_gpt2.json`: ids 0–255 are the 256 byte symbols. 23 merges follow
  (assigning ids 256–278), including `"h"+"e"`, `"l"+"l"`, `"he"+"ll"`, `"hell"+"o"`,
  `"Ġ"+"world"`, a cross-boundary `"o"+"Ġ"` merge that only fires when `use_regex`
  is false, `"Ã"+"©"` (UTF-8 `é` as one token), and `"ð"+"Ł"` (a partial UTF-8
  sequence that forces multi-token byte accumulation on decode). `<|end|>` is in
  the vocabulary (id 279, special); `<|pad|>` (280, special) and `<|sep|>` (281,
  non-special) are added tokens outside the vocabulary; `<|end|>!` (282,
  non-special) tests longest-match precedence over `<|end|>`.
- `synthetic_gpt2_noregex.json`, `synthetic_gpt2_prefix.json` and
  `synthetic_gpt2_minimal.json` are variants of the same model for `use_regex:
  false`, `add_prefix_space: true`, and omitted optional fields/defaults.
- `synthetic_chars.json`: 29-token character vocabulary, mixed legacy-string and
  pair-array merges, `unk_token: "<unk>"`, added tokens `<|end|>` (special) and
  `<|sep|>`. Includes `a`/`aa`/`aaa` merges for leftmost-tie coverage.
  `synthetic_chars_nounk.json` is the same model with `unk_token: null` and omitted
  optional top-level stages.
- `synthetic_lfm3.json`: 256 byte symbols (ids 0–255), 20 byte-level merges
  (ids 256–275), four direct whole-piece tokens (`graceful`, `Bonjour`, `123`,
  byte-mapped ` Français`, ids 276–279), and five added tokens outside the
  vocabulary (`<|pad|>`, `<|im_start|>`, `<|im_end|>` special; `<|sep|>` and
  `<|im_start|>!` non-special). `synthetic_lfm3_noignore.json` flips
  `ignore_merges`; `synthetic_lfm3_reordered.json` reorders top-level and model
  fields.

The fixture inputs (`.txt` and synthetic model JSON) and golden `.ids` files were
produced by `tools/gen_fixtures.py`, an independent Python reference that uses
Python's `re` engine for the GPT-2 and cl100k patterns, `ignore_merges` direct
lookup and a naive leftmost BPE loop. Golden files are checked in; tests never
invoke Python and need no network. Regenerate fixtures with
`python3 tools/gen_fixtures.py` and Unicode tables with
`python3 tools/gen_unicode.py`. The checked-in Unicode tables were generated from
Unicode 17.0.0; regenerating them requires a Python whose bundled `unicodedata`
reports the same Unicode version.

## Data provenance and notices

- All tokenizer fixtures under `tokenizers/fixtures/` are synthetic and generated
  offline by `tools/gen_fixtures.py`. The repository ships no real Hugging Face
  model or tokenizer files, and the fixtures contain no third-party model
  vocabularies or training text. The GPT-2-style fixtures use hand-written
  vocabularies, merge lists and test strings; the GPT-2 byte-to-unicode mapping
  follows the public GPT-2 byte-level BPE convention.
- `tokenizers/unicode.blood` contains letter/number category ranges and the
  `White_Space` set derived from the Unicode Character Database, Unicode 17.0.0
  (via Python's bundled `unicodedata`). That data is distributed under the
  Unicode License V3; the required copyright and permission notice is in
  [`LICENSE-UNICODE.txt`](LICENSE-UNICODE.txt) and is also referenced in the
  generated file header.
- No license has been selected for this project's original source code. Add an
  appropriate license before publishing if one is intended; `LICENSE-UNICODE.txt`
  covers only the Unicode-derived data described above.
