# Changelog

## 0.2.0

### Added
- **C11 header target** (`structforge compile --lang c`, `codegen_c.generate_c_header`):
  `typedef struct` layouts with `_Static_assert` sizeof/`_Alignof`/`offsetof`
  guarantees, `sf_raw_vector_view`, and `read_chain_<name>` helpers driven by a
  caller-supplied `sf_read_fn` callback. Verified by compiling and running a
  generated header under `cc -std=c11 -Wall -Wextra -Werror`.

### Fixed (security / robustness audit)
- **Critical:** PE section zero-padding amplification — a ~8 KB file with 200
  sections claiming 16 MiB virtual size expanded to 3.2 GB. PE sections are
  now capped at 96, ELF sections at 8192, per-section size at 64 MiB and
  total expanded section bytes at 256 MiB (also stops ELF overlapping-section
  copy amplification); symbol count/name length and input file sizes capped.
- **High:** unbounded `SdkSpec` sizes/counts (a 2 MB pad emitted 99 MB of
  ReClass XML, one node per byte). Structs are capped at 1 MiB, counts of
  structs/fields/chains/offsets/vtables/methods are bounded, layouts must be
  contiguous and naturally aligned, and ReClass pads are chunked into
  Hex64/32/16/8 nodes.
- **High:** `SdkSpec.from_dict` leaked raw `KeyError`/`TypeError`/`ValueError`
  tracebacks through the CLI for malformed JSON. Decoding is now strict and
  typed (bool/float offsets, non-finite numbers, nested sample values and
  oversized arrays are rejected) and always raises `SpecValidationError`.
- **High:** terminal-escape / XML injection via demangled names and spec
  free-text fields. Control characters are rejected in RTTI type names and
  stripped in CLI output, ReClass/CE XML (previously not well-formed),
  HTML, and C++/C/Python comments (including backslash line-splicing).
- **Medium:** snapshot `serialize_snapshot`/`relocate_clone` raised raw
  `struct.error` on 64-bit overflow; both now validate/skip cleanly.
  Snapshot region count and name length are capped on parse.
- **Medium:** Itanium demangler crashed on >4300-digit length prefixes;
  MSVC/Itanium harvests cap COL/vtable/method counts and total slots scanned.
- **Medium:** identifiers that are Python or C11 keywords (e.g. a field named
  `lambda` or `restrict`) or collide with generated helper names
  (`RawVectorView`, `read_chain_<name>`, ...) are now rejected instead of
  emitting uncompilable code.
- CLI: invalid `--root-va`, non-UTF-8 or oversized spec files, and
  out-of-range `--trials`/`--max-depth`/`--max-span` fail cleanly.
- Oracle/inference: trial/depth/span/BFS-node bounds, empty-offset chains and
  mistyped expected values fail gates instead of crashing, failure reports
  are capped.

### Performance
- Snapshot relocation (100 trials per verification) skips all-zero 64 KiB
  chunks with a C-speed compare (roughly halves the sparse-snapshot cost;
  4 MiB zero snapshot x100 was ~9.5 s before); dense snapshots scan qwords
  via `array('Q')` with inlined range checks.

### Tests
- 13 -> 25 tests: malformed-spec battery, caps/layout validation, control-char
  stripping across all emitters, PE/ELF amplification, snapshot overflow,
  demangler guards, CLI clean errors, C11 compile-and-run, and a seeded
  mutation fuzz over PE/ELF/snapshot/spec inputs asserting only
  `StructForgeError` escapes.

## 0.1.0

- Initial release: PE32+/ELF64 RTTI harvester, multi-snapshot struct
  recovery, 3-Gate oracle, C++20/Python/ReClass/CE codegen, HTML inspector.
