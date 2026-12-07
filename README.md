# structforge

[![CI](https://github.com/lunizura/structforge/actions/workflows/ci.yml/badge.svg)](https://github.com/lunizura/structforge/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-HTML5%20Inspector-38bdf8)](https://lunizura.github.io/structforge/)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)
![License MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)
![Targets](https://img.shields.io/badge/Targets-C%2B%2B20%20%7C%20C11%20%7C%20Python%20%7C%20ReClass%20%7C%20CE-A855F7?style=flat-square)
![Dependencies](https://img.shields.io/badge/Runtime%20Deps-100%25%20stdlib-14B8A6?style=flat-square)

**`structforge`** is a zero-dependency Python (`>=3.10`) binary reverse-engineering toolkit and layout-verified C++20 SDK compiler. It harvests MSVC x64 (`COL_SIG_REV1`) and ELF64 Itanium (`_ZTV`/`_ZTI`) RTTI/VTable hierarchies, recovers struct fields and pointer chains across multiple `.sfdump` heap snapshots, proves ABI & ASLR resilience via a 3-Gate Oracle (`0–100`), and compiles `#pragma once` C++20 headers with compile-time `sizeof`/`offsetof` guarantees.

**[Launch Live Interactive HTML5 Demo ->](https://lunizura.github.io/structforge/)**

<p align="center">
  <a href="https://lunizura.github.io/structforge/">
    <img src="docs/preview.png" alt="structforge Interactive HTML5 Inspector" width="100%">
  </a>
</p>

---

## Architecture

```text
  PE32+ (.dll/.exe) / ELF64                Multi-Snapshot Heap Dumps (.sfdump)
             │                                             │
             ▼                                             ▼
    [ binary_loader.py ]                         [ snapshot.py (SFMD v1) ]
             │                                             │
             ▼                                             │
    [ rtti.py: MSVC COL_SIG_REV1 / Itanium _ZTV+16 ]       │
             │                                             │
             └──────────────────────┬──────────────────────┘
                                    ▼
             [ infer.py: Type Cascade + Bounded BFS Pointer Chains ]
                                    │
                                    ▼
             [ oracle.py: 3-Gate ABI Layout, Replay & 100-Trial ASLR/Drift ]
                                    │
         ┌──────────────────┬───────┴──────────┬──────────────────┐
         ▼                  ▼                  ▼                  ▼
  [ codegen_cpp.py ] [ codegen_py.py ] [ codegen_tools.py ] [ report_html.py ]
    #pragma once       Standalone        ReClass.NET XML      Dark-Mode HTML5
    C++20 + static_    Python 3.10+      Cheat Engine .CT     Cache-Line Map
    assert + Reader    Unpacker          (Bottom-Up Offsets)  + Inline SVG
```

---

## 3-Gate Verification Oracle (`0–100`)

Every synthesized or hand-authored `SdkSpec` is scored and gated by `verify_sdk()`:

1. **Gate 1 — Strict x86-64 ABI Layout & Anti-Triviality:**
   - Contiguous, zero-gap, zero-overlap fields from `0` to `sizeof`.
   - Natural field alignment (`offset % alignment == 0`).
   - Exact struct alignment (`max(field.alignment)`) and tail-padding multiple (`size % alignment == 0`).
   - Non-padding semantic density `>= 15%`.
2. **Gate 2 — Multi-Snapshot Replay & RTTI VPtr Proof:**
   - Every `PointerChain` dereferences cleanly across all snapshots and matches `expected_values`.
   - Every `VPTR` field resolves to `image_base + vtable_rva`; every `STD_VECTOR` satisfies `begin <= end <= cap`.
3. **Gate 3 — 100-Trial Deterministic ASLR Relocation & Struct-Drift Fuzzer:**
   - Relocates `image_base` and heap regions across `100` deterministic trials (`seed = 0x5746049E`) and verifies `100%` chain + `VPTR` survival (`aslr_pass_rate == 1.0`).
   - Injects `8`/`16`-byte field shifts at `+0x08` across `50` trials and verifies differential leaf re-anchoring (`drift_reanchor_rate`).
   - Score formula: `50 * aslr_pass_rate + 25 * min(1, semantic_density / 0.50) + 25 * drift_reanchor_rate` (requires `aslr_pass_rate == 1.0` and `layout_score >= 80.0`).

---

## Installation

```bash
pip install git+https://github.com/lunizura/structforge.git
# Or install from a local clone:
pip install -e ".[dev]"
```

## CLI Quickstart

Generate the sample PE32+/ELF64 binaries and 3 heap snapshots (`examples/samples/`):

```bash
python examples/generate_demo_dumps.py
```

1. **Harvest RTTI & VTables from PE32+ or ELF64:**

```bash
structforge rtti examples/samples/game_rtti.dll
structforge rtti examples/samples/engine_rtti.elf --json
```

2. **Synthesize an `SdkSpec` via differential watches (`root_va = 0x140005000`):**

```bash
structforge synthesize \
  --snapshots examples/samples/snap_0.sfdump examples/samples/snap_1.sfdump examples/samples/snap_2.sfdump \
  --binary examples/samples/game_rtti.dll \
  --module game_rtti.dll \
  --name GameSdk \
  --watch health:f32:100.0,72.5,0.0 \
  --watch ammo:i32:30,29,0 \
  --watch is_alive:bool:true,true,false \
  -o game_sdk.json \
  --report report.html
```

3. **Verify through the 3-Gate Oracle:**

```bash
structforge verify game_sdk.json \
  --snapshots examples/samples/snap_0.sfdump examples/samples/snap_1.sfdump examples/samples/snap_2.sfdump \
  --binary examples/samples/game_rtti.dll
```

4. **Compile to C++20, C11, Python, ReClass.NET, or Cheat Engine:**

```bash
structforge compile game_sdk.json --lang cpp -o game_sdk.hpp
structforge compile game_sdk.json --lang c -o game_sdk.h
structforge compile game_sdk.json --lang python -o game_sdk.py
structforge compile game_sdk.json --lang reclass -o game_sdk.rcnet
structforge compile game_sdk.json --lang ce -o game_sdk.CT
```

5. **Generate Standalone Dark-Mode HTML5 Inspector:**

```bash
structforge inspect game_sdk.json \
  --snapshots examples/samples/snap_0.sfdump examples/samples/snap_1.sfdump examples/samples/snap_2.sfdump \
  -o report.html
```

---

## C11 Target (`--lang c`)

The C11 header mirrors the C++20 one for C codebases and FFI consumers:
`typedef struct` layouts with `_Static_assert` on `sizeof`/`_Alignof`/`offsetof`
for every field, an `sf_raw_vector_view` for `std::vector` triples, and
`read_chain_<name>(ctx, read, image_base, &out)` helpers driven by a
caller-supplied `sf_read_fn` callback (`bool` return + out-parameter instead
of templates/`std::optional`). `bool` fields are `_Bool`; `cstr_ptr` chains
yield the raw `uint64_t` pointer value.

---

## Input Limits & Hardening

Binaries, snapshots and `SdkSpec` JSON are treated as untrusted input:

- **PE/ELF:** at most 96 PE sections / 8192 ELF sections, 64 MiB per section,
  256 MiB total expanded section bytes (zero-padding and overlapping-section
  amplification are rejected), 1M symbols, 512 MiB input files.
- **Snapshots:** at most 4096 regions, 1 KiB region names, regions must fit
  the 64-bit address space; relocation never wraps past 2^64.
- **SdkSpec JSON:** strict typed decoding (every malformed spec is a clean
  `SpecValidationError`, never a traceback), at most 2048 structs / 32768
  fields / 1 MiB per struct / 32 offsets per chain, contiguous naturally
  aligned layouts, and identifiers valid in C++20, C11 *and* Python.
- **Emitters:** control characters (including terminal escapes from
  demangled names) are stripped from CLI output, XML, HTML and generated
  comments; ReClass pads are chunked into `Hex64/32/16/8` nodes instead of
  one node per byte.

---

## Development & Tests

```bash
python -m pip install -e ".[dev]"
ruff format --check .
ruff check .
pytest -v
```

---

## Related tools by lunizura

Part of a small ecosystem of free, open-source tools — if this one helped, these might too:

| Tool | What it does | Demo |
| :--- | :--- | :---: |
| [binscope](https://github.com/lunizura/binscope) | Zero-dependency binary triage: PE/ELF/Mach-O/Wasm/DEX parsing, entropy, strings, diffing, YARA-lite, HTML reports | — |
| [patchradar](https://github.com/lunizura/patchradar) | Semantic PE/ELF patch differ for spotting silent security fixes between builds | [Live](https://lunizura.github.io/patchradar/) |
| [sigforge](https://github.com/lunizura/sigforge) | Synthesises x86-64 AOB signatures that survive recompiles, with generated C++20 scanners | [Live](https://lunizura.github.io/sigforge/) |
| **structforge** | Recovers C++ class/struct layouts from RTTI, vtables and heap dumps | [Live](https://lunizura.github.io/structforge/) |
| [codecforge](https://github.com/lunizura/codecforge) | Infers unknown binary formats from samples and generates round-trip-verified codecs | [Live](https://lunizura.github.io/codecforge/) |
| [wirespec](https://github.com/lunizura/wirespec) | Reverse-engineers wire protocols from pcap captures into Wireshark/Kaitai/C++ dissectors | [Live](https://lunizura.github.io/wirespec/) |
| [dllshim](https://github.com/lunizura/dllshim) | Generates proxy DLLs and live API tracers for x64 Windows binaries | [Live](https://lunizura.github.io/dllshim/) |
| [glbdiff](https://github.com/lunizura/glbdiff) | Semantic diff and CI budget gate for glTF/GLB 3D assets | [Live](https://lunizura.github.io/glbdiff/) |

Also by lunizura: [stardew-save-studio](https://github.com/lunizura/stardew-save-studio) (in-browser Stardew Valley save editor) and [gachaforge](https://github.com/lunizura/gachaforge) (gacha pity simulator, [live](https://lunizura.github.io/gachaforge/)).
