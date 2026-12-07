from __future__ import annotations

import json
import random
import shutil
import struct
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from structforge.binary_loader import load_binary
from structforge.cli import main as cli_main
from structforge.codegen_c import generate_c_header
from structforge.codegen_cpp import generate_cpp_header
from structforge.codegen_py import generate_python_sdk
from structforge.codegen_tools import generate_cheat_engine_xml, generate_reclass_xml
from structforge.errors import (
    BinaryFormatError,
    InferenceError,
    SnapshotFormatError,
    SpecValidationError,
    StructForgeError,
)
from structforge.infer import WatchSpec, infer_struct, synthesize_sdk
from structforge.models import FieldKind, PointerChain, SdkSpec, StructDef, StructField
from structforge.oracle import verify_sdk
from structforge.report_html import generate_html_report
from structforge.rtti import demangle_itanium_type, demangle_msvc_rtti, harvest_rtti
from structforge.snapshot import HeapSnapshot, MemoryRegion, parse_snapshot, serialize_snapshot
from structforge.synthetic_fixtures import make_demo_suite


def _minimal_spec(**overrides: object) -> dict:
    spec: dict = {
        "name": "S",
        "structs": [
            {
                "name": "A",
                "size": 4,
                "alignment": 4,
                "fields": [{"name": "x", "offset": 0, "size": 4, "kind": "i32"}],
            }
        ],
    }
    spec.update(overrides)
    return spec


def test_from_dict_malformed_inputs_raise_spec_validation_error() -> None:
    bad_payloads = [
        {"name": "S", "structs": [{"name": "A"}]},  # missing keys
        _minimal_spec(structs="abc"),
        _minimal_spec(structs=5),
        _minimal_spec(structs=[{"name": "A", "size": 4, "alignment": 4, "fields": "x"}]),
        _minimal_spec(
            structs=[
                {
                    "name": "A",
                    "size": 4,
                    "alignment": 4,
                    "fields": [{"name": "x", "offset": 0, "size": 4, "kind": "nope"}],
                }
            ]
        ),
        _minimal_spec(
            structs=[
                {
                    "name": "A",
                    "size": 4,
                    "alignment": 4,
                    "fields": [{"name": "x", "offset": "zz", "size": 4, "kind": "i32"}],
                }
            ]
        ),
        _minimal_spec(
            structs=[
                {
                    "name": "A",
                    "size": 4,
                    "alignment": 4,
                    "fields": [{"name": "x", "offset": True, "size": 4, "kind": "i32"}],
                }
            ]
        ),
        _minimal_spec(
            structs=[
                {
                    "name": "A",
                    "size": 4,
                    "alignment": 4,
                    "fields": [{"name": "x", "offset": 0.9, "size": 4, "kind": "i32"}],
                }
            ]
        ),
        _minimal_spec(layout_score="nan"),
        _minimal_spec(layout_score=float("inf")),
        _minimal_spec(module_name=123),
        _minimal_spec(pointer_chains=[{"name": "c", "root_rva": 0, "field_kind": "i32"}]),
        _minimal_spec(
            pointer_chains=[
                {
                    "name": "c",
                    "root_rva": 0,
                    "offsets": [0],
                    "field_kind": "i32",
                    "expected_values": [{"nested": 1}],
                }
            ]
        ),
        ["not", "an", "object"],
        None,
    ]
    for payload in bad_payloads:
        with pytest.raises(SpecValidationError):
            SdkSpec.from_dict(payload)  # type: ignore[arg-type]
    with pytest.raises(SpecValidationError):
        SdkSpec.from_json('{"name": "S", "layout_score": NaN, "structs": []}')
    with pytest.raises(SpecValidationError):
        SdkSpec.from_json("{not json")


def test_validate_spec_caps_and_layout() -> None:
    # Huge struct / pad (ReClass one-node-per-byte DoS vector)
    with pytest.raises(SpecValidationError):
        SdkSpec.from_dict(
            _minimal_spec(
                structs=[
                    {
                        "name": "Big",
                        "size": 10**12,
                        "alignment": 1,
                        "fields": [{"name": "pad", "offset": 0, "size": 10**12, "kind": "pad"}],
                    }
                ]
            )
        )
    # Field outside struct, gap, overlap, misalignment
    for fields, size, align in (
        ([{"name": "x", "offset": 100, "size": 4, "kind": "i32"}], 104, 4),
        (
            [
                {"name": "x", "offset": 0, "size": 4, "kind": "i32"},
                {"name": "y", "offset": 8, "size": 4, "kind": "i32"},
            ],
            12,
            4,
        ),
        (
            [
                {"name": "x", "offset": 0, "size": 4, "kind": "i32"},
                {"name": "y", "offset": 0, "size": 4, "kind": "i32"},
            ],
            4,
            4,
        ),
        (
            [
                {"name": "x", "offset": 2, "size": 4, "kind": "f32"},
                {"name": "p", "offset": 0, "size": 2, "kind": "pad"},
            ],
            8,
            4,
        ),
    ):
        with pytest.raises(SpecValidationError):
            SdkSpec.from_dict(
                _minimal_spec(
                    structs=[{"name": "A", "size": size, "alignment": align, "fields": fields}]
                )
            )
    # Unbounded chain offsets
    with pytest.raises(SpecValidationError):
        SdkSpec.from_dict(
            _minimal_spec(
                pointer_chains=[
                    {"name": "c", "root_rva": 0, "offsets": [0] * 100_000, "field_kind": "i32"}
                ]
            )
        )
    # Python / C11 keywords and generated-name collisions are reserved
    for bad_name in ("lambda", "restrict", "_Static_assert", "RawVectorView", "sf_read_fn"):
        with pytest.raises(SpecValidationError):
            SdkSpec.from_dict(
                _minimal_spec(
                    structs=[
                        {
                            "name": bad_name,
                            "size": 4,
                            "alignment": 4,
                            "fields": [{"name": "x", "offset": 0, "size": 4, "kind": "i32"}],
                        }
                    ]
                )
            )
    with pytest.raises(SpecValidationError):
        SdkSpec.from_dict(
            _minimal_spec(
                structs=[
                    {
                        "name": "read_chain_health",
                        "size": 4,
                        "alignment": 4,
                        "fields": [{"name": "x", "offset": 0, "size": 4, "kind": "i32"}],
                    }
                ],
                pointer_chains=[
                    {"name": "health", "root_rva": 0, "offsets": [0], "field_kind": "f32"}
                ],
            )
        )


def test_control_chars_stripped_from_all_emitters() -> None:
    spec = SdkSpec(
        name="S",
        module_name="mo\x1b[31md\x01+evil.dll",
        description="desc\x1b[2J\x07",
        structs=[
            StructDef(
                name="A",
                size=8,
                alignment=8,
                demangled_rtti="Evil\x1b[2J\x07Class\\",
                base_classes=["B\x0bC"],
                fields=[
                    StructField(
                        name="x",
                        offset=0,
                        size=8,
                        kind=FieldKind.PTR64,
                        target_type="T\x02\\",
                    )
                ],
            )
        ],
        pointer_chains=[
            PointerChain(name="c", root_rva=0x1000, offsets=[0], field_kind=FieldKind.I32)
        ],
    )
    for out in (
        generate_reclass_xml(spec),
        generate_cheat_engine_xml(spec),
        generate_cpp_header(spec),
        generate_c_header(spec),
        generate_python_sdk(spec),
        generate_html_report(spec),
    ):
        assert "\x1b" not in out
        assert "\x07" not in out
        assert "\x01" not in out
    # XML outputs must actually parse
    ET.fromstring(generate_reclass_xml(spec))
    ce_root = ET.fromstring(generate_cheat_engine_xml(spec))
    address = ce_root.findtext("./CheatEntries/CheatEntry/Address")
    assert address is not None and address.endswith("+1000") and address.count("+") == 1
    # Generated Python still compiles; C++ comment cannot splice lines
    compile(generate_python_sdk(spec), "<gen>", "exec")
    assert "\\\n" not in generate_cpp_header(spec)


def test_reclass_pad_chunking() -> None:
    spec = SdkSpec(
        name="S",
        structs=[
            StructDef(
                name="A",
                size=80,
                alignment=8,
                fields=[
                    StructField(name="x", offset=0, size=8, kind=FieldKind.U64),
                    StructField(name="pad", offset=8, size=65, kind=FieldKind.PAD),
                    StructField(name="tail", offset=73, size=7, kind=FieldKind.PAD),
                ],
            )
        ],
    )
    # alignment must equal max field alignment (8) and size multiple of 8
    root = ET.fromstring(generate_reclass_xml(spec))
    nodes = root.findall("./Classes/Class/Node")
    widths = {"Hex64Node": 8, "Hex32Node": 4, "Hex16Node": 2, "Hex8Node": 1}
    pad_nodes = [n for n in nodes if n.attrib["Name"].startswith("pad_")]
    assert sum(widths[n.attrib["Type"]] for n in pad_nodes) == 65
    assert len(pad_nodes) == 9  # 8x Hex64 + 1x Hex8, not 65 Hex8 nodes


def _make_pe(num_sections: int, vsize: int) -> bytes:
    e_lfanew, opt = 0x80, 240
    data = bytearray(e_lfanew + 4 + 20 + opt + num_sections * 40)
    data[0:2] = b"MZ"
    struct.pack_into("<I", data, 0x3C, e_lfanew)
    data[e_lfanew : e_lfanew + 4] = b"PE\x00\x00"
    struct.pack_into("<HHIIIHH", data, e_lfanew + 4, 0x8664, num_sections, 0, 0, 0, opt, 0)
    struct.pack_into("<H", data, e_lfanew + 24, 0x20B)
    struct.pack_into("<Q", data, e_lfanew + 24 + 24, 0x140000000)
    table = e_lfanew + 24 + opt
    for i in range(num_sections):
        struct.pack_into(
            "<8sIIIIIIHHI",
            data,
            table + i * 40,
            b".rdata\x00\x00",
            vsize,
            0x1000 + i * 0x1000000,
            0,
            0,
            0,
            0,
            0,
            0,
            0x40000040,
        )
    return bytes(data)


def test_pe_section_amplification_rejected() -> None:
    # 200 sections in a ~8 KB file previously expanded to 3.2 GB of padding
    with pytest.raises(BinaryFormatError):
        load_binary(_make_pe(200, 16 * 1024 * 1024))
    # Even within the 96-section limit, total padded size is capped
    with pytest.raises(BinaryFormatError):
        load_binary(_make_pe(96, 16 * 1024 * 1024))
    # A sane PE still loads
    binary = load_binary(_make_pe(2, 0x1000))
    assert len(binary.sections) == 2


def test_elf_overlapping_section_amplification_rejected() -> None:
    sec_size = 3 * 1024 * 1024
    num_sections = 100
    shoff = 64 + sec_size
    data = bytearray(shoff + num_sections * 64)
    data[0:4] = b"\x7fELF"
    data[4] = 2
    data[5] = 1
    struct.pack_into(
        "<HHIQQQIHHHHHH", data, 16, 2, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64, num_sections, 0
    )
    for i in range(num_sections):
        # alloc, PROGBITS, all pointing at the same 3 MiB file range
        struct.pack_into(
            "<IIQQQQIIQQ",
            data,
            shoff + i * 64,
            0,
            1,
            0x2,
            0x1000 + i * 0x400000,
            64,
            sec_size,
            0,
            0,
            1,
            0,
        )
    with pytest.raises(BinaryFormatError):
        load_binary(bytes(data))


def test_snapshot_overflow_and_caps() -> None:
    with pytest.raises(SnapshotFormatError):
        serialize_snapshot(HeapSnapshot(image_base=1 << 64, root_va=0, regions=[]))
    with pytest.raises(SnapshotFormatError):
        serialize_snapshot(
            HeapSnapshot(
                image_base=0,
                root_va=0,
                regions=[MemoryRegion(name="r", base_va=-1, data=b"12345678", flags=1)],
            )
        )
    with pytest.raises(SnapshotFormatError):
        serialize_snapshot(
            HeapSnapshot(
                image_base=0,
                root_va=0,
                regions=[MemoryRegion(name="r", base_va=(1 << 64) - 4, data=b"12345678", flags=1)],
            )
        )
    # Relocation that would wrap must not raise struct.error
    snap = HeapSnapshot(
        image_base=0x1000,
        root_va=0x2000,
        regions=[
            MemoryRegion(
                name="heap", base_va=0x2000, data=struct.pack("<Q", 0x2000) + b"\x00" * 8, flags=1
            )
        ],
    )
    relocated = snap.relocate_clone(0, (1 << 64) - 0x1000, set())
    assert relocated.root_va == 0x2000  # left untouched instead of wrapping
    # Declared region count / name length caps on parse
    header = struct.pack("<4sIIQQI", b"SFMD", 1, 100_000, 0, 0, 0)
    with pytest.raises(SnapshotFormatError):
        parse_snapshot(header)
    region_hdr = struct.pack("<QQII", 0x1000, 0, 1, 100_000)
    with pytest.raises(SnapshotFormatError):
        parse_snapshot(struct.pack("<4sIIQQI", b"SFMD", 1, 1, 0, 0, 0) + region_hdr)


def test_demanglers_reject_control_and_huge_digits() -> None:
    assert "\x1b" not in demangle_msvc_rtti(".?AVFoo\x1b[31mBar@@")
    assert demangle_itanium_type("_ZTV" + "9" * 5000 + "Foo").startswith("_ZTV")
    assert "\x1b" not in demangle_itanium_type("_ZTV3Foo\x1b[31m")


def test_oracle_and_infer_bounds() -> None:
    suite = make_demo_suite()
    spec, _ = synthesize_sdk(
        snapshots=suite.snapshots,
        binary=suite.pe_binary,
        watches=[WatchSpec(name="health", kind=FieldKind.F32, values=(100.0, 72.5, 0.0))],
        name="GameSdk",
    )
    with pytest.raises(InferenceError):
        verify_sdk(spec, suite.snapshots, trials=10**9)
    # Empty-offset chain and mistyped expected values fail gates, not crash
    broken = SdkSpec(
        name="Broken",
        structs=spec.structs,
        pointer_chains=[
            PointerChain(name="empty", root_rva=0, offsets=[], field_kind=FieldKind.I32),
            PointerChain(
                name="typed",
                root_rva=0x5000,
                offsets=[0x18],
                field_kind=FieldKind.I32,
                expected_values=["not-an-int", None, 1.5],
            ),
        ],
    )
    result = verify_sdk(broken, suite.snapshots, trials=2)
    assert result.passed is False
    assert len(result.failures) <= 201
    with pytest.raises(InferenceError):
        synthesize_sdk(
            snapshots=suite.snapshots,
            watches=[WatchSpec(name="health", kind=FieldKind.F32, values=(100.0, 72.5, 0.0))],
            max_depth=10**6,
        )
    with pytest.raises(InferenceError):
        infer_struct("Huge", [suite.player_vas[0]] * 3, 10**12, suite.snapshots)


def test_cli_clean_errors_and_c_lang(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    samples = Path(__file__).resolve().parent.parent / "examples" / "samples"
    rc = cli_main(
        [
            "synthesize",
            "--snapshots",
            str(samples / "snap_0.sfdump"),
            str(samples / "snap_1.sfdump"),
            "--root-va",
            "zzz",
            "--watch",
            "ammo:i32:1,2",
        ]
    )
    assert rc == 1
    assert "error:" in capsys.readouterr().err

    bad_spec = tmp_path / "bad.json"
    bad_spec.write_text('{"name": "S", "structs": "abc"}', encoding="utf-8")
    assert cli_main(["compile", str(bad_spec), "--lang", "c"]) == 1
    capsys.readouterr()

    bad_utf8 = tmp_path / "bad2.json"
    bad_utf8.write_bytes(b'{"name": "\xff"}')
    assert cli_main(["compile", str(bad_utf8), "--lang", "cpp"]) == 1
    capsys.readouterr()

    good_spec = tmp_path / "good.json"
    good_spec.write_text(json.dumps(_minimal_spec()), encoding="utf-8")
    out_h = tmp_path / "sdk.h"
    assert cli_main(["compile", str(good_spec), "--lang", "c", "-o", str(out_h)]) == 0
    assert "_Static_assert" in out_h.read_text(encoding="utf-8")


def test_c11_header_compiles_and_reads_chains(tmp_path: Path) -> None:
    suite = make_demo_suite()
    spec, oracle = synthesize_sdk(
        snapshots=suite.snapshots,
        binary=suite.pe_binary,
        watches=[
            WatchSpec(name="health", kind=FieldKind.F32, values=(100.0, 72.5, 0.0)),
            WatchSpec(name="ammo", kind=FieldKind.I32, values=(30, 29, 0)),
            WatchSpec(name="is_alive", kind=FieldKind.BOOL, values=(True, True, False)),
            WatchSpec(name="inv_vec", kind=FieldKind.STD_VECTOR, values=(12, 16, 20)),
        ],
        name="GameSdk",
        module_name="game_rtti.dll",
    )
    assert oracle.passed is True
    header = generate_c_header(spec)
    assert "_Static_assert(sizeof(PlayerEntity)" in header
    assert "read_chain_health" in header
    assert "sf_read_fn" in header

    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C compiler available")

    def byte_array(name: str, data: bytes) -> str:
        body = ",".join(str(b) for b in data)
        return f"static const uint8_t {name}[{len(data)}] = {{{body}}};"

    snap0 = suite.snapshots[0]
    runner = f"""
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include "game_sdk.h"
#include "game_sdk.h" /* include guard / helpers must tolerate re-inclusion */

{byte_array("s0_data", snap0.regions[0].data)}
{byte_array("s0_heap", snap0.regions[1].data)}

typedef struct {{ uint64_t base; const uint8_t *data; size_t len; }} region_t;
static bool reader(void *ctx, uint64_t va, uint8_t *out, size_t len) {{
    const region_t *regions = (const region_t *)ctx;
    for (int i = 0; i < 2; ++i) {{
        if (va >= regions[i].base && va - regions[i].base <= regions[i].len &&
            len <= regions[i].len - (size_t)(va - regions[i].base)) {{
            memcpy(out, regions[i].data + (va - regions[i].base), len);
            return true;
        }}
    }}
    return false;
}}

int main(void) {{
    region_t regions[2] = {{
        {{0x{snap0.regions[0].base_va:x}ULL, s0_data, sizeof(s0_data)}},
        {{0x{snap0.regions[1].base_va:x}ULL, s0_heap, sizeof(s0_heap)}},
    }};
    float health = 0.0f;
    int32_t ammo = 0;
    bool alive = false;
    sf_raw_vector_view inv = {{0, 0, 0}};
    assert(read_chain_health(regions, reader, 0x{snap0.image_base:x}ULL, &health));
    assert(fabsf(health - 100.0f) < 1e-4f);
    assert(read_chain_ammo(regions, reader, 0x{snap0.image_base:x}ULL, &ammo));
    assert(ammo == 30);
    assert(read_chain_is_alive(regions, reader, 0x{snap0.image_base:x}ULL, &alive));
    assert(alive == true);
    assert(read_chain_inv_vec(regions, reader, 0x{snap0.image_base:x}ULL, &inv));
    assert(sf_raw_vector_byte_len(&inv) == 12u);
    assert(sf_raw_vector_count(&inv, 4u) == 3u);
    PlayerEntity player;
    assert(reader(regions, 0x{suite.player_vas[0]:x}ULL,
                  (uint8_t *)&player, sizeof(player)));
    assert(fabsf(player.health - 100.0f) < 1e-4f);
    assert(player.ammo == 30);
    printf("c11 ok\\n");
    return 0;
}}
"""
    (tmp_path / "game_sdk.h").write_text(header, encoding="utf-8")
    (tmp_path / "runner.c").write_text(runner, encoding="utf-8")
    exe = tmp_path / "runner"
    comp = subprocess.run(
        [
            cc,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O2",
            str(tmp_path / "runner.c"),
            "-o",
            str(exe),
            "-lm",
        ],
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, f"C11 compile failed:\n{comp.stdout}\n{comp.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "c11 ok" in run.stdout


def test_mutation_fuzz_only_raises_structforge_errors() -> None:
    rng = random.Random(0x5F)
    samples = Path(__file__).resolve().parent.parent / "examples" / "samples"
    pe_bytes = (samples / "game_rtti.dll").read_bytes()
    elf_bytes = (samples / "engine_rtti.elf").read_bytes()
    snap_bytes = (samples / "snap_0.sfdump").read_bytes()
    suite = make_demo_suite()
    spec, _ = synthesize_sdk(
        snapshots=suite.snapshots,
        binary=suite.pe_binary,
        watches=[WatchSpec(name="health", kind=FieldKind.F32, values=(100.0, 72.5, 0.0))],
        name="GameSdk",
    )
    spec_json = spec.to_json()

    def mutate(data: bytes) -> bytes:
        buf = bytearray(data)
        for _ in range(rng.randint(1, 24)):
            if buf:
                buf[rng.randrange(len(buf))] = rng.randrange(256)
        if rng.random() < 0.3 and len(buf) > 8:
            buf = buf[: rng.randrange(1, len(buf))]
        return bytes(buf)

    for _ in range(300):
        for blob, loader in (
            (mutate(pe_bytes), load_binary),
            (mutate(elf_bytes), load_binary),
            (mutate(snap_bytes), parse_snapshot),
        ):
            try:
                result = loader(blob)
            except StructForgeError:
                continue
            if loader is load_binary:
                try:
                    harvest_rtti(result)  # type: ignore[arg-type]
                except StructForgeError:
                    pass
        try:
            SdkSpec.from_json(mutate(spec_json.encode()).decode("utf-8", errors="replace"))
        except StructForgeError:
            pass


def test_strip_control_chars_removes_bidi_and_c1() -> None:
    from structforge.models import strip_control_chars

    out = strip_control_chars("a\x1b[31m\x9bb\u202ec\u2066d")
    assert "\x1b" not in out and "\x9b" not in out
    assert "\u202e" not in out and "\u2066" not in out
