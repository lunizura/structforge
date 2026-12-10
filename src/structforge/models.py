from __future__ import annotations

import json
import keyword
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from structforge.errors import SpecValidationError

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Resource caps: an SdkSpec is untrusted input (hand-edited / shared JSON).
# Without bounds a tiny spec can force multi-GB codegen output (e.g. one
# ReClass node per pad byte). Caps are generous for real game structs.
MAX_IDENT_LEN = 128
MAX_TEXT_LEN = 4096
MAX_STRUCTS = 2048
MAX_FIELDS_PER_STRUCT = 4096
MAX_TOTAL_FIELDS = 32768
MAX_STRUCT_SIZE = 1024 * 1024  # 1 MiB
MAX_CHAINS = 2048
MAX_CHAIN_OFFSETS = 32
MAX_CHAIN_OFFSET = 64 * 1024 * 1024
MAX_ROOT_RVA = 1 << 48
MAX_VTABLES = 16384
MAX_METHODS_PER_VTABLE = 4096
MAX_BASE_CLASSES = 64
MAX_INSTANCE_VAS = 256
MAX_SAMPLE_VALUES = 256
MAX_EXPECTED_VALUES = 256
MAX_SPEC_JSON_BYTES = 16 * 1024 * 1024

_CPP_KEYWORDS = frozenset(
    {
        "alignas",
        "alignof",
        "auto",
        "bool",
        "break",
        "case",
        "catch",
        "char",
        "class",
        "const",
        "constexpr",
        "continue",
        "default",
        "delete",
        "do",
        "double",
        "else",
        "enum",
        "explicit",
        "export",
        "extern",
        "false",
        "float",
        "for",
        "friend",
        "goto",
        "if",
        "inline",
        "int",
        "long",
        "mutable",
        "namespace",
        "new",
        "noexcept",
        "nullptr",
        "operator",
        "private",
        "protected",
        "public",
        "register",
        "reinterpret_cast",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "static_assert",
        "static_cast",
        "struct",
        "switch",
        "template",
        "this",
        "throw",
        "true",
        "try",
        "typedef",
        "typeid",
        "typename",
        "union",
        "unsigned",
        "using",
        "virtual",
        "void",
        "volatile",
        "while",
    }
)

# C11 keywords not already in the C++ set (for the --lang c target).
_C_KEYWORDS = frozenset(
    {
        "_Alignas",
        "_Alignof",
        "_Atomic",
        "_Bool",
        "_Complex",
        "_Generic",
        "_Imaginary",
        "_Noreturn",
        "_Static_assert",
        "_Thread_local",
        "restrict",
    }
)

# Identifiers must be valid in every generated target (C++20, C11, Python),
# so Python keywords are reserved too (a field named ``lambda`` previously
# produced uncompilable Python).
RESERVED_KEYWORDS = _CPP_KEYWORDS | _C_KEYWORDS | frozenset(keyword.kwlist)

# Names emitted by the code generators themselves; user structs/chains must
# not collide with them.
_GENERATED_NAMES = frozenset(
    {
        "RawVectorView",
        "RegionView",
        "SpanSnapshotReader",
        "MemoryReader",
        "sf_raw_vector_view",
        "sf_read_fn",
    }
)


def strip_control_chars(text: str, replacement: str = " ") -> str:
    """Remove C0/C1 control chars, DEL and lone surrogates from free text.

    Demangled names come from untrusted binaries and spec free-text fields
    from untrusted JSON; neither may smuggle terminal escape sequences into
    CLI output, invalid tokens into XML, or surrogates into file writes.
    Tab is preserved (harmless in terminals and valid in XML).
    """
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if ch == "\t" or (
            code >= 0x20
            and code != 0x7F
            and not 0x80 <= code <= 0x9F
            and code
            not in (
                0x2028,
                0x2029,
                0x202A,
                0x202B,
                0x202C,
                0x202D,
                0x202E,
                0x2066,
                0x2067,
                0x2068,
                0x2069,
                0xFEFF,
            )
            and not 0xD800 <= code <= 0xDFFF
        ):
            out.append(ch)
        else:
            out.append(replacement)
    return "".join(out)


def sanitize_ident(raw: str, prefix: str = "sf_") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw.replace("::", "_")).strip("_")
    if not cleaned:
        cleaned = f"{prefix}item"
    if cleaned[0].isdigit():
        cleaned = f"{prefix}{cleaned}"
    cleaned = cleaned[:MAX_IDENT_LEN]
    if cleaned in RESERVED_KEYWORDS or cleaned in _GENERATED_NAMES:
        cleaned = f"{cleaned}_"[:MAX_IDENT_LEN]
    return cleaned


class FieldKind(str, Enum):
    VPTR = "vptr"  # 8B, align 8 (std::uint64_t)
    PTR64 = "ptr64"  # 8B, align 8 (std::uint64_t)
    CSTR_PTR = "cstr_ptr"  # 8B, align 8 (std::uint64_t -> const char*)
    STD_VECTOR = "std_vector"  # 24B, align 8 (RawVectorView {begin, end, cap})
    F64 = "f64"  # 8B, align 8 (double)
    I64 = "i64"  # 8B, align 8 (std::int64_t)
    U64 = "u64"  # 8B, align 8 (std::uint64_t)
    F32 = "f32"  # 4B, align 4 (float)
    I32 = "i32"  # 4B, align 4 (std::int32_t)
    U32 = "u32"  # 4B, align 4 (std::uint32_t)
    U16 = "u16"  # 2B, align 2 (std::uint16_t)
    U8 = "u8"  # 1B, align 1 (std::uint8_t)
    BOOL = "bool"  # 1B, align 1 (bool)
    CHAR_ARRAY = "char_array"  # NB, align 1 (char[N])
    PAD = "pad"  # NB, align 1 (std::uint8_t[N])


FIELD_ALIGNMENT: dict[FieldKind, int] = {
    FieldKind.VPTR: 8,
    FieldKind.PTR64: 8,
    FieldKind.CSTR_PTR: 8,
    FieldKind.STD_VECTOR: 8,
    FieldKind.F64: 8,
    FieldKind.I64: 8,
    FieldKind.U64: 8,
    FieldKind.F32: 4,
    FieldKind.I32: 4,
    FieldKind.U32: 4,
    FieldKind.U16: 2,
    FieldKind.U8: 1,
    FieldKind.BOOL: 1,
    FieldKind.CHAR_ARRAY: 1,
    FieldKind.PAD: 1,
}

FIXED_FIELD_SIZES: dict[FieldKind, int] = {
    FieldKind.VPTR: 8,
    FieldKind.PTR64: 8,
    FieldKind.CSTR_PTR: 8,
    FieldKind.STD_VECTOR: 24,
    FieldKind.F64: 8,
    FieldKind.I64: 8,
    FieldKind.U64: 8,
    FieldKind.F32: 4,
    FieldKind.I32: 4,
    FieldKind.U32: 4,
    FieldKind.U16: 2,
    FieldKind.U8: 1,
    FieldKind.BOOL: 1,
}


# --- Strict JSON decoding helpers -------------------------------------------
# Every malformed spec must surface as SpecValidationError (which the CLI
# reports cleanly), never as a raw KeyError/TypeError/ValueError traceback.


def _fail(path: str, msg: str) -> SpecValidationError:
    return SpecValidationError(f"Invalid SdkSpec at {path}: {msg}")


def _as_dict(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _fail(path, f"expected object, got {type(value).__name__}")
    return value


def _as_list(value: Any, path: str, max_len: int) -> list[Any]:
    if not isinstance(value, list):
        raise _fail(path, f"expected array, got {type(value).__name__}")
    if len(value) > max_len:
        raise _fail(path, f"array of {len(value)} exceeds limit {max_len}")
    return value


def _as_str(value: Any, path: str, max_len: int = MAX_TEXT_LEN) -> str:
    if not isinstance(value, str):
        raise _fail(path, f"expected string, got {type(value).__name__}")
    if len(value) > max_len:
        raise _fail(path, f"string of {len(value)} chars exceeds limit {max_len}")
    return value


def _as_int(value: Any, path: str, lo: int, hi: int) -> int:
    # bool is an int subclass; True is not a valid offset/size.
    if type(value) is not int:
        raise _fail(path, f"expected integer, got {type(value).__name__}")
    if not lo <= value <= hi:
        raise _fail(path, f"integer {value} outside [{lo}, {hi}]")
    return value


def _as_float(value: Any, path: str) -> float:
    if type(value) not in (int, float):
        raise _fail(path, f"expected number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise _fail(path, "number must be finite")
    return out


def _as_kind(value: Any, path: str) -> FieldKind:
    if not isinstance(value, str):
        raise _fail(path, f"expected field kind string, got {type(value).__name__}")
    try:
        return FieldKind(value)
    except ValueError:
        raise _fail(path, f"unknown field kind {value!r}") from None


def _as_scalars(value: Any, path: str, max_len: int) -> list[Any]:
    items = _as_list(value, path, max_len)
    for i, item in enumerate(items):
        if item is None or type(item) in (bool, int):
            continue
        if type(item) is float:
            if not math.isfinite(item):
                raise _fail(f"{path}[{i}]", "number must be finite")
            continue
        if type(item) is str:
            _as_str(item, f"{path}[{i}]")
            continue
        raise _fail(f"{path}[{i}]", f"expected scalar, got {type(item).__name__}")
    return list(items)


def _req(d: dict[str, Any], key: str, path: str) -> Any:
    if key not in d:
        raise _fail(path, f"missing required key {key!r}")
    return d[key]


def _opt_int(d: dict[str, Any], key: str, path: str, lo: int, hi: int) -> int | None:
    value = d.get(key)
    if value is None:
        return None
    return _as_int(value, f"{path}.{key}", lo, hi)


def _opt_str(d: dict[str, Any], key: str, path: str) -> str | None:
    value = d.get(key)
    if value is None:
        return None
    return _as_str(value, f"{path}.{key}")


@dataclass(frozen=True)
class VTableInfo:
    mangled_name: str
    demangled_name: str
    vtable_rva: int
    method_rvas: tuple[int, ...]
    base_classes: tuple[str, ...] = ()
    subobject_offset: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mangled_name": self.mangled_name,
            "demangled_name": self.demangled_name,
            "vtable_rva": self.vtable_rva,
            "method_rvas": list(self.method_rvas),
            "base_classes": list(self.base_classes),
            "subobject_offset": self.subobject_offset,
        }

    @classmethod
    def from_dict(cls, d: Any, path: str = "vtable") -> VTableInfo:
        d = _as_dict(d, path)
        methods = _as_list(d.get("method_rvas", []), f"{path}.method_rvas", MAX_METHODS_PER_VTABLE)
        bases = _as_list(d.get("base_classes", []), f"{path}.base_classes", MAX_BASE_CLASSES)
        return cls(
            mangled_name=_as_str(_req(d, "mangled_name", path), f"{path}.mangled_name"),
            demangled_name=_as_str(_req(d, "demangled_name", path), f"{path}.demangled_name"),
            vtable_rva=_as_int(_req(d, "vtable_rva", path), f"{path}.vtable_rva", 0, MAX_ROOT_RVA),
            method_rvas=tuple(
                _as_int(x, f"{path}.method_rvas[{i}]", 0, MAX_ROOT_RVA)
                for i, x in enumerate(methods)
            ),
            base_classes=tuple(
                _as_str(x, f"{path}.base_classes[{i}]") for i, x in enumerate(bases)
            ),
            subobject_offset=_as_int(
                d.get("subobject_offset", 0), f"{path}.subobject_offset", 0, MAX_STRUCT_SIZE
            ),
        )


@dataclass
class StructField:
    name: str
    offset: int
    size: int
    kind: FieldKind
    target_type: str | None = None
    vtable_rva: int | None = None
    elem_stride: int | None = None
    sample_values: list[Any] = field(default_factory=list)
    confidence: float = 1.0

    @property
    def alignment(self) -> int:
        return FIELD_ALIGNMENT[self.kind]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "offset": self.offset,
            "size": self.size,
            "kind": self.kind.value,
            "target_type": self.target_type,
            "vtable_rva": self.vtable_rva,
            "elem_stride": self.elem_stride,
            "sample_values": list(self.sample_values),
            "confidence": round(self.confidence, 3),
        }

    @classmethod
    def from_dict(cls, d: Any, path: str = "field") -> StructField:
        d = _as_dict(d, path)
        return cls(
            name=_as_str(_req(d, "name", path), f"{path}.name", MAX_IDENT_LEN),
            offset=_as_int(_req(d, "offset", path), f"{path}.offset", 0, MAX_STRUCT_SIZE),
            size=_as_int(_req(d, "size", path), f"{path}.size", 1, MAX_STRUCT_SIZE),
            kind=_as_kind(_req(d, "kind", path), f"{path}.kind"),
            target_type=_opt_str(d, "target_type", path),
            vtable_rva=_opt_int(d, "vtable_rva", path, 0, MAX_ROOT_RVA),
            elem_stride=_opt_int(d, "elem_stride", path, 0, MAX_STRUCT_SIZE),
            sample_values=_as_scalars(
                d.get("sample_values", []), f"{path}.sample_values", MAX_SAMPLE_VALUES
            ),
            confidence=_as_float(d.get("confidence", 1.0), f"{path}.confidence"),
        )


@dataclass
class StructDef:
    name: str
    size: int
    alignment: int
    fields: list[StructField] = field(default_factory=list)
    demangled_rtti: str | None = None
    vtable_rva: int | None = None
    base_classes: list[str] = field(default_factory=list)
    instance_vas: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "size": self.size,
            "alignment": self.alignment,
            "demangled_rtti": self.demangled_rtti,
            "vtable_rva": self.vtable_rva,
            "base_classes": list(self.base_classes),
            "instance_vas": list(self.instance_vas),
            "fields": [f.to_dict() for f in self.fields],
        }

    @classmethod
    def from_dict(cls, d: Any, path: str = "struct") -> StructDef:
        d = _as_dict(d, path)
        bases = _as_list(d.get("base_classes", []), f"{path}.base_classes", MAX_BASE_CLASSES)
        vas = _as_list(d.get("instance_vas", []), f"{path}.instance_vas", MAX_INSTANCE_VAS)
        fields = _as_list(d.get("fields", []), f"{path}.fields", MAX_FIELDS_PER_STRUCT)
        return cls(
            name=_as_str(_req(d, "name", path), f"{path}.name", MAX_IDENT_LEN),
            size=_as_int(_req(d, "size", path), f"{path}.size", 1, MAX_STRUCT_SIZE),
            alignment=_as_int(_req(d, "alignment", path), f"{path}.alignment", 1, 8),
            demangled_rtti=_opt_str(d, "demangled_rtti", path),
            vtable_rva=_opt_int(d, "vtable_rva", path, 0, MAX_ROOT_RVA),
            base_classes=[_as_str(x, f"{path}.base_classes[{i}]") for i, x in enumerate(bases)],
            instance_vas=[
                _as_int(x, f"{path}.instance_vas[{i}]", 0, (1 << 64) - 1) for i, x in enumerate(vas)
            ],
            fields=[StructField.from_dict(x, f"{path}.fields[{i}]") for i, x in enumerate(fields)],
        )


@dataclass
class PointerChain:
    name: str
    root_rva: int
    offsets: list[int]
    field_kind: FieldKind
    expected_values: list[Any] = field(default_factory=list)
    target_struct: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "root_rva": self.root_rva,
            "offsets": list(self.offsets),
            "field_kind": self.field_kind.value,
            "expected_values": list(self.expected_values),
            "target_struct": self.target_struct,
        }

    @classmethod
    def from_dict(cls, d: Any, path: str = "pointer_chain") -> PointerChain:
        d = _as_dict(d, path)
        offsets = _as_list(d.get("offsets", []), f"{path}.offsets", MAX_CHAIN_OFFSETS)
        return cls(
            name=_as_str(_req(d, "name", path), f"{path}.name", MAX_IDENT_LEN),
            root_rva=_as_int(_req(d, "root_rva", path), f"{path}.root_rva", 0, MAX_ROOT_RVA),
            offsets=[
                _as_int(x, f"{path}.offsets[{i}]", 0, MAX_CHAIN_OFFSET)
                for i, x in enumerate(offsets)
            ],
            field_kind=_as_kind(_req(d, "field_kind", path), f"{path}.field_kind"),
            expected_values=_as_scalars(
                d.get("expected_values", []), f"{path}.expected_values", MAX_EXPECTED_VALUES
            ),
            target_struct=_opt_str(d, "target_struct", path),
        )


@dataclass
class SdkSpec:
    name: str
    binary_format: Literal["pe64", "elf64", "raw64"] = "pe64"
    module_name: str = "module.dll"
    structs: list[StructDef] = field(default_factory=list)
    vtables: list[VTableInfo] = field(default_factory=list)
    pointer_chains: list[PointerChain] = field(default_factory=list)
    layout_score: float = 0.0
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "binary_format": self.binary_format,
            "module_name": self.module_name,
            "layout_score": round(self.layout_score, 2),
            "description": self.description,
            "vtables": [v.to_dict() for v in self.vtables],
            "structs": [s.to_dict() for s in self.structs],
            "pointer_chains": [c.to_dict() for c in self.pointer_chains],
        }

    @classmethod
    def from_dict(cls, d: Any) -> SdkSpec:
        d = _as_dict(d, "$")
        binary_format = d.get("binary_format", "pe64")
        if binary_format not in ("pe64", "elf64", "raw64"):
            raise _fail("$.binary_format", f"unsupported binary_format {binary_format!r}")
        vtables = _as_list(d.get("vtables", []), "$.vtables", MAX_VTABLES)
        structs = _as_list(d.get("structs", []), "$.structs", MAX_STRUCTS)
        chains = _as_list(d.get("pointer_chains", []), "$.pointer_chains", MAX_CHAINS)
        spec = cls(
            name=_as_str(d.get("name", ""), "$.name", MAX_IDENT_LEN),
            binary_format=binary_format,
            module_name=_as_str(d.get("module_name", "module.dll"), "$.module_name"),
            layout_score=_as_float(d.get("layout_score", 0.0), "$.layout_score"),
            description=_as_str(d.get("description", ""), "$.description"),
            vtables=[VTableInfo.from_dict(x, f"$.vtables[{i}]") for i, x in enumerate(vtables)],
            structs=[StructDef.from_dict(x, f"$.structs[{i}]") for i, x in enumerate(structs)],
            pointer_chains=[
                PointerChain.from_dict(x, f"$.pointer_chains[{i}]") for i, x in enumerate(chains)
            ],
        )
        validate_spec(spec)
        return spec

    def to_json(self) -> str:
        validate_spec(self)
        return json.dumps(self.to_dict(), indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> SdkSpec:
        if len(text) > MAX_SPEC_JSON_BYTES:
            raise SpecValidationError(
                f"SdkSpec JSON of {len(text)} chars exceeds limit {MAX_SPEC_JSON_BYTES}"
            )

        def _reject_constant(name: str) -> Any:
            raise SpecValidationError(f"Invalid JSON constant {name} in SdkSpec")

        try:
            raw = json.loads(text, parse_constant=_reject_constant)
        except SpecValidationError:
            raise
        except (json.JSONDecodeError, RecursionError) as exc:
            raise SpecValidationError(f"Invalid JSON in SdkSpec: {exc}") from exc
        return cls.from_dict(raw)


def _check_ident(name: Any, what: str) -> None:
    if (
        not isinstance(name, str)
        or len(name) > MAX_IDENT_LEN
        or not _IDENT_RE.match(name)
        or name in RESERVED_KEYWORDS
        or name in _GENERATED_NAMES
    ):
        raise SpecValidationError(f"Invalid {what} identifier {name!r}")


def _check_text(value: Any, what: str) -> None:
    if value is not None and (not isinstance(value, str) or len(value) > MAX_TEXT_LEN):
        raise SpecValidationError(f"Invalid {what}: expected string up to {MAX_TEXT_LEN} chars")


def validate_spec(spec: SdkSpec) -> None:
    """Validate a spec for code generation / serialization.

    Stricter than the oracle's Gate 1 reporting path: layout must be
    contiguous, naturally aligned and exactly span the declared size, so
    generated headers can never silently disagree with the spec.
    """
    _check_ident(spec.name, "spec")
    if spec.binary_format not in ("pe64", "elf64", "raw64"):
        raise SpecValidationError(f"Unsupported binary_format {spec.binary_format!r}")
    _check_text(spec.module_name, "module_name")
    _check_text(spec.description, "description")
    if not isinstance(spec.layout_score, (int, float)) or not math.isfinite(spec.layout_score):
        raise SpecValidationError("layout_score must be a finite number")
    if not spec.structs:
        raise SpecValidationError("SdkSpec must contain at least one struct")
    if len(spec.structs) > MAX_STRUCTS:
        raise SpecValidationError(f"Too many structs ({len(spec.structs)} > {MAX_STRUCTS})")
    if len(spec.vtables) > MAX_VTABLES:
        raise SpecValidationError(f"Too many vtables ({len(spec.vtables)} > {MAX_VTABLES})")
    if len(spec.pointer_chains) > MAX_CHAINS:
        raise SpecValidationError(
            f"Too many pointer chains ({len(spec.pointer_chains)} > {MAX_CHAINS})"
        )
    for vt in spec.vtables:
        _check_text(vt.mangled_name, "vtable mangled_name")
        _check_text(vt.demangled_name, "vtable demangled_name")
        if not 0 <= vt.vtable_rva <= MAX_ROOT_RVA or len(vt.method_rvas) > MAX_METHODS_PER_VTABLE:
            raise SpecValidationError(f"Invalid vtable {vt.demangled_name!r} rva/method count")
        if len(vt.base_classes) > MAX_BASE_CLASSES:
            raise SpecValidationError(f"Too many base classes on vtable {vt.demangled_name!r}")

    seen_structs: set[str] = set()
    total_fields = 0
    for st in spec.structs:
        _check_ident(st.name, "struct")
        if st.name in seen_structs:
            raise SpecValidationError(f"Duplicate struct name '{st.name}'")
        seen_structs.add(st.name)
        if (
            type(st.size) is not int
            or not 1 <= st.size <= MAX_STRUCT_SIZE
            or st.alignment not in (1, 2, 4, 8)
        ):
            raise SpecValidationError(f"Invalid size/alignment in struct '{st.name}'")
        if not st.fields:
            raise SpecValidationError(f"Struct '{st.name}' must have at least one field")
        if len(st.fields) > MAX_FIELDS_PER_STRUCT:
            raise SpecValidationError(f"Too many fields in struct '{st.name}'")
        total_fields += len(st.fields)
        if total_fields > MAX_TOTAL_FIELDS:
            raise SpecValidationError(f"Too many fields in spec (> {MAX_TOTAL_FIELDS})")
        _check_text(st.demangled_rtti, f"struct '{st.name}' demangled_rtti")
        if len(st.base_classes) > MAX_BASE_CLASSES or len(st.instance_vas) > MAX_INSTANCE_VAS:
            raise SpecValidationError(f"Too many base classes / instance VAs in '{st.name}'")
        for base in st.base_classes:
            _check_text(base, f"struct '{st.name}' base class")

        seen_fields: set[str] = set()
        cursor = 0
        for fld in st.fields:
            _check_ident(fld.name, "field")
            if fld.name in seen_fields:
                raise SpecValidationError(f"Duplicate field '{fld.name}' in '{st.name}'")
            seen_fields.add(fld.name)
            if not isinstance(fld.kind, FieldKind):
                raise SpecValidationError(f"Invalid kind on '{st.name}.{fld.name}'")
            if type(fld.size) is not int or type(fld.offset) is not int:
                raise SpecValidationError(f"Invalid offset/size on '{st.name}.{fld.name}'")
            if fld.size <= 0 or fld.offset < 0 or fld.offset + fld.size > st.size:
                raise SpecValidationError(
                    f"Field '{st.name}.{fld.name}' span [{fld.offset}, {fld.offset + fld.size}) "
                    f"outside struct size {st.size}"
                )
            if fld.offset != cursor:
                raise SpecValidationError(
                    f"Gap or overlap in '{st.name}.{fld.name}': expected offset {cursor}, "
                    f"got {fld.offset} (insert an explicit pad field)"
                )
            if fld.offset % fld.alignment != 0:
                raise SpecValidationError(
                    f"Misaligned field '{st.name}.{fld.name}' at {fld.offset} "
                    f"(alignment {fld.alignment})"
                )
            cursor += fld.size
            if fld.kind in FIXED_FIELD_SIZES and fld.size != FIXED_FIELD_SIZES[fld.kind]:
                raise SpecValidationError(
                    f"Field '{st.name}.{fld.name}' kind '{fld.kind.value}' requires size {FIXED_FIELD_SIZES[fld.kind]}"
                )
            _check_text(fld.target_type, f"field '{st.name}.{fld.name}' target_type")
            if fld.vtable_rva is not None and not 0 <= fld.vtable_rva <= MAX_ROOT_RVA:
                raise SpecValidationError(f"Invalid vtable_rva on '{st.name}.{fld.name}'")
            if len(fld.sample_values) > MAX_SAMPLE_VALUES:
                raise SpecValidationError(f"Too many sample values on '{st.name}.{fld.name}'")
            if not isinstance(fld.confidence, (int, float)) or not math.isfinite(fld.confidence):
                raise SpecValidationError(f"Invalid confidence on '{st.name}.{fld.name}'")
        if cursor != st.size:
            raise SpecValidationError(
                f"Struct '{st.name}' fields span {cursor} bytes, declared size {st.size}"
            )
        expected_align = max(f.alignment for f in st.fields)
        if st.alignment != expected_align:
            raise SpecValidationError(
                f"Struct '{st.name}' alignment {st.alignment} != max field alignment {expected_align}"
            )
        if st.size % st.alignment != 0:
            raise SpecValidationError(
                f"Struct '{st.name}' size {st.size} is not a multiple of alignment {st.alignment}"
            )

    seen_chains: set[str] = set()
    generated: set[str] = set(seen_structs)
    for ch in spec.pointer_chains:
        _check_ident(ch.name, "chain")
        if ch.name in seen_chains:
            raise SpecValidationError(f"Duplicate chain name '{ch.name}'")
        seen_chains.add(ch.name)
        for gen_name in (
            f"CHAIN_{ch.name}_OFFSETS",
            f"CHAIN_{ch.name}_ROOT_RVA",
            f"read_chain_{ch.name}",
            f"resolve_chain_{ch.name}",
        ):
            if gen_name in generated:
                raise SpecValidationError(
                    f"Chain '{ch.name}' generated name '{gen_name}' collides with a struct/chain"
                )
            generated.add(gen_name)
        if (
            type(ch.root_rva) is not int
            or not 0 <= ch.root_rva <= MAX_ROOT_RVA
            or not ch.offsets
            or len(ch.offsets) > MAX_CHAIN_OFFSETS
            or any(type(o) is not int or not 0 <= o <= MAX_CHAIN_OFFSET for o in ch.offsets)
        ):
            raise SpecValidationError(f"Invalid root_rva/offsets in chain '{ch.name}'")
        if ch.field_kind not in FIXED_FIELD_SIZES:
            raise SpecValidationError(
                f"PointerChain '{ch.name}' requires fixed-size scalar kind, got '{ch.field_kind}'"
            )
        if len(ch.expected_values) > MAX_EXPECTED_VALUES:
            raise SpecValidationError(f"Too many expected values in chain '{ch.name}'")
        _check_text(ch.target_struct, f"chain '{ch.name}' target_struct")
