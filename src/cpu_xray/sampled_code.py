"""Exact sampled Mach-O/ELF instructions and their supplied DWARF inline chains."""
from __future__ import annotations

from bisect import bisect_right
from collections import deque
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from typing import Any, BinaryIO
import uuid


@dataclass
class InlineFrame:
    function: str
    file: str
    line: int
    column: int


@dataclass
class AssemblyInstruction:
    address: str
    instruction: str


@dataclass(frozen=True)
class NativeCaller:
    """A raw return PC joined to its physical caller's image, never a hot PC."""
    return_address: int | None = None
    image_uuid: str = ""
    architecture: str = ""
    runtime_load_address: int | None = None
    unavailable_reason: str = ""


@dataclass
class CallerContext:
    sample_weight: float
    sample_pct: float
    native_return_address: str = ""
    callsite_address: str = ""
    instruction: str | None = None
    inline_frames: list[InlineFrame] = field(default_factory=list)
    symbolizer: str = ""
    source_status: str = "unavailable"
    unavailable_reason: str = ""


@dataclass
class SampledInstruction:
    runtime_address: str
    object_address: str
    sample_weight: float
    sample_pct: float
    symbol: str
    instruction: str | None
    inline_frames: list[InlineFrame]
    context: list[AssemblyInstruction]
    unavailable_reason: str
    symbolizer: str = ""
    source_status: str = "unavailable"
    caller_contexts: list[CallerContext] = field(default_factory=list)


@dataclass
class SampledCodeReport:
    available: bool = False
    unavailable_reason: str = ""
    artifact_path: str = ""
    artifact_sha256: str = ""
    image_uuid: str = ""
    architecture: str = ""
    runtime_load_address: str = ""
    total_sample_weight: float = 0.0
    mapped_sample_weight: float = 0.0
    sites: list[SampledInstruction] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    debug_artifact_path: str = ""
    debug_artifact_sha256: str = ""
    debug_image_uuid: str = ""
    source_sample_weight: float = 0.0
    inline_sample_weight: float = 0.0
    contextual_sample_weight: float = 0.0
    # At least one supplied caller frame has source; not leaf/innermost coverage.
    function_bounds_provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _MachO:
    """Verified runtime-image identity (Mach-O slice or ELF file).

    `image_uuid` is the Mach-O LC_UUID or the normalized ELF GNU build-id.
    `text_address` is the preferred image base (Mach-O __TEXT, lowest ELF PT_LOAD).
    `segments` maps file-backed virtual ranges to file offsets (ELF only).
    """
    image_uuid: str
    architecture: str
    text_address: int
    executable_ranges: list[tuple[int, int]]
    slice_offset: int
    slice_size: int
    section_names: set[str]
    function_starts: list[int]
    format: str = "macho"
    segments: list[tuple[int, int, int]] = field(default_factory=list)
    function_ranges: list[tuple[int, int]] = field(default_factory=list)
    function_bounds_provenance: dict[str, Any] = field(default_factory=dict)


_Image = _MachO


def normalize_image_id(value: Any) -> str:
    """Canonical image identity: an upper-case UUID, or an upper-case hex build-id.

    Mach-O LC_UUID values (and 16-byte build-ids) use UUID formatting; longer
    GNU build-ids (usually 20-byte SHA-1) use plain upper-case hex.
    """
    if not isinstance(value, str):
        raise ValueError("Image identity must be a string")
    text = value.strip()
    compact = text.replace("-", "")
    if not re.fullmatch(r"[0-9A-Fa-f]+", compact or "x"):
        raise ValueError(f"Invalid image identity: {value!r}")
    if len(compact) == 32:
        return str(uuid.UUID(compact)).upper()
    if "-" in text or len(compact) % 2 or not 8 <= len(compact) <= 128:
        raise ValueError(f"Invalid image identity: {value!r}")
    return compact.upper()


_ELF_MACHINES = {62: "x86_64", 183: "arm64"}


BUILD_ID_MISSING_MESSAGE = (
    "ELF GNU build-id note is missing; link with a build-id to make identity verifiable "
    "(C/C++/Rust: -Wl,--build-id; Zig: `exe.build_id = .fast` in build.zig or `--build-id=fast`)"
)


def _read_elf(stream: BinaryIO, architecture: str, *, debug_artifact: bool = False,
              require_build_id: bool = True) -> _MachO:
    """Read a 64-bit ELF image's build-id, load layout, executable sections and functions."""
    stream.seek(0, 2)
    size = stream.tell()

    def read_at(offset: int, count: int) -> bytes:
        if offset < 0 or count < 0 or offset + count > size:
            raise ValueError("Truncated ELF artifact")
        stream.seek(offset)
        data = stream.read(count)
        if len(data) != count:
            raise ValueError("Truncated ELF artifact")
        return data

    ident = read_at(0, 16)
    if ident[:4] != b"\x7fELF":
        raise ValueError("Unsupported artifact format: expected ELF")
    if ident[4] != 2:
        raise ValueError("Unsupported ELF artifact: expected ELFCLASS64")
    endian = {1: "<", 2: ">"}.get(ident[5])
    if endian is None:
        raise ValueError("Unsupported ELF data encoding")
    (e_type, e_machine, _, _, e_phoff, e_shoff, _, _, e_phentsize, e_phnum,
     e_shentsize, e_shnum, e_shstrndx) = struct.unpack(endian + "HHIQQQIHHHHHH", read_at(16, 48))
    actual_arch = _ELF_MACHINES.get(e_machine, "")
    # ELF has no x86_64h/arm64e subtype; accept those names for their base ISA.
    requested = {"x86_64h": "x86_64", "arm64e": "arm64"}.get(architecture, architecture)
    if not actual_arch or actual_arch != requested:
        raise _ArchitectureMismatch(f"ELF architecture mismatch: sampled {architecture}, artifact {actual_arch or 'unsupported'}")
    if e_type not in (2, 3):
        raise ValueError("Unsupported ELF artifact: expected a linked executable or shared object")
    segments: list[tuple[int, int, int]] = []
    load_addresses: list[int] = []
    notes: list[tuple[int, int]] = []
    if e_phnum and e_phentsize < 56:
        raise ValueError("Invalid ELF program header size")
    for index in range(e_phnum):
        p_type, p_flags, p_offset, p_vaddr, _, p_filesz, p_memsz, _ = struct.unpack(
            endian + "IIQQQQQQ", read_at(e_phoff + index * e_phentsize, 56))
        if p_type == 1:  # PT_LOAD
            if p_filesz > p_memsz:
                raise ValueError("Invalid ELF PT_LOAD sizes")
            load_addresses.append(p_vaddr)
            if p_filesz and not debug_artifact:
                if p_offset + p_filesz > size:
                    raise ValueError("ELF PT_LOAD exceeds the file")
                segments.append((p_vaddr, p_vaddr + p_filesz, p_offset))
        elif p_type == 4 and p_filesz and p_offset + p_filesz <= size:  # PT_NOTE
            notes.append((p_offset, p_filesz))
    sections = []
    if e_shnum and e_shentsize < 64:
        raise ValueError("Invalid ELF section header size")
    for index in range(e_shnum):
        sections.append(struct.unpack(endian + "IIQQQQIIQQ", read_at(e_shoff + index * e_shentsize, 64)))
    names = b""
    if sections and e_shstrndx < len(sections):
        _, sh_type, _, _, sh_offset, sh_size, *_ = sections[e_shstrndx]
        if sh_type != 8:
            names = read_at(sh_offset, sh_size)

    def section_name(offset: int) -> str:
        end = names.find(b"\0", offset)
        return names[offset:end if end >= 0 else len(names)].decode("ascii", "replace") if offset < len(names) else ""

    executable_ranges = []
    section_names = set()
    symbol_tables = {}
    for sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, _, _, sh_entsize in sections:
        if sh_type == 7 and sh_size and sh_offset + sh_size <= size:  # SHT_NOTE
            notes.append((sh_offset, sh_size))
        if sh_flags & 0x6 == 0x6 and sh_size:  # SHF_ALLOC | SHF_EXECINSTR
            executable_ranges.append((sh_addr, sh_addr + sh_size))
            section_names.add(section_name(sh_name))
        if sh_type in (2, 11) and sh_type != 8 and sh_entsize >= 24 and sh_link < len(sections):
            symbol_tables[sh_type] = (sh_offset, sh_size, sh_entsize, sections[sh_link])
    build_id = ""
    for offset, length in notes:
        data = read_at(offset, length)
        cursor = 0
        while cursor + 12 <= len(data):
            namesz, descsz, note_type = struct.unpack_from(endian + "III", data, cursor)
            name_start = cursor + 12
            desc_start = name_start + ((namesz + 3) & ~3)
            desc_end = desc_start + descsz
            if desc_end > len(data):
                break
            if note_type == 3 and data[name_start:name_start + namesz].rstrip(b"\0") == b"GNU" and descsz:
                build_id = data[desc_start:desc_end].hex()
                break
            cursor = desc_start + ((descsz + 3) & ~3)
        if build_id:
            break
    if not build_id and require_build_id:
        raise ValueError(BUILD_ID_MISSING_MESSAGE)
    function_starts: set[int] = set()
    table = symbol_tables.get(2) or symbol_tables.get(11)  # prefer .symtab over .dynsym
    if table is not None:
        sym_offset, sym_size, sym_entsize, strtab = table
        if sym_offset + sym_size <= size and strtab[1] != 8:
            symbols = read_at(sym_offset, sym_size)
            for cursor in range(0, len(symbols) - sym_entsize + 1, sym_entsize):
                _, st_info, _, st_shndx, st_value, _ = struct.unpack_from(endian + "IBBHQQ", symbols, cursor)
                if st_info & 0xF == 2 and st_shndx and st_value:  # STT_FUNC, defined
                    if any(start <= st_value < end for start, end in executable_ranges):
                        function_starts.add(st_value)
    if not load_addresses:
        raise ValueError("ELF artifact has no PT_LOAD segments")
    return _MachO(normalize_image_id(build_id) if build_id else "", actual_arch, min(load_addresses) & ~0xFFF,
                  sorted(executable_ranges), 0, size, section_names, sorted(function_starts),
                  format="elf", segments=sorted(segments))


def _read_image(stream: BinaryIO, architecture: str, *, debug_artifact: bool = False,
                require_build_id: bool = True) -> _MachO:
    """Dispatch on file magic: ELF or (universal) Mach-O.

    `require_build_id=False` admits ELF images without a GNU build-id (Zig's
    default) for diagnostics that do not claim artifact identity; their
    `uuid` is empty.
    """
    stream.seek(0)
    if stream.read(4) == b"\x7fELF":
        return _read_elf(stream, architecture, debug_artifact=debug_artifact, require_build_id=require_build_id)
    return _read_macho(stream, architecture, debug_artifact=debug_artifact)


def _architecture(cpu: int, subtype: int) -> str:
    # Capability bits are not CPU subtype bits.
    subtype &= 0x00FFFFFF
    return {(0x0100000C, 0): "arm64", (0x0100000C, 2): "arm64e",
            (0x01000007, 3): "x86_64", (0x01000007, 8): "x86_64h"}.get((cpu, subtype), "")


class _ArchitectureMismatch(ValueError):
    """A valid image does not contain the requested architecture."""


def _read_macho(stream: BinaryIO, architecture: str, *, debug_artifact: bool = False) -> _MachO:
    """Read identity, allowing MH_DSYM only for separate debug artifacts."""
    stream.seek(0, 2)
    size = stream.tell()

    def read_at(offset: int, count: int) -> bytes:
        if offset < 0 or count < 0 or offset + count > size:
            raise ValueError("Truncated Mach-O artifact")
        stream.seek(offset)
        data = stream.read(count)
        if len(data) != count:
            raise ValueError("Truncated Mach-O artifact")
        return data

    magic = read_at(0, 4)
    offset, slice_size = 0, size
    fat_formats = {b"\xca\xfe\xba\xbe": (">", False), b"\xbe\xba\xfe\xca": ("<", False),
                   b"\xca\xfe\xba\xbf": (">", True), b"\xbf\xba\xfe\xca": ("<", True)}
    if magic in fat_formats:
        endian, wide = fat_formats[magic]
        count, = struct.unpack(endian + "I", read_at(4, 4))
        entry_size = 32 if wide else 20
        if 8 + count * entry_size > size:
            raise ValueError("Truncated universal Mach-O architecture table")
        matches = []
        for index in range(count):
            entry = read_at(8 + index * entry_size, entry_size)
            cpu, subtype, start, length = struct.unpack_from(endian + ("IIQQ" if wide else "IIII"), entry)
            if _architecture(cpu, subtype) == architecture:
                matches.append((start, length))
        if not matches:
            raise _ArchitectureMismatch("Mach-O architecture mismatch: no matching universal slice")
        if len(matches) != 1:
            raise ValueError("Ambiguous universal Mach-O architecture slice")
        offset, slice_size = matches[0]
        if slice_size < 32 or offset + slice_size > size:
            raise ValueError("Truncated universal Mach-O slice")
        magic = read_at(offset, 4)
    endian = {b"\xcf\xfa\xed\xfe": "<", b"\xfe\xed\xfa\xcf": ">"}.get(magic)
    if endian is None:
        raise ValueError("Unsupported artifact format: expected 64-bit Mach-O")
    _, cpu, subtype, filetype, count, command_bytes, _, _ = struct.unpack(
        endian + "8I", read_at(offset, 32))
    actual_arch = _architecture(cpu, subtype)
    if not actual_arch or actual_arch != architecture:
        raise _ArchitectureMismatch(f"Mach-O architecture mismatch: sampled {architecture}, artifact {actual_arch or 'unsupported'}")
    if filetype not in (2, 6, 8) and not (debug_artifact and filetype == 10):
        raise ValueError("Unsupported Mach-O artifact: expected a linked runtime image"
                         + (" or MH_DSYM debug image" if debug_artifact else ""))
    if 32 + command_bytes > slice_size or count > command_bytes // 8:
        raise ValueError("Invalid Mach-O load command table")
    commands = read_at(offset + 32, command_bytes)
    cursor = 0
    image_uuid = ""
    text_address = None
    executable_ranges = []
    section_names = set()
    function_data = b""
    for _ in range(count):
        if cursor + 8 > len(commands):
            raise ValueError("Truncated Mach-O load command")
        command, length = struct.unpack_from(endian + "II", commands, cursor)
        if length < 8 or cursor + length > len(commands):
            raise ValueError("Invalid Mach-O load command size")
        if command == 0x1B:  # LC_UUID
            if length != 24 or image_uuid:
                raise ValueError("Invalid or duplicate Mach-O UUID command")
            image_uuid = str(uuid.UUID(bytes=commands[cursor + 8:cursor + 24])).upper()
        elif command == 0x26:  # LC_FUNCTION_STARTS
            if length != 16:
                raise ValueError("Invalid Mach-O function-start command")
            data_offset, data_size = struct.unpack_from(endian + "II", commands, cursor + 8)
            if data_offset + data_size > slice_size:
                raise ValueError("Truncated Mach-O function-start table")
            function_data = read_at(offset + data_offset, data_size)
        elif command == 0x19:  # LC_SEGMENT_64
            if length < 72:
                raise ValueError("Truncated Mach-O segment command")
            name = commands[cursor + 8:cursor + 24].rstrip(b"\0")
            vmaddr, = struct.unpack_from(endian + "Q", commands, cursor + 24)
            initprot, sections = struct.unpack_from(endian + "II", commands, cursor + 60)
            if 72 + sections * 80 > length:
                raise ValueError("Truncated Mach-O section table")
            if name == b"__TEXT":
                if text_address is not None:
                    raise ValueError("Duplicate Mach-O __TEXT segment")
                text_address = vmaddr
            for index in range(sections):
                section = cursor + 72 + index * 80
                address, section_size = struct.unpack_from(endian + "QQ", commands, section + 32)
                flags, = struct.unpack_from(endian + "I", commands, section + 64)
                if initprot & 4 and flags & 0x80000400:  # pure/some instructions, executable segment
                    executable_ranges.append((address, address + section_size))
                    section_names.add(commands[section:section + 16].rstrip(b"\0").decode("ascii"))
        cursor += length
    if not image_uuid or (text_address is None and not debug_artifact):
        raise ValueError("Mach-O UUID or preferred __TEXT address is missing")
    if text_address is None:
        text_address = 0
    function_starts = []
    address = text_address
    delta = shift = 0
    for byte in function_data:
        delta |= (byte & 0x7F) << shift
        if byte & 0x80:
            shift += 7
            if shift >= 64:
                raise ValueError("Invalid Mach-O function-start delta")
            continue
        if not delta:
            break
        address += delta
        function_starts.append(address)
        delta = shift = 0
    else:
        if function_data:
            raise ValueError("Unterminated Mach-O function-start table")
    return _MachO(image_uuid, actual_arch, text_address, executable_ranges, offset, slice_size,
                  section_names, function_starts)


def _select_debug_artifact(path: Path, architecture: str, image_uuid: str) -> tuple[Path, _MachO, str]:
    """Select exactly one matching file, never by executable filename."""
    if path.is_dir():
        if path.suffix != ".dSYM":
            raise ValueError("Debug artifact directory is not a .dSYM bundle")
        members = sorted((path / "Contents" / "Resources" / "DWARF").iterdir())
        if not members:
            raise ValueError("dSYM bundle has no DWARF members")
    else:
        members = [path]
    matches = []
    mismatches = []
    for member in members:
        try:
            with member.open("rb") as stream:
                metadata = _read_image(stream, architecture, debug_artifact=True)
        except _ArchitectureMismatch as error:
            mismatches.append(str(error))
            continue
        except (OSError, ValueError) as error:
            raise ValueError(f"Debug artifact member {member} is missing or malformed: {error}") from error
        if metadata.image_uuid != image_uuid:
            label = "ELF build-id" if metadata.format == "elf" else "Mach-O UUID"
            mismatches.append(f"{label} mismatch: sampled {image_uuid}, debug artifact {metadata.image_uuid}")
            continue
        matches.append((member, metadata))
    if not matches:
        raise ValueError("No matching debug artifact: " + "; ".join(dict.fromkeys(mismatches)))
    if len(matches) != 1:
        raise ValueError("Ambiguous dSYM bundle: multiple DWARF members match the sampled UUID and architecture")
    selected, metadata = matches[0]
    with selected.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return selected.resolve(), metadata, digest.hexdigest()


_SYMBOL = re.compile(r"^\s*([0-9a-fA-F]+) <(.+)>:\s*$")
_INSTRUCTION = re.compile(r"^\s*([0-9a-fA-F]+):\s+(.+?)\s*$")


_RAW_BYTES = re.compile(r"^((?:[0-9a-fA-F]{2}\s+)+)(\S.*)$")


def _verified_calls(text: str, returns: set[int], metadata: _MachO, *, raw_bytes: bool = False) -> dict[int, tuple[int, str]]:
    """Validate return PCs using decoded call boundaries, not source bias."""
    calls = {}
    ambiguous = set()
    arm = metadata.architecture in ("arm64", "arm64e")
    for line in re.finditer(r"[^\n]+", text):
        match = _INSTRUCTION.match(line.group())
        if not match:
            continue
        address = int(match.group(1), 16)
        raw = _RAW_BYTES.match(match.group(2)) if raw_bytes else None
        instruction = raw.group(2) if raw else match.group(2)
        mnemonic = instruction.split()[0].lower()
        if arm:
            if address % 4 or mnemonic not in ("bl", "blr", "blraa", "blrab", "blraaz", "blrabz"):
                continue
            end = address + 4
        else:
            # x86 instructions are variable length. Require objdump's real bytes;
            # neighboring labels or return-1 cannot establish the call boundary.
            if mnemonic not in ("call", "callq", "calll") or raw is None:
                continue
            size = len(raw.group(1).split())
            if not 1 <= size <= 15:
                continue
            end = address + size
        if end not in returns or not any(start <= address < end <= stop for start, stop in metadata.executable_ranges):
            continue
        if end in calls:
            ambiguous.add(end)
        calls[end] = (address, instruction)
    return {end: call for end, call in calls.items() if end not in ambiguous}


def _disassembly(text: str, addresses: set[int], metadata: _MachO, *, raw_bytes: bool = False) -> dict[int, tuple[str, str, list[AssemblyInstruction]]]:
    """Keep exact hits, with neighbors only inside proven function bounds."""
    result = {}
    preceding: deque[AssemblyInstruction] = deque(maxlen=2)
    following: list[tuple[list[AssemblyInstruction], int]] = []
    symbol = ""
    symbol_end = None
    for line_match in re.finditer(r"[^\n]+", text):
        line = line_match.group()
        header = _SYMBOL.match(line)
        if header or line.startswith("Disassembly of section "):
            symbol = header.group(2) if header else ""
            symbol_end = None
            if header:
                symbol_start = int(header.group(1), 16)
                if metadata.function_ranges:
                    index = bisect_right(metadata.function_ranges, (symbol_start, float("inf")))
                    if index and metadata.function_ranges[index - 1][0] == symbol_start:
                        symbol_end = metadata.function_ranges[index - 1][1]
                else:
                    index = bisect_right(metadata.function_starts, symbol_start)
                    if index and metadata.function_starts[index - 1] == symbol_start:
                        for section_start, section_end in metadata.executable_ranges:
                            if section_start <= symbol_start < section_end:
                                symbol_end = min(section_end, metadata.function_starts[index]) if index < len(metadata.function_starts) else section_end
                                break
            # LLVM synthesizes section-name symbols for stripped sections. They
            # do not prove a function boundary, so publish no neighboring context.
            if symbol in metadata.section_names:
                symbol = ""
            preceding.clear()
            following.clear()
            continue
        match = _INSTRUCTION.match(line)
        if not match:
            continue
        address = int(match.group(1), 16)
        if symbol_end is not None and address >= symbol_end:
            symbol = ""
            symbol_end = None
            preceding.clear()
            following.clear()
        raw = _RAW_BYTES.match(match.group(2)) if raw_bytes else None
        instruction = raw.group(2) if raw else match.group(2)
        if instruction.startswith((".", "<unknown>", "unknown")):
            preceding.clear()
            following.clear()
            continue
        item = AssemblyInstruction(hex(address), instruction)
        for context, _ in following:
            context.append(item)
        following = [(context, remaining - 1) for context, remaining in following if remaining > 1]
        if address in addresses:
            context = [*preceding, item] if symbol and symbol_end is not None else [item]
            result[address] = (symbol, instruction, context)
            if symbol and symbol_end is not None:
                following.append((context, 2))
        preceding.append(item)
    return result


def _symbolized_frames(text: str, addresses: set[int]) -> dict[int, tuple[list[InlineFrame], str]]:
    decoder = json.JSONDecoder()
    cursor = 0
    records = {}
    while cursor < len(text):
        if text[cursor].isspace():
            cursor += 1
            continue
        record, cursor = decoder.raw_decode(text, cursor)
        if not isinstance(record, dict) or not isinstance(record.get("Address"), str):
            raise ValueError("llvm-symbolizer JSON record has no address")
        address = int(record["Address"], 0)
        if address not in addresses or address in records:
            raise ValueError("llvm-symbolizer returned an unexpected or duplicate address")
        symbols = record.get("Symbol", [])
        if not isinstance(symbols, list):
            raise ValueError("llvm-symbolizer JSON has an invalid inline chain")
        frames = []
        for frame in symbols:
            if not isinstance(frame, dict):
                raise ValueError("llvm-symbolizer JSON has an invalid inline frame")
            function, filename = frame.get("FunctionName", ""), frame.get("FileName", "")
            line, column = frame.get("Line", 0), frame.get("Column", 0)
            if not isinstance(function, str) or not isinstance(filename, str) or not isinstance(line, int) or not isinstance(column, int):
                raise ValueError("llvm-symbolizer JSON has invalid inline frame fields")
            frames.append(InlineFrame(function, filename, line, column))
        if record.get("Error"):
            reason = f"DWARF symbolization failed: {record['Error']}"
        elif not frames or any(not f.file or f.file == "??" or f.line <= 0 for f in frames):
            reason = "DWARF source/inline evidence is missing or incomplete"
        else:
            reason = ""
        records[address] = (frames, reason)
    return records


_ATOS_FRAME = re.compile(r"^(.*?) \(in .+?\)(?: \((.*)\)| \+ (?:0x[0-9a-fA-F]+|\d+))?$")
_SOURCE_LOCATION = re.compile(r"^(.+?):(\d+)(?::(\d+))?$")


def _atos_frames(text: str, addresses: list[int]) -> dict[int, tuple[list[InlineFrame], str]]:
    # -d separates address groups, not inline frames. A trailing delimiter is
    # required so an incomplete last group cannot shift attribution silently.
    groups = text.split("\x1f")
    if len(groups) != len(addresses) + 1 or groups[-1].strip():
        raise ValueError("atos address-group count or trailing delimiter mismatch")
    records = {}
    for address, group in zip(addresses, groups):
        frames = []
        malformed = False
        for row in group.split("\n"):
            row = row.strip()
            if not row:
                continue
            match = _ATOS_FRAME.fullmatch(row)
            if not match:
                # atos can echo an unresolved PC instead of a frame.
                if not re.fullmatch(r"0x[0-9a-fA-F]+", row):
                    malformed = True
                continue
            function, location = match.groups()
            source = _SOURCE_LOCATION.fullmatch(location) if location else None
            frames.append(InlineFrame(
                function, source.group(1) if source else "",
                int(source.group(2)) if source else 0,
                int(source.group(3) or 0) if source else 0,
            ))
            if location and source is None:
                malformed = True
        reason = ""
        if malformed:
            reason = "atos returned an unrecognized frame; DWARF inline evidence is incomplete"
        elif not frames or any(not f.file or f.file == "??" or f.line <= 0 for f in frames):
            reason = "DWARF source/inline evidence is missing or incomplete"
        records[address] = (frames, reason)
    symbols = [frame.function for frames, _ in records.values() for frame in frames]
    if symbols:
        from .hotspot import demangle_symbols

        demangled = demangle_symbols(symbols)
        for frames, _ in records.values():
            for frame in frames:
                frame.function = demangled.get(frame.function, frame.function)
    return records


def _run_tool(command: list[str], *, input_text: str | None = None) -> tuple[str, str]:
    try:
        result = subprocess.run(command, input=input_text, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        return "", f"{Path(command[0]).name} unavailable: {error}"
    if result.returncode:
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        return "", f"{Path(command[0]).name} failed: {detail}"
    return result.stdout, result.stderr.strip()


def populate_dwarf_function_ranges(metadata: _MachO, debug_path: Path, expected_sha256: str) -> None:
    """Augment missing Mach-O starts with independently verified explicit ends."""
    if metadata.format != "macho" or metadata.function_starts or metadata.function_ranges:
        return
    provenance: dict[str, Any] = {
        "available": False, "method": "dwarf_subprogram_low_high_pc",
        "limitations": "Only nonoverlapping contiguous concrete subprogram low_pc/high_pc ranges are supported.",
    }
    metadata.function_bounds_provenance = provenance
    try:
        selected, _, digest = _select_debug_artifact(debug_path, metadata.architecture, metadata.image_uuid)
        if digest != expected_sha256:
            raise ValueError("DWARF artifact SHA256 changed before function-bound recovery")
        from .ir_asm_analyzer import _find_llvm_tool
        from .dwarf_ranges import concrete_subprogram_ranges

        tool = _find_llvm_tool("llvm-dwarfdump") or _find_llvm_tool("dwarfdump")
        if not tool:
            raise ValueError("llvm-dwarfdump unavailable for concrete function bounds")
        command = [tool, "--debug-info", "--show-form", f"--arch={metadata.architecture}", str(selected)]
        text, warning = _run_tool(command)
        if not text or warning:
            raise ValueError(warning or "No DWARF subprogram information")
        ranges = concrete_subprogram_ranges(text, metadata.executable_ranges)
        with selected.open("rb") as stream:
            after = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                after.update(block)
        if after.hexdigest() != digest:
            raise ValueError("DWARF artifact SHA256 changed during function-bound recovery")
        metadata.function_ranges = ranges
        provenance.update({
            "available": True, "debug_artifact_path": str(selected),
            "debug_artifact_sha256": digest, "image_uuid": metadata.image_uuid,
            "architecture": metadata.architecture, "tool_command": command,
            "range_count": len(ranges), "ranges": ranges,
        })
    except (OSError, ValueError, RuntimeError) as error:
        provenance["unavailable_reason"] = str(error)


def _disassemble_artifact(tool: str, path: Path, metadata: _MachO, *, raw_bytes: bool = False) -> tuple[str, str]:
    command = [tool, "--disassemble", "--demangle"]
    if metadata.format != "elf":
        command.append(f"--arch={metadata.architecture}")
    if not raw_bytes:
        command.append("--no-show-raw-insn")
    if not metadata.slice_offset:
        return _run_tool([*command, str(path)])
    # LLVM dispatches universal inputs to a different Mach-O backend that only
    # disassembles __text and emits different headings. Extract the verified slice
    # so all executable sections and symbol headings use the generic backend.
    try:
        with tempfile.NamedTemporaryFile(suffix=".macho") as selected, path.open("rb") as source:
            source.seek(metadata.slice_offset)
            remaining = metadata.slice_size
            while remaining:
                block = source.read(min(remaining, 1024 * 1024))
                if not block:
                    return "", "Mach-O slice became truncated before disassembly"
                selected.write(block)
                remaining -= len(block)
            selected.flush()
            return _run_tool([*command, selected.name])
    except OSError as error:
        return "", f"Mach-O slice disassembly unavailable: {error}"


def _preserves_inline_chain(existing: list[InlineFrame], chain: list[InlineFrame]) -> bool:
    """Require fallback ancestry to retain every already supplied known frame."""
    candidates = iter(chain)
    for old in existing:
        if not old.function or old.function == "??":
            continue
        for new in candidates:
            if new.function != old.function:
                continue
            if old.file and old.file != "??" and new.file != old.file:
                continue
            if old.line > 0 and new.line != old.line:
                continue
            if old.column > 0 and new.column > 0 and new.column != old.column:
                continue
            if not new.column:
                new.column = old.column
            break
        else:
            return False
    return True


def resolve_sampled_code(
    binary_path: str | Path,
    address_weights: dict[int, float],
    *,
    runtime_load_address: int,
    image_uuid: str,
    architecture: str,
    total_sample_weight: float,
    debug_file: str | Path | None = None,
    caller_context_weights: dict[int, dict[NativeCaller, float]] | None = None,
) -> SampledCodeReport:
    """Resolve all PCs against one UUID/architecture-verified release artifact.

    Availability and mapped weight refer to exact instructions. Missing DWARF is
    independently explicit on each site and in warnings; it never erases proven
    assembly, and inline frames never multiply the sampled weight.
    Source coverage requires the innermost location; inline coverage counts sites
    with two or more supplied frames, not proof of complete inline ancestry.
    """
    if not math.isfinite(total_sample_weight) or total_sample_weight < 0:
        raise ValueError("total_sample_weight must be finite and nonnegative")
    if runtime_load_address < 0:
        raise ValueError("runtime_load_address must be nonnegative")
    if any(address < 0 or not math.isfinite(weight) or weight < 0 for address, weight in address_weights.items()):
        raise ValueError("Sample addresses and finite weights must be nonnegative")
    if caller_context_weights is not None:
        for address, contexts in caller_context_weights.items():
            if address not in address_weights:
                raise ValueError("Caller contexts require a sampled leaf PC")
            if any(not math.isfinite(weight) or weight < 0 for weight in contexts.values()):
                raise ValueError("Caller context weights must be finite and nonnegative")
            if sum(contexts.values()) > address_weights[address]:
                raise ValueError("Caller context weights exceed their sampled leaf weight")
    path = Path(binary_path).expanduser().resolve()
    report = SampledCodeReport(
        artifact_path=str(path), image_uuid=image_uuid, architecture=architecture,
        runtime_load_address=hex(runtime_load_address), total_sample_weight=total_sample_weight,
        sites=[SampledInstruction(hex(address), "", weight,
                                  100.0 * weight / total_sample_weight if total_sample_weight else 0.0,
                                  "", None, [], [], "")
               for address, weight in sorted(address_weights.items(), key=lambda pair: (-pair[1], pair[0]))],
    )
    native_contexts = []
    if caller_context_weights is not None:
        for site in report.sites:
            contexts = caller_context_weights.get(int(site.runtime_address, 16), {})
            for native, weight in contexts.items():
                context = CallerContext(
                    weight, 100 * weight / total_sample_weight if total_sample_weight else 0.0,
                    hex(native.return_address) if native.return_address is not None else "",
                    unavailable_reason=native.unavailable_reason,
                )
                site.caller_contexts.append(context)
                native_contexts.append((native, context, site))
            missing = site.sample_weight - sum(contexts.values())
            if missing:
                site.caller_contexts.append(CallerContext(
                    missing, 100 * missing / total_sample_weight if total_sample_weight else 0.0,
                    unavailable_reason="Native caller context is missing",
                ))

    def unavailable(reason: str) -> SampledCodeReport:
        report.unavailable_reason = reason
        for site in report.sites:
            site.unavailable_reason = reason
            for context in site.caller_contexts:
                context.unavailable_reason = reason
        return report

    try:
        requested_uuid = normalize_image_id(image_uuid)
    except (ValueError, AttributeError):
        return unavailable("Sampled image UUID/build-id is missing or invalid")
    report.image_uuid = requested_uuid
    if architecture not in ("arm64", "arm64e", "x86_64", "x86_64h"):
        return unavailable(f"Unsupported sampled architecture: {architecture}")
    try:
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
            report.artifact_sha256 = digest.hexdigest()
            metadata = _read_image(stream, architecture)
    except (OSError, ValueError) as error:
        return unavailable(f"Artifact identity unavailable: {error}")
    if metadata.image_uuid != requested_uuid:
        label = "ELF build-id" if metadata.format == "elf" else "Mach-O UUID"
        return unavailable(f"{label} mismatch: sampled {requested_uuid}, artifact {metadata.image_uuid}")
    debug_path = None
    debug_reason = ""
    try:
        if debug_file is not None:
            selected = Path(debug_file).expanduser().resolve()
        elif metadata.format == "elf":
            # Distribution convention for separate debug files keyed by build-id.
            build_id = metadata.image_uuid.replace("-", "").lower()
            selected = Path("/usr/lib/debug/.build-id") / build_id[:2] / f"{build_id[2:]}.debug"
        else:
            selected = Path(f"{path}.dSYM")
        if debug_file is not None or selected.exists() or selected.is_symlink():
            debug_path, debug_metadata, debug_digest = _select_debug_artifact(selected, architecture, requested_uuid)
            report.debug_artifact_path = str(debug_path)
            report.debug_artifact_sha256 = debug_digest
            report.debug_image_uuid = debug_metadata.image_uuid
    except (OSError, ValueError, RuntimeError) as error:
        debug_reason = f"DWARF debug artifact rejected: {error}; executable fallback is disabled"
        report.warnings.append(debug_reason)
    slide = runtime_load_address - metadata.text_address
    return_contexts = {}
    for native, context, site in native_contexts:
        if context.unavailable_reason:
            continue
        try:
            caller_uuid = normalize_image_id(native.image_uuid)
        except (ValueError, AttributeError):
            caller_uuid = ""
        if (caller_uuid != requested_uuid or native.architecture != architecture
                or native.runtime_load_address != runtime_load_address):
            context.unavailable_reason = "Native caller image UUID/architecture/load does not match the selected artifact"
        elif native.return_address is None or native.return_address < 0:
            context.unavailable_reason = "Native caller return address is missing or invalid"
        else:
            return_contexts.setdefault(native.return_address - slide, []).append((context, site))
    candidates = {}
    for site in report.sites:
        address = int(site.runtime_address, 16) - slide
        site.object_address = hex(address)
        if not any(start <= address < end for start, end in metadata.executable_ranges):
            site.unavailable_reason = "Sampled PC is outside the artifact's executable sections"
        else:
            candidates[address] = site
    if not candidates:
        report.unavailable_reason = "No sampled PCs in the artifact's executable sections" if report.sites else "No sampled PCs"
        for site in report.sites:
            for context in site.caller_contexts:
                if not context.unavailable_reason:
                    context.unavailable_reason = report.unavailable_reason
        return report

    # The analyzer imports hotspot, which imports this module: keep this lazy.
    from .ir_asm_analyzer import _find_llvm_tool

    objdump = _find_llvm_tool("llvm-objdump")
    symbolizer = _find_llvm_tool("llvm-symbolizer") if not debug_reason else None
    if not debug_reason:
        populate_dwarf_function_ranges(
            metadata, debug_path or path,
            report.debug_artifact_sha256 if debug_path else report.artifact_sha256,
        )
        report.function_bounds_provenance = metadata.function_bounds_provenance
        if metadata.function_bounds_provenance.get("available") is False:
            report.warnings.append(
                "Native function bounds unavailable: " + metadata.function_bounds_provenance["unavailable_reason"]
            )
    instructions = {}
    calls = {}
    assembly_reason = "llvm-objdump is unavailable; exact release instructions cannot be recovered"
    if objdump:
        raw_bytes = bool(return_contexts) and architecture.startswith("x86_64")
        text, warning = _disassemble_artifact(objdump, path, metadata, raw_bytes=raw_bytes)
        if warning:
            report.warnings.append(warning)
        if return_contexts:
            calls = _verified_calls(text, set(return_contexts), metadata, raw_bytes=raw_bytes)
        instructions = _disassembly(text, set(candidates), metadata, raw_bytes=raw_bytes)
        assembly_reason = warning or "No exact instruction boundary at the sampled PC"
    else:
        report.warnings.append(assembly_reason)
    call_contexts = {}
    for return_address, contexts in return_contexts.items():
        call = calls.get(return_address)
        for context, site in contexts:
            if call is None:
                context.unavailable_reason = "No verified call instruction ending at the native return address"
            else:
                address, instruction = call
                context.callsite_address = hex(address)
                context.instruction = instruction
                call_contexts.setdefault(address, []).append((context, site))
    symbol_addresses = set(candidates) | set(call_contexts)
    frames = {}
    provenance = {}
    dwarf_reason = debug_reason or "llvm-symbolizer is unavailable; LLVM DWARF evidence cannot be recovered"
    if symbolizer:
        ordered_addresses = sorted(symbol_addresses)
        for start in range(0, len(ordered_addresses), 256):
            batch = set(ordered_addresses[start:start + 256])
            text, warning = _run_tool(
                [symbolizer, f"--obj={debug_path or path}", f"--default-arch={architecture}", "--output-style=JSON", "--inlines", "--demangle"],
                input_text="".join(f"{hex(address)}\n" for address in sorted(batch)),
            )
            if warning and warning not in report.warnings:
                report.warnings.append(warning)
            try:
                recovered = _symbolized_frames(text, batch)
                frames.update(recovered)
                provenance.update({address: "llvm-symbolizer" for address, (chain, _) in recovered.items() if chain})
                dwarf_reason = warning or "llvm-symbolizer returned no DWARF evidence for the address"
            except ValueError as error:
                dwarf_reason = f"Invalid llvm-symbolizer output: {error}"
                report.warnings.append(dwarf_reason)
    elif dwarf_reason not in report.warnings:
        report.warnings.append(dwarf_reason)
    incomplete = [address for address in sorted(symbol_addresses)
                  if address not in frames or frames[address][1]]
    # atos is a macOS Mach-O tool; ELF evidence relies on llvm-symbolizer alone.
    if incomplete and not debug_reason and metadata.format != "elf":
        atos = _find_llvm_tool("atos")
        # argv stays bounded even for traces with many thousands of unique PCs.
        # There is no total address cap and no per-address inline-frame cap.
        for start in range(0, len(incomplete), 256):
            batch = incomplete[start:start + 256]
            recovered = {}
            fallback_reason = "atos is unavailable; DWARF inline evidence cannot be recovered"
            if atos:
                text, warning = _run_tool([
                    atos, "-i", "-d", "\x1f", "-fullPath", "-arch", architecture,
                    "-o", str(debug_path or path),
                    "-l", hex(metadata.text_address if debug_path else runtime_load_address),
                    *(hex(address) if debug_path else hex(address + slide) for address in batch),
                ])
                if warning and warning not in report.warnings:
                    report.warnings.append(warning)
                try:
                    recovered = _atos_frames(text, batch)
                except ValueError as error:
                    fallback_reason = warning or f"Invalid atos output: {error}"
            for address in batch:
                existing, existing_reason = frames.get(address, ([], dwarf_reason))
                chain, reason = recovered.get(address, ([], fallback_reason))
                # Source completeness alone cannot prove stack completeness.
                # Preserve supplied ancestry before preferring richer locations.
                old_quality = (sum(bool(f.file and f.file != "??" and f.line > 0) for f in existing),
                               sum(bool(f.file and f.file != "??") for f in existing), len(existing))
                new_quality = (sum(bool(f.file and f.file != "??" and f.line > 0) for f in chain),
                               sum(bool(f.file and f.file != "??") for f in chain), len(chain))
                compatible = _preserves_inline_chain(existing, chain)
                if chain and compatible and (not reason or new_quality > old_quality):
                    frames[address] = (chain, reason)
                    provenance[address] = "atos"
                else:
                    if chain and not compatible:
                        reason = "; ".join(filter(None, (reason, "atos inline chain does not preserve supplied LLVM ancestry")))
                    reasons = list(dict.fromkeys(filter(None, (existing_reason, reason))))
                    frames[address] = (existing, "; ".join(reasons))
    for address, site in candidates.items():
        reasons = []
        if address in instructions:
            site.symbol, site.instruction, site.context = instructions[address]
            report.available = True
            report.mapped_sample_weight += site.sample_weight
        else:
            reasons.append(assembly_reason)
        site.inline_frames, reason = frames.get(address, ([], dwarf_reason))
        site.symbolizer = provenance.get(address, "")
        if site.inline_frames:
            site.source_status = ("available" if all(f.file and f.file != "??" and f.line > 0
                                                     for f in site.inline_frames) else
                                  "partial" if any((f.file and f.file != "??") or f.line > 0
                                                   for f in site.inline_frames) else "unavailable")
            if site.instruction is not None:
                inner = site.inline_frames[0]
                if inner.file and inner.file != "??" and inner.line > 0:
                    report.source_sample_weight += site.sample_weight
                if len(site.inline_frames) >= 2:
                    report.inline_sample_weight += site.sample_weight
        if site.inline_frames:
            site.symbol = site.inline_frames[0].function or site.symbol
        if reason:
            reasons.append(reason)
            if reason not in report.warnings:
                report.warnings.append(reason)
        site.unavailable_reason = "; ".join(reasons)
    for address, contexts in call_contexts.items():
        chain, reason = frames.get(address, ([], dwarf_reason))
        for context, site in contexts:
            context.inline_frames = chain
            context.symbolizer = provenance.get(address, "")
            context.unavailable_reason = reason
            if chain:
                context.source_status = ("available" if all(f.file and f.file != "??" and f.line > 0 for f in chain)
                                         else "partial" if any((f.file and f.file != "??") or f.line > 0 for f in chain)
                                         else "unavailable")
                if site.instruction is not None and any(f.file and f.file != "??" and f.line > 0 for f in chain):
                    report.contextual_sample_weight += context.sample_weight
    if report.source_sample_weight < report.mapped_sample_weight:
        report.warnings.append(
            f"DWARF innermost source coverage: {report.source_sample_weight:g} of "
            f"{report.mapped_sample_weight:g} exact-instruction sample weight; missing locations are not inferred")
    if not report.available:
        report.unavailable_reason = assembly_reason
    return report


def read_artifact_identity(binary_path: str | Path, architecture: str) -> tuple[str, int]:
    """Return the selected image's UUID/build-id and preferred base address.

    Mach-O: LC_UUID and __TEXT. ELF: GNU build-id and lowest PT_LOAD address.
    Invalid/unsupported images raise ValueError; file access errors raise OSError.
    """
    with Path(binary_path).expanduser().open("rb") as stream:
        metadata = _read_image(stream, architecture)
    return metadata.image_uuid, metadata.text_address
