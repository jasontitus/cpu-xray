"""Decoder-backed register RAW evidence on one verified release CFG cycle."""
from __future__ import annotations

from pathlib import Path
import struct
from typing import Any

from . import release_compare
from . import sampled_mca as selection


_LIMITATIONS = [
    "Path-specific static register RAW dependencies, not measured latency, a critical path, or a causal bottleneck.",
    "PC heat selects a CFG candidate; it does not prove that this path or its edges executed, or their frequency.",
    "Memory aliasing, store/load dependencies, and dependencies through memory remain unproven.",
    "Decoder-declared architectural reads include value-independent operations; zero idioms, renaming, and execution-port behavior are not modeled.",
    "Calls, indirect transfers, conditional/variable-width writes, SIMD lane accesses, scalable vectors, and unreviewed opcodes fail closed.",
    "AArch64 NZCV reads are tracked as one architectural register, not condition-specific individual flag bits.",
    "AArch64 conditional compares retain all decoder-declared possible inputs; no condition truth or selected NZCV value is inferred.",
    "FP control/status dependencies omitted by decoder metadata remain unproven; affected instructions explicitly make complete chain confidence partial.",
    "Current source/build correspondence and complete DWARF inline ancestry are not inferred.",
]

# Instruction IDs, operand access, implicit access, and flag effects come from
# Capstone, never from assembly-text register or mnemonic matching. The bounded
# ID sets exclude semantics not represented by our fixed-width alias model.
# Documented decoder corrections below use instruction IDs and operand metadata,
# never assembly text.
_X86 = """MOV MOVABS MOVZX MOVSX MOVSXD LEA ADD ADC SUB SBB AND OR XOR NOT NEG
INC DEC CMP TEST IMUL MUL BSWAP NOP
MOVDQA MOVDQU MOVAPS MOVUPS MOVAPD MOVUPD
PADDB PADDW PADDD PADDQ PSUBB PSUBW PSUBD PSUBQ PAND PANDN POR PXOR
PCMPEQB PCMPEQW PCMPEQD PCMPEQQ PCMPGTB PCMPGTW PCMPGTD PCMPGTQ
PSHUFB PSHUFD PSHUFLW PSHUFHW PSLLDQ PSRLDQ
PUNPCKHBW PUNPCKHWD PUNPCKHDQ PUNPCKHQDQ PUNPCKLBW PUNPCKLWD PUNPCKLDQ PUNPCKLQDQ
PACKSSWB PACKSSDW PACKUSWB PACKUSDW PMULLW PMULLD PMULUDQ PMADDWD PMADDUBSW
PMINUB PMINSW PMINUD PMINSD PMAXUB PMAXSW PMAXUD PMAXSD
PTEST PMOVMSKB SHUFPS SHUFPD ADDPS ADDPD SUBPS SUBPD MULPS MULPD DIVPS DIVPD
ANDPS ANDPD ANDNPS ANDNPD ORPS ORPD XORPS XORPD
SHL SHR SAR ROL ROR SHLX SHRX SARX RORX ANDN BLSR BLSI BLSMSK BZHI PDEP PEXT
TZCNT LZCNT POPCNT MOVD MOVQ
SETA SETAE SETB SETBE SETE SETNE SETG SETGE SETL SETLE SETO SETNO SETP SETNP SETS SETNS
CMOVA CMOVAE CMOVB CMOVBE CMOVE CMOVNE CMOVG CMOVGE CMOVL CMOVLE CMOVO CMOVNO CMOVP CMOVNP CMOVS CMOVNS
JMP JA JAE JB JBE JE JNE JG JGE JL JLE JO JNO JP JNP JS JNS JRCXZ JECXZ""".split()
_X86_CMOV = [name for name in _X86 if name.startswith("CMOV")]
_X86_SHIFT_FLAGS = ["SHL", "SHR", "SAR", "ROL", "ROR"]
_ARM = """ADD ADDS ADC ADCS SUB SUBS SBC SBCS NEG NEGS NGC NGCS CMP CMN CCMP CCMN
AND ANDS ORR ORN EOR EON BIC BICS TST MOV MOVZ MOVN MOVK MVN
MUL MADD MSUB MNEG SMULL UMULL SMADDL UMADDL SMSUBL UMSUBL
SDIV UDIV LSL LSR ASR ROR EXTR CLZ CLS RBIT REV REV16 REV32
SXTB SXTH SXTW UXTB UXTH UXTW CSEL CSINC CSINV CSNEG CSET CSETM CINC CINV CNEG
ADR ADRP LDR LDUR LDRB LDURB LDRH LDURH LDRSB LDURSB LDRSH LDURSH LDRSW LDURSW
STR STUR STRB STURB STRH STURH LDP STP LDNP STNP
FMOV FADD FSUB FMUL FDIV FNEG FABS FSQRT FMAX FMIN FMAXNM FMINNM
ABS SQABS UABD SABD UMAX UMIN SMAX SMIN CMEQ CMGT CMGE CMHI CMHS CMTST
ADDP ADDV UADDLV SADDLV UMAXV UMINV SMAXV SMINV CNT NOT USHR UQSUB MOVI SHRN
ZIP1 ZIP2 UZP1 UZP2 TRN1 TRN2 EXT TBL TBX
B CBZ CBNZ TBZ TBNZ NOP""".split()


def _decoder(isa: str):
    try:
        import capstone as cs
    except ImportError as error:
        raise ValueError("Capstone unavailable; install metal-xray[dependencies] (or pip install -e '.[dependencies]')") from error
    if cs.__version__.split(".")[0] != "5":
        raise ValueError("Dependency analysis requires supported Capstone 5 metadata")
    if isa == "x86_64":
        from capstone import x86_const as constants
        architecture, mode = cs.CS_ARCH_X86, cs.CS_MODE_64
        names = _X86 + ["V" + name for name in _X86 if name.startswith(("P", "MOV", "SHUF", "ADD", "SUB", "MUL", "DIV", "AND", "OR", "XOR"))]
        prefix = "X86_INS_"
    elif isa == "aarch64":
        from capstone import arm64_const as constants
        architecture, mode = cs.CS_ARCH_ARM64, cs.CS_MODE_LITTLE_ENDIAN
        names, prefix = _ARM, "ARM64_INS_"
    else:
        raise ValueError("Dependency analysis supports aarch64 and x86_64 only")
    try:
        decoder = cs.Cs(architecture, mode)
        decoder.detail = True
    except cs.CsError as error:
        raise ValueError(f"Capstone decoder unavailable: {error}") from error
    supported = {getattr(constants, prefix + name) for name in names if hasattr(constants, prefix + name)}
    return cs, constants, decoder, supported


def _aliases(isa: str) -> dict[str, tuple[str, int, int, int]]:
    # canonical register, low bit, read width, architectural write width
    aliases = {}
    if isa == "x86_64":
        for full, low32, low16, low8, high8 in (
            ("rax", "eax", "ax", "al", "ah"), ("rbx", "ebx", "bx", "bl", "bh"),
            ("rcx", "ecx", "cx", "cl", "ch"), ("rdx", "edx", "dx", "dl", "dh"),
            ("rsi", "esi", "si", "sil", ""), ("rdi", "edi", "di", "dil", ""),
            ("rbp", "ebp", "bp", "bpl", ""), ("rsp", "esp", "sp", "spl", ""),
        ):
            for name, low, width, write in ((full, 0, 64, 64), (low32, 0, 32, 64),
                                           (low16, 0, 16, 16), (low8, 0, 8, 8), (high8, 8, 8, 8)):
                if name:
                    aliases[name] = (full, low, width, write)
        for index in range(8, 16):
            for suffix, width, write in (("", 64, 64), ("d", 32, 64), ("w", 16, 16), ("b", 8, 8)):
                aliases[f"r{index}{suffix}"] = (f"r{index}", 0, width, write)
        for index in range(32):
            for kind, width in (("xmm", 128), ("ymm", 256), ("zmm", 512)):
                aliases[f"{kind}{index}"] = (f"zmm{index}", 0, width, width)
        aliases.update({"rip": ("rip", 0, 64, 64), "eip": ("rip", 0, 32, 64)})
    else:
        for index in range(31):
            aliases[f"x{index}"] = (f"x{index}", 0, 64, 64)
            aliases[f"w{index}"] = (f"x{index}", 0, 32, 64)
        aliases.update({"sp": ("sp", 0, 64, 64), "wsp": ("sp", 0, 32, 64),
                        "fp": ("x29", 0, 64, 64), "lr": ("x30", 0, 64, 64),
                        "nzcv": ("nzcv", 0, 4, 4)})
        for index in range(32):
            for kind, width in (("b", 8), ("h", 16), ("s", 32), ("d", 64), ("q", 128), ("v", 128)):
                aliases[f"{kind}{index}"] = (f"v{index}", 0, width, 128)
    return aliases


def _span(register: str, low: int, width: int, *, defined: bool = True) -> dict:
    return {"register": register, "bit_start": low, "bit_end": low + width, "defined": defined}


def _accesses(insn, isa, cs, constants, aliases):
    reads, writes = insn.regs_access()
    raw_reads = [insn.reg_name(reg) for reg in reads]
    raw_writes = [insn.reg_name(reg) for reg in writes]
    operands = insn.operands
    access = [op.access for op in operands]
    adjustments = []
    unproven = []
    if isa == "aarch64" and insn.id in (constants.ARM64_INS_CCMP, constants.ARM64_INS_CCMN):
        # Both outcomes define all NZCV bits: either the comparison result or
        # the immediate fallback. The old flags select that outcome; operand
        # reads remain conservative even when the condition could be false.
        # Accept only decoder-backed accesses, never infer a missing flag read.
        types = [op.type for op in operands]
        if types not in ([cs.CS_OP_REG, cs.CS_OP_REG, cs.CS_OP_IMM],
                         [cs.CS_OP_REG, cs.CS_OP_IMM, cs.CS_OP_IMM]):
            raise ValueError("Unsupported conditional compare operand form")
        if (not insn.update_flags or constants.ARM64_REG_NZCV not in reads
                or constants.ARM64_REG_NZCV not in writes):
            raise ValueError("Decoder omitted conditional compare NZCV read/write effects")
        if any(op.type == cs.CS_OP_REG and (mode != cs.CS_AC_READ or op.reg not in reads)
               for op, mode in zip(operands, access)):
            raise ValueError("Decoder omitted conditional compare source read")
    if isa == "aarch64" and insn.id in (constants.ARM64_INS_TBL, constants.ARM64_INS_TBX):
        if not 3 <= len(operands) <= 6 or any(op.type != cs.CS_OP_REG for op in operands):
            raise ValueError("Unsupported table lookup operand form")
        # Capstone 5 omits access metadata after the fourth operand. All table
        # registers and the index register are sources, for both TBL and TBX.
        for index in range(1, len(operands)):
            if not access[index]:
                access[index] = cs.CS_AC_READ
                if operands[index].reg not in reads:
                    reads.append(operands[index].reg)
                adjustments.append({
                    "reason": "Table lookup source read omitted by Capstone 5",
                    "reference": "https://www.scs.stanford.edu/~zyedidia/arm64/tbl_advsimd.html",
                })
    if isa == "aarch64" and insn.id in (constants.ARM64_INS_USHR, constants.ARM64_INS_TBL):
        # Capstone 5 marks these destinations read/write. Neither accumulates
        # its old destination (unlike USRA/TBX); aliased sources still read it.
        shift = insn.id == constants.ARM64_INS_USHR
        name = "USHR" if shift else "TBL"
        types = [op.type for op in operands]
        valid_form = (types == [cs.CS_OP_REG, cs.CS_OP_REG, cs.CS_OP_IMM] if shift
                      else 3 <= len(types) <= 6 and all(t == cs.CS_OP_REG for t in types))
        if not valid_form:
            raise ValueError(f"Unsupported {name} operand form")
        if access[0] & cs.CS_AC_READ:
            access[0] = cs.CS_AC_WRITE
            destination = operands[0].reg
            source_reads = {op.reg for op, mode in zip(operands, access) if op.type == cs.CS_OP_REG and mode & cs.CS_AC_READ}
            reads = [reg for reg in reads if reg != destination or reg in source_reads or reg in insn.regs_read]
            adjustments.append({
                "reason": f"{name} does not read its old destination; corrected Capstone 5 read/write annotation",
                "reference": f"https://www.scs.stanford.edu/~zyedidia/arm64/{name.lower()}_advsimd.html",
            })
    if isa == "aarch64":
        if insn.id in (constants.ARM64_INS_UQSUB, constants.ARM64_INS_SQABS):
            unproven.append("Cumulative FPSR.QC saturation update is not represented by decoder register metadata")
        elif insn.id in {getattr(constants, "ARM64_INS_" + name) for name in
                         ("FADD", "FSUB", "FMUL", "FDIV", "FSQRT", "FMAX", "FMIN", "FMAXNM", "FMINNM")}:
            unproven.append("FP control/status and exception-state dependencies are not represented by decoder register metadata")
    elif insn.id in {getattr(constants, "X86_INS_" + name) for name in
                    ("ADDPS", "ADDPD", "SUBPS", "SUBPD", "MULPS", "MULPD", "DIVPS", "DIVPD",
                     "VADDPS", "VADDPD", "VSUBPS", "VSUBPD", "VMULPS", "VMULPD", "VDIVPS", "VDIVPD")}:
        unproven.append("MXCSR control/status and exception-state dependencies are not represented by decoder register metadata")
    conditional_flags = False
    if isa == "x86_64":
        if insn.id in {getattr(constants, "X86_INS_" + name) for name in _X86_CMOV}:
            # CMOVcc keeps the old destination when its condition is false, so the
            # result depends on that value. Capstone 5 marks the destination write-only.
            if not operands or operands[0].type != cs.CS_OP_REG:
                raise ValueError("Unsupported CMOVcc operand form")
            if not access[0] & cs.CS_AC_READ:
                access[0] |= cs.CS_AC_READ
                if operands[0].reg not in reads:
                    reads.append(operands[0].reg)
                adjustments.append({
                    "reason": "CMOVcc preserves its destination when the condition is false; added the destination read omitted by Capstone 5",
                    "reference": "Intel SDM Vol. 2A, CMOVcc",
                })
        elif insn.id in {getattr(constants, "X86_INS_" + name) for name in _X86_SHIFT_FLAGS}:
            # Flags are unchanged for a zero masked count and OF is undefined above
            # one; with a register count neither case is static. Treat every flag
            # write as undefined so no consumer is credited to a definite producer.
            conditional_flags = True
            unproven.append("Shift/rotate flag updates depend on the masked count; flag writes are treated as undefined")
    spans = {"reads": [], "writes": []}
    opcode = 0
    if isa == "x86_64":
        while opcode < len(insn.bytes) and insn.bytes[opcode] in (0xF0, 0xF2, 0xF3, 0x2E, 0x36, 0x3E, 0x26, 0x64, 0x65, 0x66, 0x67):
            opcode += 1
    vex = isa == "x86_64" and insn.bytes[opcode] in (0xC4, 0xC5)
    if isa == "x86_64" and insn.bytes[opcode] == 0x62:
        raise ValueError("EVEX masking/conditional writes are unsupported")
    for op, mode in zip(operands, access):
        if isa == "aarch64" and getattr(op, "vector_index", -1) >= 0:
            raise ValueError("SIMD lane access is unsupported")
        if op.type == cs.CS_OP_REG and not mode:
            raise ValueError("Decoder operand register access is missing")
        if op.type == cs.CS_OP_MEM:
            if isa == "x86_64" and op.mem.segment:
                raise ValueError("Segment-base memory addressing is unsupported")
            for reg in (op.mem.base, op.mem.index):
                if reg and reg not in reads:
                    raise ValueError("Decoder omitted memory-address register access")
            if isa == "aarch64" and insn.writeback and op.mem.base not in writes:
                raise ValueError("Decoder omitted address writeback")
    for kind, registers in (("reads", reads), ("writes", writes)):
        for reg in registers:
            name = insn.reg_name(reg)
            if name in ("xzr", "wzr"):
                continue
            if isa == "x86_64" and name in ("eflags", "rflags"):
                continue
            if name not in aliases:
                raise ValueError(f"Unsupported register semantics: {name}")
            canonical, low, width, write_width = aliases[name]
            if kind == "writes":
                width = 512 if vex and canonical.startswith("zmm") else write_width
            elif isa == "aarch64" and canonical.startswith("v"):
                read_operands = [op for op, mode in zip(operands, access) if op.type == cs.CS_OP_REG and op.reg == reg and mode & cs.CS_AC_READ]
                narrow = {constants.ARM64_VAS_8B, constants.ARM64_VAS_4H, constants.ARM64_VAS_2S, constants.ARM64_VAS_1D}
                if read_operands and all(op.vas in narrow for op in read_operands):
                    width = 64
            spans[kind].append(_span(canonical, low, width))
    if isa == "x86_64":
        flags = insn.eflags
        for name in ("AF", "CF", "DF", "IF", "NT", "OF", "PF", "RF", "SF", "TF", "ZF", "AC"):
            mask = lambda action: getattr(constants, "X86_EFLAGS_" + action + "_" + name, 0)
            if flags & (mask("TEST") | mask("PRIOR")):
                spans["reads"].append(_span("flags." + name.lower(), 0, 1))
            if flags & (mask("MODIFY") | mask("SET") | mask("RESET") | mask("UNDEFINED")):
                spans["writes"].append(_span("flags." + name.lower(), 0, 1,
                                             defined=not conditional_flags and not bool(flags & mask("UNDEFINED"))))
        if any(name in ("eflags", "rflags") for name in raw_reads) and not any(s["register"].startswith("flags.") for s in spans["reads"]):
            raise ValueError("Decoder omitted flag-read effects")
        if any(name in ("eflags", "rflags") for name in raw_writes) and not any(s["register"].startswith("flags.") for s in spans["writes"]):
            raise ValueError("Decoder omitted flag-write effects")
    implicit_reads = [insn.reg_name(reg) for reg in insn.regs_read]
    implicit_writes = [insn.reg_name(reg) for reg in insn.regs_write]
    memory = any(op.type == cs.CS_OP_MEM for op in operands)
    if isa == "x86_64" and insn.id == constants.X86_INS_LEA:
        memory = False
    return {**spans, "decoder_reads": raw_reads, "decoder_writes": raw_writes,
            "implicit_reads": implicit_reads, "implicit_writes": implicit_writes,
            "explicit_reads": [insn.reg_name(op.reg) for op, mode in zip(operands, access) if op.type == cs.CS_OP_REG and mode & cs.CS_AC_READ],
            "explicit_writes": [insn.reg_name(op.reg) for op, mode in zip(operands, access) if op.type == cs.CS_OP_REG and mode & cs.CS_AC_WRITE],
            "access_adjustments": adjustments, "unproven_effects": unproven,
            "memory_access": memory}


def _decode_cycle(encodings: list[tuple[int, bytes]], isa: str, *, backend=None) -> tuple[list[dict], dict]:
    cs, constants, decoder, supported = backend if backend is not None else _decoder(isa)
    aliases = _aliases(isa)
    records, decoded = [], []
    for address, raw in encodings:
        try:
            items = list(decoder.disasm(raw, address))
        except cs.CsError as error:
            raise ValueError(f"Decoder failed at {hex(address)}: {error}") from error
        if len(items) != 1 or items[0].size != len(raw):
            raise ValueError(f"Decoder boundary mismatch or undecodable instruction at {hex(address)}")
        insn = items[0]
        if insn.id not in supported:
            raise ValueError(f"Unsupported instruction semantics at {hex(address)}: {insn.mnemonic} {insn.op_str}")
        try:
            accesses = _accesses(insn, isa, cs, constants, aliases)
        except (ValueError, cs.CsError) as error:
            raise ValueError(f"{hex(address)}: {error}") from error
        records.append({"address": hex(address), "size": insn.size, "bytes": bytes(insn.bytes).hex(),
                        "instruction": (insn.mnemonic + " " + insn.op_str).strip(), **accesses})
        decoded.append(insn)
    if not decoded:
        raise ValueError("Selected cycle is empty")
    for index, insn in enumerate(decoded):
        following = decoded[(index + 1) % len(decoded)].address
        fallthrough = insn.address + insn.size
        if insn.group(cs.CS_GRP_JUMP):
            targets = [op.imm for op in insn.operands if op.type == cs.CS_OP_IMM]
            if not targets:
                raise ValueError(f"Indirect transfer at {hex(insn.address)}")
            if isa == "x86_64":
                unconditional = insn.id == constants.X86_INS_JMP
            else:
                unconditional = insn.id == constants.ARM64_INS_B and insn.cc in (constants.ARM64_CC_INVALID, constants.ARM64_CC_AL, constants.ARM64_CC_NV)
            allowed = {targets[-1]} if unconditional else {targets[-1], fallthrough}
            if following not in allowed:
                raise ValueError(f"Decoded control flow disagrees with selected cycle at {hex(insn.address)}")
        elif following != fallthrough:
            raise ValueError(f"Selected cycle has an unproven fallthrough at {hex(insn.address)}")
    return records, {"name": "capstone", "version": cs.__version__, "metadata": "regs_access, operand access, implicit registers, flag effects", "bytes_source": "retained release executable"}


def _dependencies(records: list[dict]) -> tuple[list[dict], list[dict]]:
    # Disjoint intervals retain partial writes without allocating a per-bit map.
    state: dict[str, list[tuple[int, int, str, int, bool]]] = {}
    edges, unresolved = [], []
    for iteration in range(2):
        for item in records:
            if iteration:
                for read in item["reads"]:
                    low, high, register = read["bit_start"], read["bit_end"], read["register"]
                    covered = []
                    for start, end, producer, written_iteration, defined in state.get(register, []):
                        left, right = max(low, start), min(high, end)
                        if left >= right:
                            continue
                        covered.append((left, right))
                        evidence = {"producer_address": producer, "consumer_address": item["address"],
                                    "register": register, "bit_start": left, "bit_end": right,
                                    "iteration_distance": iteration - written_iteration}
                        if defined:
                            edges.append({"kind": "RAW", **evidence})
                        else:
                            unresolved.append({**evidence, "reason": "undefined producer flags"})
                    cursor = low
                    for left, right in sorted(covered):
                        if cursor < left:
                            unresolved.append({"consumer_address": item["address"], "register": register,
                                               "bit_start": cursor, "bit_end": left, "reason": "cycle live-in; producer outside selected path"})
                        cursor = right
                    if cursor < high:
                        unresolved.append({"consumer_address": item["address"], "register": register,
                                           "bit_start": cursor, "bit_end": high, "reason": "cycle live-in; producer outside selected path"})
            for write in item["writes"]:
                low, high, register = write["bit_start"], write["bit_end"], write["register"]
                retained = []
                for start, end, *origin in state.get(register, []):
                    if end <= low or start >= high:
                        retained.append((start, end, *origin))
                    else:
                        if start < low:
                            retained.append((start, low, *origin))
                        if end > high:
                            retained.append((high, end, *origin))
                retained.append((low, high, item["address"], iteration, write["defined"]))
                state[register] = retained
    # Multiple operands may declare the same read; emit each unique RAW once.
    unique = {tuple(edge.items()): edge for edge in edges}
    return list(unique.values()), unresolved


def _cycle_instructions(artifact):
    provenance = artifact.region.provenance
    start, end = int(provenance["function_start"], 16), int(provenance["function_end"], 16)
    blocks, successors, _ = selection._cfg(artifact.body(start, end))
    cycle = [int(address, 16) for address in provenance["cycle_block_addresses"]]
    if not cycle or len(cycle) != len(set(cycle)):
        raise ValueError("Selected CFG cycle is empty or repeats blocks")
    edges = [[hex(block), hex(cycle[(index + 1) % len(cycle)])] for index, block in enumerate(cycle)]
    if edges != provenance["cycle_edges"] or any(cycle[(index + 1) % len(cycle)] not in successors.get(block, []) for index, block in enumerate(cycle)):
        raise ValueError("Selected CFG cycle edges cannot be revalidated")
    ordered = [item for block in cycle for item in blocks[block]]
    if [hex(item.address) for item in ordered] != provenance["selected_addresses"]:
        raise ValueError("Selected instruction order disagrees with verified CFG cycle")
    return ordered


def _release_bytes(artifact, instructions) -> list[tuple[int, bytes]]:
    metadata = artifact.metadata
    path = Path(artifact.region.provenance["artifact"])
    with path.open("rb") as stream:
        if getattr(metadata, "format", "macho") == "elf":
            # The verified ELF reader already mapped file-backed PT_LOAD ranges.
            segments = [(start, end, offset) for start, end, offset in metadata.segments]
            return _segment_bytes(stream, metadata, segments, instructions)
        stream.seek(metadata.slice_offset)
        header = stream.read(32)
        if len(header) != 32 or struct.unpack_from("<I", header)[0] != 0xFEEDFACF:
            raise ValueError("Unsupported release executable encoding")
        count, size = struct.unpack_from("<II", header, 16)
        if size > metadata.slice_size - 32:
            raise ValueError("Release load commands exceed verified slice")
        commands = stream.read(size)
        if len(commands) != size:
            raise ValueError("Truncated release load commands")
        cursor, segments = 0, []
        for _ in range(count):
            if cursor + 8 > len(commands):
                raise ValueError("Truncated release load command")
            command, length = struct.unpack_from("<II", commands, cursor)
            if length < 8 or cursor + length > len(commands):
                raise ValueError("Invalid release load-command size")
            if command == 0x19:
                if length < 72:
                    raise ValueError("Truncated release segment")
                vmaddr, vmsize, fileoff, filesize = struct.unpack_from("<QQQQ", commands, cursor + 24)
                if fileoff + filesize > metadata.slice_size or filesize > vmsize:
                    raise ValueError("Release segment exceeds verified slice")
                segments.append((vmaddr, vmaddr + filesize, fileoff))
            cursor += length
        return _segment_bytes(stream, metadata, segments, instructions)


def _segment_bytes(stream, metadata, segments, instructions) -> list[tuple[int, bytes]]:
    """Read each instruction's bytes through exactly one file-backed segment."""
    encodings = []
    for item in instructions:
        matches = [offset + item.address - start for start, end, offset in segments if start <= item.address and item.address + item.size <= end]
        if len(matches) != 1 or not any(start <= item.address and item.address + item.size <= end for start, end in metadata.executable_ranges):
            raise ValueError(f"Instruction bytes lack unique executable mapping: {hex(item.address)}")
        stream.seek(metadata.slice_offset + matches[0])
        raw = stream.read(item.size)
        if len(raw) != item.size:
            raise ValueError(f"Truncated instruction bytes at {hex(item.address)}")
        encodings.append((item.address, raw))
    return encodings


def analyze_dependencies(profile_path: str | Path, function_name: str,
                         source_path: str | Path, isa: str) -> dict:
    """Revalidate a release cycle and report decoder-backed, path-specific RAWs."""
    result: dict[str, Any] = {
        "available": False, "unavailable_reason": "", "mode": "release_dependencies", "isa": isa,
        "requested_function": function_name, "instructions": [], "dependencies": [],
        "loop_carried_dependencies": [], "unresolved_reads": [], "chain_confidence": "unavailable",
        "unproven_effects": [], "complete_architectural_chain": False,
        "memory_dependencies": {"available": False, "reason": "Memory alias/dependency analysis is not performed"},
        "limitations": list(_LIMITATIONS),
    }
    try:
        backend = _decoder(isa)  # Report missing tools before artifact loading.
        artifact = release_compare._load(profile_path, function_name, source_path, isa)
        result["provenance"] = artifact.region.provenance
        ordered = _cycle_instructions(artifact)
        records, decoder = _decode_cycle(_release_bytes(artifact, ordered), isa, backend=backend)
        edges, unresolved = _dependencies(records)
        artifact.recheck()
        undefined = any(item["reason"] == "undefined producer flags" for item in unresolved)
        unproven = [{"address": item["address"], "reason": reason} for item in records for reason in item["unproven_effects"]]
        result.update({"available": not undefined,
                       "unavailable_reason": "A consumed flag has an undefined producer" if undefined else "",
                       "decoder": decoder, "instructions": records, "dependencies": edges,
                       "loop_carried_dependencies": [edge for edge in edges if edge["iteration_distance"] == 1],
                       "unresolved_reads": unresolved,
                       "unproven_effects": unproven,
                       "chain_confidence": "partial" if undefined or unproven else "decoder_verified_register_raw_on_selected_path"})
    except (OSError, ValueError, TypeError, KeyError, OverflowError, struct.error) as error:
        result["unavailable_reason"] = str(error)
    return result
