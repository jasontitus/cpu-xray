"""Conservative assembly evidence, not an ISA decoder or utilization model.

Widths describe the largest explicit data operand (scalar FP uses its lane width).
Recognized packed operations and full-width vector transfers contribute to
``max_vector_bits``; transfers still do not demonstrate packed computation.
Scalable widths stay unknown. Families are not complete extension requirements.
"""
from __future__ import annotations

from collections import Counter
import re
from typing import Iterable, Optional, Sequence

from .cpu_profiles import CPUProfile


_KINDS = ("vector", "scalar_fp", "mask", "transfer", "scalar", "unknown")
_XREG = re.compile(r"(?<![\w.$])%?(xmm|ymm|zmm)([0-9]|[12][0-9]|3[01])(?![\w.$])")
_KREG = re.compile(r"(?<![\w.$])%?k[0-7](?![\w.$])")
_AREG = re.compile(r"(?<![\w.$])([vzpqdsbh])([0-9]|[12][0-9]|3[01])(?:\.([0-9]*[bhsdq]))?(?![\w.$])")
# Only the *base* register of a memory operand marks a stack access: AT&T
# `disp(%rsp,...)` or Intel `[rsp ...]`. An index register (`(%r14,%rbp)`) is
# a computed offset, frequently %rbp used as a general register.
_STACK_X86 = re.compile(r"\(\s*%(?:rsp|rbp|esp|ebp)(?![\w.$])|\[\s*(?:rsp|rbp|esp|ebp)(?![\w.$])")
_STACK_ARM = re.compile(r"(?<![\w.$])(?:sp|wsp|x29|fp)(?![\w.$])")
_ARRANGEMENT = re.compile(r"([0-9]+)([bhsdq])$")
_ELEMENT_BITS = {"b": 8, "h": 16, "s": 32, "d": 64, "q": 128}

_ARM_ARITHMETIC = set("""
add sub mul mla mls madd msub neg abs sqabs sqneg sqadd uqadd sqsub uqsub
saddl saddl2 uaddl uaddl2 saddw saddw2 uaddw uaddw2 ssubl ssubl2 usubl usubl2
ssubw ssubw2 usubw usubw2 addhn addhn2 raddhn raddhn2 subhn subhn2 rsubhn rsubhn2
shadd uhadd srhadd urhadd shsub uhsub sabd uabd saba uaba sabdl sabdl2 uabdl uabdl2
sabal sabal2 uabal uabal2 smull smull2 umull umull2 smlal smlal2 umlal umlal2
smlsl smlsl2 umlsl umlsl2 sqdmulh sqrdmulh sqdmull sqdmull2 sqdmlal sqdmlal2
sqdmlsl sqdmlsl2 sqrdmlah sqrdmlsh smax smin umax umin
fadd fsub fmul fmulx fdiv fmla fmls fmadd fmsub fnmla fnmls fnmadd fnmsub
fneg fabs fsqrt frecpe frecps frsqrte frsqrts fmax fmin fmaxnm fminnm
sdot udot usdot sudot bfdot bfmmla smmla ummla usmmla
shl sshl ushl srshl urshl sqshl uqshl sqrshl uqrshl sqshlu
sshr ushr srshr urshr ssra usra srsra ursra sli sri
shrn shrn2 rshrn rshrn2 sqshrn sqshrn2 uqshrn uqshrn2 sqshrun sqshrun2
sqrshrn sqrshrn2 uqrshrn uqrshrn2 sqrshrun sqrshrun2 sshll sshll2 ushll ushll2
cls clz cnt rbit rev16 rev32 rev64 pmul pmull pmull2
""".split())
_ARM_LOGIC = set("and orr orn eor eon bic bsl bit bif not mvn".split())
_ARM_COMPARE = set("cmeq cmge cmgt cmhi cmhs cmle cmlt cmtst fcmeq fcmge fcmgt fcmle fcmlt facge facgt cmpeq cmpne cmpge cmpgt cmphi cmphs cmple cmplt".split())
_ARM_SHUFFLE = set("tbl tbx ext zip1 zip2 uzp1 uzp2 trn1 trn2 dup dupm rev compact splice sel".split())
_ARM_REDUCTION = set("addv saddlv uaddlv smaxv sminv umaxv uminv fmaxv fminv fmaxnmv fminnmv addp faddp smaxp sminp umaxp uminp fmaxp fminp fmaxnmp fminnmp saddlp uaddlp sadalp uadalp faddv fadda andv orv eorv".split())
_ARM_CONVERT = set("scvtf ucvtf fcvt fcvtas fcvtau fcvtms fcvtmu fcvtns fcvtnu fcvtps fcvtpu fcvtzs fcvtzu fcvtn fcvtn2 fcvtl fcvtl2 fcvtxn fcvtxn2 xtn xtn2 sqxtn sqxtn2 uqxtn uqxtn2 sqxtun sqxtun2 frinta frinti frintm frintn frintp frintx frintz".split())
_ARM_PREDICATE = set("ptrue ptrues pfalse whilelo whilels whilelt whilele whilehi whilehs whilegt whilege ptest pfirst pnext brka brkb brkn brkpa brkpb brkas brkbs brkns cntp rdffr wrffr setffr".split())
_ARM_MEMORY = re.compile(r"(?:ld[1-4](?:r|rb|rh|rw|rd|b|h|w|d|sb|sh|sw)?|st[1-4][bhwd]?|ldff1[bhwd]|ldnf1[bhwd]|ldrs?[bhw]?|ldurs?[bhw]?|ldp|ldpsw|ldnp|str[bh]?|stur[bh]?|stp|stnp|ld[a]?[xa]?r[bh]?|st[l]?[x]?r[bh]?)$")
_ARM_SCALAR = set("mov movz movn movk mvn adr adrp add adds sub subs neg negs ngc ngcs mul madd msub smull umull sdiv udiv and ands orr orn eor eon bic bics lsl lsr asr ror cmp cmn ccmp ccmn tst csel csinc csinv csneg cset csetm clz cls rbit rev rev16 rev32 ubfx sbfx bfi bfxil ubfiz sbfiz sxtb sxth sxtw uxtb uxth nop ret br bl blr cbz cbnz tbz tbnz b svc dmb dsb isb prfm".split())
_X86_SCALAR = re.compile(r"(?:movz[bw][wlq]|movs[bwl][wlq]|bswap[lq]?|cltq|cqto|cltd|cwtl|cdqe|cdq|cqo|"
                         r"(?:andn|bextr|blsi|blsmsk|blsr|bzhi|pdep|pext|rorx|sarx|shlx|shrx|mulx|adcx|adox|crc32[bwlq]?|movbe)[lq]?|"
                         r"prefetch(?:t0|t1|t2|nta|w)?)$|(?:mov(?:abs|sx|sxd|zx)?|lea|add|adc|sub|sbb|imul|mul|idiv|div|inc|dec|neg|not|and|or|xor|cmp|test|shl|shr|sal|sar|rol|ror|shld|shrd|push|pop|call|ret|nop|xchg|bsf|bsr|tzcnt|lzcnt|popcnt|bt|bts|btr|btc)(?:[bwlq])?$|j[a-z]+$|cmov[a-z]+$|set[a-z]+$|(?:leave|endbr64|endbr32|pause|cld|std|ud2)$")
# Byte loads through a base+index address: the shape of a byte lookup table
# (`movzbl (%r14,%rbp), %r12d`, `movzx eax, byte ptr [rdi + rcx]`).
_X86_ATT_BYTE_LOAD = re.compile(r"movz(?:bl|bq|bw)|movs(?:bl|bq|bw)|movb")
_X86_ATT_WORD_LOAD = re.compile(r"movz(?:wl|wq)|movs(?:wl|wq)|movw")
_X86_REGISTER = re.compile(r"r(?:\d+[dwb]?|[a-d]x|[sd]il?|[sb]pl?|ip)|e(?:[a-d]x|[sd]i|[sb]p|ip)|[a-d][xlh]|[sd]il?|[sb]pl?|ip")
_ARM_BYTE_LOAD = re.compile(r"ldu?rs?b")
_X86_FP = re.compile(r"(?:(?:add|sub|mul|div|min|max|sqrt|rsqrt|rcp|round|rndscale|reduce|scalef|getexp|getmant|fixupimm|range|cmp|comi|ucomi)(?:ss|sd|sh)|(?:fmadd|fmsub|fnmadd|fnmsub)(?:132|213|231)(?:ss|sd|sh)|cvt(?:t)?(?:ss2sd|sd2ss|ss2si|sd2si|si2ss|si2sd)(?:l|q)?)$")
_X86_PACKED_ARITH = re.compile(r"(?:(?:add|sub|mul|div|min|max|sqrt|rsqrt|rcp|round|rndscale|reduce|scalef|getexp|getmant|fixupimm|range|addsub)(?:ps|pd|ph)|(?:fmadd|fmsub|fnmadd|fnmsub|fmaddsub|fmsubadd)(?:132|213|231)(?:ps|pd|ph)|p(?:add|sub)(?:[bwdq]|s[bw]|us[bw])|p(?:mul(?:lw|hw|huw|ld|dq|udq|hrsw)|madd(?:wd|ubsw)|avg[bw]|abs[bwdq]|sign[bwd]|min[su][bwdq]|max[su][bwdq]|sad[bw]|sll[wdq]|srl[wdq]|sra[wdq]|sllv[dq]|srlv[dq]|srav[dq]|rolv?[dq]|rorv?[dq]|dpbusds?|dpwssds?|madd52[lh]uq)|popcnt[bwdq]|plzcnt[dq])$")
_X86_SHUFFLE = re.compile(r"(?:shuf(?:ps|pd)|p?shuf(?:b|d|hw|lw)|p?unpck(?:h|l)(?:bw|wd|dq|qdq|ps|pd)|perm(?:[bwdq]|[ip][sd]|2[fi]128|[ti]2[bwdq]|ilp[sd])|pblend(?:w|d|vb)|blend(?:ps|pd|vps|vpd)|blendm[ps][sd]|pblendm[bwdq]|broadcast(?:ss|sd|f32x[248]|f64x[248]|i32x[248]|i64x[248])|pbroadcast[bwdq]|(?:insert|extract)(?:[fi]128|[fi](?:32|64)x[248]|ps)|pack(?:sswb|ssdw|uswb|usdw)|ps[rl]ldq)$")
_X86_LOGIC = re.compile(r"(?:andn?p[sd]|orp[sd]|xorp[sd]|p(?:andn?|or|xor)[dq]?|pternlog[dq])$")
_X86_COMPARE = re.compile(r"(?:cmp(?:[a-z0-9_]*)p[sdh]|pcmp(?:eq|gt)[bwdq]|pcmp[ubwdq]+|ptest(?:n?m[bwdq])?|testp[sd])$")
_X86_CONVERT = re.compile(r"(?:cvt(?:t)?(?:ps2pd|pd2ps|dq2ps|dq2pd|ps2dq|pd2dq|ps2udq|pd2udq|udq2ps|udq2pd|ph2ps|ps2ph|qq2ps|qq2pd|ps2qq|pd2qq)|pmov(?:sx|zx)(?:bw|bd|bq|wd|wq|dq))$")
_X86_MOVE = re.compile(r"(?:mov(?:aps|ups|apd|upd|dqa(?:32|64)?|dqu(?:8|16|32|64)?|d|q|ss|sd|hlps|lhps|hps|lps|hpd|lpd|ntdq|ntdqa|ntps|ntpd)|lddqu|maskmov(?:dqu|ps|pd)|pmaskmov[dq])$")
_X86_MASK = re.compile(r"k(?:mov|andn?|or|xor|xnor|not|test|ortest|add|shift[lr])[bwdq]$|kunpck(?:bw|wd|dq)$")
_X86_EXTRACT = re.compile(r"(?:movmskp[sd]|pmovmskb|pextr[bwdq]|extractps|pinsr[bwdq]|pmov[bwdq]2m|pmovm2[bwdq])$")
_X86_AVX512 = re.compile(
    r"(?:pternlog[dq]|p?compress[bwdq]|p?expand[bwdq]|compressp[sd]|expandp[sd]|"
    r"pconflict[dq]|perm[bw]|per[mi][ti]2[bwdq]|popcnt[bwdq]|plzcnt[dq]|"
    r"p(?:rol|ror)v?[dq]|psravq|p(?:min|max)[su]q|"
    r"(?:rndscale|reduce|scalef|getexp|getmant|fixupimm|range)(?:ps|pd|ss|sd)|"
    r"(?:add|sub|mul|div|min|max|sqrt|rsqrt|rcp|cmp)(?:ph|sh)|"
    r"(?:fmadd|fmsub|fnmadd|fnmsub|fmaddsub|fmsubadd)(?:132|213|231)(?:ph|sh)|"
    r"broadcast[fi](?:32|64)x[248]|p?blendm[bwdq]|blendmp[sd]|"
    r"pcmp[ubwdq]+|ptestn?m[bwdq]|pmov[bwdq]2m|pmovm2[bwdq]|"
    r"movdqu(?:8|16|32|64)|movdqa(?:32|64)|(?:insert|extract)[fi](?:32|64)x[248])$"
)


def _result(kind: str, family: Optional[str] = None, width: Optional[int] = None,
            scalable: bool = False, categories: Iterable[str] = (),
            notes: Iterable[str] = ()) -> dict:
    return {"kind": kind, "family": family, "width_bits": width,
            "scalable": scalable, "categories": sorted(set(categories)), "notes": list(notes)}


def _parse(text: str, arm: bool) -> tuple[str, str]:
    text = re.split(r"//|;", text, maxsplit=1)[0]
    if not arm:
        text = text.split("#", 1)[0]
    text = text.strip().lower()
    # LLVM objdump addresses and byte columns; labels/directives are not instructions.
    text = re.sub(r"^[0-9a-f]+:\s*", "", text)
    text = re.sub(r"^(?:(?:[0-9a-f]{2}|[0-9a-f]{8})\s+)+", "", text)
    if not text or text.startswith((".", "#", "//")) or text.endswith(":"):
        return "", ""
    fields = text.split(None, 1)
    mnemonic = fields[0]
    operands = fields[1] if len(fields) == 2 else ""
    # Prefixes, including encoding padding objdump spells out
    # (`data16 data16 data16 mov %fs:0x0,%rax` for TLS access).
    while mnemonic in {"lock", "rep", "repe", "repne", "repz", "repnz", "data16", "data32", "addr16", "addr32",
                       "cs", "ds", "es", "ss", "notrack", "bnd", "rex", "rex.w", "xacquire", "xrelease"}:
        fields = operands.split(None, 1)
        mnemonic = fields[0] if fields else ""
        operands = fields[1] if len(fields) == 2 else ""
    # Symbol annotations may contain arbitrary register-looking names.
    operands = re.sub(r"<[^>]*>", "", operands)
    return mnemonic, operands


def _operands(text: str) -> list[str]:
    """Split operands without splitting an AT&T address or ARM register list."""
    result = []
    start = depth = 0
    for index, char in enumerate(text):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            result.append(text[start:index].strip())
            start = index + 1
    result.append(text[start:].strip())
    return result


def _memory_categories(operands: str, arm: bool, mnemonic: str) -> list[str]:
    if arm:
        if "[" not in operands or not _ARM_MEMORY.fullmatch(mnemonic):
            return []
        categories = ["memory", "load" if mnemonic.startswith("ld") else "store"]
        if _STACK_ARM.search(operands):
            categories.append("stack")
        return categories
    if mnemonic.startswith(("lea", "nop")):
        return []
    if mnemonic in {"maskmovdqu", "vmaskmovdqu"}:
        return ["memory", "store"]  # The address is implicitly DI/EDI/RDI.
    parts = _operands(operands)
    memory = [i for i, part in enumerate(parts) if "[" in part or "(" in part or " ptr " in part]
    if not memory:
        return []
    # '%' marks AT&T register syntax; Intel writes the destination first.
    destination = len(parts) - 1 if "%" in operands else 0
    categories = ["memory", "store" if destination in memory else "load"]
    if (mnemonic.startswith(("call", "j", "push", "cmp", "test"))
            or re.fullmatch(r"(?:i?div|i?mul|bt)[bwlq]?", mnemonic)):
        categories = ["memory", "load"]
    elif re.fullmatch(r"(?:xchg|bts|btr|btc)[bwlq]?", mnemonic):
        categories = ["memory", "load", "store"]
    elif destination in memory and re.fullmatch(r"(?:add|adc|sub|sbb|and|or|xor|inc|dec|neg|not|shl|shr|sal|sar|rol|ror|shld|shrd)[bwlq]?", mnemonic):
        categories.append("load")
    if _STACK_X86.search(operands):
        categories.append("stack")
    return categories


def _x86(mnemonic: str, operands: str) -> dict:
    # In AT&T syntax only %-prefixed tokens are registers. Bare names in
    # memory operands can be symbols, even when named zmm0, k1, or rsp.
    att = "%" in operands
    regs = [match for match in _XREG.finditer(operands)
            if not att or match[0].startswith("%")]
    mask = any(not att or match[0].startswith("%") for match in _KREG.finditer(operands))
    base = mnemonic[1:] if mnemonic.startswith("v") else mnemonic
    memory = _memory_categories(operands, False, mnemonic)
    if _X86_MASK.fullmatch(mnemonic) and mask:
        return _result("mask", "avx512", categories=["mask"] + memory)
    if mnemonic in {"vzeroupper", "vzeroall"}:
        return _result("transfer", "avx", categories=["transfer"],
                       notes=["Vector-register state management, not packed computation."])
    if _X86_SCALAR.fullmatch(mnemonic) and not regs:
        if "load" in memory and _is_byte_load(mnemonic, operands, False) \
                and len(_address_registers(operands, False)[0]) >= 2:
            memory.append("indexed_byte_load")
        return _result("scalar", categories=memory)
    if not regs:
        return _result("unknown", notes=["No supported SIMD or scalar instruction form recognized."])
    width = max({"xmm": 128, "ymm": 256, "zmm": 512}[reg[1]] for reg in regs)
    if not mnemonic.startswith("v") and (width > 128 or any(int(reg[2]) >= 16 for reg in regs)):
        return _result("unknown", notes=["Unsupported non-VEX/EVEX form with extended vector registers."])
    evex = mask or width == 512 or any(int(reg[2]) >= 16 for reg in regs)
    evex = evex or bool(mnemonic.startswith("v") and _X86_AVX512.fullmatch(base))
    family = "avx512" if evex else "avx" if mnemonic.startswith("v") else "sse"
    notes = ["Assembly spelling does not establish all required ISA extensions or host support."]
    if mask:
        memory.append("mask")
    if _X86_MOVE.fullmatch(base):
        lane_widths = {"movd": 32, "movq": 64, "movss": 32, "movsd": 64,
                       "movhlps": 64, "movlhps": 64, "movhps": 64,
                       "movlps": 64, "movhpd": 64, "movlpd": 64}
        categories = ["transfer"] + memory
        if base in lane_widths:
            width = lane_widths[base]
            parts = _operands(operands)
            destination = parts[-1] if "%" in operands else parts[0]
            if base in {"movd", "movq"} and re.fullmatch(r"%?(?:[er](?:ax|bx|cx|dx|si|di|bp|sp)|r(?:[89]|1[0-5])d?)", destination):
                categories.append("register_extract")
        else:
            categories.append("vector_transfer")
        return _result("transfer", family, width, categories=categories, notes=notes)
    if _X86_EXTRACT.fullmatch(base):
        category = "mask_extract" if "movmsk" in base or "2m" in base else "transfer"
        return _result("transfer", family, width, categories=[category, "transfer"] + memory, notes=notes)
    if _X86_FP.fullmatch(base):
        lane = 16 if base.endswith("sh") else 64 if "sd" in base else 32
        category = "conversion" if base.startswith("cvt") else "compare" if "cmp" in base or "comi" in base else "arithmetic"
        return _result("scalar_fp", family, lane, categories=[category] + memory, notes=notes)
    category = None
    if re.fullmatch(r"(?:p?gather|p?scatter)(?:[dq][dq]|[dq]p[sd])", base):
        category = "gather" if "gather" in base else "scatter"
        memory.extend(["memory", "load" if category == "gather" else "store"])
    elif re.fullmatch(r"(?:hadd|hsub)p[sd]|ph(?:add|sub)(?:w|d|sw)|dpp[sd]|psadbw", base):
        category = "reduction"
    elif _X86_PACKED_ARITH.fullmatch(base):
        category = "arithmetic"
    elif _X86_SHUFFLE.fullmatch(base):
        category = "shuffle"
    elif _X86_LOGIC.fullmatch(base):
        category = "logic"
    elif _X86_COMPARE.fullmatch(base):
        category = "compare"
    elif _X86_CONVERT.fullmatch(base):
        category = "conversion"
    elif re.fullmatch(r"p?compress[bwdq]|p?expand[bwdq]|compressp[sd]|expandp[sd]|pconflict[dq]", base):
        category = "shuffle"
    if category:
        return _result("vector", family, width, categories=[category] + memory, notes=notes)
    return _result("unknown", notes=["Vector registers occur in an unsupported or ambiguous instruction; no packed operation inferred."])


def _arm(mnemonic: str, operands: str) -> dict:
    base, _, suffix = mnemonic.partition(".")
    regs = list(_AREG.finditer(operands))
    vectors = [reg for reg in regs if reg[1] in {"v", "z"}]
    predicates = [reg for reg in regs if reg[1] == "p"]
    scalable = any(reg[1] == "z" for reg in regs)
    tile = bool(re.search(r"(?<![\w.$])za(?:[0-9]+[hv]?)?(?:\.[bhsdq])?(?![\w.$])", operands))
    if base in {"smstart", "smstop"}:
        return _result("scalar", "sme", categories=["control"],
                       notes=["Streaming/ZA state control does not establish matrix computation."])
    if tile and base in {"fmopa", "fmops", "smopa", "smops", "umopa", "umops", "sumopa", "usmopa", "bfmopa"}:
        return _result("vector", "sme", scalable=True, categories=["arithmetic", "matrix"],
                       notes=["Scalable matrix operation; active vector length and full extension requirements are unknown."])
    if tile:
        return _result("unknown", notes=["SME tile operand in an unsupported form; matrix work and width are not inferred."])
    if base in _ARM_PREDICATE and (predicates or base in {"setffr"}):
        categories = ["mask"]
        if base == "cntp":
            categories.append("reduction")
        return _result("mask", "sve", scalable=True, categories=categories)
    if predicates and not vectors and base in (_ARM_LOGIC | {"mov", "not"}):
        return _result("mask", "sve", scalable=True, categories=["mask", "logic"])
    widths = []
    for arrangement in [suffix] + [reg[3] for reg in vectors if reg[3]]:
        match = _ARRANGEMENT.fullmatch(arrangement)
        if match:
            widths.append(int(match[1]) * _ELEMENT_BITS[match[2]])
    width = None if scalable else max(widths, default=0) or None
    # Apple's mnemonic suffix names SHRN's destination, omitting its 128-bit
    # source arrangement. GNU/Capstone spell both; report the same operand width.
    if base == "shrn" and suffix in {"8b", "4h", "2s"} and not scalable:
        width = 128
    family = "sve" if scalable else "neon"
    memory = _memory_categories(operands, True, base)
    if memory:
        if scalable:
            # An address vector, not a vector destination alone, evidences gather/scatter.
            address = operands[operands.index("["):]
            if any(reg[1] == "z" for reg in _AREG.finditer(address)):
                memory.append("gather" if base.startswith("ld") else "scatter")
        if predicates and not vectors:
            return _result("transfer", "sve", scalable=True,
                           categories=["transfer", "mask"] + memory)
        data_regs = [reg for reg in regs if reg[1] in {"q", "v", "z", "d", "s", "h", "b"}]
        if data_regs:
            if not scalable and width is None:
                width = max(_ELEMENT_BITS[reg[1]] for reg in data_regs if reg[1] in _ELEMENT_BITS) if any(reg[1] in _ELEMENT_BITS for reg in data_regs) else None
            vector_data = any(reg[1] in {"q", "v", "z"} for reg in data_regs)
            categories = ["transfer"] + memory
            if vector_data and not re.search(r"\}\s*\[", operands):
                categories.append("vector_transfer")
            elif vector_data and not scalable:
                # A structure lane load/store touches an element, not every lane.
                width = next((_ELEMENT_BITS[reg[3][-1]] for reg in data_regs if reg[3]), None)
            return _result("transfer", family if vector_data else None,
                           width, scalable, categories)
        if _is_byte_load(base, operands, True) and len(_address_registers(operands, True)[0]) >= 2:
            memory.append("indexed_byte_load")
        return _result("scalar", categories=memory)
    if base in {"mov", "movi", "mvni", "fmov", "umov", "smov", "ins"} and regs:
        categories = ["transfer"]
        if base in {"fmov", "umov", "smov", "mov"} and re.fullmatch(r"[wx](?:[0-9]|[12][0-9]|30|zr)", _operands(operands)[0]):
            categories.append("register_extract")
        if base in {"mov", "movi", "mvni"} and vectors and (scalable or width is not None):
            categories.append("vector_transfer")
        if width is None and not scalable:
            lane_widths = [_ELEMENT_BITS[reg[3][-1]] for reg in regs if reg[3]]
            width = max(lane_widths + [_ELEMENT_BITS[reg[1]] for reg in regs if reg[1] in _ELEMENT_BITS], default=0) or None
        return _result("transfer", family if vectors else None, width, scalable, categories)
    category = None
    for names, name in ((_ARM_REDUCTION, "reduction"), (_ARM_ARITHMETIC, "arithmetic"),
                        (_ARM_COMPARE, "compare"), (_ARM_LOGIC, "logic"),
                        (_ARM_SHUFFLE, "shuffle"), (_ARM_CONVERT, "conversion")):
        if base in names:
            category = name
            break
    if vectors and category and (scalable or width is not None):
        categories = [category]
        if predicates:
            categories.append("mask")
        return _result("vector", family, width, scalable, categories)
    scalar_fp = any(reg[1] in {"h", "s", "d"} for reg in regs)
    if not vectors and scalar_fp and (base in _ARM_CONVERT or (base.startswith("f") and category) or base in {"fcmp", "fcmpe", "fccmp", "fccmpe", "fcsel"}):
        width = max(_ELEMENT_BITS[reg[1]] for reg in regs if reg[1] in {"h", "s", "d"})
        return _result("scalar_fp", width=width, categories=[category or "compare"])
    if not vectors and not predicates and (base in _ARM_SCALAR or re.fullmatch(r"(?:ld[au]?r|stl?r|ldur|stur)[bhsw]?", base)):
        return _result("scalar")
    return _result("unknown", notes=["Unsupported or ambiguous AArch64 instruction form; no packed operation inferred."])


def classify_instruction(text: str, isa: str) -> dict:
    """Classify one textual LLVM/GNU/Apple instruction without decoding bytes."""
    isa = isa.lower()
    arm = isa in {"aarch64", "arm64", "arm64e"}
    if not arm and isa not in {"x86_64", "x86", "amd64", "i386", "i686"}:
        return _result("unknown", notes=["Unsupported ISA: " + isa])
    mnemonic, operands = _parse(text, arm)
    if not mnemonic:
        return _result("unknown", notes=["No instruction mnemonic present."])
    return _arm(mnemonic, operands) if arm else _x86(mnemonic, operands)


def _register_family(name: str, arm: bool) -> str:
    name = name.strip().lstrip("%").lower()
    if arm:
        match = re.fullmatch(r"[xw](\d+)", name)
        return match[1] if match else name
    match = re.fullmatch(r"r(\d+)[dwb]?", name)
    if match:
        return "r" + match[1]
    match = re.fullmatch(r"[re]?([abcd])[xlh]|([abcd])l", name)
    if match:
        return match[1] or match[2]
    match = re.fullmatch(r"[re]?(si|di|bp|sp)l?", name)
    return match[1] if match else name


_ATT_ADDRESS = re.compile(r"([^\s,(]*)\(\s*(%\w+)?\s*(?:,\s*(%\w+)\s*(?:,\s*(\w+))?)?\s*\)")
_INTEL_ADDRESS = re.compile(r"\[([^\]]+)\]")
_ARM_ADDRESS = re.compile(r"\[\s*(x\d+|sp)\s*(?:,\s*([xw]\d+))?")


def _address_registers(operands: str, arm: bool) -> tuple[list[str], bool]:
    """Registers of the first memory operand (base first, then index) and
    whether it carries a displacement. Program-counter-relative bases are
    dropped. Never raises on an unfamiliar address form."""
    if arm:
        match = _ARM_ADDRESS.search(operands)
        if not match:
            return [], False
        return [register for register in match.groups() if register], False
    if "%" in operands:
        match = _ATT_ADDRESS.search(operands)
        if not match:
            return [], False
        registers = [register.lstrip("%") for register in (match[2], match[3]) if register]
        # objdump prints an explicit displacement even when it is 0x0: in an
        # unlinked object that is a relocation (the table's address).
        return [r for r in registers if r not in {"rip", "eip"}], bool(match[1].strip())
    match = _INTEL_ADDRESS.search(operands)
    if not match:
        return [], False
    inner = re.sub(r"^\s*\w+:", "", match[1])  # segment override
    base: list[str] = []
    index: list[str] = []
    has_displacement = False
    for term in re.split(r"[+-]", inner):
        factors = [factor.strip() for factor in term.split("*")]
        registers = [factor for factor in factors if _X86_REGISTER.fullmatch(factor)]
        if not registers:
            if any(factor and factor not in {"0", "0x0"} for factor in factors):
                has_displacement = True
            continue
        (index if len(factors) > 1 else base).extend(registers)
    registers = base + index
    return [r for r in registers if r not in {"rip", "eip"}], has_displacement


def _att_destination_bits(mnemonic: str, operands: str) -> int | None:
    """Width of an unsuffixed AT&T `mov` load from its destination register
    (objdump drops the suffix when the register implies it)."""
    if mnemonic != "mov" or "(" not in operands:
        return None
    destination = _operands(operands)[-1].lstrip("%")
    if re.fullmatch(r"[a-d][lh]|[sd]il|[sb]pl|r\d+b", destination):
        return 8
    if re.fullmatch(r"[a-d]x|[sd]i|[sb]p|r\d+w", destination):
        return 16
    return None


def _is_byte_load(mnemonic: str, operands: str, arm: bool) -> bool:
    if arm:
        return bool(_ARM_BYTE_LOAD.fullmatch(mnemonic)) and "[" in operands
    if "%" in operands or "(" in operands:
        return "(" in operands and (bool(_X86_ATT_BYTE_LOAD.fullmatch(mnemonic))
                                    or _att_destination_bits(mnemonic, operands) == 8)
    return mnemonic in {"movzx", "movsx", "mov"} and "byte ptr" in operands


def _is_word_load(mnemonic: str, operands: str, arm: bool) -> bool:
    if arm:
        return bool(re.fullmatch(r"ldu?rs?h", mnemonic)) and "[" in operands
    if "%" in operands or "(" in operands:
        return "(" in operands and (bool(_X86_ATT_WORD_LOAD.fullmatch(mnemonic))
                                    or _att_destination_bits(mnemonic, operands) == 16)
    return mnemonic in {"movzx", "movsx", "mov"} and re.search(r"(?<![dqxyz])word ptr", operands) is not None


def _table_access(mnemonic: str, operands: str, arm: bool) -> tuple[list[str], int] | None:
    """(candidate index register families, entry bits) of a table-shaped load.

    Either address register can hold the index: compilers put a loaded byte in
    the base slot as often as in the index slot (`movzbl (%r10,%r9,1)` with
    %r10 just loaded). A single register qualifies only with a displacement
    (`movzbl table(%rax), %eax`, non-PIE code). Entry width comes from the
    load size, not the address scale."""
    if arm:
        if not _ARM_MEMORY.fullmatch(mnemonic) or not mnemonic.startswith("ld"):
            return None
        registers, _ = _address_registers(operands, True)
        if len(registers) < 2:
            return None
        if _is_byte_load(mnemonic, operands, True):
            bits = 8
        elif _is_word_load(mnemonic, operands, True):
            bits = 16
        else:
            bits = 64 if _operands(operands)[0].startswith("x") else 32
        return [_register_family(register, arm) for register in registers], bits
    registers, has_displacement = _address_registers(operands, False)
    if not registers or (len(registers) == 1 and not has_displacement):
        return None
    att = "%" in operands
    if _is_byte_load(mnemonic, operands, False):
        bits = 8
    elif _is_word_load(mnemonic, operands, False):
        bits = 16
    elif att:
        destination = _operands(operands)[-1].lstrip("%")
        if mnemonic.endswith("q") or re.fullmatch(r"r(?:\d+|[a-d]x|[sd]i|[sb]p)", destination):
            bits = 64
        else:
            bits = 32
    else:
        destination = _operands(operands)[0]
        bits = 64 if "qword ptr" in operands or re.fullmatch(r"r(?:\d+|[a-d]x|[sd]i|[sb]p)", destination) else 32
    return [_register_family(register, arm) for register in registers], bits


def _small_mask(mnemonic: str, operands: str, arm: bool) -> bool:
    """`and` with an immediate below 256, a bitfield extract of at most 8 bits,
    or a zero-extension of an 8-bit register: the value is bounded like a
    small table index (`(x >> 6) & 0x3f`, `(uint8_t)(crc ^ byte)`)."""
    if arm:
        if mnemonic == "and":
            match = re.search(r"#(0x[0-9a-f]+|\d+)\s*$", operands)
            return bool(match) and int(match[1], 0) < 256
        if mnemonic == "uxtb":
            return True
        if mnemonic == "ubfx":
            match = re.search(r"#\d+\s*,\s*#(\d+)\s*$", operands)
            return bool(match) and int(match[1]) <= 8
        return False
    if re.fullmatch(r"movz(?:bl|bq|bw|x)", mnemonic) and "(" not in operands and "[" not in operands:
        source = _operands(operands)[0 if "%" in operands else -1].lstrip("%")
        return bool(re.fullmatch(r"[abcd]l|[abcd]h|sil|dil|bpl|spl|r\d+b", source))
    if not re.fullmatch(r"and[lqwb]?", mnemonic):
        return False
    match = re.search(r"\$(0x[0-9a-f]+|\d+)", operands) if "%" in operands else \
        re.search(r",\s*(0x[0-9a-f]+|\d+)h?\s*$", operands)
    return bool(match) and int(match[1], 0) < 256


def _source_registers(operands: str, arm: bool) -> set[str]:
    """Register families read as sources (memory-operand registers included).

    Two-operand x86 forms also read their destination (`xor %cl, %r9b`)."""
    parts = _operands(operands)
    att = not arm and "%" in operands
    if arm:
        sources = parts[1:]
    elif att:
        sources = parts[:-1] + ([parts[-1]] if len(parts) == 2 else [])
    else:
        sources = parts[1:] + ([parts[0]] if len(parts) == 2 else [])
    tokens = (re.findall(r"%(\w+)", " ".join(sources)) if att
              else re.findall(r"(?<![#\w])([a-z][a-z0-9]*)\b", " ".join(sources)))
    return {_register_family(token, arm) for token in tokens
            if not re.fullmatch(r"lsl|lsr|asr|ror|[us]xt[bhwx]|byte|word|dword|qword|ptr", token)}


def table_lookups(instructions: Sequence[str], isa: str, *, window: int = 8) -> dict[int, dict]:
    """Small-table lookups in a contiguous instruction sequence.

    A load through `base + index*scale` qualifies when the most recent write to
    the index (within a short straight-line window, in address order) loads a
    byte from memory, masks below 256, or zero-extends an 8-bit register:
    `load byte -> index; load table[index]` (base64/hex decode, character
    classes), `table[(word >> 6) & 0x3f]` (base64 encode), `table[(u8)(crc ^
    byte)]` (CRC). Indexing by a loop counter (`row[x]`) does not qualify.

    Returns {position: {"entry_bits": 8|16|32|64, "recurrence": bool}}.
    `recurrence` marks a lookup whose index was derived from the register the
    loaded entry is combined into (a loop-carried dependency through the table:
    CRC and table-driven hashes). This is pattern matching, not dataflow
    analysis.
    """
    arm = isa.lower() in {"aarch64", "arm64", "arm64e"}
    parsed = [_parse(text, arm) for text in instructions]
    found: dict[int, dict] = {}
    for position, (mnemonic, operands) in enumerate(parsed):
        if not mnemonic:
            continue
        base = mnemonic.partition(".")[0] if arm else mnemonic
        if not (arm or "load" in _memory_categories(operands, False, mnemonic)):
            continue
        access = _table_access(base, operands, arm)
        if access is None:
            continue
        candidates, bits = access
        index = None
        for candidate in candidates:
            for back in range(position - 1, max(-1, position - 1 - window), -1):
                prior_mnemonic, prior_operands = parsed[back]
                if not prior_mnemonic or _destination_register(prior_mnemonic, prior_operands, arm) != candidate:
                    continue
                prior_base = prior_mnemonic.partition(".")[0] if arm else prior_mnemonic
                if _is_byte_load(prior_base, prior_operands, arm) or _small_mask(prior_base, prior_operands, arm):
                    index = candidate
                break  # the most recent write to the register decides
            if index is not None:
                break
        if index is None:
            continue
        # Registers the index was computed from (`xor %cl, %r9b` -> c).
        index_sources: set[str] = set()
        for back in range(position - 1, max(-1, position - 1 - window), -1):
            prior_mnemonic, prior_operands = parsed[back]
            if prior_mnemonic and _destination_register(prior_mnemonic, prior_operands, arm) == index:
                index_sources |= _source_registers(prior_operands, arm) - {index}
        destination = _destination_register(mnemonic, operands, arm)
        recurrence = False
        if destination is not None and not mnemonic.startswith(("mov", "ld")):
            # Entry combined in place: `xor table(,%r9,4), %ecx` with %ecx feeding the index.
            recurrence = destination in index_sources
        elif destination is not None:
            # Entry loaded, then combined: `ldr w10, [...]; eor w1, w10, w1, lsr #8`.
            for ahead in range(position + 1, min(len(parsed), position + 5)):
                next_mnemonic, next_operands = parsed[ahead]
                if next_mnemonic and _destination_register(next_mnemonic, next_operands, arm) in index_sources \
                        and destination in _source_registers(next_operands, arm):
                    recurrence = True
                    break
        found[position] = {"entry_bits": bits, "recurrence": recurrence}
    return found


def dependent_byte_lookups(instructions: Sequence[str], isa: str, *, window: int = 8) -> set[int]:
    """Positions of 8-bit-entry small-table lookups (see `table_lookups`)."""
    return {position for position, item in table_lookups(instructions, isa, window=window).items()
            if item["entry_bits"] == 8}


def lookup_categories(instructions: Sequence[str], isa: str) -> dict[int, list[str]]:
    """Per-position table-lookup categories for a contiguous sequence."""
    result: dict[int, list[str]] = {}
    for position, item in table_lookups(instructions, isa).items():
        categories = ["byte_table_lookup" if item["entry_bits"] == 8 else "wide_table_lookup"]
        if item["recurrence"]:
            categories.append("table_recurrence")
        result[position] = categories
    return result


_X86_NO_REGISTER_WRITE = re.compile(r"(?:cmp|test|bt|push)[bwlq]?|j[a-z]+|call[q]?|ret[q]?|nop[wlq]?|prefetch\w*|ud2|endbr(?:32|64)")
_ARM_NO_REGISTER_WRITE = re.compile(r"cmp|cmn|tst|ccmp|ccmn|fcmpe?|b|bl|blr|br|cbn?z|tbn?z|ret|prfm|st\w*")


def _destination_register(mnemonic: str, operands: str, arm: bool) -> str | None:
    """Register family an instruction writes; None for compares, tests,
    stores, branches and memory destinations."""
    base = mnemonic.partition(".")[0] if arm else mnemonic
    if (_ARM_NO_REGISTER_WRITE if arm else _X86_NO_REGISTER_WRITE).fullmatch(base):
        return None
    parts = _operands(operands)
    if not parts or not parts[0]:
        return None
    target = parts[-1] if (not arm and "%" in operands) else parts[0]
    if "(" in target or "[" in target:
        return None
    return _register_family(target, arm)


def summarize_instructions(instructions: Iterable[str], isa: str, *,
                           extra_categories: Sequence[Iterable[str]] | None = None) -> dict:
    """Count supplied instruction records once each, never dynamic executions.

    A contiguous instruction sequence also gets `byte_table_lookup` for
    data-dependent byte lookups; callers with a gappy (sampled) sequence pass
    precomputed per-record `extra_categories` instead.
    """
    instructions = list(instructions)
    lookups = lookup_categories(instructions, isa) if extra_categories is None else {}
    kinds = Counter({kind: 0 for kind in _KINDS})
    families: Counter = Counter()
    widths: Counter = Counter()
    categories: Counter = Counter()
    count = scalable = maximum = 0
    isa = isa.lower()
    arm = isa in {"aarch64", "arm64", "arm64e"}
    x86 = isa in {"x86_64", "x86", "amd64", "i386", "i686"}
    for position, text in enumerate(instructions):
        mnemonic, operands = _parse(text, arm)
        if not mnemonic:
            continue
        result = (_arm(mnemonic, operands) if arm else _x86(mnemonic, operands) if x86
                  else _result("unknown", notes=["Unsupported ISA: " + isa]))
        if position in lookups:
            categories.update(lookups[position])
        if extra_categories is not None and position < len(extra_categories):
            categories.update(extra_categories[position])
        count += 1
        kinds[result["kind"]] += 1
        if result["family"]:
            families[result["family"]] += 1
        if result["width_bits"] is not None:
            widths[str(result["width_bits"])] += 1
        categories.update(result["categories"])
        scalable += int(result["scalable"])
        if (result["kind"] == "vector" or "vector_transfer" in result["categories"]) and result["width_bits"] is not None:
            maximum = max(maximum, result["width_bits"])
    limitations = [
        "Counts describe supplied instruction records, not dynamic instruction counts, lane utilization, throughput, or stalls.",
        "Sampled-PC weights, if supplied separately, are execution samples, not causal stall or instruction-event counts.",
        "Text classification is conservative and incomplete; families do not establish full ISA requirements or compatible-host support (including AVX versus AVX2).",
        "width_counts includes scalar FP lane widths and transfer operand widths; max_vector_bits includes packed operations and full-width vector transfers, not scalar lanes.",
        "Memory and stack references do not prove cache misses, bandwidth pressure, spills, or redundant copies.",
    ]
    if scalable:
        limitations.append("SVE/SME vector length is runtime-dependent and is not inferred from element suffixes.")
    if kinds["unknown"]:
        limitations.append("Unsupported or ambiguous records remain unknown rather than being counted as packed operations.")
    return {"instruction_count": count, "kind_counts": dict(kinds),
            "family_counts": dict(sorted(families.items())),
            "width_counts": dict(sorted(widths.items(), key=lambda item: int(item[0]))),
            "category_counts": dict(sorted(categories.items())), "max_vector_bits": maximum,
            "scalable_instruction_count": scalable, "unknown_instruction_count": kinds["unknown"],
            "limitations": limitations}


def recommend_simd(summary: dict, cpu: CPUProfile, evidence_kind: str) -> list[dict]:
    """Produce falsifiable experiments only where supplied instruction evidence exists."""
    counts = summary.get("category_counts", {})
    recommendations = []
    caveat = ("Supplied instruction counts are not execution frequencies or causal stall evidence; "
              "sampled-PC weights do not establish stalls. No speedup or frequency/downclock effect is observed here.")

    def add(identifier: str, hypothesis: str, categories: tuple[str, ...], validation: str) -> None:
        observed = {name: counts[name] for name in categories if counts.get(name, 0)}
        if observed:
            recommendations.append({"id": identifier, "hypothesis": hypothesis,
                                    "evidence": {"kind": evidence_kind, "category_counts": observed, "limitations": caveat},
                                    "validation": validation})

    add("simd_shuffle_mask", "If these operations are hot and avoidable, retaining data or predicates in vector form or changing layout may reduce shuffle/extraction work.",
        ("shuffle", "mask_extract", "register_extract"), "Inspect dependencies and consumers in the matching release loop; register-bank transfers are not necessarily mask extraction. Preserve lane order and tail semantics, then compare equal-work variants on representative inputs.")
    add("simd_gather_scatter", "If indexed accesses limit this loop, improving locality or batching contiguous accesses may outperform gather/scatter.",
        ("gather", "scatter"), "Verify aliasing and ordering, inspect actual indices/cache behavior, and benchmark representative distributions; instruction presence alone is not a memory bottleneck.")
    add("simd_reduction", "If a loop-carried reduction dependency limits throughput, multiple independent accumulators or a later horizontal reduction may help.",
        ("reduction",), "Inspect the actual dependency chain; preserve overflow behavior and required floating-point rounding/NaN semantics, then measure equal-work variants including short inputs.")
    add("simd_memory", "If the observed memory traffic is hot and redundant, reuse loaded values or change blocking/layout; stack traffic warrants inspection, not an automatic spill diagnosis.",
        ("memory", "stack"), "Distinguish loads/stores, ABI saves, locals and proven spills in source/assembly; measure cache/bandwidth effects and end-to-end performance before accepting a change.")
    kinds = summary.get("kind_counts", {})
    if counts.get("byte_table_lookup", 0) and not kinds.get("vector", 0):
        extensions = {name.upper() for name in getattr(cpu, "simd_extensions", ())}
        if cpu.isa == "x86_64":
            options = ["SSSE3/AVX2 pshufb/vpshufb: 16-entry lookups per 128-bit lane; split larger tables by nibble "
                       "or range (e.g. compare/add offsets for an ASCII alphabet)"]
            if "AVX512VBMI" in extensions:
                options.append("AVX-512 VBMI vpermb (64-entry) / vpermi2b (128-entry) byte lookups across a full "
                               "zmm register, listed for the modeled CPU")
        else:
            options = ["NEON tbl/tbx: up to 64-entry lookups with a 4-register table (tbx for out-of-range fallback)"]
        recommendations.append({
            "id": "simd_byte_table_lookup",
            "hypothesis": ("The sampled code is scalar and loads bytes through an index that was itself loaded "
                           "from a byte or masked below 256, the shape of a small "
                           "lookup table (character classification, translation, decoding). If the table is small "
                           "and iterations are independent, a vector byte-shuffle lookup can translate a full "
                           "register of bytes per instruction instead of one byte per load."),
            "evidence": {"kind": evidence_kind,
                         "category_counts": {"byte_table_lookup": counts["byte_table_lookup"]},
                         "observed_vector_instructions": 0,
                         "target_cpu": cpu.cpu_id,
                         "candidate_instructions": options,
                         "limitations": caveat + " A byte load indexed by a loaded byte or a small mask is a straight-line "
                                                 "pattern match, not proof of a constant table; table size, contents and "
                                                 "loop independence are not inferred."},
            "validation": ("Confirm the indexed base is a constant table and its size; keep a scalar path for tails "
                           "and invalid input (vector code must report the same error position and padding "
                           "behavior); use runtime CPU feature dispatch; require bit-identical output on random and "
                           "adversarial inputs, then compare equal-work variants across input sizes."),
        })
    if counts.get("table_recurrence", 0):
        extensions = {name.upper() for name in getattr(cpu, "simd_extensions", ())}
        if cpu.isa == "x86_64":
            hardware = ["PCLMULQDQ/VPCLMULQDQ carry-less-multiply folding (any CRC polynomial; e.g. zlib-ng/Chromium "
                        "crc32 folding)", "SSE4.2 crc32 instruction, only for the CRC-32C (Castagnoli) polynomial"]
            if "VPCLMULQDQ" in extensions:
                hardware[0] += "; VPCLMULQDQ is listed for the modeled CPU"
        else:
            hardware = ["ARMv8 CRC32/CRC32C instructions (crc32b/w/x for ISO-HDLC, crc32c* for Castagnoli)",
                        "PMULL carry-less-multiply folding for other polynomials"]
        recommendations.append({
            "id": "simd_table_recurrence",
            "hypothesis": ("A table lookup's index is derived from the register the loaded entry is combined into: a "
                           "loop-carried dependency through memory (byte-at-a-time CRC, table-driven hashes). Each "
                           "step waits for load latency, so splitting the table (slicing-by-4/8/16: several "
                           "independent lookups per step) or a carry-less-multiply/CRC instruction can process "
                           "many bytes per dependent step."),
            "evidence": {"kind": evidence_kind,
                         "category_counts": {name: counts[name] for name in ("table_recurrence", "byte_table_lookup",
                                                                             "wide_table_lookup") if counts.get(name)},
                         "target_cpu": cpu.cpu_id,
                         "candidate_techniques": ["slicing-by-4/8/16 tables (portable; 4-16 KiB of tables)"] + hardware,
                         "limitations": caveat + " The recurrence is matched in a short straight-line window; the "
                                                 "algorithm (CRC polynomial, reflection) is not identified."},
            "validation": ("Identify the algorithm and polynomial; compare against the scalar result on random, "
                           "empty, unaligned and tail-length inputs (all lengths 0..64 plus large buffers); keep "
                           "runtime CPU feature dispatch; then compare equal-work variants across buffer sizes, since "
                           "folding wins only above a size threshold."),
        })
    maximum = summary.get("max_vector_bits", 0)
    families = summary.get("family_counts", {})
    matching_isa = (cpu.isa == "x86_64" and any(families.get(name) for name in ("sse", "avx", "avx512"))) or (cpu.isa == "aarch64" and families.get("neon", 0))
    if (matching_isa and 0 < maximum < cpu.vector_datapath_bits
            and not summary.get("scalable_instruction_count", 0)
            and summary.get("kind_counts", {}).get("vector", 0)
            and any(counts.get(name, 0) for name in ("arithmetic", "logic", "compare", "conversion"))):
        recommendations.append({
            "id": "simd_width_experiment",
            "hypothesis": "If this packed loop is hot, independent, and not memory-limited, a wider target-specific variant may help; wider is not automatically faster.",
            "evidence": {"kind": evidence_kind, "observed_max_vector_bits": maximum,
                         "modeled_target_bits": cpu.vector_datapath_bits, "target_cpu": cpu.cpu_id,
                         "limitations": caveat + " A static CPU model is not a compatible-host guarantee."},
            "validation": "Preserve scalar semantics, aliasing, bounds and tails; inspect exact extension requirements. Use runtime dispatch and CPUID/XGETBV/OS state gating on x86 (platform feature/OS checks on ARM). Compare equal-work variants on the real target across sizes; measure rather than assume frequency/downclock effects.",
        })
    return recommendations
