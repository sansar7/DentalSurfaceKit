#!/usr/bin/env python3
# Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Flags Swift async functions whose code reaches past their reserved context.

Each Swift async function has an async function pointer (mangled suffix `Tu`)
holding the context size its callers allocate with swift_task_alloc. If the
function's own code reads or writes the context beyond that size, it
overwrites the task allocator's next header, and the task crashes later in
swift_task_dealloc. Xcode 27.1 emitted exactly that for an async function of
the Dental CBCT Studio app in a coverage-instrumented Release build.
DentalSurfaceKit keeps the same check for its command-line tool:

    swift build -c release --product dental-surfaces
    python3 Tools/AsyncFrameCheck/check_async_frames.py .build/release/dental-surfaces

The check disassembles an arm64 Mach-O, follows the context register (x22,
and copies of it) through the entry function and every partial function
(`TQn_`, `TYn_`), and reports accesses at or past the reserved size. It is a
conservative, must-alias analysis: a report is an access the code certainly
makes through its own context.

Usage: check_async_frames.py BINARY [--symbols DSYM_DWARF] [--json OUT]
       check_async_frames.py --derived-data DIR [--derived-data DIR ...]
A stripped binary (an archive's app) needs `--symbols` with the DWARF file
inside its dSYM; `xcodebuild build` products keep their symbols.

Exit status:
  0  every async function found fits its context
  1  at least one function overflows its context
  2  nothing could be checked: no app, no executable or no async function
     symbols, or an input or tool error (a file that is not an arm64 Mach-O,
     an unreadable file, or a failed nm or llvm-objdump), printed as `error:`
"""

import argparse
import bisect
import json
from pathlib import Path
import plistlib
import re
import struct
import subprocess
import sys

MEMORY = re.compile(
    r"^(?P<op>ldr|str|ldur|stur|ldrb|strb|ldurb|sturb|ldrh|strh|ldurh|sturh|ldrsw|ldursw|ldrsb|ldrsh|"
    r"ldursb|ldursh|ldp|stp|ldnp|stnp|ldpsw|ldar|stlr|ldapr|ldaxr|stlxr)\s+(?P<operands>.+)$")
REGISTER = re.compile(r"^[xwqdsbhv]\d+$|^xzr$|^wzr$|^sp$|^lr$|^fp$")
OFFSET_ADDRESS = re.compile(r"\[(?P<base>x\d+|sp)(?:,\s*#(?P<offset>-?(?:0x)?[0-9a-f]+))?\](?P<writeback>!)?")
ADD_IMMEDIATE = re.compile(r"^(?P<op>add|sub)\s+(?P<dest>x\d+),\s*(?P<base>x\d+),\s*#(?P<offset>(?:0x)?[0-9a-f]+)$")
MOVE = re.compile(r"^mov\s+(?P<dest>x\d+),\s*(?P<source>x\d+)$")
PARTIAL_SUFFIX = re.compile(r"(TQ|TY)\d+_$")
NO_WRITE = ("str", "stur", "strb", "sturb", "strh", "sturh", "stp", "stnp", "stlr", "cmp", "cmn", "tst",
            "b", "bl", "br", "blr", "braa", "brab", "blraa", "blrab", "blraaz", "braaz", "ret", "retaa", "retab",
            "cbz", "cbnz", "tbz", "tbnz", "nop", "prfm", "dmb", "dsb", "isb", "hint", "brk", "udf", "fcmp",
            "ccmp", "ccmn", "fccmp", "st1", "st2", "st3", "st4", "msr", "pacibsp", "autibsp", "bti")


def number(text):
    return int(text, 16) if text.lower().startswith(("0x", "-0x")) else int(text)


def register_size(register):
    return {"x": 8, "w": 4, "q": 16, "d": 8, "s": 4, "h": 2, "b": 1}.get(register[0], 8)


def width(op, first_register):
    if op in ("ldrb", "strb", "ldurb", "sturb", "ldrsb", "ldursb"):
        return 1
    if op in ("ldrh", "strh", "ldurh", "sturh", "ldrsh", "ldursh"):
        return 2
    if op in ("ldrsw", "ldursw"):
        return 4
    size = register_size(first_register)
    return size * 2 if op in ("ldp", "stp", "ldnp", "stnp", "ldpsw") else size


def segments(path):
    """vmaddr -> file offset ranges for a thin arm64 Mach-O."""
    with open(path, "rb") as handle:
        data = handle.read()
    # Too short for any Mach-O header: say so instead of failing inside struct.
    if len(data) < 8:
        raise ValueError("not a 64-bit Mach-O")
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic == 0xBEBAFECA:  # FAT_CIGAM: pick the arm64 slice
        count = struct.unpack_from(">I", data, 4)[0]
        for index in range(count):
            cputype, _, offset, size, _ = struct.unpack_from(">iiIII", data, 8 + index * 20)
            if cputype == 0x0100000C:
                data = data[offset:offset + size]
                break
        else:
            raise ValueError("no arm64 slice")
    if len(data) < 32 or struct.unpack_from("<I", data, 0)[0] != 0xFEEDFACF:
        raise ValueError("not a 64-bit Mach-O")
    # nm and llvm-objdump are asked for arm64 code only, so a thin binary for
    # another CPU (an Intel build) is refused here rather than as a tool error.
    if struct.unpack_from("<I", data, 4)[0] != 0x0100000C:
        raise ValueError("not an arm64 Mach-O; the check reads arm64 code only")
    ncmds = struct.unpack_from("<I", data, 16)[0]
    cursor, result = 32, []
    for _ in range(ncmds):
        command, size = struct.unpack_from("<II", data, cursor)
        if command == 0x19:  # LC_SEGMENT_64
            vmaddr, vmsize, fileoff, filesize = struct.unpack_from("<QQQQ", data, cursor + 24)
            result.append((vmaddr, vmaddr + filesize, fileoff))
        cursor += size
    return data, result


def read_u32_pair(data, ranges, address):
    for start, end, fileoff in ranges:
        if start <= address < end - 7:
            return struct.unpack_from("<iI", data, fileoff + address - start)
    return None


def symbols(path):
    output = subprocess.run(["nm", "-n", "--defined-only", "-arch", "arm64", path],
                            capture_output=True, text=True, check=True).stdout
    text, afps = [], []
    for line in output.splitlines():
        parts = line.split(" ", 2)
        if len(parts) != 3:
            continue
        address, kind, name = int(parts[0], 16), parts[1], parts[2]
        if kind in ("t", "T"):
            text.append((address, name))
        if name.endswith("Tu") and name.startswith(("_$s", "$s")):
            afps.append((address, name))
    return text, afps


def disassemble(path):
    output = subprocess.run(
        ["xcrun", "llvm-objdump", "-d", "--no-show-raw-insn", "--no-print-imm-hex", "--section=__text",
         "--arch-name=arm64", path],
        capture_output=True, text=True, check=True).stdout
    return parse_disassembly(output)


def parse_disassembly(output):
    """address -> "op operands" from llvm-objdump text."""
    instructions = {}
    for line in output.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        head, _, rest = line.partition(":")
        try:
            address = int(head, 16)
        except ValueError:
            continue
        instruction = " ".join(rest.split("//")[0].split(";")[0].split())
        if instruction:
            instructions[address] = instruction
    return instructions


def analyse(addresses, instructions, start_state):
    """Must-alias dataflow of the own-context register set over one function."""
    if not addresses:
        return []
    index_of = {address: index for index, address in enumerate(addresses)}
    leaders = {0}
    successors = {}
    for index, address in enumerate(addresses):
        op, _, operands = instructions[address].partition(" ")
        operands = operands.strip()
        targets = []
        terminal = op in ("b", "br", "ret", "braa", "brab", "braaz", "retaa", "retab", "brk", "udf")
        conditional = op.startswith("b.") or op in ("cbz", "cbnz", "tbz", "tbnz")
        if op == "b" or conditional:
            target_text = operands.split(",")[-1].strip().split()[0]
            try:
                target = int(target_text, 16)
            except ValueError:
                target = None
            if target in index_of:
                targets.append(index_of[target])
                leaders.add(index_of[target])
        if (terminal or conditional) and index + 1 < len(addresses):
            leaders.add(index + 1)
        if not terminal and index + 1 < len(addresses):
            targets.append(index + 1)
        successors[index] = targets
    ordered = sorted(leaders)
    block_of, blocks = {}, []
    for position, leader in enumerate(ordered):
        end = ordered[position + 1] if position + 1 < len(ordered) else len(addresses)
        blocks.append((leader, end))
        for index in range(leader, end):
            block_of[index] = position
    predecessors = {position: set() for position in range(len(blocks))}
    for position, (_, end) in enumerate(blocks):
        for successor in successors[end - 1]:
            predecessors[block_of[successor]].add(position)

    def transfer(position, state, accesses):
        own, callee = set(state[0]), set(state[1])
        start, end = blocks[position]
        for index in range(start, end):
            address = addresses[index]
            text = instructions[address]
            op, _, operands = text.partition(" ")
            operands = operands.strip()
            memory = MEMORY.match(text)
            written = set()
            if memory:
                address_match = OFFSET_ADDRESS.search(operands)
                registers = [part.strip() for part in operands.split("[")[0].split(",") if part.strip()]
                if address_match:
                    base = address_match.group("base")
                    offset = number(address_match.group("offset") or "0")
                    post_index = address_match.end() < len(operands) and operands[address_match.end():].strip().startswith(",")
                    if base in own and not post_index and registers:
                        if accesses is not None:
                            accesses.append((address, offset, offset + width(op, registers[0]), text))
                    if base in callee and op == "ldr" and offset == 0 and registers and registers[0].startswith("x"):
                        written.discard(registers[0])
                        own.add(registers[0])
                        callee.discard(registers[0])
                        continue
                    if address_match.group("writeback") or post_index:
                        written.add(base)
                if op.startswith("ld"):
                    written.update(register for register in registers if register.startswith("x"))
            else:
                add = ADD_IMMEDIATE.match(text)
                move = MOVE.match(text)
                if add and add.group("base") in own:
                    offset = number(add.group("offset")) * (1 if add.group("op") == "add" else -1)
                    if accesses is not None and add.group("op") == "add":
                        accesses.append((address, offset, offset, text))
                    written.add(add.group("dest"))
                elif move:
                    dest, source = move.group("dest"), move.group("source")
                    own.discard(dest)
                    callee.discard(dest)
                    if source in own:
                        own.add(dest)
                    if source in callee:
                        callee.add(dest)
                    continue
                elif op in ("bl", "blr", "blraa", "blrab", "blraaz"):
                    written.update(f"x{n}" for n in list(range(0, 19)) + [30])
                elif op not in NO_WRITE and not op.startswith("b.") and operands:
                    first = operands.split(",")[0].strip()
                    if first.startswith("x"):
                        written.add(first)
                    elif first.startswith("w"):
                        written.add("x" + first[1:])
            own -= written
            callee -= written
        return own, callee

    universe = (frozenset(f"x{n}" for n in range(31)), frozenset(f"x{n}" for n in range(31)))
    inputs = {position: universe for position in range(len(blocks))}
    inputs[0] = start_state
    outputs = {}
    changed = True
    while changed:
        changed = False
        for position in range(len(blocks)):
            if position != 0:
                incoming = [outputs[p] for p in predecessors[position] if p in outputs]
                if incoming:
                    own = frozenset.intersection(*[frozenset(state[0]) for state in incoming])
                    callee = frozenset.intersection(*[frozenset(state[1]) for state in incoming])
                    new_input = (own, callee)
                else:
                    new_input = universe if position not in outputs else inputs[position]
                if new_input != inputs[position]:
                    inputs[position] = new_input
                    changed = True
            output = transfer(position, inputs[position], None)
            output = (frozenset(output[0]), frozenset(output[1]))
            if outputs.get(position) != output:
                outputs[position] = output
                changed = True
    accesses = []
    reachable = {0}
    frontier = [0]
    while frontier:
        position = frontier.pop()
        _, end = blocks[position]
        for successor in successors[end - 1]:
            target = block_of[successor]
            if target not in reachable:
                reachable.add(target)
                frontier.append(target)
    for position in sorted(reachable):
        transfer(position, inputs[position], accesses)
    return accesses


def check(binary, symbol_file=None):
    """{"checked": count, "findings": [...]} for one arm64 executable."""
    data, ranges = segments(binary)
    text, afps = symbols(symbol_file or binary)
    starts = [address for address, _ in text]
    partials = {}
    for address, name in text:
        match = PARTIAL_SUFFIX.search(name)
        if match:
            partials.setdefault(name[:match.start()], []).append((address, name, match.group(1) == "TQ"))
    instructions = disassemble(binary)
    sorted_addresses = sorted(instructions)

    def function_addresses(start):
        index = bisect.bisect_right(starts, start)
        end = starts[index] if index < len(starts) else start + 0x100000
        low = bisect.bisect_left(sorted_addresses, start)
        high = bisect.bisect_left(sorted_addresses, end)
        return sorted_addresses[low:high]

    findings, checked = [], 0
    for afp_address, afp_name in afps:
        pair = read_u32_pair(data, ranges, afp_address)
        if pair is None:
            continue
        relative, context_size = pair
        target = afp_address + relative
        entry_index = bisect.bisect_right(starts, target) - 1
        if entry_index < 0 or starts[entry_index] != target:
            continue
        base = afp_name[:-2]
        parts = [(target, text[entry_index][1], False)] + partials.get(base, [])
        checked += 1
        allocated = (context_size + 15) & ~15
        worst = None
        for address, name, await_resume in parts:
            start_state = (frozenset(), frozenset({"x22"})) if await_resume else (frozenset({"x22"}), frozenset())
            for where, offset, end, instruction in analyse(function_addresses(address), instructions, start_state):
                if end > allocated or (offset >= allocated and offset > 0):
                    if worst is None or end > worst["end"]:
                        worst = {"function": base, "context_size": context_size, "allocated": allocated,
                                 "end": end, "address": hex(where), "instruction": instruction, "part": name}
        if worst:
            findings.append(worst)
    if findings:
        names = "\n".join(finding["function"].lstrip("_") for finding in findings)
        result = subprocess.run(["xcrun", "swift-demangle", "--simplified"], input=names, capture_output=True, text=True)
        for finding, line in zip(findings, result.stdout.splitlines()):
            finding["demangled"] = line
    return {"binary": str(binary), "checked": checked, "findings": findings}


def release_executables(derived_data):
    """The executables of the Release apps an xcodebuild DerivedData holds."""
    executables = []
    for app in sorted(Path(derived_data, "Build/Products").glob("Release*/*.app")):
        mac = (app / "Contents").is_dir()
        info_path = app / "Contents/Info.plist" if mac else app / "Info.plist"
        with info_path.open("rb") as stream:
            name = plistlib.load(stream).get("CFBundleExecutable")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{app.name} names no executable")
        executables.append(app / "Contents/MacOS" / name if mac else app / name)
    return executables


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("binary", nargs="?")
    parser.add_argument("--symbols", help="symbol file for a stripped binary (its dSYM DWARF file)")
    parser.add_argument("--derived-data", action="append", default=[],
                        help="check every Release app built in this DerivedData (repeatable)")
    parser.add_argument("--json")
    arguments = parser.parse_args()
    if bool(arguments.binary) == bool(arguments.derived_data):
        parser.error("give one binary or at least one --derived-data")
    try:
        binaries = [Path(arguments.binary)] if arguments.binary else [
            executable for path in arguments.derived_data for executable in release_executables(path)]
    except (OSError, ValueError, plistlib.InvalidFileException) as error:
        print(f"error: {error}")
        return 2
    if not binaries:
        print("error: no Release app found")
        return 2
    reports = []
    for binary in binaries:
        if not binary.is_file():
            print(f"error: missing executable {binary}")
            return 2
        try:
            report = check(binary, arguments.symbols)
        except (OSError, ValueError, struct.error, subprocess.CalledProcessError) as error:
            # An input or tool failure means nothing was checked (status 2);
            # status 1 must mean only that a function overflows its context.
            detail = getattr(error, "stderr", None)
            print(f"error: {binary}: {error}" + (f"\n{detail.strip()}" if detail and detail.strip() else ""))
            return 2
        reports.append(report)
        print(f"{binary}: checked {report['checked']} async functions; "
              f"{len(report['findings'])} reach past their context")
        for finding in report["findings"]:
            print(f"- {finding.get('demangled', finding['function'])}: context {finding['context_size']:#x}, "
                  f"code reaches {finding['end']:#x} at {finding['address']} ({finding['instruction']})")
    if arguments.json:
        with open(arguments.json, "w") as handle:
            json.dump(reports, handle, indent=2)
    if any(report["findings"] for report in reports):
        return 1
    return 0 if all(report["checked"] for report in reports) else 2


if __name__ == "__main__":
    sys.exit(main())
