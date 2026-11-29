# Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Controls for check_async_frames.py. By default they use synthetic
instruction listings and synthetic file headers only. `--compiler` also builds
AsyncFrameRepro.swift (in this folder) with the local swiftc and records
whether this toolchain still miscompiles it; the read-after-await variant must
always be clean.

Run: python3 -B Tools/AsyncFrameCheck/test_check_async_frames.py [--compiler]
 or: python3 -B -m unittest discover -s Tools/AsyncFrameCheck -p 'test_*.py'
Under unittest, set ASYNC_FRAME_CHECK_COMPILER=1 to include the compiler
control. The checks are unittest assertions, so they also hold under -O."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
CHECKER = Path(__file__).with_name("check_async_frames.py")
REPRO = Path(__file__).with_name("AsyncFrameRepro.swift")
COMPILER_VARIABLE = "ASYNC_FRAME_CHECK_COMPILER"
# The compiler control's result, kept for the record the script prints.
COMPILER_RECORD: dict = {}


def load():
    spec = importlib.util.spec_from_file_location("synthetic_async_frame_checker", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def listing(lines: list[str], start: int = 0x1000) -> tuple[list[int], dict[int, str]]:
    """Synthetic llvm-objdump text, parsed the way the checker parses a binary."""
    text = "\n".join(f"{start + 4 * index:x}:     \t{line.replace(' ', chr(9), 1)}"
                     for index, line in enumerate(lines))
    instructions = load().parse_disassembly(text)
    return sorted(instructions), instructions


def ends(module, lines, await_resume=False):
    addresses, instructions = listing(lines)
    state = (frozenset(), frozenset({"x22"})) if await_resume else (frozenset({"x22"}), frozenset())
    return sorted(end for _, _, end, _ in module.analyse(addresses, instructions, state))


def compiler_control(module) -> dict:
    """Builds the repro both ways; the toolchain bug may be fixed, the workaround must hold."""
    found = {}
    with tempfile.TemporaryDirectory(prefix="async-frames-") as temp:
        for variant, flags in (("held_across_await", []), ("read_after_await", ["-D", "READ_AFTER_AWAIT"])):
            binary = Path(temp) / variant
            subprocess.run(["xcrun", "swiftc", "-O", "-parse-as-library", "-swift-version", "6", *flags,
                            str(REPRO), "-o", str(binary)], check=True, capture_output=True, text=True)
            report = module.check(binary)
            # Explicit raises, not assert: these must fail under python -O too.
            if not report["checked"] > 0:
                raise AssertionError(f"no async function checked: {report}")
            found[variant] = [finding.get("demangled", finding["function"]) for finding in report["findings"]]
    if found["read_after_await"] != []:
        raise AssertionError(f"the read-after-await variant overflows: {found}")
    version = subprocess.run(["xcrun", "swiftc", "--version"], capture_output=True, text=True).stdout.strip()
    return {"swiftc": version.splitlines()[0] if version else None,
            "miscompiles_held_value": bool(found["held_across_await"]), "findings": found}


class SyntheticListingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load()

    def test_objdump_parsing(self):
        # The parser keeps "op operands" and drops objdump comments.
        _, parsed = listing(["ldr x8, [x22, #560] // =0x230", "b 0x1010 ; symbol"])
        self.assertEqual(list(parsed.values()), ["ldr x8, [x22, #560]", "b 0x1010"])

    def test_own_context_access_widths(self):
        # Entry and suspend-resume parts own x22; sizes come from the register and opcode.
        self.assertEqual(ends(self.module, ["ldr x0, [x22, #552]", "stp q0, q1, [x22, #16]", "strb w8, [x22, #9]",
                                            "ldrsw x9, [x22, #140]", "ret"]), [10, 48, 144, 560])

    def test_await_resume_parent_context(self):
        # An await-resume part reaches its own context through the callee's parent pointer,
        # exactly the store that overflowed a 0x230-byte context in the app.
        self.assertEqual(ends(self.module, ["ldr x19, [x22]", "str x0, [x19, #560]", "str x20, [x19, #568]",
                                            "ldr x22, [x22]", "ldr x8, [x22, #8]", "ret"], await_resume=True),
                         [16, 568, 576])

    def test_callee_context_excluded(self):
        # A callee context written before a tail call is not the function's own frame.
        self.assertEqual(ends(self.module, ["ldr x8, [x22, #16]", "mov x22, x0", "str x1, [x22, #1024]", "br x5"]),
                         [24])

    def test_copies_and_call_clobbers(self):
        # Copies follow the context; calls clobber x0-x18 but not callee-saved registers.
        self.assertEqual(ends(self.module, ["mov x19, x22", "mov x8, x22", "bl 0x9000", "ldr x0, [x19, #32]",
                                            "ldr x1, [x8, #64]", "ret"]), [40])

    def test_must_alias_joins(self):
        # A register is the context only when every path into a block says so.
        self.assertEqual(ends(self.module, ["cbz x0, 0x100c", "mov x19, x22", "b 0x1010", "mov x19, x1",
                                            "ldr x2, [x19, #600]", "ldr x3, [x22, #24]", "ret"]), [32])

    def test_frame_address_arithmetic(self):
        # Frame addresses taken with add count as reaching that offset.
        found = [(offset, end) for _, offset, end, _ in self.module.analyse(*listing(["add x1, x22, #384", "ret"]),
                                                                            (frozenset({"x22"}), frozenset()))]
        self.assertEqual(found, [(384, 384)])


class InputErrorTests(unittest.TestCase):
    """Input the checker cannot read exits 2 with an error, never 1 (an overflow)."""

    @classmethod
    def setUpClass(cls):
        cls.module = load()

    def run_checker(self, contents: bytes) -> tuple[int, str]:
        with tempfile.TemporaryDirectory(prefix="async-frames-input-") as temp:
            binary = Path(temp) / "binary"
            binary.write_bytes(contents)
            output = io.StringIO()
            with patch.object(sys, "argv", ["check_async_frames.py", str(binary)]), \
                    contextlib.redirect_stdout(output):
                status = self.module.main()
        return status, output.getvalue()

    def assert_input_error(self, contents: bytes, message: str):
        status, output = self.run_checker(contents)
        self.assertEqual(status, 2, output)
        self.assertIn("error:", output)
        self.assertIn(message, output)

    def test_text_file_is_an_input_error(self):
        self.assert_input_error(b"# DentalSurfaceKit\n" * 4, "not a 64-bit Mach-O")

    def test_empty_file_is_an_input_error(self):
        self.assert_input_error(b"", "not a 64-bit Mach-O")

    def test_thin_x86_64_binary_is_an_input_error(self):
        # A 64-bit Mach-O header for CPU_TYPE_X86_64 with no load commands.
        header = struct.pack("<IiiIIIII", 0xFEEDFACF, 0x01000007, 3, 2, 0, 0, 0, 0)
        self.assert_input_error(header, "arm64 code only")

    def test_universal_binary_without_arm64_slice_is_an_input_error(self):
        # A universal header (big-endian) with one x86_64 slice.
        header = struct.pack(">II", 0xCAFEBABE, 1) + struct.pack(">iiIII", 0x01000007, 3, 4096, 32, 12)
        self.assert_input_error(header, "no arm64 slice")

    def test_failed_tool_is_an_input_error(self):
        # A valid arm64 header, with nm failing as it does on a damaged file.
        header = struct.pack("<IiiIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 0, 0, 0, 0)
        failure = subprocess.CalledProcessError(1, ["nm"], output="", stderr="nm: truncated file")
        with patch.object(self.module.subprocess, "run", side_effect=failure):
            status, output = self.run_checker(header)
        self.assertEqual(status, 2, output)
        self.assertIn("nm: truncated file", output)


class CompilerControlTests(unittest.TestCase):
    def setUp(self):
        # Read when the test runs, not at import, so --compiler can set it.
        if os.environ.get(COMPILER_VARIABLE) != "1":
            self.skipTest(f"needs --compiler (or {COMPILER_VARIABLE}=1) and the local swiftc")

    def test_read_after_await_variant_is_clean(self):
        COMPILER_RECORD.update(compiler_control(load()))


def tests_in(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from tests_in(item)
        else:
            yield item


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--compiler", action="store_true", help="also build the repro with the local swiftc")
    arguments = parser.parse_args()
    if arguments.compiler:
        os.environ[COMPILER_VARIABLE] = "1"
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    # Listed before the run: a suite drops its tests as it runs them.
    names = [test.id() for test in tests_in(suite)]
    result = unittest.TextTestRunner(stream=sys.stderr).run(suite)
    if not result.wasSuccessful():
        return 1
    skipped = {test.id() for test, _ in result.skipped}
    checks = [name.rsplit(".", 1)[-1].removeprefix("test_").replace("_", " ")
              for name in names if name not in skipped]
    record = {"scope": "Synthetic instruction listings and file headers only; no binary or Xcode needed.",
              "python": sys.version.split()[0], "checks": checks}
    if arguments.compiler:
        record["scope"] = "Synthetic listings plus AsyncFrameRepro.swift built with the local swiftc."
        record["compiler"] = COMPILER_RECORD
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
