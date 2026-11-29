# Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Publish a locally generated model package without losing a prior candidate.

Only the requested destination and a uniquely owned sibling staging directory
are touched. Validation runs against the staged package before replacement.
``remove_compiled_model`` deletes the temporary compiled copy that runtime
checks make.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
from typing import Callable


def publish_package(
    output: Path,
    *,
    write: Callable[[Path], None],
    validate: Callable[[Path], None] | None = None,
    force: bool = False,
) -> None:
    output = output.expanduser()
    output = output.parent.resolve() / output.name
    if output.suffix != ".mlpackage":
        raise ValueError(f"output must end in .mlpackage: {output}")
    if output.is_symlink():
        raise ValueError(f"output must not be a symbolic link: {output}")
    if output.exists() and not force:
        raise FileExistsError(f"output already exists (pass --force): {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.stem}-staging-", dir=output.parent))
    candidate = staging / output.name
    backup = staging / "previous.mlpackage"
    preserve_recovery = False
    try:
        write(candidate)
        if not candidate.is_dir() or candidate.is_symlink():
            raise ValueError("The writer did not produce a model package directory")
        if validate is not None:
            validate(candidate)
        # Recheck after the possibly lengthy conversion/validation, before
        # moving any existing artifact. Do not follow a newly created symlink.
        if output.is_symlink():
            raise ValueError(f"output must not be a symbolic link: {output}")
        if output.exists():
            if not force:
                raise FileExistsError(f"output already exists (pass --force): {output}")
            output.rename(backup)
        try:
            candidate.rename(output)
        except BaseException:
            if backup.exists():
                try:
                    backup.rename(output)
                except BaseException as recovery_error:
                    # A failed rollback must not let cleanup erase the only
                    # retained copy. Leave its exact recovery path explicit.
                    preserve_recovery = True
                    raise RuntimeError(
                        f"Package publication and rollback failed; previous output is preserved at {backup}"
                    ) from recovery_error
            raise
    finally:
        if not preserve_recovery:
            shutil.rmtree(staging)


def remove_compiled_model(compiled_path: str | os.PathLike[str] | None) -> None:
    """Delete a compiled model (``.mlmodelc``) made only for a check.

    ``coremltools.models.utils.compile_model`` returns the path of a compiled
    copy that it leaves in place; Core ML writes it into a temporary folder.
    This removes that copy, and its parent folder too when the parent is
    Core ML's temporary item-replacement folder (named ``NSIRD_...``) and is
    left empty. Anything that is not a real ``.mlmodelc`` directory, such as
    a symbolic link, is left alone, so a wrong path never deletes other data.
    Failures to delete are ignored: they must not hide the check's result.
    """
    if not compiled_path:
        return
    path = Path(compiled_path)
    if path.suffix != ".mlmodelc" or path.is_symlink() or not path.is_dir():
        return
    shutil.rmtree(path, ignore_errors=True)
    parent = path.parent
    if parent.name.startswith("NSIRD_") and not parent.is_symlink():
        try:
            parent.rmdir()  # only succeeds when empty
        except OSError:
            pass
