# DentalSegmentator to Core ML

These scripts make the Core ML model DentalSurfaceKit runs, from the published DentalSegmentator v100 checkpoint (Dataset112, fold 0). They come from Dental CBCT Studio; the conversion itself is unchanged, and this package adds checks and rewords the help text. They need Python 3.12 and the pinned packages in `requirements.txt`. The [main README](../../README.md#make-the-model) has the step-by-step commands, including how to get Python 3.12.

The checkpoint's [Zenodo record](https://zenodo.org/records/10829675) declares CC BY 4.0, and that license applies to every converted copy too: see [MODEL_LICENSE](../../MODEL_LICENSE). The converter downloads nothing itself and changes no source file.

| File | What it does |
| --- | --- |
| `convert_dentalsegmentator.py` | Verifies the archive and checkpoint (byte counts and SHA-256), rebuilds the network, converts it to Core ML, checks the conversion and publishes the `.mlpackage` |
| `dentalsegmentator_output_contract.py` | The `logits-v1` output contract the package requires, its provenance metadata, and the earlier `labels` contract kept for comparisons (NumPy only) |
| `expected_model_metadata.json` | The provenance metadata a package must carry; the Python and Swift tests both compare their own copies with it |
| `package_publication.py` | Stages the package beside its destination and replaces an existing one only after every check passed, with rollback |
| `verify_dentalsegmentator_structures.py` | Compares a converted model with the original PyTorch network on three patches of a scan of your own; prints only aggregate figures and writes nothing (needs SimpleITK) |
| `test_*.py` | Synthetic tests; no checkpoint or scan needed |
| `requirements.txt` | The pinned Python packages |

## What the converter checks and produces

- Strictly loads the original network, then replaces rank-five InstanceNorm with equivalent reductions, keeps sensitive normalization arithmetic in Float32 and stores and runs convolutions in Float16.
- Checks the rewritten network against the original on synthetic input (logit difference at most 1e-3), then traces it with TorchScript and checks the trace.
- Converts to Core ML with the output contract `logits-v1`: input `volume`, Float16 `[1, 1, 128, 160, 112]`; output `logits`, Float16 `[1, 6, 128, 160, 112]`, the raw class logits (no softmax or argmax), in the checkpoint's posterior/superior/patient-left tensor axes.
- Writes provenance into the model's metadata: model identifier, archive URL, archive and checkpoint SHA-256, source commit, spacing, orientation, normalization, label map and output contract. It checks that metadata in the staged package before publishing it, and DentalSurfaceKit refuses a model whose metadata does not match.
- Unless `--skip-runtime-validation` is given, compiles and runs the staged package on this Mac and compares it with PyTorch before publishing. `--skip-runtime-validation` is for hosts that cannot run Core ML and is not a validation result.
- Never replaces an existing package or `--trace-output` file unless `--force` is given; without it, a second run stops with "output already exists (pass --force)". It checks both destinations before it reads the archive, so a wrong name or an existing output fails at once rather than after the conversion. `--force` replaces only a file at `--trace-output`, never a directory or symbolic link, and only once the new trace is completely written.
- `--output-kind labels` reproduces an earlier Int32 label-map package, which DentalSurfaceKit does not accept: blending needs the logits.
- `--dicom-series <folder>` adds an optional parity check on a central patch of a scan of your own (needs SimpleITK). It writes no pixels or patient metadata. It is part of runtime validation, so the converter refuses it together with `--skip-runtime-validation`.

The separate parity script checks a finished package against the original network (with its unmodified InstanceNorm) on three patches of a scan: lower left, lower right and upper front. It reads only the folder it is given, not its subfolders, and when that folder holds several series it uses the one with the most files. It prints voxel counts, per-class Dice, overall label agreement and, for a logits package, logit and probability error, and fails below 99.5% agreement or 0.99 Dice for classes with at least 1,000 reference voxels. The [main README](../../README.md#make-the-model) shows the command.

Numerical agreement between the converted and original networks is not evidence of anatomical accuracy.

## Tests

```bash
/tmp/dentalsegmentator-venv/bin/python -B -m unittest discover -s Tools/ModelConversion -p 'test_*.py'
```

Run them with the converter's environment, as above, to include every test. With another `python3`, the publication and metadata tests and the converter's destination and option checks still run; the output-contract tests need NumPy, and the converter-wiring tests the pinned PyTorch and Core ML Tools, and are skipped without them.
