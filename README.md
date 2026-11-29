# DentalSurfaceKit

DentalSurfaceKit turns a dental cone-beam CT (CBCT) scan into 3D surface files. You give it a folder of DICOM images; it finds the **upper jaw** (with the rest of the upper skull in the scan), **lower jaw**, **upper teeth**, **lower teeth** and the **mandibular (inferior alveolar) canals**, and writes one STL file per structure, ready to view or 3D-print, plus a JSON record of how each surface was made.

Everything runs on your own Mac. Nothing is uploaded, there is no server to host or account to create, and no network connection is used while it runs.

It is the Surface Export pipeline of the Dental CBCT Studio app, published as source code for dental students, educators and researchers. DentalSurfaceKit is **source-available and free for noncommercial use** (see [Licensing](#licensing)).

> [!WARNING]
> **Not a medical device.** DentalSurfaceKit is for education and research only and is not intended for any medical purpose: not for diagnosis, treatment planning or surgical planning. It has not been validated for diagnostic use, it is not FDA-cleared or CE- or UKCA-marked, and it comes with no warranty of any kind. The surfaces come from a machine-learning model and can be wrong. Check every result against the source images.

![Smooth surfaces of the upper jaw and skull, both tooth arches, the lower jaw (shown see-through) and the mandibular canals (yellow)](docs/images/surfaces-overview.png)

![The lower jaw shown see-through, with the lower teeth and the mandibular canal running from the mandibular foramen to the mental foramen](docs/images/lower-jaw-and-canals.png)

<sub>Images: surfaces built by DentalSurfaceKit from case 280 of Li, Xiang (2024), *3D multimodal dental dataset based on CBCT and oral scan*, figshare, <https://doi.org/10.6084/m9.figshare.26965903.v3>, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: the published CBCT was converted to DICOM, segmented, turned into surfaces and rendered. The images are shared under CC BY 4.0.</sub>

## What it does

1. **Loads the scan.** Reads a CBCT series from a folder of DICOM files or a single multi-frame file (uncompressed, RLE, Deflate or JPEG Lossless). If the folder holds several volume-sized series, it lists them and stops, so you can run it again with `--series <index>`. If some files that look like slices cannot be read, it says how many, because missing slices would make the volume, and the surfaces, end early.
2. **Labels the anatomy.** Runs [DentalSegmentator](https://zenodo.org/records/10829675), a published deep-learning model by Gauthier Dot and colleagues, over the whole field of view with Apple's Core ML. The model labels the upper skull (including the upper jaw), the lower jaw, the upper and lower teeth (as two groups; teeth are not numbered) and the mandibular canals. DentalSurfaceKit splits the canals into left and right at the lower jaw's midline to clean each side, then exports both together.
3. **Builds surfaces** in one of two styles:
   - **Smooth** (the default): a printable solid. Marrow is filled, tooth sockets and the canal stay open, loose specks are removed, the surface follows the model's sub-voxel boundary and is smoothed, the jaws are moved onto the bone edge visible in the CT, and every surface is checked for closed, manifold geometry.
   - **Exact voxels**: a surface that follows every voxel step of the label. It is not closed or checked and usually needs repair before printing.
4. **Writes files.** Binary STL files in DICOM patient coordinates (LPS millimetres), so they line up with the scan in other DICOM-based software, and a JSON sidecar for each STL.

![The same part of a lower jaw built as Smooth (left) and as Exact voxels (right)](docs/images/smooth-vs-exact-voxels.png)

<sub>Same source and license as the images above.</sub>

[docs/METHODS.md](docs/METHODS.md) describes every step and parameter.

## What you need

- A Mac with Apple silicon and macOS 15 or later. Intel Macs have not been tested. A full-field scan takes about a minute to segment.
- Xcode, or Apple's command-line tools, with Swift 6. To install the command-line tools (they include `git`), run `xcode-select --install`. Running the tests needs Xcode itself (see [Run the tests](#run-the-tests)). This version was built and tested with Xcode 27.2 (Swift 6.4).
- To make the model (once): Python 3.12, a few gigabytes of free disk space for the Python packages and the downloaded model archive, and an internet connection for those downloads. macOS does not include Python 3.12 (the `python3` that comes with the command-line tools is older); install it from [python.org](https://www.python.org/downloads/) or with Homebrew (`brew install python@3.12`).

The model package you make is about 60 MB. Building the tool with `swift build -c release` takes about half a minute on an Apple-silicon Mac.

The Swift library also builds for iOS and iPadOS 18 or later. Segmentation needs a physical iPhone or iPad; the iOS Simulator cannot run this 3D model.

## Quick start

There are four steps. You do the first three once.

1. **Install the tools** listed in [What you need](#what-you-need).

2. **Get the code and build it:**

   ```bash
   git clone https://github.com/sansar7/DentalSurfaceKit.git
   ```

   ```bash
   cd DentalSurfaceKit && swift build -c release
   ```

3. **Make the model.** Follow [Make the model](#make-the-model), then come back here.

4. **Run it on a scan:**

   ```bash
   .build/release/dental-surfaces /path/to/dicom-folder \
     --model DentalSegmentator.mlpackage \
     --out ~/DentalSurfaces/first-study
   ```

That folder then holds `upper-jaw_smooth.stl`, `lower-jaw_smooth.stl`, `upper-teeth_smooth.stl`, `lower-teeth_smooth.stl` and `canals_smooth.stl`, each with a `.json` sidecar. Structures the model does not find are skipped. Keep output folders outside the repository, so surfaces made from a scan are never committed by accident.

### Try it without a scan

`Tools/SyntheticFixture/make_synthetic_cbct.py` writes a made-up, jaw-shaped phantom as a DICOM series (standard-library Python, about 21 MB). It is not anatomy and not a patient; it only shows that everything is installed and working. You still need the model from step 3. The model labels the phantom's simple shapes as all five structures, so expect five surfaces that mean nothing anatomically.

```bash
python3 Tools/SyntheticFixture/make_synthetic_cbct.py /tmp/synthetic-cbct
```

```bash
.build/release/dental-surfaces /tmp/synthetic-cbct \
  --model DentalSegmentator.mlpackage \
  --out /tmp/synthetic-surfaces
```

The run takes from about 15 seconds to about two minutes on an Apple-silicon Mac. The phantom script stops if its folder already exists, and the tool does not replace earlier surfaces without `--overwrite`. To try again, delete both folders first (`rm -rf /tmp/synthetic-cbct /tmp/synthetic-surfaces`) or use new folder names.

### Command-line options

| Option | Meaning |
| --- | --- |
| `--model <path>` | The `DentalSegmentator.mlpackage` you made (or a `.mlmodel`, or a compiled `.mlmodelc`). Required. |
| `--out <folder>` | Where to write the files; created if needed. Required. |
| `--style smooth` or `--style exact-voxels` | Surface style. Default: `smooth`. |
| `--structures <list>` | Comma-separated subset of `upper-jaw`, `lower-jaw`, `upper-teeth`, `lower-teeth`, `canals`. Default: all. |
| `--combined` | Also write `combined_smooth.stl`: one smooth surface of the structures built in this run. A jaw and its teeth fuse; the two arches stay separate solids unless they touch. |
| `--series <index>` | Which series to open when the folder holds several; without it, the tool lists them and stops. |
| `--overwrite` | Replace the files an earlier run wrote there under the names this run uses. Without it, a run stops before it starts if any file it would write already exists. The details are below the table. |
| `--version` | Print the version. |
| `-h`, `--help` | Show the help. |
| `--` | End of options: what follows is the DICOM folder, even if its name starts with `-`. |

An option's value can follow it or be joined to it with `=`, as in `--out=surfaces`. A path that starts with `~` starts in your home folder. Only one run at a time can write to an output folder; a second is refused.

**Overwriting earlier files.** With `--overwrite`:

- Each STL and its sidecar are replaced as a pair.
- When the run completes, earlier files under those names that it did not write again (a structure not found this time) are removed. Files under other names stay, and the run lists them.
- A run that is stopped or fails removes nothing it did not replace. If it wrote any files, it also lists the earlier files still present beside them.
- A locked file is skipped and named.

**Stopping a run.**

- Press Ctrl-C (or send SIGTERM or SIGHUP) to stop at the next safe point: files already written are complete, and earlier files the run did not replace are kept.
- A second Ctrl-C quits at once, but a file pair being written is finished or undone first.
- A run that is killed outright (`kill -9`, a power cut) can leave hidden `.earlier` or `.partial` files in the output folder. The next run into that folder names them and says what to do, and with `--overwrite` it puts a stranded earlier pair back and removes incomplete `.partial` files. In Finder, press Command-Shift-. (full stop) to show hidden files.

**Exit status.**

| Status | Meaning |
| --- | --- |
| 0 | The surfaces were written. Without `--structures`, structures the model did not find, or found only as fragments, are skipped. |
| 1 | An error. Examples are listed below the table. |
| 2 | The command line is not valid. |
| 130 | Stopped with Ctrl-C (129 for SIGHUP, 143 for SIGTERM). The tool ends by the signal itself, so a shell script running it stops too. |

Examples of errors that end a run with status 1:

- a missing DICOM folder or model
- an output folder that cannot be written to or that another run is using
- a folder with several series
- a model or scan that cannot be read
- no surface written
- a found structure that could not be built or written
- a structure named with `--structures` (or the `--combined` surface) that could not be written
- an earlier file `--overwrite` could not remove or put back

## Make the model

The model is not stored in this repository. You make your own copy once from the published DentalSegmentator weights, which are licensed CC BY 4.0 (see [MODEL_LICENSE](MODEL_LICENSE)). The converter checks the download's size and SHA-256, rebuilds the network, converts it to Core ML, and checks that the converted model agrees with the original network and carries the provenance metadata DentalSurfaceKit requires, before it publishes the package at `--output`.

1. Create a Python 3.12 environment and install the pinned packages (see [What you need](#what-you-need) for getting Python 3.12):

   ```bash
   python3.12 -m venv /tmp/dentalsegmentator-venv
   ```

   ```bash
   /tmp/dentalsegmentator-venv/bin/python -m pip install -r Tools/ModelConversion/requirements.txt
   ```

2. Download the model archive (about 230 MB) from its [Zenodo record](https://zenodo.org/records/10829675):

   ```bash
   curl -fL -o /tmp/Dataset112_DentalSegmentator_v100.zip \
     https://zenodo.org/api/records/10829675/files/Dataset112_DentalSegmentator_v100.zip/content
   ```

3. Convert it:

   ```bash
   /tmp/dentalsegmentator-venv/bin/python Tools/ModelConversion/convert_dentalsegmentator.py \
     --archive /tmp/Dataset112_DentalSegmentator_v100.zip \
     --output DentalSegmentator.mlpackage
   ```

Things to know about the conversion:

- **Memory and time.** Conversion needs much more memory than segmentation, because the PyTorch and Core ML versions of the network are in memory together. Conversion time and memory use were not measured for this release; they depend on the Mac.
- **An existing package is never replaced.** If `--output` already exists, the converter stops at once, before reading the archive, with "output already exists (pass --force)". Add `--force` to replace it, or choose another name.
- **Where to keep the model.** Keep `DentalSegmentator.mlpackage` anywhere you like and pass its path with `--model`. It is listed in `.gitignore` so it is never committed by accident.
- **Sharing the model.** If you share the converted model, you must keep its CC BY 4.0 attribution and license (see [MODEL_LICENSE](MODEL_LICENSE)).
- **Cleaning up.** When you have the model, you can delete the virtual environment and the downloads in `/tmp` (`rm -rf /tmp/dentalsegmentator-venv /tmp/Dataset112_DentalSegmentator_v100.zip /tmp/DentalSegmentatorWeights`), unless you want to run the parity script below, now or later. macOS also clears `/tmp` when it restarts.

### Optional: check the converted model

You can skip this section. The converter has already checked the model before publishing the package; the two checks here are for confirming it yourself.

**Compare it with the original network on a scan of your own.** The parity script compares the converted model with the original PyTorch network on three patches of a scan (lower left, lower right, upper front):

- Pass the folder that directly holds the scan's slices; subfolders are not searched.
- If that folder holds several series, the script uses the one with the most files without saying so, so give it a folder with only the series you want.
- It prints only aggregate figures (voxel counts, per-class Dice, logit error) for every patch and writes no scan data or images.
- It then fails if a patch's label agreement is below 99.5% or a class with at least 1,000 voxels in the patch has a Dice score below 0.99.

Unzip the archive, then run the script:

```bash
unzip -q /tmp/Dataset112_DentalSegmentator_v100.zip -d /tmp/DentalSegmentatorWeights
```

```bash
/tmp/dentalsegmentator-venv/bin/python Tools/ModelConversion/verify_dentalsegmentator_structures.py \
  --weights-directory /tmp/DentalSegmentatorWeights/Dataset112_DentalSegmentator_v100/nnUNetTrainer__nnUNetPlans__3d_fullres \
  --model DentalSegmentator.mlpackage \
  --dicom-series /path/to/dicom-folder
```

The converted model computes in half precision, so it differs slightly from the original network near class boundaries. On some scans a structure that appears only at the edge of a patch can fall just below the Dice gate; the overall agreement and the logit error show whether the difference is of that kind. Agreement with the original network is not evidence of anatomical accuracy.

**Check the model against the contract.** To check that a model meets the contract DentalSurfaceKit requires, run the model test with its path (this needs Xcode; see [Run the tests](#run-the-tests)):

```bash
DENTALSURFACEKIT_MODEL=$PWD/DentalSegmentator.mlpackage \
  swift test --filter DentalSegmentationTests/testModelMatchesInterfaceAndProvenanceContract
```

A second test, `testModelMatchesReferenceConversionChecksums`, compares the model with the checksums of the reference conversion that Dental CBCT Studio ships. A model you convert yourself does not match them, because Core ML writes random identifiers into `Manifest.json` and the `model.mlmodel` bytes can vary with protobuf map ordering. So that test is skipped unless you also set `DENTALSURFACEKIT_CHECK_REFERENCE_CHECKSUMS=1`, which is only useful for checking a copy of the reference conversion itself.

## Output files

**STL.** Binary STL in DICOM patient coordinates: millimetres, x toward the patient's left, y toward posterior, z toward superior (LPS). Every image must carry Pixel Spacing, Image Orientation (Patient) and Image Position (Patient); a series without them is refused rather than placed with assumed geometry.

**JSON sidecar.** One per STL, with: the structures and how many source voxels each had; the surface style; the coordinate system; the model's name, version, checkpoint SHA-256, license and source; the main Smooth processing parameters and the surface's geometry figures (triangle count, closed-manifold check, volume, area, what was filled or removed); and fields that state the surface was made by a model and has **not** been reviewed by a person. The sidecar holds no patient or study identifiers and no file paths.

Even without identifiers, a surface made from a patient's scan is still derived from patient data: handle it under the rules that apply to the scan.

## Use it from Swift

Add the package to the `dependencies` of your `Package.swift`, and the product to your target's `dependencies`:

```swift
.package(url: "https://github.com/sansar7/DentalSurfaceKit.git", from: "0.1.0")
```

```swift
.product(name: "DentalSurfaceKit", package: "DentalSurfaceKit")
```

Your own package must declare `.macOS(.v15)` or `.iOS(.v18)` (or later) in its `platforms`. Each release is tagged with its version number; 0.1.0 is the first.

```swift
import DentalSurfaceKit

// dicomFolderURL, modelURL and outputFolder are your own file URLs.
let study = try CBCTStudy.load(from: dicomFolderURL)
// study.unreadableFileCount > 0: some files that look like slices could not be read.
let segmenter = try await DentalSegmenter.load(modelAt: modelURL)
let result = try await segmenter.segment(study)
// result.structuresWithoutRemoteIslandCleanup: check these surfaces for stray pieces.

for structure in result.structuresFound {
    let surface: DentalSurface
    do {
        surface = try result.surface(for: structure, style: .smooth)
    } catch DentalSurfaceKitError.surfaceTooSmall {
        continue  // the model labelled only fragments of this structure
    }
    let stem = "\(structure.rawValue)_smooth"
    // The sidecar first, so an STL never exists without its record.
    try surface.writeSidecar(to: outputFolder.appendingPathComponent("\(stem).json"))
    try surface.writeSTL(to: outputFolder.appendingPathComponent("\(stem).stl"))
}
```

`result.combinedSurface(for:)` builds one smooth surface from several structures: a jaw and its teeth fuse, and the two arches stay separate solids unless they touch. Surface building is synchronous and can take tens of seconds per structure; run it off the main thread in an app. When these calls run inside a Swift task that is cancelled, loading, segmentation, surface building and STL writing stop with `CancellationError`. The errors to expect, each with a `localizedDescription` that says what went wrong:

- `CBCTStudy.load`: `DentalSurfaceKitError.seriesSelectionRequired` (pass one of the listed indices as `seriesIndex`), `.seriesIndexOutOfRange`, or `.studyCouldNotBeLoaded` for anything else, such as a missing path, an unreadable file, a ZIP archive or an unsupported transfer syntax. `CBCTStudy.listSeries`: `.studyCouldNotBeLoaded`.
- `DentalSegmenter.load`: `.unsupportedModelFile`, `.modelNotSupported` (a file Core ML cannot read, or a model that is not the expected one) or `.segmentationFailed`. A `.mlpackage` or `.mlmodel` is compiled into a temporary folder that the package removes when the segmenter is released.
- `segment`: `.studyNotSupported` (for example a field of view that is too large), `.modelNotSupported` or `.segmentationFailed`.
- `surface(for:style:)` and `combinedSurface(for:)`: `.structureNotFound`, `.noStructuresForCombinedSurface`, `.surfaceTooSmall`, `.notEnoughMemory` or `.surfaceBuildFailed`, and otherwise only `CancellationError`. The last three carry a `SurfaceBuildTarget` saying which surface failed; `.notEnoughMemory` also carries the `style` and `deviceLimitReached`, which is true when the one-eighth-of-RAM cap, not free memory, was the limit.
- `writeSidecar(to:)` and `writeSTL(to:)`: `.outputExists`, a file-system error, or (`writeSTL` only) `CancellationError`.

Printing a study, result, surface or segmenter shows only sizes, spacing and counts. A series' `location` (its subfolder or file name) and its description can contain a patient's name: show them only to the person who chose the folder.

A `DentalSurface` can be kept and passed between tasks; it does not hold the scan's voxels.

## Run the tests

```bash
swift test
```

Running the tests needs the full Xcode app. Apple's command-line tools alone can build and run the tool, but they do not include XCTest, which the tests use.

The Swift tests use synthetic data only; most are copied from Dental CBCT Studio with their expected values unchanged. The model-file tests are skipped unless `DENTALSURFACEKIT_MODEL` is set (see [Make the model](#make-the-model)). To run the whole pipeline on a scan of your own as a test, set `DENTALSURFACEKIT_MODEL` and `DENTALSURFACEKIT_STUDY` (and `DENTALSURFACEKIT_SERIES=<index>` when the folder holds several series). The test fails if any Smooth surface is not print-ready; the surfaces go to a temporary folder that is deleted afterwards:

```bash
DENTALSURFACEKIT_MODEL=$PWD/DentalSegmentator.mlpackage \
  DENTALSURFACEKIT_STUDY=/path/to/dicom-folder \
  swift test --filter RealScanIntegrationTests
```

The converter's own tests run with any `python3`, but the output-contract tests need NumPy and their converter-wiring cases the pinned PyTorch and Core ML Tools, and are skipped without them:

```bash
python3 -B -m unittest discover -s Tools/ModelConversion -p 'test_*.py'
```

To run them all, use the converter's environment from [Make the model](#make-the-model):

```bash
/tmp/dentalsegmentator-venv/bin/python -B -m unittest discover -s Tools/ModelConversion -p 'test_*.py'
```

Maintainers can also scan a Release build of the tool for one known Xcode optimizer defect (see [docs/METHODS.md](docs/METHODS.md#building-and-checking)); the scan reads Apple silicon (arm64) code only:

```bash
swift build -c release --product dental-surfaces && \
  python3 Tools/AsyncFrameCheck/check_async_frames.py .build/release/dental-surfaces
```

## Common problems

- **"This folder contains 2 DICOM series. Run again with `--series <index>`"**: the folder holds more than one scan. Each line gives the series' index, description, size and slice spacing, and its subfolder only when two lines would otherwise read the same. Add `--series` with the index you want.
- **"… is not a Core ML model" or "This model file is not the DentalSegmentator model DentalSurfaceKit expects"**: pass the `.mlpackage` made in [Make the model](#make-the-model), converted with the default `--output-kind logits`.
- **"… needs more memory than one surface build may use on this device"** or **"There is not enough free memory right now"**: one build may use at most one eighth of the Mac's RAM. For a Smooth surface, try `--style exact-voxels`; for `--combined`, combine fewer structures. In the second case, closing other apps can help.
- **"… already exists in the output folder. Use --overwrite to replace it."**: choose a new `--out` folder, or add `--overwrite`. **"Another dental-surfaces run is writing to the output folder"**: wait for that run to finish, or choose another folder.
- **"Warning: … file(s) in this folder look like scan slices but could not be read"**: the scan may be missing slices. Check that the folder was copied completely and that you can open every file, and check the surfaces against the scan.
- **"This scan's field of view is too large for the DentalSegmentator model"**: the scan needs more than 160 million voxels on the model's grid. Export a smaller field of view from the scanner software.

## Licensing

DentalSurfaceKit is **source-available, free for noncommercial use**. It is not open source: commercial use needs a separate license.

| What | License | File |
| --- | --- | --- |
| DentalSurfaceKit code and documentation | PolyForm Noncommercial License 1.0.0 | [LICENSE](LICENSE) |
| DentalSegmentator model, including any Core ML copy you make with the converter | Creative Commons Attribution 4.0 International (CC BY 4.0) | [MODEL_LICENSE](MODEL_LICENSE) |
| nnU-Net and dynamic-network-architectures (credited; the converter uses dynamic-network-architectures, which you install) | Apache License 2.0 | [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| Windowed-sinc smoothing ported from VTK (credited) | BSD-3-Clause | [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |
| README images in `docs/images` | CC BY 4.0, derived from Li (2024) | [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |

In plain terms (this summary is not legal advice; the license texts govern):

- **Allowed for free:** any noncommercial purpose, including personal study, teaching and research, and use by noncommercial organizations such as schools, universities, charities, public research and public health bodies, and government institutions.
- **Not covered without a separate license:** commercial use, for example selling DentalSurfaceKit or using it in a paid product or service.
- **The model is separate.** CC BY 4.0 lets anyone use, share and adapt the DentalSegmentator model, commercially too, as long as they credit its authors, link the license and say what was changed. Nothing in DentalSurfaceKit's license restricts those rights.

### Commercial licensing

To ask about a commercial license, fill in the [commercial license request form](https://github.com/sansar7/DentalSurfaceKit/issues/new?template=commercial_license.yml), which opens a GitHub issue. Describe your organization and how you would like to use DentalSurfaceKit. Please do not include patient data or confidential information in the issue.

## Contributing

Bug reports, questions and suggestions are welcome as [GitHub issues](https://github.com/sansar7/DentalSurfaceKit/issues/new/choose); pick the form that fits. Pull requests are not accepted yet. See [CONTRIBUTING.md](CONTRIBUTING.md). Never attach patient scans, surfaces made from them, or identifiable images to an issue, and remove file names, folder names and series descriptions from any output you paste, because they can contain patient names.

## Citations

If you use DentalSurfaceKit in your work, please cite the model and method it is built on (the same references are in [CITATION.cff](CITATION.cff), which GitHub turns into a "Cite this repository" button):

- Dot G, et al. DentalSegmentator: robust open source deep learning-based CT and CBCT image segmentation. *Journal of Dentistry*. 2024;147:105130. <https://doi.org/10.1016/j.jdent.2024.105130>
- Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*. 2021;18:203–211. <https://doi.org/10.1038/s41592-020-01008-z>

and, for the software itself:

- Gupta S. DentalSurfaceKit, version 0.1.0 [software]. 2026. <https://github.com/sansar7/DentalSurfaceKit>

## Acknowledgements

DentalSegmentator is by Gauthier Dot and the DentalSegmentator contributors, trained with nnU-Net by Fabian Isensee and colleagues at the German Cancer Research Center (DKFZ). The README images use a dataset published by Xiang Li. These authors do not endorse DentalSurfaceKit and have not reviewed it.

Copyright 2026 Sansar Gupta.
