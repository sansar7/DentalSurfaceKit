# Methods

This document describes how DentalSurfaceKit turns a CBCT series into surfaces: every step, in order, with its parameters. It is adapted from the model card of Dental CBCT Studio, whose Surface Export pipeline this package copies without changing algorithms, parameters or constants.

It describes methods only. It reports no measurements on patient studies and makes no comparison with other products. Nothing here is evidence of clinical accuracy: DentalSurfaceKit has not been validated for diagnostic use or treatment planning, and every result must be checked against the source images.

The pipeline:

```text
DICOM folder
  -> volume (stored values + affine modality map, patient geometry)          DICOMSeriesLoader
  -> model grid: full field resampled to the training spacing, normalized    DentalSegmentatorEngine
  -> overlapping tiles -> DentalSegmentator (Core ML) -> raw class logits
  -> Gaussian-weighted blend -> labels + soft margins                         DentalLogitsBlender
  -> canal laterality, island cleanup                                         DentalSegmentatorEngine, DentalSegmentationPostprocessor
  -> per-structure masks on the source grid                                   DentalSourceLabelMapping
  -> Smooth surface  (solid preparation, label-grid extraction, smoothing,    DentalSmoothSurfaceBuilder
                      CT-edge refinement, simplification, checks)
     or Exact voxels surface (occupancy field, marching tetrahedra)           DentalSegmentSurfaceBuilder
  -> STL in DICOM patient LPS millimetres + JSON sidecar                      STLExporter, SurfaceExportFrame
```

## 1. Loading the scan

- **Formats.** A folder of single-frame DICOM files or one multi-frame (Enhanced CT) object. Transfer syntaxes: implicit and explicit VR little endian, explicit VR big endian, Deflate, RLE, and JPEG Lossless (Process 14, including first-order prediction). Lossy JPEG, JPEG-LS and JPEG 2000 are not supported. A DICOMDIR index is not an image; pass the folder that holds it instead. The folder is searched with its subfolders, except hidden files and folders, the contents of package bundles and subfolders reached through a symbolic link; linked files are read through their targets. A ZIP archive is reported as one to unpack first.
- **Series choice.** Files are grouped by study, series, matrix and pixel encoding. Original series with at least three frames and at least a quarter of the largest series' frames rank first, ahead of derived reformats, scouts and secondary captures; then by frame count. A folder with more than one volume-sized candidate asks the caller to choose.
- **Geometry.** Every image must carry Pixel Spacing, Image Orientation (Patient) and Image Position (Patient); a series without them is refused rather than placed with assumed geometry. Slices are sorted along the normal of Image Orientation (Patient); spacing comes from the sorted positions and is checked for regular stacks. Image Position (Patient) of the first sorted slice is kept so surfaces can be placed in patient coordinates.
- **Values.** Stored values are biased at decode time so that the modality value is always `stored × slope + intercept`, for signed and unsigned data alike.
- **Pixel padding.** Values that fill the region outside the reconstructed field of view (declared by Pixel Padding Value and Range Limit, or detected as a constant at the lowest value that fills the corners outside the inscribed cylinder) are left out of the study histogram (section 6). Source voxels are never changed.
- **Unreadable slices.** Files that look like image slices but cannot be read or decoded (no permission, empty, cut short or damaged) are counted (`CBCTStudy.unreadableFileCount`), and the command-line tool warns when there are any, because slices missing at either end of a stack shorten the volume without an error. A file counts as a possible slice when it ends in `.dcm` or `.dicom` or starts with the DICOM preamble, or, when it cannot be opened or is shorter than 132 bytes, when its name has no extension or a numeric one and contains a digit. DICOM objects that are not slices are not counted: reports, notes, presentation states, documents, colour pictures, secondary captures such as screenshots, and complete images without slice position and orientation. A screenshot passed on its own is reported as such. When the slice spacing is irregular and unreadable slices were found, the error says they are the likely cause.
- **Privacy.** The Patient ID is read with each file's header only to check that the files of a series belong to one patient; it is not kept after loading and never appears in a message or output. Patient name and study date are not read.

## 2. The model

[DentalSegmentator](https://zenodo.org/records/10829675) (Dataset112, v100, fold 0) by Gauthier Dot and colleagues, an nnU-Net 3D full-resolution model trained on CT and CBCT. It predicts six classes:

| Class | Name | Exported as |
| --- | --- | --- |
| 0 | background | — |
| 1 | Upper Skull | **Upper jaw + skull** (`upper-jaw`): the maxilla together with the rest of the upper skull in the field of view; the model has no isolated-maxilla class |
| 2 | Mandible | **Lower jaw** (`lower-jaw`) |
| 3 | Upper Teeth | **Upper teeth** (`upper-teeth`): one aggregate mask; teeth are not identified or numbered |
| 4 | Lower Teeth | **Lower teeth** (`lower-teeth`): one aggregate mask |
| 5 | Mandibular canal | **Mandibular canals** (`canals`): both bony canals together; the model does not segment the nerve itself. The tool's output titles them "Mandibular canals (IAN)", after the inferior alveolar nerve they carry |

**Conversion** (`Tools/ModelConversion/convert_dentalsegmentator.py`). The converter verifies the archive and checkpoint byte counts and SHA-256, rejects unsafe archive paths, validates the trained plans, normalization and label map, and strictly loads the original network. It rebuilds the PlainConvUNet with dynamic-network-architectures, replaces rank-five InstanceNorm with equivalent reductions, keeps sensitive normalization arithmetic in Float32 and stores and runs the convolutions in Float16, removes training and deep-supervision state, and returns the six raw class logits of each tile (no softmax or argmax in the model). It checks the rewritten network against the original on synthetic input (logit difference at most 1e-3), and the Core ML package's provenance metadata and its output against PyTorch, before it publishes the package.

**Contract** (checked before any study is segmented):

| Property | Value |
| --- | --- |
| Input | `volume`, Float16 `[1, 1, 128, 160, 112]` |
| Output | `logits`, Float16 `[1, 6, 128, 160, 112]`, contract `logits-v1` |
| Checkpoint tensor axes | posterior, superior, patient-left |
| Training spacing | 0.43164101243019104, 0.31200000643730164, 0.43164101243019104 mm (tensor axes) |
| Normalization | modality values clipped to [−208, 3070], minus 1178.261474609375, divided by 611.7098999023438 |
| Provenance metadata | model identifier, archive URL, checkpoint and archive SHA-256, source commit, spacing, orientation, normalization, label map and output contract, all required to match (`Tools/ModelConversion/expected_model_metadata.json`) |

Reference hashes of the conversion (also in `DentalModelInfo`):

| Artifact | SHA-256 |
| --- | --- |
| Published Dataset112 archive | `bc5510cc93bc2100ab1faccb63512e09c1ca326c738b0a9939c074d82b38a4ac` |
| Original fold-0 checkpoint | `a3a91ae0f8d7ab403d8662e47d2f0bdf7fc51e7783b46632841274dff8266c32` |
| Float16 weight blob | `9f6856a2fccf70b584ff2d384da11e91aa19c75f2cf918eddb0df1c9be020641` |
| Core ML specification, raw `model.mlmodel` bytes of the reference conversion | `e03bf5c6d1c87b725618d3e18112f68de7d30ff8395973d372ff2fd6f206e0d7` |
| Reference package tree (`Dataset112-v100-coreml-logits-1`) | `fded5104ad8909ef6f7939fd882da7722b5d20d2d4b015d2e1eeb8d41914dbaf` |

These describe the reference conversion only; a fresh conversion is not checked against them. Its raw `model.mlmodel` bytes can differ with protobuf map ordering, and Core ML writes random item identifiers into `Manifest.json`, so the package tree hash of a fresh conversion never matches the reference.

## 3. Inference

- **Full field.** The whole acquired field is used; there is no crop around the teeth. The model grid has canonical axes increasing superior, anterior and patient-right, so left and right stay correct for feet-first, flipped and oblique reconstructions. Its spacing is the training spacing (0.312 × 0.431641 × 0.431641 mm along superior, anterior, right). A field larger than 160 million model voxels is refused rather than cropped or resampled at another spacing, with an error about the scan that gives the number of model voxels it needs.
- **Resampling.** Each model voxel's position is mapped through the patient frame into the source volume and sampled trilinearly from stored values; the modality map and the normalization above are then applied. Samples outside the source field are air (−208 after clipping). Source coordinates within 1e-9 voxel of the first or last plane are snapped onto it.
- **Tiles.** Tiles of 160 × 128 × 112 canonical voxels start every half tile along each axis, and the last tile is clamped to the field edge. Where the field is smaller than a tile, the rest of the tile, beyond the field's far edge, is filled with zero after normalization. nnU-Net itself pads a small field equally on both sides and spaces the same number of tiles evenly between the field's ends, so tile positions, and with them the blended logits, can differ slightly from nnU-Net's own output. Swift gathers each tile into the checkpoint's own tensor layout (transpose superior/anterior, reverse anterior and right) and scatters the result back, so the Core ML graph keeps its trained layout. Each tile is predicted once: there is no test-time mirroring and no fold ensemble (only fold 0 is published).
- **Blending** (`DentalLogitsBlender`, after nnU-Net v2's `predict_sliding_window_return_logits`). Each tile's logits are weighted by nnU-Net's Gaussian importance map, computed in the checkpoint's tensor axes with sigma one eighth of the tile size, centre at index `i // 2`, peak 10, cast to Float16, with voxels that round to zero raised to the map's smallest nonzero value. Weighted logits are summed into a Float16 accumulator, as nnU-Net's half-precision accumulators do. To bound memory the accumulator is a ring one tile wide along the canonical axis that gives the smallest ring; slabs that no later tile reaches are finalized and their ring slots cleared. The label is the argmax of the weighted sum, with the first maximum winning as in `torch.argmax`.
- **Soft margins.** For each voxel whose winner leads the runner-up by less than 8 logits, the runner-up class and the margin `min(l1 − l2, 8) × 255 / 8` (steps of about 0.031 logit) are stored, so a surface can later be placed between voxels where the two competing logits cross, as nnU-Net's resample-then-argmax does. The margin is the top-two difference divided by the summed Gaussian weight at that voxel, recomputed from the covering tiles. Records are sparse; above one voxel in eight the table switches to dense storage of 2 bytes per voxel.
- **iOS memory check.** On a physical iPhone or iPad a study is refused before allocation when the known inference buffers plus a 256 MB reserve exceed the app's available memory. Segmentation is refused in the iOS Simulator.

## 4. Labels after inference

- **Canal laterality.** The model's single canal class is split into left and right at the midpoint of the mandible's transverse extent, measured between the 1st and 99th percentiles of mandible voxels along the patient's left-right axis. Without a mandible the canal stays undivided. The split uses the mandible, not the canal, so a scan with one canal keeps one side. It assumes both halves of the mandible are in the field: when the field cuts one side off, the midpoint moves and a single canal can be divided between the two sides.
- **Cleanup** (`DentalSegmentationPostprocessor.cleanJawAndCanalLabels`). It only ever sets voxels to background; it never fills anatomy or relabels one structure as another.
  - Face-connected components smaller than 1 mm³ are removed (the voxel threshold is kept between 2 and 64).
  - For each canal side, fragments are grouped into clusters whose members lie within 15 mm of each other. The cluster with the longest anterior–posterior span of at least 25 mm and at least 80 voxels is kept and the others removed; when a second cluster is nearly as long (within 8 mm) and at least 75% as large, nothing is removed.
  - A disconnected jaw island is removed only when it is smaller than 1% of the largest component of that jaw and its bounding box lies more than 15 mm from every component at least 1% as large.
  - The canal and jaw steps have fixed working limits. A structure too large or too fragmented for them, which a single large structure such as the upper skull in a wide field of view can be on its own, keeps its remote fragments as predicted; tiny islands are still removed. The progress output names such structures, and `DentalSegmentationResult.structuresWithoutRemoteIslandCleanup` lists them; the sidecar does not record it.
  - Soft margins of voxels the cleanup cleared are invalidated.

## 5. Masks on the source grid

Every source voxel takes the label of its nearest model voxel (`DentalSourceLabelMapping`: an affine map from source indices to model indices, rounded). A structure's mask is the set of source voxels whose label belongs to it; the mandibular canals' mask holds both sides. Masks are bit-packed and built in one pass over the part of the source field the model grid covers.

## 6. Smooth surfaces

`DentalSmoothSurfaceBuilder`, pipeline version `dental-smooth-surface-5`. The steps below run for one structure, or for several merged into one STL (`--combined`).

**Air threshold.** A histogram of every second voxel along each axis (1,024 bins over the declared stored range, pixel padding left out) is split once by Otsu's method; the split, clamped to the study's value range, is the air threshold. Without a clear split the display window's centre minus 0.24 × its width is used.

**Solid preparation** (on the source grid; `SegmentSolidPreparation`):

| Parameter | Jaws | Teeth | Canals |
| --- | --- | --- | --- |
| Closing radius (exact Euclidean ball) | 0.6 mm | none | none |
| Air guard: the closing never adds a voxel below the air threshold | yes | (no closing) | (no closing) |
| Enclosed cavities filled | yes | yes | yes |
| Air-filled cavities left open | ≥ 100 mm³ with more than 10% of voxels below the air threshold | same | same |
| Pieces kept (26-connected) | ≥ 50 mm³ and ≥ 0.1% of the largest piece; a single jaw export also keeps only pieces that hold a voxel of that jaw | ≥ 10 mm³ | ≥ 5 mm³ |
| Own-arch teeth seal the sockets, then are carved out with a one-voxel guard | yes | — | — |
| Canal seals the mandible's marrow, then is carved out as an open tunnel | lower jaw, unless the canal is in the same export | — | — |

- The closing's bridges are then peeled off from the outside inwards wherever removing a voxel keeps the closed solid's topology (face-connected solid, 26-connected background), and peeled voxels within one voxel of a remaining seal are put back so the seal survives sampling onto the label grid. Pores and foramina narrower than the ball stay open, and concave corners keep their labelled shape.
- **Lower jaw:** a second, detection-only 0.8 mm closing finds marrow behind a foramen wider than the 1.2 mm gap the 0.6 mm closing bridges. After the 0.6 mm closing's own fill, every cavity it found of at least 100 mm³ that is still empty joins the solid; its bridges never do, so the foramen stays an open pit. Unlike the 0.6 mm closing, which is stopped by every air voxel, the detection closing ignores isolated air specks (air voxels with fewer than 14 of their 27 neighbours in air), which streak artefacts leave inside marrow.
- **Combined exports:** when the export holds structures of both arches, each arch is prepared on its own (upper jaw and upper teeth; lower jaw, lower teeth and canal) and the two solids are then joined, so no closing bridge spans the gap between the arches. Both arches use the export's settings: when the export contains a jaw, the jaw settings in the table apply to the whole export, including an arch that holds only teeth, and only the arch with the lower jaw runs the 0.8 mm detection closing. A canal exported in the same STL stays solid instead of being carved out. Without a jaw, teeth and canal keep their own preparation: no closing, and pieces under 10 mm³ dropped (5 mm³ when the canal is included).
- Whole teeth are never removed.

**Extraction on the label grid.** The prepared solid is sampled onto the model's label grid through the same nearest-cell map that made the masks. Each cell takes the share of its source voxels that are inside the solid, `round(255 × inside / total)`, so a cell nothing changed is 0 or 255; a cell no source voxel maps to takes the value of the source voxel nearest its centre. Outside pieces that cannot be reached from the grid's border are then filled (when the preparation left an air cavity open, only pieces up to 50 mm³), and inside pieces, connected the way the extractor's tetrahedra connect samples, are cleared when they fall below the table's piece limits. When two arches were joined, the fraction-of-largest limit is not applied again, because each arch already applied it to its own pieces.

Last, cells on the surface take their value from the stored soft margins when all of the following hold: the cell's source voxels all agree and its value matches its own label, so nothing changed it; the model's winning class there is the cell's own label and the runner-up class lies on the other side of the surface; and every neighbour across the surface qualifies in the same way and belongs to that runner-up class. Such a cell takes `128 + 127 × margin / 8` inside the solid or `127 − 127 × margin / 8` outside it. Every other cell keeps its value. Marching tetrahedra then places the surface where the interpolated value crosses the middle of the 0–255 range, which between two soft-margin cells is where the linearly interpolated logit difference changes sign. Soft values never cross the middle, so the topology is that of the prepared solid sampled on the label grid. Without a label grid the surface is extracted on the source grid instead.

**Smoothing and repair.**

- Windowed-sinc smoothing (`SurfaceSmoother`): pass band 0.01 and 40 iterations for jaws and teeth, 0.02 and 40 for the canals (and for combined teeth-and-canal exports), each vertex limited to 0.4 mm of displacement.
- Folds: triangles smoothing turned over are relaxed toward the unsmoothed surface.
- Rims (jaws and combined exports with a jaw): five lambda–mu passes on rim vertices only (free edges of thin plates, socket septa, foramen rims).
- Shells below 0.5 mm³ after smoothing are dropped.

**CT-edge refinement** (`SurfaceEdgeRefiner`). Applied to jaws, and to combined exports that contain a jaw. Teeth and the canals are not refined.

- **Finding the edge.** Each vertex samples the CT ±1.5 mm along its normal in 0.1 mm steps and locates the edge halfway between the cortical peak inside and the darkest value outside, which must agree with the steepest descent.
- **When an edge counts.** Only with all of these:
  - at least 20% (full weight at 40%) of the surface's median bone contrast
  - one clean transition
  - nothing bright again within 0.8 mm outside
  - a half-maximum wall thick enough (no weight at 0.7 mm, full weight at 1.1 mm)
  - nothing brighter than the median outside level plus two median contrasts (enamel, metal) on the profile
- **Wall limits on the lower jaw.** On the lower jaw, and on combined exports that contain the lower jaw but not the upper jaw, the wall limits are set instead at 2.7 and 4.2 times the edge blur the refiner measures on the CT's own thick cortex (limited to 0.35–1.0 mm and 0.55–1.6 mm; the millimetre values are used when fewer than 500 profiles qualify).
- **Vertices that stay put.** Vertices within 1 mm of a tooth voxel or 0.6 mm of the canal, thin walls and unclear edges vote to stay put. (The app also protects 0.3 mm around voxels a user edited; this package never edits masks, so that rule does not apply here.)
- **Limits on each move.** The displacement field (not the positions) is averaged over 0.6 mm, each move is limited to 0.35 mm, no triangle may turn more than 40°, and the topology never changes.

**Simplification** (`SurfaceSimplifier`, quadric edge collapse). Error bound 0.05 mm, relaxed to 0.12 mm (0.10 mm for the canals) when the target is not reached; normals may not turn past a dot product of 0.2; triangle quality at least 0.02; vertices closer than 10 µm are merged or moved apart wherever that keeps triangle quality, so a slicer's vertex weld keeps the surface closed (a best effort: a pair it cannot separate is left as it is). Surfaces of 600,000 triangles or more are first simplified in eight fixed slabs, which run in parallel when memory allows and in sequence otherwise, with the same result.

| Structure | Triangle target |
| --- | --- |
| Upper jaw + skull | 400,000, or 10 per mm² of smoothed surface if more, up to 800,000 |
| Lower jaw | 300,000 |
| Each tooth arch | 200,000 |
| Mandibular canals | 60,000 |
| Combined | 600,000; scaled with area like the upper jaw (up to 800,000) when it contains the upper jaw |

**Checks.** The final surface is checked for closed, manifold geometry (no open, non-manifold, inconsistently wound or degenerate edges), pinched vertices and positive volume. A surface that passes is reported as print-ready (`isPrintReady`, and "closed manifold" in the command-line output); one that fails is reported as "NOT print-ready" with the sidecar fields that show why (`smoothSurface.closedManifold`, `pinchedVertexCount` or `volumeCubicMillimetres`). The JSON sidecar records the main parameters (closing, cavity detection, smoothing, rim passes, CT-edge refinement settings and results, triangle target and simplification outcome) and the surface's figures.

## 7. Exact voxels surfaces

`DentalSegmentSurfaceBuilder` and `MaskSurfaceBuilder`. The mask is written into an occupancy field on the source grid and extracted with marching tetrahedra (`SkullMeshBuilder`).

- **Jaws and teeth: balanced occupancy.** Each sample is 75% its own membership and 25% the share of its 3 × 3 × 3 neighbourhood inside (scaled as `(81 × inside + neighbours) × 40` on 0–4,320, threshold 2,160). Every voxel centre keeps its membership, and flat walls sit halfway between samples without an outward bias.
- **Mandibular canals: pinned core.** Inside samples are full (4,095); outside samples take the neighbourhood share (threshold 2,048), so thin canals are not narrowed.
- **Sampling.** Every source voxel is tried first, on a half-voxel lattice (each voxel step split in two along each axis) for a continuous surface. If that does not fit the memory budget (section 9), the builder retries in this order: one worker instead of several, then without the half-voxel split (again with several workers, then one), then on coarser grids, each tried the same way, never coarser than about 24 samples across the structure's longest side. The sidecar records the step used, the step requested and why it changed.
- Exact voxels surfaces are **not** closed or checked. They usually contain open and non-manifold edges and many shells, so they need repair before 3D printing.

## 8. Coordinates and files

Surfaces are built in a centred scene frame: millimetres from the centre of the volume, x along columns, y along slices, z against rows. `SurfaceExportFrame` maps every vertex into DICOM patient coordinates (LPS millimetres: x to the patient's left, y posterior, z superior) using Image Orientation and Image Position (Patient) of the first sorted slice. Because every image carries Image Position (Patient) (section 1), the sidecar's `coordinateSystem` reads "DICOM patient LPS millimeters".

**STL files.**

- They are binary (little-endian Float32), streamed to disk in batches of 16,384 facets with the coordinate transform applied as they are written. Facet normals are computed from the transformed corners.
- The 80-byte header reads `Not reviewed - DentalSurfaceKit -` followed by the structure's identifier, two identifiers joined by `+`, or `combined` for three or more.
- Each STL is written to a hidden `.<name>.<UUID>.partial` file in the output folder and renamed into place only when complete, so an interrupted write never leaves a truncated file under the final name. A failed or cancelled write removes the temporary file, and existing files are never overwritten (on FAT and exFAT volumes, which cannot rename exclusively, the final name is first reserved with an empty file).

**JSON sidecars.**

- The sidecar lists each structure with its DentalSegmentator class numbers (`modelClasses`, section 2).
- The command-line tool writes each sidecar before its STL and removes the sidecar again if the STL cannot be written, so an STL never exists without its record.

**Overwriting.** With `--overwrite` the command-line tool sets an earlier pair aside under hidden `.<name>.<UUID>.earlier` names while the new pair is written, and puts it back if that write fails or is stopped. A run killed outright can leave these hidden files, which the next run reports.

## 9. Memory

Surface builds are sized from the memory budget Dental CBCT Studio uses with no other surfaces kept: half the live free memory after a reserve of max(512 MB, RAM/32) (on macOS, free memory is free pages plus half the inactive pages; on iPhone and iPad, the app's own allowance), cut to a quarter under a system memory warning or to zero under critical pressure, and never more than RAM/8 or 16 GiB. A build that fails for lack of memory says whether that cap or the free memory was the limit. For Smooth surfaces the budget decides whether a build fits and whether simplification runs in parallel; it never changes the surface, and a build that does not fit fails with an error instead of producing a lower-quality surface. For Exact voxels surfaces it can coarsen the sampling (section 7), which the sidecar records.

## 10. Limitations

- **Not validated.** DentalSurfaceKit has not been validated for diagnostic use or treatment planning and is not a medical device. Agreement between the converted and original networks, closed geometry and plausible-looking surfaces do not measure anatomical accuracy. Check every surface against the source images.
- **What the model can and cannot label.** The upper-jaw class includes the rest of the upper skull in the field of view. Teeth are two aggregate masks without tooth numbers. The canal class is the bony canal, not the nerve, and its left/right split is derived from the mandible, not predicted. Thin bone the model does not label stays missing, and errors in the labels pass into the surfaces.
- **Scans unlike the training data.** Small fields of view, metal artefacts, motion, unusual anatomy, children and scanners unlike those in DentalSegmentator's training data can all reduce label quality. A field that cuts through a jaw yields a surface that ends at the field's edge.
- **Surface processing changes geometry.** Smoothing, CT-edge refinement and simplification move the surface by fractions of a millimetre by design; marrow filling and fragment removal change the solid. The sidecar records what was done.

## Building and checking

- The package needs Swift 6 tools with the Swift 6 language mode (complete strict concurrency) and Apple frameworks only: Foundation, Core ML, Accelerate, CryptoKit, simd and zlib.
- **Async functions and SIMD values.** Xcode 27.1's optimizer was found to miscompile async functions that hold SIMD values across an `await`: the task's context could be 16 bytes smaller than its code writes. Dental CBCT Studio therefore never holds mesh values (which carry SIMD bounds) across an `await`. DentalSurfaceKit follows the same rule: only loading the model, segmentation and releasing memory are asynchronous, surface building and writing are synchronous, and the public `DentalSurface` holds its mesh by reference, so code that keeps a surface across an `await` never holds SIMD values in an async frame. A release build of the command-line tool can be checked by hand with a disassembly scan for async functions that reach past their reserved context (`Tools/AsyncFrameCheck/check_async_frames.py`, from Dental CBCT Studio; arm64 code only, and it exits with status 2 when it cannot check its input); the scan of this version's tool found none. The folder also holds the scan's own tests and a small program that shows whether the local compiler has the defect (`test_check_async_frames.py --compiler`); later compilers may not, and the rule stays as a precaution.
- `swift test` runs the copied Dental CBCT Studio tests on synthetic data, with their expected values unchanged, plus tests for this package's own API, DICOM input handling, error messages, cancellation, STL writer and sidecar. Opt-in tests check a converted model's interface and provenance (`DENTALSURFACEKIT_MODEL`), compare it with the reference conversion's checksums (`DENTALSURFACEKIT_CHECK_REFERENCE_CHECKSUMS=1` as well; a model you convert yourself does not match them) and run the whole pipeline on a scan of your own (`DENTALSURFACEKIT_STUDY` as well).
- `Tools/ModelConversion/verify_dentalsegmentator_structures.py` compares a converted model with the original PyTorch network on three patches of a scan: lower left, lower right and upper front, centred at fractions (0.25, 0.65, 0.28), (0.25, 0.65, 0.72) and (0.65, 0.68, 0.5) of the canonical grid. It gates overall label agreement at 99.5% and per-class Dice at 0.99 for classes with at least 1,000 reference voxels, reports every patch, and fails if any gate fails. These are conversion-parity gates, not accuracy thresholds. Because the converted model computes in half precision, labels can differ from the original network's near class boundaries, and a class that appears only at the edge of a patch can fall just below the Dice gate on some scans even when the overall agreement and the logit error are small.
