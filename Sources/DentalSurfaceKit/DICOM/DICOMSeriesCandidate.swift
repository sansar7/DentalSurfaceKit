// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// One series found in a folder, described so a caller can choose between
/// several. It holds no patient name or ID. `DICOMSeriesSummary` is its
/// public form.
struct DICOMSeriesCandidate: Identifiable, Hashable, Sendable {
    /// The loader's grouping key: study and series UID plus matrix and pixel
    /// encoding. Without a Series UID the key names the object's file or its
    /// folder by absolute path instead (`DICOMFileMetadata.seriesGroupingKey`),
    /// so it stays internal and is never output.
    let id: String
    let seriesInstanceUID: String
    let seriesDescription: String
    let modality: String
    /// Frames across every object of the series; a multi-frame file counts
    /// each frame.
    let frameCount: Int
    let columns: Int
    let rows: Int
    /// Median gap between slice positions, or the declared spacing or
    /// thickness for a single frame; nil when neither is known.
    let sliceSpacing: Double?
    /// Image Type says DERIVED or LOCALIZER: a reformat, scout or capture.
    let isDerivedOrLocalizer: Bool
    /// The series the loader would open on its own.
    let isPreferred: Bool
    /// Common source folder relative to the folder that was opened. Nil for
    /// files directly inside that folder, or when a file is loaded directly.
    /// Folder names can be sensitive: the series list shows them, but no
    /// output file of this package includes them.
    var relativeFolder: String? = nil
    /// Filename when one multi-frame object supplies the series; helps tell
    /// equal-sized scans with generic descriptions apart. Shown in the
    /// series list like `relativeFolder`, never written to an output file.
    var sourceFileName: String? = nil
}
