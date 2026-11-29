// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

extension DentalStructure {
    /// The structures that contain any of `labels`, in `allCases` order.
    static func structures(forLabels labels: Set<UInt8>) -> [DentalStructure] {
        allCases.filter { structure in structure.segment.rawLabels.contains(where: labels.contains) }
    }
}

extension DentalSegmentationResult {
    /// Structures whose remote-island cleanup was skipped.
    ///
    /// After inference, small islands far from the rest of a jaw, and canal
    /// fragments away from the main canal track, are removed. That step has
    /// fixed working limits; a structure too large or too fragmented for them
    /// (a wide field of view can do this for the upper jaw and skull alone)
    /// keeps its remote fragments exactly as the model predicted them. Its
    /// surface may then carry stray pieces away from the anatomy. Tiny
    /// islands are still removed from every structure. Usually empty.
    ///
    /// The JSON sidecar does not record this.
    public var structuresWithoutRemoteIslandCleanup: [DentalStructure] {
        DentalStructure.structures(forLabels: segmentation.labelsWithoutRemoteIslandCleanup)
    }
}
