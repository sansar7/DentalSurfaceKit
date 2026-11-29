// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Aggregate, patient-free evidence from deterministic cleanup of one learned
/// label volume. The report is intentionally limited to voxel/component counts;
/// it contains no DICOM metadata or geometry that could identify a study.
struct DentalSegmentationCleanupReport: Equatable, Sendable {
    let removedVoxelCount: Int
    let removedComponentCount: Int
    let removedVoxelsByLabel: [UInt8: Int]
    /// True when a cleanup step stopped at a `WorkspaceLimits` bound and left
    /// the labels it had not finished as predicted. Very heavy fragmentation
    /// can reach a bound, and so can one very large valid structure, such as
    /// an upper skull filling a wide field of view. The labels stay usable;
    /// only that step's cleanup is missing.
    let didReachWorkspaceLimit: Bool
    /// The labels whose remote-island step did not finish because of a
    /// workspace bound: their remote fragments are left as predicted. Tiny
    /// islands are still removed from every label. Empty exactly when
    /// `didReachWorkspaceLimit` is false.
    let labelsWithoutRemoteIslandCleanup: Set<UInt8>

    init(
        removedVoxelCount: Int,
        removedComponentCount: Int,
        removedVoxelsByLabel: [UInt8: Int],
        didReachWorkspaceLimit: Bool,
        labelsWithoutRemoteIslandCleanup: Set<UInt8> = []
    ) {
        self.removedVoxelCount = removedVoxelCount
        self.removedComponentCount = removedComponentCount
        self.removedVoxelsByLabel = removedVoxelsByLabel
        self.didReachWorkspaceLimit = didReachWorkspaceLimit
        self.labelsWithoutRemoteIslandCleanup = labelsWithoutRemoteIslandCleanup
    }

    static let empty = DentalSegmentationCleanupReport(
        removedVoxelCount: 0,
        removedComponentCount: 0,
        removedVoxelsByLabel: [:],
        didReachWorkspaceLimit: false
    )
}

/// Conservative topology cleanup for the hard-label output of the dental
/// network (DentalSegmentator, Dataset112).
///
/// The Core ML package returns logits, but this pass does not filter by
/// probability; it makes only deterministic statements that can be checked
/// from the retained multiclass result:
///
/// - sub-millimetre isolated islands are too small to form a useful structure;
/// - the two IAN labels should each form one locally bridgeable longitudinal
///   track rather than include remote, anatomically unrelated blobs;
/// - a very small jaw island far from every substantial component of the
///   same jaw is not part of that jaw.
///
/// The pass never fills missing anatomy and never relabels a voxel as a
/// different structure, so checking every result against the source images
/// remains essential.
enum DentalSegmentationPostprocessor {
    /// Cleans `labels` in place. DentalSegmentator predicts an upper-skull
    /// class and aggregate teeth, so a valid skull fragment is never rejected
    /// for lacking neighbouring teeth or sinuses or for touching the crop
    /// boundary. This path removes tiny islands, remote IAN fragments and only
    /// very small jaw islands distant from substantial same-jaw anatomy. It
    /// never cuts a connected jaw or substitutes anatomical classes.
    static func cleanJawAndCanalLabels(
        labels: inout [UInt8],
        geometry: DentalSegmentationGeometry,
        workspaceLimits: WorkspaceLimits = .production,
        isCancelled: @escaping @Sendable () -> Bool = { Task.isCancelled }
    ) throws -> DentalSegmentationCleanupReport {
        let presentLabels = try validateLabels(labels, geometry: geometry, isCancelled: isCancelled)
        var report = MutableReport()
        if presentLabels.dropFirst().contains(true) {
            try removeTinyIslands(labels: &labels, geometry: geometry, report: &report,
                                  isCancelled: isCancelled)
        }
        let canalLabels = [DentalAnatomyLabel.leftInferiorAlveolarCanal.rawValue,
                           DentalAnatomyLabel.rightInferiorAlveolarCanal.rawValue]
            .filter { presentLabels[Int($0)] }
        let jawLabels = [DentalAnatomyLabel.lowerJawbone.rawValue, DentalAnatomyLabel.upperJawbone.rawValue]
            .filter { presentLabels[Int($0)] }
        guard workspaceLimits.isUsable else {
            report.didReachWorkspaceLimit = true
            report.labelsWithoutRemoteIslandCleanup.formUnion(canalLabels + jawLabels)
            return report.value
        }
        if !canalLabels.isEmpty {
            // Both canal labels share one component collection, and the
            // second is cleaned only after the first, so a bound reached
            // part-way leaves the current canal label and any after it.
            var canalInProgress: UInt8?
            do {
                let canals = try semanticComponents(labels: labels, geometry: geometry,
                    workspaceLimits: workspaceLimits, isCancelled: isCancelled)
                try cleanInferiorAlveolarCanals(componentsByLabel: canals, labels: &labels,
                    geometry: geometry, report: &report, workspaceLimits: workspaceLimits,
                    labelInProgress: &canalInProgress, isCancelled: isCancelled)
            } catch WorkspaceError.limitExceeded {
                report.didReachWorkspaceLimit = true
                // Nil: the shared collection stopped, so no canal was cleaned.
                let firstUnfinished = canalInProgress ?? canalLabels[0]
                report.labelsWithoutRemoteIslandCleanup.formUnion(
                    canalLabels.filter { $0 >= firstUnfinished }
                )
            }
        }
        for jaw in [DentalAnatomyLabel.lowerJawbone, .upperJawbone] where presentLabels[Int(jaw.rawValue)] {
            do {
                try cleanSmallRemoteJawIslands(
                    label: jaw.rawValue, labels: &labels, geometry: geometry,
                    report: &report, workspaceLimits: workspaceLimits,
                    isCancelled: isCancelled
                )
            } catch WorkspaceError.limitExceeded {
                // Component collection/selection completes before mutation,
                // so a bounded-workspace failure preserves this entire jaw.
                report.didReachWorkspaceLimit = true
                report.labelsWithoutRemoteIslandCleanup.insert(jaw.rawValue)
            }
        }
        try checkCancellation(isCancelled)
        return report.value
    }

    /// The required contract pass also records which later passes can do work.
    /// Poll while validating, before any label mutation or component allocation:
    /// a cancelled 160-million-voxel prediction must not finish a full scan first.
    private static func validateLabels(
        _ labels: [UInt8],
        geometry: DentalSegmentationGeometry,
        isCancelled: @escaping @Sendable () -> Bool
    ) throws -> [Bool] {
        try checkCancellation(isCancelled)
        guard geometry.isValid, labels.count == geometry.voxelCount else {
            throw DentalSegmentationError.invalidLabelVolume
        }
        var present = [Bool](repeating: false, count: DentalAnatomyLabel.retainedLabelCount)
        for (index, label) in labels.enumerated() {
            if index.isMultiple(of: 65_536) { try checkCancellation(isCancelled) }
            // DentalSegmentator's labels: background, both jaws, both canals
            // and the two aggregate teeth labels.
            guard label < DentalAnatomyLabel.retainedLabelCount,
                  label <= DentalAnatomyLabel.rightInferiorAlveolarCanal.rawValue
                    || label == DentalAnatomyLabel.aggregateUpperTeeth.rawValue
                    || label == DentalAnatomyLabel.aggregateLowerTeeth.rawValue else {
                throw DentalSegmentationError.invalidLabelVolume
            }
            present[Int(label)] = true
        }
        try checkCancellation(isCancelled)
        return present
    }

    /// Conservative full-FOV cleanup. Retain the principal component and every
    /// fragment at least 1% of its size, including separated jaw halves, limited
    /// acquisitions and fractured anatomy. A smaller component is discarded
    /// only when its bounding box is more than 15 mm from EVERY substantial
    /// same-jaw component. Bounding-box distance is a lower bound on actual
    /// voxel separation: overlap is deliberately retained even when ambiguous.
    ///
    /// Tiny islands do not become transitive anatomical anchors. Otherwise a
    /// chain of isolated predictions can bridge a distant neck artifact back
    /// to the skull. No tooth, sinus, acquisition-face or opposing-jaw heuristic
    /// is used for this model's combined upper-skull class.
    private static func cleanSmallRemoteJawIslands(
        label: UInt8,
        labels: inout [UInt8],
        geometry: DentalSegmentationGeometry,
        report: inout MutableReport,
        workspaceLimits: WorkspaceLimits,
        isCancelled: @escaping @Sendable () -> Bool
    ) throws {
        let jawComponents = try components(
            for: label,
            labels: labels, geometry: geometry, workspaceLimits: workspaceLimits,
            isCancelled: isCancelled
        )
        guard let largestCount = jawComponents.map(\.count).max(), largestCount > 0 else { return }
        let substantialThreshold = Double(largestCount) * 0.01
        let candidates = jawComponents.filter { Double($0.count) < substantialThreshold }
        guard !candidates.isEmpty else { return }
        let anchors = jawComponents.filter { Double($0.count) >= substantialThreshold }
        let nearby = try nearbyComponentIndices(
            sources: candidates, targets: anchors, maximumGapMillimeters: 15,
            geometry: geometry, workspaceLimits: workspaceLimits,
            isCancelled: isCancelled
        )
        try checkCancellation(isCancelled)
        for index in candidates.indices where !nearby.contains(index) {
            try checkCancellation(isCancelled)
            remove(candidates[index], label: label, labels: &labels, report: &report)
        }
    }

    struct WorkspaceLimits: Sendable {
        let maximumStoredComponentIndices: Int
        let maximumStoredComponentCount: Int
        let maximumSpatialBinReferences: Int
        let maximumClusterPairChecks: Int

        init(
            maximumStoredComponentIndices: Int,
            maximumStoredComponentCount: Int = 100_000,
            maximumSpatialBinReferences: Int,
            maximumClusterPairChecks: Int
        ) {
            self.maximumStoredComponentIndices = maximumStoredComponentIndices
            self.maximumStoredComponentCount = maximumStoredComponentCount
            self.maximumSpatialBinReferences = maximumSpatialBinReferences
            self.maximumClusterPairChecks = maximumClusterPairChecks
        }

        /// Bounds for each cleanup step. The first caps the voxels a step
        /// stores across all components of the labels it examines, so a valid
        /// structure of more than 6 million model voxels (about 350 cm³)
        /// reaches it on its own; the other three are reached by very heavy
        /// fragmentation. A step that reaches a bound stops and sets
        /// `didReachWorkspaceLimit`.
        static let production = WorkspaceLimits(
            maximumStoredComponentIndices: 6_000_000,
            maximumStoredComponentCount: 100_000,
            maximumSpatialBinReferences: 2_000_000,
            maximumClusterPairChecks: 4_000_000
        )

        var isUsable: Bool {
            maximumStoredComponentIndices > 0
                && maximumStoredComponentCount > 0
                && maximumSpatialBinReferences > 0
                && maximumClusterPairChecks > 0
        }
    }

    private enum WorkspaceError: Error {
        case limitExceeded
    }

    private struct GridBounds: Equatable, Sendable {
        var minimumX: Int
        var minimumY: Int
        var minimumZ: Int
        var maximumX: Int
        var maximumY: Int
        var maximumZ: Int

        init(x: Int, y: Int, z: Int) {
            minimumX = x
            minimumY = y
            minimumZ = z
            maximumX = x
            maximumY = y
            maximumZ = z
        }

        mutating func include(x: Int, y: Int, z: Int) {
            minimumX = min(minimumX, x)
            minimumY = min(minimumY, y)
            minimumZ = min(minimumZ, z)
            maximumX = max(maximumX, x)
            maximumY = max(maximumY, y)
            maximumZ = max(maximumZ, z)
        }
    }

    private struct Component: Sendable {
        let indices: [Int]
        let bounds: GridBounds

        var count: Int { indices.count }
    }

    private struct ClusterMetrics: Sendable {
        let clusterIndex: Int
        let componentIndices: [Int]
        let voxelCount: Int
        let anteriorSpanMillimeters: Double
    }

    private struct SpatialCell: Hashable {
        let x: Int
        let y: Int
        let z: Int
    }

    /// Bounding-box distances count empty voxels between two inclusive boxes.
    /// At an exact whole-voxel threshold the second box can therefore begin one
    /// coordinate beyond `threshold / spacing`; the extra coordinate of search
    /// reach prevents an exact-threshold candidate from falling into the next
    /// unqueried bin.
    private struct SpatialGrid {
        let xCellSize: Int
        let yCellSize: Int
        let zCellSize: Int
        let xSearchReach: Int
        let ySearchReach: Int
        let zSearchReach: Int

        init(
            maximumGapMillimeters: Double,
            geometry: DentalSegmentationGeometry
        ) {
            func reach(spacing: Double, count: Int) -> Int {
                let proposed = floor(maximumGapMillimeters / spacing)
                // Searching farther than the entire grid adds no candidates.
                // Bound the floating value before converting tiny spacing.
                guard proposed.isFinite, proposed < Double(count - 1) else { return count }
                return max(Int(proposed) + 1, 1)
            }
            xSearchReach = reach(spacing: geometry.rightSpacing, count: geometry.rightCount)
            ySearchReach = reach(spacing: geometry.anteriorSpacing, count: geometry.anteriorCount)
            zSearchReach = reach(spacing: geometry.superiorSpacing, count: geometry.superiorCount)
            xCellSize = xSearchReach
            yCellSize = ySearchReach
            zCellSize = zSearchReach
        }

        func cells(
            for bounds: GridBounds,
            expanded: Bool,
            geometry: DentalSegmentationGeometry
        ) -> (ClosedRange<Int>, ClosedRange<Int>, ClosedRange<Int>) {
            let xExpansion = expanded ? xSearchReach : 0
            let yExpansion = expanded ? ySearchReach : 0
            let zExpansion = expanded ? zSearchReach : 0
            let minimumX = max(bounds.minimumX - xExpansion, 0) / xCellSize
            let minimumY = max(bounds.minimumY - yExpansion, 0) / yCellSize
            let minimumZ = max(bounds.minimumZ - zExpansion, 0) / zCellSize
            let maximumX = min(bounds.maximumX + xExpansion, geometry.rightCount - 1)
                / xCellSize
            let maximumY = min(bounds.maximumY + yExpansion, geometry.anteriorCount - 1)
                / yCellSize
            let maximumZ = min(bounds.maximumZ + zExpansion, geometry.superiorCount - 1)
                / zCellSize
            return (minimumX...maximumX, minimumY...maximumY, minimumZ...maximumZ)
        }
    }

    private struct DisjointSet {
        private var parents: [Int]
        private var ranks: [UInt8]

        init(count: Int) {
            parents = Array(0..<count)
            ranks = [UInt8](repeating: 0, count: count)
        }

        mutating func find(_ value: Int) -> Int {
            var root = value
            while parents[root] != root { root = parents[root] }
            var cursor = value
            while parents[cursor] != cursor {
                let next = parents[cursor]
                parents[cursor] = root
                cursor = next
            }
            return root
        }

        mutating func join(_ lhs: Int, _ rhs: Int) {
            let leftRoot = find(lhs)
            let rightRoot = find(rhs)
            guard leftRoot != rightRoot else { return }
            if ranks[leftRoot] < ranks[rightRoot] {
                parents[leftRoot] = rightRoot
            } else if ranks[leftRoot] > ranks[rightRoot] {
                parents[rightRoot] = leftRoot
            } else {
                parents[rightRoot] = leftRoot
                ranks[leftRoot] &+= 1
            }
        }
    }

    private struct MutableReport {
        var removedVoxelCount = 0
        var removedComponentCount = 0
        var removedVoxelsByLabel: [UInt8: Int] = [:]
        var didReachWorkspaceLimit = false
        var labelsWithoutRemoteIslandCleanup = Set<UInt8>()

        mutating func recordRemoval(label: UInt8, count: Int) {
            guard count > 0 else { return }
            removedVoxelCount += count
            removedComponentCount += 1
            removedVoxelsByLabel[label, default: 0] += count
        }

        var value: DentalSegmentationCleanupReport {
            DentalSegmentationCleanupReport(
                removedVoxelCount: removedVoxelCount,
                removedComponentCount: removedComponentCount,
                removedVoxelsByLabel: removedVoxelsByLabel,
                didReachWorkspaceLimit: didReachWorkspaceLimit,
                labelsWithoutRemoteIslandCleanup: labelsWithoutRemoteIslandCleanup
            )
        }
    }

    private static let minimumIslandVolumeCubicMillimeters = 1.0
    // Matches the maximum physical bridge distance accepted by Dental CBCT
    // Studio's canal centreline selector (not part of this package).
    private static let maximumCanalFragmentGapMillimeters = 15.0
    private static let minimumCanalTrackSpanMillimeters = 25.0

    /// Removes only physically tiny 6-connected islands. Six-connectivity is
    /// deliberate: corner-touching predictions should not protect one another
    /// from a speckle filter or join separate anatomy into a false component.
    private static func removeTinyIslands(
        labels: inout [UInt8],
        geometry: DentalSegmentationGeometry,
        report: inout MutableReport,
        isCancelled: @escaping @Sendable () -> Bool
    ) throws {
        let voxelVolume = geometry.superiorSpacing
            * geometry.anteriorSpacing
            * geometry.rightSpacing
        let minimumCount = Int(min(
            max(ceil(minimumIslandVolumeCubicMillimeters / voxelVolume), 2),
            64
        ))
        var visited = VoxelMask(
            columns: geometry.rightCount,
            rows: geometry.anteriorCount,
            slices: geometry.superiorCount
        )
        var frontier: [Int] = []
        frontier.reserveCapacity(256)
        var tinyCandidate: [Int] = []
        tinyCandidate.reserveCapacity(minimumCount)

        for seed in labels.indices {
            if seed.isMultiple(of: 65_536) { try checkCancellation(isCancelled) }
            let rawLabel = labels[seed]
            guard rawLabel != DentalAnatomyLabel.background.rawValue,
                  !visited.contains(seed) else { continue }
            frontier.removeAll(keepingCapacity: true)
            tinyCandidate.removeAll(keepingCapacity: true)
            _ = visited.insert(seed)
            frontier.append(seed)
            var componentCount = 0
            while let index = frontier.popLast() {
                if componentCount.isMultiple(of: 65_536) { try checkCancellation(isCancelled) }
                componentCount += 1
                if tinyCandidate.count < minimumCount { tinyCandidate.append(index) }
                appendMatchingNeighbours(
                    of: index,
                    label: rawLabel,
                    labels: labels,
                    geometry: geometry,
                    visited: &visited,
                    queue: &frontier
                )
            }
            if componentCount < minimumCount {
                for index in tinyCandidate {
                    labels[index] = DentalAnatomyLabel.background.rawValue
                }
                report.recordRemoval(label: rawLabel, count: componentCount)
            }
        }
    }

    /// Builds the components of both canal labels in one forward scan,
    /// indexed by label.
    private static func semanticComponents(
        labels: [UInt8],
        geometry: DentalSegmentationGeometry,
        workspaceLimits: WorkspaceLimits,
        isCancelled: @escaping @Sendable () -> Bool
    ) throws -> [[Component]] {
        var result = [[Component]](
            repeating: [],
            count: DentalAnatomyLabel.retainedLabelCount
        )
        var visited = VoxelMask(
            columns: geometry.rightCount,
            rows: geometry.anteriorCount,
            slices: geometry.superiorCount
        )
        var queue: [Int] = []
        queue.reserveCapacity(1_024)
        var storedIndexCount = 0
        var storedComponentCount = 0

        for seed in labels.indices {
            if seed.isMultiple(of: 65_536) { try checkCancellation(isCancelled) }
            let label = labels[seed]
            let isCanal = label == DentalAnatomyLabel.leftInferiorAlveolarCanal.rawValue
                || label == DentalAnatomyLabel.rightInferiorAlveolarCanal.rawValue
            guard isCanal, !visited.contains(seed) else { continue }
            guard storedComponentCount < workspaceLimits.maximumStoredComponentCount else {
                throw WorkspaceError.limitExceeded
            }

            queue.removeAll(keepingCapacity: true)
            _ = visited.insert(seed)
            queue.append(seed)
            var cursor = 0
            let first = coordinates(for: seed, geometry: geometry)
            var bounds = GridBounds(x: first.x, y: first.y, z: first.z)
            while cursor < queue.count {
                if cursor.isMultiple(of: 65_536) { try checkCancellation(isCancelled) }
                let index = queue[cursor]
                cursor += 1
                if queue.count > workspaceLimits.maximumStoredComponentIndices - storedIndexCount {
                    throw WorkspaceError.limitExceeded
                }
                let point = coordinates(for: index, geometry: geometry)
                bounds.include(x: point.x, y: point.y, z: point.z)
                appendMatchingNeighbours(
                    of: index,
                    label: label,
                    labels: labels,
                    geometry: geometry,
                    visited: &visited,
                    queue: &queue
                )
            }
            let addition = storedIndexCount.addingReportingOverflow(queue.count)
            guard !addition.overflow,
                  addition.partialValue <= workspaceLimits.maximumStoredComponentIndices else {
                throw WorkspaceError.limitExceeded
            }
            storedIndexCount = addition.partialValue
            storedComponentCount += 1
            result[Int(label)].append(Component(
                indices: storedComponentIndices(queue),
                bounds: bounds
            ))
        }
        return result
    }

    /// Keeps the best locally bridgeable longitudinal cluster for each side.
    /// A true IAN can be predicted in pieces where the canal is faint or
    /// narrow, so components within the same physically bounded chain are
    /// retained without filling the gap. If two independent tracks have
    /// comparable evidence, cleanup deliberately leaves both rather than
    /// guessing which is the canal.
    private static func cleanInferiorAlveolarCanals(
        componentsByLabel: [[Component]],
        labels: inout [UInt8],
        geometry: DentalSegmentationGeometry,
        report: inout MutableReport,
        workspaceLimits: WorkspaceLimits,
        labelInProgress: inout UInt8?,
        isCancelled: @escaping @Sendable () -> Bool
    ) throws {
        for label in [
            DentalAnatomyLabel.leftInferiorAlveolarCanal.rawValue,
            DentalAnatomyLabel.rightInferiorAlveolarCanal.rawValue
        ] {
            try checkCancellation(isCancelled)
            labelInProgress = label
            let components = componentsByLabel[Int(label)]
            guard components.count > 1 else { continue }
            let clusters = try componentClusters(
                components,
                maximumGapMillimeters: maximumCanalFragmentGapMillimeters,
                geometry: geometry,
                workspaceLimits: workspaceLimits,
                isCancelled: isCancelled
            )
            let metrics = try clusterMetrics(
                clusters,
                components: components,
                geometry: geometry,
                isCancelled: isCancelled
            )
            let eligible = metrics.filter {
                $0.anteriorSpanMillimeters >= minimumCanalTrackSpanMillimeters
                    && $0.voxelCount >= 80
            }
            guard let best = eligible.max(by: { lhs, rhs in
                if lhs.anteriorSpanMillimeters != rhs.anteriorSpanMillimeters {
                    return lhs.anteriorSpanMillimeters < rhs.anteriorSpanMillimeters
                }
                return lhs.voxelCount < rhs.voxelCount
            }) else { continue }
            let isAmbiguous = eligible.contains { candidate in
                guard candidate.clusterIndex != best.clusterIndex else { return false }
                return candidate.anteriorSpanMillimeters
                        >= best.anteriorSpanMillimeters - 8
                    && Double(candidate.voxelCount) >= Double(best.voxelCount) * 0.75
            }
            guard !isAmbiguous else { continue }

            let retained = Set(best.componentIndices)
            for index in components.indices where !retained.contains(index) {
                remove(
                    components[index],
                    label: label,
                    labels: &labels,
                    report: &report
                )
            }
        }
    }

    private static func componentClusters(
        _ components: [Component],
        maximumGapMillimeters: Double,
        geometry: DentalSegmentationGeometry,
        workspaceLimits: WorkspaceLimits,
        isCancelled: @escaping @Sendable () -> Bool
    ) throws -> [[Int]] {
        guard components.count > 1 else {
            return components.isEmpty ? [] : [[0]]
        }
        // Index bounding boxes into physical-gap-sized cells. Each component
        // then compares only with boxes in its expanded neighbourhood instead
        // of repeatedly filtering every unassigned component (quadratic work).
        let grid = SpatialGrid(
            maximumGapMillimeters: maximumGapMillimeters,
            geometry: geometry
        )
        let bins = try spatialBins(
            for: components,
            grid: grid,
            geometry: geometry,
            workspaceLimits: workspaceLimits,
            isCancelled: isCancelled
        )

        var sets = DisjointSet(count: components.count)
        var pairChecks = 0
        var candidateVisits = 0
        var seenForComponent = [Int](repeating: -1, count: components.count)
        var candidates: [Int] = []
        candidates.reserveCapacity(min(components.count, 256))
        for componentIndex in components.indices {
            if componentIndex.isMultiple(of: 256) { try checkCancellation(isCancelled) }
            let ranges = grid.cells(
                for: components[componentIndex].bounds,
                expanded: true,
                geometry: geometry
            )
            candidates.removeAll(keepingCapacity: true)
            for z in ranges.2 {
                for y in ranges.1 {
                    for x in ranges.0 {
                        guard let occupants = bins[SpatialCell(x: x, y: y, z: z)] else { continue }
                        for candidate in occupants where candidate > componentIndex {
                            if candidateVisits.isMultiple(of: 4_096) {
                                try checkCancellation(isCancelled)
                            }
                            candidateVisits += 1
                            guard seenForComponent[candidate] != componentIndex else { continue }
                            guard candidates.count
                                    < workspaceLimits.maximumClusterPairChecks - pairChecks else {
                                throw WorkspaceError.limitExceeded
                            }
                            seenForComponent[candidate] = componentIndex
                            candidates.append(candidate)
                        }
                    }
                }
            }
            for candidate in candidates {
                if pairChecks.isMultiple(of: 4_096) { try checkCancellation(isCancelled) }
                guard pairChecks < workspaceLimits.maximumClusterPairChecks else {
                    throw WorkspaceError.limitExceeded
                }
                pairChecks += 1
                if distance(
                    between: components[componentIndex].bounds,
                    and: components[candidate].bounds,
                    geometry: geometry
                ) <= maximumGapMillimeters {
                    sets.join(componentIndex, candidate)
                }
            }
        }

        var clustersByRoot: [Int: [Int]] = [:]
        for index in components.indices {
            let root = sets.find(index)
            clustersByRoot[root, default: []].append(index)
        }
        return clustersByRoot.values.sorted {
            ($0.first ?? Int.max) < ($1.first ?? Int.max)
        }
    }

    /// Returns source components with at least one target within the exact
    /// physical threshold. Both spatial-index construction and unique pair
    /// comparisons share the same hard budgets as component clustering.
    private static func nearbyComponentIndices(
        sources: [Component],
        targets: [Component],
        maximumGapMillimeters: Double,
        geometry: DentalSegmentationGeometry,
        workspaceLimits: WorkspaceLimits,
        isCancelled: @escaping @Sendable () -> Bool
    ) throws -> Set<Int> {
        guard !sources.isEmpty, !targets.isEmpty else { return [] }
        let grid = SpatialGrid(
            maximumGapMillimeters: maximumGapMillimeters,
            geometry: geometry
        )
        let bins = try spatialBins(
            for: targets,
            grid: grid,
            geometry: geometry,
            workspaceLimits: workspaceLimits,
            isCancelled: isCancelled
        )
        var result = Set<Int>()
        var seenForSource = [Int](repeating: -1, count: targets.count)
        var pairChecks = 0
        var candidateVisits = 0

        for sourceIndex in sources.indices {
            if sourceIndex.isMultiple(of: 256) { try checkCancellation(isCancelled) }
            let ranges = grid.cells(
                for: sources[sourceIndex].bounds,
                expanded: true,
                geometry: geometry
            )
            searchCells: for z in ranges.2 {
                for y in ranges.1 {
                    for x in ranges.0 {
                        guard let occupants = bins[SpatialCell(x: x, y: y, z: z)] else {
                            continue
                        }
                        for targetIndex in occupants {
                            if candidateVisits.isMultiple(of: 4_096) {
                                try checkCancellation(isCancelled)
                            }
                            candidateVisits += 1
                            guard seenForSource[targetIndex] != sourceIndex else { continue }
                            seenForSource[targetIndex] = sourceIndex
                            guard pairChecks < workspaceLimits.maximumClusterPairChecks else {
                                throw WorkspaceError.limitExceeded
                            }
                            pairChecks += 1
                            if distance(
                                between: sources[sourceIndex].bounds,
                                and: targets[targetIndex].bounds,
                                geometry: geometry
                            ) <= maximumGapMillimeters {
                                result.insert(sourceIndex)
                                break searchCells
                            }
                        }
                    }
                }
            }
        }
        return result
    }

    private static func spatialBins(
        for components: [Component],
        grid: SpatialGrid,
        geometry: DentalSegmentationGeometry,
        workspaceLimits: WorkspaceLimits,
        isCancelled: @escaping @Sendable () -> Bool
    ) throws -> [SpatialCell: [Int]] {
        var bins: [SpatialCell: [Int]] = [:]
        var referenceCount = 0
        for (componentIndex, component) in components.enumerated() {
            if componentIndex.isMultiple(of: 1_024) { try checkCancellation(isCancelled) }
            let ranges = grid.cells(for: component.bounds, expanded: false, geometry: geometry)
            for z in ranges.2 {
                for y in ranges.1 {
                    for x in ranges.0 {
                        if referenceCount.isMultiple(of: 4_096) {
                            try checkCancellation(isCancelled)
                        }
                        guard referenceCount < workspaceLimits.maximumSpatialBinReferences else {
                            throw WorkspaceError.limitExceeded
                        }
                        bins[SpatialCell(x: x, y: y, z: z), default: []].append(componentIndex)
                        referenceCount += 1
                    }
                }
            }
        }
        return bins
    }

    /// Computes all selection metrics in one linear pass over the disjoint
    /// clusters. Selection and ambiguity checks can then compare scalar values
    /// without repeatedly rescanning large fragmented clusters.
    private static func clusterMetrics(
        _ clusters: [[Int]],
        components: [Component],
        geometry: DentalSegmentationGeometry,
        isCancelled: @escaping @Sendable () -> Bool
    ) throws -> [ClusterMetrics] {
        var result: [ClusterMetrics] = []
        result.reserveCapacity(clusters.count)
        var visitedComponents = 0
        for (clusterIndex, componentIndices) in clusters.enumerated() {
            if clusterIndex.isMultiple(of: 1_024) { try checkCancellation(isCancelled) }
            guard let first = componentIndices.first else { continue }
            var voxelCount = 0
            var minimumAnterior = components[first].bounds.minimumY
            var maximumAnterior = components[first].bounds.maximumY
            for componentIndex in componentIndices {
                if visitedComponents.isMultiple(of: 4_096) {
                    try checkCancellation(isCancelled)
                }
                visitedComponents += 1
                let component = components[componentIndex]
                voxelCount += component.count
                minimumAnterior = min(minimumAnterior, component.bounds.minimumY)
                maximumAnterior = max(maximumAnterior, component.bounds.maximumY)
            }
            result.append(ClusterMetrics(
                clusterIndex: clusterIndex,
                componentIndices: componentIndices,
                voxelCount: voxelCount,
                anteriorSpanMillimeters: Double(maximumAnterior - minimumAnterior + 1)
                    * geometry.anteriorSpacing
            ))
        }
        return result
    }

    private static func remove(
        _ component: Component,
        label: UInt8,
        labels: inout [UInt8],
        report: inout MutableReport
    ) {
        for voxel in component.indices {
            labels[voxel] = DentalAnatomyLabel.background.rawValue
        }
        report.recordRemoval(label: label, count: component.count)
    }

    /// The 6-connected components of one label.
    private static func components(
        for label: UInt8,
        labels: [UInt8],
        geometry: DentalSegmentationGeometry,
        workspaceLimits: WorkspaceLimits,
        isCancelled: @escaping @Sendable () -> Bool
    ) throws -> [Component] {
        var visited = VoxelMask(
            columns: geometry.rightCount,
            rows: geometry.anteriorCount,
            slices: geometry.superiorCount
        )
        var result: [Component] = []
        var queue: [Int] = []
        queue.reserveCapacity(1_024)
        var storedIndexCount = 0
        var storedComponentCount = 0

        for seed in labels.indices where labels[seed] == label {
            if seed.isMultiple(of: 65_536) { try checkCancellation(isCancelled) }
            guard !visited.contains(seed) else { continue }
            guard storedComponentCount < workspaceLimits.maximumStoredComponentCount else {
                throw WorkspaceError.limitExceeded
            }
            queue.removeAll(keepingCapacity: true)
            _ = visited.insert(seed)
            queue.append(seed)
            var cursor = 0
            let seedCoordinates = coordinates(for: seed, geometry: geometry)
            var bounds = GridBounds(
                x: seedCoordinates.x,
                y: seedCoordinates.y,
                z: seedCoordinates.z
            )

            while cursor < queue.count {
                if cursor.isMultiple(of: 65_536) { try checkCancellation(isCancelled) }
                let index = queue[cursor]
                cursor += 1
                if queue.count > workspaceLimits.maximumStoredComponentIndices - storedIndexCount {
                    throw WorkspaceError.limitExceeded
                }
                let point = coordinates(for: index, geometry: geometry)
                bounds.include(x: point.x, y: point.y, z: point.z)
                appendMatchingNeighbours(
                    of: index, label: label, labels: labels,
                    geometry: geometry, visited: &visited, queue: &queue
                )
            }

            let addition = storedIndexCount.addingReportingOverflow(queue.count)
            guard !addition.overflow,
                  addition.partialValue <= workspaceLimits.maximumStoredComponentIndices else {
                throw WorkspaceError.limitExceeded
            }
            storedIndexCount = addition.partialValue
            storedComponentCount += 1

            result.append(Component(
                indices: storedComponentIndices(queue),
                bounds: bounds
            ))
        }
        return result
    }

    /// Copies a finished flood-fill queue into storage sized to its own count.
    /// Storing the queue itself would share its buffer, and the next
    /// `removeAll(keepingCapacity: true)` would then allocate a fresh buffer as
    /// large as the biggest component so far for every later component, even a
    /// few-voxel fragment. With a separate copy the queue stays uniquely owned
    /// and its capacity is reused in place.
    static func storedComponentIndices(_ queue: [Int]) -> [Int] {
        var stored: [Int] = []
        stored.reserveCapacity(queue.count)
        stored.append(contentsOf: queue)
        return stored
    }

    private static func distance(
        between lhs: GridBounds,
        and rhs: GridBounds,
        geometry: DentalSegmentationGeometry
    ) -> Double {
        func gap(_ lhsMinimum: Int, _ lhsMaximum: Int, _ rhsMinimum: Int, _ rhsMaximum: Int) -> Int {
            if lhsMaximum < rhsMinimum { return rhsMinimum - lhsMaximum - 1 }
            if rhsMaximum < lhsMinimum { return lhsMinimum - rhsMaximum - 1 }
            return 0
        }
        let x = Double(gap(lhs.minimumX, lhs.maximumX, rhs.minimumX, rhs.maximumX))
            * geometry.rightSpacing
        let y = Double(gap(lhs.minimumY, lhs.maximumY, rhs.minimumY, rhs.maximumY))
            * geometry.anteriorSpacing
        let z = Double(gap(lhs.minimumZ, lhs.maximumZ, rhs.minimumZ, rhs.maximumZ))
            * geometry.superiorSpacing
        return sqrt(x * x + y * y + z * z)
    }

    @inline(__always)
    private static func coordinates(
        for index: Int,
        geometry: DentalSegmentationGeometry
    ) -> (x: Int, y: Int, z: Int) {
        let x = index % geometry.rightCount
        let plane = index / geometry.rightCount
        return (x, plane % geometry.anteriorCount, plane / geometry.anteriorCount)
    }

    @inline(__always)
    private static func appendMatchingNeighbours(
        of index: Int,
        label: UInt8,
        labels: [UInt8],
        geometry: DentalSegmentationGeometry,
        visited: inout VoxelMask,
        queue: inout [Int]
    ) {
        forEachNeighbour(of: index, geometry: geometry) { neighbour in
            if labels[neighbour] == label, visited.insert(neighbour) {
                queue.append(neighbour)
            }
        }
    }

    @inline(__always)
    private static func forEachNeighbour(
        of index: Int,
        geometry: DentalSegmentationGeometry,
        _ body: (Int) -> Void
    ) {
        let columns = geometry.rightCount
        let rows = geometry.anteriorCount
        let plane = columns * rows
        let x = index % columns
        let rowAndSlice = index / columns
        let y = rowAndSlice % rows
        let z = rowAndSlice / rows
        if x > 0 { body(index - 1) }
        if x + 1 < columns { body(index + 1) }
        if y > 0 { body(index - columns) }
        if y + 1 < rows { body(index + columns) }
        if z > 0 { body(index - plane) }
        if z + 1 < geometry.superiorCount { body(index + plane) }
    }

    @inline(__always)
    private static func checkCancellation(
        _ isCancelled: @escaping @Sendable () -> Bool
    ) throws {
        if Task.isCancelled || isCancelled() { throw CancellationError() }
    }
}
