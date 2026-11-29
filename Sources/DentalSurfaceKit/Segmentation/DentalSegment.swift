// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// One of the five structures this package can turn into a surface. Raw model
/// labels outside this list remain internal to inference.
///
/// Copied from Dental CBCT Studio's `DentalSegmentGeometry.swift`. The app's
/// operator-painted custom regions, mask editing, review records and mask
/// store are left out: here every mask comes straight from the model.
struct DentalSegment: Hashable, Identifiable, Sendable {
    enum Category: String, Hashable, Sendable {
        case maxilla
        case mandible
        case upperTeeth
        case lowerTeeth
        case inferiorAlveolarNerves
    }

    let id: String
    let title: String
    let category: Category
    let rawLabels: [UInt8]

    private init(id: String, title: String, category: Category, rawLabels: [UInt8]) {
        self.id = id
        self.title = title
        self.category = category
        self.rawLabels = rawLabels
    }

    /// Identity is the id alone.
    static func == (lhs: DentalSegment, rhs: DentalSegment) -> Bool { lhs.id == rhs.id }

    func hash(into hasher: inout Hasher) { hasher.combine(id) }

    static let maxilla = DentalSegment(
        id: "maxilla",
        title: "Upper jaw + skull",
        category: .maxilla,
        rawLabels: [DentalAnatomyLabel.upperJawbone.rawValue]
    )
    static let mandible = DentalSegment(
        id: "mandible",
        title: "Lower jaw",
        category: .mandible,
        rawLabels: [DentalAnatomyLabel.lowerJawbone.rawValue]
    )
    /// The checkpoint predicts one aggregate mask per jaw, not individually
    /// identified teeth. Keep these masks separate from jawbone ownership.
    static let upperTeeth = DentalSegment(
        id: "upper-teeth",
        title: "Upper teeth",
        category: .upperTeeth,
        rawLabels: [DentalAnatomyLabel.aggregateUpperTeeth.rawValue]
    )
    static let lowerTeeth = DentalSegment(
        id: "lower-teeth",
        title: "Lower teeth",
        category: .lowerTeeth,
        rawLabels: [DentalAnatomyLabel.aggregateLowerTeeth.rawValue]
    )
    /// These labels describe the bony inferior alveolar canals. IAN is the
    /// familiar shorthand; the mask does not directly identify neural tissue.
    static let inferiorAlveolarNerves = DentalSegment(
        id: "inferior-alveolar-canals",
        title: "IAN",
        category: .inferiorAlveolarNerves,
        rawLabels: [
            DentalAnatomyLabel.leftInferiorAlveolarCanal.rawValue,
            DentalAnatomyLabel.rightInferiorAlveolarCanal.rawValue
        ]
    )

    static let primarySegments: [DentalSegment] = [
        .maxilla, .mandible, .upperTeeth, .lowerTeeth, .inferiorAlveolarNerves
    ]

    func isPresent(in segmentation: DentalSegmentation) -> Bool {
        rawLabels.contains { rawLabel in
            guard let label = DentalAnatomyLabel(rawValue: rawLabel) else { return false }
            return segmentation.voxelCount(for: label) > 0
        }
    }
}

enum DentalSegmentationSourceError: Error, LocalizedError, Equatable {
    case invalidSourceVolume
    case invalidSegment

    var errorDescription: String? {
        switch self {
        case .invalidSourceVolume:
            "The source CBCT geometry is not valid for segmentation."
        case .invalidSegment:
            "The requested segment does not contain a retained model label."
        }
    }
}

/// Inclusive source-volume bounds occupied by the dental model field.
struct DentalSourceVoxelBounds: Hashable, Sendable {
    let minimumX: Int
    let minimumY: Int
    let minimumZ: Int
    let maximumX: Int
    let maximumY: Int
    let maximumZ: Int
}

/// Affine nearest-neighbour map from native source voxels to the canonical
/// superior/anterior/right label grid.
///
/// The coefficients are calculated once. Hot mask loops then use additions
/// along x/y/z rather than allocating points or repeating orientation dot
/// products for every source voxel.
struct DentalSourceLabelMapping: Sendable {
    let bounds: DentalSourceVoxelBounds

    private let sourceColumns: Int
    private let sourceRows: Int
    private let sourceSlices: Int
    private let geometry: DentalSegmentationGeometry
    private let superiorBase: Double
    private let anteriorBase: Double
    private let rightBase: Double
    private let superiorStepX: Double
    private let superiorStepY: Double
    private let superiorStepZ: Double
    private let anteriorStepX: Double
    private let anteriorStepY: Double
    private let anteriorStepZ: Double
    private let rightStepX: Double
    private let rightStepY: Double
    private let rightStepZ: Double

    init(segmentationGeometry geometry: DentalSegmentationGeometry, volume: DICOMVolume) throws {
        let spacing = volume.info.spacing
        let firstDimensionProduct = volume.columns.multipliedReportingOverflow(by: volume.rows)
        let dimensionProduct = firstDimensionProduct.partialValue.multipliedReportingOverflow(
            by: volume.slices
        )
        guard geometry.isValid,
              volume.columns > 0, volume.rows > 0, volume.slices > 0,
              !firstDimensionProduct.overflow, !dimensionProduct.overflow,
              volume.voxelCount == dimensionProduct.partialValue,
              spacing.column.isFinite, spacing.column > 0,
              spacing.row.isFinite, spacing.row > 0,
              spacing.slice.isFinite, spacing.slice > 0 else {
            throw DentalSegmentationSourceError.invalidSourceVolume
        }

        sourceColumns = volume.columns
        sourceRows = volume.rows
        sourceSlices = volume.slices
        self.geometry = geometry

        superiorBase = -geometry.superiorOrigin / geometry.superiorSpacing
        anteriorBase = -geometry.anteriorOrigin / geometry.anteriorSpacing
        rightBase = -geometry.rightOrigin / geometry.rightSpacing

        superiorStepX = geometry.volumeXDirection.z * spacing.column / geometry.superiorSpacing
        superiorStepY = geometry.volumeYDirection.z * spacing.row / geometry.superiorSpacing
        superiorStepZ = geometry.volumeZDirection.z * spacing.slice / geometry.superiorSpacing
        anteriorStepX = -geometry.volumeXDirection.y * spacing.column / geometry.anteriorSpacing
        anteriorStepY = -geometry.volumeYDirection.y * spacing.row / geometry.anteriorSpacing
        anteriorStepZ = -geometry.volumeZDirection.y * spacing.slice / geometry.anteriorSpacing
        rightStepX = -geometry.volumeXDirection.x * spacing.column / geometry.rightSpacing
        rightStepY = -geometry.volumeYDirection.x * spacing.row / geometry.rightSpacing
        rightStepZ = -geometry.volumeZDirection.x * spacing.slice / geometry.rightSpacing

        let superiorEdges = (
            geometry.superiorOrigin - geometry.superiorSpacing * 0.5,
            geometry.superiorOrigin
                + (Double(geometry.superiorCount) - 0.5) * geometry.superiorSpacing
        )
        let anteriorEdges = (
            geometry.anteriorOrigin - geometry.anteriorSpacing * 0.5,
            geometry.anteriorOrigin
                + (Double(geometry.anteriorCount) - 0.5) * geometry.anteriorSpacing
        )
        let rightEdges = (
            geometry.rightOrigin - geometry.rightSpacing * 0.5,
            geometry.rightOrigin
                + (Double(geometry.rightCount) - 0.5) * geometry.rightSpacing
        )

        var minimumX = Double.greatestFiniteMagnitude
        var minimumY = Double.greatestFiniteMagnitude
        var minimumZ = Double.greatestFiniteMagnitude
        var maximumX = -Double.greatestFiniteMagnitude
        var maximumY = -Double.greatestFiniteMagnitude
        var maximumZ = -Double.greatestFiniteMagnitude

        for superior in [superiorEdges.0, superiorEdges.1] {
            for anterior in [anteriorEdges.0, anteriorEdges.1] {
                for right in [rightEdges.0, rightEdges.1] {
                    let volumePoint = geometry.volumePoint(patient: Vector3(
                        x: -right,
                        y: -anterior,
                        z: superior
                    ))
                    let source = volume.voxelPosition(millimeters: volumePoint)
                    guard source.x.isFinite, source.y.isFinite, source.z.isFinite else {
                        throw DentalSegmentationSourceError.invalidSourceVolume
                    }
                    minimumX = min(minimumX, source.x)
                    minimumY = min(minimumY, source.y)
                    minimumZ = min(minimumZ, source.z)
                    maximumX = max(maximumX, source.x)
                    maximumY = max(maximumY, source.y)
                    maximumZ = max(maximumZ, source.z)
                }
            }
        }

        // One extra native voxel absorbs floating-point noise at an oblique
        // boundary. The label-index check inside the loop remains authoritative.
        func lowerBound(_ value: Double, maximum: Int) -> Int {
            if value <= 0 { return 0 }
            if value >= Double(maximum) { return maximum }
            return min(max(Int(floor(value)) - 1, 0), maximum)
        }
        func upperBound(_ value: Double, maximum: Int) -> Int {
            if value <= 0 { return 0 }
            if value >= Double(maximum) { return maximum }
            return min(max(Int(ceil(value)) + 1, 0), maximum)
        }
        bounds = DentalSourceVoxelBounds(
            minimumX: lowerBound(minimumX, maximum: volume.columns - 1),
            minimumY: lowerBound(minimumY, maximum: volume.rows - 1),
            minimumZ: lowerBound(minimumZ, maximum: volume.slices - 1),
            maximumX: upperBound(maximumX, maximum: volume.columns - 1),
            maximumY: upperBound(maximumY, maximum: volume.rows - 1),
            maximumZ: upperBound(maximumZ, maximum: volume.slices - 1)
        )
    }

    @inline(__always)
    func sourceLinearIndex(x: Int, y: Int, z: Int) -> Int {
        (z * sourceRows + y) * sourceColumns + x
    }

    @inline(__always)
    func modelLinearIndex(x: Int, y: Int, z: Int) -> Int? {
        guard x >= 0, x < sourceColumns,
              y >= 0, y < sourceRows,
              z >= 0, z < sourceSlices else { return nil }
        return modelLinearIndex(
            superior: superiorBase
                + Double(x) * superiorStepX
                + Double(y) * superiorStepY
                + Double(z) * superiorStepZ,
            anterior: anteriorBase
                + Double(x) * anteriorStepX
                + Double(y) * anteriorStepY
                + Double(z) * anteriorStepZ,
            right: rightBase
                + Double(x) * rightStepX
                + Double(y) * rightStepY
                + Double(z) * rightStepZ
        )
    }

    @inline(__always)
    private func modelLinearIndex(
        superior: Double,
        anterior: Double,
        right: Double
    ) -> Int? {
        let roundedSuperior = superior.rounded()
        let roundedAnterior = anterior.rounded()
        let roundedRight = right.rounded()
        guard roundedSuperior >= 0, roundedSuperior < Double(geometry.superiorCount),
              roundedAnterior >= 0, roundedAnterior < Double(geometry.anteriorCount),
              roundedRight >= 0, roundedRight < Double(geometry.rightCount) else { return nil }
        return geometry.linearIndex(
            superior: Int(roundedSuperior),
            anterior: Int(roundedAnterior),
            right: Int(roundedRight)
        )
    }

    func label(x: Int, y: Int, z: Int, segmentation: DentalSegmentation) -> UInt8 {
        guard let index = modelLinearIndex(x: x, y: y, z: z) else {
            return DentalAnatomyLabel.background.rawValue
        }
        return segmentation.labels[index]
    }

    /// Resamples every requested segment in one source-field walk. A raw-label
    /// routing table maps both IAN sides into one combined mask without
    /// materializing a byte-per-voxel source label volume.
    func makeMasks(
        for requestedSegments: [DentalSegment],
        segmentation: DentalSegmentation,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> [DentalSegment: VoxelMask] {
        var segments: [DentalSegment] = []
        var seen = Set<DentalSegment>()
        for segment in requestedSegments where seen.insert(segment).inserted {
            guard !segment.rawLabels.isEmpty,
                  segment.rawLabels.allSatisfy({ Int($0) < DentalAnatomyLabel.retainedLabelCount }) else {
                throw DentalSegmentationSourceError.invalidSegment
            }
            segments.append(segment)
        }
        guard !segments.isEmpty else { return [:] }

        let emptyMask = VoxelMask(
            columns: sourceColumns,
            rows: sourceRows,
            slices: sourceSlices
        )
        // Empty or not-yet-written masks share one zeroed bitset. Swift
        // copies only the first segment that receives a set voxel.
        var masks = [VoxelMask](repeating: emptyMask, count: segments.count)
        var routes = [[Int]](repeating: [], count: DentalAnatomyLabel.retainedLabelCount)
        for (segmentIndex, segment) in segments.enumerated() {
            for label in segment.rawLabels where segmentation.voxelCount(
                for: DentalAnatomyLabel(rawValue: label) ?? .background
            ) > 0 {
                routes[Int(label)].append(segmentIndex)
            }
        }
        guard routes.contains(where: { !$0.isEmpty }) else {
            return Dictionary(uniqueKeysWithValues: zip(segments, masks))
        }

        if superiorStepX == 0, superiorStepY == 0,
           anteriorStepX == 0, anteriorStepZ == 0,
           rightStepY == 0, rightStepZ == 0 {
            try fillAxialMasks(segmentation: segmentation, routes: routes,
                               masks: &masks, isCancelled: isCancelled)
            return Dictionary(uniqueKeysWithValues: zip(segments, masks))
        }

        var visited = 0
        for z in bounds.minimumZ...bounds.maximumZ {
            var superiorAtY = superiorBase
                + Double(bounds.minimumY) * superiorStepY
                + Double(z) * superiorStepZ
            var anteriorAtY = anteriorBase
                + Double(bounds.minimumY) * anteriorStepY
                + Double(z) * anteriorStepZ
            var rightAtY = rightBase
                + Double(bounds.minimumY) * rightStepY
                + Double(z) * rightStepZ
            for y in bounds.minimumY...bounds.maximumY {
                var superior = superiorAtY + Double(bounds.minimumX) * superiorStepX
                var anterior = anteriorAtY + Double(bounds.minimumX) * anteriorStepX
                var right = rightAtY + Double(bounds.minimumX) * rightStepX
                var sourceIndex = sourceLinearIndex(x: bounds.minimumX, y: y, z: z)
                for _ in bounds.minimumX...bounds.maximumX {
                    if visited.isMultiple(of: 16_384), isCancelled() {
                        throw CancellationError()
                    }
                    if let modelIndex = modelLinearIndex(
                        superior: superior,
                        anterior: anterior,
                        right: right
                    ) {
                        let route = routes[Int(segmentation.labels[modelIndex])]
                        for segmentIndex in route {
                            _ = masks[segmentIndex].insert(sourceIndex)
                        }
                    }
                    visited += 1
                    sourceIndex += 1
                    superior += superiorStepX
                    anterior += anteriorStepX
                    right += rightStepX
                }
                superiorAtY += superiorStepY
                anteriorAtY += anteriorStepY
                rightAtY += rightStepY
            }
        }
        if isCancelled() { throw CancellationError() }
        return Dictionary(uniqueKeysWithValues: zip(segments, masks))
    }

    /// Exact axial acquisitions have one independent source coordinate per
    /// model axis. Round each x coordinate once and each y/z coordinate once
    /// per row/slice instead of performing three rounds for every voxel.
    /// Exact zero tests keep every oblique acquisition on the full affine path.
    private func fillAxialMasks(
        segmentation: DentalSegmentation,
        routes: [[Int]],
        masks: inout [VoxelMask],
        isCancelled: @Sendable () -> Bool
    ) throws {
        var rightIndices: [Int?] = []
        rightIndices.reserveCapacity(bounds.maximumX - bounds.minimumX + 1)
        var right = rightBase + Double(bounds.minimumX) * rightStepX
        for _ in bounds.minimumX...bounds.maximumX {
            let rounded = right.rounded()
            rightIndices.append(rounded >= 0 && rounded < Double(geometry.rightCount)
                ? Int(rounded) : nil)
            // Match the affine walk's additions, including half-voxel ties.
            right += rightStepX
        }
        for z in bounds.minimumZ...bounds.maximumZ {
            if isCancelled() { throw CancellationError() }
            let superior = (superiorBase + Double(z) * superiorStepZ).rounded()
            guard superior >= 0, superior < Double(geometry.superiorCount) else { continue }
            let modelSlice = Int(superior) * geometry.anteriorCount * geometry.rightCount
            var anterior = anteriorBase + Double(bounds.minimumY) * anteriorStepY
            for y in bounds.minimumY...bounds.maximumY {
                if isCancelled() { throw CancellationError() }
                let roundedAnterior = anterior.rounded()
                anterior += anteriorStepY
                guard roundedAnterior >= 0,
                      roundedAnterior < Double(geometry.anteriorCount) else { continue }
                let modelRow = modelSlice + Int(roundedAnterior) * geometry.rightCount
                let sourceRow = sourceLinearIndex(x: bounds.minimumX, y: y, z: z)
                for (offset, rightIndex) in rightIndices.enumerated() {
                    if offset.isMultiple(of: 16_384), isCancelled() { throw CancellationError() }
                    guard let rightIndex else { continue }
                    let route = routes[Int(segmentation.labels[modelRow + rightIndex])]
                    for segmentIndex in route {
                        _ = masks[segmentIndex].insert(sourceRow + offset)
                    }
                }
            }
        }
        if isCancelled() { throw CancellationError() }
    }

    func makeMask(
        for segment: DentalSegment,
        segmentation: DentalSegmentation,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> VoxelMask {
        let masks = try makeMasks(
            for: [segment],
            segmentation: segmentation,
            isCancelled: isCancelled
        )
        guard let mask = masks[segment] else {
            throw DentalSegmentationSourceError.invalidSegment
        }
        return mask
    }
}
