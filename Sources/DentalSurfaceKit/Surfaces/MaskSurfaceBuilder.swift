// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Turns a voxel mask into an Exact voxels surface for STL export.
///
/// The mask is written back out as a small occupancy sub-volume and handed to
/// the marching-tetrahedra extractor in `SkullMeshBuilder`, which works on any
/// scalar volume. Broad anatomy uses balanced neighborhood occupancy for
/// smoother, unbiased walls. The mandibular canals (IAN) use a field that
/// keeps every labelled voxel fully inside, so thin canals are not narrowed.
enum MaskSurfaceBuilder {
    enum BoundaryReconstruction: Hashable, Sendable {
        /// Every labelled voxel is fully inside and only the background is
        /// filtered, so thin canals keep their full width.
        case preserveThinStructures
        /// Filters labelled and background voxels alike. Each voxel center
        /// stays on its own side of the surface, and the wall is not pushed
        /// outward as it is when only the background is filtered.
        case balanced

        var maximumOccupancy: UInt16 { self == .balanced ? 4_320 : 4_095 }
        var threshold: Double { self == .balanced ? 2_160 : 2_048 }

        @inline(__always)
        func occupancy(isInside: Bool, neighborhoodCount: Int) -> UInt16 {
            switch self {
            case .preserveThinStructures:
                return isInside ? 4_095 : UInt16(neighborhoodCount * 4_095 / 27)
            case .balanced:
                // 75% original occupancy + 25% box-filtered occupancy. A
                // foreground sample stays >= 0.75 and background <= 0.25,
                // including isolated voxels and one-voxel walls. The 0.5
                // boundary of a flat wall remains halfway between samples.
                let numerator = (isInside ? 81 : 0) + neighborhoodCount
                // An exact multiple of 108 keeps complementary neighborhoods
                // symmetric. Rounding a 4095-scale field shifts the half-voxel
                // crossing enough to create near-degenerate sliver triangles.
                return UInt16(numerator * 40)
            }
        }
    }

    enum SamplingPreference: Hashable, Sendable {
        case adaptive
        /// Try every source voxel before considering a bounded coarser retry.
        /// This does not resample the CT or change the learned model's input
        /// spacing; it only preserves the source grid during mesh extraction.
        case sourceResolutionPreferred
    }

    /// A uniformly sampled, one-voxel-bordered field. The plan is testable
    /// without allocating a production-size mask so memory limits stay an
    /// explicit contract rather than an incidental implementation detail.
    struct SamplingPlan: Hashable, Sendable {
        let sourceStep: Int
        let columns: Int
        let rows: Int
        let slices: Int
        let firstOccupiedCenterX: Double
        let firstOccupiedCenterY: Double
        let firstOccupiedCenterZ: Double
        let firstSampleX: Double
        let firstSampleY: Double
        let firstSampleZ: Double
        let occupiedColumns: Int
        let occupiedRows: Int
        let occupiedSlices: Int

        var longestDimension: Int { max(columns, max(rows, slices)) }

        var voxelCount: Int? {
            let xy = columns.multipliedReportingOverflow(by: rows)
            guard !xy.overflow else { return nil }
            let xyz = xy.partialValue.multipliedReportingOverflow(by: slices)
            return xyz.overflow ? nil : xyz.partialValue
        }

        func xIndex(for sourceX: Int) -> Int {
            Self.sampleIndex(
                source: sourceX,
                firstCenter: firstOccupiedCenterX,
                step: sourceStep,
                occupiedCount: occupiedColumns
            )
        }

        func yIndex(for sourceY: Int) -> Int {
            Self.sampleIndex(
                source: sourceY,
                firstCenter: firstOccupiedCenterY,
                step: sourceStep,
                occupiedCount: occupiedRows
            )
        }

        func zIndex(for sourceZ: Int) -> Int {
            Self.sampleIndex(
                source: sourceZ,
                firstCenter: firstOccupiedCenterZ,
                step: sourceStep,
                occupiedCount: occupiedSlices
            )
        }

        private static func sampleIndex(
            source: Int,
            firstCenter: Double,
            step: Int,
            occupiedCount: Int
        ) -> Int {
            let proposed = Int(
                ((Double(source) - firstCenter) / Double(step)).rounded()
            )
            return min(max(proposed, 0), occupiedCount - 1) + 1
        }
    }

    /// The coarser grid used when a surface at source resolution does not
    /// fit. Every surface this package exports first tries a step of one,
    /// which keeps every source voxel; only if that fails does it come here,
    /// starting from a step of two, and the sidecar records the fallback.
    /// The plan takes the smallest step that keeps each axis within the
    /// detail level's sample target and the whole sampled field within its
    /// voxel budget. The voxel budget matters for long structures: one can
    /// meet the per-axis target at a step whose sampled field would still be
    /// hundreds of megabytes.
    static func samplingPlan(
        for bounds: VoxelBounds,
        detail: SurfaceDetail,
        minimumSourceStep: Int = 1
    ) -> SamplingPlan {
        let target: Int = switch detail {
        case .standard: 256
        case .high: 384
        case .maximum: 512
        }
        // Three bytes per sampled voxel are live at once: the binary raster and
        // the smoothed occupancy field.
        let voxelBudget: Int = switch detail {
        case .standard: 10_000_000
        case .high: 24_000_000
        case .maximum: 48_000_000
        }
        let xLength = bounds.maximumX - bounds.minimumX + 1
        let yLength = bounds.maximumY - bounds.minimumY + 1
        let zLength = bounds.maximumZ - bounds.minimumZ + 1
        let longest = max(xLength, max(yLength, zLength))
        let usableInterior = max(target - 2, 1)

        func counts(step: Int) -> (x: Int, y: Int, z: Int) {
            (
                max(1, (xLength + step - 1) / step),
                max(1, (yLength + step - 1) / step),
                max(1, (zLength + step - 1) / step)
            )
        }

        var step = max(
            max(minimumSourceStep, 1),
            Int(ceil(Double(longest) / Double(usableInterior)))
        )
        while step < longest {
            let count = counts(step: step)
            // The extractor pads one sample on each side of every axis.
            let xy = (count.x + 2).multipliedReportingOverflow(by: count.y + 2)
            let xyz = xy.partialValue.multipliedReportingOverflow(by: count.z + 2)
            if !xy.overflow, !xyz.overflow, xyz.partialValue <= voxelBudget { break }
            step += 1
        }

        return samplingPlan(for: bounds, sourceStep: step)
    }

    /// Constructs an exact-pitch crop without applying a detail-level axis or
    /// voxel budget. Callers must run the returned plan through
    /// `triangleLimit` before allocation. This separation lets
    /// source-resolution surfaces, which every structure requests, attempt
    /// step one while the same hard working-memory calculation remains
    /// authoritative.
    static func samplingPlan(
        for bounds: VoxelBounds,
        sourceStep requestedSourceStep: Int
    ) -> SamplingPlan {
        let step = max(requestedSourceStep, 1)

        func axis(
            minimum: Int,
            maximum: Int
        ) -> (occupiedCount: Int, firstCenter: Double, firstSample: Double) {
            let length = maximum - minimum + 1
            let count = max(1, (length + step - 1) / step)
            let sourceCenter = (Double(minimum) + Double(maximum)) / 2
            let firstCenter = sourceCenter - Double(count - 1) * Double(step) / 2
            return (count, firstCenter, firstCenter - Double(step))
        }

        let x = axis(minimum: bounds.minimumX, maximum: bounds.maximumX)
        let y = axis(minimum: bounds.minimumY, maximum: bounds.maximumY)
        let z = axis(minimum: bounds.minimumZ, maximum: bounds.maximumZ)
        return SamplingPlan(
            sourceStep: step,
            columns: x.occupiedCount + 2,
            rows: y.occupiedCount + 2,
            slices: z.occupiedCount + 2,
            firstOccupiedCenterX: x.firstCenter,
            firstOccupiedCenterY: y.firstCenter,
            firstOccupiedCenterZ: z.firstCenter,
            firstSampleX: x.firstSample,
            firstSampleY: y.firstSample,
            firstSampleZ: z.firstSample,
            occupiedColumns: x.occupiedCount,
            occupiedRows: y.occupiedCount,
            occupiedSlices: z.occupiedCount
        )
    }

    private static func maximumTriangleCount(for detail: SurfaceDetail) -> Int {
        switch detail {
        case .standard: 1_000_000
        case .high: 2_000_000
        case .maximum: Int(UInt32.max)
        }
    }

    /// Full-grid jaws can legitimately exceed the generic mask surface cap.
    /// The working-memory calculation below remains the final, device-specific
    /// ceiling and can reduce this value before any geometry allocation.
    private static let sourceResolutionMaximumTriangleCount = Int(UInt32.max)

    /// Exact packed positions + normals. The two-pass extractor has no growing
    /// worker geometry arrays; crop translation happens during the final write.
    static let estimatedPeakGeometryBytesPerTriangle = SkullMeshBuilder.estimatedPeakGeometryBytesPerTriangle

    /// Peak non-geometry storage across the two phases, the larger of the
    /// two: despite the name, the extraction planes count as well as the
    /// raster. Field construction holds the binary raster, one UInt16
    /// occupancy store, smoothing planes, and index maps. Extraction releases
    /// all of those except the occupancy store, then allocates two sampled
    /// planes per concurrent worker (`maximumWorkerCount`, at `subdivisions`).
    static func estimatedRasterByteCount(
        for plan: SamplingPlan,
        bounds: VoxelBounds,
        subdivisions: Int = 1,
        maximumWorkerCount: Int = ProcessInfo.processInfo.activeProcessorCount
    ) -> Int? {
        guard let voxelCount = plan.voxelCount else { return nil }
        let constructionField = voxelCount.multipliedReportingOverflow(by: 3)
        guard !constructionField.overflow else { return nil }
        let plane = plan.columns.multipliedReportingOverflow(by: plan.rows)
        guard !plane.overflow else { return nil }
        let smoothing = plane.partialValue.multipliedReportingOverflow(by: 8)
        guard !smoothing.overflow else { return nil }
        let sourceAxisCount = (bounds.maximumX - bounds.minimumX + 1)
            + (bounds.maximumY - bounds.minimumY + 1)
            + (bounds.maximumZ - bounds.minimumZ + 1)
        let maps = sourceAxisCount.multipliedReportingOverflow(by: MemoryLayout<Int>.stride)
        guard !maps.overflow else { return nil }
        let first = constructionField.partialValue.addingReportingOverflow(smoothing.partialValue)
        guard !first.overflow else { return nil }
        let constructionPeak = first.partialValue.addingReportingOverflow(maps.partialValue)
        guard !constructionPeak.overflow else { return nil }

        let retainedField = voxelCount.multipliedReportingOverflow(
            by: MemoryLayout<UInt16>.stride
        )
        guard !retainedField.overflow,
              let samplePlanes = SkullMeshBuilder.estimatedSamplePlaneWorkspaceByteCount(
                columns: plan.columns,
                rows: plan.rows,
                slices: plan.slices,
                subdivisions: subdivisions,
                maximumWorkerCount: maximumWorkerCount
              ) else { return nil }
        let extractionPeak = retainedField.partialValue.addingReportingOverflow(samplePlanes)
        guard !extractionPeak.overflow else { return nil }
        return max(constructionPeak.partialValue, extractionPeak.partialValue)
    }

    /// Returns the extraction ceiling that fits beside the sampled field.
    /// Tests use this pure policy to verify that a lower-memory Mac cannot begin
    /// constructing a candidate larger than the remaining geometry budget.
    static func triangleLimit(
        for plan: SamplingPlan,
        bounds: VoxelBounds,
        detail: SurfaceDetail,
        maximumWorkingBytes: Int?,
        maximumTriangleCount override: Int? = nil,
        subdivisions: Int = 1,
        maximumWorkerCount: Int = ProcessInfo.processInfo.activeProcessorCount
    ) -> Int {
        let detailLimit = max(override ?? maximumTriangleCount(for: detail), 0)
        guard let maximumWorkingBytes else { return detailLimit }
        guard maximumWorkingBytes > 0,
              let rasterBytes = estimatedRasterByteCount(for: plan, bounds: bounds, subdivisions: subdivisions, maximumWorkerCount: maximumWorkerCount),
              rasterBytes < maximumWorkingBytes else { return 0 }
        return min(
            detailLimit,
            (maximumWorkingBytes - rasterBytes) / estimatedPeakGeometryBytesPerTriangle
        )
    }

    static func makeMesh(
        mask: VoxelMask,
        volume: DICOMVolume,
        detail: SurfaceDetail = .high,
        maximumWorkingBytes: Int? = nil,
        samplingPreference: SamplingPreference = .adaptive,
        boundaryReconstruction: BoundaryReconstruction = .preserveThinStructures,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> SkullMesh {
        guard let bounds = try mask.bounds(isCancelled: isCancelled) else {
            throw SkullMeshBuildError.emptySurface
        }
        let xLength = bounds.maximumX - bounds.minimumX + 1
        let yLength = bounds.maximumY - bounds.minimumY + 1
        let zLength = bounds.maximumZ - bounds.minimumZ + 1
        let longestSourceDimension = max(xLength, max(yLength, zLength))
        // Never silently reduce a surface below roughly 24 samples across its
        // longest side. At that point failure is safer than presenting a block
        // as if it were useful anatomy.
        let maximumAdaptiveStep = max(
            1,
            Int(ceil(Double(longestSourceDimension) / 24.0))
        )
        let requestsSourceResolution = samplingPreference == .sourceResolutionPreferred
        let effectiveDetail: SurfaceDetail = requestsSourceResolution ? .maximum : detail
        let requestedTriangleLimit = requestsSourceResolution
            ? sourceResolutionMaximumTriangleCount
            : nil
        var tryingSourceResolution = requestsSourceResolution
        var sourceResolutionFallback: SurfaceSamplingFallback?
        var minimumSourceStep = requestsSourceResolution ? 2 : 1
        var lastTriangleLimit = 0

        while true {
            if isCancelled() { throw CancellationError() }
            let plan = tryingSourceResolution
                ? samplingPlan(for: bounds, sourceStep: 1)
                : samplingPlan(
                    for: bounds,
                    detail: effectiveDetail,
                    minimumSourceStep: minimumSourceStep
                )
            // Preserve native mask sampling before reducing its pitch. A
            // half-voxel continuous surface gets the first attempt; a bounded
            // retry can drop only the added tessellation while retaining every
            // acquired label voxel and the same source mask.
            for subdivisions in (effectiveDetail == .maximum ? [2, 1] : [1]) {
                let budget = maximumWorkingBytes ?? SurfaceResourceBudget.capture().workingBytes
                guard let planePair = SkullMeshBuilder.estimatedSamplePlaneWorkspaceByteCount(
                    columns: plan.columns, rows: plan.rows, slices: plan.slices,
                    subdivisions: subdivisions, maximumWorkerCount: 1
                ) else {
                    sourceResolutionFallback = .workingMemoryLimit
                    continue
                }
                let preferredWorkers = min(SurfaceResourceBudget.workerCount(
                    planePairBytes: planePair, workingBytes: budget
                ), max(ProcessInfo.processInfo.activeProcessorCount, 1), (plan.slices - 1) * subdivisions)
                guard preferredWorkers > 0 else {
                    sourceResolutionFallback = .workingMemoryLimit
                    continue
                }
                // Keep the mask grid and tessellation when a serial pass frees
                // enough sampled-plane memory to retain every desired facet.
                var attemptedWorkers: Set<Int> = []
                var attemptedLimit = 0
                for candidateWorkers in (preferredWorkers > 1 ? [preferredWorkers, 1] : [preferredWorkers]) {
                    if isCancelled() { throw CancellationError() }
                    let currentBudget = maximumWorkingBytes ?? SurfaceResourceBudget.capture().workingBytes
                    let workers = min(candidateWorkers, SurfaceResourceBudget.workerCount(
                        planePairBytes: planePair, workingBytes: currentBudget
                    ))
                    guard workers > 0, attemptedWorkers.insert(workers).inserted else {
                        sourceResolutionFallback = .workingMemoryLimit
                        continue
                    }
                    let triangleLimit = triangleLimit(
                        for: plan,
                        bounds: bounds,
                        detail: effectiveDetail,
                        maximumWorkingBytes: currentBudget,
                        maximumTriangleCount: requestedTriangleLimit,
                        subdivisions: subdivisions,
                        maximumWorkerCount: workers
                    )
                    lastTriangleLimit = triangleLimit
                    if triangleLimit > attemptedLimit {
                        attemptedLimit = triangleLimit
                        do {
                            let mesh = try makeMesh(
                                mask: mask,
                                volume: volume,
                                bounds: bounds,
                                plan: plan,
                                detail: effectiveDetail,
                                maximumTriangleCount: triangleLimit,
                                subdivisions: subdivisions,
                                maximumWorkerCount: workers,
                                boundaryReconstruction: boundaryReconstruction,
                                isCancelled: isCancelled
                            )
                            if requestsSourceResolution {
                                return mesh.recordingSamplingRequest(
                                    requestedVoxelStep: 1,
                                    fallback: tryingSourceResolution ? nil : sourceResolutionFallback
                                )
                            }
                            return mesh
                        } catch SkullMeshBuildError.tooComplex {
                            // Try fewer workers at the same quality before a
                            // coarser grid becomes the remaining bounded option.
                            if tryingSourceResolution {
                                sourceResolutionFallback = triangleLimit < sourceResolutionMaximumTriangleCount
                                    ? .workingMemoryLimit
                                    : .triangleLimit
                            }
                        }
                    } else if triangleLimit == 0, tryingSourceResolution {
                        sourceResolutionFallback = .workingMemoryLimit
                    }
                }
            }

            guard plan.sourceStep < maximumAdaptiveStep else {
                throw SkullMeshBuildError.tooComplex(
                    maximumTriangles: max(lastTriangleLimit, 0)
                )
            }
            tryingSourceResolution = false
            minimumSourceStep = min(
                maximumAdaptiveStep,
                plan.sourceStep + max(1, plan.sourceStep / 3)
            )
        }
    }

    private static func makeMesh(
        mask: VoxelMask,
        volume: DICOMVolume,
        bounds: VoxelBounds,
        plan: SamplingPlan,
        detail: SurfaceDetail,
        maximumTriangleCount: Int,
        subdivisions: Int,
        maximumWorkerCount: Int,
        boundaryReconstruction: BoundaryReconstruction,
        isCancelled: @Sendable () -> Bool
    ) throws -> SkullMesh {
        guard let sampledVoxelCount = plan.voxelCount,
              plan.columns > 2, plan.rows > 2, plan.slices > 2 else {
            throw SkullMeshBuildError.invalidVolume
        }

        let sourceSpacing = volume.info.spacing
        let sampledSpacing = VoxelSpacing(
            row: sourceSpacing.row * Double(plan.sourceStep),
            column: sourceSpacing.column * Double(plan.sourceStep),
            slice: sourceSpacing.slice * Double(plan.sourceStep)
        )

        // Keep all rasterization scratch inside this closure. Its maps, binary
        // field, and smoothing planes are released before the parallel surface
        // extractor allocates its sampled planes or any geometry.
        let field: DICOMVolume = try {
            let xMap = (bounds.minimumX...bounds.maximumX).map(plan.xIndex(for:))
            let yMap = (bounds.minimumY...bounds.maximumY).map(plan.yIndex(for:))
            let zMap = (bounds.minimumZ...bounds.maximumZ).map(plan.zIndex(for:))
            let planeSize = plan.columns * plan.rows
            let zeroPlane = [UInt8](repeating: 0, count: planeSize)

            func rasterize(into values: inout [UInt8]) throws {
                guard values.count == sampledVoxelCount else {
                    throw SkullMeshBuildError.invalidVolume
                }
                var visited = 0
                try mask.forEachSetVoxel { sourceX, sourceY, sourceZ in
                    if visited.isMultiple(of: 4_096), isCancelled() {
                        throw CancellationError()
                    }
                    visited += 1
                    let sampledZ = zMap[sourceZ - bounds.minimumZ]
                    let sampledY = yMap[sourceY - bounds.minimumY]
                    let sampledX = xMap[sourceX - bounds.minimumX]
                    let sampledIndex = (sampledZ * plan.rows + sampledY) * plan.columns + sampledX
                    values[sampledIndex] = 1
                }
            }

            func smoothedPlane(binary: [UInt8], localZ: Int) throws -> [UInt8] {
                guard localZ >= 0, localZ < plan.slices else { return zeroPlane }
                var horizontal = [UInt8](repeating: 0, count: planeSize)
                let planeBase = localZ * planeSize
                for y in 0..<plan.rows {
                    if y.isMultiple(of: 64), isCancelled() { throw CancellationError() }
                    let rowBase = y * plan.columns
                    var window = Int(binary[planeBase + rowBase])
                    if plan.columns > 1 {
                        window += Int(binary[planeBase + rowBase + 1])
                    }
                    for x in 0..<plan.columns {
                        horizontal[rowBase + x] = UInt8(window)
                        if x > 0 {
                            window -= Int(binary[planeBase + rowBase + x - 1])
                        }
                        if x + 2 < plan.columns {
                            window += Int(binary[planeBase + rowBase + x + 2])
                        }
                    }
                }

                var result = [UInt8](repeating: 0, count: planeSize)
                for x in 0..<plan.columns {
                    var window = Int(horizontal[x])
                    if plan.rows > 1 { window += Int(horizontal[plan.columns + x]) }
                    for y in 0..<plan.rows {
                        result[y * plan.columns + x] = UInt8(window)
                        if y > 0 { window -= Int(horizontal[(y - 1) * plan.columns + x]) }
                        if y + 2 < plan.rows {
                            window += Int(horizontal[(y + 2) * plan.columns + x])
                        }
                    }
                }
                return result
            }

            // Reconstruct only the surface field; the source mask never
            // changes. Jaws use symmetric filtering so flat walls are not
            // inflated. IAN keeps its existing pinned core.
            var binary = [UInt8](repeating: 0, count: sampledVoxelCount)
            try rasterize(into: &binary)
            let occupancy = try VoxelStorage(count: sampledVoxelCount)
            var previous = zeroPlane
            var current = try smoothedPlane(binary: binary, localZ: 0)
            var next = try smoothedPlane(binary: binary, localZ: 1)
            for z in 0..<plan.slices {
                if isCancelled() { throw CancellationError() }
                let planeBase = z * planeSize
                for index in 0..<planeSize {
                    // A count, not a flag: set voxels in the 3 × 3 × 3
                    // neighborhood (0–27, this voxel included).
                    let inside = Int(previous[index]) + Int(current[index]) + Int(next[index])
                    occupancy.mutablePointer[planeBase + index] = boundaryReconstruction.occupancy(
                        isInside: binary[planeBase + index] != 0,
                        neighborhoodCount: inside
                    )
                }
                previous = current
                current = next
                next = try smoothedPlane(binary: binary, localZ: z + 2)
            }

            return DICOMVolume(storage: occupancy, info: DICOMSeriesInfo(
                identity: StudyIdentity(),
                columns: plan.columns,
                rows: plan.rows,
                slices: plan.slices,
                spacing: sampledSpacing,
                orientation: volume.info.orientation,
                modality: volume.info.modality,
                sourceFileCount: plan.slices,
                ignoredFileCount: 0,
                photometricInterpretation: "MONOCHROME2",
                bitsStored: 16,
                isSigned: false,
                rescaleSlope: 1,
                rescaleIntercept: 0,
                valueSlope: 1,
                valueIntercept: 0,
                defaultWindowCenter: boundaryReconstruction.threshold,
                defaultWindowWidth: Double(boundaryReconstruction.maximumOccupancy),
                valueMinimum: 0,
                valueMaximum: Double(boundaryReconstruction.maximumOccupancy)
            ))
        }()

        // The extractor centres a surface on the volume it was given, and that
        // was the crop rather than the study. Shifting it back puts the segment
        // in the study's centred scene frame, which Smooth surfaces share and
        // `SurfaceExportFrame` maps to patient coordinates, so surfaces
        // exported together still fit each other. The scene frame runs the row
        // axis backwards, which is why that term is the odd one out.
        let sourceCenterX = plan.firstSampleX
            + Double(plan.columns - 1) * Double(plan.sourceStep) / 2
        let sourceCenterY = plan.firstSampleY
            + Double(plan.rows - 1) * Double(plan.sourceStep) / 2
        let sourceCenterZ = plan.firstSampleZ
            + Double(plan.slices - 1) * Double(plan.sourceStep) / 2
        let offset = SIMD3<Float>(
            Float((sourceCenterX - Double(volume.columns - 1) / 2) * sourceSpacing.column),
            Float((sourceCenterZ - Double(volume.slices - 1) / 2) * sourceSpacing.slice),
            Float((Double(volume.rows - 1) / 2 - sourceCenterY) * sourceSpacing.row)
        )
        let mesh = try SkullMeshBuilder.makeMesh(
            volume: field,
            threshold: boundaryReconstruction.threshold,
            targetLongestDimension: plan.longestDimension,
            maximumTriangleCount: maximumTriangleCount,
            detail: detail,
            subdivisions: subdivisions,
            maximumWorkerCount: maximumWorkerCount,
            positionOffset: offset,
            isCancelled: isCancelled
        )

        return mesh
            .recordingVoxelStep(mesh.voxelStep * plan.sourceStep)
    }
}

/// Dental-specific entry point for Exact voxels surfaces. Every structure
/// tries the complete source grid and continuous half-voxel tessellation; the
/// same hard memory calculation and cancellation apply to jaws and thin canals.
///
/// Copied from Dental CBCT Studio's `SegmentationRendering.swift`. In that
/// app the same builder also serves its 3D preview and slice overlays; this
/// package has neither.
enum DentalSegmentSurfaceBuilder {
    static func makeMesh(
        for segment: DentalSegment,
        mask: VoxelMask,
        volume: DICOMVolume,
        maximumWorkingBytes: Int? = nil,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> SkullMesh {
        // Every structure tries its source grid first, and that preference
        // makes `MaskSurfaceBuilder` extract at maximum detail whatever level
        // it is given, so both are fixed here instead of being parameters
        // that could not change the surface.
        try MaskSurfaceBuilder.makeMesh(
            mask: mask,
            volume: volume,
            detail: .maximum,
            maximumWorkingBytes: maximumWorkingBytes,
            samplingPreference: .sourceResolutionPreferred,
            boundaryReconstruction: segment == .inferiorAlveolarNerves
                ? .preserveThinStructures : .balanced,
            isCancelled: isCancelled
        )
    }
}
