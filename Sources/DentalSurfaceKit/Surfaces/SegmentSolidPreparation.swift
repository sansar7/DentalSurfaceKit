// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import simd

/// A box of source voxels in source-volume indices.
///
/// The box may reach past the scan. Preparation pads a segment so closing and
/// flood fills see background around it even where it touches the edge of
/// the field of view; voxels outside the volume are always empty.
struct SourceVoxelCrop: Sendable, Equatable {
    var minimumX: Int
    var minimumY: Int
    var minimumZ: Int
    var columns: Int
    var rows: Int
    var slices: Int

    var voxelCount: Int { columns * rows * slices }
    var maximumX: Int { minimumX + columns - 1 }
    var maximumY: Int { minimumY + rows - 1 }
    var maximumZ: Int { minimumZ + slices - 1 }

    @inline(__always)
    func contains(x: Int, y: Int, z: Int) -> Bool {
        x >= minimumX && x <= maximumX && y >= minimumY && y <= maximumY
            && z >= minimumZ && z <= maximumZ
    }

    /// Crop-local linear index of a source voxel the crop contains.
    @inline(__always)
    func localIndex(x: Int, y: Int, z: Int) -> Int {
        ((z - minimumZ) * rows + (y - minimumY)) * columns + (x - minimumX)
    }
}

/// A prepared segment solid on the source grid, one byte per cropped voxel.
struct SolidVoxelGrid: Sendable, Equatable {
    var crop: SourceVoxelCrop
    /// 1 inside, 0 outside, at crop-local `(z * rows + y) * columns + x`.
    /// The crop keeps one empty voxel around the solid.
    var values: [UInt8]
    var spacing: VoxelSpacing
    var sourceColumns: Int
    var sourceRows: Int
    var sourceSlices: Int

    /// Whether a source voxel is inside; false anywhere outside the crop.
    func contains(x: Int, y: Int, z: Int) -> Bool {
        crop.contains(x: x, y: y, z: z) && values[crop.localIndex(x: x, y: y, z: z)] != 0
    }

    var occupiedVoxelCount: Int {
        values.reduce(0) { $0 + Int($1) }
    }

    /// Cubic millimetres per source voxel.
    var voxelVolume: Double {
        spacing.column * spacing.row * spacing.slice
    }

    /// The solid as a full-volume mask on the source grid.
    func voxelMask() -> VoxelMask {
        var mask = VoxelMask(columns: sourceColumns, rows: sourceRows, slices: sourceSlices)
        let lower = (x: max(crop.minimumX, 0), y: max(crop.minimumY, 0), z: max(crop.minimumZ, 0))
        let upper = (
            x: min(crop.maximumX, sourceColumns - 1),
            y: min(crop.maximumY, sourceRows - 1),
            z: min(crop.maximumZ, sourceSlices - 1)
        )
        guard lower.x <= upper.x, lower.y <= upper.y, lower.z <= upper.z else { return mask }
        for z in lower.z...upper.z {
            for y in lower.y...upper.y {
                for x in lower.x...upper.x where values[crop.localIndex(x: x, y: y, z: z)] != 0 {
                    _ = mask.insert(mask.linearIndex(x: x, y: y, z: z))
                }
            }
        }
        return mask
    }

    /// Crop-local voxel coordinates to the scene frame: millimetres from
    /// the centre of the whole source volume, X along columns, Y along slices
    /// and Z against rows, as `SkullMeshBuilder` places every surface.
    var meshTransform: GridToMeshTransform {
        GridToMeshTransform(
            xAxis: SIMD3(spacing.column, 0, 0),
            yAxis: SIMD3(0, 0, -spacing.row),
            zAxis: SIMD3(0, spacing.slice, 0),
            origin: SIMD3(
                (Double(crop.minimumX) - Double(sourceColumns - 1) / 2) * spacing.column,
                (Double(crop.minimumZ) - Double(sourceSlices - 1) / 2) * spacing.slice,
                (Double(sourceRows - 1) / 2 - Double(crop.minimumY)) * spacing.row
            )
        )
    }

    /// Binary occupancy on the source grid. Used when no learned label grid
    /// stands behind the solid.
    func sourceGridOccupancy() -> OccupancyGrid {
        OccupancyGrid(
            columns: crop.columns,
            rows: crop.rows,
            slices: crop.slices,
            values: values.map { $0 != 0 ? 255 : 0 },
            transform: meshTransform
        )
    }
}

/// Turns an exported segment's source-grid mask into a printable solid and
/// samples it onto the model's label grid for surface extraction.
///
/// The model often labels only a thin cortical shell around unlabelled
/// marrow. The marrow reaches the outside through
/// the tooth sockets and the nerve canal, which are separate masks, so a
/// plain cavity fill misses it and the export keeps internal walls and sealed
/// void shells that a slicer reports as islands. Preparation lets those masks
/// close the openings while cavities are found and then takes them away
/// again, so a jaw becomes solid bone without absorbing the teeth.
enum SegmentSolidPreparation {
    /// Largest closing radius accepted. The windowed distance passes cost a
    /// few operations per voxel for each voxel of reach.
    static let maximumClosingRadiusMillimeters = 10.0

    /// What happens to the closing's bridges once the cavities they sealed
    /// are filled.
    enum ClosingBridges: String, Codable, Sendable, Equatable {
        /// They stay in the result.
        case kept
        /// They are taken out again, so the closing only finds cavities.
        /// Not used by this package's surface builds (only by tests); kept in
        /// step with Dental CBCT Studio.
        case removed
        /// They are peeled away from the outside inwards wherever that keeps
        /// the topology of the closed solid: a pore or foramen plug, the rim
        /// in a concave corner and a ligament-gap seal go, while the thin
        /// seal a through-gap needs to stay closed remains.
        case removedKeepingTopology
    }

    struct Options: Sendable, Equatable {
        /// Masks merged into the result, for example teeth exported with
        /// their jaw.
        var unionMasks: [VoxelMask] = []
        /// Masks that only seal openings while enclosed cavities are found,
        /// for example teeth and the nerve canal for a jaw. Their own voxels
        /// stay out of the result unless they are also union masks.
        var sealingMasks: [VoxelMask] = []
        /// Morphological closing of the sealed solid by an exact Euclidean
        /// ball in millimetres, honouring anisotropic spacing. 0 skips it.
        var closingRadiusMillimeters: Double = 0
        /// Background not 6-connected to the crop border becomes solid when
        /// it borders the segment or its closing bridges.
        var fillEnclosedCavities = true
        /// Masks removed after filling, for example the nerve canal tunnel.
        var carveMasks: [VoxelMask] = []
        /// After carving, any background left enclosed is filled again, so no
        /// internal void shell remains. Requires `fillEnclosedCavities`.
        var refillAfterCarving = true
        /// Without kept bridges the closing only finds the cavities to fill,
        /// so a pore or foramen narrower than the closing ball stays open as
        /// a pit and concave corners keep their labelled shape. Bridges left
        /// enclosed by the result are refilled.
        var closingBridges = ClosingBridges.kept
        /// With `removedKeepingTopology`, removed bridge voxels within this
        /// many steps of a remaining seal are put back, so a seal survives
        /// resampling onto a coarser label grid.
        var sealMarginVoxels = 1
        /// A larger closing used only to find enclosed marrow, in millimetres.
        /// After the real closing has filled its own cavities, the voxels of
        /// each cavity this closing encloses that are still empty join the
        /// segment. Its bridges never join the solid and the seals stay those
        /// of `closingRadiusMillimeters`: marrow behind an opening wider than
        /// the closing ball (a wide foramen) is filled while the opening
        /// stays a pit, and where the real closing already filled the marrow
        /// nothing changes. Its air test ignores isolated air specks (streak
        /// artefacts, see `AirGuard.isAirSpace`). Ignored unless it exceeds
        /// the closing radius and cavities are filled.
        var cavityDetectionRadiusMillimeters: Double = 0
        /// Cubic millimetres. A cavity the detection closing encloses joins
        /// only when it is at least this large: marrow, not a pocket between
        /// two teeth or at the crest that the larger ball happens to close.
        var cavityDetectionMinimumVolume: Double = 100
        /// Cubic millimetres. A 26-connected piece is dropped when its volume
        /// is below `max(minimumComponentVolume, minimumComponentFractionOfLargest
        /// × largest piece volume)`.
        var minimumComponentVolume: Double = 0
        var minimumComponentFractionOfLargest: Double = 0
        /// How voxels join into the pieces the size limit measures.
        var componentConnectivity = ComponentConnectivity.full
    }

    /// Neighbourhood of the loose-fragment filter.
    enum ComponentConnectivity: String, Codable, Sendable, Equatable {
        /// All 26 neighbours.
        case full
        /// The 14 neighbours along the edges of the Kuhn split
        /// `OccupancySurfaceExtractor` triangulates (the three axes, the three
        /// face diagonals and the cube diagonal in the positive direction, and
        /// their opposites), so every piece is exactly one extracted solid.
        /// Not used by this package's surface builds (only by tests); kept in
        /// step with Dental CBCT Studio.
        case kuhn
    }

    /// How the per-voxel passes of `prepare` split their work across cores.
    /// Every split gives the same result: chunks write disjoint voxels and
    /// their counts are combined in order, and passes that depend on order
    /// (floods, the bridge peel) run on one core.
    struct Parallelism: Sendable, Equatable {
        var workers: Int
        /// Items below which a chunk costs more to hand out than to run.
        var minimumChunk: Int

        static let automatic = Parallelism(
            workers: max(1, min(8, ProcessInfo.processInfo.activeProcessorCount)), minimumChunk: 1 << 15
        )
        static let serial = Parallelism(workers: 1, minimumChunk: Int.max)

        /// How many chunks `count` items make, at least `minimumChunk` each.
        func chunkCount(_ count: Int, minimumChunk: Int) -> Int {
            guard workers > 1 else { return 1 }
            return max(1, min(4 * workers, count / max(minimumChunk, 1)))
        }

        /// Splits `0..<count` into contiguous chunks of at least
        /// `minimumChunk` items and runs `body` on them across the cores
        /// (inline when there is one chunk). Callers keep every chunk's
        /// writes disjoint and combine results in chunk order, so the outcome
        /// never depends on the split.
        func forEachChunk(_ count: Int, minimumChunk: Int, _ body: @Sendable (Range<Int>) -> Void) {
            guard count > 0 else { return }
            let chunks = chunkCount(count, minimumChunk: minimumChunk)
            guard chunks > 1 else {
                body(0..<count)
                return
            }
            DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
                body((chunk * count / chunks)..<((chunk + 1) * count / chunks))
            }
        }

        /// `forEachChunk` with a value from each chunk, combined in chunk
        /// order.
        func reduceOverChunks<Value: Sendable>(
            _ count: Int,
            minimumChunk: Int,
            initial: Value,
            combine: (Value, Value) -> Value,
            _ body: @Sendable (Range<Int>) -> Value
        ) -> Value {
            guard count > 0 else { return initial }
            let chunks = chunkCount(count, minimumChunk: minimumChunk)
            guard chunks > 1 else { return combine(initial, body(0..<count)) }
            let values = UnsafeMutableBufferPointer<Value>.allocate(capacity: chunks)
            values.initialize(repeating: initial)
            defer {
                _ = values.deinitialize()
                values.deallocate()
            }
            nonisolated(unsafe) let output = values
            DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
                output[chunk] = body((chunk * count / chunks)..<((chunk + 1) * count / chunks))
            }
            return values.reduce(initial, combine)
        }

        /// `reduceOverChunks` for a body that throws: the first error in
        /// chunk order is rethrown once every chunk has finished.
        func throwingReduceOverChunks<Value: Sendable>(
            _ count: Int,
            minimumChunk: Int,
            initial: Value,
            combine: (Value, Value) -> Value,
            _ body: @Sendable (Range<Int>) throws -> Value
        ) throws -> Value {
            guard count > 0 else { return initial }
            let chunks = chunkCount(count, minimumChunk: minimumChunk)
            guard chunks > 1 else { return combine(initial, try body(0..<count)) }
            let outcomes = UnsafeMutableBufferPointer<Result<Value, any Error>>.allocate(capacity: chunks)
            outcomes.initialize(repeating: .success(initial))
            defer {
                _ = outcomes.deinitialize()
                outcomes.deallocate()
            }
            nonisolated(unsafe) let output = outcomes
            DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
                output[chunk] = Result { try body((chunk * count / chunks)..<((chunk + 1) * count / chunks)) }
            }
            var combined = initial
            for outcome in outcomes { combined = combine(combined, try outcome.get()) }
            return combined
        }
    }

    /// Keeps the closing out of air, using the study's CT values.
    ///
    /// A closing bridge never adds a voxel whose modality value is below
    /// `airThreshold` (`VolumeHistogram.airThreshold`), so a jaw cannot grow
    /// across a sinus, airway or air cell wall. An enclosed cavity of at
    /// least `minimumCavityVolume` cubic millimetres with more than
    /// `maximumCavityAirFraction` of its voxels in air is a space the closing
    /// sealed, not marrow, so it is left empty and counted rather than
    /// filled. Smaller cavities are filled whatever they hold: a few air
    /// voxels in a tiny cavity would otherwise leave a sealed void shell.
    struct AirGuard: Sendable {
        var volume: DICOMVolume
        var airThreshold: Double
        var minimumCavityVolume: Double = 100
        var maximumCavityAirFraction: Double = 0.10
        /// Modality value below which a closing bridge never adds a voxel
        /// either, so a closing seals only partial-volume gaps whose CT reads
        /// close to bone and never soft tissue, a foramen lumen or a joint
        /// space; nil keeps only the air rule.
        /// Not used by this package's surface builds (only by tests); kept in
        /// step with Dental CBCT Studio.
        var closingFloor: Double?

        init(
            volume: DICOMVolume,
            airThreshold: Double,
            minimumCavityVolume: Double = 100,
            maximumCavityAirFraction: Double = 0.10,
            closingFloor: Double? = nil
        ) {
            self.volume = volume
            self.airThreshold = airThreshold
            self.minimumCavityVolume = minimumCavityVolume
            self.maximumCavityAirFraction = maximumCavityAirFraction
            self.closingFloor = closingFloor
        }

        /// Whether a source voxel holds air; false outside the scan.
        @inline(__always)
        func isAir(x: Int, y: Int, z: Int) -> Bool {
            guard x >= 0, y >= 0, z >= 0, x < volume.columns, y < volume.rows, z < volume.slices else {
                return false
            }
            return volume.modalityValue(stored: volume.rawVoxel(x: x, y: y, z: z)) < airThreshold
        }

        /// Whether a source voxel reads below the closing floor; false
        /// outside the scan or without a floor.
        @inline(__always)
        func isBelowClosingFloor(x: Int, y: Int, z: Int) -> Bool {
            guard let closingFloor,
                  x >= 0, y >= 0, z >= 0, x < volume.columns, y < volume.rows, z < volume.slices
            else { return false }
            return volume.modalityValue(stored: volume.rawVoxel(x: x, y: y, z: z)) < closingFloor
        }

        /// Whether a source voxel lies in an air space rather than being an
        /// isolated air speck: it is air and at least half of its 3 × 3 × 3
        /// neighbourhood (14 of 27 voxels) is air. Streak artefacts at 0.2 mm
        /// leave single voxels below the air threshold inside soft tissue and
        /// marrow; a sinus, airway or air cell wall face keeps most of its
        /// neighbourhood in air.
        func isAirSpace(x: Int, y: Int, z: Int) -> Bool {
            guard isAir(x: x, y: y, z: z) else { return false }
            var air = 0
            for dz in -1...1 {
                for dy in -1...1 {
                    for dx in -1...1 where isAir(x: x + dx, y: y + dy, z: z + dz) {
                        air += 1
                    }
                }
            }
            return air >= 14
        }

        var isValid: Bool {
            airThreshold.isFinite && minimumCavityVolume.isFinite && minimumCavityVolume >= 0
                && maximumCavityAirFraction.isFinite && maximumCavityAirFraction >= 0
                && (closingFloor?.isFinite ?? true)
                && volume.voxelCount == volume.columns * volume.rows * volume.slices
        }
    }

    /// Voxel counts on the source grid; volumes are counts × `voxelVolume`.
    struct Report: Sendable, Equatable {
        /// Voxels of the mask and union masks.
        var sourceVoxelCount = 0
        /// Closing bridges kept in the result: neither peeled off nor carved
        /// away with a tooth's guard ring or the canal.
        var addedByClosing = 0
        /// Closing bridges that only sealed cavities and were taken out again.
        var sealingOnlyBridgeCount = 0
        /// Cavities filled and their voxels, including marrow the detection
        /// closing found (counted as the face-connected pieces that joined).
        var filledCavityVoxelCount = 0
        var filledCavityCount = 0
        /// The detection closing ran (see
        /// `Options.cavityDetectionRadiusMillimeters`).
        var ranCavityDetection = false
        /// Enclosed cavities bounded only by sealing masks (pulp chambers,
        /// spaces between teeth), which stay out of the result.
        var sealingCavityCount = 0
        var carvedVoxelCount = 0
        var refilledVoxelCount = 0
        var refilledCavityCount = 0
        var removedComponentCount = 0
        var removedComponentVoxelCount = 0
        var finalVoxelCount = 0
        var finalComponentCount = 0
        /// Air voxels the closing would have added; the air guard kept them out.
        var airExcludedFromClosingCount = 0
        /// Non-air voxels below `AirGuard.closingFloor` the closing would have
        /// added; the floor kept them out.
        var belowFloorExcludedFromClosingCount = 0
        /// Enclosed cavities the air guard left empty, and their voxels.
        var unfilledAirCavityCount = 0
        var unfilledAirCavityVoxelCount = 0
    }

    /// Prepares one segment's solid. With S the mask ∪ union masks and K the
    /// sealing masks:
    ///
    /// 1. A = S ∪ K; C = A ∪ closing(A) with a ball of the closing radius.
    /// 2. Closing bridges join the result only within the radius of S
    ///    (B = (C \ A) ∩ dilation(S)). A gap between S and K or inside S is
    ///    bridged; a gap between two teeth far from bone is not, so no fin is
    ///    left where a removed tooth stood.
    /// 3. Cavities are the background components of C not 6-connected to the
    ///    crop border. One that touches S ∪ B is filled (marrow); one bounded
    ///    only by K or its bridges (a pulp chamber) is not.
    /// 4. P = S ∪ B ∪ filled cavities, minus the carve masks (B, or the
    ///    part of it `closingBridges` allows, is taken out again first). With refill on, background P
    ///    encloses is filled again; that also covers a sealing mask buried in
    ///    bone, such as an impacted tooth, and bridges inside the marrow.
    /// 5. 26-connected pieces (Kuhn-connected with `componentConnectivity`)
    ///    below the size limit are dropped.
    ///
    /// Everything happens in a box around A, padded by twice the closing
    /// reach plus two voxels so the closing is exact there and every flood
    /// starts from background. Voxels outside the scan never become solid.
    ///
    /// Working memory is one byte per cropped voxel (two while the detection
    /// closing runs) plus a few slices of
    /// distances, flood frontiers and the result.
    ///
    /// With an air guard, closing bridges skip air voxels and large enclosed
    /// cavities that are mostly air stay empty (see `AirGuard`). Its volume
    /// must be the one the masks address. `stageObserver` hears the name of
    /// each step as it finishes.
    static func prepare(
        mask: VoxelMask,
        spacing: VoxelSpacing,
        options: Options = Options(),
        airGuard: AirGuard? = nil,
        parallelism: Parallelism = .automatic,
        stageObserver: ((String) -> Void)? = nil,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> (grid: SolidVoxelGrid, report: Report) {
        let columns = mask.columns
        let rows = mask.rows
        let slices = mask.slices
        let radius = options.closingRadiusMillimeters
        let detectionRadius = options.cavityDetectionRadiusMillimeters
        let fraction = options.minimumComponentFractionOfLargest
        let masks = [mask] + options.unionMasks + options.sealingMasks + options.carveMasks
        guard columns > 0, rows > 0, slices > 0,
              [spacing.column, spacing.row, spacing.slice].allSatisfy({ $0.isFinite && $0 > 0 }),
              radius.isFinite, radius >= 0, radius <= maximumClosingRadiusMillimeters,
              detectionRadius.isFinite, detectionRadius >= 0, detectionRadius <= maximumClosingRadiusMillimeters,
              options.minimumComponentVolume.isFinite, options.minimumComponentVolume >= 0,
              fraction.isFinite, fraction >= 0, fraction <= 1,
              masks.allSatisfy({ $0.columns == columns && $0.rows == rows && $0.slices == slices })
        else { throw SkullMeshBuildError.invalidVolume }
        if let airGuard {
            guard airGuard.isValid,
                  airGuard.volume.columns == columns,
                  airGuard.volume.rows == rows,
                  airGuard.volume.slices == slices
            else { throw SkullMeshBuildError.invalidVolume }
        }

        var occupied: VoxelBounds?
        for source in [mask] + options.unionMasks + options.sealingMasks {
            guard let bounds = try source.bounds(isCancelled: isCancelled) else { continue }
            if var merged = occupied {
                merged.expand(x: bounds.minimumX, y: bounds.minimumY, z: bounds.minimumZ)
                merged.expand(x: bounds.maximumX, y: bounds.maximumY, z: bounds.maximumZ)
                occupied = merged
            } else {
                occupied = bounds
            }
        }
        guard let occupied else { throw SkullMeshBuildError.emptySurface }

        // Reject an impossible padded crop before constructing distance
        // kernels. A finite positive source pitch can make radius / pitch
        // enormous, so allocating one offset per step first can exhaust RAM
        // long before the integer crop-capacity checks below are reached.
        let closingLimit = radius * radius * (1 + 1e-5)
        let pitches = [spacing.column, spacing.row, spacing.slice]
        let closesNeighbours = radius > 0 && pitches.contains { $0 * $0 <= closingLimit }
        let paddingRadius = closesNeighbours && detectionRadius > radius && options.fillEnclosedCavities
            ? detectionRadius : radius
        let paddingDistance = sqrt(paddingRadius * paddingRadius * (1 + 1e-5))
        let extents = [occupied.maximumX - occupied.minimumX + 1,
                       occupied.maximumY - occupied.minimumY + 1,
                       occupied.maximumZ - occupied.minimumZ + 1]
        var paddedCount = 1.0
        for (extent, pitch) in zip(extents, pitches) {
            // Ceil conservatively covers the exact squared-distance kernel's
            // last step, including its boundary tolerance.
            let reach = (paddingDistance / pitch).rounded(.up)
            let paddedExtent = Double(extent) + 4 * reach + 4
            paddedCount *= paddedExtent
            guard reach.isFinite, paddedCount.isFinite, paddedCount < Double(UInt32.max) else {
                throw SkullMeshBuildError.invalidVolume
            }
        }

        let window = RadiusWindow(radius: radius, spacing: spacing)
        let detectionWindow = !window.isPointwise && detectionRadius > radius && options.fillEnclosedCavities
            ? RadiusWindow(radius: detectionRadius, spacing: spacing) : nil
        let padWindow = detectionWindow ?? window
        let padX = 2 * padWindow.reachX + 2
        let padY = 2 * padWindow.reachY + 2
        let padZ = 2 * padWindow.reachZ + 2
        let crop = SourceVoxelCrop(
            minimumX: occupied.minimumX - padX,
            minimumY: occupied.minimumY - padY,
            minimumZ: occupied.minimumZ - padZ,
            columns: occupied.maximumX - occupied.minimumX + 1 + 2 * padX,
            rows: occupied.maximumY - occupied.minimumY + 1 + 2 * padY,
            slices: occupied.maximumZ - occupied.minimumZ + 1 + 2 * padZ
        )
        let (plane, planeOverflow) = crop.columns.multipliedReportingOverflow(by: crop.rows)
        let (count, countOverflow) = plane.multipliedReportingOverflow(by: crop.slices)
        // Flood frontiers store 32-bit indices.
        guard !planeOverflow, !countOverflow, count < Int(UInt32.max) else {
            throw SkullMeshBuildError.invalidVolume
        }

        var flags = [UInt8](repeating: 0, count: count)
        let lattice = Lattice(columns: crop.columns, rows: crop.rows, slices: crop.slices)
        var report = Report()
        let finalBounds = try withoutActuallyEscaping(isCancelled) { isCancelled in
            try flags.withUnsafeMutableBufferPointer { buffer -> VoxelBounds? in
                guard let base = buffer.baseAddress else { return nil }
                let work = SolidWork(flags: base, lattice: lattice, parallelism: parallelism, isCancelled: isCancelled)
                try work.markVirtual(crop: crop, columns: columns, rows: rows, slices: slices)
                for source in [mask] + options.unionMasks {
                    report.sourceVoxelCount += try work.paint(source, bit: Bit.segment, crop: crop)
                }
                guard report.sourceVoxelCount > 0 else { throw SkullMeshBuildError.emptySurface }
                var sealingCount = 0
                for source in options.sealingMasks {
                    sealingCount += try work.paint(source, bit: Bit.sealing, crop: crop)
                }
                for source in options.carveMasks {
                    _ = try work.paint(source, bit: Bit.carve, crop: crop)
                }
                stageObserver?("prepare.paint")

                // Detection pass: the cavities a larger closing encloses,
                // joined after the real closing's own fill.
                var detected: [UInt8]?
                if let detectionWindow {
                    report.ranCavityDetection = true
                    detected = try work.detectCavitiesEnclosed(
                        by: detectionWindow, hasSealingMasks: sealingCount > 0, spacing: spacing,
                        airGuard: airGuard, crop: crop,
                        minimumVoxels: options.cavityDetectionMinimumVolume
                            / (spacing.column * spacing.row * spacing.slice),
                        isCancelled: isCancelled
                    )
                    stageObserver?("prepare.detect")
                }

                if !window.isPointwise {
                    try work.markWithinRadius(
                        window, sites: Bit.segment | Bit.sealing, sitesHaveBits: true,
                        target: Bit.closed, setsTarget: true
                    )
                    if sealingCount > 0 {
                        try work.markWithinRadius(
                            window, sites: Bit.segment, sitesHaveBits: true,
                            target: Bit.nearSegment, setsTarget: true
                        )
                    }
                    // Erosion of the dilation: clear every voxel within the
                    // radius of one the dilation did not reach.
                    try work.markWithinRadius(
                        window, sites: Bit.closed, sitesHaveBits: false,
                        target: Bit.closed, setsTarget: false
                    )
                    stageObserver?("prepare.close")
                    if let airGuard {
                        let excluded = try work.excludeAirFromClosing(airGuard, crop: crop)
                        report.airExcludedFromClosingCount = excluded.air
                        report.belowFloorExcludedFromClosingCount = excluded.belowFloor
                        stageObserver?("prepare.air")
                    }
                }
                report.addedByClosing = try work.seedSolid(nearSegmentFromClosing: sealingCount == 0)

                if options.fillEnclosedCavities {
                    try work.markOutside(walls: Bit.closed)
                    let cavityAir = airGuard.map { guardian in
                        CavityAirLimit(
                            airGuard: guardian,
                            crop: crop,
                            minimumVoxels: guardian.minimumCavityVolume
                                / (spacing.column * spacing.row * spacing.slice)
                        )
                    }
                    let filled = try work.fillCavitiesTouchingSolid(airLimit: cavityAir)
                    report.filledCavityCount = filled.cavities
                    report.filledCavityVoxelCount = filled.voxels
                    report.sealingCavityCount = filled.skipped
                    report.unfilledAirCavityCount = filled.airCavities
                    report.unfilledAirCavityVoxelCount = filled.airVoxels
                }
                stageObserver?("prepare.fill")
                // Detected marrow the real fill left empty joins as segment,
                // so the bridge peel below never takes it off again.
                if var scratch = detected {
                    detected = nil
                    let joined = try work.joinDetectedCavities(&scratch)
                    report.filledCavityVoxelCount += joined.voxels
                    report.filledCavityCount += joined.cavities
                    stageObserver?("prepare.join")
                }
                switch options.closingBridges {
                case .kept:
                    break
                case .removed:
                    report.sealingOnlyBridgeCount = try work.removeClosingBridges()
                case .removedKeepingTopology:
                    let peeled = try work.peelClosingBridgesKeepingTopology()
                    report.sealingOnlyBridgeCount = peeled.count
                        - (try work.thickenSeals(peeled: peeled, steps: options.sealMarginVoxels))
                }
                report.addedByClosing -= report.sealingOnlyBridgeCount
                stageObserver?("prepare.peel")
                let carved = try work.carveAndReset()
                report.carvedVoxelCount = carved.voxels
                report.addedByClosing -= carved.bridges
                if options.fillEnclosedCavities && options.refillAfterCarving {
                    try work.markOutside(walls: Bit.solid)
                    let refilled = try work.fillEnclosedBackground()
                    report.refilledCavityCount = refilled.cavities
                    report.refilledVoxelCount = refilled.voxels
                    try work.clear(Bit.outside | Bit.nearSegment)
                }
                stageObserver?("prepare.carve")

                let voxelVolume = spacing.column * spacing.row * spacing.slice
                let filtered = try work.filterComponents(connectivity: options.componentConnectivity) { largest in
                    max(
                        options.minimumComponentVolume / voxelVolume,
                        options.minimumComponentFractionOfLargest * Double(largest)
                    )
                }
                report.removedComponentCount = filtered.removedComponents
                report.removedComponentVoxelCount = filtered.removedVoxels
                report.finalComponentCount = filtered.keptComponents
                report.finalVoxelCount = filtered.keptVoxels
                stageObserver?("prepare.filter")
                return try work.solidBounds()
            }
        }
        guard let finalBounds, report.finalVoxelCount > 0 else {
            throw SkullMeshBuildError.emptySurface
        }

        // Keep one empty voxel around the solid; the padding guarantees the
        // crop holds it.
        let output = SourceVoxelCrop(
            minimumX: crop.minimumX + finalBounds.minimumX - 1,
            minimumY: crop.minimumY + finalBounds.minimumY - 1,
            minimumZ: crop.minimumZ + finalBounds.minimumZ - 1,
            columns: finalBounds.maximumX - finalBounds.minimumX + 3,
            rows: finalBounds.maximumY - finalBounds.minimumY + 3,
            slices: finalBounds.maximumZ - finalBounds.minimumZ + 3
        )
        var values = [UInt8](repeating: 0, count: output.voxelCount)
        values.withUnsafeMutableBufferPointer { target in
            flags.withUnsafeBufferPointer { source in
                for z in 0..<output.slices {
                    for y in 0..<output.rows {
                        let from = crop.localIndex(
                            x: output.minimumX, y: output.minimumY + y, z: output.minimumZ + z
                        )
                        let to = (z * output.rows + y) * output.columns
                        for x in 0..<output.columns {
                            target[to + x] = (source[from + x] & Bit.solid) >> 6
                        }
                    }
                }
            }
        }
        let grid = SolidVoxelGrid(
            crop: output,
            values: values,
            spacing: spacing,
            sourceColumns: columns,
            sourceRows: rows,
            sourceSlices: slices
        )
        return (grid, report)
    }
}

// MARK: - Label-grid occupancy

extension SegmentSolidPreparation {
    struct OccupancyOptions: Sendable, Equatable {
        /// Outside cells the extractor could not reach from the border become
        /// inside, so no sealed void shell is meshed even where label-grid
        /// sampling closed a channel the source grid left open.
        var fillsEnclosedBackground = true
        /// Cubic millimetres. An enclosed outside piece larger than this is
        /// left empty, so a cavity the air guard kept open on the source
        /// grid is not filled here.
        var maximumFilledBackgroundVolume: Double = .infinity
        /// Cubic millimetres of label cells. An inside piece, connected the
        /// way the extractor's Kuhn tetrahedra connect samples, is cleared
        /// when it is below `max(minimumComponentVolume,
        /// minimumComponentFractionOfLargest × largest piece)`.
        var minimumComponentVolume: Double = 0
        var minimumComponentFractionOfLargest: Double = 0
    }

    /// The learned labels behind a prepared solid, for sub-voxel surface
    /// placement: the segmentation (labels and the blended logits' soft
    /// margins) and the retained labels whose union is the solid wherever
    /// preparation did not change it.
    struct SoftLabelEvidence: Sendable {
        var segmentation: DentalSegmentation
        var insideLabels: Set<UInt8>
    }

    struct LabelGridOccupancy: Sendable, Equatable {
        var grid: OccupancyGrid
        /// Label-grid (right, anterior, superior) index of sample (0, 0, 0).
        var labelIndexOrigin: SIMD3<Int>
        /// Cells no source voxel maps to, which took the nearest voxel's value.
        var pullSampledCellCount = 0
        /// Cells strictly between 0 and 255, counted after softening: the
        /// soft-margin cells (all but saturated ones) and the cells left
        /// partly inside by closing, cavity filling or carving, which do not
        /// follow label-cell boundaries.
        var fractionalCellCount = 0
        var filledBackgroundCellCount = 0
        /// Enclosed outside pieces filled.
        var filledBackgroundCount = 0
        /// Enclosed outside pieces above `maximumFilledBackgroundVolume`.
        var keptEnclosedBackgroundCount = 0
        var removedComponentCount = 0
        var removedComponentCellCount = 0
        /// Boundary cells whose value came from the soft margins.
        var softCellCount = 0
    }

    /// Accumulates the prepared solid into the model label cells its source
    /// voxels map to, the same nearest-cell map `DentalSourceLabelMapping`
    /// uses to make masks. Each value is round(255 × inside / total), so a
    /// cell nothing changed is exactly its learned 0 or 255, while closing,
    /// cavity filling and carving, which do not follow label-cell
    /// boundaries, leave fractions that move the surface within a cell.
    ///
    /// Extracting on the label grid matters because masks are nearest-cell
    /// lookups: the ridges in a source-grid surface sit at label spacing, so
    /// no smoothing tuned to source voxels removes them.
    ///
    /// A cell no source voxel reaches (the model grid finer than the source
    /// on some axis) takes the value of the source voxel nearest its centre,
    /// so it leaves no hole. The grid covers the occupied cells with one
    /// empty cell around them; x runs right, y anterior, z superior, and the
    /// transform maps cell centres into the scene frame.
    ///
    /// With `softEvidence`, cells on the surface take their value from the
    /// learned logits instead of 0 or 255 (see `softenLearnedBoundary`), so
    /// the surface follows the model's own sub-voxel class boundary rather
    /// than the label-cell faces. Inside and outside never change, so the
    /// topology is exactly that of the hard occupancy.
    static func labelGridOccupancy(
        of solid: SolidVoxelGrid,
        segmentationGeometry geometry: DentalSegmentationGeometry,
        volume: DICOMVolume,
        options: OccupancyOptions = OccupancyOptions(),
        softEvidence: SoftLabelEvidence? = nil,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> OccupancyGrid {
        try labelGridOccupancyDetails(
            of: solid,
            segmentationGeometry: geometry,
            volume: volume,
            options: options,
            softEvidence: softEvidence,
            isCancelled: isCancelled
        ).grid
    }

    /// `labelGridOccupancy` with its counts. Passes over source rows and
    /// label cells split across cores as `parallelism` allows, with the same
    /// result as one core; `stageObserver` hears each step as it finishes.
    static func labelGridOccupancyDetails(
        of solid: SolidVoxelGrid,
        segmentationGeometry geometry: DentalSegmentationGeometry,
        volume: DICOMVolume,
        options: OccupancyOptions = OccupancyOptions(),
        softEvidence: SoftLabelEvidence? = nil,
        parallelism: Parallelism = .automatic,
        stageObserver: ((String) -> Void)? = nil,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> LabelGridOccupancy {
        let mapping = try DentalSourceLabelMapping(segmentationGeometry: geometry, volume: volume)
        let spacing = volume.info.spacing
        let fraction = options.minimumComponentFractionOfLargest
        guard solid.sourceColumns == volume.columns,
              solid.sourceRows == volume.rows,
              solid.sourceSlices == volume.slices,
              solid.spacing == spacing,
              solid.values.count == solid.crop.voxelCount,
              options.minimumComponentVolume.isFinite, options.minimumComponentVolume >= 0,
              !options.maximumFilledBackgroundVolume.isNaN, options.maximumFilledBackgroundVolume >= 0,
              fraction.isFinite, fraction >= 0, fraction <= 1
        else { throw SkullMeshBuildError.invalidVolume }

        let walk = LabelGridWalk(geometry: geometry, spacing: spacing, bounds: mapping.bounds)
        let crop = solid.crop
        let bounds = mapping.bounds

        // Occupied label cells. Each source slice is walked on its own, so
        // slices split across cores.
        var low = SIMD3<Int32>(repeating: .max)
        var high = SIMD3<Int32>(repeating: .min)
        if let xRange = closedRange(max(crop.minimumX, bounds.minimumX), min(crop.maximumX, bounds.maximumX)),
           let yRange = closedRange(max(crop.minimumY, bounds.minimumY), min(crop.maximumY, bounds.maximumY)),
           let zRange = closedRange(max(crop.minimumZ, bounds.minimumZ), min(crop.maximumZ, bounds.maximumZ)) {
            let box = try solid.values.withUnsafeBufferPointer { buffer in
                nonisolated(unsafe) let values = buffer
                return try parallelism.throwingReduceOverChunks(
                    zRange.count, minimumChunk: max(1, parallelism.minimumChunk / max(xRange.count * yRange.count, 1)),
                    initial: (low: low, high: high),
                    combine: { (pointwiseMin($0.low, $1.low), pointwiseMax($0.high, $1.high)) }
                ) { chunk in
                    var low = SIMD3<Int32>(repeating: .max)
                    var high = SIMD3<Int32>(repeating: .min)
                    let slices = (zRange.lowerBound + chunk.lowerBound)...(zRange.lowerBound + chunk.upperBound - 1)
                    try walk.forEachRow(x: xRange, y: yRange, z: slices, isCancelled: isCancelled) { y, z, cells in
                        let row = crop.localIndex(x: xRange.lowerBound, y: y, z: z)
                        for offset in 0..<xRange.count where values[row + offset] != 0 {
                            let cell = cells[offset]
                            guard cell.x >= 0 else { continue }
                            low = low.replacing(with: cell, where: cell .< low)
                            high = high.replacing(with: cell, where: cell .> high)
                        }
                    }
                    return (low, high)
                }
            }
            low = box.low
            high = box.high
        }
        guard low.x <= high.x else { throw SkullMeshBuildError.emptySurface }

        // Two empty cells of margin: a pulled cell next to the occupied box
        // can take a solid voxel's value, the outer one cannot.
        let regionLow = SIMD3<Int>(truncatingIfNeeded: low) &- 2
        let regionHigh = SIMD3<Int>(truncatingIfNeeded: high) &+ 2
        let region = regionHigh &- regionLow &+ 1
        let (regionPlane, planeOverflow) = region.x.multipliedReportingOverflow(by: region.y)
        let (regionCount, countOverflow) = regionPlane.multipliedReportingOverflow(by: region.z)
        guard !planeOverflow, !countOverflow, regionCount < Int(UInt32.max) else {
            throw SkullMeshBuildError.invalidVolume
        }

        let affine = LabelToSourceAffine(geometry: geometry, spacing: spacing)
        var total = [UInt16](repeating: 0, count: regionCount)
        var inside = [UInt16](repeating: 0, count: regionCount)

        // Source voxels whose cells can fall in the region.
        var sourceLow = SIMD3<Double>(repeating: .greatestFiniteMagnitude)
        var sourceHigh = SIMD3<Double>(repeating: -.greatestFiniteMagnitude)
        for corner in 0..<8 {
            let label = SIMD3<Double>(
                corner & 1 == 0 ? Double(regionLow.x) - 0.5 : Double(regionHigh.x) + 0.5,
                corner & 2 == 0 ? Double(regionLow.y) - 0.5 : Double(regionHigh.y) + 0.5,
                corner & 4 == 0 ? Double(regionLow.z) - 0.5 : Double(regionHigh.z) + 0.5
            )
            let source = affine.source(label)
            sourceLow = pointwiseMin(sourceLow, source)
            sourceHigh = pointwiseMax(sourceHigh, source)
        }
        // Padding in label cells can reach far beyond a very fine source
        // grid. Clip in floating point before converting either endpoint.
        func sourceRange(_ low: Double, _ high: Double, minimum: Int, maximum: Int) -> ClosedRange<Int>? {
            guard !low.isNaN, !high.isNaN else { return nil }
            let lower = max(low.rounded(.down) - 1, Double(minimum))
            let upper = min(high.rounded(.up) + 1, Double(maximum))
            guard lower <= upper else { return nil }
            return Int(lower)...Int(upper)
        }
        if let xRange = sourceRange(sourceLow.x, sourceHigh.x, minimum: bounds.minimumX, maximum: bounds.maximumX),
           let yRange = sourceRange(sourceLow.y, sourceHigh.y, minimum: bounds.minimumY, maximum: bounds.maximumY),
           let zRange = sourceRange(sourceLow.z, sourceHigh.z, minimum: bounds.minimumZ, maximum: bounds.maximumZ) {
            try total.withUnsafeMutableBufferPointer { totalBuffer in
                try inside.withUnsafeMutableBufferPointer { insideBuffer in
                    try solid.values.withUnsafeBufferPointer { valuesBuffer in
                        nonisolated(unsafe) let total = totalBuffer
                        nonisolated(unsafe) let inside = insideBuffer
                        nonisolated(unsafe) let values = valuesBuffer
                        let low32 = SIMD3<Int32>(truncatingIfNeeded: regionLow)
                        let extent = SIMD3<UInt32>(truncatingIfNeeded: region)
                        @Sendable func accumulate(_ slices: ClosedRange<Int>) throws {
                            try walk.forEachRow(x: xRange, y: yRange, z: slices, isCancelled: isCancelled) { y, z, cells in
                                let rowInCrop = y >= crop.minimumY && y <= crop.maximumY
                                    && z >= crop.minimumZ && z <= crop.maximumZ
                                let cropRow = rowInCrop ? crop.localIndex(x: crop.minimumX, y: y, z: z) : 0
                                for offset in 0..<xRange.count {
                                    let cell = cells[offset]
                                    guard cell.x >= 0 else { continue }
                                    let local = SIMD3<UInt32>(truncatingIfNeeded: cell &- low32)
                                    guard local.x < extent.x, local.y < extent.y, local.z < extent.z else { continue }
                                    let index = (Int(local.z) * region.y + Int(local.y)) * region.x + Int(local.x)
                                    guard total[index] < .max else { throw SkullMeshBuildError.invalidVolume }
                                    total[index] += 1
                                    let x = xRange.lowerBound + offset
                                    if rowInCrop, x >= crop.minimumX, x <= crop.maximumX,
                                       values[cropRow + x - crop.minimumX] != 0 {
                                        inside[index] += 1
                                    }
                                }
                            }
                        }
                        // On an axial grid every source slice falls in one
                        // label plane, so runs of slices that share a plane
                        // go to the same core and no two cores count into
                        // the same cell. Other grids are walked on one core.
                        let runs = walk.isAxial ? walk.superiorRuns(of: zRange) : [zRange]
                        let perRun = max(1, parallelism.minimumChunk / max(xRange.count * yRange.count, 1))
                        try parallelism.throwingReduceOverChunks(
                            runs.count, minimumChunk: max(1, perRun / 2), initial: (), combine: { _, _ in () }
                        ) { chunk in
                            try accumulate(runs[chunk.lowerBound].lowerBound...runs[chunk.upperBound - 1].upperBound)
                        }
                    }
                }
            }
        }
        stageObserver?("occupancy.accumulate")

        var cells = [UInt8](repeating: 0, count: regionCount)
        var result = LabelGridOccupancy(
            grid: OccupancyGrid(columns: 0, rows: 0, slices: 0, values: []),
            labelIndexOrigin: regionLow
        )
        let gridCount = SIMD3(geometry.rightCount, geometry.anteriorCount, geometry.superiorCount)
        if isCancelled() { throw CancellationError() }
        // The pass below reads each cell's inside count once and overwrites
        // it in place with whether the cell is pure, so from here on the
        // buffer is the purity map that `softenLearnedBoundary` takes.
        var pure = inside
        inside = []
        result.pullSampledCellCount = total.withUnsafeBufferPointer { totalBuffer in
            pure.withUnsafeMutableBufferPointer { pureBuffer in
                cells.withUnsafeMutableBufferPointer { cellBuffer in
                    nonisolated(unsafe) let total = totalBuffer
                    nonisolated(unsafe) let pure = pureBuffer
                    nonisolated(unsafe) let cells = cellBuffer
                    return parallelism.reduceOverChunks(
                        region.z, minimumChunk: max(1, parallelism.minimumChunk / max(regionPlane, 1)),
                        initial: 0, combine: +
                    ) { planes in
                        var pulled = 0
                        for z in planes {
                            for y in 0..<region.y {
                                for x in 0..<region.x {
                                    let index = (z * region.y + y) * region.x + x
                                    let label = regionLow &+ SIMD3(x, y, z)
                                    // The outer layer stays empty so the surface
                                    // closes inside the grid, as do cells beyond
                                    // the learned field.
                                    guard x > 0, y > 0, z > 0,
                                          x < region.x - 1, y < region.y - 1, z < region.z - 1,
                                          all(label .>= 0), all(label .< gridCount) else {
                                        pure[index] = 0
                                        continue
                                    }
                                    let count = Int(total[index])
                                    if count > 0 {
                                        // Still the cell's inside count here.
                                        let occupied = Int(pure[index])
                                        cells[index] = UInt8((255 * occupied + count / 2) / count)
                                        // Pure: every source voxel agrees, so
                                        // the cell is wholly in or out.
                                        pure[index] = occupied == 0 || occupied == count ? 1 : 0
                                    } else {
                                        pulled += 1
                                        let source = affine.source(SIMD3<Double>(label)).rounded(.toNearestOrAwayFromZero)
                                        if source.x >= Double(crop.minimumX), source.x <= Double(crop.maximumX),
                                           source.y >= Double(crop.minimumY), source.y <= Double(crop.maximumY),
                                           source.z >= Double(crop.minimumZ), source.z <= Double(crop.maximumZ),
                                           solid.contains(x: Int(source.x), y: Int(source.y), z: Int(source.z)) {
                                            cells[index] = 255
                                        }
                                        pure[index] = 1
                                    }
                                }
                            }
                        }
                        return pulled
                    }
                }
            }
        }
        total = []
        stageObserver?("occupancy.cells")

        let cleanup = OccupancyCleanup(dimensions: region)
        let cellVolume = geometry.rightSpacing * geometry.anteriorSpacing * geometry.superiorSpacing
        if options.fillsEnclosedBackground {
            let filled = try cleanup.fillEnclosedBackground(
                &cells,
                maximumCells: options.maximumFilledBackgroundVolume / cellVolume,
                isCancelled: isCancelled
            )
            result.filledBackgroundCellCount = filled.cells
            result.filledBackgroundCount = filled.filledComponents
            result.keptEnclosedBackgroundCount = filled.keptComponents
        }
        if options.minimumComponentVolume > 0 || fraction > 0 {
            let removed = try cleanup.removeSmallComponents(&cells, isCancelled: isCancelled) { largest in
                max(options.minimumComponentVolume / cellVolume, fraction * Double(largest))
            }
            result.removedComponentCount = removed.components
            result.removedComponentCellCount = removed.cells
        }
        stageObserver?("occupancy.cleanup")
        if let softEvidence, softEvidence.segmentation.geometry == geometry,
           let margins = softEvidence.segmentation.softMargins {
            result.softCellCount = try softenLearnedBoundary(
                cells: &cells,
                pure: &pure,
                region: region,
                regionLow: regionLow,
                evidence: softEvidence,
                margins: margins,
                parallelism: parallelism,
                isCancelled: isCancelled
            )
            stageObserver?("occupancy.soften")
        }
        pure = []

        // Crop to the inside cells and one cell around them.
        let planesPerChunk = max(1, parallelism.minimumChunk / max(regionPlane, 1))
        let insideBox = cells.withUnsafeBufferPointer { cellBuffer in
            nonisolated(unsafe) let cells = cellBuffer
            return parallelism.reduceOverChunks(
                region.z, minimumChunk: planesPerChunk,
                initial: (low: SIMD3<Int>(repeating: .max), high: SIMD3<Int>(repeating: .min)),
                combine: { (pointwiseMin($0.low, $1.low), pointwiseMax($0.high, $1.high)) }
            ) { planes in
                var low = SIMD3<Int>(repeating: .max)
                var high = SIMD3<Int>(repeating: .min)
                for z in planes {
                    for y in 0..<region.y {
                        let row = (z * region.y + y) * region.x
                        for x in 0..<region.x where cells[row + x] > 127 {
                            low = pointwiseMin(low, SIMD3(x, y, z))
                            high = pointwiseMax(high, SIMD3(x, y, z))
                        }
                    }
                }
                return (low, high)
            }
        }
        let insideLow = insideBox.low, insideHigh = insideBox.high
        guard insideLow.x <= insideHigh.x else { throw SkullMeshBuildError.emptySurface }
        let start = insideLow &- 1
        let size = insideHigh &- insideLow &+ 3
        var values = [UInt8](repeating: 0, count: size.x * size.y * size.z)
        result.fractionalCellCount = cells.withUnsafeBufferPointer { cellBuffer in
            values.withUnsafeMutableBufferPointer { valueBuffer in
                nonisolated(unsafe) let cells = cellBuffer
                nonisolated(unsafe) let values = valueBuffer
                return parallelism.reduceOverChunks(
                    size.z, minimumChunk: max(1, parallelism.minimumChunk / max(size.x * size.y, 1)),
                    initial: 0, combine: +
                ) { planes in
                    var fractional = 0
                    for z in planes {
                        for y in 0..<size.y {
                            let from = ((start.z + z) * region.y + start.y + y) * region.x + start.x
                            let to = (z * size.y + y) * size.x
                            for x in 0..<size.x {
                                let value = cells[from + x]
                                values[to + x] = value
                                if value != 0, value != 255 { fractional += 1 }
                            }
                        }
                    }
                    return fractional
                }
            }
        }
        stageObserver?("occupancy.crop")

        let originLabel = regionLow &+ start
        result.labelIndexOrigin = originLabel
        let meshFrame = MeshFrame(volume: volume)
        let origin = meshFrame.position(source: affine.source(SIMD3<Double>(originLabel)))
        result.grid = OccupancyGrid(
            columns: size.x,
            rows: size.y,
            slices: size.z,
            values: values,
            transform: GridToMeshTransform(
                xAxis: meshFrame.direction(source: affine.sourceStep.right),
                yAxis: meshFrame.direction(source: affine.sourceStep.anterior),
                zAxis: meshFrame.direction(source: affine.sourceStep.superior),
                origin: origin
            )
        )
        return result
    }

    private static func closedRange(_ lower: Int, _ upper: Int) -> ClosedRange<Int>? {
        lower <= upper ? lower...upper : nil
    }

    /// Places surface cells by the learned logits instead of on cell faces.
    ///
    /// The blended DentalSegmentator logits are what nnU-Net resamples
    /// linearly before taking the argmax, so its class boundary between two
    /// neighbouring cells lies where the interpolated logit difference
    /// changes sign. A surface cell inside the solid whose runner-up class is
    /// outside it takes 128 + 127 × margin / 8, and an outside cell whose
    /// runner-up is inside takes 127 − 127 × margin / 8 (margins in logits,
    /// capped at the 8-logit saturation that stored margins use). Marching
    /// tetrahedra then puts the crossing between two such cells at
    /// margin_in / (margin_in + margin_out) of the step, the same place.
    /// Saturated cells keep 0 or 255, which is the capped margin.
    ///
    /// Only learned evidence is softened. A cell qualifies when all its
    /// source voxels agree (`pure`) and its value equals its own label's
    /// membership in `insideLabels`, so a cell a closing bridge, a fill, a
    /// carve or a cleanup changed keeps its hard value. A surface cell stays
    /// hard as well whenever a neighbour across the surface does not
    /// qualify, so the surface next to changed cells is exactly the hard
    /// one. Its margin must also describe the boundary it sits on: every
    /// neighbour across the surface has to belong to the cell's runner-up
    /// class. A jaw cell whose runner-up is a nearby root
    /// but which faces soft tissue keeps 255, because its margin says
    /// nothing about the bone's edge against that tissue. Values never
    /// cross 127.5, so inside and outside are unchanged. `pure` is
    /// overwritten. Returns the cells softened.
    private static func softenLearnedBoundary(
        cells: inout [UInt8],
        pure: inout [UInt16],
        region: SIMD3<Int>,
        regionLow: SIMD3<Int>,
        evidence: SoftLabelEvidence,
        margins: DentalSoftMargins,
        parallelism: Parallelism = .automatic,
        isCancelled: @Sendable () -> Bool
    ) throws -> Int {
        let geometry = evidence.segmentation.geometry
        let labels = evidence.segmentation.labels
        // The extractor's Kuhn-tetrahedron neighbours, in the region and in
        // the label grid (both run right, anterior, superior).
        let steps: [SIMD3<Int>] = [
            SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1), SIMD3(1, 1, 0),
            SIMD3(1, 0, 1), SIMD3(0, 1, 1), SIMD3(1, 1, 1)
        ]
        let neighbours: [(cell: Int, label: Int)] = (steps + steps.map { 0 &- $0 }).map { step in
            (
                (step.z * region.y + step.y) * region.x + step.x,
                (step.z * geometry.anteriorCount + step.y) * geometry.rightCount + step.x
            )
        }
        var insideLabel = [Bool](repeating: false, count: 256)
        var insideClass = [Bool](repeating: false, count: 8)
        for label in evidence.insideLabels {
            insideLabel[Int(label)] = true
            if let sourceClass = DentalSoftMargins.sourceClass(forRetainedLabel: label) {
                insideClass[Int(sourceClass)] = true
            }
        }
        @Sendable @inline(__always)
        func labelIndex(_ x: Int, _ y: Int, _ z: Int) -> Int {
            geometry.linearIndex(superior: regionLow.z + z, anterior: regionLow.y + y, right: regionLow.x + x)
        }
        let insideLabels = insideLabel
        let insideClasses = insideClass
        let interiorPlanes = max(region.z - 2, 0)
        let planesPerChunk = max(1, parallelism.minimumChunk / max(region.x * region.y, 1))

        // Qualifying cells. The caller left the outer layer and cells beyond
        // the learned field impure. Each plane only reads and writes itself.
        if isCancelled() { throw CancellationError() }
        cells.withUnsafeBufferPointer { cellBuffer in
            pure.withUnsafeMutableBufferPointer { pureBuffer in
                nonisolated(unsafe) let cells = cellBuffer
                nonisolated(unsafe) let pure = pureBuffer
                parallelism.forEachChunk(interiorPlanes, minimumChunk: planesPerChunk) { planes in
                    for z in (1 + planes.lowerBound)..<(1 + planes.upperBound) {
                        for y in 1..<(region.y - 1) {
                            let row = (z * region.y + y) * region.x
                            for x in 1..<(region.x - 1) where pure[row + x] != 0 {
                                let value = cells[row + x]
                                let label = labels[labelIndex(x, y, z)]
                                if (value != 0 && value != 255) || (value == 255) != insideLabels[Int(label)] {
                                    pure[row + x] = 0
                                }
                            }
                        }
                    }
                }
            }
        }
        // A voxel the label cleanup changed after inference has no usable
        // margin.
        let plane = geometry.rightCount * geometry.anteriorCount
        margins.forEachInvalidIndex { index in
            let superior = index / plane
            let anterior = (index - superior * plane) / geometry.rightCount
            let right = index - superior * plane - anterior * geometry.rightCount
            let local = SIMD3(right, anterior, superior) &- regionLow
            guard all(local .>= 0), all(local .< region) else { return }
            pure[(local.z * region.y + local.y) * region.x + local.x] = 0
        }

        // A softened cell never crosses 127.5 and `pure` no longer changes,
        // so every cell reads the same neighbours in any order. Odd planes
        // go first and even planes second, so no plane is read while another
        // core writes it.
        if isCancelled() { throw CancellationError() }
        let softened = cells.withUnsafeMutableBufferPointer { cellBuffer in
            pure.withUnsafeBufferPointer { pureBuffer in
                nonisolated(unsafe) let cells = cellBuffer
                nonisolated(unsafe) let pure = pureBuffer
                @Sendable func soften(plane z: Int) -> Int {
                    var softened = 0
                    for y in 1..<(region.y - 1) {
                        let row = (z * region.y + y) * region.x
                        for x in 1..<(region.x - 1) where pure[row + x] != 0 {
                            let index = row + x
                            let isInside = cells[index] > 127
                            var crossesSurface = false
                            var blocked = false
                            for neighbour in neighbours where (cells[index + neighbour.cell] > 127) != isInside {
                                crossesSurface = true
                                if pure[index + neighbour.cell] == 0 {
                                    blocked = true
                                    break
                                }
                            }
                            guard crossesSurface, !blocked else { continue }
                            let learned = labelIndex(x, y, z)
                            guard let own = DentalSoftMargins.sourceClass(forRetainedLabel: labels[learned]),
                                  case let .margin(winner, runnerUp, code) = margins.sample(at: learned),
                                  winner == own, insideClasses[Int(runnerUp)] != isInside
                            else { continue }
                            // Pure neighbours lie inside the learned field.
                            var facesRunnerUp = true
                            for neighbour in neighbours where (cells[index + neighbour.cell] > 127) != isInside {
                                if DentalSoftMargins.sourceClass(forRetainedLabel: labels[learned + neighbour.label]) != runnerUp {
                                    facesRunnerUp = false
                                    break
                                }
                            }
                            guard facesRunnerUp else { continue }
                            let step = UInt8((127 * Int(code) + 127) / 255)
                            cells[index] = isInside ? 128 + step : 127 - step
                            softened += 1
                        }
                    }
                    return softened
                }
                var softened = 0
                for parity in 0..<2 {
                    // Interior planes 1, 3, 5, … then 2, 4, 6, ….
                    let count = (interiorPlanes + 1 - parity) / 2
                    softened += parallelism.reduceOverChunks(
                        count, minimumChunk: planesPerChunk, initial: 0, combine: +
                    ) { slots in
                        var softened = 0
                        for slot in slots { softened += soften(plane: 1 + parity + 2 * slot) }
                        return softened
                    }
                }
                return softened
            }
        }
        if isCancelled() { throw CancellationError() }
        return softened
    }
}

// MARK: - Source-grid work

private enum Bit {
    /// S: the mask and union masks.
    static let segment: UInt8 = 1
    /// K: the sealing masks.
    static let sealing: UInt8 = 2
    static let carve: UInt8 = 4
    /// Outside the source volume.
    static let virtual: UInt8 = 8
    /// C: the closed sealed solid; free once cavities are filled.
    static let closed: UInt8 = 16
    /// Within the closing radius of S; reused as a flood's visited mark.
    static let nearSegment: UInt8 = 32
    /// P: the result.
    static let solid: UInt8 = 64
    /// Reached from the crop border; reused as a flood's visited mark.
    static let outside: UInt8 = 128
}

/// The air guard's cavity rule in crop terms.
private struct CavityAirLimit {
    let airGuard: SegmentSolidPreparation.AirGuard
    let crop: SourceVoxelCrop
    let minimumVoxels: Double
}

private struct Lattice {
    let columns: Int
    let rows: Int
    let slices: Int
    var plane: Int { columns * rows }
    var count: Int { columns * rows * slices }
}

/// Squared millimetre offsets `(k × spacing)²` for every whole voxel step `k`
/// within the radius on each axis. Steps beyond that can never bring a voxel
/// within the radius, so a windowed minimum over them is the exact Euclidean
/// distance whenever that distance is within the radius.
private struct RadiusWindow {
    let x: [Float]
    let y: [Float]
    let z: [Float]
    /// Squared radius with a relative tolerance, so a voxel exactly one
    /// radius away counts as inside despite Float rounding.
    let threshold: Float

    init(radius: Double, spacing: VoxelSpacing) {
        let limit = radius * radius * (1 + 1e-5)
        func offsets(_ step: Double) -> [Float] {
            var result: [Float] = [0]
            guard radius > 0 else { return result }
            while true {
                let distance = Double(result.count) * step
                guard distance * distance <= limit else { break }
                result.append(Float(distance * distance))
            }
            return result
        }
        x = offsets(spacing.column)
        y = offsets(spacing.row)
        z = offsets(spacing.slice)
        threshold = Float(limit)
    }

    var reachX: Int { x.count - 1 }
    var reachY: Int { y.count - 1 }
    var reachZ: Int { z.count - 1 }
    /// No neighbour lies within the radius: closing changes nothing.
    var isPointwise: Bool { reachX == 0 && reachY == 0 && reachZ == 0 }
}

/// The byte-per-voxel working grid of `prepare`. Every flood keeps to voxels
/// at least one layer inside the crop: the outer layer is marked outside
/// first and never queued, so neighbour offsets need no bounds checks.
private struct SolidWork {
    let flags: UnsafeMutablePointer<UInt8>
    let lattice: Lattice
    let parallelism: SegmentSolidPreparation.Parallelism
    let isCancelled: @Sendable () -> Bool

    init(
        flags: UnsafeMutablePointer<UInt8>,
        lattice: Lattice,
        parallelism: SegmentSolidPreparation.Parallelism,
        isCancelled: @escaping @Sendable () -> Bool
    ) {
        self.flags = flags
        self.lattice = lattice
        self.parallelism = parallelism
        self.isCancelled = isCancelled
    }

    func checkCancellation() throws {
        if isCancelled() { throw CancellationError() }
    }

    func markVirtual(crop: SourceVoxelCrop, columns: Int, rows: Int, slices: Int) throws {
        let first = min(max(-crop.minimumX, 0), lattice.columns)
        let end = max(min(columns - crop.minimumX, lattice.columns), first)
        for z in 0..<lattice.slices {
            try checkCancellation()
            let sourceZ = crop.minimumZ + z
            for y in 0..<lattice.rows {
                let sourceY = crop.minimumY + y
                let row = flags + (z * lattice.rows + y) * lattice.columns
                if sourceZ < 0 || sourceZ >= slices || sourceY < 0 || sourceY >= rows {
                    row.update(repeating: Bit.virtual, count: lattice.columns)
                } else {
                    for x in 0..<first { row[x] = Bit.virtual }
                    for x in end..<lattice.columns { row[x] = Bit.virtual }
                }
            }
        }
    }

    /// ORs `bit` into every cropped voxel of the mask; returns how many
    /// voxels gained it.
    func paint(_ mask: VoxelMask, bit: UInt8, crop: SourceVoxelCrop) throws -> Int {
        let low = max(crop.minimumZ, 0)
        let high = min(crop.maximumZ, mask.slices - 1)
        guard low <= high else { return 0 }
        try checkCancellation()
        let columns = mask.columns
        let plane = mask.voxelsPerSlice
        let lattice = lattice
        nonisolated(unsafe) let flags = flags
        // Each slice writes only its own plane.
        let added = sumOverChunks(high - low + 1, minimumChunk: max(1, voxelChunk / max(plane, 1))) {
            range in
            var added = 0
            for z in (low + range.lowerBound)..<(low + range.upperBound) {
                let sliceBase = (z - crop.minimumZ) * lattice.rows
                mask.forEachSetIndex(inSlice: z) { index in
                    let within = index - z * plane
                    let y = within / columns
                    let x = within - y * columns
                    guard x >= crop.minimumX, x <= crop.maximumX,
                          y >= crop.minimumY, y <= crop.maximumY else { return }
                    let local = (sliceBase + y - crop.minimumY) * lattice.columns + x - crop.minimumX
                    if flags[local] & bit == 0 {
                        flags[local] |= bit
                        added += 1
                    }
                }
            }
            return added
        }
        try checkCancellation()
        return added
    }

    /// Sets (or clears) `target` on every voxel within the window's radius of
    /// a site voxel: one whose `sites` bits are present (or absent).
    ///
    /// Separable windowed minimum of squared distances: rows give the nearest
    /// site per row, columns combine rows, and slices combine planes as they
    /// stream through a ring of `2 × reach + 1` planes. Only a few planes of
    /// Floats are ever held. Each plane's row/column pass reads its flags
    /// before the slice pass rewrites them, so the target may also be a site
    /// bit, as erosion needs.
    func markWithinRadius(
        _ window: RadiusWindow,
        sites: UInt8,
        sitesHaveBits: Bool,
        target: UInt8,
        setsTarget: Bool
    ) throws {
        let columns = lattice.columns
        let rows = lattice.rows
        let slices = lattice.slices
        let plane = lattice.plane
        let reachX = window.reachX
        let reachY = window.reachY
        let reachZ = window.reachZ
        let ringCount = 2 * reachZ + 1
        let far: Float = 1e30
        let threshold = window.threshold

        let ring = UnsafeMutablePointer<Float>.allocate(capacity: ringCount * plane)
        let rowPass = UnsafeMutablePointer<Float>.allocate(capacity: plane)
        let nearest = UnsafeMutablePointer<Float>.allocate(capacity: plane)
        let weights = UnsafeMutablePointer<Float>.allocate(capacity: window.x.count + window.y.count + window.z.count)
        defer {
            ring.deallocate()
            rowPass.deallocate()
            nearest.deallocate()
            weights.deallocate()
        }
        let weightX = weights
        let weightY = weights + window.x.count
        let weightZ = weightY + window.y.count
        for (index, value) in window.x.enumerated() { weightX[index] = value }
        for (index, value) in window.y.enumerated() { weightY[index] = value }
        for (index, value) in window.z.enumerated() { weightZ[index] = value }

        // A voxel is a site when `(flags & sites) ^ flip` is non-zero.
        let flip = sitesHaveBits ? 0 : sites

        // Each plane's rows, and then its voxels, are independent, so they
        // are split across cores; planes still go in order, so the result is
        // the same as one core's.
        nonisolated(unsafe) let grid = flags
        nonisolated(unsafe) let rowDistances = rowPass
        nonisolated(unsafe) let planes = ring
        nonisolated(unsafe) let combined = nearest
        nonisolated(unsafe) let stepsX = weightX
        nonisolated(unsafe) let stepsY = weightY
        nonisolated(unsafe) let stepsZ = weightZ

        func preparePlane(_ z: Int) {
            nonisolated(unsafe) let slice = grid + z * plane
            forEachChunk(rows, minimumChunk: rowChunk(columns: columns)) { range in
                let leftGap = UnsafeMutablePointer<Int>.allocate(capacity: columns)
                defer { leftGap.deallocate() }
                for y in range {
                    let flagRow = slice + y * columns
                    let out = rowDistances + y * columns
                    if reachX == 0 {
                        for x in 0..<columns {
                            out[x] = (flagRow[x] & sites) ^ flip != 0 ? 0 : far
                        }
                        continue
                    }
                    var last = -(1 << 40)
                    for x in 0..<columns {
                        if (flagRow[x] & sites) ^ flip != 0 { last = x }
                        leftGap[x] = x - last
                    }
                    var next = 1 << 40
                    for x in stride(from: columns - 1, through: 0, by: -1) {
                        if (flagRow[x] & sites) ^ flip != 0 { next = x }
                        let gap = min(leftGap[x], next - x)
                        out[x] = gap <= reachX ? stepsX[gap] : far
                    }
                }
            }
            nonisolated(unsafe) let ringPlane = planes + (z % ringCount) * plane
            forEachChunk(rows, minimumChunk: rowChunk(columns: columns)) { range in
                for y in range {
                    let out = ringPlane + y * columns
                    out.update(from: rowDistances + y * columns, count: columns)
                    guard reachY > 0 else { continue }
                    for step in 1...reachY {
                        let weight = stepsY[step]
                        if y - step >= 0 {
                            Self.lowerMinimum(out, rowDistances + (y - step) * columns, weight, columns)
                        }
                        if y + step < rows {
                            Self.lowerMinimum(out, rowDistances + (y + step) * columns, weight, columns)
                        }
                    }
                }
            }
        }

        var prepared = -1
        for z in 0..<slices {
            try checkCancellation()
            while prepared < min(slices - 1, z + reachZ) {
                prepared += 1
                preparePlane(prepared)
            }
            nonisolated(unsafe) let slice = grid + z * plane
            forEachChunk(plane, minimumChunk: voxelChunk) { range in
                let start = range.lowerBound, count = range.count
                let out = combined + start
                out.update(from: planes + (z % ringCount) * plane + start, count: count)
                if reachZ > 0 {
                    for step in 1...reachZ {
                        let weight = stepsZ[step]
                        if z - step >= 0 {
                            Self.lowerMinimum(out, planes + ((z - step) % ringCount) * plane + start, weight, count)
                        }
                        if z + step < slices {
                            Self.lowerMinimum(out, planes + ((z + step) % ringCount) * plane + start, weight, count)
                        }
                    }
                }
                if setsTarget {
                    for index in range {
                        slice[index] |= combined[index] <= threshold ? target : 0
                    }
                } else {
                    for index in range {
                        slice[index] &= combined[index] <= threshold ? ~target : 0xFF
                    }
                }
            }
        }
    }

    func forEachChunk(_ count: Int, minimumChunk: Int, _ body: @Sendable (Range<Int>) -> Void) {
        parallelism.forEachChunk(count, minimumChunk: minimumChunk, body)
    }

    func reduceOverChunks<Value: Sendable>(
        _ count: Int,
        minimumChunk: Int,
        initial: Value,
        combine: (Value, Value) -> Value,
        _ body: @Sendable (Range<Int>) -> Value
    ) -> Value {
        parallelism.reduceOverChunks(count, minimumChunk: minimumChunk, initial: initial, combine: combine, body)
    }

    func sumOverChunks(_ count: Int, minimumChunk: Int, _ body: @Sendable (Range<Int>) -> Int) -> Int {
        parallelism.reduceOverChunks(count, minimumChunk: minimumChunk, initial: 0, combine: +, body)
    }

    /// Voxels, and rows of `columns` voxels, per chunk at least.
    var voxelChunk: Int { parallelism.minimumChunk }

    func rowChunk(columns: Int) -> Int {
        max(1, parallelism.minimumChunk / max(columns, 1))
    }

    /// `out = min(out, other + weight)`, eight lanes at a time.
    @inline(__always)
    private static func lowerMinimum(
        _ out: UnsafeMutablePointer<Float>,
        _ other: UnsafeMutablePointer<Float>,
        _ weight: Float,
        _ count: Int
    ) {
        let lanes = count & ~7
        let weights = SIMD8<Float>(repeating: weight)
        var index = 0
        let outRaw = UnsafeMutableRawPointer(out)
        let otherRaw = UnsafeRawPointer(other)
        while index < lanes {
            let current = outRaw.loadUnaligned(fromByteOffset: index * 4, as: SIMD8<Float>.self)
            let candidate = otherRaw.loadUnaligned(fromByteOffset: index * 4, as: SIMD8<Float>.self) + weights
            outRaw.storeBytes(of: simd_min(current, candidate), toByteOffset: index * 4, as: SIMD8<Float>.self)
            index += 8
        }
        while index < count {
            out[index] = min(out[index], other[index] + weight)
            index += 1
        }
    }

    /// Clears the closing on air voxels outside the masks (and on voxels
    /// below the guard's closing floor), so no bridge adds air and air the
    /// closing would have sealed stays background for the cavity pass.
    /// Returns how many voxels it cleared as air, and how many more only for
    /// reading below the floor. The marrow-detection closing applies the
    /// floor too, so it never finds a cavity through a bridge the closing
    /// itself may not add.
    func excludeAirFromClosing(
        _ airGuard: SegmentSolidPreparation.AirGuard,
        crop: SourceVoxelCrop,
        ignoresAirSpecks: Bool = false
    ) throws -> (air: Int, belowFloor: Int) {
        try checkCancellation()
        let candidate = Bit.closed | Bit.segment | Bit.sealing | Bit.virtual
        let columns = lattice.columns, rows = lattice.rows
        nonisolated(unsafe) let flags = flags
        // Rows are independent: each reads the CT and writes its own flags.
        let excluded = reduceOverChunks(
            rows * lattice.slices, minimumChunk: rowChunk(columns: columns), initial: SIMD2<Int>.zero, combine: &+
        ) { range in
            var excluded = SIMD2<Int>.zero
            for rowIndex in range {
                let z = rowIndex / rows, y = rowIndex - z * rows
                let row = flags + rowIndex * columns
                for x in 0..<columns where row[x] & candidate == Bit.closed {
                    let sourceX = crop.minimumX + x, sourceY = crop.minimumY + y, sourceZ = crop.minimumZ + z
                    let air = ignoresAirSpecks
                        ? airGuard.isAirSpace(x: sourceX, y: sourceY, z: sourceZ)
                        : airGuard.isAir(x: sourceX, y: sourceY, z: sourceZ)
                    if air {
                        row[x] &= ~Bit.closed
                        excluded.x += 1
                    } else if airGuard.isBelowClosingFloor(x: sourceX, y: sourceY, z: sourceZ) {
                        row[x] &= ~Bit.closed
                        excluded.y += 1
                    }
                }
            }
            return excluded
        }
        try checkCancellation()
        return (excluded.x, excluded.y)
    }

    /// Closes S ∪ K with the detection ball in a scratch grid and fills the
    /// enclosed cavities there as `prepare` would (same air rules, except
    /// that air specks do not stop the closing). Returns the scratch grid,
    /// in which the voxels of each filled cavity of at least `minimumVoxels`
    /// are solid and carry the carve bit (unused there); bridges of the
    /// detection closing are closed, so they never join. Costs one more byte
    /// per cropped voxel until `joinDetectedCavities` has run.
    func detectCavitiesEnclosed(
        by window: RadiusWindow,
        hasSealingMasks: Bool,
        spacing: VoxelSpacing,
        airGuard: SegmentSolidPreparation.AirGuard?,
        crop: SourceVoxelCrop,
        minimumVoxels: Double,
        isCancelled: @escaping @Sendable () -> Bool
    ) throws -> [UInt8] {
        let count = lattice.count
        var scratch = [UInt8](repeating: 0, count: count)
        let copied = Bit.segment | Bit.sealing | Bit.virtual
        try scratch.withUnsafeMutableBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return }
            nonisolated(unsafe) let source = flags
            nonisolated(unsafe) let target = base
            forEachChunk(count, minimumChunk: voxelChunk) { range in
                for index in range { target[index] = source[index] & copied }
            }
            let detection = SolidWork(flags: base, lattice: lattice, parallelism: parallelism, isCancelled: isCancelled)
            try detection.markWithinRadius(
                window, sites: Bit.segment | Bit.sealing, sitesHaveBits: true, target: Bit.closed, setsTarget: true
            )
            if hasSealingMasks {
                try detection.markWithinRadius(
                    window, sites: Bit.segment, sitesHaveBits: true, target: Bit.nearSegment, setsTarget: true
                )
            }
            try detection.markWithinRadius(
                window, sites: Bit.closed, sitesHaveBits: false, target: Bit.closed, setsTarget: false
            )
            if let airGuard {
                _ = try detection.excludeAirFromClosing(airGuard, crop: crop, ignoresAirSpecks: true)
            }
            _ = try detection.seedSolid(nearSegmentFromClosing: !hasSealingMasks)
            try detection.markOutside(walls: Bit.closed)
            let cavityAir = airGuard.map { guardian in
                CavityAirLimit(
                    airGuard: guardian,
                    crop: crop,
                    minimumVoxels: guardian.minimumCavityVolume / (spacing.column * spacing.row * spacing.slice)
                )
            }
            _ = try detection.fillCavitiesTouchingSolid(airLimit: cavityAir)
            // Filled cavity voxels are solid, outside (the fill's visited
            // mark) and not closed. Mark each detected cavity piece with the
            // carve bit (unused in the scratch grid); a piece below
            // `minimumVoxels` loses both marks again.
            let candidate = Bit.solid | Bit.outside | Bit.closed | Bit.segment | Bit.virtual | Bit.carve
            var stack: [UInt32] = []
            for seed in 0..<count where base[seed] & candidate == Bit.solid | Bit.outside {
                stack.append(UInt32(seed))
                let probe = try detection.fillSpans(
                    &stack, required: Bit.solid | Bit.outside,
                    forbidden: Bit.closed | Bit.segment | Bit.virtual | Bit.carve, set: Bit.carve
                )
                guard Double(probe.count) < minimumVoxels else { continue }
                stack.append(UInt32(seed))
                _ = try detection.fillSpans(
                    &stack, required: Bit.solid | Bit.outside | Bit.carve,
                    forbidden: Bit.closed | Bit.segment | Bit.virtual, clear: Bit.carve | Bit.outside
                )
            }
        }
        return scratch
    }

    /// After the real closing's cavity fill: every detected cavity voxel
    /// (see `detectCavitiesEnclosed`) that is still empty joins the result
    /// as segment, so the bridge peel keeps it. Returns how many joined and
    /// the face-connected pieces they form. Marks the joined voxels closed in
    /// `scratch` and then clears their carve bit while it counts.
    func joinDetectedCavities(_ scratch: inout [UInt8]) throws -> (voxels: Int, cavities: Int) {
        try checkCancellation()
        let detectedBits = Bit.solid | Bit.closed | Bit.segment | Bit.virtual | Bit.carve
        let blocking = Bit.segment | Bit.sealing | Bit.virtual | Bit.solid
        let joined = scratch.withUnsafeMutableBufferPointer { buffer -> Int in
            guard let base = buffer.baseAddress else { return 0 }
            nonisolated(unsafe) let flags = flags
            nonisolated(unsafe) let scratch = base
            return sumOverChunks(lattice.count, minimumChunk: voxelChunk) { range in
                var joined = 0
                for index in range
                where scratch[index] & detectedBits == Bit.solid | Bit.carve && flags[index] & blocking == 0 {
                    flags[index] |= Bit.segment | Bit.solid
                    scratch[index] |= Bit.closed
                    joined += 1
                }
                return joined
            }
        }
        guard joined > 0 else { return (0, 0) }
        // Detected cavities never reach the crop's outer layer, so the
        // flood's bounds hold in the scratch grid too.
        let joinedBits = Bit.closed | Bit.carve
        var cavities = 0
        try scratch.withUnsafeMutableBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return }
            let pieces = SolidWork(flags: base, lattice: lattice, parallelism: parallelism, isCancelled: isCancelled)
            var stack: [UInt32] = []
            for seed in 0..<lattice.count where base[seed] & joinedBits == joinedBits {
                if cavities & 0xFF == 0 { try checkCancellation() }
                stack.append(UInt32(seed))
                _ = try pieces.fillSpans(&stack, required: joinedBits, forbidden: 0, clear: Bit.carve)
                cavities += 1
            }
        }
        return (joined, cavities)
    }

    /// Completes C = A ∪ closing(A) and seeds P = S ∪ bridges near S.
    /// Returns the bridges kept. Clears the near-segment bit for reuse.
    func seedSolid(nearSegmentFromClosing: Bool) throws -> Int {
        try checkCancellation()
        nonisolated(unsafe) let flags = flags
        return sumOverChunks(lattice.count, minimumChunk: voxelChunk) { range in
            var added = 0
            for index in range {
                var value = flags[index]
                if value & (Bit.segment | Bit.sealing) != 0 {
                    value |= Bit.closed
                }
                if nearSegmentFromClosing, value & Bit.closed != 0 {
                    value |= Bit.nearSegment
                }
                if value & Bit.segment != 0 {
                    value |= Bit.solid
                } else if value & (Bit.closed | Bit.sealing | Bit.nearSegment | Bit.virtual)
                            == Bit.closed | Bit.nearSegment {
                    value |= Bit.solid
                    added += 1
                }
                flags[index] = value & ~Bit.nearSegment
            }
            return added
        }
    }

    /// Marks every voxel lacking `walls` that is 6-connected to the crop
    /// border with `Bit.outside`.
    func markOutside(walls: UInt8) throws {
        let columns = lattice.columns
        let rows = lattice.rows
        let slices = lattice.slices
        for z in 0..<slices {
            for y in 0..<rows {
                let row = flags + (z * rows + y) * columns
                if z == 0 || z == slices - 1 || y == 0 || y == rows - 1 {
                    for x in 0..<columns { row[x] |= Bit.outside }
                } else {
                    row[0] |= Bit.outside
                    row[columns - 1] |= Bit.outside
                }
            }
        }
        // Every open voxel of the second layer touches the marked border.
        var seeds: [UInt32] = []
        let blocking = walls | Bit.outside
        for z in 1..<(slices - 1) {
            for y in 1..<(rows - 1) {
                let base = (z * rows + y) * columns
                if z == 1 || z == slices - 2 || y == 1 || y == rows - 2 {
                    var open = false
                    for x in 1..<(columns - 1) {
                        let isOpen = flags[base + x] & blocking == 0
                        if isOpen, !open { seeds.append(UInt32(base + x)) }
                        open = isOpen
                    }
                } else {
                    seeds.append(UInt32(base + 1))
                    seeds.append(UInt32(base + columns - 2))
                }
            }
        }
        _ = try fillSpans(&seeds, forbidden: blocking, set: Bit.outside)
    }

    /// Scanline flood fill. A voxel is open when its flags hold all of
    /// `required` and none of `forbidden`; each open voxel reached from a
    /// seed gets `set` added and `clear` removed, which must close it. Face
    /// connectivity, all 26 neighbours with `connectsDiagonally`, or the 14
    /// Kuhn-split neighbours with `connectsKuhn`. With `solidifies`, filled
    /// voxels inside the volume join the result.
    ///
    /// Runs along x are claimed whole and one seed is queued per open run in
    /// a neighbouring row, so memory is touched in order and the stack holds
    /// runs, not voxels. Runs never reach the crop's outer layer.
    ///
    /// Returns the voxels filled (or solidified) and, for a face-connected
    /// fill, the union of the flags of every face neighbour of the filled
    /// voxels (zero for a diagonal or Kuhn fill).
    func fillSpans(
        _ stack: inout [UInt32],
        required: UInt8 = 0,
        forbidden: UInt8,
        set: UInt8 = 0,
        clear: UInt8 = 0,
        solidifies: Bool = false,
        connectsDiagonally: Bool = false,
        connectsKuhn: Bool = false,
        onRun: ((_ first: Int, _ last: Int) -> Void)? = nil
    ) throws -> (count: Int, neighbourFlags: UInt8) {
        let columns = lattice.columns
        let plane = lattice.plane
        let test = required | forbidden
        let keep = ~clear
        var count = 0
        var neighbourFlags: UInt8 = 0
        var processed = 0
        // Neighbouring rows of a run, each with how far the run's x range
        // reaches before and after it in that row. Kuhn neighbours one row
        // up or one slice up (or both) lie at x and x + 1, and their
        // opposites at x and x - 1; the rows (y + 1, z - 1) and (y - 1, z + 1)
        // are not neighbours.
        let rowSpans: [(offset: Int, before: Int, after: Int)]
        if connectsKuhn {
            rowSpans = [
                (-columns, 1, 0), (columns, 0, 1), (-plane, 1, 0), (plane, 0, 1),
                (-plane - columns, 1, 0), (plane + columns, 0, 1)
            ]
        } else if connectsDiagonally {
            rowSpans = [-plane - columns, -plane, -plane + columns, -columns, columns, plane - columns, plane, plane + columns]
                .map { ($0, 1, 1) }
        } else {
            rowSpans = [-columns, columns, -plane, plane].map { ($0, 0, 0) }
        }
        // Eight voxels are tested at once wherever a whole word of them is
        // open, or none is: a zero byte of `closed(at:)` is an open voxel.
        // Words of mixed voxels are walked one by one, so the runs, their
        // seeds and the order they are queued in are those of a walk voxel
        // by voxel.
        let ones: UInt64 = 0x0101_0101_0101_0101
        let test64 = UInt64(test) &* ones
        let required64 = UInt64(required) &* ones
        let words = UnsafeRawPointer(flags)
        let voxelCount = lattice.count
        @inline(__always) func closed(at index: Int) -> UInt64 {
            (words.loadUnaligned(fromByteOffset: index, as: UInt64.self) & test64) ^ required64
        }
        // Flags of the neighbours read a word at a time.
        var neighbourWords: UInt64 = 0
        while let packed = stack.popLast() {
            var first = Int(packed)
            guard flags[first] & test == required else { continue }
            var last = first
            while first >= 8, closed(at: first - 8) == 0 { first -= 8 }
            while flags[first - 1] & test == required { first -= 1 }
            while last + 8 < voxelCount, closed(at: last + 1) == 0 { last += 8 }
            while flags[last + 1] & test == required { last += 1 }
            neighbourFlags |= flags[first - 1] | flags[last + 1]
            onRun?(first, last)
            for index in first...last {
                var value = (flags[index] | set) & keep
                if solidifies, value & Bit.virtual == 0 {
                    value |= Bit.solid
                    count += 1
                }
                flags[index] = value
            }
            if !solidifies { count += last - first + 1 }
            for span in rowSpans {
                var open = false
                var index = first - span.before + span.offset
                let end = last + span.after + span.offset
                while index <= end {
                    var voxels = 1
                    if index + 7 <= end {
                        let word = words.loadUnaligned(fromByteOffset: index, as: UInt64.self)
                        let closed = (word & test64) ^ required64
                        if closed == 0 {
                            neighbourWords |= word
                            if !open { stack.append(UInt32(index)) }
                            open = true
                            index += 8
                            continue
                        }
                        // No byte of `closed` is zero: every voxel is closed.
                        if (closed &- ones) & ~closed & (ones << 7) == 0 {
                            neighbourWords |= word
                            open = false
                            index += 8
                            continue
                        }
                        voxels = 8
                    }
                    for _ in 0..<voxels {
                        let value = flags[index]
                        neighbourFlags |= value
                        let isOpen = value & test == required
                        if isOpen, !open { stack.append(UInt32(index)) }
                        open = isOpen
                        index += 1
                    }
                }
            }
            processed += last - first + 1
            if processed >= 1 << 18 {
                processed = 0
                try checkCancellation()
            }
        }
        neighbourWords |= neighbourWords >> 32
        neighbourWords |= neighbourWords >> 16
        neighbourWords |= neighbourWords >> 8
        neighbourFlags |= UInt8(truncatingIfNeeded: neighbourWords)
        if connectsDiagonally || connectsKuhn { neighbourFlags = 0 }
        return (count, neighbourFlags)
    }

    /// Fills each enclosed cavity of C that touches the result so far. With
    /// an air limit, a large cavity that is mostly air is left empty: its
    /// voxels are marked virtual so the refill after carving cannot solidify
    /// them either.
    func fillCavitiesTouchingSolid(
        airLimit: CavityAirLimit? = nil
    ) throws -> (cavities: Int, voxels: Int, skipped: Int, airCavities: Int, airVoxels: Int) {
        var cavities = 0
        var voxels = 0
        var skipped = 0
        var airCavities = 0
        var airVoxels = 0
        let visited = Bit.nearSegment
        let blocking = Bit.closed | Bit.outside | visited
        // Voxels of a cavity left empty lose the visited mark; skipping
        // virtual seeds keeps the scan from probing that cavity again. A
        // cavity made only of voxels outside the scan can never be filled.
        let seedBlocking = airLimit == nil ? blocking : blocking | Bit.virtual
        let columns = lattice.columns
        let plane = lattice.plane
        var stack: [UInt32] = []
        for seed in 0..<lattice.count {
            if seed & 0xFFFF == 0 { try checkCancellation() }
            guard flags[seed] & seedBlocking == 0 else { continue }
            // Probe the component: does it border the result anywhere?
            stack.append(UInt32(seed))
            var air = 0
            let probe: (count: Int, neighbourFlags: UInt8)
            if let airLimit {
                probe = try fillSpans(&stack, forbidden: blocking, set: visited) { first, last in
                    let z = first / plane
                    let y = (first - z * plane) / columns
                    let x = first - z * plane - y * columns
                    let sourceY = airLimit.crop.minimumY + y
                    let sourceZ = airLimit.crop.minimumZ + z
                    for offset in 0...(last - first)
                    where airLimit.airGuard.isAir(x: airLimit.crop.minimumX + x + offset, y: sourceY, z: sourceZ) {
                        air += 1
                    }
                }
            } else {
                probe = try fillSpans(&stack, forbidden: blocking, set: visited)
            }
            guard probe.neighbourFlags & Bit.solid != 0 else {
                skipped += 1
                continue
            }
            let isAirCavity = airLimit.map { airLimit in
                Double(probe.count) >= airLimit.minimumVoxels
                    && Double(air) > airLimit.airGuard.maximumCavityAirFraction * Double(probe.count)
            } ?? false
            if isAirCavity {
                stack.append(UInt32(seed))
                _ = try fillSpans(
                    &stack, required: visited, forbidden: Bit.closed | Bit.outside,
                    set: Bit.virtual, clear: visited
                )
                airCavities += 1
                airVoxels += probe.count
                continue
            }
            // Fill it, using the outside bit as this pass's visited mark.
            stack.append(UInt32(seed))
            let added = try fillSpans(
                &stack, forbidden: Bit.closed | Bit.outside, set: Bit.outside, solidifies: true
            ).count
            if added > 0 {
                cavities += 1
                voxels += added
            }
        }
        return (cavities, voxels, skipped, airCavities, airVoxels)
    }

    /// Fills every background component the result encloses.
    func fillEnclosedBackground() throws -> (cavities: Int, voxels: Int) {
        var cavities = 0
        var voxels = 0
        var stack: [UInt32] = []
        for seed in 0..<lattice.count {
            if seed & 0xFFFF == 0 { try checkCancellation() }
            guard flags[seed] & (Bit.solid | Bit.outside) == 0 else { continue }
            stack.append(UInt32(seed))
            let added = try fillSpans(
                &stack, forbidden: Bit.solid | Bit.outside, set: Bit.outside, solidifies: true
            ).count
            if added > 0 {
                cavities += 1
                voxels += added
            }
        }
        return (cavities, voxels)
    }

    /// Takes the closing bridges back out of the result once cavities are
    /// filled. Bridges are the result voxels the closing added outside S;
    /// filled cavities are background of the closed solid, so they keep
    /// their place. Returns how many voxels it removed.
    func removeClosingBridges() throws -> Int {
        try checkCancellation()
        nonisolated(unsafe) let flags = flags
        return sumOverChunks(lattice.count, minimumChunk: voxelChunk) { range in
            var removed = 0
            for index in range where flags[index] & (Bit.solid | Bit.closed | Bit.segment) == Bit.solid | Bit.closed {
                flags[index] &= ~Bit.solid
                removed += 1
            }
            return removed
        }
    }

    /// Peels closing bridges off the result from the outside inwards,
    /// removing a bridge voxel only when it is a simple point for a
    /// face-connected result and 26-connected background: its removal
    /// changes neither the pieces nor the background, so no tunnel, cavity
    /// or split appears, and a bridge that is a voxel's only face contact
    /// stays even where the voxels still touch along an edge. Pore plugs
    /// and rims go; a bridge that is all that closes a through-gap keeps a
    /// seal one voxel thick. Uses the near-segment bit as the queue mark,
    /// which no bridge holds after cavity filling. Returns the voxels
    /// removed.
    func peelClosingBridgesKeepingTopology() throws -> [UInt32] {
        let columns = lattice.columns
        let plane = lattice.plane
        let bridge = Bit.solid | Bit.closed
        @inline(__always)
        func isBridge(_ index: Int) -> Bool {
            flags[index] & (Bit.solid | Bit.closed | Bit.segment) == bridge
        }
        var offsets = [Int](repeating: 0, count: 27)
        for dz in -1...1 {
            for dy in -1...1 {
                for dx in -1...1 {
                    offsets[(dz + 1) * 9 + (dy + 1) * 3 + dx + 1] = dz * plane + dy * columns + dx
                }
            }
        }
        let faceOffsets = [-1, 1, -columns, columns, -plane, plane]
        // Bridges on the result's surface, in index order: rows are scanned
        // in parallel, reading only, and their parts joined in order; the
        // queue mark is set afterwards, so no row writes a byte another reads.
        try checkCancellation()
        let rows = lattice.rows
        let innerRows = max(rows - 2, 0)
        nonisolated(unsafe) let grid = flags
        var queue = reduceOverChunks(
            innerRows * max(lattice.slices - 2, 0), minimumChunk: rowChunk(columns: columns),
            initial: [UInt32](), combine: +
        ) { range in
            var part: [UInt32] = []
            for inner in range {
                let z = 1 + inner / innerRows, y = 1 + inner % innerRows
                let row = (z * rows + y) * columns
                for x in 1..<(columns - 1) where grid[row + x] & (Bit.solid | Bit.closed | Bit.segment) == bridge {
                    let index = row + x
                    if faceOffsets.contains(where: { grid[index + $0] & Bit.solid == 0 }) {
                        part.append(UInt32(index))
                    }
                }
            }
            return part
        }
        for packed in queue { flags[Int(packed)] |= Bit.nearSegment }
        var removed: [UInt32] = []
        var cursor = 0
        try offsets.withUnsafeBufferPointer { offsets in
            while cursor < queue.count {
                if cursor & 0xFFFF == 0 { try checkCancellation() }
                let index = Int(queue[cursor])
                cursor += 1
                flags[index] &= ~Bit.nearSegment
                guard isBridge(index) else { continue }
                // The (6, 26) test is the (26, 6) test on the complement.
                var background: UInt32 = 0
                for slot in 0..<27 where flags[index + offsets[slot]] & Bit.solid == 0 {
                    background |= 1 << UInt32(slot)
                }
                guard SimplePoint.isSimple(objectBits: background) else { continue }
                flags[index] &= ~Bit.solid
                removed.append(UInt32(index))
                for slot in 0..<27 where slot != 13 {
                    let neighbour = index + offsets[slot]
                    if isBridge(neighbour), flags[neighbour] & Bit.nearSegment == 0 {
                        flags[neighbour] |= Bit.nearSegment
                        queue.append(UInt32(neighbour))
                    }
                }
                // Keep the queue from growing without bound on long peels.
                if cursor > 1 << 20, cursor * 2 > queue.count {
                    queue.removeFirst(cursor)
                    cursor = 0
                }
            }
        }
        return removed
    }

    /// Puts back peeled bridge voxels within `steps` 26-connected steps of a
    /// remaining seal, one step per pass. Returns the voxels put back.
    func thickenSeals(peeled: [UInt32], steps: Int) throws -> Int {
        guard steps > 0, !peeled.isEmpty else { return 0 }
        let columns = lattice.columns
        let plane = lattice.plane
        var offsets: [Int] = []
        for dz in -1...1 {
            for dy in -1...1 {
                for dx in -1...1 where dx != 0 || dy != 0 || dz != 0 {
                    offsets.append(dz * plane + dy * columns + dx)
                }
            }
        }
        let seal = Bit.solid | Bit.closed
        var remaining = peeled
        var restored = 0
        for _ in 0..<steps {
            try checkCancellation()
            var next: [UInt32] = []
            var keep: [UInt32] = []
            for packed in remaining {
                let index = Int(packed)
                if offsets.contains(where: { flags[index + $0] & (seal | Bit.segment) == seal }) {
                    next.append(packed)
                } else {
                    keep.append(packed)
                }
            }
            guard !next.isEmpty else { break }
            for packed in next { flags[Int(packed)] |= Bit.solid }
            restored += next.count
            remaining = keep
        }
        return restored
    }

    /// Removes carve voxels from the result and clears the flood bits.
    /// Returns the voxels carved and how many of them were closing bridges
    /// (closed, not segment), such as the ligament-gap bridges in a tooth's
    /// guard ring.
    func carveAndReset() throws -> (voxels: Int, bridges: Int) {
        try checkCancellation()
        let reset = ~(Bit.closed | Bit.nearSegment | Bit.outside)
        let bridge = Bit.carve | Bit.solid | Bit.closed
        nonisolated(unsafe) let flags = flags
        let counts = reduceOverChunks(
            lattice.count, minimumChunk: voxelChunk, initial: SIMD2<Int>.zero, combine: &+
        ) { range in
            var counts = SIMD2<Int>.zero
            for index in range {
                let original = flags[index]
                var value = original & reset
                if value & (Bit.carve | Bit.solid) == Bit.carve | Bit.solid {
                    value &= ~Bit.solid
                    counts.x += 1
                    if original & (bridge | Bit.segment) == bridge { counts.y += 1 }
                }
                flags[index] = value
            }
            return counts
        }
        return (counts.x, counts.y)
    }

    func clear(_ bits: UInt8) throws {
        try checkCancellation()
        let keep = ~bits
        nonisolated(unsafe) let flags = flags
        forEachChunk(lattice.count, minimumChunk: voxelChunk) { range in
            for index in range { flags[index] &= keep }
        }
    }

    /// Drops 26-connected (or Kuhn-connected) pieces of the result smaller
    /// than the limit the closure returns, in voxels, for the largest
    /// piece's voxel count.
    func filterComponents(
        connectivity: SegmentSolidPreparation.ComponentConnectivity = .full,
        limit: (Int) -> Double
    ) throws -> (keptComponents: Int, keptVoxels: Int, removedComponents: Int, removedVoxels: Int) {
        let diagonal = connectivity == .full
        let kuhn = connectivity == .kuhn
        var pieces: [(seed: Int, size: Int)] = []
        var stack: [UInt32] = []
        for seed in 0..<lattice.count {
            if seed & 0xFFFF == 0 { try checkCancellation() }
            guard flags[seed] & (Bit.solid | Bit.outside) == Bit.solid else { continue }
            stack.append(UInt32(seed))
            let size = try fillSpans(
                &stack, required: Bit.solid, forbidden: Bit.outside, set: Bit.outside,
                connectsDiagonally: diagonal, connectsKuhn: kuhn
            ).count
            pieces.append((seed, size))
        }
        try clear(Bit.outside)
        let largest = pieces.map(\.size).max() ?? 0
        let minimum = limit(largest)
        var kept = (components: 0, voxels: 0)
        var removed = (components: 0, voxels: 0)
        for piece in pieces {
            guard Double(piece.size) < minimum else {
                kept.components += 1
                kept.voxels += piece.size
                continue
            }
            removed.components += 1
            removed.voxels += piece.size
            stack.append(UInt32(piece.seed))
            _ = try fillSpans(
                &stack, required: Bit.solid, forbidden: 0, clear: Bit.solid,
                connectsDiagonally: diagonal, connectsKuhn: kuhn
            )
        }
        return (kept.components, kept.voxels, removed.components, removed.voxels)
    }

    /// Crop-local bounds of the result, or nil when it is empty.
    func solidBounds() throws -> VoxelBounds? {
        try checkCancellation()
        let columns = lattice.columns, rows = lattice.rows
        nonisolated(unsafe) let flags = flags
        func merged(_ lhs: VoxelBounds?, _ rhs: VoxelBounds?) -> VoxelBounds? {
            guard var bounds = lhs else { return rhs }
            guard let other = rhs else { return bounds }
            bounds.expand(x: other.minimumX, y: other.minimumY, z: other.minimumZ)
            bounds.expand(x: other.maximumX, y: other.maximumY, z: other.maximumZ)
            return bounds
        }
        return reduceOverChunks(
            rows * lattice.slices, minimumChunk: rowChunk(columns: columns), initial: nil, combine: merged
        ) { range -> VoxelBounds? in
            var bounds: VoxelBounds?
            for rowIndex in range {
                let z = rowIndex / rows, y = rowIndex - z * rows
                let row = flags + rowIndex * columns
                var first = -1
                var last = -1
                for x in 0..<columns where row[x] & Bit.solid != 0 {
                    if first < 0 { first = x }
                    last = x
                }
                guard first >= 0 else { continue }
                if var current = bounds {
                    current.expand(x: first, y: y, z: z)
                    current.expand(x: last, y: y, z: z)
                    bounds = current
                } else {
                    var initial = VoxelBounds(x: first, y: y, z: z)
                    initial.expand(x: last, y: y, z: z)
                    bounds = initial
                }
            }
            return bounds
        }
    }
}

// MARK: - Piece pruning

extension SolidVoxelGrid {
    /// Clears every 26-connected piece of the solid in which `isAnchor`
    /// accepts no voxel (given in source-volume indices), and returns the
    /// pieces and voxels cleared. The crop's outer layer must be empty, as
    /// `prepare` leaves it. Pieces are flooded a row at a time; an anchored
    /// piece stops asking once a voxel is accepted.
    mutating func removePieces(
        withoutVoxel isAnchor: (_ x: Int, _ y: Int, _ z: Int) -> Bool,
        isCancelled: @Sendable () -> Bool
    ) throws -> (pieces: Int, voxels: Int) {
        let crop = crop
        let columns = crop.columns
        let plane = crop.columns * crop.rows
        // Span floods store 32-bit indices.
        guard values.count == crop.voxelCount, values.count < Int(UInt32.max) else {
            throw SkullMeshBuildError.invalidVolume
        }
        let visited = Bit.outside
        var removed = (pieces: 0, voxels: 0)
        // A crop this thin is all outer layer and holds no solid.
        guard crop.columns >= 3, crop.rows >= 3, crop.slices >= 3 else { return removed }
        try withoutActuallyEscaping(isCancelled) { isCancelled in
            try withoutActuallyEscaping(isAnchor) { isAnchor in
                try values.withUnsafeMutableBufferPointer { buffer in
                    guard let base = buffer.baseAddress else { return }
                    let work = SolidWork(
                        flags: base,
                        lattice: Lattice(columns: crop.columns, rows: crop.rows, slices: crop.slices),
                        parallelism: .serial,
                        isCancelled: isCancelled
                    )
                    var stack: [UInt32] = []
                    var runs: [(first: UInt32, last: UInt32)] = []
                    for seed in 0..<buffer.count {
                        if seed & 0xFFFF == 0 { try work.checkCancellation() }
                        guard base[seed] == 1 else { continue }
                        // Runs are kept only until the piece is anchored.
                        var anchored = false
                        runs.removeAll(keepingCapacity: true)
                        stack.append(UInt32(seed))
                        let size = try work.fillSpans(
                            &stack, required: 1, forbidden: ~1, set: visited, connectsDiagonally: true
                        ) { first, last in
                            guard !anchored else { return }
                            let z = first / plane
                            let y = (first - z * plane) / columns
                            let x = crop.minimumX + first - z * plane - y * columns
                            let sourceY = crop.minimumY + y, sourceZ = crop.minimumZ + z
                            for offset in 0...(last - first) where isAnchor(x + offset, sourceY, sourceZ) {
                                anchored = true
                                runs.removeAll(keepingCapacity: true)
                                return
                            }
                            runs.append((UInt32(first), UInt32(last)))
                        }.count
                        guard !anchored else { continue }
                        removed.pieces += 1
                        removed.voxels += size
                        for run in runs {
                            (base + Int(run.first)).update(repeating: 0, count: Int(run.last - run.first) + 1)
                        }
                    }
                    for index in 0..<buffer.count where base[index] == 1 | visited { base[index] = 1 }
                }
            }
        }
        return removed
    }
}

// MARK: - Simple points

/// Whether removing the centre of a 3 × 3 × 3 neighbourhood keeps the
/// topology of a 26-connected object with a 6-connected background
/// (Bertrand and Malandain): exactly one 26-connected object piece among the
/// 26 neighbours, and exactly one 6-connected background piece among the 18
/// face and edge neighbours that touches the centre through a face.
/// Neighbourhood slots are `(dz + 1) × 9 + (dy + 1) × 3 + dx + 1`; true is
/// object.
enum SimplePoint {
    static func isSimple(_ object: [Bool]) -> Bool {
        var bits: UInt32 = 0
        for slot in 0..<27 where object[slot] { bits |= 1 << UInt32(slot) }
        return isSimple(objectBits: bits)
    }

    // The neighbourhood as a bit board, bit `slot` set for object. A piece
    // grows by shifting it one step along each axis, so the bridge peel
    // tests millions of voxels without allocating or chasing index lists.
    /// Every slot but the centre.
    private static let neighbourBits: UInt32 = 0x7FF_DFFF
    /// Where a step up or down x, and up or down y, can land (x ≠ 0, x ≠ 2,
    /// y ≠ 0, y ≠ 2): a shift that wraps into the next row or plane, or
    /// leaves the 27 slots, is masked off.
    private static let afterStepUpX: UInt32 = 0x6DB_6DB6
    private static let afterStepDownX: UInt32 = 0x36D_B6DB
    private static let afterStepUpY: UInt32 = 0x7E3_F1F8
    private static let afterStepDownY: UInt32 = 0x0FC_7E3F
    /// Slots of the 18-neighbourhood: at most two axes away from the centre.
    private static let in18Bits: UInt32 = 0x2EB_DEBA
    /// The six face slots: 4, 10, 12, 14, 16 and 22.
    private static let faceBits: UInt32 = 0x041_5410

    /// `isSimple` for a neighbourhood given as bits (bit `slot` set for
    /// object); the centre's bit is ignored.
    @inline(__always)
    static func isSimple(objectBits: UInt32) -> Bool {
        // One 26-connected object piece among the neighbours: the piece of
        // the lowest slot, grown one step on every axis until it stops,
        // holds them all.
        let object = objectBits & neighbourBits
        guard object != 0 else { return false }
        var piece = object & (0 &- object)
        while true {
            var grown = piece | (piece << 1) & afterStepUpX | (piece >> 1) & afterStepDownX
            grown |= (grown << 3) & afterStepUpY | (grown >> 3) & afterStepDownY
            grown |= grown << 9 | grown >> 9
            grown &= object
            if grown == piece { break }
            piece = grown
        }
        guard piece == object else { return false }
        // One 6-connected background piece in N18 touching a face: the piece
        // of the lowest background face, grown through faces, holds every
        // background face.
        let background = ~objectBits & in18Bits
        let faces = background & faceBits
        guard faces != 0 else { return false }
        piece = faces & (0 &- faces)
        while true {
            let grown = (piece | (piece << 1) & afterStepUpX | (piece >> 1) & afterStepDownX
                | (piece << 3) & afterStepUpY | (piece >> 3) & afterStepDownY
                | piece << 9 | piece >> 9) & background
            if grown == piece { break }
            piece = grown
        }
        return faces & ~piece == 0
    }
}

// MARK: - Label-grid helpers

/// Replays `DentalSourceLabelMapping`'s nearest-cell walk. The coefficients
/// are built from the same expressions and accumulated in the same order, so
/// each source voxel lands in exactly the cell `makeMasks` gave it, rounding
/// ties included; the mapping keeps them private.
private struct LabelGridWalk {
    let superiorCount: Int
    let anteriorCount: Int
    let rightCount: Int
    let bounds: DentalSourceVoxelBounds
    let superiorBase: Double
    let anteriorBase: Double
    let rightBase: Double
    let superiorStepX: Double
    let superiorStepY: Double
    let superiorStepZ: Double
    let anteriorStepX: Double
    let anteriorStepY: Double
    let anteriorStepZ: Double
    let rightStepX: Double
    let rightStepY: Double
    let rightStepZ: Double
    let isAxial: Bool

    init(geometry: DentalSegmentationGeometry, spacing: VoxelSpacing, bounds: DentalSourceVoxelBounds) {
        superiorCount = geometry.superiorCount
        anteriorCount = geometry.anteriorCount
        rightCount = geometry.rightCount
        self.bounds = bounds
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
        isAxial = superiorStepX == 0 && superiorStepY == 0
            && anteriorStepX == 0 && anteriorStepZ == 0
            && rightStepY == 0 && rightStepZ == 0
    }

    /// Runs of consecutive source slices that fall in the same label plane
    /// (rounded as `forEachRow` rounds them); meaningful on axial grids,
    /// where a slice's superior index does not depend on its row or column.
    func superiorRuns(of zRange: ClosedRange<Int>) -> [ClosedRange<Int>] {
        var runs: [ClosedRange<Int>] = []
        var start = zRange.lowerBound
        var current = (superiorBase + Double(start) * superiorStepZ).rounded()
        for z in zRange.dropFirst() {
            let superior = (superiorBase + Double(z) * superiorStepZ).rounded()
            if superior != current {
                runs.append(start...(z - 1))
                start = z
                current = superior
            }
        }
        runs.append(start...zRange.upperBound)
        return runs
    }

    /// Calls `body(y, z, cells)` for each source row in the ranges, which
    /// must lie inside the mapping bounds. `cells[i]` is the label (right,
    /// anterior, superior) of voxel `x.lowerBound + i`, or -1s for none.
    func forEachRow(
        x xRange: ClosedRange<Int>,
        y yRange: ClosedRange<Int>,
        z zRange: ClosedRange<Int>,
        isCancelled: @Sendable () -> Bool,
        _ body: (_ y: Int, _ z: Int, _ cells: UnsafePointer<SIMD3<Int32>>) throws -> Void
    ) throws {
        let width = xRange.count
        let cells = UnsafeMutablePointer<SIMD3<Int32>>.allocate(capacity: width)
        defer { cells.deallocate() }
        let none = SIMD3<Int32>(repeating: -1)

        if isAxial {
            var rights = [Int32](repeating: -1, count: width)
            var right = rightBase + Double(bounds.minimumX) * rightStepX
            for x in bounds.minimumX...xRange.upperBound {
                if x >= xRange.lowerBound {
                    let rounded = right.rounded()
                    if rounded >= 0, rounded < Double(rightCount) {
                        rights[x - xRange.lowerBound] = Int32(rounded)
                    }
                }
                right += rightStepX
            }
            for z in zRange {
                if isCancelled() { throw CancellationError() }
                let superior = (superiorBase + Double(z) * superiorStepZ).rounded()
                let superiorValid = superior >= 0 && superior < Double(superiorCount)
                var anterior = anteriorBase + Double(bounds.minimumY) * anteriorStepY
                for y in bounds.minimumY...yRange.upperBound {
                    let roundedAnterior = anterior.rounded()
                    anterior += anteriorStepY
                    guard y >= yRange.lowerBound else { continue }
                    if superiorValid, roundedAnterior >= 0, roundedAnterior < Double(anteriorCount) {
                        let fixed = (Int32(roundedAnterior), Int32(superior))
                        for offset in 0..<width {
                            let right = rights[offset]
                            cells[offset] = right >= 0 ? SIMD3(right, fixed.0, fixed.1) : none
                        }
                    } else {
                        cells.update(repeating: none, count: width)
                    }
                    try body(y, z, cells)
                }
            }
            return
        }

        for z in zRange {
            if isCancelled() { throw CancellationError() }
            var superiorAtY = superiorBase
                + Double(bounds.minimumY) * superiorStepY
                + Double(z) * superiorStepZ
            var anteriorAtY = anteriorBase
                + Double(bounds.minimumY) * anteriorStepY
                + Double(z) * anteriorStepZ
            var rightAtY = rightBase
                + Double(bounds.minimumY) * rightStepY
                + Double(z) * rightStepZ
            for y in bounds.minimumY...yRange.upperBound {
                if y >= yRange.lowerBound {
                    var superior = superiorAtY + Double(bounds.minimumX) * superiorStepX
                    var anterior = anteriorAtY + Double(bounds.minimumX) * anteriorStepX
                    var right = rightAtY + Double(bounds.minimumX) * rightStepX
                    for x in bounds.minimumX...xRange.upperBound {
                        if x >= xRange.lowerBound {
                            let roundedSuperior = superior.rounded()
                            let roundedAnterior = anterior.rounded()
                            let roundedRight = right.rounded()
                            if roundedSuperior >= 0, roundedSuperior < Double(superiorCount),
                               roundedAnterior >= 0, roundedAnterior < Double(anteriorCount),
                               roundedRight >= 0, roundedRight < Double(rightCount) {
                                cells[x - xRange.lowerBound] = SIMD3(
                                    Int32(roundedRight), Int32(roundedAnterior), Int32(roundedSuperior)
                                )
                            } else {
                                cells[x - xRange.lowerBound] = none
                            }
                        }
                        superior += superiorStepX
                        anterior += anteriorStepX
                        right += rightStepX
                    }
                    try body(y, z, cells)
                }
                superiorAtY += superiorStepY
                anteriorAtY += anteriorStepY
                rightAtY += rightStepY
            }
        }
    }
}

/// Continuous label index (right, anterior, superior) to continuous source
/// voxel index: label → LPS patient point → volume millimetres → voxels.
private struct LabelToSourceAffine {
    let origin: SIMD3<Double>
    let sourceStep: (right: SIMD3<Double>, anterior: SIMD3<Double>, superior: SIMD3<Double>)

    init(geometry: DentalSegmentationGeometry, spacing: VoxelSpacing) {
        func source(_ patient: Vector3) -> SIMD3<Double> {
            let point = geometry.volumePoint(patient: patient)
            return SIMD3(point.x / spacing.column, point.y / spacing.row, point.z / spacing.slice)
        }
        origin = source(Vector3(x: -geometry.rightOrigin, y: -geometry.anteriorOrigin, z: geometry.superiorOrigin))
        sourceStep = (
            source(Vector3(x: -geometry.rightSpacing, y: 0, z: 0)),
            source(Vector3(x: 0, y: -geometry.anteriorSpacing, z: 0)),
            source(Vector3(x: 0, y: 0, z: geometry.superiorSpacing))
        )
    }

    func source(_ label: SIMD3<Double>) -> SIMD3<Double> {
        origin + sourceStep.right * label.x + sourceStep.anterior * label.y + sourceStep.superior * label.z
    }
}

/// Continuous source voxel index to the scene frame.
private struct MeshFrame {
    let spacing: VoxelSpacing
    let centre: SIMD3<Double>

    init(volume: DICOMVolume) {
        spacing = volume.info.spacing
        centre = SIMD3(
            Double(volume.columns - 1) / 2,
            Double(volume.rows - 1) / 2,
            Double(volume.slices - 1) / 2
        )
    }

    func position(source: SIMD3<Double>) -> SIMD3<Double> {
        direction(source: source - centre)
    }

    func direction(source: SIMD3<Double>) -> SIMD3<Double> {
        SIMD3(source.x * spacing.column, source.z * spacing.slice, -source.y * spacing.row)
    }
}

/// Topology cleanup on label-grid occupancy, using the connectivity of the
/// extractor's Kuhn tetrahedra: samples joined along +x, +y, +z, the three
/// positive face diagonals and the main diagonal (and their negatives). Two
/// samples on the same side of 127.5 along such an edge are always in one
/// piece of the extracted solid or of its complement, and no other pairs are.
private struct OccupancyCleanup {
    let dimensions: SIMD3<Int>

    /// Marks of the byte-per-sample scratch grid the floods run on, since
    /// the 0...255 occupancy has no bit to spare: a sample above 127, and
    /// one a flood has claimed.
    private static let inside: UInt8 = 1
    private static let reached: UInt8 = 2

    /// Runs `body` on a scratch grid in which every sample above 127 off
    /// the outer layer is marked inside. `SolidWork.fillSpans` then floods
    /// it a row at a time, in memory order, instead of visiting each
    /// sample's fourteen neighbours from a queue. The outer layer is left
    /// for the caller to close, as the span flood needs.
    private func withMarks<Value>(
        of cells: inout [UInt8],
        isCancelled: @Sendable () -> Bool,
        _ body: (_ work: SolidWork, _ marks: UnsafeMutablePointer<UInt8>, _ cells: UnsafeMutablePointer<UInt8>) throws -> Value
    ) throws -> Value? {
        let size = dimensions
        // Span floods store 32-bit indices and keep off the outer layer.
        guard size.x >= 3, size.y >= 3, size.z >= 3,
              cells.count == size.x * size.y * size.z, cells.count < Int(UInt32.max) else { return nil }
        var marks = [UInt8](repeating: 0, count: cells.count)
        return try withoutActuallyEscaping(isCancelled) { isCancelled in
            try cells.withUnsafeMutableBufferPointer { cellBuffer in
                try marks.withUnsafeMutableBufferPointer { markBuffer in
                    guard let cells = cellBuffer.baseAddress, let marks = markBuffer.baseAddress else { return nil }
                    let work = SolidWork(
                        flags: marks,
                        lattice: Lattice(columns: size.x, rows: size.y, slices: size.z),
                        parallelism: .serial,
                        isCancelled: isCancelled
                    )
                    for z in 1..<(size.z - 1) {
                        try work.checkCancellation()
                        for y in 1..<(size.y - 1) {
                            let row = (z * size.y + y) * size.x
                            for x in 1..<(size.x - 1) where cells[row + x] > 127 { marks[row + x] = Self.inside }
                        }
                    }
                    return try body(work, marks, cells)
                }
            }
        }
    }

    /// Outside samples not connected to the grid's outer layer become 255,
    /// one enclosed piece at a time; a piece of more than `maximumCells`
    /// samples stays outside. The outer layer must be outside. Returns the
    /// cells filled and the pieces kept and filled.
    func fillEnclosedBackground(
        _ cells: inout [UInt8],
        maximumCells: Double = .infinity,
        isCancelled: @Sendable () -> Bool
    ) throws -> (cells: Int, keptComponents: Int, filledComponents: Int) {
        if isCancelled() { throw CancellationError() }
        let size = dimensions
        let count = cells.count
        let blocking = Self.inside | Self.reached
        return try withMarks(of: &cells, isCancelled: isCancelled) { work, marks, cells in
            // The outer layer counts as reached.
            for z in 0..<size.z {
                for y in 0..<size.y {
                    let row = marks + (z * size.y + y) * size.x
                    if z == 0 || z == size.z - 1 || y == 0 || y == size.y - 1 {
                        row.update(repeating: Self.reached, count: size.x)
                    } else {
                        row[0] = Self.reached
                        row[size.x - 1] = Self.reached
                    }
                }
            }
            // Seeds: outside samples of the second layer, all next to the
            // border; one per open run where a whole row lies in that layer.
            var stack: [UInt32] = []
            for z in 1..<(size.z - 1) {
                for y in 1..<(size.y - 1) {
                    let row = (z * size.y + y) * size.x
                    if z == 1 || z == size.z - 2 || y == 1 || y == size.y - 2 {
                        var open = false
                        for x in 1..<(size.x - 1) {
                            let isOpen = marks[row + x] == 0
                            if isOpen, !open { stack.append(UInt32(row + x)) }
                            open = isOpen
                        }
                    } else {
                        stack.append(UInt32(row + 1))
                        stack.append(UInt32(row + size.x - 2))
                    }
                }
            }
            _ = try work.fillSpans(&stack, forbidden: blocking, set: Self.reached, connectsKuhn: true)

            var filled = 0
            var kept = 0
            var pieces = 0
            var runs: [(first: UInt32, last: UInt32)] = []
            for seed in 0..<count {
                if seed & 0xFFFF == 0 { try work.checkCancellation() }
                guard marks[seed] == 0 else { continue }
                runs.removeAll(keepingCapacity: true)
                stack.append(UInt32(seed))
                let piece = try work.fillSpans(
                    &stack, forbidden: blocking, set: Self.reached, connectsKuhn: true
                ) { first, last in
                    runs.append((UInt32(first), UInt32(last)))
                }.count
                if Double(piece) > maximumCells {
                    kept += 1
                    continue
                }
                for run in runs {
                    (cells + Int(run.first)).update(repeating: 255, count: Int(run.last - run.first) + 1)
                }
                filled += piece
                pieces += 1
            }
            return (filled, kept, pieces)
        } ?? (0, 0, 0)
    }

    /// Clears inside pieces smaller than the limit the closure returns, in
    /// cells, for the largest piece's cell count. Inside samples never sit on
    /// the outer layer.
    func removeSmallComponents(
        _ cells: inout [UInt8],
        isCancelled: @Sendable () -> Bool,
        limit: (Int) -> Double
    ) throws -> (components: Int, cells: Int) {
        if isCancelled() { throw CancellationError() }
        let count = cells.count
        return try withMarks(of: &cells, isCancelled: isCancelled) { work, marks, cells in
            var pieces: [(seed: Int, size: Int)] = []
            var stack: [UInt32] = []
            for seed in 0..<count {
                if seed & 0xFFFF == 0 { try work.checkCancellation() }
                guard marks[seed] == Self.inside else { continue }
                stack.append(UInt32(seed))
                let size = try work.fillSpans(
                    &stack, required: Self.inside, forbidden: Self.reached, set: Self.reached, connectsKuhn: true
                ).count
                pieces.append((seed, size))
            }
            let minimum = limit(pieces.map(\.size).max() ?? 0)
            var removed = (components: 0, cells: 0)
            for piece in pieces where Double(piece.size) < minimum {
                removed.components += 1
                removed.cells += piece.size
                stack.append(UInt32(piece.seed))
                _ = try work.fillSpans(
                    &stack, required: Self.inside | Self.reached, forbidden: 0,
                    clear: Self.inside | Self.reached, connectsKuhn: true
                ) { first, last in
                    (cells + first).update(repeating: 0, count: last - first + 1)
                }
            }
            return removed
        } ?? (0, 0)
    }
}
