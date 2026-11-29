// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import CryptoKit
import XCTest
import simd
@testable import DentalSurfaceKit

/// The November 10 speed-ups of the dental segment surface build leave every
/// output as it was: the bit-board simple-point test, the row-at-a-time floods
/// of the label-grid cleanup and of the piece pruning, and the word-at-a-time
/// scan inside the span flood are each compared with the code they replaced
/// (kept here as references) or with a plain voxel-queue flood, and whole
/// builds are compared with digests recorded from the code before the change.
final class DentalSurfaceMeshingParityNov10Tests: XCTestCase {
    // MARK: - Simple points

    func testSimplePointBitBoardMatchesTheNeighbourWalkItReplaced() {
        var checked = 0
        var mismatches: [UInt32] = []
        func check(_ bits: UInt32) {
            let object = (0..<27).map { bits >> UInt32($0) & 1 != 0 }
            let expected = ReferenceSimplePoint.isSimple(object)
            if SimplePoint.isSimple(objectBits: bits) != expected || SimplePoint.isSimple(object) != expected {
                mismatches.append(bits)
            }
            checked += 1
        }
        // Every neighbourhood with at most three object neighbours or at
        // most three background neighbours, with the centre set and clear.
        let neighbours = (0..<27).filter { $0 != 13 }
        var sparse: [UInt32] = [0]
        for i in neighbours.indices {
            let a = UInt32(1) << UInt32(neighbours[i])
            sparse.append(a)
            for j in (i + 1)..<neighbours.count {
                let b = a | UInt32(1) << UInt32(neighbours[j])
                sparse.append(b)
                for k in (j + 1)..<neighbours.count { sparse.append(b | UInt32(1) << UInt32(neighbours[k])) }
            }
        }
        let all: UInt32 = 0x7FF_FFFF
        for bits in sparse {
            check(bits)
            check(bits | 1 << 13)
            check(all & ~bits)
            check(all & ~bits & ~(1 << 13))
        }
        // Every pattern confined to one of the three planes through the
        // centre, and to the two layers either side of it.
        for pattern in UInt32(0)..<(1 << 9) {
            var x: UInt32 = 0, y: UInt32 = 0, z: UInt32 = 0
            for bit in 0..<9 where pattern >> UInt32(bit) & 1 != 0 {
                let u = bit % 3, v = bit / 3
                x |= 1 << UInt32(v * 9 + u * 3 + 1)
                y |= 1 << UInt32(v * 9 + 3 + u)
                z |= 1 << UInt32(9 + v * 3 + u)
            }
            for bits in [x, y, z, pattern, pattern << 18, pattern | pattern << 18] { check(bits) }
        }
        // And a spread of dense ones. (All 2^27 neighbourhoods were compared
        // in an optimised probe when the bit board was written.)
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        for _ in 0..<60_000 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            check(UInt32(truncatingIfNeeded: state >> 33) & all)
        }
        XCTAssertGreaterThan(checked, 70_000)
        XCTAssertEqual(mismatches, [])
    }

    // MARK: - Piece pruning

    func testPiecePruningMatchesTheVoxelQueueFlood() throws {
        var random = Generator(seed: 11)
        for round in 0..<24 {
            let columns = 9 + random.next(below: 30), rows = 5 + random.next(below: 14), slices = 4 + random.next(below: 9)
            // Some crops stick out of the source volume, as a padded crop does.
            let crop = SourceVoxelCrop(
                minimumX: random.next(below: 9) - 3, minimumY: random.next(below: 9) - 3,
                minimumZ: random.next(below: 9) - 3, columns: columns, rows: rows, slices: slices
            )
            let density = [8, 20, 35, 60][round % 4]
            var values = [UInt8](repeating: 0, count: crop.voxelCount)
            for z in 1..<(slices - 1) {
                for y in 1..<(rows - 1) {
                    // Whole rows now and then, so runs are longer than a word.
                    let solidRow = random.next(below: 9) == 0
                    for x in 1..<(columns - 1) where solidRow || random.next(below: 100) < density {
                        values[(z * rows + y) * columns + x] = 1
                    }
                }
            }
            let source = (columns: 28, rows: 14, slices: 9)
            var anchors: [VoxelMask] = []
            for _ in 0..<(round % 3) {
                var mask = VoxelMask(columns: source.columns, rows: source.rows, slices: source.slices)
                for _ in 0..<(1 + random.next(below: 6)) {
                    _ = mask.insert(random.next(below: mask.voxelCount))
                }
                anchors.append(mask)
            }
            let solid = SolidVoxelGrid(
                crop: crop, values: values, spacing: VoxelSpacing(row: 0.3, column: 0.3, slice: 0.3),
                sourceColumns: source.columns, sourceRows: source.rows, sourceSlices: source.slices
            )
            var expected = solid
            let expectedRemoved = Self.referenceKeepPiecesTouching(anchors, in: &expected)
            var pruned = solid
            let removed = try DentalSmoothSurfaceBuilder.keepPiecesTouching(anchors, in: &pruned, isCancelled: { false })
            XCTAssertEqual(pruned.values, expected.values, "round \(round)")
            XCTAssertEqual(removed.pieces, expectedRemoved.pieces, "round \(round)")
            XCTAssertEqual(removed.voxels, expectedRemoved.voxels, "round \(round)")
        }
        // Cancellation still stops the flood.
        var grid = SolidVoxelGrid(
            crop: SourceVoxelCrop(minimumX: 0, minimumY: 0, minimumZ: 0, columns: 5, rows: 5, slices: 5),
            values: (0..<125).map { $0 == 62 ? 1 : 0 }, spacing: VoxelSpacing(row: 1, column: 1, slice: 1),
            sourceColumns: 5, sourceRows: 5, sourceSlices: 5
        )
        XCTAssertThrowsError(
            try DentalSmoothSurfaceBuilder.keepPiecesTouching([], in: &grid, isCancelled: { true })
        ) { XCTAssertTrue($0 is CancellationError) }
    }

    /// `keepPiecesTouching` as it was: a 26-neighbour voxel queue.
    private static func referenceKeepPiecesTouching(
        _ anchors: [VoxelMask], in solid: inout SolidVoxelGrid
    ) -> (pieces: Int, voxels: Int) {
        let crop = solid.crop
        let columns = crop.columns
        let plane = crop.columns * crop.rows
        var offsets: [Int] = []
        for dz in -1...1 {
            for dy in -1...1 {
                for dx in -1...1 where dx != 0 || dy != 0 || dz != 0 {
                    offsets.append(dz * plane + dy * columns + dx)
                }
            }
        }
        var removed = (pieces: 0, voxels: 0)
        var piece: [Int] = []
        for seed in 0..<solid.values.count where solid.values[seed] == 1 {
            solid.values[seed] = 2
            piece = [seed]
            var anchored = false
            var cursor = 0
            while cursor < piece.count {
                let index = piece[cursor]
                cursor += 1
                if !anchored {
                    let z = index / plane
                    let y = (index - z * plane) / columns
                    let x = index - z * plane - y * columns
                    anchored = anchors.contains {
                        $0.contains(x: crop.minimumX + x, y: crop.minimumY + y, z: crop.minimumZ + z)
                    }
                }
                for offset in offsets where solid.values[index + offset] == 1 {
                    solid.values[index + offset] = 2
                    piece.append(index + offset)
                }
            }
            if !anchored {
                removed.pieces += 1
                removed.voxels += piece.count
                for index in piece { solid.values[index] = 0 }
            }
        }
        for index in 0..<solid.values.count where solid.values[index] == 2 { solid.values[index] = 1 }
        return removed
    }

    // MARK: - Label-grid cleanup

    func testLabelGridCleanupMatchesTheSampleQueueFloods() throws {
        // Label cells on the source voxels, so the occupancy is the solid.
        let columns = 46, rows = 38, slices = 30, pitch = 0.4
        let volume = SurfaceParityFixture.volume(
            voxels: [UInt16](repeating: 1_000, count: columns * rows * slices),
            columns: columns, rows: rows, slices: slices, pitch: pitch
        )
        let geometry = SurfaceParityFixture.geometry(
            columns: columns, rows: rows, slices: slices, pitch: pitch, lateralCell: pitch, axialCell: pitch
        )
        let cellVolume = pitch * pitch * pitch
        var random = Generator(seed: 5)
        var filledPieces = 0, keptPieces = 0, removedPieces = 0
        for round in 0..<10 {
            // Hollow and solid balls, specks that touch only along diagonals,
            // and pores through the walls.
            var values = [UInt8](repeating: 0, count: columns * rows * slices)
            func set(_ x: Int, _ y: Int, _ z: Int, _ value: UInt8) {
                guard x >= 2, y >= 2, z >= 2, x < columns - 2, y < rows - 2, z < slices - 2 else { return }
                values[(z * rows + y) * columns + x] = value
            }
            for _ in 0..<(6 + round) {
                let centre = SIMD3(random.next(below: columns), random.next(below: rows), random.next(below: slices))
                let radius = 2 + random.next(below: 6)
                let hollow = random.next(below: 3) != 0 ? max(radius - 1 - random.next(below: 2), 0) : 0
                for z in (centre.z - radius)...(centre.z + radius) {
                    for y in (centre.y - radius)...(centre.y + radius) {
                        for x in (centre.x - radius)...(centre.x + radius) {
                            let d = (x - centre.x) * (x - centre.x) + (y - centre.y) * (y - centre.y)
                                + (z - centre.z) * (z - centre.z)
                            if d <= radius * radius, d >= hollow * hollow { set(x, y, z, 1) }
                        }
                    }
                }
            }
            for _ in 0..<400 {
                set(random.next(below: columns), random.next(below: rows), random.next(below: slices),
                    UInt8(random.next(below: 4) == 0 ? 0 : 1))
            }
            let solid = SolidVoxelGrid(
                crop: SourceVoxelCrop(minimumX: 0, minimumY: 0, minimumZ: 0, columns: columns, rows: rows, slices: slices),
                values: values, spacing: volume.info.spacing,
                sourceColumns: columns, sourceRows: rows, sourceSlices: slices
            )
            var rawOptions = SegmentSolidPreparation.OccupancyOptions()
            rawOptions.fillsEnclosedBackground = false
            let raw = try SegmentSolidPreparation.labelGridOccupancyDetails(
                of: solid, segmentationGeometry: geometry, volume: volume, options: rawOptions
            )
            let dimensions = SIMD3(raw.grid.columns, raw.grid.rows, raw.grid.slices)

            let settings: [(maximumFilled: Double, minimum: Double, fraction: Double)] = [
                (.infinity, 0, 0), (.infinity, 6 * cellVolume, 0), (9 * cellVolume, 0, 0.02),
                (40 * cellVolume, 30 * cellVolume, 0.5), (0, 2 * cellVolume, 0)
            ]
            for (index, setting) in settings.enumerated() {
                var cells = raw.grid.values
                let filled = Self.referenceFillEnclosedBackground(
                    &cells, dimensions: dimensions, maximumCells: setting.maximumFilled / cellVolume
                )
                var removed = (components: 0, cells: 0)
                if setting.minimum > 0 || setting.fraction > 0 {
                    removed = Self.referenceRemoveSmallComponents(&cells, dimensions: dimensions) { largest in
                        max(setting.minimum / cellVolume, setting.fraction * Double(largest))
                    }
                }
                let expected = Self.cropped(cells, dimensions: dimensions)

                var options = SegmentSolidPreparation.OccupancyOptions()
                options.maximumFilledBackgroundVolume = setting.maximumFilled
                options.minimumComponentVolume = setting.minimum
                options.minimumComponentFractionOfLargest = setting.fraction
                let context = "round \(round), setting \(index)"
                guard let expected else {
                    XCTAssertThrowsError(try SegmentSolidPreparation.labelGridOccupancyDetails(
                        of: solid, segmentationGeometry: geometry, volume: volume, options: options
                    ), context)
                    continue
                }
                // Split across cores and on one: the floods give the same grid.
                for parallelism in [SegmentSolidPreparation.Parallelism.automatic, .serial] {
                    let result = try SegmentSolidPreparation.labelGridOccupancyDetails(
                        of: solid, segmentationGeometry: geometry, volume: volume, options: options,
                        parallelism: parallelism
                    )
                    XCTAssertEqual(
                        SIMD3(result.grid.columns, result.grid.rows, result.grid.slices), expected.size, context
                    )
                    XCTAssertEqual(result.grid.values, expected.values, context)
                    XCTAssertEqual(result.labelIndexOrigin, raw.labelIndexOrigin &+ expected.start, context)
                    XCTAssertEqual(result.filledBackgroundCellCount, filled.cells, context)
                    XCTAssertEqual(result.filledBackgroundCount, filled.filledComponents, context)
                    XCTAssertEqual(result.keptEnclosedBackgroundCount, filled.keptComponents, context)
                    XCTAssertEqual(result.removedComponentCount, removed.components, context)
                    XCTAssertEqual(result.removedComponentCellCount, removed.cells, context)
                }
                filledPieces += filled.filledComponents
                keptPieces += filled.keptComponents
                removedPieces += removed.components
            }
        }
        // The fixtures exercise every branch of the cleanup.
        XCTAssertGreaterThan(filledPieces, 20)
        XCTAssertGreaterThan(keptPieces, 5)
        XCTAssertGreaterThan(removedPieces, 20)
    }

    private static let kuhnSteps: [SIMD3<Int>] = {
        let positive = [SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1), SIMD3(1, 1, 0),
                        SIMD3(1, 0, 1), SIMD3(0, 1, 1), SIMD3(1, 1, 1)]
        return positive + positive.map { 0 &- $0 }
    }()

    /// Pieces of samples on one side of 127.5, joined along the fourteen
    /// Kuhn edges, found with a sample queue as the cleanup used to.
    private static func pieces(
        of cells: [UInt8], dimensions: SIMD3<Int>, inside: Bool, reached: inout [Bool]
    ) -> [[Int]] {
        let offsets = kuhnSteps.map { ($0.z * dimensions.y + $0.y) * dimensions.x + $0.x }
        var result: [[Int]] = []
        for seed in cells.indices where !reached[seed] && (cells[seed] > 127) == inside {
            reached[seed] = true
            var piece = [seed]
            var cursor = 0
            while cursor < piece.count {
                let index = piece[cursor]
                cursor += 1
                for offset in offsets {
                    let neighbour = index + offset
                    // Samples on the outer layer are all outside and reached.
                    if !reached[neighbour], (cells[neighbour] > 127) == inside {
                        reached[neighbour] = true
                        piece.append(neighbour)
                    }
                }
            }
            result.append(piece)
        }
        return result
    }

    private static func referenceFillEnclosedBackground(
        _ cells: inout [UInt8], dimensions: SIMD3<Int>, maximumCells: Double
    ) -> (cells: Int, keptComponents: Int, filledComponents: Int) {
        // The outer layer is outside; everything joined to it is too.
        var reached = [Bool](repeating: false, count: cells.count)
        var border: [Int] = []
        for z in 0..<dimensions.z {
            for y in 0..<dimensions.y {
                for x in 0..<dimensions.x where x == 0 || y == 0 || z == 0
                    || x == dimensions.x - 1 || y == dimensions.y - 1 || z == dimensions.z - 1 {
                    let index = (z * dimensions.y + y) * dimensions.x + x
                    reached[index] = true
                    border.append(index)
                }
            }
        }
        let steps = kuhnSteps
        var cursor = 0
        while cursor < border.count {
            let index = border[cursor]
            cursor += 1
            let x = index % dimensions.x, y = index / dimensions.x % dimensions.y, z = index / (dimensions.x * dimensions.y)
            for step in steps {
                let nx = x + step.x, ny = y + step.y, nz = z + step.z
                guard nx >= 0, ny >= 0, nz >= 0, nx < dimensions.x, ny < dimensions.y, nz < dimensions.z else { continue }
                let neighbour = (nz * dimensions.y + ny) * dimensions.x + nx
                if !reached[neighbour], cells[neighbour] <= 127 {
                    reached[neighbour] = true
                    border.append(neighbour)
                }
            }
        }
        var filled = 0, kept = 0, count = 0
        for piece in pieces(of: cells, dimensions: dimensions, inside: false, reached: &reached) {
            if Double(piece.count) > maximumCells {
                kept += 1
                continue
            }
            for index in piece { cells[index] = 255 }
            filled += piece.count
            count += 1
        }
        return (filled, kept, count)
    }

    private static func referenceRemoveSmallComponents(
        _ cells: inout [UInt8], dimensions: SIMD3<Int>, limit: (Int) -> Double
    ) -> (components: Int, cells: Int) {
        var reached = [Bool](repeating: false, count: cells.count)
        let found = pieces(of: cells, dimensions: dimensions, inside: true, reached: &reached)
        let minimum = limit(found.map(\.count).max() ?? 0)
        var removed = (components: 0, cells: 0)
        for piece in found where Double(piece.count) < minimum {
            removed.components += 1
            removed.cells += piece.count
            for index in piece { cells[index] = 0 }
        }
        return removed
    }

    /// The inside cells and one cell around them, as the occupancy is cropped.
    private static func cropped(
        _ cells: [UInt8], dimensions: SIMD3<Int>
    ) -> (values: [UInt8], size: SIMD3<Int>, start: SIMD3<Int>)? {
        var low = SIMD3<Int>(repeating: .max), high = SIMD3<Int>(repeating: .min)
        for z in 0..<dimensions.z {
            for y in 0..<dimensions.y {
                for x in 0..<dimensions.x where cells[(z * dimensions.y + y) * dimensions.x + x] > 127 {
                    low = pointwiseMin(low, SIMD3(x, y, z))
                    high = pointwiseMax(high, SIMD3(x, y, z))
                }
            }
        }
        guard low.x <= high.x else { return nil }
        let start = low &- 1, size = high &- low &+ 3
        var values = [UInt8](repeating: 0, count: size.x * size.y * size.z)
        for z in 0..<size.z {
            for y in 0..<size.y {
                for x in 0..<size.x {
                    values[(z * size.y + y) * size.x + x]
                        = cells[((start.z + z) * dimensions.y + start.y + y) * dimensions.x + start.x + x]
                }
            }
        }
        return (values, size, start)
    }

    // MARK: - Span floods in preparation

    func testPreparationFloodsMatchVoxelQueueFloods() throws {
        var random = Generator(seed: 23)
        var cavities = 0, dropped = 0
        for round in 0..<12 {
            let columns = 20 + random.next(below: 28), rows = 9 + random.next(below: 12), slices = 7 + random.next(below: 8)
            var mask = VoxelMask(columns: columns, rows: rows, slices: slices)
            // Boxes with walls one voxel thick (long runs, enclosed rooms,
            // some open at the scan edge), pierced here and there, and noise.
            for _ in 0..<(3 + round % 4) {
                let low = SIMD3(random.next(below: columns) - 2, random.next(below: rows) - 2, random.next(below: slices) - 2)
                let size = SIMD3(3 + random.next(below: 22), 3 + random.next(below: 7), 3 + random.next(below: 5))
                for z in low.z..<(low.z + size.z) {
                    for y in low.y..<(low.y + size.y) {
                        for x in low.x..<(low.x + size.x)
                        where x == low.x || y == low.y || z == low.z
                            || x == low.x + size.x - 1 || y == low.y + size.y - 1 || z == low.z + size.z - 1 {
                            guard x >= 0, y >= 0, z >= 0, x < columns, y < rows, z < slices,
                                  random.next(below: 300) != 0 else { continue }
                            _ = mask.insert(mask.linearIndex(x: x, y: y, z: z))
                        }
                    }
                }
            }
            for _ in 0..<(columns * rows * slices / 40) {
                _ = mask.insert(random.next(below: mask.voxelCount))
            }
            var options = SegmentSolidPreparation.Options()
            options.minimumComponentVolume = round % 3 == 0 ? 0 : Double(1 + round % 5)
            options.minimumComponentFractionOfLargest = round % 4 == 1 ? 0.01 : 0
            options.componentConnectivity = round % 2 == 0 ? .full : .kuhn
            let spacing = VoxelSpacing(row: 1, column: 1, slice: 1)
            let expected = Self.referenceFilledSolid(mask, options: options)
            for parallelism in [SegmentSolidPreparation.Parallelism.automatic, .serial] {
                let result = try SegmentSolidPreparation.prepare(
                    mask: mask, spacing: spacing, options: options, parallelism: parallelism
                )
                let context = "round \(round)"
                XCTAssertEqual(result.grid.voxelMask(), expected.solid, context)
                XCTAssertEqual(result.report.filledCavityCount, expected.cavities, context)
                XCTAssertEqual(result.report.filledCavityVoxelCount, expected.cavityVoxels, context)
                XCTAssertEqual(result.report.removedComponentCount, expected.removedPieces, context)
                XCTAssertEqual(result.report.removedComponentVoxelCount, expected.removedVoxels, context)
                XCTAssertEqual(result.report.finalComponentCount, expected.keptPieces, context)
                XCTAssertEqual(result.report.finalVoxelCount, expected.solid.count, context)
            }
            cavities += expected.cavities
            dropped += expected.removedPieces
        }
        XCTAssertGreaterThan(cavities, 10)
        XCTAssertGreaterThan(dropped, 20)
    }

    /// What `prepare` does without a closing, with voxel queues: background
    /// that a face-connected flood from outside the scan cannot reach is
    /// filled, then pieces below the size limit are dropped.
    private static func referenceFilledSolid(
        _ mask: VoxelMask, options: SegmentSolidPreparation.Options
    ) -> (solid: VoxelMask, cavities: Int, cavityVoxels: Int, removedPieces: Int, removedVoxels: Int, keptPieces: Int) {
        // One layer of padding stands for everything outside the scan.
        let size = SIMD3(mask.columns + 2, mask.rows + 2, mask.slices + 2)
        func index(_ p: SIMD3<Int>) -> Int { (p.z * size.y + p.y) * size.x + p.x }
        func inGrid(_ p: SIMD3<Int>) -> Bool { all(p .>= 0) && all(p .< size) }
        var solid = [Bool](repeating: false, count: size.x * size.y * size.z)
        mask.forEachSetVoxel { x, y, z in solid[index(SIMD3(x + 1, y + 1, z + 1))] = true }
        let faces = [SIMD3(1, 0, 0), SIMD3(-1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, -1, 0), SIMD3(0, 0, 1), SIMD3(0, 0, -1)]
        var neighbours26: [SIMD3<Int>] = []
        for z in -1...1 { for y in -1...1 { for x in -1...1 where x != 0 || y != 0 || z != 0 { neighbours26.append(SIMD3(x, y, z)) } } }
        let kuhn = kuhnSteps

        func flood(from seed: SIMD3<Int>, steps: [SIMD3<Int>], visited: inout [Bool], open: (Int) -> Bool) -> [Int] {
            visited[index(seed)] = true
            var queue = [seed]
            var cursor = 0
            while cursor < queue.count {
                let point = queue[cursor]
                cursor += 1
                for step in steps {
                    let next = point &+ step
                    guard inGrid(next), !visited[index(next)], open(index(next)) else { continue }
                    visited[index(next)] = true
                    queue.append(next)
                }
            }
            return queue.map(index)
        }

        var visited = [Bool](repeating: false, count: solid.count)
        _ = flood(from: SIMD3(0, 0, 0), steps: faces, visited: &visited) { !solid[$0] }
        var cavities = 0, cavityVoxels = 0
        for z in 1...mask.slices {
            for y in 1...mask.rows {
                for x in 1...mask.columns where !solid[index(SIMD3(x, y, z))] && !visited[index(SIMD3(x, y, z))] {
                    let cavity = flood(from: SIMD3(x, y, z), steps: faces, visited: &visited) { !solid[$0] }
                    cavities += 1
                    cavityVoxels += cavity.count
                    for voxel in cavity { solid[voxel] = true }
                }
            }
        }
        let steps = options.componentConnectivity == .full ? neighbours26 : kuhn
        var pieceVisited = [Bool](repeating: false, count: solid.count)
        var found: [[Int]] = []
        for z in 1...mask.slices {
            for y in 1...mask.rows {
                for x in 1...mask.columns where solid[index(SIMD3(x, y, z))] && !pieceVisited[index(SIMD3(x, y, z))] {
                    found.append(flood(from: SIMD3(x, y, z), steps: steps, visited: &pieceVisited) { solid[$0] })
                }
            }
        }
        let largest = found.map(\.count).max() ?? 0
        let minimum = max(options.minimumComponentVolume, options.minimumComponentFractionOfLargest * Double(largest))
        var removedPieces = 0, removedVoxels = 0
        for piece in found where Double(piece.count) < minimum {
            removedPieces += 1
            removedVoxels += piece.count
            for voxel in piece { solid[voxel] = false }
        }
        var result = VoxelMask(columns: mask.columns, rows: mask.rows, slices: mask.slices)
        for z in 1...mask.slices {
            for y in 1...mask.rows {
                for x in 1...mask.columns where solid[index(SIMD3(x, y, z))] {
                    _ = result.insert(result.linearIndex(x: x - 1, y: y - 1, z: z - 1))
                }
            }
        }
        return (result, cavities, cavityVoxels, removedPieces, removedVoxels, found.count - removedPieces)
    }

    // MARK: - Whole builds

    /// Digests of the prepared solid and of the finished surface's vertices
    /// and triangles, recorded from the code before the speed-ups (commit
    /// 97f9a23) on the same fixture. Vertex coordinates are compared bit for
    /// bit.
    func testSmoothBuildsMatchTheSurfacesRecordedBeforeTheSpeedUps() throws {
        let fixture = try SurfaceParityFixture.jaw()
        let expected: [(segments: [DentalSegment], solid: String, surface: String, triangles: Int)] = [
            ([.mandible], "e3b686f921955db23d1b2f15", "bf8095c0f8ecefb7a2afafc0", 133_670),
            ([.lowerTeeth], "c2ab65e6f8a859516ba94fe0", "2c02b8c31d48119161521825", 12_816),
            ([.inferiorAlveolarNerves], "b5fcddc887834932e02846d2", "97a69c6878f9d5936866febc", 12_908),
            ([.mandible, .lowerTeeth], "083171246adbf6f0e9597b26", "5a0cd0b84e5ca96aadfafc82", 135_834)
        ]
        for build in expected {
            let digests = try SurfaceParityFixture.digests(of: build.segments, in: fixture)
            let name = build.segments.map(\.id).joined(separator: " + ")
            XCTAssertEqual(digests.triangles, build.triangles, name)
            XCTAssertEqual(digests.solid, build.solid, name)
            XCTAssertEqual(digests.surface, build.surface, name)
        }
    }

    // MARK: - Slab simplification of a surface that is not finite

    func testSlabSimplificationRefusesNonFinitePositionsInsteadOfTrapping() throws {
        // A sheet of 2 × 24 × 24 triangles, large enough for the slab path
        // with the limit lowered.
        let side = 25
        var sheet = IndexedSurfaceMesh()
        for y in 0..<side {
            for x in 0..<side {
                sheet.positions.append(SIMD3(Float(x) * 0.3, Float(y) * 0.3, Float((x * 7 + y * 3) % 5) * 0.02))
            }
        }
        for y in 0..<(side - 1) {
            for x in 0..<(side - 1) {
                let a = UInt32(y * side + x), b = a + 1, c = a + UInt32(side), d = c + 1
                sheet.indices += [a, b, c, b, d, c]
            }
        }
        let parameters = SurfaceSimplifier.Parameters(
            targetTriangleCount: 200, maximumError: 0.05, relaxedMaximumError: 0.12,
            minimumNormalDot: 0.2, minimumTriangleQuality: 0.02
        )
        func simplify(_ mesh: IndexedSurfaceMesh, concurrent: Bool) throws -> DentalSmoothSurfaceBuilder.SimplifiedSurface {
            try DentalSmoothSurfaceBuilder.simplify(
                mesh, parameters: parameters, slabCount: 4, concurrent: concurrent,
                minimumParallelTriangles: 500, isCancelled: { false }
            )
        }
        XCTAssertNoThrow(try simplify(sheet, concurrent: false))

        for value in [Float.nan, .infinity, -.infinity] {
            for concurrent in [false, true] {
                var broken = sheet
                broken.positions[side * 7 + 3].y = value
                XCTAssertThrowsError(try simplify(broken, concurrent: concurrent), "\(value)") { error in
                    guard case SkullMeshBuildError.invalidVolume = error else {
                        return XCTFail("unexpected error \(error)")
                    }
                }
            }
        }
        // A surface with no extent has no slab axis to bin along; whatever
        // the simplifier makes of it, binning it no longer traps.
        var collapsed = sheet
        collapsed.positions = [SIMD3<Float>](repeating: SIMD3(1, 2, 3), count: sheet.vertexCount)
        _ = try? simplify(collapsed, concurrent: false)
    }

    /// A small deterministic generator, so fixtures are the same on every run.
    private struct Generator {
        var state: UInt64

        init(seed: UInt64) { state = seed &* 0x9E37_79B9_7F4A_7C15 &+ 0x1234_5678_9ABC_DEF1 }

        mutating func next(below bound: Int) -> Int {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int((state >> 33) % UInt64(bound))
        }
    }
}

/// The simple-point test as it was before the bit board: floods over the
/// neighbour slots through adjacency lists.
private enum ReferenceSimplePoint {
    private static func steps(_ lhs: Int, _ rhs: Int) -> (largest: Int, total: Int) {
        let dx = abs(lhs % 3 - rhs % 3)
        let dy = abs(lhs / 3 % 3 - rhs / 3 % 3)
        let dz = abs(lhs / 9 - rhs / 9)
        return (max(dx, dy, dz), dx + dy + dz)
    }

    private static let adjacent26: [[Int]] = (0..<27).map { slot in
        (0..<27).filter { other in other != slot && other != 13 && steps(other, slot).largest <= 1 }
    }
    private static let in18: [Bool] = (0..<27).map { slot in slot != 13 && steps(slot, 13).total <= 2 }
    private static let adjacent6In18: [[Int]] = (0..<27).map { slot in
        (0..<27).filter { other in in18[other] && steps(other, slot).total == 1 }
    }
    private static let faceSlots = [4, 10, 12, 14, 16, 22]

    static func isSimple(_ object: [Bool]) -> Bool {
        var seen = [Bool](repeating: false, count: 27)
        var stack: [Int] = []
        var pieces = 0
        for slot in 0..<27 where slot != 13 && object[slot] && !seen[slot] {
            pieces += 1
            if pieces > 1 { return false }
            seen[slot] = true
            stack.append(slot)
            while let current = stack.popLast() {
                for next in adjacent26[current] where object[next] && !seen[next] {
                    seen[next] = true
                    stack.append(next)
                }
            }
        }
        guard pieces == 1 else { return false }
        for slot in 0..<27 { seen[slot] = false }
        var backgroundPieces = 0
        for face in faceSlots where !object[face] && !seen[face] {
            backgroundPieces += 1
            if backgroundPieces > 1 { return false }
            seen[face] = true
            stack.append(face)
            while let current = stack.popLast() {
                for next in adjacent6In18[current] where !object[next] && !seen[next] {
                    seen[next] = true
                    stack.append(next)
                }
            }
        }
        return backgroundPieces == 1
    }
}

// SURFACE-PARITY-FIXTURE-BEGIN
/// A synthetic lower jaw for whole-build digests: a horseshoe of cortex with
/// pores and a trabecular lattice around unlabelled marrow, teeth with pulp
/// in sockets, a canal through both ends, and specks, labelled on a coarser
/// label grid with soft margins at the class boundaries. No patient data.
enum SurfaceParityFixture {
    struct Jaw {
        var volume: DICOMVolume
        var segmentation: DentalSegmentation
        var masks: [DentalSegment: VoxelMask]
    }

    static func volume(voxels: [UInt16], columns: Int, rows: Int, slices: Int, pitch: Double) -> DICOMVolume {
        DICOMVolume(voxels: voxels, info: DICOMSeriesInfo(
            identity: StudyIdentity(), columns: columns, rows: rows, slices: slices,
            spacing: VoxelSpacing(row: pitch, column: pitch, slice: pitch),
            orientation: .standardAxial, modality: "CT", sourceFileCount: slices, ignoredFileCount: 0,
            photometricInterpretation: "MONOCHROME2", bitsStored: 16, isSigned: false,
            rescaleSlope: 1, rescaleIntercept: -1_000, valueSlope: 1, valueIntercept: -1_000,
            defaultWindowCenter: 500, defaultWindowWidth: 3_000, valueMinimum: -1_000, valueMaximum: 3_000
        ))
    }

    /// A label grid centred on the volume, slightly offset so no cell centre
    /// lands on a rounding tie.
    static func geometry(
        columns: Int, rows: Int, slices: Int, pitch: Double, lateralCell: Double, axialCell: Double
    ) -> DentalSegmentationGeometry {
        let frame = AnatomicalFrame(orientation: .standardAxial)
        let centre = frame.patientOffset(
            x: Double(columns - 1) / 2 * pitch, y: Double(rows - 1) / 2 * pitch, z: Double(slices - 1) / 2 * pitch
        )
        let lateralCount = Int((Double(max(columns, rows)) * pitch / lateralCell).rounded(.up)) + 2
        let superiorCount = Int((Double(slices) * pitch / axialCell).rounded(.up)) + 2
        let half = Double(lateralCount - 1) / 2, halfS = Double(superiorCount - 1) / 2
        return DentalSegmentationGeometry(
            superiorCount: superiorCount, anteriorCount: lateralCount, rightCount: lateralCount,
            superiorOrigin: centre.z - halfS * axialCell + 0.031,
            anteriorOrigin: -centre.y - half * lateralCell + 0.017,
            rightOrigin: -centre.x - half * lateralCell + 0.013,
            superiorSpacing: axialCell, anteriorSpacing: lateralCell, rightSpacing: lateralCell,
            volumeXDirection: frame.xDirection, volumeYDirection: frame.yDirection, volumeZDirection: frame.zDirection
        )
    }

    static func hash(_ x: Int, _ y: Int, _ z: Int) -> UInt32 {
        var h = UInt32(truncatingIfNeeded: x &* 73_856_093) ^ UInt32(truncatingIfNeeded: y &* 19_349_663)
            ^ UInt32(truncatingIfNeeded: z &* 83_492_791)
        h ^= h >> 13
        h = h &* 0x5BD1_E995
        h ^= h >> 15
        return h
    }

    static func jaw() throws -> Jaw {
        let pitch = 0.4
        let columns = 120, rows = 100, slices = 64
        let cx = 24.0, cy = 8.0, archA = 15.0, archB = 26.0, z0 = 12.0
        let halfWidth = 4.2, halfHeight = 6.5, cortex = 1.2
        let meanRadius = (archA + archB) / 2
        let toothRadius = 1.6, socketRadius = 2.0, pulpRadius = 0.6
        let canalRadius = 0.9, canalDz = -2.5
        let sockets: [(Double, Double)] = [0.3, 0.5, 0.7].map { fraction in
            let t = Double.pi * fraction
            return (cx + archA * cos(t), cy + archB * sin(t))
        }
        let specks: [SIMD3<Double>] = [SIMD3(6, 6, 22), SIMD3(44, 4, 4)]

        func label(_ x: Double, _ y: Double, _ z: Double) -> DentalAnatomyLabel {
            let ex = (x - cx) / archA, ey = (y - cy) / archB
            let u = ((ex * ex + ey * ey).squareRoot() - 1) * meanRadius, dz = z - z0
            var nearSocket = false
            for (sx, sy) in sockets {
                let d = ((x - sx) * (x - sx) + (y - sy) * (y - sy)).squareRoot()
                if d <= socketRadius, dz >= 0 { nearSocket = true }
                if d <= toothRadius, dz >= 1, dz <= halfHeight + 5 {
                    let inPulp = d <= pulpRadius && dz >= 2.5 && dz <= halfHeight + 3
                    return inPulp ? .background : .aggregateLowerTeeth
                }
            }
            if y >= cy - 3, u * u + (dz - canalDz) * (dz - canalDz) <= canalRadius * canalRadius {
                return x < cx ? .leftInferiorAlveolarCanal : .rightInferiorAlveolarCanal
            }
            if y >= cy, !nearSocket {
                let bump = 0.3 * sin(x * 1.7) * sin(y * 1.3) * sin(z * 1.9)
                let w = halfWidth + bump, h = halfHeight + bump
                if (u / w) * (u / w) + (dz / h) * (dz / h) <= 1 {
                    let iw = halfWidth - cortex, ih = halfHeight - cortex
                    let inner = (u / iw) * (u / iw) + (dz / ih) * (dz / ih) < 1
                    if !inner || y < cy + cortex {
                        return sin(x * 5.3) * sin(y * 4.7) * sin(z * 5.9) > 0.9 ? .background : .lowerJawbone
                    }
                    let lattice = sin(x * 3.1) * sin(y * 2.9) + sin(y * 3.3) * sin(z * 2.7) + sin(z * 3.5) * sin(x * 2.5)
                    if lattice > 0.7 { return .lowerJawbone }
                }
            }
            for speck in specks where abs(x - speck.x) <= 0.6 && abs(y - speck.y) <= 0.6 && abs(z - speck.z) <= 0.6 {
                return .lowerJawbone
            }
            return .background
        }

        let geometry = geometry(
            columns: columns, rows: rows, slices: slices, pitch: pitch, lateralCell: 0.55, axialCell: 0.42
        )
        var labels = [UInt8](repeating: 0, count: geometry.voxelCount)
        for s in 0..<geometry.superiorCount {
            for a in 0..<geometry.anteriorCount {
                for r in 0..<geometry.rightCount {
                    let p = geometry.volumePoint(superior: s, anterior: a, right: r)
                    labels[geometry.linearIndex(superior: s, anterior: a, right: r)] = label(p.x, p.y, p.z).rawValue
                }
            }
        }
        // A margin for every cell with a face neighbour of another class.
        var margins = DentalSoftMarginsBuilder(voxelCount: labels.count)
        let plane = geometry.anteriorCount * geometry.rightCount
        let steps = [1, -1, geometry.rightCount, -geometry.rightCount, plane, -plane]
        for s in 1..<(geometry.superiorCount - 1) {
            for a in 1..<(geometry.anteriorCount - 1) {
                for r in 1..<(geometry.rightCount - 1) {
                    let index = geometry.linearIndex(superior: s, anterior: a, right: r)
                    guard let own = DentalSoftMargins.sourceClass(forRetainedLabel: labels[index]) else { continue }
                    for step in steps {
                        guard let other = DentalSoftMargins.sourceClass(forRetainedLabel: labels[index + step]),
                              other != own else { continue }
                        let margin = Float(hash(r, a, s) % 1_000) / 1_000 * 9
                        if margin < 8 {
                            margins.record(index: index, winner: Int(own), runnerUp: Int(other), logitMargin: margin)
                        }
                        break
                    }
                }
            }
        }
        let segmentation = try DentalSegmentation(geometry: geometry, labels: labels, softMargins: margins.build())

        // Stored 1000 is soft tissue; bone, teeth and the canal read apart,
        // with a little noise, and the lowest slices are air.
        let blank = volume(
            voxels: [UInt16](repeating: 0, count: columns * rows * slices),
            columns: columns, rows: rows, slices: slices, pitch: pitch
        )
        let mapping = try DentalSourceLabelMapping(segmentationGeometry: geometry, volume: blank)
        var voxels = [UInt16](repeating: 0, count: columns * rows * slices)
        for z in 0..<slices {
            for y in 0..<rows {
                for x in 0..<columns {
                    let noise = Int(hash(x, y, z) % 120) - 60
                    var stored = 1_000 + noise
                    switch DentalAnatomyLabel(rawValue: mapping.label(x: x, y: y, z: z, segmentation: segmentation)) {
                    case .some(.lowerJawbone): stored = 2_400 + noise
                    case .some(.aggregateLowerTeeth): stored = 3_400 + noise
                    case .some(.leftInferiorAlveolarCanal), .some(.rightInferiorAlveolarCanal): stored = 950 + noise
                    default: if z < 3 { stored = 20 + Int(hash(x, y, z) % 30) }
                    }
                    voxels[(z * rows + y) * columns + x] = UInt16(stored)
                }
            }
        }
        let volume = volume(voxels: voxels, columns: columns, rows: rows, slices: slices, pitch: pitch)
        let masks = try DentalSourceLabelMapping(segmentationGeometry: geometry, volume: volume)
            .makeMasks(for: [.mandible, .lowerTeeth, .inferiorAlveolarNerves], segmentation: segmentation)
        return Jaw(volume: volume, segmentation: segmentation, masks: masks)
    }

    /// Builds the smooth surface of the segments with their default policy
    /// and digests the prepared solid and the finished surface.
    static func digests(
        of segments: [DentalSegment], in jaw: Jaw
    ) throws -> (solid: String, surface: String, triangles: Int) {
        let result = try DentalSmoothSurfaceBuilder.makeSurface(
            segments: segments, masks: jaw.masks, segmentationGeometry: jaw.segmentation.geometry,
            segmentation: jaw.segmentation, volume: jaw.volume, airThreshold: -500, maximumWorkingBytes: nil,
            policy: segments.count == 1 ? .policy(for: segments[0]) : .combined(for: segments),
            keepsIntermediates: true, isCancelled: { false }
        )
        var solid = SHA256()
        if let grid = result.diagnostics.solid {
            let crop = [grid.crop.minimumX, grid.crop.minimumY, grid.crop.minimumZ,
                        grid.crop.columns, grid.crop.rows, grid.crop.slices].map { Int64($0) }
            crop.withUnsafeBytes { solid.update(bufferPointer: $0) }
            grid.values.withUnsafeBytes { solid.update(bufferPointer: $0) }
        }
        var surface = SHA256()
        result.surface.positions.map { [$0.x.bitPattern, $0.y.bitPattern, $0.z.bitPattern] }.joined()
            .map { $0 }.withUnsafeBytes { surface.update(bufferPointer: $0) }
        result.surface.indices.withUnsafeBytes { surface.update(bufferPointer: $0) }
        func text(_ digest: SHA256.Digest) -> String { digest.prefix(12).map { String(format: "%02x", $0) }.joined() }
        return (text(solid.finalize()), text(surface.finalize()), result.surface.triangleCount)
    }
}
// SURFACE-PARITY-FIXTURE-END
