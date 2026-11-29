// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
import simd
@testable import DentalSurfaceKit

private final class OccupancyComponentCancellationPolls: @unchecked Sendable {
    private let lock = NSLock()
    private var isEnabled = false
    private var calls = 0

    func enable() {
        lock.lock()
        defer { lock.unlock() }
        isEnabled = true
    }

    func next() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard isEnabled else { return false }
        calls += 1
        return calls >= 3
    }
}

final class SegmentSolidPreparationTests: XCTestCase {
    // MARK: Source-grid preparation

    func testImpossibleClosingCropsRejectBeforeAllocatingDistanceKernels() {
        let mask = Self.mask(2, 2, 2) { _, _, _ in true }
        var options = SegmentSolidPreparation.Options()
        options.closingRadiusMillimeters = 0.6
        for spacing in [Self.iso(1e-20), Self.iso(Double.leastNonzeroMagnitude),
                        VoxelSpacing(row: 0.3, column: 1e-20, slice: 0.3)] {
            var stages: [String] = []
            XCTAssertThrowsError(try SegmentSolidPreparation.prepare(mask: mask, spacing: spacing,
                options: options, stageObserver: { stages.append($0) })) { error in
                guard case SkullMeshBuildError.invalidVolume = error else { return XCTFail("\(error)") }
            }
            XCTAssertTrue(stages.isEmpty, "Reject before allocating or painting the padded crop")
        }
    }

    func testZeroClosingAndInactiveDetectionKeepTheirBoundedTinyPitchBehavior() throws {
        let mask = Self.mask(2, 2, 2) { _, _, _ in true }
        for pitch in [1e-20, 1e-200] {
            let tiny = try SegmentSolidPreparation.prepare(mask: mask, spacing: Self.iso(pitch))
            XCTAssertEqual(tiny.grid.voxelMask(), mask)
        }
        var options = SegmentSolidPreparation.Options()
        options.closingRadiusMillimeters = 1e-4
        options.cavityDetectionRadiusMillimeters = 10
        XCTAssertThrowsError(try SegmentSolidPreparation.prepare(mask: mask, spacing: Self.iso(1e-4), options: options))
        options.fillEnclosedCavities = false
        XCTAssertNoThrow(try SegmentSolidPreparation.prepare(mask: mask, spacing: Self.iso(1e-4), options: options))
    }

    func testHollowShellMarrowBecomesSolid() throws {
        let size = 30
        let shell = Self.mask(size, size, size) { x, y, z in
            (36.0...100.0).contains(Self.squaredDistance(x, y, z, from: 15))
        }
        let marrowCount = Self.count(size, size, size) { x, y, z in
            Self.squaredDistance(x, y, z, from: 15) < 36
        }

        let (grid, report) = try SegmentSolidPreparation.prepare(mask: shell, spacing: Self.iso(0.5))
        XCTAssertEqual(report.sourceVoxelCount, shell.count)
        XCTAssertEqual(report.filledCavityCount, 1)
        XCTAssertEqual(report.filledCavityVoxelCount, marrowCount)
        XCTAssertEqual(report.finalVoxelCount, shell.count + marrowCount)
        XCTAssertEqual(report.finalComponentCount, 1)
        XCTAssertEqual(grid.occupiedVoxelCount, report.finalVoxelCount)
        XCTAssertTrue(grid.contains(x: 15, y: 15, z: 15))

        var options = SegmentSolidPreparation.Options()
        options.fillEnclosedCavities = false
        let (hollow, hollowReport) = try SegmentSolidPreparation.prepare(
            mask: shell, spacing: Self.iso(0.5), options: options
        )
        XCTAssertEqual(hollowReport.filledCavityCount, 0)
        XCTAssertEqual(hollow.occupiedVoxelCount, shell.count)
        XCTAssertFalse(hollow.contains(x: 15, y: 15, z: 15))
        XCTAssertEqual(hollow.voxelMask(), shell)
    }

    func testSealingToothPlugsSocketButStaysOutOfTheJaw() throws {
        let size = 32
        // A socket runs from the marrow out through the top of the shell.
        func inSocket(_ x: Int, _ y: Int, _ z: Int) -> Bool {
            abs(x - 15) <= 1 && abs(y - 15) <= 1 && z >= 15
        }
        let jaw = Self.mask(size, size, size) { x, y, z in
            (36.0...100.0).contains(Self.squaredDistance(x, y, z, from: 15)) && !inSocket(x, y, z)
        }
        let tooth = Self.mask(size, size, size) { x, y, z in inSocket(x, y, z) && z >= 20 && z <= 28 }
        // A hollow crown outside the jaw: its pulp chamber is enclosed by the
        // tooth alone and must not become jaw bone.
        let crown = Self.mask(size, size, size) { x, y, z in
            (1...5).contains(x) && (1...5).contains(y) && (24...28).contains(z)
                && !(x == 3 && y == 3 && z == 26)
        }

        let (open, openReport) = try SegmentSolidPreparation.prepare(mask: jaw, spacing: Self.iso(0.3))
        XCTAssertEqual(openReport.filledCavityCount, 0, "The socket connects the marrow to the outside")
        XCTAssertFalse(open.contains(x: 15, y: 15, z: 10))

        var options = SegmentSolidPreparation.Options()
        options.sealingMasks = [tooth, crown]
        let (sealed, report) = try SegmentSolidPreparation.prepare(mask: jaw, spacing: Self.iso(0.3), options: options)
        XCTAssertEqual(report.filledCavityCount, 1)
        XCTAssertEqual(report.sealingCavityCount, 1, "The pulp chamber belongs to the tooth")
        XCTAssertTrue(sealed.contains(x: 15, y: 15, z: 10), "Marrow is filled")
        XCTAssertTrue(sealed.contains(x: 15, y: 15, z: 19), "The socket below the root is marrow too")
        for z in 20...28 {
            XCTAssertFalse(sealed.contains(x: 15, y: 15, z: z), "Tooth voxels stay out of the jaw (z \(z))")
        }
        XCTAssertFalse(sealed.contains(x: 3, y: 3, z: 26))
        XCTAssertFalse(sealed.contains(x: 2, y: 2, z: 25))
        tooth.forEachSetVoxel { x, y, z in XCTAssertFalse(sealed.contains(x: x, y: y, z: z)) }
        XCTAssertEqual(report.finalVoxelCount, jaw.count + report.filledCavityVoxelCount)
        XCTAssertEqual(report.finalComponentCount, 1)
    }

    func testClosingBridgesNextToTheJawButNotBetweenTeeth() throws {
        let size = 40
        // A hollow jaw with two sockets. Each root sits one empty voxel inside
        // its socket wall (a ligament gap), and the crowns above the jaw are
        // one voxel apart.
        func socket(_ x: Int, _ y: Int, centre: Int) -> Bool { abs(x - centre) <= 2 && abs(y - 14) <= 2 }
        let jaw = Self.mask(size, size, size) { x, y, z in
            guard (5...34).contains(x), (5...34).contains(y), (5...20).contains(z) else { return false }
            let cortex = x <= 6 || x >= 33 || y <= 6 || y >= 33 || z <= 6 || z >= 19
            return cortex && !(z >= 19 && (socket(x, y, centre: 14) || socket(x, y, centre: 20)))
        }
        let teeth = Self.mask(size, size, size) { x, y, z in
            guard abs(y - 14) <= 1, (15...28).contains(z) else { return false }
            if z >= 23 { return (12...16).contains(x) || (18...22).contains(x) }
            return abs(x - 14) <= 1 || abs(x - 20) <= 1
        }
        var options = SegmentSolidPreparation.Options()
        options.sealingMasks = [teeth]
        let (leaky, leakyReport) = try SegmentSolidPreparation.prepare(mask: jaw, spacing: Self.iso(0.5), options: options)
        XCTAssertEqual(leakyReport.filledCavityCount, 0, "Marrow leaks out through the ligament gaps")
        XCTAssertFalse(leaky.contains(x: 25, y: 25, z: 12))

        // 0.75 mm reaches the ring's diagonal corners (0.71 mm); the crowns'
        // 0.5 mm gap is bridged too, but 1.5 mm above the bone.
        options.closingRadiusMillimeters = 0.75
        let (grid, report) = try SegmentSolidPreparation.prepare(mask: jaw, spacing: Self.iso(0.5), options: options)
        XCTAssertEqual(report.filledCavityCount, 1)
        XCTAssertTrue(grid.contains(x: 25, y: 25, z: 12), "Marrow is filled")
        XCTAssertTrue(grid.contains(x: 12, y: 14, z: 19), "The ligament gap next to bone is bridged")
        XCTAssertFalse(grid.contains(x: 17, y: 14, z: 25), "No fin where two crowns nearly touch")
        teeth.forEachSetVoxel { x, y, z in XCTAssertFalse(grid.contains(x: x, y: y, z: z)) }
        jaw.forEachSetVoxel { x, y, z in XCTAssertTrue(grid.contains(x: x, y: y, z: z)) }
        XCTAssertEqual(report.finalComponentCount, 1)
    }

    func testUnionMasksJoinTheResult() throws {
        let jaw = Self.mask(20, 20, 20) { x, y, z in (3...16).contains(x) && (3...16).contains(y) && (3...9).contains(z) }
        let tooth = Self.mask(20, 20, 20) { x, y, z in (8...10).contains(x) && (8...10).contains(y) && (10...15).contains(z) }

        var union = SegmentSolidPreparation.Options()
        union.unionMasks = [tooth]
        let (merged, report) = try SegmentSolidPreparation.prepare(mask: jaw, spacing: Self.iso(0.5), options: union)
        XCTAssertEqual(report.sourceVoxelCount, jaw.count + tooth.count)
        XCTAssertEqual(merged.occupiedVoxelCount, jaw.count + tooth.count)
        XCTAssertTrue(merged.contains(x: 9, y: 9, z: 15))

        var sealing = SegmentSolidPreparation.Options()
        sealing.sealingMasks = [tooth]
        let (alone, _) = try SegmentSolidPreparation.prepare(mask: jaw, spacing: Self.iso(0.5), options: sealing)
        XCTAssertEqual(alone.occupiedVoxelCount, jaw.count)
        XCTAssertFalse(alone.contains(x: 9, y: 9, z: 15))
    }

    func testCarvedCanalOpenAtBothEndsStaysATunnelAndEnclosedCarveIsRefilled() throws {
        let (columns, rows, slices) = (40, 30, 30)
        let box = Self.mask(columns, rows, slices) { x, y, z in
            (10...29).contains(x) && (10...20).contains(y) && (10...20).contains(z)
        }
        let tunnel = Self.mask(columns, rows, slices) { x, y, z in abs(y - 15) <= 1 && abs(z - 15) <= 1 }
        let enclosed = Self.mask(columns, rows, slices) { x, y, z in
            (14...25).contains(x) && abs(y - 12) <= 1 && abs(z - 18) <= 1
        }
        let tunnelInBox = Self.count(columns, rows, slices) { x, y, z in
            box.contains(x: x, y: y, z: z) && tunnel.contains(x: x, y: y, z: z)
        }

        var options = SegmentSolidPreparation.Options()
        options.carveMasks = [tunnel, enclosed]
        let (grid, report) = try SegmentSolidPreparation.prepare(mask: box, spacing: Self.iso(0.4), options: options)
        XCTAssertEqual(report.carvedVoxelCount, tunnelInBox + enclosed.count)
        XCTAssertEqual(report.refilledCavityCount, 1)
        XCTAssertEqual(report.refilledVoxelCount, enclosed.count)
        XCTAssertEqual(report.finalVoxelCount, box.count - tunnelInBox)
        for x in 10...29 {
            XCTAssertFalse(grid.contains(x: x, y: 15, z: 15), "The open canal stays a tunnel")
        }
        XCTAssertTrue(grid.contains(x: 20, y: 12, z: 18), "A sealed carve leaves no internal void")

        options.refillAfterCarving = false
        let (void, voidReport) = try SegmentSolidPreparation.prepare(mask: box, spacing: Self.iso(0.4), options: options)
        XCTAssertEqual(voidReport.refilledCavityCount, 0)
        XCTAssertEqual(void.occupiedVoxelCount, box.count - tunnelInBox - enclosed.count)
        XCTAssertFalse(void.contains(x: 20, y: 12, z: 18))
    }

    func testClosingBridgesByMillimetresOnAnisotropicSpacing() throws {
        // Columns 0.25 mm, slices 0.5 mm, closing radius 0.5 mm. A gap is
        // bridged when every empty voxel lies within 0.5 mm of a side.
        let spacing = VoxelSpacing(row: 0.25, column: 0.25, slice: 0.5)
        var options = SegmentSolidPreparation.Options()
        options.closingRadiusMillimeters = 0.5

        func bridges(gap: Int, alongColumns: Bool) throws -> Bool {
            let (columns, rows, slices) = alongColumns ? (50, 24, 30) : (24, 24, 50)
            let first = 10
            let mask = Self.mask(columns, rows, slices) { x, y, z in
                let along = alongColumns ? x : z
                let across = alongColumns ? (y, z) : (x, y)
                guard (3...20).contains(across.0), (3...(alongColumns ? 26 : 20)).contains(across.1) else { return false }
                return (first...(first + 9)).contains(along)
                    || ((first + 10 + gap)...(first + 19 + gap)).contains(along)
            }
            let (grid, report) = try SegmentSolidPreparation.prepare(mask: mask, spacing: spacing, options: options)
            let middle = first + 10 + gap / 2
            let bridged = alongColumns
                ? grid.contains(x: middle, y: 12, z: 12)
                : grid.contains(x: 12, y: 12, z: middle)
            XCTAssertEqual(report.finalComponentCount, bridged ? 1 : 2)
            XCTAssertEqual(report.addedByClosing > 0, bridged)
            mask.forEachSetVoxel { x, y, z in XCTAssertTrue(grid.contains(x: x, y: y, z: z)) }
            return bridged
        }

        XCTAssertTrue(try bridges(gap: 2, alongColumns: true), "0.5 mm gap across columns")
        XCTAssertFalse(try bridges(gap: 8, alongColumns: true), "2 mm gap across columns")
        XCTAssertTrue(try bridges(gap: 1, alongColumns: false), "0.5 mm gap across slices")
        XCTAssertFalse(try bridges(gap: 4, alongColumns: false), "2 mm gap across slices")
        // Three empty voxels: 0.75 mm across columns closes, 1.5 mm across
        // slices does not. A voxel-count closing would treat them alike.
        XCTAssertTrue(try bridges(gap: 3, alongColumns: true))
        XCTAssertFalse(try bridges(gap: 3, alongColumns: false))
    }

    func testClosingFloorExclusionsAreCountedApartFromAir() throws {
        // Two slabs 0.5 mm apart, which a 0.5 mm closing bridges. The CT is
        // soft tissue (0) with air in half of the gap.
        let spacing = Self.iso(0.25)
        let (columns, rows, slices) = (24, 24, 30)
        let mask = Self.mask(columns, rows, slices) { x, y, z in
            (3...20).contains(x) && (3...20).contains(y) && ((5...12).contains(z) || (15...22).contains(z))
        }
        let volume = Self.volume(columns: columns, rows: rows, slices: slices, spacing: spacing) { x, _, z in
            (13...14).contains(z) && x < 12
        }
        var options = SegmentSolidPreparation.Options()
        options.closingRadiusMillimeters = 0.5

        let (_, airOnly) = try SegmentSolidPreparation.prepare(
            mask: mask, spacing: spacing, options: options,
            airGuard: SegmentSolidPreparation.AirGuard(volume: volume, airThreshold: -500)
        )
        XCTAssertGreaterThan(airOnly.airExcludedFromClosingCount, 0)
        XCTAssertEqual(airOnly.belowFloorExcludedFromClosingCount, 0)
        XCTAssertGreaterThan(airOnly.addedByClosing, 0, "soft tissue in the gap is bridged")

        // A floor above soft tissue keeps the rest of the gap out too, and
        // reports it apart from the air.
        let (floored, flooredReport) = try SegmentSolidPreparation.prepare(
            mask: mask, spacing: spacing, options: options,
            airGuard: SegmentSolidPreparation.AirGuard(volume: volume, airThreshold: -500, closingFloor: 100)
        )
        XCTAssertEqual(flooredReport.airExcludedFromClosingCount, airOnly.airExcludedFromClosingCount)
        XCTAssertEqual(flooredReport.belowFloorExcludedFromClosingCount, airOnly.addedByClosing)
        XCTAssertEqual(flooredReport.addedByClosing, 0)
        XCTAssertFalse(floored.contains(x: 16, y: 12, z: 13))
    }

    func testSmallPiecesAreDroppedByVolumeAndByFractionOfLargest() throws {
        let (columns, rows, slices) = (40, 20, 20)
        let mask = Self.mask(columns, rows, slices) { x, y, z in
            let big = (2...11).contains(x) && (2...11).contains(y) && (2...11).contains(z)
            let medium = (15...19).contains(x) && (2...6).contains(y) && (2...6).contains(z)
            let small = (25...27).contains(x) && (2...4).contains(y) && (2...4).contains(z)
            // Touches the big cube only at a corner: one 26-connected piece.
            let corner = (12...13).contains(x) && (12...13).contains(y) && (12...13).contains(z)
            return big || medium || small || corner
        }
        let spacing = Self.iso(0.5) // 0.125 mm³ per voxel

        var options = SegmentSolidPreparation.Options()
        options.minimumComponentVolume = 5 // 40 voxels
        var (grid, report) = try SegmentSolidPreparation.prepare(mask: mask, spacing: spacing, options: options)
        XCTAssertEqual(report.removedComponentCount, 1)
        XCTAssertEqual(report.removedComponentVoxelCount, 27)
        XCTAssertEqual(report.finalComponentCount, 2)
        XCTAssertEqual(report.finalVoxelCount, 1_000 + 8 + 125)
        XCTAssertFalse(grid.contains(x: 26, y: 3, z: 3))
        XCTAssertTrue(grid.contains(x: 13, y: 13, z: 13))

        options.minimumComponentVolume = 0
        options.minimumComponentFractionOfLargest = 0.2 // 201.6 voxels
        (grid, report) = try SegmentSolidPreparation.prepare(mask: mask, spacing: spacing, options: options)
        XCTAssertEqual(report.removedComponentCount, 2)
        XCTAssertEqual(report.finalVoxelCount, 1_008)
        XCTAssertFalse(grid.contains(x: 17, y: 4, z: 4))

        options.minimumComponentVolume = 5
        options.minimumComponentFractionOfLargest = 0.1 // the larger limit, 100.8 voxels, applies
        (_, report) = try SegmentSolidPreparation.prepare(mask: mask, spacing: spacing, options: options)
        XCTAssertEqual(report.removedComponentCount, 1)
        XCTAssertEqual(report.finalComponentCount, 2)

        options.minimumComponentVolume = 1_000
        XCTAssertThrowsError(try SegmentSolidPreparation.prepare(mask: mask, spacing: spacing, options: options))
    }

    func testSegmentAtTheScanEdgeIsPaddedPastTheVolume() throws {
        let (columns, rows, slices) = (24, 20, 20)
        // A tube along x, cut open by the x = 0 face of the scan and capped at
        // the other end. Its lumen reaches the outside through the cut face.
        let tube = Self.mask(columns, rows, slices) { x, y, z in
            let radial = Double((y - 10) * (y - 10) + (z - 10) * (z - 10))
            guard x <= 15, radial <= 25 else { return false }
            return radial >= 9 || x >= 13
        }
        var options = SegmentSolidPreparation.Options()
        options.closingRadiusMillimeters = 0.5
        let (grid, report) = try SegmentSolidPreparation.prepare(mask: tube, spacing: Self.iso(0.25), options: options)
        XCTAssertEqual(grid.crop.minimumX, -1, "One empty voxel past the scan edge")
        XCTAssertEqual(report.filledCavityCount, 0)
        XCTAssertFalse(grid.contains(x: 0, y: 10, z: 10), "The cut lumen is open, not a cavity")
        XCTAssertFalse(grid.contains(x: 6, y: 10, z: 10))
        tube.forEachSetVoxel { x, y, z in XCTAssertTrue(grid.contains(x: x, y: y, z: z)) }
        for z in 0..<grid.crop.slices {
            for y in 0..<grid.crop.rows {
                XCTAssertEqual(grid.values[(z * grid.crop.rows + y) * grid.crop.columns], 0)
            }
        }
        XCTAssertEqual(grid.voxelMask().count, grid.occupiedVoxelCount)
    }

    func testSourceGridOccupancyUsesTheAppMeshFrame() throws {
        let mask = Self.mask(10, 12, 14) { x, y, z in x == 2 && y == 3 && z == 4 }
        let spacing = VoxelSpacing(row: 0.4, column: 0.3, slice: 0.5)
        let (grid, _) = try SegmentSolidPreparation.prepare(mask: mask, spacing: spacing)
        let occupancy = grid.sourceGridOccupancy()
        XCTAssertEqual(occupancy.values.filter { $0 == 255 }.count, 1)
        XCTAssertTrue(occupancy.transform.isRightHanded)
        let local = SIMD3<Double>(
            Double(2 - grid.crop.minimumX), Double(3 - grid.crop.minimumY), Double(4 - grid.crop.minimumZ)
        )
        let expected = SIMD3<Float>(Float((2 - 4.5) * 0.3), Float((4 - 6.5) * 0.5), Float((5.5 - 3) * 0.4))
        XCTAssertLessThan(Self.distance(occupancy.transform.apply(local), expected), 1e-5)
    }

    // MARK: Label-grid occupancy

    func testLabelOccupancyClampsPaddedAndPullCoordinatesBeforeIntegerConversion() throws {
        let geometry = DentalSegmentationGeometry(
            superiorCount: 3, anteriorCount: 3, rightCount: 3,
            superiorOrigin: 0, anteriorOrigin: 0, rightOrigin: 0,
            superiorSpacing: 1, anteriorSpacing: 1, rightSpacing: 1,
            volumeXDirection: Vector3(x: 1, y: 0, z: 0),
            volumeYDirection: Vector3(x: 0, y: 1, z: 0),
            volumeZDirection: Vector3(x: 0, y: 0, z: 1)
        )
        let mask = Self.mask(2, 2, 2) { _, _, _ in true }
        for pitch in [0.1, 1e-30] {
            let volume = Self.volume(columns: 2, rows: 2, slices: 2, spacing: Self.iso(pitch))
            let solid = try SegmentSolidPreparation.prepare(mask: mask, spacing: volume.info.spacing).grid
            let result = try SegmentSolidPreparation.labelGridOccupancyDetails(
                of: solid, segmentationGeometry: geometry, volume: volume
            )
            // All eight source voxels belong to label cell zero. The padded
            // box and other valid label cells extend beyond the source crop.
            XCTAssertEqual(result.labelIndexOrigin, SIMD3(-1, -1, -1))
            XCTAssertEqual(result.grid.columns, 3)
            XCTAssertEqual(result.grid.rows, 3)
            XCTAssertEqual(result.grid.slices, 3)
            var expected = [UInt8](repeating: 0, count: 27)
            expected[13] = 255
            XCTAssertEqual(result.grid.values, expected)
            XCTAssertGreaterThan(result.pullSampledCellCount, 0)
            XCTAssertEqual(result.fractionalCellCount, 0)
        }
    }

    func testUneditedMaskRoundTripsToExactLabelCells() throws {
        let fixture = try Self.axialFixture { right, anterior, superior in
            // An L shape, so concave edges are covered too.
            (2...9).contains(right) && (2...9).contains(anterior) && (2...4).contains(superior)
                || (2...4).contains(right) && (2...9).contains(anterior) && (5...9).contains(superior)
        }
        let mask = try fixture.mapping.makeMask(for: .mandible, segmentation: fixture.segmentation)
        var options = SegmentSolidPreparation.Options()
        options.fillEnclosedCavities = false
        let solid = try SegmentSolidPreparation.prepare(mask: mask, spacing: fixture.volume.info.spacing, options: options).grid

        let result = try SegmentSolidPreparation.labelGridOccupancyDetails(
            of: solid, segmentationGeometry: fixture.geometry, volume: fixture.volume
        )
        XCTAssertEqual(result.fractionalCellCount, 0)
        XCTAssertEqual(result.pullSampledCellCount, 0)
        XCTAssertEqual(result.filledBackgroundCellCount, 0)
        Self.assertMatchesLabels(result, fixture: fixture)
        XCTAssertEqual(result.grid.values.filter { $0 == 255 }.count, fixture.segmentation.voxelCount(for: .lowerJawbone))

        // The extracted surface is one closed shell on the label-cell faces,
        // which an unedited source mask reproduces to within half a voxel.
        let mesh = try OccupancySurfaceExtractor.extract(result.grid)
        let topology = mesh.topologyReport()
        XCTAssertTrue(topology.isClosedManifold)
        XCTAssertEqual(topology.shellCount, 1)
        let labelledVolume = Double(fixture.segmentation.voxelCount(for: .lowerJawbone))
        XCTAssertEqual(topology.signedVolume, labelledVolume, accuracy: labelledVolume * 0.15)
        Self.assertVerticesNearMaskBoundary(mesh, mask: mask, volume: fixture.volume, tolerance: 0.5 * Double(3).squareRoot() + 0.5 * Double(0.75).squareRoot())
    }

    func testObliqueAcquisitionRoundTripsAndTransformMatchesGeometry() throws {
        let angle = 25.0 * Double.pi / 180
        let orientation = DICOMOrientation(
            rowDirection: Vector3(x: cos(angle), y: sin(angle), z: 0),
            columnDirection: Vector3(x: -sin(angle), y: cos(angle), z: 0)
        )
        let size = 40
        let volume = Self.volume(columns: size, rows: size, slices: size, spacing: Self.iso(0.5), orientation: orientation)
        let frame = AnatomicalFrame(orientation: orientation)
        let centre = frame.patientOffset(x: 9.75, y: 9.75, z: 9.75)
        let cells = 10
        let geometry = DentalSegmentationGeometry(
            superiorCount: cells, anteriorCount: cells, rightCount: cells,
            superiorOrigin: centre.z - 4.5, anteriorOrigin: -centre.y - 4.5, rightOrigin: -centre.x - 4.5,
            superiorSpacing: 1, anteriorSpacing: 1, rightSpacing: 1,
            volumeXDirection: frame.xDirection, volumeYDirection: frame.yDirection, volumeZDirection: frame.zDirection
        )
        let fixture = try Self.fixture(geometry: geometry, volume: volume) { right, anterior, superior in
            (2...7).contains(right) && (1...8).contains(anterior) && (2...6).contains(superior)
                && !(right >= 5 && superior >= 5)
        }
        let mask = try fixture.mapping.makeMask(for: .mandible, segmentation: fixture.segmentation)
        let solid = try SegmentSolidPreparation.prepare(mask: mask, spacing: volume.info.spacing).grid
        let result = try SegmentSolidPreparation.labelGridOccupancyDetails(
            of: solid, segmentationGeometry: geometry, volume: volume
        )
        XCTAssertEqual(result.fractionalCellCount, 0)
        Self.assertMatchesLabels(result, fixture: fixture)

        let transform = result.grid.transform
        XCTAssertTrue(transform.isRightHanded)
        for (right, anterior, superior) in [(2, 1, 2), (7, 8, 6), (4, 5, 3)] {
            let millimetres = geometry.volumePoint(superior: superior, anterior: anterior, right: right)
            let expected = SIMD3<Float>(
                Float(millimetres.x - 19.5 * 0.5),
                Float(millimetres.z - 19.5 * 0.5),
                Float(19.5 * 0.5 - millimetres.y)
            )
            let local = SIMD3<Int>(right, anterior, superior) &- result.labelIndexOrigin
            XCTAssertLessThan(Self.distance(transform.apply(SIMD3<Double>(local)), expected), 1e-4)
        }

        // Each cell centre's nearest source voxel carries the cell's value.
        for z in 0..<result.grid.slices {
            for y in 0..<result.grid.rows {
                for x in 0..<result.grid.columns {
                    let position = SIMD3<Double>(transform.apply(SIMD3(Double(x), Double(y), Double(z))))
                    let source = (
                        x: Int((position.x / 0.5 + 19.5).rounded()),
                        y: Int((19.5 - position.z / 0.5).rounded()),
                        z: Int((position.y / 0.5 + 19.5).rounded())
                    )
                    let value = result.grid.values[(z * result.grid.rows + y) * result.grid.columns + x]
                    XCTAssertEqual(value == 255, mask.contains(x: source.x, y: source.y, z: source.z))
                }
            }
        }
        let mesh = try OccupancySurfaceExtractor.extract(result.grid)
        XCTAssertTrue(mesh.topologyReport().isClosedManifold)
        XCTAssertEqual(mesh.topologyReport().shellCount, 1)
    }

    func testSourceOnlyEditGivesFractionalOccupancy() throws {
        let fixture = try Self.axialFixture { right, anterior, superior in
            (3...8).contains(right) && (3...8).contains(anterior) && (3...8).contains(superior)
        }
        var mask = try fixture.mapping.makeMask(for: .mandible, segmentation: fixture.segmentation)
        // Cell (right 5, anterior 5, superior 5) covers source x 12...13,
        // y 12...13, z 10...11; cell (right 5, anterior 5, superior 9) is
        // empty and covers z 18...19.
        mask.remove(mask.linearIndex(x: 12, y: 12, z: 10))
        mask.remove(mask.linearIndex(x: 13, y: 12, z: 10))
        for (x, y) in [(12, 12), (13, 12), (12, 13)] {
            _ = mask.insert(mask.linearIndex(x: x, y: y, z: 18))
        }
        var options = SegmentSolidPreparation.Options()
        options.fillEnclosedCavities = false
        let solid = try SegmentSolidPreparation.prepare(mask: mask, spacing: fixture.volume.info.spacing, options: options).grid
        let result = try SegmentSolidPreparation.labelGridOccupancyDetails(
            of: solid, segmentationGeometry: fixture.geometry, volume: fixture.volume
        )
        XCTAssertEqual(Self.value(result, right: 5, anterior: 5, superior: 5), 191) // 6 of 8
        XCTAssertEqual(Self.value(result, right: 5, anterior: 5, superior: 9), 96)  // 3 of 8
        XCTAssertEqual(Self.value(result, right: 5, anterior: 5, superior: 4), 255)
        XCTAssertEqual(result.fractionalCellCount, 2)
    }

    func testCellsWithoutSourceVoxelsArePullSampled() throws {
        // Slices 2 mm apart against a 1 mm superior label pitch: every other
        // superior cell receives no source voxel.
        let volume = Self.volume(columns: 24, rows: 24, slices: 6, spacing: VoxelSpacing(row: 0.5, column: 0.5, slice: 2))
        let geometry = Self.axialGeometry(cells: 12, superiorOrigin: -0.25)
        let fixture = try Self.fixture(geometry: geometry, volume: volume) { right, anterior, superior in
            (3...8).contains(right) && (3...8).contains(anterior) && (2...8).contains(superior)
        }
        let mask = try fixture.mapping.makeMask(for: .mandible, segmentation: fixture.segmentation)
        let solid = try SegmentSolidPreparation.prepare(mask: mask, spacing: volume.info.spacing).grid
        let result = try SegmentSolidPreparation.labelGridOccupancyDetails(
            of: solid, segmentationGeometry: geometry, volume: volume
        )
        XCTAssertGreaterThan(result.pullSampledCellCount, 0)
        for superior in 2...8 {
            XCTAssertEqual(Self.value(result, right: 5, anterior: 5, superior: superior), 255, "superior \(superior)")
        }
        XCTAssertEqual(Self.value(result, right: 5, anterior: 5, superior: 1), 0)
        let mesh = try OccupancySurfaceExtractor.extract(result.grid)
        XCTAssertTrue(mesh.topologyReport().isClosedManifold)
        XCTAssertEqual(mesh.topologyReport().shellCount, 1)
    }

    func testLabelGridCleanupFillsSealedBackgroundAndDropsSmallPieces() throws {
        // On the label grid a closed box with an empty centre cell and a
        // separate single-cell speck.
        let fixture = try Self.axialFixture { right, anterior, superior in
            let box = (2...6).contains(right) && (2...6).contains(anterior) && (2...6).contains(superior)
                && !(right == 4 && anterior == 4 && superior == 4)
            return box || (right == 9 && anterior == 9 && superior == 9)
        }
        let mask = try fixture.mapping.makeMask(for: .mandible, segmentation: fixture.segmentation)
        var prepare = SegmentSolidPreparation.Options()
        prepare.fillEnclosedCavities = false
        let solid = try SegmentSolidPreparation.prepare(mask: mask, spacing: fixture.volume.info.spacing, options: prepare).grid

        var options = SegmentSolidPreparation.OccupancyOptions()
        options.minimumComponentVolume = 2
        let result = try SegmentSolidPreparation.labelGridOccupancyDetails(
            of: solid, segmentationGeometry: fixture.geometry, volume: fixture.volume, options: options
        )
        XCTAssertEqual(result.filledBackgroundCellCount, 1)
        XCTAssertEqual(result.filledBackgroundCount, 1)
        XCTAssertEqual(result.removedComponentCount, 1)
        XCTAssertEqual(Self.value(result, right: 4, anterior: 4, superior: 4), 255)
        XCTAssertEqual(result.grid.values.filter { $0 == 255 }.count, 125)

        let raw = try SegmentSolidPreparation.labelGridOccupancyDetails(
            of: solid, segmentationGeometry: fixture.geometry, volume: fixture.volume,
            options: SegmentSolidPreparation.OccupancyOptions(fillsEnclosedBackground: false)
        )
        XCTAssertEqual(Self.value(raw, right: 4, anterior: 4, superior: 4), 0)
        XCTAssertEqual(raw.grid.values.filter { $0 == 255 }.count, 125)
    }

    func testLabelGridCountsTheEnclosedPiecesItFills() throws {
        // Two closed boxes on the label grid, each with an empty centre cell.
        let fixture = try Self.axialFixture { right, anterior, superior in
            [2, 8].contains { centre in
                let cell = SIMD3(right, anterior, superior)
                return all(cell .>= centre - 1) && all(cell .<= centre + 1) && cell != SIMD3(repeating: centre)
            }
        }
        let mask = try fixture.mapping.makeMask(for: .mandible, segmentation: fixture.segmentation)
        var prepare = SegmentSolidPreparation.Options()
        prepare.fillEnclosedCavities = false
        let solid = try SegmentSolidPreparation.prepare(mask: mask, spacing: fixture.volume.info.spacing, options: prepare).grid

        let filled = try SegmentSolidPreparation.labelGridOccupancyDetails(
            of: solid, segmentationGeometry: fixture.geometry, volume: fixture.volume
        )
        XCTAssertEqual(filled.filledBackgroundCellCount, 2)
        XCTAssertEqual(filled.filledBackgroundCount, 2)
        XCTAssertEqual(filled.keptEnclosedBackgroundCount, 0)

        // Pieces above the volume limit stay empty and are counted as kept.
        var options = SegmentSolidPreparation.OccupancyOptions()
        options.maximumFilledBackgroundVolume = 0.5
        let kept = try SegmentSolidPreparation.labelGridOccupancyDetails(
            of: solid, segmentationGeometry: fixture.geometry, volume: fixture.volume, options: options
        )
        XCTAssertEqual(kept.filledBackgroundCount, 0)
        XCTAssertEqual(kept.keptEnclosedBackgroundCount, 2)
        XCTAssertEqual(Self.value(kept, right: 2, anterior: 2, superior: 2), 0)
    }

    // MARK: Closing bridges

    func testClosingAddedVolumeCountsOnlyTheBridgesLeft() throws {
        // A solid jaw block with an open socket; the root sits in it with a
        // one-voxel ligament gap that the closing bridges. The tooth's guard
        // ring (one face step around it, minus the jaw) carves the bridges
        // next to the root away again.
        let size = 30
        let jaw = Self.mask(size, size, size) { x, y, z in
            (5...24).contains(x) && (5...24).contains(y) && (5...16).contains(z)
                && !(z >= 10 && abs(x - 15) <= 2 && abs(y - 15) <= 2)
        }
        let tooth = Self.mask(size, size, size) { x, y, z in abs(x - 15) <= 1 && abs(y - 15) <= 1 && (11...24).contains(z) }
        let steps = [(0, 0, 0), (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]
        let ring = Self.mask(size, size, size) { x, y, z in
            !jaw.contains(x: x, y: y, z: z) && steps.contains { tooth.contains(x: x + $0.0, y: y + $0.1, z: z + $0.2) }
        }
        for mode in [SegmentSolidPreparation.ClosingBridges.kept, .removedKeepingTopology] {
            var options = SegmentSolidPreparation.Options()
            options.sealingMasks = [tooth]
            options.carveMasks = [ring]
            options.closingRadiusMillimeters = 0.75
            options.closingBridges = mode
            let (grid, report) = try SegmentSolidPreparation.prepare(mask: jaw, spacing: Self.iso(0.5), options: options)
            jaw.forEachSetVoxel { x, y, z in XCTAssertTrue(grid.contains(x: x, y: y, z: z)) }
            if mode == .kept {
                XCTAssertGreaterThan(report.carvedVoxelCount, 0, "the guard ring carved bridges")
                XCTAssertGreaterThan(report.addedByClosing, 0, "bridges in the corners of the gap stay")
            }
            // Every solid voxel outside the jaw is a remaining bridge or a fill.
            XCTAssertEqual(
                report.addedByClosing,
                grid.occupiedVoxelCount - jaw.count - report.filledCavityVoxelCount - report.refilledVoxelCount,
                "\(mode)"
            )
        }
    }

    func testPeeledBridgesOpenAPoreIntoFilledMarrow() throws {
        // A hollow box with 0.8 mm walls and a one-voxel pore through its
        // top. The 0.6 mm closing plugs the pore, which seals the marrow.
        let size = 30
        let box = Self.mask(size, size, size) { x, y, z in
            let inBox = (6...23).contains(x) && (6...23).contains(y) && (6...23).contains(z)
            let inMarrow = (8...21).contains(x) && (8...21).contains(y) && (8...21).contains(z)
            let pore = x == 15 && y == 15 && z >= 22
            return inBox && !inMarrow && !pore
        }
        var options = SegmentSolidPreparation.Options()
        options.closingRadiusMillimeters = 0.6
        let (kept, keptReport) = try SegmentSolidPreparation.prepare(mask: box, spacing: Self.iso(0.4), options: options)
        XCTAssertTrue(kept.contains(x: 15, y: 15, z: 23), "the kept bridge plugs the pore")
        XCTAssertTrue(kept.contains(x: 15, y: 15, z: 15))
        XCTAssertEqual(keptReport.sealingOnlyBridgeCount, 0)

        // Bridges inside the marrow's corners are refilled (`.removed`) or,
        // facing no background, never peeled; only the pore opens.
        for mode in [SegmentSolidPreparation.ClosingBridges.removed, .removedKeepingTopology] {
            options.closingBridges = mode
            let (grid, report) = try SegmentSolidPreparation.prepare(mask: box, spacing: Self.iso(0.4), options: options)
            XCTAssertFalse(grid.contains(x: 15, y: 15, z: 23), "\(mode): the pore stays open")
            XCTAssertFalse(grid.contains(x: 15, y: 15, z: 22), "\(mode): as a pit down to the marrow")
            XCTAssertTrue(grid.contains(x: 15, y: 15, z: 21), "\(mode): the marrow below is filled")
            XCTAssertTrue(grid.contains(x: 15, y: 15, z: 15))
            XCTAssertEqual(report.filledCavityCount, 1)
            XCTAssertGreaterThanOrEqual(report.sealingOnlyBridgeCount, 2)
            XCTAssertEqual(report.finalComponentCount, 1)
            XCTAssertEqual(grid.occupiedVoxelCount, kept.occupiedVoxelCount - 2)
        }
    }

    func testTopologyPreservingPeelKeepsASealAcrossAThroughGap() throws {
        // A 1.6 mm plate with a one-voxel hole through it: the closing seals
        // the hole. Removing every bridge reopens it; the peel keeps one
        // voxel of seal (three with a one-voxel margin) and opens the rest.
        let size = 30
        let plate = Self.mask(size, size, size) { x, y, z in
            (5...24).contains(x) && (5...24).contains(y) && (10...13).contains(z) && !(x == 15 && y == 15)
        }
        func sealVoxels(_ mode: SegmentSolidPreparation.ClosingBridges, margin: Int = 1) throws -> Int {
            var options = SegmentSolidPreparation.Options()
            options.closingRadiusMillimeters = 0.6
            options.closingBridges = mode
            options.sealMarginVoxels = margin
            let (grid, report) = try SegmentSolidPreparation.prepare(mask: plate, spacing: Self.iso(0.4), options: options)
            XCTAssertEqual(report.finalComponentCount, 1)
            return (10...13).filter { grid.contains(x: 15, y: 15, z: $0) }.count
        }
        XCTAssertEqual(try sealVoxels(.kept), 4)
        XCTAssertEqual(try sealVoxels(.removed), 0)
        XCTAssertEqual(try sealVoxels(.removedKeepingTopology, margin: 0), 1)
        XCTAssertEqual(try sealVoxels(.removedKeepingTopology, margin: 1), 3)
    }

    // MARK: Marrow detection

    func testDetectionFillsMarrowBehindAWideOpeningAndKeepsItAPit() throws {
        // 216 mm³ of marrow behind a 1.5 mm cortex, open through a 1.5 mm
        // square foramen: wider than the 1.2 mm a 0.6 mm closing bridges,
        // narrower than the 1.6 mm of the 0.8 mm detection closing.
        let shell = Self.foramenShell(openingVoxels: 6)
        let options = Self.jawOptions(detection: 0)
        let (open, openReport) = try SegmentSolidPreparation.prepare(mask: shell.mask, spacing: Self.iso(0.25), options: options)
        XCTAssertEqual(openReport.filledCavityCount, 0, "the marrow reaches the outside through the foramen")
        XCTAssertFalse(open.contains(x: shell.centre, y: shell.centre, z: shell.centre))

        let (filled, report) = try SegmentSolidPreparation.prepare(
            mask: shell.mask, spacing: Self.iso(0.25), options: Self.jawOptions(detection: 0.8)
        )
        XCTAssertTrue(filled.contains(x: shell.centre, y: shell.centre, z: shell.centre), "the marrow is filled")
        XCTAssertGreaterThan(Double(report.filledCavityVoxelCount) * filled.voxelVolume, 150)
        XCTAssertEqual(report.filledCavityCount, 1, "the detected marrow counts as a filled cavity")
        XCTAssertTrue(report.ranCavityDetection)
        XCTAssertFalse(openReport.ranCavityDetection)
        XCTAssertEqual(report.finalComponentCount, 1)
        shell.mask.forEachSetVoxel { x, y, z in XCTAssertTrue(filled.contains(x: x, y: y, z: z)) }
        // The foramen stays open from the outside as a pit: the closing that
        // found the marrow never joins.
        XCTAssertFalse(filled.contains(x: shell.centre, y: shell.centre, z: shell.top))
        XCTAssertFalse(filled.contains(x: shell.centre, y: shell.centre, z: shell.top - 2))
        XCTAssertTrue(filled.contains(x: shell.centre, y: shell.centre, z: shell.top - shell.wall + 1), "marrow up to the seal")
        // No void is left inside and no through-hole is made: like the open
        // shell, the solid is a ball with a dent.
        XCTAssertEqual(Self.enclosedBackgroundCount(filled), 0)
        XCTAssertEqual(Self.eulerCharacteristic(open), 1)
        XCTAssertEqual(Self.eulerCharacteristic(filled), 1)
    }

    func testDetectionChangesNothingWhereTheClosingAlreadyFilledTheMarrow() throws {
        // A 1 mm foramen: the 0.6 mm closing seals it and fills the marrow, so
        // the detection closing adds nothing, byte for byte. Joining detected
        // marrow only after the closing's own fill keeps it from hollowing
        // out marrow the closing would have filled.
        let shell = Self.foramenShell(openingVoxels: 4)
        let (plain, plainReport) = try SegmentSolidPreparation.prepare(
            mask: shell.mask, spacing: Self.iso(0.25), options: Self.jawOptions(detection: 0)
        )
        XCTAssertEqual(plainReport.filledCavityCount, 1)
        XCTAssertTrue(plain.contains(x: shell.centre, y: shell.centre, z: shell.centre))
        let (detected, detectedReport) = try SegmentSolidPreparation.prepare(
            mask: shell.mask, spacing: Self.iso(0.25), options: Self.jawOptions(detection: 0.8)
        )
        XCTAssertEqual(detected, plain)
        XCTAssertEqual(Self.ignoringDetection(detectedReport), plainReport)

        // The same holds for the one-voxel pore of the bridge-peel test.
        let size = 30
        let box = Self.mask(size, size, size) { x, y, z in
            let inBox = (6...23).contains(x) && (6...23).contains(y) && (6...23).contains(z)
            let inMarrow = (8...21).contains(x) && (8...21).contains(y) && (8...21).contains(z)
            return inBox && !inMarrow && !(x == 15 && y == 15 && z >= 22)
        }
        let porePlain = try SegmentSolidPreparation.prepare(mask: box, spacing: Self.iso(0.4), options: Self.jawOptions(detection: 0))
        let poreDetected = try SegmentSolidPreparation.prepare(mask: box, spacing: Self.iso(0.4), options: Self.jawOptions(detection: 0.8))
        XCTAssertEqual(poreDetected.grid, porePlain.grid)
        XCTAssertEqual(Self.ignoringDetection(poreDetected.report), porePlain.report)
    }

    func testDetectionSkipsSmallPocketsAndAirLayersButNotAirSpecks() throws {
        let shell = Self.foramenShell(openingVoxels: 6)
        let marrow = (x: shell.centre, y: shell.centre, z: shell.centre)

        // A cavity below the minimum volume (a pocket between two teeth) stays open.
        var small = Self.jawOptions(detection: 0.8)
        small.cavityDetectionMinimumVolume = 1_000
        let (pocket, _) = try SegmentSolidPreparation.prepare(mask: shell.mask, spacing: Self.iso(0.25), options: small)
        XCTAssertFalse(pocket.contains(x: marrow.x, y: marrow.y, z: marrow.z))

        // CT: soft tissue everywhere, with either a streak of two air voxels
        // across the detection closing's seal in the foramen or the whole
        // foramen in air.
        let opening = shell.openingRange
        func airGuard(_ isAir: (Int, Int, Int) -> Bool) -> SegmentSolidPreparation.AirGuard {
            let volume = Self.volume(columns: shell.mask.columns, rows: shell.mask.rows, slices: shell.mask.slices,
                                     spacing: Self.iso(0.25), isAir: isAir)
            return SegmentSolidPreparation.AirGuard(volume: volume, airThreshold: -500)
        }
        let speck = airGuard { x, y, z in
            x == shell.centre && y == shell.centre && (shell.top - 3...shell.top - 2).contains(z)
        }
        let (throughSpeck, speckReport) = try SegmentSolidPreparation.prepare(
            mask: shell.mask, spacing: Self.iso(0.25), options: Self.jawOptions(detection: 0.8), airGuard: speck
        )
        XCTAssertTrue(throughSpeck.contains(x: marrow.x, y: marrow.y, z: marrow.z), "an air speck does not stop detection")
        XCTAssertEqual(speckReport.unfilledAirCavityCount, 0)

        let layer = airGuard { x, y, z in
            opening.contains(x) && opening.contains(y) && z > shell.top - shell.wall
        }
        let (throughAir, _) = try SegmentSolidPreparation.prepare(
            mask: shell.mask, spacing: Self.iso(0.25), options: Self.jawOptions(detection: 0.8), airGuard: layer
        )
        XCTAssertFalse(throughAir.contains(x: marrow.x, y: marrow.y, z: marrow.z), "an air channel is an opening")
        for x in opening {
            XCTAssertFalse(throughAir.contains(x: x, y: shell.centre, z: shell.top - 3))
        }
    }

    func testDetectionNeverSealsAThroughGap() throws {
        // A 1.5 mm plate with a 1.5 mm hole joins two outside regions: the
        // detection closing seals the hole but encloses nothing, so the solid
        // keeps its hole.
        let size = 40
        let plate = Self.mask(size, size, size) { x, y, z in
            (6...33).contains(x) && (6...33).contains(y) && (17...22).contains(z)
                && !((17...22).contains(x) && (17...22).contains(y))
        }
        let (plain, plainReport) = try SegmentSolidPreparation.prepare(
            mask: plate, spacing: Self.iso(0.25), options: Self.jawOptions(detection: 0)
        )
        let (detected, detectedReport) = try SegmentSolidPreparation.prepare(
            mask: plate, spacing: Self.iso(0.25), options: Self.jawOptions(detection: 0.8)
        )
        XCTAssertEqual(detected, plain)
        XCTAssertEqual(Self.ignoringDetection(detectedReport), plainReport)
        XCTAssertEqual(Self.eulerCharacteristic(plain), 0, "a plate with a hole")
        XCTAssertEqual(Self.eulerCharacteristic(detected), 0)
        for z in 17...22 { XCTAssertFalse(detected.contains(x: 19, y: 19, z: z)) }
    }

    func testEverySplitOfTheWorkGivesTheSameSolid() throws {
        // The per-voxel passes run in chunks across cores; one core and
        // chunks of a few voxels must agree byte for byte.
        let fine = SegmentSolidPreparation.Parallelism(workers: 8, minimumChunk: 3)
        func check(
            _ name: String,
            _ mask: VoxelMask,
            spacing: VoxelSpacing,
            options: SegmentSolidPreparation.Options,
            airGuard: SegmentSolidPreparation.AirGuard? = nil
        ) throws {
            let serial = try SegmentSolidPreparation.prepare(
                mask: mask, spacing: spacing, options: options, airGuard: airGuard, parallelism: .serial
            )
            let split = try SegmentSolidPreparation.prepare(
                mask: mask, spacing: spacing, options: options, airGuard: airGuard, parallelism: fine
            )
            XCTAssertEqual(split.grid, serial.grid, name)
            XCTAssertEqual(split.report, serial.report, name)
            XCTAssertGreaterThan(serial.report.finalVoxelCount, 0, name)
        }

        // Marrow behind a wide foramen, found by the detection closing, also
        // with an air speck in the seal and with the foramen in air.
        let shell = Self.foramenShell(openingVoxels: 6)
        let spacing = Self.iso(0.25)
        func airGuard(
            _ mask: VoxelMask, minimumCavityVolume: Double = 100, _ isAir: (Int, Int, Int) -> Bool
        ) -> SegmentSolidPreparation.AirGuard {
            let volume = Self.volume(columns: mask.columns, rows: mask.rows, slices: mask.slices, spacing: spacing, isAir: isAir)
            return SegmentSolidPreparation.AirGuard(volume: volume, airThreshold: -500, minimumCavityVolume: minimumCavityVolume)
        }
        let detection = Self.jawOptions(detection: 0.8)
        try check("detection", shell.mask, spacing: spacing, options: detection)
        try check("air speck", shell.mask, spacing: spacing, options: detection, airGuard: airGuard(shell.mask) { x, y, z in
            x == shell.centre && y == shell.centre && (shell.top - 3...shell.top - 2).contains(z)
        })
        let opening = shell.openingRange
        try check("air layer", shell.mask, spacing: spacing, options: detection, airGuard: airGuard(shell.mask) { x, y, z in
            opening.contains(x) && opening.contains(y) && z > shell.top - shell.wall
        })
        // Sealed marrow that is mostly air stays empty.
        let sealed = Self.foramenShell(openingVoxels: 4)
        try check("air cavity", sealed.mask, spacing: spacing, options: Self.jawOptions(detection: 0),
                  airGuard: airGuard(sealed.mask, minimumCavityVolume: 10) { x, y, z in
            [x, y, z].allSatisfy { abs($0 - sealed.centre) <= 9 }
        })

        // A jaw whose socket a tooth seals, with a guard ring carved, the
        // bridges kept or peeled, and a canal-like carve through the marrow.
        let size = 30
        let jaw = Self.mask(size, size, size) { x, y, z in
            (5...24).contains(x) && (5...24).contains(y) && (5...16).contains(z)
                && !(z >= 10 && abs(x - 15) <= 2 && abs(y - 15) <= 2)
                && !((7...22).contains(x) && (7...22).contains(y) && (7...8).contains(z))
        }
        let tooth = Self.mask(size, size, size) { x, y, z in abs(x - 15) <= 1 && abs(y - 15) <= 1 && (11...24).contains(z) }
        let steps = [(0, 0, 0), (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]
        let ring = Self.mask(size, size, size) { x, y, z in
            !jaw.contains(x: x, y: y, z: z) && steps.contains { tooth.contains(x: x + $0.0, y: y + $0.1, z: z + $0.2) }
        }
        let canal = Self.mask(size, size, size) { x, y, z in abs(y - 20) <= 1 && abs(z - 12) <= 1 }
        for mode in [SegmentSolidPreparation.ClosingBridges.kept, .removed, .removedKeepingTopology] {
            var options = SegmentSolidPreparation.Options()
            options.sealingMasks = [tooth, canal]
            options.carveMasks = [ring, canal]
            options.closingRadiusMillimeters = 0.75
            options.closingBridges = mode
            options.minimumComponentVolume = 0.5
            try check("socket \(mode)", jaw, spacing: Self.iso(0.5), options: options)
            try check("socket \(mode), anisotropic", jaw, spacing: VoxelSpacing(row: 0.4, column: 0.5, slice: 0.3), options: options)
        }
    }

    func testSimplePointCharacterisation() {
        func neighbourhood(_ object: (Int, Int, Int) -> Bool) -> [Bool] {
            (0..<27).map { slot in object(slot % 3 - 1, slot / 3 % 3 - 1, slot / 9 - 1) }
        }
        // The end of a line can go; its middle cannot.
        XCTAssertTrue(SimplePoint.isSimple(neighbourhood { x, y, z in y == 0 && z == 0 && x <= 0 }))
        XCTAssertFalse(SimplePoint.isSimple(neighbourhood { x, y, z in y == 0 && z == 0 }))
        // A voxel in a flat face of a solid can go; a voxel inside cannot.
        XCTAssertTrue(SimplePoint.isSimple(neighbourhood { _, _, z in z <= 0 }))
        XCTAssertFalse(SimplePoint.isSimple(neighbourhood { _, _, _ in true }))
        // The only voxel of a one-voxel seal in a plate cannot go.
        XCTAssertFalse(SimplePoint.isSimple(neighbourhood { _, _, z in z == 0 }))
        // An isolated voxel cannot go.
        XCTAssertFalse(SimplePoint.isSimple(neighbourhood { x, y, z in x == 0 && y == 0 && z == 0 }))
    }

    // MARK: Soft margins

    func testSoftMarginsPlaceTheBoundaryWhereTheLogitsCross() throws {
        let fixture = try Self.softSlabFixture()
        let mask = try fixture.mapping.makeMask(for: .mandible, segmentation: fixture.segmentation)
        var options = SegmentSolidPreparation.Options()
        options.fillEnclosedCavities = false
        let solid = try SegmentSolidPreparation.prepare(mask: mask, spacing: fixture.volume.info.spacing, options: options).grid
        let evidence = SegmentSolidPreparation.SoftLabelEvidence(
            segmentation: fixture.segmentation, insideLabels: [DentalAnatomyLabel.lowerJawbone.rawValue]
        )
        let hard = try SegmentSolidPreparation.labelGridOccupancyDetails(
            of: solid, segmentationGeometry: fixture.geometry, volume: fixture.volume
        )
        let soft = try SegmentSolidPreparation.labelGridOccupancyDetails(
            of: solid, segmentationGeometry: fixture.geometry, volume: fixture.volume, softEvidence: evidence
        )
        XCTAssertEqual(hard.softCellCount, 0)
        XCTAssertGreaterThan(soft.softCellCount, 0)
        // Inside and outside are unchanged; only the values move.
        XCTAssertEqual(soft.labelIndexOrigin, hard.labelIndexOrigin)
        XCTAssertEqual(soft.grid.values.map { $0 > 127 }, hard.grid.values.map { $0 > 127 })
        // A 1-logit inside margin is 128 + 16 and a 7-logit outside margin
        // 127 - 111; saturated cells keep 255 and 0.
        XCTAssertEqual(Self.value(soft, right: 7, anterior: 5, superior: 5), 144)
        XCTAssertEqual(Self.value(soft, right: 8, anterior: 5, superior: 5), 16)
        XCTAssertEqual(Self.value(soft, right: 6, anterior: 5, superior: 5), 255)
        // A margin against a class the cell does not face is no evidence for
        // this boundary: the cell stays hard.
        XCTAssertEqual(Self.value(soft, right: 7, anterior: 9, superior: 9), 255)
        // Saturated face cells (anterior 2 inside, 1 outside) stay hard.
        XCTAssertEqual(Self.value(soft, right: 5, anterior: 2, superior: 5), 255)
        XCTAssertEqual(Self.value(soft, right: 5, anterior: 1, superior: 5), 0)

        // Crossings along the right axis move from the cell face (7.5 and
        // 3.5) to 1/(1 + 7) of the step from the inside cell, inward on both
        // sides, as the interpolated logits do.
        let expected = 16.5 / 128.0
        let hardCrossings = Self.rightAxisCrossings(of: hard)
        let softCrossings = Self.rightAxisCrossings(of: soft)
        XCTAssertFalse(softCrossings.isEmpty)
        XCTAssertEqual(hardCrossings.count, softCrossings.count)
        for crossing in hardCrossings {
            XCTAssertTrue(abs(crossing - 7.5) < 1e-3 || abs(crossing - 3.5) < 1e-3, "hard crossing \(crossing)")
        }
        for crossing in softCrossings {
            XCTAssertTrue(abs(crossing - (7 + expected)) < 1e-3 || abs(crossing - (4 - expected)) < 1e-3, "soft crossing \(crossing)")
        }
        let softMesh = try OccupancySurfaceExtractor.extract(soft.grid)
        let hardMesh = try OccupancySurfaceExtractor.extract(hard.grid)
        let softTopology = softMesh.topologyReport()
        XCTAssertTrue(softTopology.isClosedManifold)
        XCTAssertEqual(softTopology.shellCount, 1)
        XCTAssertEqual(softTopology.triangleCount, hardMesh.topologyReport().triangleCount)
        XCTAssertLessThan(softTopology.signedVolume, hardMesh.topologyReport().signedVolume - 30)
    }

    func testEverySplitOfTheLabelGridWorkGivesTheSameOccupancy() throws {
        // Source slices, label planes and the soft-margin passes run in
        // chunks across cores; one core, chunks of a few items and the
        // default split must agree byte for byte.
        let fine = SegmentSolidPreparation.Parallelism(workers: 8, minimumChunk: 3)
        func check(
            _ name: String,
            _ solid: SolidVoxelGrid,
            geometry: DentalSegmentationGeometry,
            volume: DICOMVolume,
            options: SegmentSolidPreparation.OccupancyOptions = .init(),
            softEvidence: SegmentSolidPreparation.SoftLabelEvidence? = nil
        ) throws {
            let serial = try SegmentSolidPreparation.labelGridOccupancyDetails(
                of: solid, segmentationGeometry: geometry, volume: volume, options: options,
                softEvidence: softEvidence, parallelism: .serial
            )
            for parallelism in [fine, .automatic] {
                XCTAssertEqual(try SegmentSolidPreparation.labelGridOccupancyDetails(
                    of: solid, segmentationGeometry: geometry, volume: volume, options: options,
                    softEvidence: softEvidence, parallelism: parallelism
                ), serial, name)
            }
        }
        var hardOptions = SegmentSolidPreparation.Options()
        hardOptions.fillEnclosedCavities = false

        // Soft margins on an unedited slab and next to an erased cell.
        let slab = try Self.softSlabFixture()
        let evidence = SegmentSolidPreparation.SoftLabelEvidence(
            segmentation: slab.segmentation, insideLabels: [DentalAnatomyLabel.lowerJawbone.rawValue]
        )
        var mask = try slab.mapping.makeMask(for: .mandible, segmentation: slab.segmentation)
        let unedited = try SegmentSolidPreparation.prepare(mask: mask, spacing: slab.volume.info.spacing, options: hardOptions).grid
        try check("soft", unedited, geometry: slab.geometry, volume: slab.volume, softEvidence: evidence)
        for z in 10...11 {
            for y in 12...13 {
                for x in 8...9 { mask.remove(mask.linearIndex(x: x, y: y, z: z)) }
            }
        }
        let edited = try SegmentSolidPreparation.prepare(mask: mask, spacing: slab.volume.info.spacing, options: hardOptions).grid
        try check("soft, edited", edited, geometry: slab.geometry, volume: slab.volume, softEvidence: evidence)

        // Cells no source voxel reaches, pulled from the nearest voxel.
        let thick = Self.volume(columns: 24, rows: 24, slices: 6, spacing: VoxelSpacing(row: 0.5, column: 0.5, slice: 2))
        let pulledGeometry = Self.axialGeometry(cells: 12, superiorOrigin: -0.25)
        let pulled = try Self.fixture(geometry: pulledGeometry, volume: thick) { right, anterior, superior in
            (3...8).contains(right) && (3...8).contains(anterior) && (2...8).contains(superior)
        }
        let pulledSolid = try SegmentSolidPreparation.prepare(
            mask: try pulled.mapping.makeMask(for: .mandible, segmentation: pulled.segmentation), spacing: thick.info.spacing
        ).grid
        try check("pulled", pulledSolid, geometry: pulledGeometry, volume: thick)

        // Label-grid cleanup: a sealed cell is filled and a speck dropped.
        let boxes = try Self.axialFixture { right, anterior, superior in
            let box = (2...6).contains(right) && (2...6).contains(anterior) && (2...6).contains(superior)
                && !(right == 4 && anterior == 4 && superior == 4)
            return box || (right == 8 && anterior == 8 && superior == 8)
        }
        let boxSolid = try SegmentSolidPreparation.prepare(
            mask: try boxes.mapping.makeMask(for: .mandible, segmentation: boxes.segmentation),
            spacing: boxes.volume.info.spacing, options: hardOptions
        ).grid
        var cleanup = SegmentSolidPreparation.OccupancyOptions()
        cleanup.minimumComponentVolume = 2
        try check("cleanup", boxSolid, geometry: boxes.geometry, volume: boxes.volume, options: cleanup)

        // An oblique acquisition walks its source slices on one core and
        // splits the rest.
        let angle = 25.0 * Double.pi / 180
        let orientation = DICOMOrientation(
            rowDirection: Vector3(x: cos(angle), y: sin(angle), z: 0),
            columnDirection: Vector3(x: -sin(angle), y: cos(angle), z: 0)
        )
        let oblique = Self.volume(columns: 40, rows: 40, slices: 40, spacing: Self.iso(0.5), orientation: orientation)
        let frame = AnatomicalFrame(orientation: orientation)
        let centre = frame.patientOffset(x: 9.75, y: 9.75, z: 9.75)
        let obliqueGeometry = DentalSegmentationGeometry(
            superiorCount: 10, anteriorCount: 10, rightCount: 10,
            superiorOrigin: centre.z - 4.5, anteriorOrigin: -centre.y - 4.5, rightOrigin: -centre.x - 4.5,
            superiorSpacing: 1, anteriorSpacing: 1, rightSpacing: 1,
            volumeXDirection: frame.xDirection, volumeYDirection: frame.yDirection, volumeZDirection: frame.zDirection
        )
        let tilted = try Self.fixture(geometry: obliqueGeometry, volume: oblique) { right, anterior, superior in
            (2...7).contains(right) && (1...8).contains(anterior) && (2...6).contains(superior) && !(right >= 5 && superior >= 5)
        }
        let tiltedSolid = try SegmentSolidPreparation.prepare(
            mask: try tilted.mapping.makeMask(for: .mandible, segmentation: tilted.segmentation), spacing: oblique.info.spacing
        ).grid
        try check("oblique", tiltedSolid, geometry: obliqueGeometry, volume: oblique)
    }

    func testEditedCellsAndTheirNeighboursAcrossTheSurfaceStayHard() throws {
        let fixture = try Self.softSlabFixture()
        var mask = try fixture.mapping.makeMask(for: .mandible, segmentation: fixture.segmentation)
        // Erase cell (right 7, anterior 5, superior 5): source x 8...9,
        // y 12...13, z 10...11.
        for z in 10...11 {
            for y in 12...13 {
                for x in 8...9 { mask.remove(mask.linearIndex(x: x, y: y, z: z)) }
            }
        }
        var options = SegmentSolidPreparation.Options()
        options.fillEnclosedCavities = false
        let solid = try SegmentSolidPreparation.prepare(mask: mask, spacing: fixture.volume.info.spacing, options: options).grid
        let soft = try SegmentSolidPreparation.labelGridOccupancyDetails(
            of: solid, segmentationGeometry: fixture.geometry, volume: fixture.volume,
            softEvidence: .init(segmentation: fixture.segmentation, insideLabels: [DentalAnatomyLabel.lowerJawbone.rawValue])
        )
        XCTAssertEqual(Self.value(soft, right: 7, anterior: 5, superior: 5), 0, "the edited cell is hard")
        XCTAssertEqual(Self.value(soft, right: 6, anterior: 5, superior: 5), 255)
        XCTAssertEqual(Self.value(soft, right: 7, anterior: 5, superior: 6), 255, "its neighbour across the surface stays hard")
        XCTAssertEqual(Self.value(soft, right: 7, anterior: 5, superior: 4), 255)
        XCTAssertEqual(Self.value(soft, right: 7, anterior: 8, superior: 8), 144, "unedited cells keep their soft value")
        XCTAssertTrue(try OccupancySurfaceExtractor.extract(soft.grid).topologyReport().isClosedManifold)
    }

    func testSmoothBuilderUsesSoftMarginsFromTheSegmentation() throws {
        let fixture = try Self.softSlabFixture()
        let mask = try fixture.mapping.makeMask(for: .mandible, segmentation: fixture.segmentation)
        var policy = DentalSmoothSurfacePolicy.policy(for: .mandible)
        policy.smoothing.iterations = 10
        func build(_ softMargins: Bool) throws -> DentalSmoothSurfaceReport {
            policy.usesSoftMargins = softMargins
            return try DentalSmoothSurfaceBuilder.makeSurface(
                segments: [.mandible], masks: [.mandible: mask], segmentationGeometry: nil,
                segmentation: fixture.segmentation, volume: fixture.volume, airThreshold: nil,
                maximumWorkingBytes: nil, policy: policy, isCancelled: { false }
            ).report
        }
        let soft = try build(true)
        let hard = try build(false)
        XCTAssertTrue(soft.sampledOnLabelGrid)
        XCTAssertGreaterThan(soft.softMarginCellCount, 0)
        XCTAssertEqual(hard.softMarginCellCount, 0)
        XCTAssertTrue(soft.isPrintReady)
        XCTAssertEqual(soft.shellCount, 1)
        // Both 8 × 8 mm faces move in by about 0.37 mm.
        XCTAssertEqual(hard.volumeCubicMillimetres - soft.volumeCubicMillimetres, 2 * 0.371 * 64, accuracy: 15)
    }

    // MARK: Errors and cancellation

    func testLabelGridCancelsWithinASingleConnectedComponent() throws {
        let fixture = try Self.axialFixture { right, anterior, superior in
            (3...8).contains(right) && (3...8).contains(anterior) && (3...8).contains(superior)
        }
        let mask = try fixture.mapping.makeMask(for: .mandible, segmentation: fixture.segmentation)
        let solid = try SegmentSolidPreparation.prepare(mask: mask, spacing: fixture.volume.info.spacing).grid
        var options = SegmentSolidPreparation.OccupancyOptions()
        options.fillsEnclosedBackground = false
        options.minimumComponentVolume = 1
        let cancellation = OccupancyComponentCancellationPolls()
        XCTAssertThrowsError(try SegmentSolidPreparation.labelGridOccupancyDetails(
            of: solid, segmentationGeometry: fixture.geometry, volume: fixture.volume, options: options,
            stageObserver: { if $0 == "occupancy.cells" { cancellation.enable() } },
            isCancelled: { cancellation.next() }
        )) { XCTAssertTrue($0 is CancellationError) }
    }

    func testCancellationAndInvalidInputs() throws {
        let mask = Self.mask(12, 12, 12) { x, y, z in (3...8).contains(x) && (3...8).contains(y) && (3...8).contains(z) }
        XCTAssertThrowsError(try SegmentSolidPreparation.prepare(mask: mask, spacing: Self.iso(0.5), isCancelled: { true })) {
            XCTAssertTrue($0 is CancellationError)
        }
        var options = SegmentSolidPreparation.Options()
        options.closingRadiusMillimeters = 1
        XCTAssertThrowsError(try SegmentSolidPreparation.prepare(
            mask: mask, spacing: Self.iso(0.5), options: options, isCancelled: { true }
        )) { XCTAssertTrue($0 is CancellationError) }

        options.unionMasks = [VoxelMask(columns: 12, rows: 12, slices: 13)]
        XCTAssertThrowsError(try SegmentSolidPreparation.prepare(mask: mask, spacing: Self.iso(0.5), options: options))
        XCTAssertThrowsError(try SegmentSolidPreparation.prepare(mask: VoxelMask(columns: 12, rows: 12, slices: 12), spacing: Self.iso(0.5)))
        XCTAssertThrowsError(try SegmentSolidPreparation.prepare(mask: mask, spacing: VoxelSpacing(row: 0, column: 1, slice: 1)))

        let fixture = try Self.axialFixture { right, anterior, superior in
            (3...8).contains(right) && (3...8).contains(anterior) && (3...8).contains(superior)
        }
        let source = try fixture.mapping.makeMask(for: .mandible, segmentation: fixture.segmentation)
        let solid = try SegmentSolidPreparation.prepare(mask: source, spacing: fixture.volume.info.spacing).grid
        XCTAssertThrowsError(try SegmentSolidPreparation.labelGridOccupancy(
            of: solid, segmentationGeometry: fixture.geometry, volume: fixture.volume, isCancelled: { true }
        )) { XCTAssertTrue($0 is CancellationError) }
        let other = Self.volume(columns: 24, rows: 24, slices: 25, spacing: Self.iso(0.5), orientation: .standardAxial)
        XCTAssertThrowsError(try SegmentSolidPreparation.labelGridOccupancy(
            of: solid, segmentationGeometry: fixture.geometry, volume: other
        ))
    }

    // MARK: Fixtures

    private struct LabelFixture {
        let geometry: DentalSegmentationGeometry
        let volume: DICOMVolume
        let segmentation: DentalSegmentation
        let mapping: DentalSourceLabelMapping
    }

    /// A slab of mandible cells (right 4...7, anterior and superior 2...9)
    /// whose two right-axis faces carry soft margins: each inside face cell
    /// leads background by 1 logit and its outside neighbour leads the jaw by
    /// 7. Face cell (right 7, anterior 9, superior 9) instead names the lower
    /// teeth as runner-up although it faces background. Every other cell is
    /// saturated.
    private static func softSlabFixture() throws -> LabelFixture {
        let base = try axialFixture { right, anterior, superior in
            (4...7).contains(right) && (2...9).contains(anterior) && (2...9).contains(superior)
        }
        let geometry = base.geometry
        var builder = DentalSoftMarginsBuilder(voxelCount: geometry.voxelCount)
        for superior in 2...9 {
            for anterior in 2...9 {
                for (right, winner, runnerUp, margin) in [(7, 2, 0, Float(1)), (8, 0, 2, 7), (4, 2, 0, 1), (3, 0, 2, 7)] {
                    let facesRoot = right == 7 && anterior == 9 && superior == 9
                    builder.record(
                        index: geometry.linearIndex(superior: superior, anterior: anterior, right: right),
                        winner: winner, runnerUp: facesRoot ? 4 : runnerUp, logitMargin: margin
                    )
                }
            }
        }
        return LabelFixture(
            geometry: geometry,
            volume: base.volume,
            segmentation: try DentalSegmentation(geometry: geometry, labels: base.segmentation.labels, softMargins: builder.build()),
            mapping: base.mapping
        )
    }

    /// Label-grid right coordinates of surface vertices on right-axis lattice
    /// edges away from the slab's other faces.
    private static func rightAxisCrossings(of result: SegmentSolidPreparation.LabelGridOccupancy) -> [Double] {
        guard let mesh = try? OccupancySurfaceExtractor.extract(result.grid) else { return [] }
        let transform = result.grid.transform
        let matrix = simd_double3x3(columns: (transform.xAxis, transform.yAxis, transform.zAxis)).inverse
        var crossings: [Double] = []
        for position in mesh.positions {
            let grid = matrix * (SIMD3<Double>(position) - transform.origin)
            let label = grid + SIMD3<Double>(result.labelIndexOrigin)
            guard abs(label.y - label.y.rounded()) < 1e-4, abs(label.z - label.z.rounded()) < 1e-4,
                  (3...8).contains(Int(label.y.rounded())), (3...8).contains(Int(label.z.rounded())) else { continue }
            crossings.append(label.x)
        }
        return crossings
    }

    /// 12 mm cube: 24³ source voxels of 0.5 mm, 12³ label cells of 1 mm. The
    /// origins put every cell over exactly 2 × 2 × 2 source voxels with no
    /// rounding ties.
    private static func axialFixture(_ inside: (Int, Int, Int) -> Bool) throws -> LabelFixture {
        let volume = volume(columns: 24, rows: 24, slices: 24, spacing: iso(0.5), orientation: .standardAxial)
        return try fixture(geometry: axialGeometry(cells: 12, superiorOrigin: 0.25), volume: volume, inside)
    }

    private static func axialGeometry(cells: Int, superiorOrigin: Double) -> DentalSegmentationGeometry {
        let frame = AnatomicalFrame(orientation: .standardAxial)
        return DentalSegmentationGeometry(
            superiorCount: cells, anteriorCount: cells, rightCount: cells,
            superiorOrigin: superiorOrigin, anteriorOrigin: -11.25, rightOrigin: -11.25,
            superiorSpacing: 1, anteriorSpacing: 1, rightSpacing: 1,
            volumeXDirection: frame.xDirection, volumeYDirection: frame.yDirection, volumeZDirection: frame.zDirection
        )
    }

    private static func fixture(
        geometry: DentalSegmentationGeometry,
        volume: DICOMVolume,
        _ inside: (Int, Int, Int) -> Bool
    ) throws -> LabelFixture {
        var labels = [UInt8](repeating: 0, count: geometry.voxelCount)
        for superior in 0..<geometry.superiorCount {
            for anterior in 0..<geometry.anteriorCount {
                for right in 0..<geometry.rightCount where inside(right, anterior, superior) {
                    labels[geometry.linearIndex(superior: superior, anterior: anterior, right: right)] =
                        DentalAnatomyLabel.lowerJawbone.rawValue
                }
            }
        }
        return LabelFixture(
            geometry: geometry,
            volume: volume,
            segmentation: try DentalSegmentation(geometry: geometry, labels: labels),
            mapping: try DentalSourceLabelMapping(segmentationGeometry: geometry, volume: volume)
        )
    }

    private static func value(
        _ result: SegmentSolidPreparation.LabelGridOccupancy,
        right: Int, anterior: Int, superior: Int
    ) -> UInt8? {
        let local = SIMD3(right, anterior, superior) &- result.labelIndexOrigin
        let grid = result.grid
        guard local.x >= 0, local.y >= 0, local.z >= 0,
              local.x < grid.columns, local.y < grid.rows, local.z < grid.slices else { return nil }
        return grid.values[(local.z * grid.rows + local.y) * grid.columns + local.x]
    }

    private static func assertMatchesLabels(
        _ result: SegmentSolidPreparation.LabelGridOccupancy,
        fixture: LabelFixture,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        let grid = result.grid
        let geometry = fixture.geometry
        var mismatches = 0
        for z in 0..<grid.slices {
            for y in 0..<grid.rows {
                for x in 0..<grid.columns {
                    let label = SIMD3(x, y, z) &+ result.labelIndexOrigin
                    let inGrid = label.x >= 0 && label.y >= 0 && label.z >= 0
                        && label.x < geometry.rightCount && label.y < geometry.anteriorCount
                        && label.z < geometry.superiorCount
                    let expected: UInt8 = inGrid && fixture.segmentation.labels[
                        geometry.linearIndex(superior: label.z, anterior: label.y, right: label.x)
                    ] == DentalAnatomyLabel.lowerJawbone.rawValue ? 255 : 0
                    if grid.values[(z * grid.rows + y) * grid.columns + x] != expected { mismatches += 1 }
                }
            }
        }
        XCTAssertEqual(mismatches, 0, file: file, line: line)
    }

    /// Every vertex has a mask voxel and an empty voxel within `tolerance` mm.
    private static func assertVerticesNearMaskBoundary(
        _ mesh: IndexedSurfaceMesh,
        mask: VoxelMask,
        volume: DICOMVolume,
        tolerance: Double,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        let spacing = volume.info.spacing
        let centre = SIMD3(Double(volume.columns - 1) / 2, Double(volume.rows - 1) / 2, Double(volume.slices - 1) / 2)
        var far = 0
        for position in mesh.positions {
            let point = SIMD3<Double>(position)
            let source = SIMD3(point.x / spacing.column + centre.x, centre.y - point.z / spacing.row, point.y / spacing.slice + centre.z)
            var sawInside = false
            var sawOutside = false
            let reach = Int((tolerance / min(spacing.column, spacing.row, spacing.slice)).rounded(.up))
            let base = SIMD3<Int>(Int(source.x.rounded()), Int(source.y.rounded()), Int(source.z.rounded()))
            for dz in -reach...reach {
                for dy in -reach...reach {
                    for dx in -reach...reach {
                        let voxel = base &+ SIMD3(dx, dy, dz)
                        let offset = (SIMD3<Double>(voxel) - source) * SIMD3(spacing.column, spacing.row, spacing.slice)
                        guard (offset * offset).sum() <= tolerance * tolerance else { continue }
                        if mask.contains(x: voxel.x, y: voxel.y, z: voxel.z) { sawInside = true } else { sawOutside = true }
                    }
                }
            }
            if !(sawInside && sawOutside) { far += 1 }
        }
        XCTAssertEqual(far, 0, "vertices away from the source mask boundary", file: file, line: line)
    }

    /// A jaw's preparation: a 0.6 mm closing whose bridges are peeled
    /// keeping the topology, and an optional detection closing.
    private static func jawOptions(detection: Double) -> SegmentSolidPreparation.Options {
        var options = SegmentSolidPreparation.Options()
        options.closingRadiusMillimeters = 0.6
        options.closingBridges = .removedKeepingTopology
        options.cavityDetectionRadiusMillimeters = detection
        return options
    }

    /// A report as it reads without the detection closing, which only flags
    /// that it ran when it changed nothing.
    private static func ignoringDetection(_ report: SegmentSolidPreparation.Report) -> SegmentSolidPreparation.Report {
        var report = report
        report.ranCavityDetection = false
        return report
    }

    private struct ForamenShell {
        var mask: VoxelMask
        /// The marrow's centre column, row and slice.
        var centre: Int
        /// The cortex's outermost slice, where the opening starts.
        var top: Int
        var wall: Int
        var openingRange: ClosedRange<Int>
    }

    /// A 9 mm cube of 0.25 mm voxels: 6 mm of empty marrow inside a 1.5 mm
    /// cortex, with a square opening of `openingVoxels` (an even count,
    /// centred) through the top.
    private static func foramenShell(openingVoxels: Int) -> ForamenShell {
        let size = 44, low = 4, wall = 6, inner = 24
        let high = low + inner + 2 * wall - 1
        let centre = (low + high) / 2
        let opening = (centre + 1 - openingVoxels / 2)...(centre + openingVoxels / 2)
        let mask = Self.mask(size, size, size) { x, y, z in
            let inBox = (low...high).contains(x) && (low...high).contains(y) && (low...high).contains(z)
            let inMarrow = ((low + wall)...(high - wall)).contains(x) && ((low + wall)...(high - wall)).contains(y)
                && ((low + wall)...(high - wall)).contains(z)
            let inOpening = opening.contains(x) && opening.contains(y) && z > high - wall
            return inBox && !inMarrow && !inOpening
        }
        return ForamenShell(mask: mask, centre: centre, top: high, wall: wall, openingRange: opening)
    }

    /// Background voxels of the grid's box not 6-connected to its border.
    private static func enclosedBackgroundCount(_ grid: SolidVoxelGrid) -> Int {
        let crop = grid.crop
        let (columns, rows, slices) = (crop.columns, crop.rows, crop.slices)
        var seen = [Bool](repeating: false, count: columns * rows * slices)
        var stack: [Int] = []
        for z in 0..<slices {
            for y in 0..<rows {
                for x in 0..<columns where x == 0 || y == 0 || z == 0 || x == columns - 1 || y == rows - 1 || z == slices - 1 {
                    let index = (z * rows + y) * columns + x
                    if grid.values[index] == 0, !seen[index] {
                        seen[index] = true
                        stack.append(index)
                    }
                }
            }
        }
        while let index = stack.popLast() {
            let x = index % columns, y = index / columns % rows, z = index / (columns * rows)
            for (dx, dy, dz) in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
                let nx = x + dx, ny = y + dy, nz = z + dz
                guard nx >= 0, ny >= 0, nz >= 0, nx < columns, ny < rows, nz < slices else { continue }
                let next = (nz * rows + ny) * columns + nx
                if grid.values[next] == 0, !seen[next] {
                    seen[next] = true
                    stack.append(next)
                }
            }
        }
        return zip(grid.values, seen).filter { $0.0 == 0 && !$0.1 }.count
    }

    /// Euler characteristic of the union of the solid's closed voxel cubes
    /// (vertices − edges + faces − cubes): 1 for a ball, 0 for a solid torus,
    /// 2 for a ball with a void inside.
    private static func eulerCharacteristic(_ grid: SolidVoxelGrid) -> Int {
        var vertices = Set<SIMD3<Int32>>()
        var edges = Set<SIMD4<Int32>>()
        var faces = Set<SIMD4<Int32>>()
        var cubes = 0
        let crop = grid.crop
        for z in 0..<crop.slices {
            for y in 0..<crop.rows {
                for x in 0..<crop.columns where grid.values[(z * crop.rows + y) * crop.columns + x] != 0 {
                    cubes += 1
                    let base = SIMD3<Int32>(Int32(x), Int32(y), Int32(z))
                    for dz in Int32(0)...1 {
                        for dy in Int32(0)...1 {
                            for dx in Int32(0)...1 { vertices.insert(base &+ SIMD3(dx, dy, dz)) }
                        }
                    }
                    // Edges and faces keyed by their lower corner and axis.
                    for axis in Int32(0)..<3 {
                        let (u, w) = ((axis + 1) % 3, (axis + 2) % 3)
                        for a in Int32(0)...1 {
                            for b in Int32(0)...1 {
                                var corner = base
                                corner[Int(u)] += a
                                corner[Int(w)] += b
                                edges.insert(SIMD4(corner.x, corner.y, corner.z, axis))
                            }
                        }
                        for side in Int32(0)...1 {
                            var corner = base
                            corner[Int(axis)] += side
                            faces.insert(SIMD4(corner.x, corner.y, corner.z, axis))
                        }
                    }
                }
            }
        }
        return vertices.count - edges.count + faces.count - cubes
    }

    private static func iso(_ pitch: Double) -> VoxelSpacing {
        VoxelSpacing(row: pitch, column: pitch, slice: pitch)
    }

    private static func squaredDistance(_ x: Int, _ y: Int, _ z: Int, from centre: Int) -> Double {
        Double((x - centre) * (x - centre) + (y - centre) * (y - centre) + (z - centre) * (z - centre))
    }

    private static func distance(_ lhs: SIMD3<Float>, _ rhs: SIMD3<Float>) -> Float {
        let difference = lhs - rhs
        return (difference * difference).sum().squareRoot()
    }

    private static func mask(_ columns: Int, _ rows: Int, _ slices: Int, _ inside: (Int, Int, Int) -> Bool) -> VoxelMask {
        var mask = VoxelMask(columns: columns, rows: rows, slices: slices)
        for z in 0..<slices {
            for y in 0..<rows {
                for x in 0..<columns where inside(x, y, z) {
                    _ = mask.insert(mask.linearIndex(x: x, y: y, z: z))
                }
            }
        }
        return mask
    }

    private static func count(_ columns: Int, _ rows: Int, _ slices: Int, _ inside: (Int, Int, Int) -> Bool) -> Int {
        var total = 0
        for z in 0..<slices {
            for y in 0..<rows {
                for x in 0..<columns where inside(x, y, z) { total += 1 }
            }
        }
        return total
    }

    /// Stored 1000 is soft tissue (0), stored 0 air (-1000).
    private static func volume(
        columns: Int,
        rows: Int,
        slices: Int,
        spacing: VoxelSpacing,
        isAir: (Int, Int, Int) -> Bool
    ) -> DICOMVolume {
        var voxels = [UInt16](repeating: 1_000, count: columns * rows * slices)
        for z in 0..<slices {
            for y in 0..<rows {
                for x in 0..<columns where isAir(x, y, z) { voxels[(z * rows + y) * columns + x] = 0 }
            }
        }
        return DICOMVolume(
            voxels: voxels,
            info: DICOMSeriesInfo(
                identity: StudyIdentity(),
                columns: columns,
                rows: rows,
                slices: slices,
                spacing: spacing,
                orientation: .standardAxial,
                modality: "CT",
                sourceFileCount: slices,
                ignoredFileCount: 0,
                photometricInterpretation: "MONOCHROME2",
                bitsStored: 16,
                isSigned: false,
                rescaleSlope: 1,
                rescaleIntercept: -1_000,
                valueSlope: 1,
                valueIntercept: -1_000,
                defaultWindowCenter: 500,
                defaultWindowWidth: 3_000,
                valueMinimum: -1_000,
                valueMaximum: 3_000
            )
        )
    }

    private static func volume(
        columns: Int,
        rows: Int,
        slices: Int,
        spacing: VoxelSpacing,
        orientation: DICOMOrientation = .standardAxial
    ) -> DICOMVolume {
        DICOMVolume(
            voxels: [UInt16](repeating: 0, count: columns * rows * slices),
            info: DICOMSeriesInfo(
                identity: StudyIdentity(),
                columns: columns,
                rows: rows,
                slices: slices,
                spacing: spacing,
                orientation: orientation,
                modality: "CT",
                sourceFileCount: slices,
                ignoredFileCount: 0,
                photometricInterpretation: "MONOCHROME2",
                bitsStored: 16,
                isSigned: false,
                rescaleSlope: 1,
                rescaleIntercept: 0,
                valueSlope: 1,
                valueIntercept: 0,
                defaultWindowCenter: 2_048,
                defaultWindowWidth: 4_096,
                valueMinimum: 0,
                valueMaximum: 4_095
            )
        )
    }
}
