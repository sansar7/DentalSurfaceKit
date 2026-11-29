// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import CoreGraphics
import XCTest
@testable import DentalSurfaceKit

final class DentalSegmentGeometryTests: XCTestCase {

    func testAggregateTeethMasksRemainSeparateFromJawsAndIAN() throws {
        let volume = Self.volume(size: 5, orientation: .standardAxial)
        let geometry = Self.geometry(size: 5, orientation: .standardAxial, anteriorOrigin: -4, rightOrigin: -4)
        var labels = [UInt8](repeating: 0, count: geometry.voxelCount)
        for (index, label) in [UInt8(1), 2, 3, 4, 78, 79].enumerated() {
            labels[index] = label
        }
        let segmentation = try DentalSegmentation(geometry: geometry, labels: labels)
        let mapping = try DentalSourceLabelMapping(segmentationGeometry: geometry, volume: volume)
        let masks = try mapping.makeMasks(for: DentalSegment.primarySegments, segmentation: segmentation)
        XCTAssertEqual(masks[.maxilla]?.count, 1)
        XCTAssertEqual(masks[.mandible]?.count, 1)
        XCTAssertEqual(masks[.inferiorAlveolarNerves]?.count, 2)
        XCTAssertEqual(masks[.upperTeeth]?.count, 1)
        XCTAssertEqual(masks[.lowerTeeth]?.count, 1)
        XCTAssertEqual(masks.values.reduce(0) { $0 + $1.count }, 6)
        XCTAssertEqual(segmentation.voxelCount(for: .aggregateUpperTeeth), 1)
        XCTAssertEqual(segmentation.voxelCount(for: .aggregateLowerTeeth), 1)
    }

    func testSourceMaskMappingHonorsStandardAndFlippedPatientOrientation() throws {
        let standardVolume = Self.volume(size: 5, orientation: .standardAxial)
        let standardGeometry = Self.geometry(
            size: 5,
            orientation: .standardAxial,
            anteriorOrigin: -4,
            rightOrigin: -4
        )
        var standardLabels = [UInt8](repeating: 0, count: standardGeometry.voxelCount)
        // Native (x: 1, y: 2, z: 3) maps to canonical (S: 3, A: 2, R: 3).
        standardLabels[standardGeometry.linearIndex(superior: 3, anterior: 2, right: 3)] =
            DentalAnatomyLabel.upperJawbone.rawValue
        let standardSegmentation = try DentalSegmentation(
            geometry: standardGeometry,
            labels: standardLabels
        )
        let standardMapping = try DentalSourceLabelMapping(
            segmentationGeometry: standardGeometry,
            volume: standardVolume
        )
        let standardMasks = try standardMapping.makeMasks(
            for: [.maxilla, .mandible],
            segmentation: standardSegmentation
        )
        let maxilla = try XCTUnwrap(standardMasks[.maxilla])
        XCTAssertEqual(maxilla.count, 1)
        XCTAssertTrue(maxilla.contains(x: 1, y: 2, z: 3))
        XCTAssertEqual(standardMasks[.mandible]?.count, 0)

        let flipped = DICOMOrientation(
            rowDirection: Vector3(x: -1, y: 0, z: 0),
            columnDirection: Vector3(x: 0, y: -1, z: 0)
        )
        let flippedVolume = Self.volume(size: 5, orientation: flipped)
        let flippedGeometry = Self.geometry(
            size: 5,
            orientation: flipped,
            anteriorOrigin: 0,
            rightOrigin: 0
        )
        var flippedLabels = [UInt8](repeating: 0, count: flippedGeometry.voxelCount)
        // Reversed native axes make (2, 3, 1) canonical (S: 1, A: 3, R: 2).
        flippedLabels[flippedGeometry.linearIndex(superior: 1, anterior: 3, right: 2)] =
            DentalAnatomyLabel.lowerJawbone.rawValue
        let flippedSegmentation = try DentalSegmentation(
            geometry: flippedGeometry,
            labels: flippedLabels
        )
        let flippedMapping = try DentalSourceLabelMapping(
            segmentationGeometry: flippedGeometry,
            volume: flippedVolume
        )
        let flippedMandible = try flippedMapping.makeMask(
            for: .mandible,
            segmentation: flippedSegmentation
        )
        XCTAssertEqual(flippedMandible.count, 1)
        XCTAssertTrue(flippedMandible.contains(x: 2, y: 3, z: 1))

        let rotated = DICOMOrientation(
            rowDirection: Vector3(x: 0, y: 1, z: 0),
            columnDirection: Vector3(x: -1, y: 0, z: 0)
        )
        let rotatedVolume = Self.volume(size: 5, orientation: rotated)
        let rotatedGeometry = Self.geometry(
            size: 5,
            orientation: rotated,
            anteriorOrigin: -4,
            rightOrigin: 0
        )
        var rotatedLabels = [UInt8](repeating: 0, count: rotatedGeometry.voxelCount)
        // Native (1, 3, 2) -> patient (-3, 1, 2) -> canonical (S: 2, A: 3, R: 3).
        rotatedLabels[rotatedGeometry.linearIndex(superior: 2, anterior: 3, right: 3)] =
            DentalAnatomyLabel.lowerJawbone.rawValue
        let rotatedSegmentation = try DentalSegmentation(
            geometry: rotatedGeometry,
            labels: rotatedLabels
        )
        let rotatedMapping = try DentalSourceLabelMapping(
            segmentationGeometry: rotatedGeometry,
            volume: rotatedVolume
        )
        let mandible = try rotatedMapping.makeMask(
            for: .mandible,
            segmentation: rotatedSegmentation
        )
        XCTAssertEqual(mandible.count, 1)
        XCTAssertTrue(mandible.contains(x: 1, y: 3, z: 2))
    }

    func testMaskSurfaceSamplingPlanBoundsLargeIntermediateVolumes() throws {
        var bounds = VoxelBounds(x: 0, y: 100, z: 200)
        bounds.expand(x: 799, y: 699, z: 599)
        let expectations: [(SurfaceDetail, target: Int, step: Int)] = [
            (.standard, 256, 4),
            (.high, 384, 3),
            (.maximum, 512, 2)
        ]

        for expectation in expectations {
            let plan = MaskSurfaceBuilder.samplingPlan(
                for: bounds,
                detail: expectation.0
            )
            XCTAssertEqual(plan.sourceStep, expectation.step)
            XCTAssertLessThanOrEqual(plan.longestDimension, expectation.target)
            XCTAssertLessThanOrEqual(
                try XCTUnwrap(plan.voxelCount),
                expectation.target * expectation.target * expectation.target
            )
            XCTAssertEqual(
                plan.firstSampleX
                    + Double(plan.columns - 1) * Double(plan.sourceStep) / 2,
                399.5,
                accuracy: 0.000_001,
                "Decimation must not move the reviewed surface in the study frame"
            )
        }
    }

    func testContinuousDentalSurfaceAddsFacetsWithoutChangingSourceMaskOrAlignment() throws {
        let volume = Self.volume(size: 9, orientation: .standardAxial)
        var mask = VoxelMask(columns: 9, rows: 9, slices: 9)
        for z in 2...6 {
            for y in 2...6 {
                for x in 2...6 {
                    _ = mask.insert(mask.linearIndex(x: x, y: y, z: z))
                }
            }
        }
        let original = mask
        let ordinary = try MaskSurfaceBuilder.makeMesh(
            mask: mask, volume: volume, detail: .high,
            boundaryReconstruction: .balanced
        )
        let smooth = try DentalSegmentSurfaceBuilder.makeMesh(
            for: .mandible, mask: mask, volume: volume,
            maximumWorkingBytes: 64 * 1_024 * 1_024
        )
        XCTAssertEqual(mask, original)
        XCTAssertEqual(smooth.voxelStep, 1)
        XCTAssertEqual(smooth.surfaceSubdivisions, 2)
        XCTAssertGreaterThan(smooth.triangleCount, ordinary.triangleCount * 2)
        XCTAssertEqual(smooth.center.x, ordinary.center.x, accuracy: 0.001)
        XCTAssertEqual(smooth.center.y, ordinary.center.y, accuracy: 0.001)
        XCTAssertEqual(smooth.center.z, ordinary.center.z, accuracy: 0.001)
        Self.assertWatertight(smooth, fixture: "continuous source-grid jaw")
    }

    func testJawSurfaceFallbackRetainsExplicitResolutionDiagnostic() throws {
        let columns = 259
        let rows = 67
        let slices = 67
        let volume = Self.volume(columns: columns, rows: rows, slices: slices)
        var mask = VoxelMask(columns: columns, rows: rows, slices: slices)
        for z in 2...64 {
            for y in 2...64 {
                for x in 1...257 {
                    _ = mask.insert(mask.linearIndex(x: x, y: y, z: z))
                }
            }
        }

        let mesh = try DentalSegmentSurfaceBuilder.makeMesh(
            for: .mandible,
            mask: mask,
            volume: volume,
            maximumWorkingBytes: 32 * 1_024 * 1_024
        )

        XCTAssertEqual(mesh.requestedVoxelStep, 1)
        XCTAssertGreaterThan(mesh.voxelStep, 1)
        XCTAssertTrue(mesh.usedSamplingFallback)
        XCTAssertNotNil(mesh.samplingFallback)
        XCTAssertFalse(try XCTUnwrap(mesh.samplingFallback?.message).isEmpty)
        XCTAssertGreaterThan(mesh.triangleCount, 0)
    }

    /// The voxel budget, not the per-axis target, is what keeps a large
    /// structure from allocating an intermediate field of hundreds of
    /// megabytes before any geometry exists.
    func testMaskSurfaceSamplingPlanHonorsTheVoxelBudgetBeyondTheAxisTarget() throws {
        var bounds = VoxelBounds(x: 0, y: 0, z: 0)
        bounds.expand(x: 1_499, y: 1_499, z: 1_499)
        let plan = MaskSurfaceBuilder.samplingPlan(for: bounds, detail: .maximum)

        // The 512 axis target alone would allow a step of three, and a field of
        // roughly 126 million samples with it.
        XCTAssertGreaterThan(plan.sourceStep, 3)
        XCTAssertLessThanOrEqual(try XCTUnwrap(plan.voxelCount), 48_000_000)
    }

    func testMaskSurfaceRecordsEffectiveSourceSamplingStep() throws {
        let size = 96
        let volume = Self.volume(size: size, orientation: .standardAxial)
        var mask = VoxelMask(columns: size, rows: size, slices: size)
        for z in stride(from: 8, through: 88, by: 4) {
            for y in 12...84 {
                for x in 12...84 where (x + y + z).isMultiple(of: 3) {
                    _ = mask.insert(mask.linearIndex(x: x, y: y, z: z))
                }
            }
        }

        let mesh = try MaskSurfaceBuilder.makeMesh(
            mask: mask,
            volume: volume,
            detail: .maximum,
            // Force an adaptive retry while still leaving enough room for a
            // useful coarse result.
            maximumWorkingBytes: 8 * 1_024 * 1_024
        )
        XCTAssertGreaterThan(mesh.voxelStep, 1)
        XCTAssertGreaterThan(mesh.triangleCount, 0)
    }

    /// A binary field extracts as a staircase on voxel faces. Smoothing the
    /// unlabelled shell is what lets the isosurface cross an edge part way, and
    /// it must do that without dropping a one-voxel structure.
    func testSurfaceSmoothingLeavesVoxelFacesWithoutErodingThinStructures() throws {
        let size = 9
        let volume = Self.volume(size: size, orientation: .standardAxial)
        var stepped = VoxelMask(columns: size, rows: size, slices: size)
        for z in 2...6 {
            for y in 2...6 {
                // A staircase edge: each row is one voxel shorter than the last.
                for x in 2...(6 - (y - 2)) {
                    _ = stepped.insert(stepped.linearIndex(x: x, y: y, z: z))
                }
            }
        }

        let mesh = try MaskSurfaceBuilder.makeMesh(
            mask: stepped,
            volume: volume,
            detail: .maximum
        )
        XCTAssertGreaterThan(mesh.triangleCount, 0)

        let spacing = Float(volume.info.spacing.column)
        let offGrid = mesh.vertices.contains { vertex in
            let onX = abs((vertex.x / spacing).rounded() * spacing - vertex.x) < 1e-4
            let onY = abs((vertex.y / spacing).rounded() * spacing - vertex.y) < 1e-4
            let onZ = abs((vertex.z / spacing).rounded() * spacing - vertex.z) < 1e-4
            return !(onX && onY && onZ)
        }
        XCTAssertTrue(offGrid, "A smoothed surface must leave the voxel lattice")

        // One voxel on its own still has to produce a closed surface: erasing a
        // thin IAN neck to gain smoothness is not an acceptable trade.
        var single = VoxelMask(columns: size, rows: size, slices: size)
        _ = single.insert(single.linearIndex(x: 4, y: 4, z: 4))
        let speck = try MaskSurfaceBuilder.makeMesh(
            mask: single,
            volume: volume,
            detail: .maximum
        )
        XCTAssertGreaterThan(speck.triangleCount, 0)
        Self.assertWatertight(speck, fixture: "one-voxel label")
    }

    func testBoundaryTouchingMasksProduceWatertightSurfacesInStudyFrame() throws {
        let size = 9
        let volume = Self.volume(size: size, orientation: .standardAxial)
        let fixtures: [(name: String, x: ClosedRange<Int>, y: ClosedRange<Int>, z: ClosedRange<Int>)] = [
            ("minimum X", 0...2, 3...5, 2...4),
            ("maximum X", 6...8, 3...5, 2...4),
            ("minimum Y", 2...4, 0...2, 3...5),
            ("maximum Y", 2...4, 6...8, 3...5),
            ("minimum Z", 3...5, 2...4, 0...2),
            ("maximum Z", 3...5, 2...4, 6...8)
        ]

        for fixture in fixtures {
            var mask = VoxelMask(columns: size, rows: size, slices: size)
            for z in fixture.z {
                for y in fixture.y {
                    for x in fixture.x {
                        _ = mask.insert(mask.linearIndex(x: x, y: y, z: z))
                    }
                }
            }

            let expectedCenter = SIMD3<Float>(
                Float(fixture.x.lowerBound + fixture.x.upperBound) / 2 - 4,
                Float(fixture.z.lowerBound + fixture.z.upperBound) / 2 - 4,
                4 - Float(fixture.y.lowerBound + fixture.y.upperBound) / 2
            )
            let mesh = try MaskSurfaceBuilder.makeMesh(
                mask: mask,
                volume: volume,
                detail: .maximum
            )
            XCTAssertGreaterThan(mesh.triangleCount, 0, fixture.name)
            Self.assertWatertight(mesh, fixture: fixture.name)
            XCTAssertEqual(mesh.center.x, expectedCenter.x, accuracy: 0.001, fixture.name)
            XCTAssertEqual(mesh.center.y, expectedCenter.y, accuracy: 0.001, fixture.name)
            XCTAssertEqual(mesh.center.z, expectedCenter.z, accuracy: 0.001, fixture.name)
        }
    }

    func testJawReconstructionKeepsFlatWallAtSourceVoxelBoundary() throws {
        let size = 13
        let volume = Self.volume(size: size, orientation: .standardAxial)
        var mask = VoxelMask(columns: size, rows: size, slices: size)
        for z in 2...10 {
            for y in 2...10 {
                for x in 2...10 { _ = mask.insert(mask.linearIndex(x: x, y: y, z: z)) }
            }
        }
        let original = mask
        let mesh = try DentalSegmentSurfaceBuilder.makeMesh(
            for: .mandible, mask: mask, volume: volume
        )
        XCTAssertEqual(mask, original)
        // Source centers span -4...4 mm. The physical voxel boundary is at
        // +/-4.5 mm. Exterior-only filtering formerly expanded it to 4.75.
        let middleOfFace = mesh.vertices.filter { abs($0.y) < 2 && abs($0.z) < 2 }
        XCTAssertFalse(middleOfFace.isEmpty)
        for vertex in middleOfFace {
            XCTAssertEqual(abs(vertex.x), 4.5, accuracy: 0.002)
        }
        Self.assertWatertight(mesh, fixture: "balanced jaw wall")
    }

    func testBalancedJawReconstructionRetainsOneVoxelWallsAndIslands() throws {
        let size = 9
        let volume = Self.volume(size: size, orientation: .standardAxial)
        for isWall in [false, true] {
            var mask = VoxelMask(columns: size, rows: size, slices: size)
            for z in (isWall ? 2...6 : 4...4) {
                for y in (isWall ? 2...6 : 4...4) {
                    _ = mask.insert(mask.linearIndex(x: 4, y: y, z: z))
                }
            }
            let original = mask
            let mesh = try DentalSegmentSurfaceBuilder.makeMesh(
                for: .maxilla, mask: mask, volume: volume
            )
            XCTAssertEqual(mask, original)
            XCTAssertGreaterThan(mesh.triangleCount, 0)
            XCTAssertGreaterThan(mesh.boundsMaximum.x - mesh.boundsMinimum.x, 0.65)
            XCTAssertLessThan(mesh.boundsMaximum.x - mesh.boundsMinimum.x, 1.01)
            Self.assertWatertight(mesh, fixture: isWall ? "thin jaw wall" : "isolated jaw voxel")
        }
    }

    func testCanalSurfaceRetainsEstablishedThinReconstruction() throws {
        let volume = Self.volume(size: 9, orientation: .standardAxial)
        var mask = VoxelMask(columns: 9, rows: 9, slices: 9)
        for z in 2...6 { _ = mask.insert(mask.linearIndex(x: 4, y: 4, z: z)) }
        let canal = try DentalSegmentSurfaceBuilder.makeMesh(
            for: .inferiorAlveolarNerves, mask: mask, volume: volume
        )
        let reference = try MaskSurfaceBuilder.makeMesh(
            mask: mask, volume: volume, detail: .maximum,
            samplingPreference: .sourceResolutionPreferred
        )
        XCTAssertEqual(canal.vertexData, reference.vertexData)
        XCTAssertEqual(canal.normalData, reference.normalData)
        Self.assertWatertight(canal, fixture: "unchanged canal")
    }

    func testHalfVoxelSurfaceNormalsFollowTheActualSamplePosition() throws {
        let size = 25
        let volume = Self.volume(size: size, orientation: .standardAxial)
        // A quadratic scalar sphere has an exactly radial central-difference
        // gradient, including at half-voxel coordinates. Flooring those
        // coordinates produces a directional lighting bias on this fixture.
        for z in 0..<size {
            for y in 0..<size {
                for x in 0..<size {
                    let dx = x - 12, dy = y - 12, dz = z - 12
                    volume.storage.mutablePointer[(z * size + y) * size + x] = UInt16(
                        max(4_000 - 8 * (dx * dx + dy * dy + dz * dz), 0)
                    )
                }
            }
        }
        let mesh = try SkullMeshBuilder.makeMesh(
            volume: volume, threshold: 3_500,
            targetLongestDimension: size, maximumTriangleCount: 200_000,
            detail: .maximum, subdivisions: 2
        )
        let vertices = mesh.vertices
        let normals = mesh.normals
        XCTAssertGreaterThan(vertices.count, 0)
        for index in vertices.indices {
            let vertex = vertices[index], normal = normals[index]
            let radius = sqrt(vertex.x * vertex.x + vertex.y * vertex.y + vertex.z * vertex.z)
            let length = sqrt(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z)
            XCTAssertTrue(length.isFinite)
            XCTAssertEqual(length, 1, accuracy: 0.0001)
            let alignment = (vertex.x * normal.x + vertex.y * normal.y + vertex.z * normal.z) / radius
            XCTAssertGreaterThan(alignment, 0.9999, "Half-voxel normal must point radially outward")
        }
    }

    private struct QuantizedVertex: Hashable, Comparable {
        let x: Int
        let y: Int
        let z: Int

        init(_ vertex: SIMD3<Float>) {
            let scale: Float = 10_000
            x = Int((vertex.x * scale).rounded())
            y = Int((vertex.y * scale).rounded())
            z = Int((vertex.z * scale).rounded())
        }

        static func < (lhs: Self, rhs: Self) -> Bool {
            if lhs.x != rhs.x { return lhs.x < rhs.x }
            if lhs.y != rhs.y { return lhs.y < rhs.y }
            return lhs.z < rhs.z
        }
    }

    private struct UndirectedEdge: Hashable {
        let first: QuantizedVertex
        let second: QuantizedVertex

        init(_ first: QuantizedVertex, _ second: QuantizedVertex) {
            self.first = min(first, second)
            self.second = max(first, second)
        }
    }

    private static func assertWatertight(
        _ mesh: SkullMesh,
        fixture: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        var edgeCounts: [UndirectedEdge: Int] = [:]
        let vertices = mesh.vertices
        for triangleStart in stride(from: 0, to: vertices.count, by: 3) {
            let first = QuantizedVertex(vertices[triangleStart])
            let second = QuantizedVertex(vertices[triangleStart + 1])
            let third = QuantizedVertex(vertices[triangleStart + 2])
            edgeCounts[UndirectedEdge(first, second), default: 0] += 1
            edgeCounts[UndirectedEdge(second, third), default: 0] += 1
            edgeCounts[UndirectedEdge(third, first), default: 0] += 1
        }

        let nonManifoldEdgeCounts = edgeCounts.values.filter { $0 != 2 }
        XCTAssertTrue(
            nonManifoldEdgeCounts.isEmpty,
            "\(fixture) surface has \(nonManifoldEdgeCounts.count) open or non-manifold edges",
            file: file,
            line: line
        )
    }

    private static func geometry(
        size: Int,
        orientation: DICOMOrientation,
        anteriorOrigin: Double,
        rightOrigin: Double
    ) -> DentalSegmentationGeometry {
        let frame = AnatomicalFrame(orientation: orientation)
        return DentalSegmentationGeometry(
            superiorCount: size,
            anteriorCount: size,
            rightCount: size,
            superiorOrigin: 0,
            anteriorOrigin: anteriorOrigin,
            rightOrigin: rightOrigin,
            superiorSpacing: 1,
            anteriorSpacing: 1,
            rightSpacing: 1,
            volumeXDirection: frame.xDirection,
            volumeYDirection: frame.yDirection,
            volumeZDirection: frame.zDirection
        )
    }

    private static func volume(size: Int, orientation: DICOMOrientation) -> DICOMVolume {
        DICOMVolume(
            voxels: [UInt16](repeating: 0, count: size * size * size),
            info: DICOMSeriesInfo(
                identity: StudyIdentity(),
                columns: size,
                rows: size,
                slices: size,
                spacing: VoxelSpacing(row: 1, column: 1, slice: 1),
                orientation: orientation,
                modality: "CT",
                sourceFileCount: size,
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

    private static func volume(size: Int, pitch: Double) -> DICOMVolume {
        DICOMVolume(
            voxels: [UInt16](repeating: 0, count: size * size * size),
            info: DICOMSeriesInfo(
                identity: StudyIdentity(),
                columns: size,
                rows: size,
                slices: size,
                spacing: VoxelSpacing(row: pitch, column: pitch, slice: pitch),
                orientation: .standardAxial,
                modality: "CT",
                sourceFileCount: size,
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

    private static func volume(columns: Int, rows: Int, slices: Int) -> DICOMVolume {
        DICOMVolume(
            voxels: [UInt16](repeating: 0, count: columns * rows * slices),
            info: DICOMSeriesInfo(
                identity: StudyIdentity(),
                columns: columns,
                rows: rows,
                slices: slices,
                spacing: VoxelSpacing(row: 1, column: 1, slice: 1),
                orientation: .standardAxial,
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
