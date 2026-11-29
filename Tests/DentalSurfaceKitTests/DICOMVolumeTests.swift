// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import CoreGraphics
import CoreML
import XCTest
@testable import DentalSurfaceKit

private final class ExtractionCancellationProbe: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    let cutoff: Int

    init(cutoff: Int = Int.max) { self.cutoff = cutoff }

    func poll() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        count += 1
        return count >= cutoff
    }

    var polls: Int {
        lock.lock()
        defer { lock.unlock() }
        return count
    }
}

final class DICOMVolumeTests: XCTestCase {

    func testCancelledSTLExportStopsBeforeSerializing() {
        let mesh = SkullMesh(
            vertices: [
                SIMD3<Float>(0, 0, 0),
                SIMD3<Float>(1, 0, 0),
                SIMD3<Float>(0, 1, 0)
            ],
            normals: Array(repeating: SIMD3<Float>(0, 0, 1), count: 3),
            threshold: 0,
            voxelStep: 1,
            detail: .standard
        )

        XCTAssertThrowsError(try STLExporter.binaryData(
            for: mesh,
            title: "cancelled",
            isCancelled: { true }
        )) { error in
            XCTAssertTrue(error is CancellationError)
        }
    }

    func testSTLFacetNormalFollowsGeometryInsteadOfSmoothPreviewNormals() throws {
        let mesh = SkullMesh(
            vertices: [SIMD3<Float>(0, 0, 0), SIMD3<Float>(2, 0, 0), SIMD3<Float>(0, 3, 0)],
            normals: Array(repeating: SIMD3<Float>(1, 0, 0), count: 3),
            threshold: 0, voxelStep: 1, detail: .maximum
        )
        let data = try STLExporter.binaryData(for: mesh, title: "facets", isCancelled: { false })
        let normal = data.withUnsafeBytes { raw in
            SIMD3<Float>(
                raw.loadUnaligned(fromByteOffset: 84, as: Float.self),
                raw.loadUnaligned(fromByteOffset: 88, as: Float.self),
                raw.loadUnaligned(fromByteOffset: 92, as: Float.self)
            )
        }
        XCTAssertEqual(normal, SIMD3<Float>(0, 0, 1))
    }

    func testSurfaceBuilderEnforcesItsGlobalTriangleBudget() {
        let volume = syntheticVolume(columns: 24, rows: 24, slices: 24)
        XCTAssertThrowsError(try SkullMeshBuilder.makeMesh(
            volume: volume,
            threshold: 500,
            targetLongestDimension: 24,
            maximumTriangleCount: 10
        )) { error in
            guard case SkullMeshBuildError.tooComplex(let maximum) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertEqual(maximum, 10)
        }
    }

    func testDirectPackedExtractionPreservesGeometryAcrossWorkerCountsAndCropTranslation() throws {
        let volume = syntheticVolume(columns: 31, rows: 27, slices: 25)
        let single = try SkullMeshBuilder.makeMesh(
            volume: volume, threshold: 503, targetLongestDimension: 31,
            subdivisions: 2, maximumWorkerCount: 1
        )
        let parallel = try SkullMeshBuilder.makeMesh(
            volume: volume, threshold: 503, targetLongestDimension: 31,
            subdivisions: 2, maximumWorkerCount: 3
        )
        XCTAssertEqual(single.vertexData, parallel.vertexData)
        XCTAssertEqual(single.normalData, parallel.normalData)
        let offset = SIMD3<Float>(17.25, -3.5, 99.125)
        let directlyTranslated = try SkullMeshBuilder.makeMesh(
            volume: volume, threshold: 503, targetLongestDimension: 31,
            subdivisions: 2, maximumWorkerCount: 2, positionOffset: offset
        )
        let copiedTranslation = single.translated(by: offset)
        XCTAssertEqual(directlyTranslated.vertexData, copiedTranslation.vertexData)
        XCTAssertEqual(directlyTranslated.normalData, copiedTranslation.normalData)
        XCTAssertEqual(directlyTranslated.boundsMinimum, copiedTranslation.boundsMinimum)
        XCTAssertEqual(directlyTranslated.boundsMaximum, copiedTranslation.boundsMaximum)
        XCTAssertEqual(
            single.packedByteCount,
            single.triangleCount * SkullMeshBuilder.estimatedPeakGeometryBytesPerTriangle,
            "The direct pass must retain only the final packed geometry buffers"
        )
    }

    func testRollingPlaneMemoryEstimateHonorsTheWorkerLimitAndRejectsOverflow() throws {
        let one = try XCTUnwrap(SkullMeshBuilder.estimatedSamplePlaneWorkspaceByteCount(
            columns: 31, rows: 27, slices: 25, subdivisions: 2, maximumWorkerCount: 1
        ))
        let two = try XCTUnwrap(SkullMeshBuilder.estimatedSamplePlaneWorkspaceByteCount(
            columns: 31, rows: 27, slices: 25, subdivisions: 2, maximumWorkerCount: 2
        ))
        XCTAssertEqual(two, one * min(ProcessInfo.processInfo.activeProcessorCount, 2))
        XCTAssertNil(SkullMeshBuilder.estimatedSamplePlaneWorkspaceByteCount(
            columns: Int.max, rows: Int.max, slices: 25, subdivisions: 2, maximumWorkerCount: 1
        ))
    }

    func testRollingPlanesHoldOnlyScalarSamples() throws {
        // Corner positions are derived from lattice coordinates, so each
        // sampled point costs one Float in both planes.
        XCTAssertEqual(SkullMeshBuilder.estimatedSamplePlaneWorkspaceByteCount(
            columns: 31, rows: 27, slices: 25, subdivisions: 2, maximumWorkerCount: 1
        ), 61 * 53 * 2 * MemoryLayout<Float>.stride)
        XCTAssertEqual(SkullMeshBuilder.estimatedSamplePlaneWorkspaceByteCount(
            columns: 31, rows: 27, slices: 25, subdivisions: 1, maximumWorkerCount: 1
        ), 31 * 27 * 2 * MemoryLayout<Float>.stride)

        // A half-voxel lattice on a 535 x 535 x 324 study needs a 9 MB plane
        // pair, so a 700 MB budget no longer limits extraction to two workers.
        let planePair = try XCTUnwrap(SkullMeshBuilder.estimatedSamplePlaneWorkspaceByteCount(
            columns: 535, rows: 535, slices: 324, subdivisions: 2, maximumWorkerCount: 1
        ))
        XCTAssertEqual(SurfaceResourceBudget.workerCount(
            planePairBytes: planePair, workingBytes: 700 * 1_048_576, processorCount: 8
        ), 7)
    }

    func testScalarRollingPlanesKeepEveryCornerPositionConsistent() throws {
        // Positions are rebuilt per straddling cell from axis tables. Native,
        // half-voxel and block-averaged lattices must still agree across
        // worker splits, which compare the counting and writing passes.
        let volume = syntheticVolume(columns: 73, rows: 37, slices: 33)
        for (target, subdivisions) in [(73, 1), (73, 2), (24, 1)] {
            let serial = try SkullMeshBuilder.makeMesh(
                volume: volume, threshold: 1_503, targetLongestDimension: target,
                subdivisions: subdivisions, maximumWorkerCount: 1
            )
            let parallel = try SkullMeshBuilder.makeMesh(
                volume: volume, threshold: 1_503, targetLongestDimension: target,
                subdivisions: subdivisions, maximumWorkerCount: 3
            )
            XCTAssertGreaterThan(serial.triangleCount, 0)
            XCTAssertEqual(serial.vertexData, parallel.vertexData)
            XCTAssertEqual(serial.normalData, parallel.normalData)
            XCTAssertTrue(serial.vertices.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite })
            let halfExtent = SIMD3<Float>(72 * 0.3, 32 * 0.5, 36 * 0.4) / 2
            XCTAssertTrue(serial.vertices.allSatisfy {
                abs($0.x) <= halfExtent.x + 0.001 && abs($0.y) <= halfExtent.y + 0.001
                    && abs($0.z) <= halfExtent.z + 0.001
            }, "Every rebuilt corner must stay inside the centred source extent")
        }
    }

    func testDirectPackedExtractionCancelsDuringCountingAndWriting() throws {
        let volume = syntheticVolume(columns: 31, rows: 27, slices: 25)
        let completed = ExtractionCancellationProbe()
        _ = try SkullMeshBuilder.makeMesh(
            volume: volume, threshold: 503, targetLongestDimension: 31,
            subdivisions: 2, maximumWorkerCount: 1, isCancelled: { completed.poll() }
        )
        // With one worker both passes traverse the same rows. Interrupt once
        // well inside the counting pass and once inside the direct write pass.
        for cutoff in [completed.polls / 4, completed.polls * 3 / 4] {
            let cancellation = ExtractionCancellationProbe(cutoff: cutoff)
            XCTAssertThrowsError(try SkullMeshBuilder.makeMesh(
                volume: volume, threshold: 503, targetLongestDimension: 31,
                subdivisions: 2, maximumWorkerCount: 1,
                isCancelled: { cancellation.poll() }
            )) { error in
                XCTAssertTrue(error is CancellationError)
            }
            XCTAssertLessThan(cancellation.polls, cutoff + 8,
                              "Cancellation must abort within the current row and final state checks")
        }
    }

    func testPackedVectorRejectsNegativeAndOverflowingIndices() {
        XCTAssertEqual(SkullMesh.vector(at: -1, in: Data()), .zero)
        XCTAssertEqual(SkullMesh.vector(at: Int.max, in: Data()), .zero)
    }

    func testPackedMeshTranslationMovesVerticesAndBoundsWithoutChangingNormals() {
        let vertices = [
            SIMD3<Float>(-1, 2, 3),
            SIMD3<Float>(4, -5, 6),
            SIMD3<Float>(7, 8, -9)
        ]
        let normals = [
            SIMD3<Float>(1, 0, 0),
            SIMD3<Float>(0, 1, 0),
            SIMD3<Float>(0, 0, 1)
        ]
        let mesh = SkullMesh(
            vertices: vertices,
            normals: normals,
            threshold: 42,
            voxelStep: 2,
            detail: .standard
        )
        let offset = SIMD3<Float>(10, -20, 30)
        let translated = mesh.translated(by: offset)

        XCTAssertNotEqual(translated.id, mesh.id)
        XCTAssertEqual(translated.vertexCount, mesh.vertexCount)
        XCTAssertEqual(translated.normalData, mesh.normalData)
        XCTAssertEqual(translated.threshold, mesh.threshold)
        XCTAssertEqual(translated.voxelStep, mesh.voxelStep)
        XCTAssertEqual(translated.detail, mesh.detail)
        XCTAssertEqual(translated.boundsMinimum, mesh.boundsMinimum + offset)
        XCTAssertEqual(translated.boundsMaximum, mesh.boundsMaximum + offset)

        for index in vertices.indices {
            XCTAssertEqual(
                SkullMesh.vector(at: index, in: translated.vertexData),
                vertices[index] + offset
            )
            XCTAssertEqual(
                SkullMesh.vector(at: index, in: translated.normalData),
                normals[index]
            )
            XCTAssertEqual(SkullMesh.vector(at: index, in: mesh.vertexData), vertices[index])
        }
    }

    func testDentalSurfaceTriangleCeilingIsDerivedBeforeGeometryAllocation() throws {
        var bounds = VoxelBounds(x: 0, y: 0, z: 0)
        bounds.expand(x: 255, y: 255, z: 127)
        let plan = MaskSurfaceBuilder.samplingPlan(for: bounds, detail: .maximum)
        let rasterBytes = try XCTUnwrap(
            MaskSurfaceBuilder.estimatedRasterByteCount(for: plan, bounds: bounds)
        )
        let allowedTriangles = 12_345
        let workingBytes = rasterBytes
            + allowedTriangles * MaskSurfaceBuilder.estimatedPeakGeometryBytesPerTriangle

        XCTAssertEqual(
            MaskSurfaceBuilder.triangleLimit(
                for: plan,
                bounds: bounds,
                detail: .maximum,
                maximumWorkingBytes: workingBytes
            ),
            allowedTriangles
        )
        XCTAssertEqual(
            MaskSurfaceBuilder.triangleLimit(
                for: plan,
                bounds: bounds,
                detail: .maximum,
                maximumWorkingBytes: rasterBytes
            ),
            0,
            "A build with no geometry headroom must stop before worker arrays are allocated"
        )
    }

    private func syntheticVolume(columns: Int, rows: Int, slices: Int) -> DICOMVolume {
        let voxels = (0..<(columns * rows * slices)).map { index -> UInt16 in
            let x = index % columns
            let y = (index / columns) % rows
            let z = index / (columns * rows)
            return UInt16(x * 30 + y * 20 + z * 10)
        }
        let maximum = Double(voxels.max() ?? 1)
        return DICOMVolume(
            voxels: voxels,
            info: DICOMSeriesInfo(
                identity: StudyIdentity(),
                columns: columns,
                rows: rows,
                slices: slices,
                spacing: VoxelSpacing(row: 0.4, column: 0.3, slice: 0.5),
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
                defaultWindowCenter: maximum / 2,
                defaultWindowWidth: maximum,
                valueMinimum: 0,
                valueMaximum: maximum
            )
        )
    }
}
