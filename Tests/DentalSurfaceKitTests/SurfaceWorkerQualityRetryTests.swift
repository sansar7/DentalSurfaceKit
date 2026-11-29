// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import XCTest
@testable import DentalSurfaceKit

final class SurfaceWorkerQualityRetryTests: XCTestCase {
    func testMaskExportRetriesSeriallyWithoutChangingReviewedMaskOrSamplingMetadata() throws {
        guard ProcessInfo.processInfo.activeProcessorCount > 2 else {
            throw XCTSkip("This regression needs an initial parallel extraction attempt")
        }
        let size = 25
        let source = volume(size: size, checkerboard: false)
        var mask = VoxelMask(columns: size, rows: size, slices: size)
        for z in 3...21 {
            for y in 3...21 {
                for x in 3...21 { _ = mask.insert(mask.linearIndex(x: x, y: y, z: z)) }
            }
        }
        let originalMask = mask
        let expected = try MaskSurfaceBuilder.makeMesh(
            mask: mask, volume: source, detail: .maximum,
            maximumWorkingBytes: 64 * 1_024 * 1_024, samplingPreference: .sourceResolutionPreferred
        )
        let bounds = try XCTUnwrap(mask.bounds())
        let plan = MaskSurfaceBuilder.samplingPlan(for: bounds, sourceStep: 1)
        let oneWorker = try XCTUnwrap(SkullMeshBuilder.estimatedSamplePlaneWorkspaceByteCount(
            columns: plan.columns, rows: plan.rows, slices: plan.slices,
            subdivisions: 2, maximumWorkerCount: 1
        ))
        let serialRaster = try XCTUnwrap(MaskSurfaceBuilder.estimatedRasterByteCount(
            for: plan, bounds: bounds, subdivisions: 2, maximumWorkerCount: 1
        ))
        let budget = serialRaster + expected.packedByteCount
        let workers = SurfaceResourceBudget.workerCount(planePairBytes: oneWorker, workingBytes: budget)
        XCTAssertGreaterThan(workers, 1)
        XCTAssertLessThan(MaskSurfaceBuilder.triangleLimit(
            for: plan, bounds: bounds, detail: .maximum, maximumWorkingBytes: budget,
            subdivisions: 2, maximumWorkerCount: workers
        ), expected.triangleCount)

        let result = try MaskSurfaceBuilder.makeMesh(
            mask: mask, volume: source, detail: .maximum,
            maximumWorkingBytes: budget, samplingPreference: .sourceResolutionPreferred
        )
        XCTAssertEqual(mask, originalMask)
        XCTAssertEqual(result.voxelStep, 1)
        XCTAssertEqual(result.requestedVoxelStep, 1)
        XCTAssertEqual(result.surfaceSubdivisions, 2)
        XCTAssertFalse(result.usedSamplingFallback)
        XCTAssertEqual(result.vertexData, expected.vertexData)
        XCTAssertEqual(result.normalData, expected.normalData)
    }

    private func volume(size: Int, checkerboard: Bool) -> DICOMVolume {
        let voxels = (0..<(size * size * size)).map { index -> UInt16 in
            let x = index % size
            let y = (index / size) % size
            let z = index / (size * size)
            return checkerboard && (x + y + z).isMultiple(of: 2) ? 100 : 1_500
        }
        return DICOMVolume(voxels: voxels, info: DICOMSeriesInfo(
            identity: StudyIdentity(), columns: size, rows: size, slices: size,
            spacing: VoxelSpacing(row: 0.4, column: 0.3, slice: 0.5),
            orientation: .standardAxial, modality: "CT", sourceFileCount: size, ignoredFileCount: 0,
            photometricInterpretation: "MONOCHROME2", bitsStored: 16, isSigned: false,
            rescaleSlope: 1, rescaleIntercept: 0, valueSlope: 1, valueIntercept: 0,
            defaultWindowCenter: 800, defaultWindowWidth: 1_600, valueMinimum: 0, valueMaximum: 1_600
        ))
    }
}
