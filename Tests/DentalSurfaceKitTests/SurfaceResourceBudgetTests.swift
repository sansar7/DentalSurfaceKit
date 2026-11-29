// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
@testable import DentalSurfaceKit

final class SurfaceResourceBudgetTests: XCTestCase {
    private let gibibyte: UInt64 = 1_024 * 1_024 * 1_024

    func testIdleEightThirtyTwoAndOneHundredTwentyEightGiBMachinesScaleWithoutFixedTwoGiBCap() {
        for installedGiB: UInt64 in [8, 32, 128] {
            let installed = installedGiB * gibibyte
            let budget = SurfaceResourceBudget(physicalMemory: installed,
                estimatedAvailableMemory: installed * 3 / 4, processorCount: 12)
            XCTAssertEqual(budget.workingBytes, Int(installed / 6))
            XCTAssertLessThan(UInt64(budget.workingBytes), installed / 2)
        }
        let larger = SurfaceResourceBudget(physicalMemory: 128 * gibibyte,
            estimatedAvailableMemory: 96 * gibibyte, processorCount: 24)
        XCTAssertGreaterThan(larger.workingBytes, Int(2 * gibibyte))
    }

    func testCurrentHeadroomAndReserveConstrainBusyMachineRegardlessOfInstalledRAM() {
        let busy = SurfaceResourceBudget(physicalMemory: 32 * gibibyte,
            estimatedAvailableMemory: 2 * gibibyte, processorCount: 12)
        XCTAssertEqual(busy.workingBytes, Int(gibibyte / 2))
        let belowReserve = SurfaceResourceBudget(physicalMemory: 32 * gibibyte,
            estimatedAvailableMemory: gibibyte / 2, processorCount: 12)
        XCTAssertEqual(belowReserve.workingBytes, 0)
        let unknown = SurfaceResourceBudget(physicalMemory: 8 * gibibyte,
            estimatedAvailableMemory: nil, processorCount: 4)
        XCTAssertEqual(unknown.workingBytes, 0, "Unknown headroom must not assume all installed RAM is free")
    }

    func testWarningReducesFutureAllocationAndCriticalPressureDefersIt() {
        let normal = SurfaceResourceBudget(physicalMemory: 32 * gibibyte,
            estimatedAvailableMemory: 12 * gibibyte, processorCount: 12)
        let warning = SurfaceResourceBudget(physicalMemory: 32 * gibibyte,
            estimatedAvailableMemory: 12 * gibibyte, processorCount: 12, pressure: .warning)
        let critical = SurfaceResourceBudget(physicalMemory: 32 * gibibyte,
            estimatedAvailableMemory: 12 * gibibyte, processorCount: 12, pressure: .critical)
        XCTAssertEqual(warning.workingBytes, normal.workingBytes / 4)
        XCTAssertEqual(critical.workingBytes, 0)
    }

    func testWorkersRespectRollingPlaneCostAndLeaveACoreForInteraction() {
        let mib = 1_024 * 1_024
        XCTAssertEqual(SurfaceResourceBudget.workerCount(planePairBytes: 32 * mib,
            workingBytes: 1_024 * mib, processorCount: 12), 8)
        XCTAssertEqual(SurfaceResourceBudget.workerCount(planePairBytes: 8 * mib,
            workingBytes: 1_024 * mib, processorCount: 6), 5)
        XCTAssertEqual(SurfaceResourceBudget.workerCount(planePairBytes: 32 * mib,
            workingBytes: 32 * mib, processorCount: 12), 1)
        XCTAssertEqual(SurfaceResourceBudget.workerCount(planePairBytes: 32 * mib,
            workingBytes: 31 * mib, processorCount: 12), 0)
    }

    func testTriangleCapacityUsesLiveBytesAndCanExceedOldNineMillionCap() {
        let budget = SurfaceResourceBudget(physicalMemory: 32 * gibibyte,
            estimatedAvailableMemory: 24 * gibibyte, processorCount: 12)
        let fixed = Int(gibibyte / 2)
        let capacity = SurfaceResourceBudget.triangleLimit(workingBytes: budget.workingBytes,
            fixedBytes: fixed, bytesPerTriangle: 72)
        XCTAssertEqual(capacity, (budget.workingBytes - fixed) / 72)
        XCTAssertGreaterThan(capacity, 9_000_000)
        XCTAssertEqual(SurfaceResourceBudget.triangleLimit(workingBytes: 72_000,
            fixedBytes: 36_000, bytesPerTriangle: 72), 500)
    }

    func testZeroMalformedAndOverflowInputsRemainBounded() {
        for available: UInt64? in [0, nil, UInt64.max] {
            let budget = SurfaceResourceBudget(physicalMemory: 0,
                estimatedAvailableMemory: available, processorCount: Int.min)
            XCTAssertEqual(budget.workingBytes, 0)
            XCTAssertEqual(budget.processorCount, 1)
        }
        let extreme = SurfaceResourceBudget(physicalMemory: .max,
            estimatedAvailableMemory: .max, processorCount: Int.max)
        XCTAssertGreaterThan(extreme.workingBytes, 0)
        XCTAssertLessThanOrEqual(extreme.workingBytes, Int.max)
        XCTAssertEqual(SurfaceResourceBudget.workerCount(planePairBytes: 1,
            workingBytes: 4, processorCount: Int.min), 1)
        XCTAssertEqual(SurfaceResourceBudget.workerCount(planePairBytes: Int.max,
            workingBytes: Int.max, processorCount: Int.max), 1)
        for invalid in [0, -1, Int.min] {
            XCTAssertEqual(SurfaceResourceBudget.workerCount(planePairBytes: invalid,
                workingBytes: Int.max), 0)
            XCTAssertEqual(SurfaceResourceBudget.triangleLimit(workingBytes: Int.max,
                fixedBytes: 0, bytesPerTriangle: invalid), 0)
        }
        XCTAssertEqual(SurfaceResourceBudget.triangleLimit(workingBytes: Int.max,
            fixedBytes: -1, bytesPerTriangle: 72), 0)
        XCTAssertEqual(SurfaceResourceBudget.triangleLimit(workingBytes: Int.max,
            fixedBytes: Int.max, bytesPerTriangle: 72), 0)
        XCTAssertEqual(SurfaceResourceBudget.triangleLimit(workingBytes: Int.max,
            fixedBytes: 0, bytesPerTriangle: 1), Int(UInt32.max))
    }

    func testMobileSegmentationBudgetAccountsForStudyTileRingAndAxisBuffers() {
        // 6.5 bytes per model voxel: input, labels and 3.5 bytes of margins.
        let required: UInt64 = 256 * 1_024 * 1_024 + 100 * 13 / 2 + 10 * 14 + 30 * 12 + 6 * 24
        XCTAssertTrue(SurfaceResourceBudget.mobileSegmentationFits(
            availableBytes: required, voxelCount: 100, patchVoxelCount: 10, axisSampleCount: 6,
            blendRingVoxelCount: 30))
        XCTAssertFalse(SurfaceResourceBudget.mobileSegmentationFits(
            availableBytes: required - 1, voxelCount: 100, patchVoxelCount: 10, axisSampleCount: 6,
            blendRingVoxelCount: 30))
        XCTAssertFalse(SurfaceResourceBudget.mobileSegmentationFits(
            availableBytes: required, voxelCount: 100, patchVoxelCount: 10, axisSampleCount: 7,
            blendRingVoxelCount: 30))
        let fullFieldBytes: UInt64 = 160_000_000 * 13 / 2 + 2_293_760 * 14 + 60_000_000 * 12 + 1_700 * 24
        XCTAssertFalse(SurfaceResourceBudget.mobileSegmentationFits(
            availableBytes: fullFieldBytes, voxelCount: 160_000_000,
            patchVoxelCount: 2_293_760, axisSampleCount: 1_700,
            blendRingVoxelCount: 60_000_000),
            "Known buffers fitting exactly must still leave the backend and UI reserve")
        // An odd voxel count rounds the half byte up rather than down.
        let odd: UInt64 = 256 * 1_024 * 1_024 + 7 + 14 + 12 + 3 * 24
        XCTAssertTrue(SurfaceResourceBudget.mobileSegmentationFits(
            availableBytes: odd, voxelCount: 1, patchVoxelCount: 1, axisSampleCount: 3, blendRingVoxelCount: 1))
        XCTAssertFalse(SurfaceResourceBudget.mobileSegmentationFits(
            availableBytes: odd - 1, voxelCount: 1, patchVoxelCount: 1, axisSampleCount: 3, blendRingVoxelCount: 1))
    }

    func testMobileSegmentationBudgetChargesTheSparseToDenseMarginSwitch() {
        // The 0.2 mm reference grid: 353 x 372 x 372 model voxels, one patch,
        // and the patient-right ring 112 wide.
        let voxels = 353 * 372 * 372
        let ring = 353 * 372 * 112
        let patch = DentalModelInfo.patchShape.reduce(1, *)
        let axes = 353 + 372 + 372
        let reserve: UInt64 = 256 * 1_024 * 1_024
        let others = UInt64(patch) * 14 + UInt64(ring) * 12 + UInt64(axes) * 24
        // At the switch the sparse records (voxels / 8 + 1 at 8 bytes, up to
        // twice that capacity) coexist with the 2-byte dense table: more
        // than the 2 bytes per voxel the margins finally keep.
        let switchTransient = UInt64(voxels / 8 + 1) * 8 + UInt64(voxels) * 2
        let lowerBound = reserve + others + UInt64(voxels) * 3 + switchTransient
        XCTAssertFalse(SurfaceResourceBudget.mobileSegmentationFits(
            availableBytes: lowerBound - 1, voxelCount: voxels, patchVoxelCount: patch, axisSampleCount: axes,
            blendRingVoxelCount: ring))
        XCTAssertTrue(SurfaceResourceBudget.mobileSegmentationFits(
            availableBytes: reserve + others + UInt64(voxels) * 13 / 2 + 1, voxelCount: voxels,
            patchVoxelCount: patch, axisSampleCount: axes, blendRingVoxelCount: ring))
    }

    func testMobileSegmentationBudgetRejectsInvalidAndOverflowingBufferSizes() {
        for invalid in [0, -1, Int.min] {
            XCTAssertFalse(SurfaceResourceBudget.mobileSegmentationFits(
                availableBytes: .max, voxelCount: invalid, patchVoxelCount: 1, axisSampleCount: 3,
                blendRingVoxelCount: 1))
            XCTAssertFalse(SurfaceResourceBudget.mobileSegmentationFits(
                availableBytes: .max, voxelCount: 1, patchVoxelCount: invalid, axisSampleCount: 3,
                blendRingVoxelCount: 1))
            XCTAssertFalse(SurfaceResourceBudget.mobileSegmentationFits(
                availableBytes: .max, voxelCount: 1, patchVoxelCount: 1, axisSampleCount: invalid,
                blendRingVoxelCount: 1))
            XCTAssertFalse(SurfaceResourceBudget.mobileSegmentationFits(
                availableBytes: .max, voxelCount: 1, patchVoxelCount: 1, axisSampleCount: 3,
                blendRingVoxelCount: invalid))
        }
        XCTAssertFalse(SurfaceResourceBudget.mobileSegmentationFits(
            availableBytes: .max, voxelCount: .max, patchVoxelCount: 1, axisSampleCount: 3,
            blendRingVoxelCount: 1))
        XCTAssertFalse(SurfaceResourceBudget.mobileSegmentationFits(
            availableBytes: .max, voxelCount: 1, patchVoxelCount: .max, axisSampleCount: 3,
            blendRingVoxelCount: 1))
        XCTAssertFalse(SurfaceResourceBudget.mobileSegmentationFits(
            availableBytes: .max, voxelCount: 1, patchVoxelCount: 1, axisSampleCount: .max,
            blendRingVoxelCount: 1))
    }
}
