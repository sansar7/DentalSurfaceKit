// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
@testable import DentalSurfaceKit

/// The model grid starts on a face of the acquired field. Where a model axis
/// runs against a source axis, its first sample is the source's last voxel
/// plane, at (count - 1) * spacing * (1 / spacing) voxels. Rounding can leave
/// that a few ulps above count - 1; the sampler's bounds then rejected the
/// whole plane and the model read it as air (fixed November 10).
final class DentalModelInputEdgeNov10Tests: XCTestCase {
    func testAxisAlignedGridReadsTheLastSourcePlaneWhereRoundingExceedsIt() throws {
        for (spacing, count) in [(0.4, 400), (0.2, 400), (0.2, 500), (0.16, 512)] {
            XCTAssertGreaterThan((Double(count - 1) * spacing) * (1 / spacing), Double(count - 1),
                                 "The fixture must be a size whose last coordinate rounds up")
            // Columns run to the patient's left and rows posteriorly, so the
            // model's right = 0 and anterior = 0 planes are the last column
            // and the last row.
            let volume = Self.uniformVolume(columns: count, rows: count, slices: 3, spacing: spacing,
                                            orientation: .standardAxial)
            let (geometry, input, bone) = try Self.modelInput(for: volume)
            XCTAssertEqual(input[geometry.linearIndex(superior: 0, anterior: 0, right: 0)], bone,
                           "\(spacing) mm, \(count) voxels")
            for superior in 0..<geometry.superiorCount {
                for anterior in 0..<geometry.anteriorCount {
                    XCTAssertEqual(
                        input[geometry.linearIndex(superior: superior, anterior: anterior, right: 0)],
                        input[geometry.linearIndex(superior: superior, anterior: anterior, right: 1)],
                        "right = 0 plane, \(spacing) mm, \(count) voxels"
                    )
                }
                for right in 0..<geometry.rightCount {
                    XCTAssertEqual(
                        input[geometry.linearIndex(superior: superior, anterior: 0, right: right)],
                        input[geometry.linearIndex(superior: superior, anterior: 1, right: right)],
                        "anterior = 0 plane, \(spacing) mm, \(count) voxels"
                    )
                }
            }
        }
    }

    func testReversedSliceOrderReadsTheLastSlice() throws {
        // The slice normal points inferiorly, so superior = 0 is the last slice.
        let orientation = DICOMOrientation(rowDirection: Vector3(x: 1, y: 0, z: 0),
                                           columnDirection: Vector3(x: 0, y: -1, z: 0))
        XCTAssertEqual(orientation.normal.z, -1)
        let volume = Self.uniformVolume(columns: 3, rows: 3, slices: 400, spacing: 0.4, orientation: orientation)
        let (geometry, input, bone) = try Self.modelInput(for: volume)
        for anterior in 0..<(geometry.anteriorCount - 1) {
            for right in 0..<(geometry.rightCount - 1) {
                XCTAssertEqual(input[geometry.linearIndex(superior: 0, anterior: anterior, right: right)], bone)
            }
        }
    }

    func testRotatedGridReadsTheLastSourcePlaneOnTheGeneralPath() throws {
        // Rows of the image run posteriorly: not the diagonal frame the
        // per-axis path needs, yet the model grid still lands on voxels.
        let orientation = DICOMOrientation(rowDirection: Vector3(x: 0, y: 1, z: 0),
                                           columnDirection: Vector3(x: -1, y: 0, z: 0))
        let volume = Self.uniformVolume(columns: 400, rows: 5, slices: 3, spacing: 0.4, orientation: orientation)
        let (geometry, input, bone) = try Self.modelInput(for: volume)
        XCTAssertNotEqual(geometry.volumeXDirection.y, 0, "The fixture must take the general path")
        // Columns run posteriorly here, so anterior = 0 is the last column.
        for right in 0..<(geometry.rightCount - 1) {
            XCTAssertEqual(input[geometry.linearIndex(superior: 0, anterior: 0, right: right)], bone)
            XCTAssertEqual(input[geometry.linearIndex(superior: 1, anterior: 0, right: right)], bone)
        }
    }

    func testOnlyRoundingAtTheFacesIsRemoved() {
        let tolerance = DentalSegmentatorEngine.sourceEdgeTolerance
        func coordinate(_ value: Double) -> Double {
            DentalSegmentatorEngine.sourceCoordinate(value, count: 400)
        }
        XCTAssertEqual(coordinate(399.00000000000006), 399)
        XCTAssertEqual(coordinate(399 + tolerance / 2), 399)
        XCTAssertEqual(coordinate(-tolerance / 2), 0)
        // A sample genuinely beyond the field stays outside it.
        XCTAssertEqual(coordinate(399.001), 399.001)
        XCTAssertEqual(coordinate(399 + tolerance * 4), 399 + tolerance * 4)
        XCTAssertEqual(coordinate(-0.001), -0.001)
        // Samples inside are untouched, to the bit.
        for value in [0, 0.25, 123.456, 398.99999999999994, 399] {
            XCTAssertEqual(coordinate(value).bitPattern, value.bitPattern)
        }
        XCTAssertTrue(coordinate(.nan).isNaN)
        XCTAssertEqual(coordinate(.infinity), .infinity)
    }

    // MARK: - Fixtures

    private static func modelInput(
        for volume: DICOMVolume
    ) throws -> (geometry: DentalSegmentationGeometry, input: [Float16], bone: Float16) {
        let geometry = try DentalSegmentatorEngine.makeGeometry(volume: volume)
        let statistics = try DentalSegmentatorEngine.inputStatistics(
            volume: volume, geometry: geometry, isCancelled: { false })
        let input = try DentalSegmentatorEngine.resampledInput(
            volume: volume, geometry: geometry, statistics: statistics, isCancelled: { false })
        let bone = Float16((storedBone - statistics.mean) / statistics.standardDeviation)
        return (geometry, input, bone)
    }

    private static let storedBone = 2_000.0

    private static func uniformVolume(
        columns: Int, rows: Int, slices: Int, spacing: Double, orientation: DICOMOrientation
    ) -> DICOMVolume {
        DICOMVolume(
            voxels: [UInt16](repeating: UInt16(storedBone), count: columns * rows * slices),
            info: DICOMSeriesInfo(
                identity: StudyIdentity(seriesInstanceUID: "model-input-edge-nov10"),
                columns: columns, rows: rows, slices: slices,
                spacing: VoxelSpacing(row: spacing, column: spacing, slice: spacing),
                orientation: orientation, modality: "CT", sourceFileCount: slices, ignoredFileCount: 0,
                photometricInterpretation: "MONOCHROME2", bitsStored: 16, isSigned: false,
                rescaleSlope: 1, rescaleIntercept: 0, valueSlope: 1, valueIntercept: 0,
                defaultWindowCenter: 1_000, defaultWindowWidth: 2_000,
                valueMinimum: 0, valueMaximum: 4_095
            )
        )
    }
}
