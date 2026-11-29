// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import XCTest
@testable import DentalSurfaceKit

/// Slice positions written with two decimals still load on their regular
/// grid, irregular or drifting stacks are still rejected, and a regular
/// stack keeps exactly the spacing its positions measure.
final class DICOMSlicePositionGridTests: XCTestCase {
    // MARK: Slice positions written to two decimals

    /// A pitch that is not a multiple of 0.01 mm, exported with two-decimal
    /// Image Position values, has neighbouring gaps exactly 0.01 mm apart
    /// (0.12 and 0.13 for 0.125 mm). That is the loader's tolerance; binary
    /// rounding of the difference must not turn it into "irregular".
    func testTwoDecimalPositionsOfAFinePitchLoadOnTheirRegularGrid() throws {
        for (pitch, origin) in [(0.125, -40.0), (0.075, -30.0), (1.0 / 3, -50.0), (0.146, -37.2), (0.125, 0.125)] {
            let positions = (0..<48).map { Double(String(format: "%.2f", origin + Double($0) * pitch))! }
            let folder = try Self.writeSeries(positions: positions)
            defer { try? FileManager.default.removeItem(at: folder) }
            let volume = try DICOMSeriesLoader.load(folderURL: folder)
            XCTAssertEqual(volume.slices, positions.count, "pitch \(pitch)")
            // The grid is fitted to the whole span, so the two rounded ends
            // set its error: at most 0.01 mm over 47 gaps.
            XCTAssertEqual(volume.info.spacing.slice, pitch, accuracy: 0.01 / 47 + 1e-9, "pitch \(pitch)")
            XCTAssertEqual(volume.info.firstImagePosition?.z, positions[0], "pitch \(pitch)")
            for slice in 0..<volume.slices {
                XCTAssertEqual(volume.rawVoxel(x: 0, y: 0, z: slice), UInt16(100 + slice), "pitch \(pitch)")
            }
        }
    }

    func testGapsBeyondTheToleranceAndDriftingStacksAreStillRejected() throws {
        // Gaps of 0.12 and 0.131 mm differ by more than the 0.01 mm allowance.
        var uneven: [Double] = [0]
        for index in 1..<48 {
            uneven.append(Double(String(format: "%.3f", uneven[index - 1] + (index.isMultiple(of: 2) ? 0.131 : 0.12)))!)
        }
        // Every gap is within the allowance of the median, but the stack
        // bows 0.03 mm away from any regular grid.
        let bowed = (0..<21).map { Double($0) * 0.5 + Double(max(0, $0 - 10)) * 0.006 }
        for positions in [uneven, bowed, [0, 1, 2.6, 3.6]] {
            let folder = try Self.writeSeries(positions: positions)
            defer { try? FileManager.default.removeItem(at: folder) }
            XCTAssertThrowsError(try DICOMSeriesLoader.load(folderURL: folder)) { error in
                guard case DICOMLoadError.inconsistentSeries = error else { return XCTFail("\(error)") }
            }
        }
    }

    func testRegularStacksKeepTheirEstablishedSpacingBitForBit() throws {
        // A regular stack must resolve to its median gap exactly, not to a
        // refitted spacing, so its surfaces do not shift by a rounding error.
        for (pitch, origin) in [(0.3, 0.0), (0.2, -40.0), (0.4, -64.12), (0.125, -40.0)] {
            let positions = (0..<32).map { origin + Double($0) * pitch }
            let gaps = zip(positions.dropFirst(), positions).map { abs($0 - $1) }.sorted()
            let folder = try Self.writeSeries(positions: positions)
            defer { try? FileManager.default.removeItem(at: folder) }
            let volume = try DICOMSeriesLoader.load(folderURL: folder)
            XCTAssertEqual(volume.info.spacing.slice, gaps[gaps.count / 2], "pitch \(pitch)")
        }
    }

    private static func writeSeries(positions: [Double]) throws -> URL {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("dicom-positions-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for (index, position) in positions.enumerated() {
            var file = DICOMFixtureBuilder.ctSlice(
                transferSyntax: "1.2.840.10008.1.2.1", rows: 4, columns: 4, bitsStored: 16, signed: false,
                instance: index + 1, position: position
            )
            file.nativePixelData([UInt16](repeating: UInt16(100 + index), count: 16))
            try file.data.write(to: folder.appendingPathComponent(String(format: "IM%04d.dcm", index)))
        }
        return folder
    }
}
