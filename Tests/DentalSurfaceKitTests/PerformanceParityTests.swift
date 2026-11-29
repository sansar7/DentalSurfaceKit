// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import CryptoKit
import Foundation
import XCTest
@testable import DentalSurfaceKit

/// Output contracts for the decode and axis-aligned source-mask fast paths.
final class PerformanceParityTests: XCTestCase {
    func testVectorDecodeMatchesIndependentScalarMapForEverySupportedBitLayout() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: url) }
        for allocated in [8, 16] {
            for count in [1, 7, 8, 9, 15, 16, 31, 257] {
                // Odd source and destination offsets exercise unaligned SIMD
                // reads/writes, as occurs when a slice has a ragged voxel count.
                var bytes = Data([1, 2, 3])
                for index in 0..<count {
                    let raw = UInt16(truncatingIfNeeded: index * 1_907 + 38_197)
                    bytes.append(UInt8(truncatingIfNeeded: raw))
                    if allocated == 16 { bytes.append(UInt8(truncatingIfNeeded: raw >> 8)) }
                }
                try bytes.write(to: url)
                var destination = [UInt16](repeating: 12_345, count: count + 2)
                for stored in 1...allocated {
                    for shift in 0...(allocated - stored) {
                        for signed in [false, true] {
                            var metadata = DICOMFileMetadata(url: url)
                            metadata.rows = 1
                            metadata.columns = count
                            metadata.bitsAllocated = allocated
                            metadata.bitsStored = stored
                            metadata.highBit = stored - 1 + shift
                            metadata.isSigned = signed
                            metadata.pixelDataOffset = 3
                            metadata.pixelDataLength = bytes.count - 3
                            let range = try destination.withUnsafeMutableBufferPointer { buffer in
                                try DICOMParser.decodePixels(from: metadata, into: .init(
                                    start: buffer.baseAddress! + 1, count: count
                                ))
                            }
                            let mask = stored == 16 ? UInt16.max : UInt16((1 << stored) - 1)
                            let bias: UInt16 = signed ? UInt16(1 << (stored - 1)) : 0
                            let expected = (0..<count).map { index -> UInt16 in
                                var raw = UInt16(truncatingIfNeeded: index * 1_907 + 38_197)
                                if allocated == 8 { raw &= 255 }
                                return ((raw >> shift) & mask) ^ bias
                            }
                            XCTAssertEqual(Array(destination[1...count]), expected,
                                           "\(allocated)-bit / \(stored) stored / shift \(shift) / signed \(signed)")
                            XCTAssertEqual(range.minimumStored, expected.min())
                            XCTAssertEqual(range.maximumStored, expected.max())
                            XCTAssertEqual(destination.first, 12_345)
                            XCTAssertEqual(destination.last, 12_345)
                        }
                    }
                }
            }
        }
    }

    func testAxialSourceMasksPreserveBaselineAtFractionalBoundariesAndFlippedAxes() throws {
        // Recorded from the original full affine walk, before introducing
        // axis lookup tables. Both complete occupied-index order and per-mask
        // counts are checked, including grouped IAN and aggregate teeth.
        let expected: [(counts: [Int], sha256: String)] = [
            ([1712, 1773, 1742, 1745, 3484], "e8eb34a60d96ee1259e45b123ea4d5c03ae73acf645eea2fda3dfd02b2f4fa4f"),
            ([1742, 1744, 1774, 1710, 3454], "03d7eae519eec476ca4313f3a3b71dc65d2912689c8dfa0b6d9e78fd3d2f975f"),
            ([1711, 1773, 1741, 1744, 3486], "990fb9ff04061dde3659e6625c68ae20a591abeb65bc8845a114e8cdca17d9a9"),
            ([1677, 1676, 1687, 1668, 3343], "99daad1ca443fdf456b5403aa1339564710a9ef4c2d251f526a21ce418d8e9bb"),
            ([1719, 1742, 1759, 1729, 3481], "c00434ef80ec42d45df3daec03d2ebec41cfba3c4c81593d9ef7c81cd47440a8"),
            ([1747, 1745, 1718, 1751, 3478], "d760a365b134ba42115ccecc706bb7c3822408223bba63dae2209edae09183bc"),
            ([1745, 1729, 1732, 1740, 3466], "6f2cb6e65ce15bf35395802b8caa1a0ab8aa426c3c667e32bd825e5464cd3412"),
            ([1663, 1668, 1668, 1670, 3359], "1f2a1007aa45cadcd6ba37aadf41b3c468a690587bce150848787ce4686de1da"),
            ([1748, 1738, 1653, 1778, 3542], "88961d0dfc711d4506224399ac61e519c2f0c319d23ea97cf02546cbc5d02580"),
            ([1684, 1846, 1717, 1776, 3478], "a20cda23144bf2369e9ca60851897f8f5fd6db44d158a67abedb955b9228a3f4"),
            ([1769, 1780, 1643, 1763, 3509], "53c7b12aa40a3b3aff8d00dc3fe97536652ed74484c2ebc31b59e69ebdb8263b"),
            ([1662, 1725, 1620, 1695, 3384], "b54d5c9724d043da81ca80abaab648af7d6342c44d09881d8bc89bac4e53ec12"),
            ([1785, 1715, 1696, 1753, 3478], "f6ffa5375ea1bc42077f20288bb4780e7e23b031846c21519addb65332987f27"),
            ([1810, 1684, 1706, 1727, 3483], "cffd8ddf7e3610d5cb5a3bee0bb0395689395ce4ff72a1d245d50749c23c6d31"),
            ([1685, 1787, 1756, 1735, 3483], "538f2d98c06ebd7c3077856885f763a6820c7d9fa2b719a9af4586b53b06335f"),
            ([1657, 1675, 1670, 1696, 3338], "a7c9da929fba1a6ee94ac0cd3a5e016dd000f62ab42157c160a55030e288a3fb"),
        ]
        let orientations: [DICOMOrientation] = [
            .standardAxial,
            DICOMOrientation(rowDirection: Vector3(x: -1, y: 0, z: 0),
                             columnDirection: Vector3(x: 0, y: -1, z: 0)),
            DICOMOrientation(rowDirection: Vector3(x: 1, y: 0, z: 0),
                             columnDirection: Vector3(x: 0, y: -1, z: 0)),
            DICOMOrientation(rowDirection: Vector3(x: cos(0.13), y: sin(0.13), z: 0),
                             columnDirection: Vector3(x: -sin(0.13), y: cos(0.13), z: 0))
        ]
        let size = 23
        for fixture in expected.indices {
            let orientation = orientations[fixture % 4]
            let scale = [1.0, 0.5, 0.37, 0.61][fixture / 4]
            let labelSpacing = fixture / 4 % 2 == 0 ? 1.0 : 0.43164101243019104
            let origin = fixture / 4 % 2 == 0
                ? -Double(size) * scale + 0.5 : -Double(size) * scale + 0.231
            let count = Int(ceil(Double(size) * scale * 2 / labelSpacing)) + 3
            let geometry = DentalSegmentationGeometry(
                superiorCount: count, anteriorCount: count, rightCount: count,
                superiorOrigin: origin, anteriorOrigin: origin, rightOrigin: origin,
                superiorSpacing: labelSpacing, anteriorSpacing: labelSpacing, rightSpacing: labelSpacing,
                volumeXDirection: orientation.rowDirection,
                volumeYDirection: orientation.columnDirection,
                volumeZDirection: orientation.normal
            )
            let volume = DICOMVolume(voxels: [UInt16](repeating: 0, count: size * size * size),
                info: DICOMSeriesInfo(
                    identity: StudyIdentity(), columns: size, rows: size, slices: size,
                    spacing: VoxelSpacing(row: scale, column: scale, slice: scale),
                    orientation: orientation, modality: "CT", sourceFileCount: size, ignoredFileCount: 0,
                    photometricInterpretation: "MONOCHROME2", bitsStored: 16, isSigned: false,
                    rescaleSlope: 1, rescaleIntercept: 0, valueSlope: 1, valueIntercept: 0,
                    defaultWindowCenter: 800, defaultWindowWidth: 1_600,
                    valueMinimum: 0, valueMaximum: 1_600
                ))
            let retained: [UInt8] = [0, 1, 2, 3, 4, 78, 79]
            let labels = (0..<geometry.voxelCount).map { retained[($0 * 13 + $0 / 17) % retained.count] }
            let segmentation = try DentalSegmentation(geometry: geometry, labels: labels)
            let mapping = try DentalSourceLabelMapping(segmentationGeometry: geometry, volume: volume)
            let masks = try mapping.makeMasks(for: DentalSegment.primarySegments, segmentation: segmentation)
            var bytes = Data()
            for segment in DentalSegment.primarySegments {
                let mask = try XCTUnwrap(masks[segment])
                mask.forEachSetIndex { index in
                    var value = UInt64(index).littleEndian
                    withUnsafeBytes(of: &value) { bytes.append(contentsOf: $0) }
                }
            }
            XCTAssertEqual(DentalSegment.primarySegments.map { masks[$0]!.count }, expected[fixture].counts)
            let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
            XCTAssertEqual(digest, expected[fixture].sha256, "Affine sampling fixture \(fixture)")
            XCTAssertThrowsError(try mapping.makeMasks(
                for: DentalSegment.primarySegments, segmentation: segmentation, isCancelled: { true }
            )) { XCTAssertTrue($0 is CancellationError) }
        }
    }
}
