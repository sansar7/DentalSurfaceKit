// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import XCTest
@testable import DentalSurfaceKit

/// Complete DICOM images that are not slices of a scan (grayscale
/// screenshots saved as secondary captures, images without slice position
/// and orientation) are not reported as unreadable slices; files that could
/// have been slices still are. Synthetic files only.
final class DICOMNonSliceImageTests: XCTestCase {
    private static let secondaryCapture = "1.2.840.10008.5.1.4.1.1.7"
    private static let ctImage = "1.2.840.10008.5.1.4.1.1.2"
    private static let vlPhotographic = "1.2.840.10008.5.1.4.1.1.77.1.4"
    private static let jpegBaseline = "1.2.840.10008.1.2.4.50"
    private static let jpeg2000 = "1.2.840.10008.1.2.4.91"
    private static let geometry = (position: "0\\0\\9", orientation: "1\\0\\0\\0\\1\\0")

    private func makeFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("cbct-non-slice-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        return folder
    }

    /// Four 4 × 5 slices 0.4 mm apart named `IM000000` to `IM000003`.
    @discardableResult
    private func writeSeries(into folder: URL, count: Int = 4) throws -> [URL] {
        try (0..<count).map { slice in
            var file = DICOMFixtureBuilder.ctSlice(
                transferSyntax: "1.2.840.10008.1.2.1", rows: 4, columns: 5, bitsStored: 12, signed: false,
                instance: slice + 1, position: Double(slice) * 0.4, seriesDescription: "CBCT",
                pixelSpacing: "0.4\\0.4")
            file.nativePixelData([UInt16](repeating: UInt16(100 + slice), count: 20))
            let url = folder.appendingPathComponent(String(format: "IM%06d", slice))
            try file.data.write(to: url)
            return url
        }
    }

    /// A complete grayscale image, by default a secondary capture with 8-bit
    /// pixels and neither slice position nor orientation, like the pictures
    /// scanner software saves beside a scan.
    /// `transferSyntax` other than Explicit VR Little Endian writes the
    /// pixels as one encapsulated fragment, as a compressing exporter does.
    private func image(
        sopClass: String = secondaryCapture, bitsAllocated: UInt16 = 8,
        position: String? = nil, orientation: String? = nil, z: Int = 0,
        series: String = "1.2.826.0.1.3680043.2.1125.50",
        transferSyntax: String = "1.2.840.10008.1.2.1",
        photometric: String = "MONOCHROME2", samplesPerPixel: UInt16 = 1,
        privatePadding: Int = 0
    ) -> Data {
        let rows = 6, columns = 8
        var file = DICOMFixtureBuilder()
        file.text(0x0002_0002, "UI", sopClass)
        file.text(0x0002_0010, "UI", transferSyntax)
        file.text(0x0008_0016, "UI", sopClass)
        file.text(0x0008_0018, "UI", "\(series).\(z + 1)")
        file.text(0x0008_0060, "CS", "CT")
        file.text(0x0020_000D, "UI", "1.2.826.0.1.3680043.2.1125.0")
        file.text(0x0020_000E, "UI", series)
        file.text(0x0020_0013, "IS", "\(z + 1)")
        if let position { file.text(0x0020_0032, "DS", position) }
        if let orientation { file.text(0x0020_0037, "DS", orientation) }
        file.us(0x0028_0002, samplesPerPixel)
        file.text(0x0028_0004, "CS", photometric)
        file.us(0x0028_0010, UInt16(rows))
        file.us(0x0028_0011, UInt16(columns))
        file.text(0x0028_0030, "DS", "0.5\\0.5")
        file.us(0x0028_0100, bitsAllocated)
        file.us(0x0028_0101, min(bitsAllocated, 16))
        file.us(0x0028_0102, min(bitsAllocated, 16) - 1)
        file.us(0x0028_0103, 0)
        if privatePadding > 0 {
            // A large private element, so the header runs past a short read.
            file.text(0x0029_0010, "LO", "SYNTHETIC")
            file.raw(DICOMFixtureBuilder.elementBytes(0x0029_1000, "OB", Data(count: privatePadding)))
        }
        let byteCount = rows * columns * Int(samplesPerPixel) * Int(bitsAllocated) / 8
        let pixels = Data((0..<byteCount).map { UInt8(($0 + z) & 0x7F) })
        if transferSyntax == "1.2.840.10008.1.2.1" {
            file.raw(DICOMFixtureBuilder.elementBytes(0x7FE0_0010, bitsAllocated == 8 ? "OB" : "OW", pixels))
        } else {
            // Stand-in bytes: these codecs are never decoded.
            file.encapsulatedPixelData(frames: [[Data([0xFF, 0xD8]) + pixels + Data([0xFF, 0xD9])]],
                                       offsetTable: false)
        }
        return file.data
    }

    /// Cuts a file inside its Pixel Data, as an interrupted copy does.
    private func truncate(_ url: URL) throws {
        let bytes = try Data(contentsOf: url)
        try bytes.prefix(bytes.count - 10).write(to: url)
    }

    private func expectError(_ url: URL, file: StaticString = #filePath, line: UInt = #line,
                             _ check: (DICOMLoadError) -> Bool) {
        XCTAssertThrowsError(try DICOMSeriesLoader.load(sourceURL: url), file: file, line: line) { error in
            guard let loadError = error as? DICOMLoadError, check(loadError) else {
                return XCTFail("Unexpected error: \(error)", file: file, line: line)
            }
        }
    }

    func testGrayscaleScreenshotsBesideACompleteSeriesAreNotCounted() throws {
        let folder = try makeFolder()
        try writeSeries(into: folder)
        try image().write(to: folder.appendingPathComponent("SC000001"))
        try image(z: 1).write(to: folder.appendingPathComponent("screenshot.dcm"))
        let volume = try DICOMSeriesLoader.load(sourceURL: folder)
        XCTAssertEqual(volume.slices, 4)
        XCTAssertEqual(volume.info.unreadableImageFileCount, 0)
        XCTAssertEqual(volume.info.ignoredFileCount, 2)
        XCTAssertEqual(try CBCTStudy.load(from: folder).unreadableFileCount, 0)

        // A slice cut short beside them is still counted, and only it.
        let slices = try writeSeries(into: folder, count: 5)
        try truncate(slices[4])
        let shortened = try DICOMSeriesLoader.load(sourceURL: folder)
        XCTAssertEqual(shortened.slices, 4)
        XCTAssertEqual(shortened.info.unreadableImageFileCount, 1)
    }

    func testScreenshotCutShortStillCounts() throws {
        // A secondary capture whose Pixel Data runs past the end of the file
        // is a damaged file, which might have been a slice.
        let folder = try makeFolder()
        try writeSeries(into: folder)
        let screenshot = folder.appendingPathComponent("SC000001")
        try image().write(to: screenshot)
        try truncate(screenshot)
        XCTAssertEqual(try DICOMSeriesLoader.load(sourceURL: folder).info.unreadableImageFileCount, 1)
    }

    func testScreenshotAloneSaysThereIsNoCTSliceHere() throws {
        let folder = try makeFolder()
        let screenshot = folder.appendingPathComponent("screenshot.dcm")
        try image().write(to: screenshot)
        for source in [folder, screenshot] {
            expectError(source) {
                if case .notASlice("screenshot.dcm", reason: nil) = $0 { true } else { false }
            }
        }
        let message = DICOMLoadError.notASlice("screenshot.dcm", reason: nil).localizedDescription
        XCTAssertTrue(message.hasPrefix("screenshot.dcm is a secondary capture"), message)
        XCTAssertTrue(message.contains("not a slice of a CT scan"), message)
    }

    func testSecondaryCaptureSlicesWithGeometryStillLoad() throws {
        // Some exporters store real slices as secondary captures; with slice
        // geometry they form a volume exactly as before.
        let folder = try makeFolder()
        for z in 0..<3 {
            try image(position: "0\\0\\\(Double(z) * 0.5)", orientation: "1\\0\\0\\0\\1\\0", z: z)
                .write(to: folder.appendingPathComponent("SC00000\(z)"))
        }
        let volume = try DICOMSeriesLoader.load(sourceURL: folder)
        XCTAssertEqual(volume.slices, 3)
        XCTAssertEqual(volume.info.spacing.slice, 0.5, accuracy: 1e-9)
        XCTAssertEqual(volume.info.unreadableImageFileCount, 0)
    }

    func testCTImageWithSliceGeometryAndAnUnsupportedPixelFormatStillCounts() throws {
        // 32-bit pixels are not supported, but with slice geometry this
        // could be a slice of the scan, so it is reported.
        let folder = try makeFolder()
        try writeSeries(into: folder)
        try image(sopClass: Self.ctImage, bitsAllocated: 32, position: "0\\0\\9",
                  orientation: "1\\0\\0\\0\\1\\0").write(to: folder.appendingPathComponent("IM000009"))
        XCTAssertEqual(try DICOMSeriesLoader.load(sourceURL: folder).info.unreadableImageFileCount, 1)

        // A secondary capture with the same fault is a picture, not a slice.
        let other = try makeFolder()
        try writeSeries(into: other)
        try image(bitsAllocated: 32, position: "0\\0\\9", orientation: "1\\0\\0\\0\\1\\0")
            .write(to: other.appendingPathComponent("SC000009"))
        XCTAssertEqual(try DICOMSeriesLoader.load(sourceURL: other).info.unreadableImageFileCount, 0)
    }

    func testCompleteImagesWithoutSliceGeometryAreNotCounted() throws {
        let folder = try makeFolder()
        try writeSeries(into: folder)
        // A CT Image Storage object with neither position nor orientation.
        try image(sopClass: Self.ctImage).write(to: folder.appendingPathComponent("IM000099"))
        XCTAssertEqual(try DICOMSeriesLoader.load(sourceURL: folder).info.unreadableImageFileCount, 0)

        // Lacking only one of them, it may be a damaged slice: counted.
        let partial = try makeFolder()
        try writeSeries(into: partial)
        try image(sopClass: Self.ctImage, orientation: "1\\0\\0\\0\\1\\0")
            .write(to: partial.appendingPathComponent("IM000099"))
        XCTAssertEqual(try DICOMSeriesLoader.load(sourceURL: partial).info.unreadableImageFileCount, 1)
    }

    func testFolderOfCTImagesWithoutGeometryExplainsTheMissingGeometry() throws {
        // When nothing in the folder can be used, the check that the images
        // failed is reported, not a guess that they are screenshots.
        let folder = try makeFolder()
        for z in 0..<3 {
            try image(sopClass: Self.ctImage, z: z).write(to: folder.appendingPathComponent("IM00000\(z)"))
        }
        expectError(folder) {
            if case .inconsistentSeries(let detail) = $0 { detail.contains("physical measurement") } else { false }
        }
    }

    func testScreenshotsAndPhotosInAnUnsupportedCodecAreNotCounted() throws {
        // The pixels cannot be decoded, but the header says these are
        // pictures, as it does for readable ones.
        let folder = try makeFolder()
        try writeSeries(into: folder)
        try image(transferSyntax: Self.jpegBaseline).write(to: folder.appendingPathComponent("SC000001"))
        try image(z: 1, transferSyntax: Self.jpegBaseline, photometric: "YBR_FULL_422", samplesPerPixel: 3)
            .write(to: folder.appendingPathComponent("SC000002"))
        // A photograph is not a slice, even with slice geometry.
        try image(sopClass: Self.vlPhotographic, position: Self.geometry.position,
                  orientation: Self.geometry.orientation, z: 2, transferSyntax: Self.jpeg2000)
            .write(to: folder.appendingPathComponent("VL000001"))
        try image(sopClass: Self.vlPhotographic, z: 3, transferSyntax: Self.jpeg2000,
                  photometric: "RGB", samplesPerPixel: 3)
            .write(to: folder.appendingPathComponent("VL000002"))
        // A CT image with neither position nor orientation, like a panoramic.
        try image(sopClass: Self.ctImage, z: 4, transferSyntax: Self.jpeg2000)
            .write(to: folder.appendingPathComponent("IM000099"))
        let volume = try DICOMSeriesLoader.load(sourceURL: folder)
        XCTAssertEqual(volume.slices, 4)
        XCTAssertEqual(volume.info.unreadableImageFileCount, 0)
        XCTAssertEqual(volume.info.ignoredFileCount, 5)
        XCTAssertEqual(try CBCTStudy.load(from: folder).unreadableFileCount, 0)
    }

    func testCTSliceInAnUnsupportedCodecStillCounts() throws {
        // With slice geometry it could be a slice of the scan: reported.
        let folder = try makeFolder()
        try writeSeries(into: folder)
        try image(sopClass: Self.ctImage, position: Self.geometry.position, orientation: Self.geometry.orientation,
                  transferSyntax: Self.jpeg2000).write(to: folder.appendingPathComponent("IM000009"))
        let volume = try DICOMSeriesLoader.load(sourceURL: folder)
        XCTAssertEqual(volume.slices, 4)
        XCTAssertEqual(volume.info.unreadableImageFileCount, 1)
        XCTAssertEqual(try CBCTStudy.load(from: folder).unreadableFileCount, 1)
    }

    func testScreenshotInAnUnsupportedCodecAloneNamesTheCodec() throws {
        let folder = try makeFolder()
        let screenshot = folder.appendingPathComponent("screenshot.dcm")
        try image(transferSyntax: Self.jpegBaseline).write(to: screenshot)
        expectError(screenshot) {
            if case .unsupportedTransferSyntax(let syntax) = $0 { syntax.contains("JPEG Baseline") } else { false }
        }
    }

    func testUnsupportedCodecHeaderPastAShortReadIsStillClassified() throws {
        // The header runs past the first read; reading on finds Pixel Data.
        let folder = try makeFolder()
        let screenshot = folder.appendingPathComponent("SC000001")
        try image(transferSyntax: Self.jpegBaseline, privatePadding: 4_096).write(to: screenshot)
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: screenshot, initialHeaderBytes: 256)) { error in
            guard case .notASlice(_, reason: .unsupportedTransferSyntax?)? = error as? DICOMLoadError else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
        let slice = folder.appendingPathComponent("IM000009")
        try image(sopClass: Self.ctImage, position: Self.geometry.position, orientation: Self.geometry.orientation,
                  transferSyntax: Self.jpeg2000, privatePadding: 4_096).write(to: slice)
        XCTAssertThrowsError(try DICOMParser.inspectFrames(url: slice, initialHeaderBytes: 256)) { error in
            guard case .unsupportedTransferSyntax? = error as? DICOMLoadError else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
    }
}
