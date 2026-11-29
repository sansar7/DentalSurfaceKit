// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import XCTest
import DentalSurfaceKit

/// Runs the whole pipeline, through the public API only, on a scan of your
/// own. Skipped unless both variables are set:
///
///     DENTALSURFACEKIT_MODEL=/path/to/DentalSegmentator.mlpackage \
///     DENTALSURFACEKIT_STUDY=/path/to/dicom-folder \
///     swift test --filter RealScanIntegrationTests
///
/// `DENTALSURFACEKIT_SERIES` picks a series when the folder holds several.
/// No scan data is stored in this repository. The surfaces are written to a
/// temporary folder that is deleted when the test ends, and nothing about the
/// scan is printed.
final class RealScanIntegrationTests: XCTestCase {
    func testEveryFoundStructureBecomesAClosedSmoothSurface() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let modelPath = environment["DENTALSURFACEKIT_MODEL"], !modelPath.isEmpty,
              let studyPath = environment["DENTALSURFACEKIT_STUDY"], !studyPath.isEmpty else {
            throw XCTSkip("Set DENTALSURFACEKIT_MODEL and DENTALSURFACEKIT_STUDY to run this test on a scan of your own.")
        }
        let series = environment["DENTALSURFACEKIT_SERIES"].flatMap { Int($0) }
        let study = try CBCTStudy.load(from: URL(fileURLWithPath: studyPath), seriesIndex: series)
        let segmenter = try await DentalSegmenter.load(modelAt: URL(fileURLWithPath: modelPath))
        let result = try await segmenter.segment(study)
        XCTAssertFalse(result.structuresFound.isEmpty, "The model found no dental structure in this scan.")

        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("RealScanIntegrationTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try Self.buildAndWriteSurfaces(result, into: folder)
    }

    /// Synchronous, so no surface is held across an `await`.
    private static func buildAndWriteSurfaces(_ result: DentalSegmentationResult, into folder: URL) throws {
        for structure in result.structuresFound {
            let surface: DentalSurface
            do {
                surface = try result.surface(for: structure, style: .smooth)
            } catch DentalSurfaceKitError.surfaceTooSmall {
                continue  // Only fragments were labelled; reported, not an error.
            }
            XCTAssertGreaterThan(surface.triangleCount, 0, structure.rawValue)
            XCTAssertEqual(surface.isPrintReady, true,
                           "The Smooth \(structure.name) surface is not print-ready (closed, manifold, no pinched vertices, positive volume). Run dental-surfaces on this scan and read the sidecar's smoothSurface record.")

            let stl = folder.appendingPathComponent("\(structure.rawValue).stl")
            let json = folder.appendingPathComponent("\(structure.rawValue).json")
            // The sidecar first, so an STL never exists without the record
            // that says it is unreviewed.
            try surface.writeSidecar(to: json)
            try surface.writeSTL(to: stl)
            let size = try XCTUnwrap(try FileManager.default.attributesOfItem(atPath: stl.path)[.size] as? Int)
            XCTAssertEqual(size, 84 + 50 * surface.triangleCount, "Binary STL size for \(structure.rawValue)")
            let sidecar = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: json)) as? [String: Any])
            XCTAssertEqual(sidecar["reviewedByPerson"] as? Bool, false)
        }
    }
}
