// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import XCTest
@testable import DentalSurfaceKit

/// Tests for the package's own code: the public API, the STL file writer the
/// package uses, the patient-coordinate transform and the JSON sidecar. The
/// other test files are copied from Dental CBCT Studio with their expected
/// values unchanged. Everything here is synthetic.
final class DentalSurfaceKitAPITests: XCTestCase {
    // MARK: Attribution

    func testModelAttributionStaysVerbatim() {
        XCTAssertEqual(DentalModelInfo.originalWorkTitle, "DentalSegmentator nnU-Net pretrained model for CBCT image segmentation")
        XCTAssertEqual(DentalModelInfo.creator, "Gauthier Dot and DentalSegmentator contributors")
        XCTAssertEqual(DentalModelInfo.licenseName, "Creative Commons Attribution 4.0")
        XCTAssertEqual(DentalModelInfo.licenseURL.absoluteString, "https://creativecommons.org/licenses/by/4.0/")
        XCTAssertEqual(DentalModelInfo.trainingDatasetURL.absoluteString, "https://zenodo.org/records/10829675")
    }

    func testStructuresMapOneToOneOntoTheModelSegments() {
        XCTAssertEqual(DentalStructure.allCases.map(\.segment), DentalSegment.primarySegments)
        for structure in DentalStructure.allCases {
            XCTAssertEqual(DentalStructure(segment: structure.segment), structure)
        }
        XCTAssertEqual(DentalStructure.lowerJaw.title, "Lower jaw")
        XCTAssertEqual(SurfaceStyle(rawValue: "exact-voxels"), .exactVoxels)
    }

    // MARK: STL files

    func testStreamedSTLMatchesTheInMemorySerializer() throws {
        let mesh = Self.tetrahedron()
        let url = try temporaryFile("stream.stl")
        try STLExporter.writeBinary(for: mesh, title: "test", to: url, isCancelled: { false })
        let streamed = try Data(contentsOf: url)
        let heap = STLExporter.binaryData(for: mesh, title: "test")
        XCTAssertEqual(streamed, heap)
        XCTAssertEqual(streamed.count, 84 + 50 * mesh.triangleCount)
    }

    func testStreamedSTLAppliesTheVertexTransformToEveryCorner() throws {
        let mesh = Self.tetrahedron()
        let url = try temporaryFile("transformed.stl")
        let offset = SIMD3<Float>(10, -20, 30)
        try STLExporter.writeBinary(for: mesh, title: "test", to: url,
                                    vertexTransform: { $0 + offset }, isCancelled: { false })
        let transformed = try Data(contentsOf: url)
        let plain = STLExporter.binaryData(for: mesh, title: "test")
        for triangle in 0..<mesh.triangleCount {
            for corner in 0..<3 {
                let at = 84 + triangle * 50 + 12 + corner * 12
                let moved = Self.vector(transformed, at: at)
                let original = Self.vector(plain, at: at)
                XCTAssertEqual(moved, original + offset)
            }
        }
    }

    func testCancelledOrInvalidWritesLeaveNoFile() throws {
        let cancelledURL = try temporaryFile("cancelled.stl")
        XCTAssertThrowsError(try STLExporter.writeBinary(
            for: Self.tetrahedron(), title: "test", to: cancelledURL, isCancelled: { true }
        ))
        XCTAssertFalse(FileManager.default.fileExists(atPath: cancelledURL.path))

        let invalidURL = try temporaryFile("invalid.stl")
        let invalid = SkullMesh(
            vertices: [SIMD3(0, 0, 0), SIMD3(.nan, 0, 0), SIMD3(0, 1, 0)],
            normals: Array(repeating: SIMD3(0, 0, 1), count: 3),
            threshold: 0.5, voxelStep: 1, detail: .maximum
        )
        XCTAssertThrowsError(try STLExporter.writeBinary(for: invalid, title: "test", to: invalidURL,
                                                         isCancelled: { false }))
        XCTAssertFalse(FileManager.default.fileExists(atPath: invalidURL.path))
    }

    // MARK: Patient frame

    func testExportFrameMapsTheSceneCentreToThePatientPositionOfTheVolumeCentre() {
        // A 4 x 6 x 8 volume at 0.5 x 0.25 x 1 mm (column, row, slice) whose
        // first voxel sits at (100, 200, 300) mm with axial orientation.
        let volume = Self.volume(columns: 4, rows: 6, slices: 8, firstImagePosition: Vector3(x: 100, y: 200, z: 300))
        let transform = SurfaceExportFrame.patientVertexTransform(volume: volume)
        // Scene frame: (column, slice, -row) millimetres about the centre.
        let centre = transform(SIMD3<Float>(0, 0, 0))
        XCTAssertEqual(centre.x, 100 + 1.5 * 0.5, accuracy: 1e-4)
        XCTAssertEqual(centre.y, 200 + 2.5 * 0.25, accuracy: 1e-4)
        XCTAssertEqual(centre.z, 300 + 3.5 * 1, accuracy: 1e-4)
        // One millimetre along the scene's -z is one millimetre along +row.
        let alongRow = transform(SIMD3<Float>(0, 0, -1))
        XCTAssertEqual(alongRow.y - centre.y, 1, accuracy: 1e-4)
        XCTAssertEqual(SurfaceExportFrame.coordinateSystem(volume: volume), "DICOM patient LPS millimeters")
    }

    // MARK: Sidecar

    func testSidecarHasNoIdentifiersAndSaysTheSurfaceIsUnreviewed() throws {
        let (study, result) = try Self.boxSegmentation()
        let surface = try result.surface(for: .lowerJaw, style: .exactVoxels)
        XCTAssertEqual(surface.structures, [.lowerJaw])
        XCTAssertGreaterThan(surface.triangleCount, 0)
        XCTAssertNil(surface.isPrintReady)

        let json = try surface.sidecarJSON(generatedAt: Date(timeIntervalSince1970: 0))
        let text = try XCTUnwrap(String(data: json, encoding: .utf8))
        for identifier in ["SYNTHETIC", "PHANTOM", "1.2.3"] {
            XCTAssertFalse(text.contains(identifier), identifier)
        }
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: json) as? [String: Any])
        XCTAssertEqual(object["reviewedByPerson"] as? Bool, false)
        XCTAssertEqual(object["isModelGenerated"] as? Bool, true)
        XCTAssertEqual(object["requiresReviewAgainstSourceImages"] as? Bool, true)
        XCTAssertEqual(object["surfaceStyle"] as? String, "exact-voxels")
        XCTAssertEqual(object["coordinateSystem"] as? String, study.coordinateSystem)
        let structures = try XCTUnwrap(object["structures"] as? [[String: Any]])
        XCTAssertEqual(structures.first?["modelClasses"] as? [Int], [2], "DentalSegmentator class 2 is the mandible")
        let model = try XCTUnwrap(object["model"] as? [String: Any])
        XCTAssertEqual(model["license"] as? String, "Creative Commons Attribution 4.0")
        XCTAssertEqual(model["source"] as? String, "https://zenodo.org/records/10829675")
        XCTAssertNil(object["smoothSurface"])
        XCTAssertNotNil(object["exactVoxels"])

        let url = try temporaryFile("lower-jaw.json")
        try surface.writeSidecar(to: url)
        XCTAssertThrowsError(try surface.writeSidecar(to: url), "an existing file is never overwritten")

        let stl = url.deletingLastPathComponent().appendingPathComponent("lower-jaw.stl")
        try surface.writeSTL(to: stl)
        let header = try XCTUnwrap(String(data: Data(try Data(contentsOf: stl).prefix(80)), encoding: .utf8))
        XCTAssertTrue(header.hasPrefix("Not reviewed - DentalSurfaceKit - lower-jaw"), header)
    }

    func testFragmentsTooSmallForASurfaceAreReportedAsSuch() throws {
        // 4 x 4 x 4 model voxels of upper teeth, about 3.7 mm³: below the
        // Smooth surface's 10 mm³ minimum piece size for teeth.
        let (_, result) = try Self.boxSegmentation(upperTeethFragment: true)
        XCTAssertTrue(result.structuresFound.contains(.upperTeeth))
        XCTAssertThrowsError(try result.surface(for: .upperTeeth, style: .smooth)) { error in
            guard case DentalSurfaceKitError.surfaceTooSmall = error else {
                return XCTFail("unexpected \(error)")
            }
        }
    }

    func testMissingStructuresAreReportedRatherThanBuilt() throws {
        let (_, result) = try Self.boxSegmentation()
        XCTAssertEqual(result.structuresFound, [.lowerJaw])
        XCTAssertThrowsError(try result.surface(for: .canals)) { error in
            guard case DentalSurfaceKitError.structureNotFound(.canals) = error else {
                return XCTFail("unexpected \(error)")
            }
        }
        XCTAssertThrowsError(try result.combinedSurface(for: []))
    }

    func testBuildsInACancelledTaskStopWithCancellationError() async throws {
        let (_, result) = try Self.boxSegmentation()
        let task = Task { () -> Error? in
            withUnsafeCurrentTask { $0?.cancel() }
            do {
                _ = try result.surface(for: .lowerJaw, style: .exactVoxels)
                return nil
            } catch {
                return error
            }
        }
        let error = await task.value
        XCTAssertTrue(error is CancellationError, "\(String(describing: error))")
    }

    func testSeriesIndexMessagesNameTheValidRange() {
        XCTAssertEqual(DentalSurfaceKitError.seriesIndexOutOfRange(3, seriesCount: 2).errorDescription,
                       "Series index 3 is out of range; this folder has 2 series (0 to 1).")
        let none = DentalSurfaceKitError.seriesIndexOutOfRange(0, seriesCount: 0).errorDescription ?? ""
        XCTAssertTrue(none.contains("no series to choose by index"), none)
    }

    // MARK: Printing never shows identifiers

    func testPrintingAStudyResultOrSurfaceShowsNoIdentifiers() throws {
        let (study, result) = try Self.boxSegmentation()
        let surface = try result.surface(for: .lowerJaw, style: .exactVoxels)
        let values: [Any] = [study, result, surface]
        for value in values {
            var dumped = ""
            dump(value, to: &dumped)
            for text in [String(describing: value), String(reflecting: value), dumped, "\(value)"] {
                for identifier in ["1.2.3.4", "1.2.3.5", "SYNTHETIC", "PHANTOM", "StudyIdentity", "voxels:", "info"] {
                    XCTAssertFalse(text.contains(identifier), "\(identifier) in \(text)")
                }
            }
        }
        XCTAssertEqual(String(describing: study), "CBCTStudy(40 x 80 x 30 voxels at 0.5 x 0.25 x 1 mm)")
        XCTAssertEqual(String(describing: result), "DentalSegmentationResult(40 x 80 x 30 voxels, found: lower-jaw)")
        XCTAssertTrue(String(describing: surface).hasPrefix("DentalSurface(lower-jaw, exact-voxels, "))
    }

    // MARK: Loading a study

    func testLoadFailuresAreThePackagesOwnErrorWithTheLoadersWords() throws {
        let missing = try temporaryFile("no-such-scan")
        for load in [{ _ = try CBCTStudy.load(from: missing) }, { _ = try CBCTStudy.listSeries(in: missing) }] {
            XCTAssertThrowsError(try load()) { error in
                guard case DentalSurfaceKitError.studyCouldNotBeLoaded(let text) = error else {
                    return XCTFail("unexpected \(error)")
                }
                XCTAssertEqual(text, DICOMLoadError.sourceNotFound.localizedDescription)
                XCTAssertEqual(error.localizedDescription, DICOMLoadError.sourceNotFound.localizedDescription,
                               "the message is unchanged")
            }
        }
        XCTAssertTrue(CBCTStudy.publicLoadError(DICOMLoadError.loadCancelled) is CancellationError)
        guard case DentalSurfaceKitError.seriesIndexOutOfRange(3, seriesCount: 1) =
            CBCTStudy.publicLoadError(DentalSurfaceKitError.seriesIndexOutOfRange(3, seriesCount: 1)) else {
            return XCTFail("the package's own errors pass through")
        }
    }

    // MARK: Loading a model

    func testAnUnsupportedModelExtensionFailsBeforeAnythingIsCompiled() async throws {
        let before = Self.temporaryModelFiles()
        let url = try temporaryFile("DentalSegmentator.onnx")
        try Data("not a model".utf8).write(to: url)
        do {
            _ = try await DentalSegmenter.load(modelAt: url)
            XCTFail("loaded an .onnx file")
        } catch DentalSurfaceKitError.unsupportedModelFile(let name) {
            XCTAssertEqual(name, "DentalSegmentator.onnx")
        }
        XCTAssertEqual(Self.temporaryModelFiles(), before)
        let message = DentalSurfaceKitError.unsupportedModelFile("x.onnx").localizedDescription
        XCTAssertTrue(message.contains(".mlmodel,"), message)
    }

    func testEveryAcceptedModelExtensionIsLoadedAndAFailureLeavesNoTemporaryFiles() async throws {
        let before = Self.temporaryModelFiles()
        // An invalid file of each accepted kind (upper case is accepted too).
        let model = try temporaryFile("Broken.mlmodel")
        try Data("not a model".utf8).write(to: model)
        let package = try temporaryFile("Broken.MLPACKAGE")
        try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
        let compiled = try temporaryFile("Broken.mlmodelc")
        try FileManager.default.createDirectory(at: compiled, withIntermediateDirectories: true)

        for (url, compiles) in [(model, true), (package, true), (compiled, false)] {
            do {
                _ = try await DentalSegmenter.load(modelAt: url)
                XCTFail("loaded \(url.lastPathComponent)")
            } catch DentalSurfaceKitError.modelNotSupported(let text) {
                XCTAssertTrue(compiles, "\(url.lastPathComponent): \(text)")
                XCTAssertTrue(text.contains("Core ML could not read \(url.lastPathComponent) as a model"), text)
                // Not the link a `.mlpackage` is compiled through.
                XCTAssertFalse(text.contains("DentalSurfaceKit-\(getpid())-"), text)
            } catch DentalSurfaceKitError.segmentationFailed(let text) {
                // A compiled model is loaded, not compiled.
                XCTAssertFalse(compiles, "\(url.lastPathComponent): \(text)")
                XCTAssertTrue(text.hasPrefix("DentalSegmentator could not be loaded or run"), text)
            }
            XCTAssertEqual(Self.temporaryModelFiles(), before, url.lastPathComponent)
        }
    }

    func testALoadRemovesTheTemporaryFolderOfAProcessThatWasKilled() async throws {
        let finished = Process()
        finished.executableURL = URL(fileURLWithPath: "/usr/bin/true")
        try finished.run()
        finished.waitUntilExit()
        let temporary = FileManager.default.temporaryDirectory
        let ended = temporary.appendingPathComponent("DentalSurfaceKit-\(finished.processIdentifier)-\(UUID().uuidString)")
        let running = temporary.appendingPathComponent("DentalSurfaceKit-\(getpid())-\(UUID().uuidString)")
        for folder in [ended, running] {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        }
        addTeardownBlock { try? FileManager.default.removeItem(at: running) }
        let model = try temporaryFile("Broken.mlmodel")
        try Data("not a model".utf8).write(to: model)
        _ = try? await DentalSegmenter.load(modelAt: model)
        XCTAssertFalse(FileManager.default.fileExists(atPath: ended.path), "left by a process that has ended")
        XCTAssertTrue(FileManager.default.fileExists(atPath: running.path), "this process still runs")
    }

    func testQuittingAtOnceRemovesThisProcesssCompileAndLeavesAnotherProcesssAlone() async throws {
        let temporary = FileManager.default.temporaryDirectory
        func compiledModels(named name: String) -> [URL] {
            [name, "\(name)_\(UUID().uuidString)"].map {
                temporary.appendingPathComponent("\($0).mlmodelc", isDirectory: true)
            }
        }
        // Another process compiling a model of the same name, at the same time.
        let name = "Shared\(UUID().uuidString.prefix(8))"
        let model = try temporaryFile("\(name).mlpackage")
        let theirs = compiledModels(named: name)
        var ours: [URL] = []
        addTeardownBlock { [theirs] in for url in theirs { try? FileManager.default.removeItem(at: url) } }
        let (token, folder) = try TemporaryModelFiles.makeFolder()
        _ = try await TemporaryModelFiles.compile(model, in: folder, for: token) { source in
            // Core ML compiles a link with a name of this process's own.
            XCTAssertEqual(source.deletingLastPathComponent().path, folder.path)
            XCTAssertEqual(try FileManager.default.destinationOfSymbolicLink(atPath: source.path), model.path)
            ours = compiledModels(named: source.deletingPathExtension().lastPathComponent)
            for url in theirs + ours { try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false) }
            TemporaryModelFiles.removeAllNow()
            return model
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.path))
        for url in ours {
            XCTAssertFalse(FileManager.default.fileExists(atPath: url.path), "\(url.lastPathComponent) is this process's")
        }
        for url in theirs {
            XCTAssertTrue(FileManager.default.fileExists(atPath: url.path), "\(url.lastPathComponent) is another process's")
        }
    }

    func testAModelFileIsCompiledWhereItIsSoItsWeightsFolderIsFound() async throws {
        let model = try temporaryFile("Model.mlmodel")
        let (token, folder) = try TemporaryModelFiles.makeFolder()
        defer { TemporaryModelFiles.remove(token) }
        let source = try await TemporaryModelFiles.compile(model, in: folder, for: token) { $0 }
        XCTAssertEqual(source, model)
    }

    /// The compiled models and package folders in the temporary directory.
    private static func temporaryModelFiles() -> Set<String> {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: FileManager.default.temporaryDirectory.path)) ?? []
        return Set(names.filter { $0.hasSuffix(".mlmodelc") || $0.hasPrefix("DentalSurfaceKit-") })
    }

    // MARK: Fixtures

    private static func tetrahedron() -> SkullMesh {
        let a = SIMD3<Float>(0, 0, 0), b = SIMD3<Float>(1, 0, 0)
        let c = SIMD3<Float>(0, 1, 0), d = SIMD3<Float>(0, 0, 1)
        let vertices = [a, c, b, a, b, d, a, d, c, b, c, d]
        return SkullMesh(vertices: vertices, normals: Array(repeating: SIMD3(0, 0, 1), count: vertices.count),
                         threshold: 0.5, voxelStep: 1, detail: .maximum)
    }

    private static func vector(_ data: Data, at offset: Int) -> SIMD3<Float> {
        func float(_ at: Int) -> Float {
            Float(bitPattern: data.subdata(in: at..<(at + 4)).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) })
        }
        return SIMD3(float(offset), float(offset + 4), float(offset + 8))
    }

    /// A path in a new temporary folder that is removed after the test.
    private func temporaryFile(_ name: String) throws -> URL {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("DentalSurfaceKitAPITests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        return folder.appendingPathComponent(name)
    }

    private static func volume(
        columns: Int, rows: Int, slices: Int, firstImagePosition: Vector3? = nil,
        voxels: [UInt16]? = nil
    ) -> DICOMVolume {
        var info = DICOMSeriesInfo(
            identity: StudyIdentity(
                studyInstanceUID: "1.2.3.4", seriesInstanceUID: "1.2.3.5",
                seriesDescription: "SYNTHETIC PHANTOM"
            ),
            columns: columns, rows: rows, slices: slices,
            spacing: VoxelSpacing(row: 0.25, column: 0.5, slice: 1),
            orientation: .standardAxial,
            modality: "CT", sourceFileCount: slices, ignoredFileCount: 0,
            photometricInterpretation: "MONOCHROME2", bitsStored: 16, isSigned: false,
            rescaleSlope: 1, rescaleIntercept: -1_024, valueSlope: 1, valueIntercept: -1_024,
            defaultWindowCenter: 400, defaultWindowWidth: 2_000,
            valueMinimum: -1_024, valueMaximum: 3_071
        )
        info.firstImagePosition = firstImagePosition
        return DICOMVolume(
            voxels: voxels ?? [UInt16](repeating: 24, count: columns * rows * slices),
            info: info
        )
    }

    /// A study whose model labels hold one box of lower jaw and, optionally,
    /// a tiny fragment of upper teeth.
    private static func boxSegmentation(upperTeethFragment: Bool = false) throws -> (CBCTStudy, DentalSegmentationResult) {
        let volume = volume(columns: 40, rows: 80, slices: 30, firstImagePosition: Vector3(x: 5, y: 6, z: 7))
        let geometry = try DentalSegmentatorEngine.makeGeometry(volume: volume)
        var labels = [UInt8](repeating: 0, count: geometry.voxelCount)
        for superior in 30..<60 {
            for anterior in 10..<30 {
                for right in 10..<30 {
                    labels[geometry.linearIndex(superior: superior, anterior: anterior, right: right)] =
                        DentalAnatomyLabel.lowerJawbone.rawValue
                }
            }
        }
        if upperTeethFragment {
            for superior in 70..<74 {
                for anterior in 20..<24 {
                    for right in 20..<24 {
                        labels[geometry.linearIndex(superior: superior, anterior: anterior, right: right)] =
                            DentalAnatomyLabel.aggregateUpperTeeth.rawValue
                    }
                }
            }
        }
        let segmentation = try DentalSegmentation(geometry: geometry, labels: labels)
        let study = CBCTStudy(volume: volume)
        return (study, try DentalSegmentationResult(study: study, segmentation: segmentation))
    }
}
