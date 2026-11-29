// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import CoreML
import CryptoKit
import XCTest
@testable import DentalSurfaceKit

private final class CancellationCountdown: @unchecked Sendable {
    private let lock = NSLock()
    private var remainingFalsePolls: Int
    private var polls = 0

    init(remainingFalsePolls: Int) {
        self.remainingFalsePolls = remainingFalsePolls
    }

    var pollCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return polls
    }

    func isCancelled() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        polls += 1
        guard remainingFalsePolls > 0 else { return true }
        remainingFalsePolls -= 1
        return false
    }
}

/// Contract tests for the dental model and label-volume adapter. Most tests
/// exercise geometry, input preprocessing and label handling without running
/// the model; cleanup is covered by `DentalSegmentationPostprocessorTests`.
/// The model tests compile and load a converted model, so they run only when
/// `DENTALSURFACEKIT_MODEL` names a `.mlpackage` (the model is not stored in
/// this repository); otherwise they are skipped. The checksum comparison with
/// the reference conversion also needs
/// `DENTALSURFACEKIT_CHECK_REFERENCE_CHECKSUMS=1`.
final class DentalSegmentationTests: XCTestCase {
    /// The `.mlpackage` named by `DENTALSURFACEKIT_MODEL`, or a skip.
    private static func modelPackageFromEnvironment() throws -> URL {
        guard let path = ProcessInfo.processInfo.environment["DENTALSURFACEKIT_MODEL"], !path.isEmpty else {
            throw XCTSkip("Set DENTALSURFACEKIT_MODEL to a DentalSegmentator .mlpackage to run this test.")
        }
        return URL(fileURLWithPath: path, isDirectory: true).resolvingSymlinksInPath()
    }

    /// Compares the model with the byte-level checksums of the reference
    /// conversion recorded in `DentalModelInfo`. A model you convert yourself
    /// does not match them: Core ML writes random item identifiers into
    /// `Manifest.json`, and the `model.mlmodel` bytes can differ with protobuf
    /// map ordering. So this test runs only when
    /// `DENTALSURFACEKIT_CHECK_REFERENCE_CHECKSUMS=1` is also set, for checking
    /// a copy of the reference conversion itself. Any correctly converted
    /// model passes `testModelMatchesInterfaceAndProvenanceContract`.
    func testModelMatchesReferenceConversionChecksums() throws {
        guard ProcessInfo.processInfo.environment["DENTALSURFACEKIT_CHECK_REFERENCE_CHECKSUMS"] == "1" else {
            throw XCTSkip(
                "Set DENTALSURFACEKIT_CHECK_REFERENCE_CHECKSUMS=1 to compare the model with the reference conversion's checksums; a model you convert yourself does not match them."
            )
        }
        let package = try Self.modelPackageFromEnvironment()
        let files = [
            (
                "Data/com.apple.CoreML/weights/weight.bin",
                DentalModelInfo.convertedWeightsSHA256
            ),
            (
                "Data/com.apple.CoreML/model.mlmodel",
                DentalModelInfo.convertedSpecificationSHA256
            ),
            (
                "Manifest.json",
                DentalModelInfo.convertedManifestSHA256
            )
        ]

        let enumerator = try XCTUnwrap(
            FileManager.default.enumerator(
                at: package,
                includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles]
            )
        )
        let actualPaths = enumerator.compactMap { item -> String? in
            guard let url = item as? URL,
                  (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else {
                return nil
            }
            return String(url.resolvingSymlinksInPath().path.dropFirst(package.path.count + 1))
        }
        XCTAssertEqual(Set(actualPaths), Set(files.map(\.0)))

        for (relativePath, expected) in files {
            let actual = try sha256(of: package.appendingPathComponent(relativePath))
            XCTAssertEqual(actual, expected, relativePath)
        }

        var treeDigest = SHA256()
        for relativePath in actualPaths.sorted() {
            treeDigest.update(data: Data(relativePath.utf8))
            treeDigest.update(data: Data([0]))
            treeDigest.update(data: Data(try sha256Digest(
                of: package.appendingPathComponent(relativePath)
            )))
            treeDigest.update(data: Data([0x0A]))
        }
        XCTAssertEqual(
            treeDigest.finalize().map { String(format: "%02x", $0) }.joined(),
            DentalModelInfo.convertedPackageTreeSHA256
        )
        XCTAssertEqual(
            DentalModelInfo.provenanceChecksum,
            "mlpackage-tree-sha256:\(DentalModelInfo.convertedPackageTreeSHA256)"
        )
    }

    func testModelMatchesInterfaceAndProvenanceContract() throws {
        // Compile the converted source package, then validate the metadata
        // Core ML actually exposes.
        let package = try Self.modelPackageFromEnvironment()
        let modelURL = try MLModel.compileModel(at: package)
        defer { try? FileManager.default.removeItem(at: modelURL) }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuOnly
        let model = try MLModel(contentsOf: modelURL, configuration: configuration)

        XCTAssertNoThrow(try DentalSegmentatorEngine.validateContract(model))
        // logits-v1: raw Float16 class logits for the whole tile, declared in
        // the creator metadata so a labels package can never be mistaken for it.
        let output = try XCTUnwrap(model.modelDescription.outputDescriptionsByName["logits"])
        XCTAssertEqual(output.multiArrayConstraint?.dataType, .float16)
        XCTAssertEqual(output.multiArrayConstraint?.shape.map(\.intValue), [1, 6, 128, 160, 112])
        XCTAssertNil(model.modelDescription.outputDescriptionsByName["labels"])
        let metadata = try XCTUnwrap(model.modelDescription.metadata[.creatorDefinedKey] as? [String: String])
        XCTAssertEqual(metadata[DentalModelInfo.creatorMetadataOutputContractKey], "logits-v1")
        XCTAssertEqual(DentalModelInfo.outputFeatureName, "logits")
        XCTAssertEqual(DentalModelInfo.version, "Dataset112-v100-coreml-logits-1")
    }

    func testIntegrityPinsMatchTheReviewedLogitsConversion() {
        // Hashes from the 2026-10-12 logits conversion report; the weights are
        // byte-identical to the earlier labels package.
        XCTAssertEqual(DentalModelInfo.convertedPackageTreeSHA256, "fded5104ad8909ef6f7939fd882da7722b5d20d2d4b015d2e1eeb8d41914dbaf")
        XCTAssertEqual(DentalModelInfo.convertedSpecificationSHA256, "e03bf5c6d1c87b725618d3e18112f68de7d30ff8395973d372ff2fd6f206e0d7")
        XCTAssertEqual(DentalModelInfo.convertedManifestSHA256, "6f3aebdf920f0ba0cbeb444b725fae849496da702cc001f12998883864dedfd1")
        XCTAssertEqual(DentalModelInfo.convertedWeightsSHA256, "9f6856a2fccf70b584ff2d384da11e91aa19c75f2cf918eddb0df1c9be020641")
        XCTAssertEqual(DentalModelInfo.provenanceChecksum, "mlpackage-tree-sha256:fded5104ad8909ef6f7939fd882da7722b5d20d2d4b015d2e1eeb8d41914dbaf")
        XCTAssertEqual(DentalModelInfo.requiredCreatorDefinedMetadata[DentalModelInfo.creatorMetadataOutputContractKey], "logits-v1")
    }

    func testReusableTileInputClearsPaddingBetweenPredictions() throws {
        let frame = AnatomicalFrame(orientation: .standardAxial)
        let geometry = DentalSegmentationGeometry(
            superiorCount: 2,
            anteriorCount: 2,
            rightCount: 200,
            superiorOrigin: 0,
            anteriorOrigin: 0,
            rightOrigin: 0,
            superiorSpacing: 0.5,
            anteriorSpacing: 0.5,
            rightSpacing: 0.5,
            volumeXDirection: frame.xDirection,
            volumeYDirection: frame.yDirection,
            volumeZDirection: frame.zDirection
        )
        let patch = DentalModelInfo.patchShape
        let input = try MLMultiArray(
            shape: ([1, 1] + DentalModelInfo.tensorShape).map { NSNumber(value: $0) },
            dataType: .float16
        )
        let first = (0..<geometry.voxelCount).map { Float16($0 % 101 + 1) }
        try DentalSegmentatorEngine.populateTileInput(
            input,
            normalized: first,
            geometry: geometry,
            superiorStart: 0,
            anteriorStart: 0,
            rightStart: 0
        )
        let pointer = input.dataPointer.bindMemory(to: Float16.self, capacity: input.count)
        func tensorIndex(superior: Int, anterior: Int, right: Int) -> Int {
            ((patch[1] - 1 - anterior) * patch[0] + superior) * patch[2]
                + patch[2] - 1 - right
        }
        // Asymmetric samples prove both axis permutation and anterior/right
        // reversal. Equal-sized axes or uniform input could hide mistakes.
        for s in 0..<2 {
            for a in 0..<2 {
                for r in [0, 12, 100] {
                    XCTAssertEqual(pointer[tensorIndex(superior: s, anterior: a, right: r)],
                                   first[geometry.linearIndex(superior: s, anterior: a, right: r)])
                }
            }
        }

        let second = [Float16](repeating: 7, count: geometry.voxelCount)
        try DentalSegmentatorEngine.populateTileInput(
            input,
            normalized: second,
            geometry: geometry,
            superiorStart: 0,
            anteriorStart: 0,
            rightStart: 159
        )
        XCTAssertEqual(pointer[tensorIndex(superior: 0, anterior: 0, right: 0)], 7)
        XCTAssertEqual(pointer[tensorIndex(superior: 0, anterior: 0, right: 40)], 7)
        XCTAssertEqual(pointer[tensorIndex(superior: 0, anterior: 0, right: 41)], 0)
        XCTAssertEqual(pointer[tensorIndex(superior: 0, anterior: 0, right: 100)], 0)
        XCTAssertEqual(pointer[tensorIndex(superior: 1, anterior: 0, right: 41)], 0)
        XCTAssertEqual(pointer[input.count - 1], 0)
    }

    func testCreatorMetadataValidationIsSemanticAndRejectsEveryMutatedPin() throws {
        var metadata = DentalModelInfo.requiredCreatorDefinedMetadata
        metadata[DentalModelInfo.creatorMetadataLabelsKey] = try labelMapJSON(
            DentalModelInfo.expectedLabelMap,
            prettyPrinted: true
        )
        XCTAssertNoThrow(
            try DentalSegmentatorEngine.validateCreatorDefinedMetadata(metadata)
        )

        for key in DentalModelInfo.requiredCreatorDefinedMetadata.keys {
            var mutated = metadata
            mutated[key] = "mutated"
            XCTAssertThrowsError(
                try DentalSegmentatorEngine.validateCreatorDefinedMetadata(mutated),
                "Expected a mutated \(key) pin to be rejected"
            )
        }

        var missing = metadata
        missing.removeValue(forKey: DentalModelInfo.creatorMetadataSourceCommitKey)
        XCTAssertThrowsError(
            try DentalSegmentatorEngine.validateCreatorDefinedMetadata(missing)
        )

        var changedLabels = DentalModelInfo.expectedLabelMap
        changedLabels["Mandibular canal"] = 4
        var wrongMap = metadata
        wrongMap[DentalModelInfo.creatorMetadataLabelsKey] = try labelMapJSON(changedLabels)
        XCTAssertThrowsError(
            try DentalSegmentatorEngine.validateCreatorDefinedMetadata(wrongMap)
        )

        var additionalLabels = DentalModelInfo.expectedLabelMap
        additionalLabels["unexpected"] = 78
        wrongMap[DentalModelInfo.creatorMetadataLabelsKey] = try labelMapJSON(additionalLabels)
        XCTAssertThrowsError(
            try DentalSegmentatorEngine.validateCreatorDefinedMetadata(wrongMap)
        )
    }

    func testCanonicalRASAndPatientLPSRoundTripInStandardOrientation() throws {
        let geometry = geometry(orientation: .standardAxial)
        let patient = geometry.patientPoint(superior: 3, anterior: 4, right: 5)

        // Canonical model coordinates increase right/anterior/superior. DICOM
        // patient space is LPS, so the first two signs are reversed.
        XCTAssertEqual(patient.x, 3.75, accuracy: 1e-9)
        XCTAssertEqual(patient.y, 5.0, accuracy: 1e-9)
        XCTAssertEqual(patient.z, 3.8, accuracy: 1e-9)

        let volume = geometry.volumePoint(superior: 3, anterior: 4, right: 5)
        XCTAssertEqual(volume.x, patient.x, accuracy: 1e-9)
        XCTAssertEqual(volume.y, patient.y, accuracy: 1e-9)
        XCTAssertEqual(volume.z, patient.z, accuracy: 1e-9)
    }

    func testCanonicalRASAndPatientLPSRoundTripInFlippedOrientation() throws {
        let flipped = DICOMOrientation(
            rowDirection: Vector3(x: -1, y: 0, z: 0),
            columnDirection: Vector3(x: 0, y: -1, z: 0)
        )
        let geometry = geometry(orientation: flipped)
        let patient = geometry.patientPoint(superior: 3, anterior: 4, right: 5)
        let volume = geometry.volumePoint(superior: 3, anterior: 4, right: 5)

        // Reversing both in-plane source axes changes the volume-frame signs,
        // while the canonical patient point and label index remain unchanged.
        XCTAssertEqual(patient.x, 3.75, accuracy: 1e-9)
        XCTAssertEqual(patient.y, 5.0, accuracy: 1e-9)
        XCTAssertEqual(patient.z, 3.8, accuracy: 1e-9)
        XCTAssertEqual(volume.x, -patient.x, accuracy: 1e-9)
        XCTAssertEqual(volume.y, -patient.y, accuracy: 1e-9)
        XCTAssertEqual(volume.z, patient.z, accuracy: 1e-9)
    }

    func testInvalidLabelVolumesAreRejected() {
        let geometry = geometry(orientation: .standardAxial)

        XCTAssertThrowsError(
            try DentalSegmentation(
                geometry: geometry,
                labels: [UInt8](repeating: 0, count: geometry.voxelCount - 1)
            )
        ) { error in
            Self.assertInvalidLabelVolume(error)
        }

        var labels = [UInt8](repeating: 0, count: geometry.voxelCount)
        labels[geometry.linearIndex(superior: 1, anterior: 1, right: 1)] = 80
        XCTAssertThrowsError(try DentalSegmentation(geometry: geometry, labels: labels)) { error in
            Self.assertInvalidLabelVolume(error)
        }
        XCTAssertNil(DentalAnatomyLabel(rawValue: 80))
    }

    func testCheckpointClassesMapToRetainedLabels() {
        let mapped = (0..<DentalModelInfo.classCount).map {
            DentalSegmentatorEngine.retainedLabel(forSourceLabel: $0)
        }
        XCTAssertEqual(mapped, [0, 2, 1, 78, 79, 3])
        XCTAssertEqual(DentalModelInfo.patchShape, [160, 128, 112])
        XCTAssertEqual(DentalModelInfo.expectedLabelMap["Upper Skull"], 1)
        XCTAssertEqual(DentalModelInfo.expectedLabelMap["Mandibular canal"], 5)
    }

    func testCanalLateralityUsesMandibleAndPreservesMissingSide() throws {
        let frame = AnatomicalFrame(orientation: .standardAxial)
        let geometry = DentalSegmentationGeometry(
            superiorCount: 2, anteriorCount: 2, rightCount: 20,
            superiorOrigin: 0, anteriorOrigin: 0, rightOrigin: 0,
            superiorSpacing: 1, anteriorSpacing: 1, rightSpacing: 1,
            volumeXDirection: frame.xDirection, volumeYDirection: frame.yDirection,
            volumeZDirection: frame.zDirection
        )
        var labels = [UInt8](repeating: 0, count: geometry.voxelCount)
        for x in 2...17 { labels[x] = 1 }
        labels[geometry.linearIndex(superior: 1, anterior: 0, right: 3)] = 3
        labels[geometry.linearIndex(superior: 1, anterior: 0, right: 5)] = 3
        let original = labels
        try DentalSegmentatorEngine.assignCanalLaterality(labels: &labels, geometry: geometry)
        XCTAssertEqual(labels, original, "A unilateral left canal must remain unilateral")
        let rightIndex = geometry.linearIndex(superior: 1, anterior: 0, right: 15)
        labels[rightIndex] = 3
        try DentalSegmentatorEngine.assignCanalLaterality(labels: &labels, geometry: geometry)
        XCTAssertEqual(labels[rightIndex], 4)
        XCTAssertEqual(labels.filter { $0 == 3 || $0 == 4 }.count, 3)
        XCTAssertEqual(labels.filter { $0 == 1 }.count, 16)
        XCTAssertThrowsError(try DentalSegmentatorEngine.assignCanalLaterality(
            labels: &labels, geometry: geometry, isCancelled: { true }
        )) { XCTAssertTrue($0 is CancellationError) }
    }

    func testNormalizationUsesTrainedCTConstantsAndSharedTrilinearSampler() throws {
        let volume = checkerboardVolume()
        let geometry = halfVoxelCheckerboardGeometry()
        let statistics = try DentalSegmentatorEngine.inputStatistics(
            volume: volume,
            geometry: geometry,
            isCancelled: { false }
        )

        // Every 0.5 mm model-grid point sits at the centre of a source-voxel
        // cube whose eight alternating corners average to exactly 1,000.
        XCTAssertEqual(statistics.validSampleCount, geometry.voxelCount)
        XCTAssertEqual(statistics.mean, DentalModelInfo.normalizationMean)
        XCTAssertEqual(statistics.standardDeviation, DentalModelInfo.normalizationStandardDeviation)

        let normalized = try DentalSegmentatorEngine.resampledInput(
            volume: volume,
            geometry: geometry,
            statistics: statistics,
            isCancelled: { false }
        )
        XCTAssertEqual(normalized.count, geometry.voxelCount)
        let expected = Float16((1_000 - statistics.mean) / statistics.standardDeviation)
        XCTAssertTrue(normalized.allSatisfy { $0 == expected })

        XCTAssertThrowsError(try DentalSegmentatorEngine.inputStatistics(
            volume: volume,
            geometry: geometry,
            isCancelled: { true }
        )) { error in
            XCTAssertTrue(error is CancellationError)
        }
        XCTAssertThrowsError(try DentalSegmentatorEngine.resampledInput(
            volume: volume,
            geometry: geometry,
            statistics: statistics,
            isCancelled: { true }
        )) { error in
            XCTAssertTrue(error is CancellationError)
        }
    }

    func testPrecomputedNormalizationCoordinatesMatchReferenceForObliqueAnisotropicGrid() throws {
        let volume = checkerboardVolume(valueSlope: -1.75, valueIntercept: 2_200)
        let yaw = 0.31
        let tilt = 0.19
        let x = Vector3(x: cos(yaw) * cos(tilt), y: sin(yaw) * cos(tilt), z: sin(tilt))
        let y = Vector3(x: -sin(yaw), y: cos(yaw), z: 0)
        let geometry = DentalSegmentationGeometry(
            superiorCount: 22, anteriorCount: 23, rightCount: 24,
            superiorOrigin: -0.1, anteriorOrigin: -6.0, rightOrigin: -6.1,
            superiorSpacing: 0.37, anteriorSpacing: 0.29, rightSpacing: 0.41,
            volumeXDirection: x, volumeYDirection: y, volumeZDirection: .cross(x, y)
        )
        try assertNormalizationMatchesReference(volume: volume, geometry: geometry)
    }

    func testCachedAxisNormalizationMatchesReferenceForFlippedAndAnisotropicGrids() throws {
        for slope in [-1.75, 0, 1.25] {
            let volume = checkerboardVolume(valueSlope: slope, valueIntercept: 2_200)
            for sign: Double in [-1, 1] {
                let geometry = DentalSegmentationGeometry(
                    superiorCount: 22, anteriorCount: 23, rightCount: 24,
                    superiorOrigin: sign < 0 ? -6.1 : -0.1,
                    anteriorOrigin: sign < 0 ? -0.1 : -6.0,
                    rightOrigin: sign < 0 ? -0.1 : -6.1,
                    superiorSpacing: 0.37, anteriorSpacing: 0.29, rightSpacing: 0.41,
                    volumeXDirection: Vector3(x: sign, y: 0, z: 0),
                    volumeYDirection: Vector3(x: 0, y: sign, z: 0),
                    volumeZDirection: Vector3(x: 0, y: 0, z: sign)
                )
                try assertNormalizationMatchesReference(volume: volume, geometry: geometry)
            }
        }
    }

    private func assertNormalizationMatchesReference(
        volume: DICOMVolume,
        geometry: DentalSegmentationGeometry,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        let statistics = try DentalSegmentatorEngine.inputStatistics(
            volume: volume, geometry: geometry, isCancelled: { false }
        )
        let actual = try DentalSegmentatorEngine.resampledInput(
            volume: volume, geometry: geometry, statistics: statistics, isCancelled: { false }
        )
        let air = Float16((DentalModelInfo.normalizationLower - statistics.mean) / statistics.standardDeviation)
        let sampler = VoxelSampler(volume: volume)
        var expected = [Float16](repeating: air, count: geometry.voxelCount)
        var sourceSamples = 0
        volume.withVoxels { voxels in
            for s in 0..<geometry.superiorCount {
                for a in 0..<geometry.anteriorCount {
                    for r in 0..<geometry.rightCount {
                        let point = geometry.volumePoint(superior: s, anterior: a, right: r)
                        guard let stored = sampler.storedValue(
                            voxels: voxels, millimeterX: point.x, millimeterY: point.y, millimeterZ: point.z
                        ) else { continue }
                        sourceSamples += 1
                        let modality = Double(stored) * volume.info.valueSlope + volume.info.valueIntercept
                        let clipped = min(max(modality, DentalModelInfo.normalizationLower), DentalModelInfo.normalizationUpper)
                        expected[geometry.linearIndex(superior: s, anterior: a, right: r)] =
                            Float16((clipped - statistics.mean) / statistics.standardDeviation)
                    }
                }
            }
        }
        XCTAssertGreaterThan(sourceSamples, 1_000, file: file, line: line)
        XCTAssertLessThan(sourceSamples, geometry.voxelCount,
                          "Exercise the unchanged out-of-volume air padding too", file: file, line: line)
        XCTAssertEqual(actual.map(\.bitPattern), expected.map(\.bitPattern),
                       "Preprocessing must preserve every Float16 bit, including source boundary decisions",
                       file: file, line: line)
    }

    func testConcurrentResamplingIsBitIdenticalToSerialForAxisAlignedAndObliqueGrids() throws {
        let volume = Self.textureVolume(columns: 40, rows: 36, slices: 30)
        let yaw = 0.27
        let tilt = -0.16
        let x = Vector3(x: cos(yaw) * cos(tilt), y: sin(yaw) * cos(tilt), z: sin(tilt))
        let y = Vector3(x: -sin(yaw), y: cos(yaw), z: 0)
        let geometries = [
            // Axis-aligned, flipped on every axis, partly outside the volume.
            DentalSegmentationGeometry(
                superiorCount: 37, anteriorCount: 41, rightCount: 43,
                superiorOrigin: -16.2, anteriorOrigin: -1.3, rightOrigin: -0.7,
                superiorSpacing: 0.43, anteriorSpacing: 0.31, rightSpacing: 0.37,
                volumeXDirection: Vector3(x: -1, y: 0, z: 0), volumeYDirection: Vector3(x: 0, y: -1, z: 0),
                volumeZDirection: Vector3(x: 0, y: 0, z: -1)
            ),
            DentalSegmentationGeometry(
                superiorCount: 33, anteriorCount: 35, rightCount: 39,
                superiorOrigin: -0.4, anteriorOrigin: -11.0, rightOrigin: -12.1,
                superiorSpacing: 0.41, anteriorSpacing: 0.33, rightSpacing: 0.36,
                volumeXDirection: x, volumeYDirection: y, volumeZDirection: .cross(x, y)
            )
        ]
        for geometry in geometries {
            let statistics = try DentalSegmentatorEngine.inputStatistics(
                volume: volume, geometry: geometry, isCancelled: { false }
            )
            let serial = try DentalSegmentatorEngine.resampledInput(
                volume: volume, geometry: geometry, statistics: statistics, concurrently: false, isCancelled: { false }
            )
            let air = Float16((DentalModelInfo.normalizationLower - statistics.mean) / statistics.standardDeviation)
            XCTAssertGreaterThan(Set(serial.map(\.bitPattern)).count, 100, "The fixture must not be uniform")
            XCTAssertTrue(serial.contains(air), "Exercise the out-of-volume air padding too")
            for _ in 0..<3 {
                let concurrent = try DentalSegmentatorEngine.resampledInput(
                    volume: volume, geometry: geometry, statistics: statistics, concurrently: true, isCancelled: { false }
                )
                XCTAssertEqual(concurrent.map(\.bitPattern), serial.map(\.bitPattern),
                               "Concurrent planes must reproduce every serial Float16 bit")
            }
        }
    }

    func testResamplingCancellationMidRunThrowsInBothModes() throws {
        let volume = Self.textureVolume(columns: 40, rows: 36, slices: 30)
        let geometry = DentalSegmentationGeometry(
            superiorCount: 37, anteriorCount: 41, rightCount: 43,
            superiorOrigin: -14.2, anteriorOrigin: -1.3, rightOrigin: -0.7,
            superiorSpacing: 0.38, anteriorSpacing: 0.31, rightSpacing: 0.37,
            volumeXDirection: Vector3(x: -1, y: 0, z: 0), volumeYDirection: Vector3(x: 0, y: -1, z: 0),
            volumeZDirection: Vector3(x: 0, y: 0, z: -1)
        )
        let statistics = try DentalSegmentatorEngine.inputStatistics(
            volume: volume, geometry: geometry, isCancelled: { false }
        )
        for concurrently in [false, true] {
            // Cancel after a few planes have started; every later poll sees it.
            let countdown = CancellationCountdown(remainingFalsePolls: 200)
            XCTAssertThrowsError(try DentalSegmentatorEngine.resampledInput(
                volume: volume, geometry: geometry, statistics: statistics, concurrently: concurrently,
                isCancelled: { countdown.isCancelled() }
            )) { error in
                XCTAssertTrue(error is CancellationError, "\(error)")
            }
            // An uncancelled run polls about 37 x 83 times; once one plane
            // sees cancellation the others stop without polling again.
            XCTAssertGreaterThan(countdown.pollCount, 200)
            XCTAssertLessThan(countdown.pollCount, 300, "Workers stop soon after cancellation")
        }
    }

    /// A deterministic, non-uniform 16-bit volume at anisotropic spacing.
    private static func textureVolume(columns: Int, rows: Int, slices: Int) -> DICOMVolume {
        var voxels = [UInt16](repeating: 0, count: columns * rows * slices)
        for index in voxels.indices {
            var hash = UInt64(index) &* 0x9E37_79B9_7F4A_7C15
            hash ^= hash >> 31
            voxels[index] = UInt16(truncatingIfNeeded: hash % 3_400)
        }
        return DICOMVolume(
            voxels: voxels,
            info: DICOMSeriesInfo(
                identity: StudyIdentity(), columns: columns, rows: rows, slices: slices,
                spacing: VoxelSpacing(row: 0.45, column: 0.4, slice: 0.5), orientation: .standardAxial,
                modality: "CT", sourceFileCount: slices, ignoredFileCount: 0,
                photometricInterpretation: "MONOCHROME2", bitsStored: 16, isSigned: false,
                rescaleSlope: 1, rescaleIntercept: 0, valueSlope: 1.1, valueIntercept: -300,
                defaultWindowCenter: 1_000, defaultWindowWidth: 2_000, valueMinimum: -300, valueMaximum: 3_440
            )
        )
    }

    func testFullReusableTileOverwritesEveryElementWithoutDependingOnPreviousContents() throws {
        let patch = DentalModelInfo.patchShape
        let frame = AnatomicalFrame(orientation: .standardAxial)
        let geometry = DentalSegmentationGeometry(
            superiorCount: patch[0], anteriorCount: patch[1], rightCount: patch[2],
            superiorOrigin: 0, anteriorOrigin: 0, rightOrigin: 0,
            superiorSpacing: 0.5, anteriorSpacing: 0.5, rightSpacing: 0.5,
            volumeXDirection: frame.xDirection, volumeYDirection: frame.yDirection,
            volumeZDirection: frame.zDirection
        )
        let input = try MLMultiArray(
            shape: ([1, 1] + DentalModelInfo.tensorShape).map { NSNumber(value: $0) }, dataType: .float16
        )
        let pointer = input.dataPointer.bindMemory(to: Float16.self, capacity: input.count)
        pointer.update(repeating: .nan, count: input.count)
        let source = (0..<geometry.voxelCount).map { Float16($0 % 1_023 + 1) }
        try DentalSegmentatorEngine.populateTileInput(
            input, normalized: source, geometry: geometry, superiorStart: 0, anteriorStart: 0, rightStart: 0
        )
        var incorrectCount = 0
        for s in 0..<patch[0] {
            for a in 0..<patch[1] {
                for r in 0..<patch[2] {
                    let target = ((patch[1] - 1 - a) * patch[0] + s) * patch[2] + patch[2] - 1 - r
                    if pointer[target] != source[geometry.linearIndex(superior: s, anterior: a, right: r)] {
                        incorrectCount += 1
                    }
                }
            }
        }
        XCTAssertEqual(incorrectCount, 0)
    }

    func testNormalizationRejectsNonFiniteDICOMMetadataAndValues() throws {
        let geometry = halfVoxelCheckerboardGeometry()
        XCTAssertThrowsError(try DentalSegmentatorEngine.inputStatistics(
            volume: checkerboardVolume(valueSlope: .infinity),
            geometry: geometry,
            isCancelled: { false }
        ))
        XCTAssertThrowsError(try DentalSegmentatorEngine.inputStatistics(
            volume: checkerboardVolume(valueSlope: .greatestFiniteMagnitude),
            geometry: geometry,
            isCancelled: { false }
        ))

        // Fixed normalization has no per-study variance recurrence. Very
        // large finite modality values are clipped to the trained range.
        let largeStatistics = try DentalSegmentatorEngine.inputStatistics(
            volume: checkerboardVolume(valueSlope: 1e200), geometry: geometry,
            isCancelled: { false }
        )
        XCTAssertEqual(largeStatistics.mean, DentalModelInfo.normalizationMean)

        let volume = checkerboardVolume()
        XCTAssertThrowsError(try DentalSegmentatorEngine.resampledInput(
            volume: volume,
            geometry: geometry,
            statistics: .init(mean: .infinity, standardDeviation: 1, validSampleCount: 1_331),
            isCancelled: { false }
        ))
        XCTAssertThrowsError(try DentalSegmentatorEngine.resampledInput(
            volume: volume,
            geometry: geometry,
            statistics: .init(
                mean: 0,
                standardDeviation: .leastNonzeroMagnitude,
                validSampleCount: 1_331
            ),
            isCancelled: { false }
        ))
    }

    func testGeometryRejectsExtremeFinitePhysicalExtentWithoutTrapping() {
        XCTAssertThrowsError(try DentalSegmentatorEngine.makeGeometry(
            volume: uniformBoneVolume(
                count: 64,
                spacing: VoxelSpacing(row: 1e100, column: 1e100, slice: 1)
            )
        )) { error in
            // A problem with the study, not with the model.
            guard let segmentationError = error as? DentalSegmentationError,
                  case .studyNotSupported(let detail) = segmentationError else {
                return XCTFail("Expected a study-not-supported error, got \(error)")
            }
            XCTAssertTrue(detail.contains("too large"))
            XCTAssertTrue(detail.contains("far more than the limit of 160 million model voxels"), detail)
        }
    }

    func testOversizedFieldOfViewReportsTheNeededVoxelsTheLimitAndARemedy() throws {
        // 256 x 256 x 160 voxels of 1 mm: 511 x 592 x 592 model voxels.
        let volume = DICOMVolume(
            voxels: [UInt16](repeating: 0, count: 256 * 256 * 160),
            info: DICOMSeriesInfo(
                identity: StudyIdentity(), columns: 256, rows: 256, slices: 160,
                spacing: VoxelSpacing(row: 1, column: 1, slice: 1), orientation: .standardAxial,
                modality: "CT", sourceFileCount: 160, ignoredFileCount: 0,
                photometricInterpretation: "MONOCHROME2", bitsStored: 16, isSigned: false,
                rescaleSlope: 1, rescaleIntercept: 0, valueSlope: 1, valueIntercept: 0,
                defaultWindowCenter: 1_000, defaultWindowWidth: 2_000, valueMinimum: 0, valueMaximum: 0
            )
        )
        XCTAssertThrowsError(try DentalSegmentatorEngine.makeGeometry(volume: volume)) { error in
            XCTAssertEqual(
                error.localizedDescription,
                "This scan's field of view is too large for the DentalSegmentator model: it needs 179.1 million "
                    + "model voxels (the limit is 160 million) on the model's 0.31 x 0.43 x 0.43 mm grid. "
                    + "Export a smaller field of view from the scanner software."
            )
            guard case DentalSurfaceKitError.studyNotSupported = DentalSurfaceKitError.segmentation(error) else {
                return XCTFail("Expected the public study-not-supported error, got \(error)")
            }
        }
    }

    func testInvalidGeometryIsRejectedWithoutTrapping() {
        let frame = AnatomicalFrame(orientation: .standardAxial)
        let invalid = DentalSegmentationGeometry(
            superiorCount: 2,
            anteriorCount: 2,
            rightCount: 2,
            superiorOrigin: 0,
            anteriorOrigin: 0,
            rightOrigin: 0,
            superiorSpacing: 0,
            anteriorSpacing: 1,
            rightSpacing: 1,
            volumeXDirection: frame.xDirection,
            volumeYDirection: frame.yDirection,
            volumeZDirection: frame.zDirection
        )

        XCTAssertFalse(invalid.isValid)
        XCTAssertThrowsError(
            try DentalSegmentation(geometry: invalid, labels: [UInt8](repeating: 0, count: 8))
        ) { error in
            Self.assertInvalidLabelVolume(error)
        }
    }

    private func geometry(orientation: DICOMOrientation) -> DentalSegmentationGeometry {
        let frame = AnatomicalFrame(orientation: orientation)
        return DentalSegmentationGeometry(
            superiorCount: 7,
            anteriorCount: 9,
            rightCount: 11,
            superiorOrigin: 2,
            anteriorOrigin: -8,
            rightOrigin: -10,
            superiorSpacing: 0.6,
            anteriorSpacing: 0.75,
            rightSpacing: 1.25,
            volumeXDirection: frame.xDirection,
            volumeYDirection: frame.yDirection,
            volumeZDirection: frame.zDirection
        )
    }

    private func checkerboardVolume(
        valueSlope: Double = 1,
        valueIntercept: Double = 0
    ) -> DICOMVolume {
        let count = 12
        var voxels = [UInt16](repeating: 0, count: count * count * count)
        for z in 0..<count {
            for y in 0..<count {
                for x in 0..<count {
                    voxels[(z * count + y) * count + x] = (x + y + z).isMultiple(of: 2)
                        ? 0
                        : 2_000
                }
            }
        }
        return DICOMVolume(
            voxels: voxels,
            info: DICOMSeriesInfo(
                identity: StudyIdentity(),
                columns: count,
                rows: count,
                slices: count,
                spacing: VoxelSpacing(row: 0.5, column: 0.5, slice: 0.5),
                orientation: .standardAxial,
                modality: "CT",
                sourceFileCount: count,
                ignoredFileCount: 0,
                photometricInterpretation: "MONOCHROME2",
                bitsStored: 16,
                isSigned: false,
                rescaleSlope: 1,
                rescaleIntercept: 0,
                valueSlope: valueSlope,
                valueIntercept: valueIntercept,
                defaultWindowCenter: 1_000,
                defaultWindowWidth: 2_000,
                valueMinimum: 0,
                valueMaximum: 2_000
            )
        )
    }

    private func uniformBoneVolume(
        count: Int,
        spacing: VoxelSpacing
    ) -> DICOMVolume {
        DICOMVolume(
            voxels: [UInt16](repeating: 2_000, count: count * count * count),
            info: DICOMSeriesInfo(
                identity: StudyIdentity(),
                columns: count,
                rows: count,
                slices: count,
                spacing: spacing,
                orientation: .standardAxial,
                modality: "CT",
                sourceFileCount: count,
                ignoredFileCount: 0,
                photometricInterpretation: "MONOCHROME2",
                bitsStored: 16,
                isSigned: false,
                rescaleSlope: 1,
                rescaleIntercept: 0,
                valueSlope: 1,
                valueIntercept: 0,
                defaultWindowCenter: 1_000,
                defaultWindowWidth: 2_000,
                valueMinimum: 0,
                valueMaximum: 2_000
            )
        )
    }

    private func halfVoxelCheckerboardGeometry() -> DentalSegmentationGeometry {
        let frame = AnatomicalFrame(orientation: .standardAxial)
        return DentalSegmentationGeometry(
            superiorCount: 11,
            anteriorCount: 11,
            rightCount: 11,
            superiorOrigin: 0.25,
            anteriorOrigin: -5.25,
            rightOrigin: -5.25,
            superiorSpacing: 0.5,
            anteriorSpacing: 0.5,
            rightSpacing: 0.5,
            volumeXDirection: frame.xDirection,
            volumeYDirection: frame.yDirection,
            volumeZDirection: frame.zDirection
        )
    }

    private static func assertInvalidLabelVolume(
        _ error: Error,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        guard let segmentationError = error as? DentalSegmentationError,
              case .invalidLabelVolume = segmentationError else {
            return XCTFail("Expected an invalid-label-volume error, got \(error)", file: file, line: line)
        }
    }

    private func sha256(of url: URL) throws -> String {
        try sha256Digest(of: url).map { String(format: "%02x", $0) }.joined()
    }

    private func sha256Digest(of url: URL) throws -> SHA256.Digest {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var digest = SHA256()
        while let data = try handle.read(upToCount: 1_048_576), !data.isEmpty {
            digest.update(data: data)
        }
        return digest.finalize()
    }

    private func labelMapJSON(
        _ labels: [String: Int],
        prettyPrinted: Bool = false
    ) throws -> String {
        var options: JSONSerialization.WritingOptions = [.sortedKeys]
        if prettyPrinted { options.insert(.prettyPrinted) }
        let data = try JSONSerialization.data(withJSONObject: labels, options: options)
        return try XCTUnwrap(String(data: data, encoding: .utf8))
    }
}
