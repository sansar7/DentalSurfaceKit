// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import XCTest
@testable import DentalSurfaceKit

/// The engine's result cache, memory release and cancellation, run through
/// `DentalSegmentatorEngine(tilePrediction:)` so no Core ML model is needed.
/// The stand-in prediction gives the upper-skull class the highest logit in
/// every voxel, so a result is one upper-jaw label over the whole field.
final class DentalSegmentationEngineTests: XCTestCase {
    func testSameStudyReturnsTheCachedResultWithoutPredictingAgain() async throws {
        let predictor = StubTilePredictor()
        let engine = DentalSegmentatorEngine(tilePrediction: predictor.predict)
        let volume = Self.volume(slices: 20)
        let first = try await engine.segmentation(volume: volume, progress: nil, isCancelled: { false })
        let tilesForOneStudy = predictor.callCount
        XCTAssertGreaterThan(tilesForOneStudy, 0)
        XCTAssertGreaterThan(first.voxelCount(for: .upperJawbone), 0)

        let messages = ProgressRecorder()
        let second = try await engine.segmentation(volume: volume, progress: messages.record, isCancelled: { false })
        XCTAssertEqual(predictor.callCount, tilesForOneStudy, "The same study must not be predicted again")
        XCTAssertEqual(second.labels, first.labels)
        XCTAssertEqual(messages.lines, ["Reusing this study's earlier segmentation"])
    }

    func testADifferentStudyIsPredictedAgainEvenWithIdenticalVoxels() async throws {
        let predictor = StubTilePredictor()
        let engine = DentalSegmentatorEngine(tilePrediction: predictor.predict)
        let first = Self.volume(slices: 20)
        _ = try await engine.segmentation(volume: first, progress: nil, isCancelled: { false })
        let tilesForOneStudy = predictor.callCount

        // The cache key is the voxel storage, not the voxel values.
        let second = Self.volume(slices: 20)
        _ = try await engine.segmentation(volume: second, progress: nil, isCancelled: { false })
        XCTAssertEqual(predictor.callCount, 2 * tilesForOneStudy)

        // Only the latest study is kept.
        _ = try await engine.segmentation(volume: first, progress: nil, isCancelled: { false })
        XCTAssertEqual(predictor.callCount, 3 * tilesForOneStudy)
    }

    func testTheCacheDoesNotKeepAStudyAlive() async throws {
        let predictor = StubTilePredictor()
        let engine = DentalSegmentatorEngine(tilePrediction: predictor.predict)
        weak var releasedStorage: VoxelStorage?
        do {
            let volume = Self.volume(slices: 20)
            releasedStorage = volume.storage
            _ = try await engine.segmentation(volume: volume, progress: nil, isCancelled: { false })
        }
        XCTAssertNil(releasedStorage, "The engine must hold its cache key weakly")
        let tilesForOneStudy = predictor.callCount

        // A later study never matches the freed one's cached result.
        _ = try await engine.segmentation(volume: Self.volume(slices: 20), progress: nil, isCancelled: { false })
        XCTAssertEqual(predictor.callCount, 2 * tilesForOneStudy)
    }

    func testReleaseMemoryDropsTheCachedResult() async throws {
        let predictor = StubTilePredictor()
        let engine = DentalSegmentatorEngine(tilePrediction: predictor.predict)
        let volume = Self.volume(slices: 20)
        let first = try await engine.segmentation(volume: volume, progress: nil, isCancelled: { false })
        let tilesForOneStudy = predictor.callCount

        await engine.releaseMemory()
        let again = try await engine.segmentation(volume: volume, progress: nil, isCancelled: { false })
        XCTAssertEqual(predictor.callCount, 2 * tilesForOneStudy, "After releaseMemory the study is predicted again")
        XCTAssertEqual(again.labels, first.labels)
    }

    func testCancellationDuringPredictionStopsAndCachesNothing() async throws {
        // 60 one-millimetre slices need two tiles along the superior axis.
        let volume = Self.volume(slices: 60)
        let flag = CancellationFlag()
        let predictor = StubTilePredictor(onCall: { call in if call == 1 { flag.cancel() } })
        let engine = DentalSegmentatorEngine(tilePrediction: predictor.predict)
        do {
            _ = try await engine.segmentation(volume: volume, progress: nil, isCancelled: { flag.isCancelled })
            XCTFail("A cancelled segmentation must throw")
        } catch {
            XCTAssertTrue(error is CancellationError, "\(error)")
        }
        XCTAssertEqual(predictor.callCount, 1, "No tile after the cancelled one is predicted")

        // Nothing partial was cached: the same study is predicted in full.
        flag.reset()
        let result = try await engine.segmentation(volume: volume, progress: nil, isCancelled: { flag.isCancelled })
        XCTAssertGreaterThanOrEqual(predictor.callCount, 3)
        XCTAssertEqual(result.voxelCount(for: .upperJawbone), result.geometry.voxelCount)
    }

    func testTaskCancellationDuringPredictionStopsTheSegmentation() async throws {
        let volume = Self.volume(slices: 60)
        let predictor = StubTilePredictor(onCall: { _ in withUnsafeCurrentTask { $0?.cancel() } })
        let engine = DentalSegmentatorEngine(tilePrediction: predictor.predict)
        let task = Task {
            try await engine.segmentation(volume: volume, progress: nil, isCancelled: { false })
        }
        do {
            _ = try await task.value
            XCTFail("A cancelled segmentation must throw")
        } catch {
            XCTAssertTrue(error is CancellationError, "\(error)")
        }
        XCTAssertEqual(predictor.callCount, 1)
    }

    func testPublicErrorsKeepCancellationAndSortModelAndStudyProblems() {
        XCTAssertTrue(DentalSurfaceKitError.segmentation(CancellationError()) is CancellationError)
        guard case DentalSurfaceKitError.outputExists("a") =
                DentalSurfaceKitError.segmentation(DentalSurfaceKitError.outputExists("a")) else {
            return XCTFail("A public error must pass through unchanged")
        }

        let model = DentalSurfaceKitError.segmentation(
            DentalSegmentationError.modelContract(DentalSegmentatorEngine.logitsOutputDetail)
        )
        guard case DentalSurfaceKitError.modelNotSupported(let modelText) = model else {
            return XCTFail("Expected modelNotSupported, got \(model)")
        }
        XCTAssertEqual(
            modelText,
            "This model file is not the DentalSegmentator model DentalSurfaceKit expects (it has no Float16 "
                + "\"logits\" output of shape 1 x 6 x 128 x 160 x 112; a package converted with --output-kind labels "
                + "has a labels output instead). Make it with Tools/ModelConversion/convert_dentalsegmentator.py, "
                + "keeping the default --output-kind logits."
        )
        XCTAssertEqual(model.localizedDescription, modelText)

        for studyError: Error in [
            DentalSegmentationError.nonFiniteRescale,
            DentalSegmentationError.nonFiniteSampledValue,
            DentalSegmentationError.regionUnavailable,
            DentalSegmentationSourceError.invalidSourceVolume
        ] {
            guard case DentalSurfaceKitError.studyNotSupported(let text) = DentalSurfaceKitError.segmentation(studyError) else {
                return XCTFail("Expected studyNotSupported for \(studyError)")
            }
            XCTAssertEqual(text, studyError.localizedDescription)
        }
        for otherError: Error in [
            DentalSegmentationError.invalidLabelVolume,
            DentalSegmentationError.internalCheck("x"),
            NSError(domain: "com.apple.CoreML", code: 0, userInfo: [NSLocalizedDescriptionKey: "Core ML failed."])
        ] {
            guard case DentalSurfaceKitError.segmentationFailed = DentalSurfaceKitError.segmentation(otherError) else {
                return XCTFail("Expected segmentationFailed for \(otherError)")
            }
        }
    }

    func testNonFiniteRescaleIsAStudyProblemWithItsOwnWording() throws {
        let volume = Self.volume(slices: 20, valueSlope: .infinity)
        let geometry = try DentalSegmentatorEngine.makeGeometry(volume: volume)
        XCTAssertThrowsError(try DentalSegmentatorEngine.inputStatistics(
            volume: volume, geometry: geometry, isCancelled: { false }
        )) { error in
            guard case DentalSegmentationError.studyNotSupported(let text) = error else {
                return XCTFail("Expected studyNotSupported, got \(error)")
            }
            XCTAssertTrue(text.hasPrefix("This scan's rescale slope or intercept"), text)
        }
    }

    func testRemovedFragmentMessageUsesSingularForOne() {
        func report(voxels: Int, fragments: Int) -> DentalSegmentationCleanupReport {
            DentalSegmentationCleanupReport(
                removedVoxelCount: voxels, removedComponentCount: fragments,
                removedVoxelsByLabel: [:], didReachWorkspaceLimit: false
            )
        }
        XCTAssertEqual(DentalSegmentatorEngine.removedFragmentsMessage(report(voxels: 1, fragments: 1)),
                       "Removed 1 voxel in 1 small or remote fragment")
        XCTAssertEqual(DentalSegmentatorEngine.removedFragmentsMessage(report(voxels: 27, fragments: 2)),
                       "Removed 27 voxels in 2 small or remote fragments")
    }

    func testSkippedCleanupMessageNamesTheStructures() {
        XCTAssertNil(DentalSegmentatorEngine.skippedCleanupMessage(.empty))
        let skipped = DentalSegmentationCleanupReport(
            removedVoxelCount: 0, removedComponentCount: 0, removedVoxelsByLabel: [:],
            didReachWorkspaceLimit: true,
            labelsWithoutRemoteIslandCleanup: [
                DentalAnatomyLabel.upperJawbone.rawValue,
                DentalAnatomyLabel.rightInferiorAlveolarCanal.rawValue
            ]
        )
        XCTAssertEqual(
            DentalSegmentatorEngine.skippedCleanupMessage(skipped),
            "The remote-island cleanup was skipped for: upper jaw and skull, mandibular canals. "
                + "They are too large or too fragmented for its working limit, so remote fragments there are left "
                + "as the model predicted them; check those surfaces for stray pieces."
        )
        XCTAssertEqual(
            DentalStructure.structures(forLabels: skipped.labelsWithoutRemoteIslandCleanup),
            [.upperJaw, .canals]
        )
    }

    func testPublicResultListsStructuresWhoseRemoteIslandCleanupWasSkipped() async throws {
        let engine = DentalSegmentatorEngine(tilePrediction: StubTilePredictor().predict)
        let volume = Self.volume(slices: 20)
        let segmentation = try await engine.segmentation(volume: volume, progress: nil, isCancelled: { false })
        let study = CBCTStudy(volume: volume)
        XCTAssertEqual(try DentalSegmentationResult(study: study, segmentation: segmentation)
            .structuresWithoutRemoteIslandCleanup, [])

        let skipped = try DentalSegmentation(
            geometry: segmentation.geometry,
            labels: segmentation.labels,
            softMargins: segmentation.softMargins,
            labelsWithoutRemoteIslandCleanup: [DentalAnatomyLabel.upperJawbone.rawValue]
        )
        XCTAssertEqual(try DentalSegmentationResult(study: study, segmentation: skipped)
            .structuresWithoutRemoteIslandCleanup, [.upperJaw])
    }

    // MARK: - Helpers

    /// A 20 x 20 field of 1 mm voxels with `slices` slices.
    static func volume(slices: Int, valueSlope: Double = 1) -> DICOMVolume {
        let side = 20
        return DICOMVolume(
            voxels: [UInt16](repeating: 1_000, count: side * side * slices),
            info: DICOMSeriesInfo(
                identity: StudyIdentity(), columns: side, rows: side, slices: slices,
                spacing: VoxelSpacing(row: 1, column: 1, slice: 1), orientation: .standardAxial,
                modality: "CT", sourceFileCount: slices, ignoredFileCount: 0,
                photometricInterpretation: "MONOCHROME2", bitsStored: 16, isSigned: false,
                rescaleSlope: 1, rescaleIntercept: 0, valueSlope: valueSlope, valueIntercept: 0,
                defaultWindowCenter: 1_000, defaultWindowWidth: 2_000, valueMinimum: 1_000, valueMaximum: 1_000
            )
        )
    }
}

/// Stands in for the Core ML model: every tile gets the same logits, with
/// the checkpoint's upper-skull class (1) highest, laid out like the model's
/// output tensor.
private final class StubTilePredictor: @unchecked Sendable {
    private let lock = NSLock()
    private var calls = 0
    private let onCall: @Sendable (Int) -> Void
    private let logits: [Float16]
    private let strides: [Int]

    init(onCall: @escaping @Sendable (Int) -> Void = { _ in }) {
        self.onCall = onCall
        let tensor = DentalModelInfo.tensorShape
        let classStride = tensor.reduce(1, *)
        strides = [classStride, tensor[1] * tensor[2], tensor[2], 1]
        var values = [Float16](repeating: 0, count: DentalModelInfo.classCount * classStride)
        for index in classStride..<(2 * classStride) { values[index] = 4 }
        logits = values
    }

    var callCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return calls
    }

    var predict: DentalSegmentatorEngine.TilePrediction {
        { [self] _, add in
            lock.lock()
            calls += 1
            let call = calls
            lock.unlock()
            onCall(call)
            logits.withUnsafeBufferPointer { add($0.baseAddress!, strides) }
        }
    }
}

private final class CancellationFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false

    var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }

    func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }

    func reset() {
        lock.lock()
        cancelled = false
        lock.unlock()
    }
}

private final class ProgressRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var recorded: [String] = []

    var lines: [String] {
        lock.lock()
        defer { lock.unlock() }
        return recorded
    }

    var record: @Sendable (String) -> Void {
        { [self] line in
            lock.lock()
            recorded.append(line)
            lock.unlock()
        }
    }
}
