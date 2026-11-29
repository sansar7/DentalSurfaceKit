// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import CoreML
import Foundation
#if os(iOS) && !targetEnvironment(simulator)
import os
#endif

#if os(iOS)
private enum MobileDentalInferenceError: LocalizedError {
    case insufficientMemory
    case simulatorUnsupported

    var errorDescription: String? {
        switch self {
        case .insufficientMemory:
            String(localized: "There is not enough available memory to segment this study on this device. Close other apps and retry, or segment the study on a Mac.")
        case .simulatorUnsupported:
            String(localized: "Learned segmentation requires a physical iPhone or iPad; the iOS Simulator cannot run this 3D model.")
        }
    }
}
#endif

/// Core ML's feature objects are not declared `Sendable`, but this holder is
/// created, mutated, and consumed only inside one actor-isolated synchronous
/// inference loop. No reference escapes and there is no suspension between a
/// refill and prediction, so unchecked conformance documents that ownership
/// boundary without allocating another 3D input for every tile.
private final class ReusableDentalModelInput: @unchecked Sendable {
    let array: MLMultiArray
    let provider: MLDictionaryFeatureProvider

    init() throws {
        let patch = DentalModelInfo.tensorShape
        array = try MLMultiArray(
            shape: [1, 1, patch[0], patch[1], patch[2]].map { NSNumber(value: $0) },
            dataType: .float16
        )
        provider = try MLDictionaryFeatureProvider(dictionary: [
            DentalModelInfo.inputFeatureName: MLFeatureValue(multiArray: array)
        ])
    }
}

/// One contiguous Float16 logits array reused for every prediction. With all
/// compute units Core ML otherwise returns each tile in a fresh allocation
/// with a padded row stride. Same ownership argument as the input holder.
private final class ReusableDentalModelOutput: @unchecked Sendable {
    let backing: MLMultiArray
    let options: MLPredictionOptions

    init() throws {
        backing = try MLMultiArray(
            shape: ([1, DentalModelInfo.classCount] + DentalModelInfo.tensorShape).map { NSNumber(value: $0) },
            dataType: .float16
        )
        options = MLPredictionOptions()
        options.outputBackings = [DentalModelInfo.outputFeatureName: backing]
    }
}

/// Progress text reported while a study is segmented.
typealias DentalSegmentationProgressHandler = @Sendable (String) -> Void

/// Jaw, teeth and canal inference on this computer using DentalSegmentator v100.
///
/// Copied from Dental CBCT Studio, where the type keeps the historical name
/// `TotalSegmentatorCanalTraceEngine`; the checkpoint, preprocessing and
/// provenance are DentalSegmentator throughout. The app's canal-centreline
/// tracing entry point is left out: this package only needs the labels.
///
/// The actor owns the non-Sendable Core ML objects and permits one large 3D
/// prediction at a time. It keeps the loaded model and the most recent
/// study's result (one byte per model voxel plus its compact soft margins),
/// so segmenting the same study again returns that result without a second
/// prediction; `releaseMemory()` drops both.
///
/// The model package returns raw class logits (contract `logits-v1`).
/// Overlapping tiles are blended with nnU-Net's Gaussian weighting by
/// `DentalLogitsBlender`. Each tile is predicted once, without test-time
/// mirroring.
actor DentalSegmentatorEngine {
    /// Produces one tile's logits and hands them, with their class and
    /// tensor-axis strides, to its `add` argument while they are valid.
    typealias TilePrediction = @Sendable (
        _ tile: DentalLogitsBlender.Plan.Tile,
        _ add: (_ logits: UnsafePointer<Float16>, _ strides: [Int]) -> Void
    ) throws -> Void

    private let modelURL: URL?
    /// Replaces the Core ML model when set; see `init(tilePrediction:)`.
    private let tilePrediction: TilePrediction?
    private var model: MLModel?
    /// Weak identity prevents a deallocated storage object's address from
    /// being reused by a later study and accidentally matching stale labels,
    /// without retaining a several-hundred-megabyte CBCT solely for the cache.
    private weak var cachedStorage: VoxelStorage?
    private var cachedSegmentation: DentalSegmentation?

    func prepareModel() async throws {
        try Task.checkCancellation()
        try Self.checkInferencePlatform()
        _ = try loadedModel()
    }

    private nonisolated static func checkInferencePlatform() throws {
        #if os(iOS) && targetEnvironment(simulator)
        // The simulator's Espresso CPU 3D-convolution backend faults inside
        // this model. Reject before Core ML loading/prediction; physical iOS
        // devices and the native Mac inference path remain unchanged.
        throw MobileDentalInferenceError.simulatorUnsupported
        #endif
    }

    /// Drops the cached result and the loaded model, with its Core ML weights
    /// and runtime allocations. The next segmentation loads the model again.
    func releaseMemory() async {
        cachedStorage = nil
        cachedSegmentation = nil
        model = nil
    }

    /// `modelURL` is a compiled model (`.mlmodelc`); see
    /// `DentalSegmenter` for compiling the converter's `.mlpackage`.
    init(modelURL: URL) {
        self.modelURL = modelURL
        tilePrediction = nil
    }

    /// An engine whose tiles come from `tilePrediction` instead of a Core ML
    /// model, so the caching, cancellation and memory release around
    /// inference can be tested without the model. Everything else runs as
    /// with a model.
    init(tilePrediction: @escaping TilePrediction) {
        modelURL = nil
        self.tilePrediction = tilePrediction
    }

    // MARK: - Inference

    /// Returns the complete multiclass result: jaws, teeth and canals from one
    /// prediction. A repeat call for the same study (the same voxel storage)
    /// returns the cached result.
    func segmentation(
        volume: DICOMVolume,
        progress: DentalSegmentationProgressHandler?,
        isCancelled: @escaping @Sendable () -> Bool
    ) async throws -> DentalSegmentation {
        try Self.checkCancellation(isCancelled)
        try Self.checkInferencePlatform()
        if cachedStorage === volume.storage, let cachedSegmentation {
            progress?(String(localized: "Reusing this study's earlier segmentation"))
            return cachedSegmentation
        }

        // Release a previous study's result before allocating the next
        // normalized input. Otherwise two full label volumes can overlap at
        // the memory peak. The voxel storage is the whole cache key: the model
        // sees the complete acquired field with fixed training normalization,
        // so no threshold or other setting changes its result.
        cachedStorage = nil
        cachedSegmentation = nil

        progress?(String(localized: "Preparing the complete CBCT field"))
        let geometry = try Self.makeGeometry(volume: volume)
        guard let plan = DentalLogitsBlender.Plan(
            lengths: [geometry.superiorCount, geometry.anteriorCount, geometry.rightCount],
            patch: DentalModelInfo.patchShape
        ) else {
            // Not reached in practice: `makeGeometry` already caps the field
            // far below the size at which the tile plan's ring overflows.
            throw DentalSegmentationError.studyNotSupported(
                "This scan's field of view (\(geometry.superiorCount) x \(geometry.anteriorCount) x \(geometry.rightCount) model voxels) "
                    + "cannot be divided into the model's tiles. Export a smaller field of view from the scanner software."
            )
        }
        try Self.checkCancellation(isCancelled)

        progress?(String(localized: "Normalizing this CBCT for the learned model"))
        let statistics = try Self.inputStatistics(
            volume: volume,
            geometry: geometry,
            isCancelled: isCancelled
        )
        // Load first, so the headroom sampled below already excludes the
        // resident weights, also after `releaseMemory()` released the model.
        let model = tilePrediction == nil ? try loadedModel() : nil
        #if os(iOS) && !targetEnvironment(simulator)
        // iOS can terminate an over-limit allocation before Swift can report
        // an error. Keep the full trained resolution, and defer a request whose
        // known buffers already exceed the device's current process headroom.
        let patchVoxelCount = DentalModelInfo.patchShape.reduce(1, *)
        let axisSampleCount = geometry.superiorCount + geometry.anteriorCount + geometry.rightCount
        guard SurfaceResourceBudget.mobileSegmentationFits(
            availableBytes: UInt64(os_proc_available_memory()),
            voxelCount: geometry.voxelCount,
            patchVoxelCount: patchVoxelCount,
            axisSampleCount: axisSampleCount,
            blendRingVoxelCount: plan.ringVoxelCount
        ) else { throw MobileDentalInferenceError.insufficientMemory }
        #endif

        var margins = DentalSoftMarginsBuilder(voxelCount: geometry.voxelCount)
        var labels = [UInt8](repeating: 0, count: geometry.voxelCount)
        // Every inference buffer lives only inside this scope: the full field
        // resampled to normalized Float16, the reusable model input and output,
        // and (inside `blendTiles`) the Gaussian ring, a few hundred megabytes
        // together for a fine 0.2 mm field.
        // Leaving it frees them before topology cleanup and the margin sort,
        // so none of them overlaps the component queues below.
        do {
            let normalized = try Self.resampledInput(
                volume: volume,
                geometry: geometry,
                statistics: statistics,
                isCancelled: isCancelled
            )
            try Self.checkCancellation(isCancelled)

            let classes = DentalModelInfo.classCount
            let labelMap = (0..<classes).map { Self.retainedLabel(forSourceLabel: $0) }
            let tileCount = plan.tileCount
            let predictTile: (
                _ tile: DentalLogitsBlender.Plan.Tile,
                _ add: (_ logits: UnsafePointer<Float16>, _ strides: [Int]) -> Void
            ) throws -> Void
            if let model {
                let reusableInput = try ReusableDentalModelInput()
                let reusableOutput = try ReusableDentalModelOutput()
                predictTile = { tile, add in
                    try Self.populateTileInput(
                        reusableInput.array,
                        normalized: normalized,
                        geometry: geometry,
                        superiorStart: tile.start[0],
                        anteriorStart: tile.start[1],
                        rightStart: tile.start[2],
                        isCancelled: isCancelled
                    )
                    // Core ML and its feature providers use Objective-C temporaries. A
                    // tile-scoped pool prevents dozens of multi-megabyte inputs/outputs
                    // from living until the surrounding async task drains its pool.
                    try autoreleasepool {
                        // MLModel's synchronous prediction cannot be interrupted mid-call.
                        let prediction = try model.prediction(from: reusableInput.provider, options: reusableOutput.options)
                        try Self.checkCancellation(isCancelled)
                        try Self.withLogits(prediction) { logits, strides in add(logits, strides) }
                    }
                }
            } else if let tilePrediction {
                predictTile = { tile, add in try tilePrediction(tile, add) }
            } else {
                throw DentalSegmentationError.internalCheck("no model and no tile prediction")
            }
            var completed = 0

            try Self.blendTiles(
                plan: plan,
                labels: &labels,
                margins: &margins,
                isCancelled: isCancelled,
                makeBlender: { DentalLogitsBlender(plan: $0, labelMap: labelMap) }
            ) { tile, add in
                completed += 1
                progress?(String(localized: "Running the model on tile \(completed) of \(tileCount)"))
                try predictTile(tile, add)
            }
        }
        try Self.assignCanalLaterality(labels: &labels, geometry: geometry, isCancelled: isCancelled)
        // Cleanup only clears voxels to background. Remember which voxels were
        // foreground so their (now stale) logit margins can be invalidated.
        let foregroundBeforeCleanup = Self.foregroundBits(labels)
        progress?(String(localized: "Cleaning disconnected dental label artifacts"))
        let cleanup = try DentalSegmentationPostprocessor.cleanJawAndCanalLabels(
            labels: &labels,
            geometry: geometry,
            isCancelled: isCancelled
        )
        if cleanup.removedVoxelCount > 0 {
            progress?(Self.removedFragmentsMessage(cleanup))
            Self.invalidateClearedVoxels(labels: labels, foregroundBefore: foregroundBeforeCleanup, margins: &margins)
        }
        if let message = Self.skippedCleanupMessage(cleanup) {
            // Only a notice: the skipped step left its labels as predicted.
            // The result also records which structures were affected.
            progress?(message)
        }
        try Self.checkCancellation(isCancelled)
        let result = try DentalSegmentation(
            geometry: geometry,
            labels: labels,
            softMargins: margins.build(),
            labelsWithoutRemoteIslandCleanup: cleanup.labelsWithoutRemoteIslandCleanup,
            isCancelled: isCancelled
        )
        try Self.checkCancellation(isCancelled)
        cachedStorage = volume.storage
        cachedSegmentation = result
        return result
    }

    /// The progress line for the voxels the cleanup removed, such as
    /// "Removed 1 voxel in 1 small or remote fragment".
    static func removedFragmentsMessage(_ cleanup: DentalSegmentationCleanupReport) -> String {
        let voxels = cleanup.removedVoxelCount == 1 ? "voxel" : "voxels"
        let fragments = cleanup.removedComponentCount == 1 ? "fragment" : "fragments"
        return "Removed \(cleanup.removedVoxelCount) \(voxels) in \(cleanup.removedComponentCount) small or remote \(fragments)"
    }

    /// The progress line naming the structures whose remote-island cleanup
    /// was skipped, or nil when none was.
    static func skippedCleanupMessage(_ cleanup: DentalSegmentationCleanupReport) -> String? {
        guard cleanup.didReachWorkspaceLimit else { return nil }
        let names = DentalStructure.structures(forLabels: cleanup.labelsWithoutRemoteIslandCleanup).map(\.name)
        guard !names.isEmpty else {
            return "A label was too large or too fragmented for the remote-island cleanup; that cleanup step was skipped."
        }
        return "The remote-island cleanup was skipped for: \(names.joined(separator: ", ")). "
            + "They are too large or too fragmented for its working limit, so remote fragments there are left "
            + "as the model predicted them; check those surfaces for stray pieces."
    }

    private func loadedModel() throws -> MLModel {
        if let model { return model }
        guard let modelURL else {
            throw DentalSegmentationError.internalCheck("this engine has no model file")
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .all
        let loaded = try MLModel(contentsOf: modelURL, configuration: configuration)
        try Self.validateContract(loaded)
        model = loaded
        return loaded
    }

    /// Calls `body` with the Float16 logits of one prediction and their class
    /// and tensor-axis strides. Strides are read rather than assumed: Core ML
    /// may ignore the output backing and return a padded layout. Every element
    /// a reader can touch is checked against the storage size first.
    private static func withLogits<Result>(
        _ prediction: MLFeatureProvider,
        _ body: (UnsafePointer<Float16>, [Int]) throws -> Result
    ) throws -> Result {
        guard let output = prediction.featureValue(
            for: DentalModelInfo.outputFeatureName
        )?.multiArrayValue else {
            throw DentalSegmentationError.modelContract(Self.logitsOutputDetail)
        }
        let shape = output.shape.map(\.intValue)
        let strides = output.strides.map(\.intValue)
        guard output.dataType == .float16,
              shape == [1, DentalModelInfo.classCount] + DentalModelInfo.tensorShape,
              strides.count == 5,
              strides.allSatisfy({ $0 > 0 }) else {
            throw DentalSegmentationError.modelContract(Self.logitsOutputDetail)
        }
        var lastElement = 0
        for axis in 1..<5 {
            let span = (shape[axis] - 1).multipliedReportingOverflow(by: strides[axis])
            let sum = lastElement.addingReportingOverflow(span.partialValue)
            guard !span.overflow, !sum.overflow else {
                throw DentalSegmentationError.modelContract(Self.logitsOutputDetail)
            }
            lastElement = sum.partialValue
        }
        return try output.withUnsafeBytes { raw in
            let values = raw.bindMemory(to: Float16.self)
            guard lastElement < values.count, let base = values.baseAddress else {
                throw DentalSegmentationError.modelContract(Self.logitsOutputDetail)
            }
            return try body(base, Array(strides[1...]))
        }
    }

    /// Runs the sliding window: `predict` produces one tile's logits and
    /// hands them to its `add` argument while they are valid; the tile is
    /// then blended and every coordinate no later tile reaches is finalized
    /// into `labels` and `margins`. The blender and its Gaussian ring exist
    /// only during this call, so they are freed before it returns.
    static func blendTiles(
        plan: DentalLogitsBlender.Plan,
        labels: inout [UInt8],
        margins: inout DentalSoftMarginsBuilder,
        isCancelled: @escaping @Sendable () -> Bool,
        makeBlender: (DentalLogitsBlender.Plan) -> DentalLogitsBlender,
        predict: (_ tile: DentalLogitsBlender.Plan.Tile,
                  _ add: (_ logits: UnsafePointer<Float16>, _ strides: [Int]) -> Void) throws -> Void
    ) throws {
        guard labels.count == plan.lengths.reduce(1, *) else { throw DentalSegmentationError.invalidLabelVolume }
        let blender = makeBlender(plan)
        for tile in plan.tiles {
            try Self.checkCancellation(isCancelled)
            try predict(tile) { logits, strides in
                blender.add(logits: logits, strides: strides, tileStart: tile.start)
            }
            if let boundary = tile.finalizesBelow {
                try labels.withUnsafeMutableBufferPointer { output in
                    try blender.finalize(below: boundary, labels: output, margins: &margins, isCancelled: isCancelled)
                }
            }
        }
        try Self.checkCancellation(isCancelled)
        guard blender.finalizedBelow == plan.lengths[plan.streamAxis] else {
            throw DentalSegmentationError.invalidLabelVolume
        }
    }

    /// One bit per model voxel: whether the label is foreground.
    static func foregroundBits(_ labels: [UInt8]) -> [UInt64] {
        var bits = [UInt64](repeating: 0, count: (labels.count + 63) / 64)
        for index in labels.indices where labels[index] != DentalAnatomyLabel.background.rawValue {
            bits[index >> 6] |= 1 << UInt64(index & 63)
        }
        return bits
    }

    static func invalidateClearedVoxels(
        labels: [UInt8],
        foregroundBefore bits: [UInt64],
        margins: inout DentalSoftMarginsBuilder
    ) {
        for index in labels.indices where labels[index] == DentalAnatomyLabel.background.rawValue
            && bits[index >> 6] & (1 << UInt64(index & 63)) != 0 {
            margins.invalidate(index: index)
        }
    }

    /// Refill one reusable model input. Only edge tiles need their padding
    /// cleared: a full tile overwrites every element, avoiding a redundant
    /// multi-megabyte memory pass for each interior prediction.
    static func populateTileInput(
        _ input: MLMultiArray,
        normalized: [Float16],
        geometry: DentalSegmentationGeometry,
        superiorStart: Int,
        anteriorStart: Int,
        rightStart: Int,
        isCancelled: @escaping @Sendable () -> Bool = { false }
    ) throws {
        let patch = DentalModelInfo.patchShape
        let expectedCount = patch[0] * patch[1] * patch[2]
        guard input.dataType == .float16,
              input.count == expectedCount,
              Self.hasContiguousStorage(input),
              normalized.count == geometry.voxelCount,
              superiorStart >= 0, superiorStart < geometry.superiorCount,
              anteriorStart >= 0, anteriorStart < geometry.anteriorCount,
              rightStart >= 0, rightStart < geometry.rightCount else {
            throw DentalSegmentationError.internalCheck("invalid reusable model input")
        }

        try Self.checkCancellation(isCancelled)
        let pointer = input.dataPointer.bindMemory(to: Float16.self, capacity: input.count)
        let superiorCount = min(patch[0], geometry.superiorCount - superiorStart)
        let anteriorCount = min(patch[1], geometry.anteriorCount - anteriorStart)
        let rightCount = min(patch[2], geometry.rightCount - rightStart)
        if superiorCount < patch[0] || anteriorCount < patch[1] || rightCount < patch[2] {
            pointer.update(repeating: 0, count: input.count)
        }
        try normalized.withUnsafeBufferPointer { sourceBuffer in
            // Traverse the model's contiguous rows when writing the transpose.
            for anterior in (0..<anteriorCount).reversed() {
                try Self.checkCancellation(isCancelled)
                for superior in 0..<superiorCount {
                    let source = geometry.linearIndex(
                        superior: superiorStart + superior,
                        anterior: anteriorStart + anterior,
                        right: rightStart
                    )
                    // The destination (model) tensor's axes are posterior, superior,
                    // left. Reverse anterior/right and transpose superior/anterior
                    // while copying; keeping this outside Core ML avoids costly
                    // device partitions.
                    let destination = ((patch[1] - 1 - anterior) * patch[0] + superior) * patch[2]
                    for right in 0..<rightCount {
                        pointer[destination + patch[2] - 1 - right] = sourceBuffer[source + right]
                    }
                }
            }
        }
    }

    private static func hasContiguousStorage(_ array: MLMultiArray) -> Bool {
        var expectedStride = 1
        for index in array.shape.indices.reversed() {
            let count = array.shape[index].intValue
            if count > 1, array.strides[index].intValue != expectedStride { return false }
            let product = expectedStride.multipliedReportingOverflow(by: max(count, 1))
            if product.overflow { return false }
            expectedStride = product.partialValue
        }
        return true
    }

    /// Maps a checkpoint source class to its retained `DentalAnatomyLabel` ID;
    /// the two numberings differ. The aggregate tooth classes become the upper
    /// and lower teeth, which are exported as surfaces like the jaws and canals.
    static func retainedLabel(forSourceLabel source: Int) -> UInt8 {
        switch source {
        case 1: DentalAnatomyLabel.upperJawbone.rawValue
        case 2: DentalAnatomyLabel.lowerJawbone.rawValue
        case 3: DentalAnatomyLabel.aggregateUpperTeeth.rawValue
        case 4: DentalAnatomyLabel.aggregateLowerTeeth.rawValue
        case 5: DentalAnatomyLabel.leftInferiorAlveolarCanal.rawValue
        default: DentalAnatomyLabel.background.rawValue
        }
    }

    /// The checkpoint predicts a combined bilateral canal. Laterality is not
    /// predicted: this code partitions the canal at the mandible's transverse
    /// centre. A single unilateral canal must never be split around its own
    /// centre to fabricate a missing contralateral result. Robust mandible
    /// bounds ignore tiny remote islands; the canal union and every jaw voxel
    /// remain unchanged.
    static func assignCanalLaterality(
        labels: inout [UInt8],
        geometry: DentalSegmentationGeometry,
        isCancelled: @escaping @Sendable () -> Bool = { false }
    ) throws {
        guard geometry.isValid, labels.count == geometry.voxelCount else {
            throw DentalSegmentationError.invalidLabelVolume
        }
        let left = DentalAnatomyLabel.leftInferiorAlveolarCanal.rawValue
        let right = DentalAnatomyLabel.rightInferiorAlveolarCanal.rawValue
        let mandible = DentalAnatomyLabel.lowerJawbone.rawValue
        var histogram = [Int](repeating: 0, count: geometry.rightCount)
        var mandibleCount = 0
        for index in labels.indices {
            if index.isMultiple(of: 65_536) { try checkCancellation(isCancelled) }
            guard labels[index] == mandible else { continue }
            histogram[index % geometry.rightCount] += 1
            mandibleCount += 1
        }
        // Without a mandible there is no defensible anatomical side reference,
        // so the combined canal stays intact under the left label.
        guard mandibleCount > 0 else { return }
        let tail = max(mandibleCount / 100, 1)
        var cumulative = 0
        var minimum = 0
        for x in histogram.indices {
            cumulative += histogram[x]
            if cumulative >= tail { minimum = x; break }
        }
        cumulative = 0
        var maximum = geometry.rightCount - 1
        for x in histogram.indices.reversed() {
            cumulative += histogram[x]
            if cumulative >= tail { maximum = x; break }
        }
        guard maximum > minimum else { return }
        let midpoint = minimum + (maximum - minimum) / 2
        for index in labels.indices {
            if index.isMultiple(of: 65_536) { try checkCancellation(isCancelled) }
            if labels[index] == left, index % geometry.rightCount > midpoint {
                labels[index] = right
            }
        }
    }

    // MARK: - Preprocessing

    /// The normalization applied to the model input. `inputStatistics` always
    /// returns the fixed training-set mean and standard deviation from
    /// `DentalModelInfo`, with `validSampleCount` set to the model voxel
    /// count; nothing in it is measured from the study.
    struct InputStatistics: Equatable, Sendable {
        let mean: Double
        let standardDeviation: Double
        let validSampleCount: Int
    }

    /// Use the complete acquired field. DentalSegmentator was trained for full
    /// dentomaxillofacial scans; a teeth-derived crop can remove the rami or
    /// condyles and cannot safely delimit both jaws.
    static func makeGeometry(
        volume: DICOMVolume
    ) throws -> DentalSegmentationGeometry {
        let frame = AnatomicalFrame(info: volume.info)
        let volumeMaximum = volume.millimeters(
            x: Double(max(volume.columns - 1, 0)),
            y: Double(max(volume.rows - 1, 0)),
            z: Double(max(volume.slices - 1, 0))
        )
        let volumeCorners = Self.corners(minimum: .zero, maximum: volumeMaximum).map {
            frame.patientOffset(x: $0.x, y: $0.y, z: $0.z)
        }

        func bounds(
            _ points: [Vector3],
            coordinate: (Vector3) -> Double
        ) -> (lower: Double, upper: Double)? {
            var lower = Double.greatestFiniteMagnitude
            var upper = -Double.greatestFiniteMagnitude
            for point in points {
                let value = coordinate(point)
                guard value.isFinite else { return nil }
                lower = min(lower, value)
                upper = max(upper, value)
            }
            guard lower <= upper else { return nil }
            return (lower, upper)
        }

        guard let superior = bounds(volumeCorners, coordinate: { $0.z }),
              let anterior = bounds(volumeCorners, coordinate: { -$0.y }),
              let rightward = bounds(volumeCorners, coordinate: { -$0.x }),
              superior.upper - superior.lower > 0,
              anterior.upper - anterior.lower > 0,
              rightward.upper - rightward.lower > 0 else {
            throw DentalSegmentationError.regionUnavailable
        }
        let spacing = DentalModelInfo.spacing
        let maximumVoxelCount = DentalSegmentationError.maximumModelVoxelCount
        // The voxel count the field would need, for the error message only.
        let requiredVoxelCount = [
            (superior.upper - superior.lower) / spacing[0],
            (anterior.upper - anterior.lower) / spacing[1],
            (rightward.upper - rightward.lower) / spacing[2]
        ].reduce(1.0) { $0 * (ceil($1) + 1) }
        func checkedCount(lower: Double, upper: Double, spacing: Double) -> Int? {
            let width = upper - lower
            guard width.isFinite, width >= 0 else { return nil }
            let steps = ceil(width / spacing)
            // Bounding each dimension by the final voxel budget also keeps the
            // Double-to-Int conversion defined for hostile but finite spacing.
            guard steps.isFinite,
                  steps >= 0,
                  steps < Double(maximumVoxelCount) else { return nil }
            return Int(steps) + 1
        }
        guard let superiorCount = checkedCount(lower: superior.lower, upper: superior.upper, spacing: spacing[0]),
              let anteriorCount = checkedCount(lower: anterior.lower, upper: anterior.upper, spacing: spacing[1]),
              let rightCount = checkedCount(lower: rightward.lower, upper: rightward.upper, spacing: spacing[2]) else {
            throw DentalSegmentationError.fieldOfViewTooLarge(requiredVoxelCount: requiredVoxelCount)
        }
        let firstProduct = superiorCount.multipliedReportingOverflow(by: anteriorCount)
        let voxelProduct = firstProduct.partialValue.multipliedReportingOverflow(by: rightCount)
        guard !firstProduct.overflow,
              !voxelProduct.overflow,
              voxelProduct.partialValue <= maximumVoxelCount else {
            throw DentalSegmentationError.fieldOfViewTooLarge(requiredVoxelCount: requiredVoxelCount)
        }
        let geometry = DentalSegmentationGeometry(
            superiorCount: superiorCount,
            anteriorCount: anteriorCount,
            rightCount: rightCount,
            superiorOrigin: superior.lower,
            anteriorOrigin: anterior.lower,
            rightOrigin: rightward.lower,
            superiorSpacing: spacing[0],
            anteriorSpacing: spacing[1],
            rightSpacing: spacing[2],
            volumeXDirection: frame.xDirection,
            volumeYDirection: frame.yDirection,
            volumeZDirection: frame.zDirection
        )
        // Counts, origins and spacings are valid by construction here, so an
        // invalid geometry means the scan's orientation axes are not orthonormal.
        guard geometry.isValid, geometry.voxelCount == voxelProduct.partialValue else {
            throw DentalSegmentationError.regionUnavailable
        }
        return geometry
    }

    /// Checks that the geometry is valid and that the study's modality mapping
    /// (`valueSlope`, `valueIntercept`) stays finite for every 16-bit stored
    /// value, then returns the fixed training normalization.
    static func inputStatistics(
        volume: DICOMVolume,
        geometry: DentalSegmentationGeometry,
        isCancelled: @escaping @Sendable () -> Bool
    ) throws -> InputStatistics {
        try checkCancellation(isCancelled)
        guard geometry.isValid,
              volume.info.valueSlope.isFinite,
              volume.info.valueIntercept.isFinite,
              (Double(UInt16.max) * volume.info.valueSlope + volume.info.valueIntercept).isFinite else {
            throw DentalSegmentationError.nonFiniteRescale
        }
        // Training-set CT normalization is fixed. Per-study Z scoring changes
        // the tissue intensities seen by this checkpoint and destroys its
        // learned jaw separation, particularly in wide-FOV acquisitions.
        return InputStatistics(
            mean: DentalModelInfo.normalizationMean,
            standardDeviation: DentalModelInfo.normalizationStandardDeviation,
            validSampleCount: geometry.voxelCount
        )
    }

    /// Samples the study onto the model grid. Superior planes run
    /// concurrently unless `concurrently` is false; each plane writes only its
    /// own rows with the same arithmetic, so both give identical bits.
    static func resampledInput(
        volume: DICOMVolume,
        geometry: DentalSegmentationGeometry,
        statistics: InputStatistics,
        concurrently: Bool = true,
        isCancelled: @escaping @Sendable () -> Bool
    ) throws -> [Float16] {
        try checkCancellation(isCancelled)
        let sampler = VoxelSampler(volume: volume)
        let modalitySlope = volume.info.valueSlope
        let modalityIntercept = volume.info.valueIntercept
        guard geometry.isValid,
              modalitySlope.isFinite,
              modalityIntercept.isFinite,
              statistics.mean.isFinite,
              statistics.standardDeviation.isFinite,
              statistics.standardDeviation > 0 else {
            throw modalitySlope.isFinite && modalityIntercept.isFinite
                ? DentalSegmentationError.internalCheck("invalid normalization inputs")
                : DentalSegmentationError.nonFiniteRescale
        }
        let airValue = (DentalModelInfo.normalizationLower - statistics.mean) / statistics.standardDeviation
        guard airValue.isFinite, abs(airValue) <= Double(Float16.greatestFiniteMagnitude) else {
            throw DentalSegmentationError.internalCheck("non-finite normalized air value")
        }
        let air = Float16(airValue)
        var output = [Float16](repeating: air, count: geometry.voxelCount)

        // The patient-to-volume transform is separable. Precompute each
        // coordinate's contribution once per axis rather than evaluating nine
        // multiplications and three grid coordinates for every model voxel.
        // Keep the same x + y + z evaluation order as Vector3.dot so source
        // boundary decisions and Float16 model inputs remain identical.
        let rightContributions = (0..<geometry.rightCount).map { right in
            let x = -(geometry.rightOrigin + Double(right) * geometry.rightSpacing)
            return Vector3(x: x * geometry.volumeXDirection.x,
                           y: x * geometry.volumeYDirection.x,
                           z: x * geometry.volumeZDirection.x)
        }
        let anteriorContributions = (0..<geometry.anteriorCount).map { anterior in
            let y = -(geometry.anteriorOrigin + Double(anterior) * geometry.anteriorSpacing)
            return Vector3(x: y * geometry.volumeXDirection.y,
                           y: y * geometry.volumeYDirection.y,
                           z: y * geometry.volumeZDirection.y)
        }
        let superiorContributions = (0..<geometry.superiorCount).map { superior in
            let z = geometry.superiorOrigin + Double(superior) * geometry.superiorSpacing
            return Vector3(x: z * geometry.volumeXDirection.z,
                           y: z * geometry.volumeYDirection.z,
                           z: z * geometry.volumeZDirection.z)
        }

        // Most reconstructions have diagonal patient axes. In that case each
        // interpolation coordinate depends on just one model axis, so perform
        // its bounds check, integer conversion and Float fraction once per
        // coordinate instead of once per voxel. Oblique grids retain the
        // general transform below. Strict zero checks avoid approximating a
        // near-axis-aligned scan, and finite checks preserve its air padding
        // behavior even for overflowing, otherwise finite geometry inputs.
        let isAxisAligned = geometry.volumeXDirection.y == 0 && geometry.volumeXDirection.z == 0
            && geometry.volumeYDirection.x == 0 && geometry.volumeYDirection.z == 0
            && geometry.volumeZDirection.x == 0 && geometry.volumeZDirection.y == 0
        if isAxisAligned,
           rightContributions.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }),
           anteriorContributions.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }),
           superiorContributions.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) {
            let rightSamples = rightContributions.map {
                VoxelSampler.AxisSample(
                    coordinate: sourceCoordinate(
                        (($0.x + anteriorContributions[0].x) + superiorContributions[0].x)
                            * sampler.inverseSpacingColumn,
                        count: sampler.columns
                    ),
                    count: sampler.columns
                )
            }
            let anteriorSamples = anteriorContributions.map {
                VoxelSampler.AxisSample(
                    coordinate: sourceCoordinate(
                        ((rightContributions[0].y + $0.y) + superiorContributions[0].y)
                            * sampler.inverseSpacingRow,
                        count: sampler.rows
                    ),
                    count: sampler.rows
                )
            }
            let superiorSamples = superiorContributions.map {
                VoxelSampler.AxisSample(
                    coordinate: sourceCoordinate(
                        ((rightContributions[0].z + anteriorContributions[0].z) + $0.z)
                            * sampler.inverseSpacingSlice,
                        count: sampler.slices
                    ),
                    count: sampler.slices
                )
            }
            try volume.withVoxels { voxels in
                try output.withUnsafeMutableBufferPointer { buffer in
                    let source = ResampleSource(voxels)
                    let destination = ResampleDestination(buffer.baseAddress!)
                    try forEachPlane(count: superiorSamples.count, concurrently: concurrently,
                                     isCancelled: isCancelled) { superior, check in
                        guard let z = superiorSamples[superior] else { return }
                        for anterior in anteriorSamples.indices {
                            try check()
                            guard let y = anteriorSamples[anterior] else { continue }
                            let base = geometry.linearIndex(superior: superior, anterior: anterior, right: 0)
                            for right in rightSamples.indices {
                                if right.isMultiple(of: 4_096) { try check() }
                                guard let x = rightSamples[right] else { continue }
                                let stored = sampler.storedValue(voxels: source.pointer, x: x, y: y, z: z)
                                destination.pointer[base + right] = try normalizedInputValue(
                                    stored, slope: modalitySlope, intercept: modalityIntercept,
                                    statistics: statistics
                                )
                            }
                        }
                    }
                }
            }
            try checkCancellation(isCancelled)
            return output
        }

        try volume.withVoxels { voxels in
            try output.withUnsafeMutableBufferPointer { buffer in
                let source = ResampleSource(voxels)
                let destination = ResampleDestination(buffer.baseAddress!)
                try forEachPlane(count: geometry.superiorCount, concurrently: concurrently,
                                 isCancelled: isCancelled) { superior, check in
                    let z = superiorContributions[superior]
                    var visitedCount = 0
                    for anterior in 0..<geometry.anteriorCount {
                        let y = anteriorContributions[anterior]
                        let base = geometry.linearIndex(superior: superior, anterior: anterior, right: 0)
                        for right in 0..<geometry.rightCount {
                            if visitedCount.isMultiple(of: 4_096) { try check() }
                            visitedCount += 1
                            let x = rightContributions[right]
                            guard let stored = sampler.storedValue(
                                voxels: source.pointer,
                                x: sourceCoordinate(((x.x + y.x) + z.x) * sampler.inverseSpacingColumn,
                                                    count: sampler.columns),
                                y: sourceCoordinate(((x.y + y.y) + z.y) * sampler.inverseSpacingRow,
                                                    count: sampler.rows),
                                z: sourceCoordinate(((x.z + y.z) + z.z) * sampler.inverseSpacingSlice,
                                                    count: sampler.slices)
                            ) else { continue }
                            destination.pointer[base + right] = try normalizedInputValue(
                                stored, slope: modalitySlope, intercept: modalityIntercept,
                                statistics: statistics
                            )
                        }
                    }
                }
            }
        }
        try checkCancellation(isCancelled)
        return output
    }

    /// Source-grid coordinates this close outside the first or last voxel
    /// plane are rounding, not distance: a billionth of a voxel.
    static let sourceEdgeTolerance = 1e-9

    /// A source-grid coordinate with rounding at the volume's faces removed.
    /// The model grid starts on a face of the source field, and where a model
    /// axis runs against a source axis its first sample is the source's last
    /// voxel plane, at (count - 1) * spacing * (1 / spacing). That product is
    /// not always count - 1: 400 voxels of 0.4 mm give 399.00000000000006,
    /// which the sampler's bounds reject, so the whole plane read as air.
    @inline(__always)
    static func sourceCoordinate(_ coordinate: Double, count: Int) -> Double {
        let last = Double(count - 1)
        if coordinate > last, coordinate - last <= sourceEdgeTolerance { return last }
        if coordinate < 0, coordinate >= -sourceEdgeTolerance { return 0 }
        return coordinate
    }

    /// Calls `body` for every plane in `0..<count`, on all cores when
    /// `concurrently`, otherwise in order on the calling thread. `body` must
    /// write only its own plane's output and poll its `check` argument.
    ///
    /// `Task.isCancelled` is false on Dispatch worker threads, but
    /// `concurrentPerform` also runs planes on the calling thread, where the
    /// task's cancellation is visible. `check` therefore also stops every
    /// worker once any plane has failed or seen cancellation, and the first
    /// error is rethrown after all planes have returned.
    private static func forEachPlane(
        count: Int,
        concurrently: Bool,
        isCancelled: @escaping @Sendable () -> Bool,
        _ body: @Sendable (_ plane: Int, _ check: () throws -> Void) throws -> Void
    ) throws {
        let failure = ResampleFailure()
        let check: @Sendable () throws -> Void = {
            if failure.hasFailed || Task.isCancelled || isCancelled() { throw CancellationError() }
        }
        if concurrently, count > 1 {
            DispatchQueue.concurrentPerform(iterations: count) { plane in
                do {
                    try check()
                    try body(plane, check)
                } catch {
                    failure.record(error)
                }
            }
        } else {
            for plane in 0..<count {
                do {
                    try check()
                    try body(plane, check)
                } catch {
                    failure.record(error)
                    break
                }
            }
        }
        if let error = failure.error { throw error }
    }

    @inline(__always)
    private static func normalizedInputValue(
        _ stored: Float,
        slope: Double,
        intercept: Double,
        statistics: InputStatistics
    ) throws -> Float16 {
        let modality = Double(stored) * slope + intercept
        guard modality.isFinite else {
            throw DentalSegmentationError.nonFiniteSampledValue
        }
        let clipped = min(max(modality, DentalModelInfo.normalizationLower), DentalModelInfo.normalizationUpper)
        let normalized = (clipped - statistics.mean) / statistics.standardDeviation
        guard normalized.isFinite,
              abs(normalized) <= Double(Float16.greatestFiniteMagnitude) else {
            throw DentalSegmentationError.nonFiniteSampledValue
        }
        return Float16(normalized)
    }

    // MARK: - Contract and tiling

    /// The detail for a model whose output is not the expected logits.
    static var logitsOutputDetail: String {
        "it has no Float16 \"\(DentalModelInfo.outputFeatureName)\" output of shape "
            + shapeText([1, DentalModelInfo.classCount] + DentalModelInfo.tensorShape)
            + "; a package converted with --output-kind labels has a labels output instead"
    }

    private static func shapeText(_ shape: [Int]) -> String {
        shape.map(String.init).joined(separator: " x ")
    }

    static func validateContract(_ model: MLModel) throws {
        guard let input = model.modelDescription.inputDescriptionsByName[
            DentalModelInfo.inputFeatureName
        ], input.type == .multiArray,
              let inputShape = input.multiArrayConstraint?.shape.map(\.intValue),
              input.multiArrayConstraint?.dataType == .float16,
              inputShape == [1, 1] + DentalModelInfo.tensorShape else {
            throw DentalSegmentationError.modelContract(
                "its input is not a Float16 \"\(DentalModelInfo.inputFeatureName)\" volume of shape "
                    + Self.shapeText([1, 1] + DentalModelInfo.tensorShape)
            )
        }
        // logits-v1: raw Float16 class logits for the whole tile. A labels
        // package (Int32 argmax) cannot be blended and is rejected.
        guard let output = model.modelDescription.outputDescriptionsByName[
            DentalModelInfo.outputFeatureName
        ], output.type == .multiArray,
              let outputShape = output.multiArrayConstraint?.shape.map(\.intValue),
              output.multiArrayConstraint?.dataType == .float16,
              outputShape == [1, DentalModelInfo.classCount] + DentalModelInfo.tensorShape else {
            throw DentalSegmentationError.modelContract(Self.logitsOutputDetail)
        }

        guard let rawMetadata = model.modelDescription.metadata[.creatorDefinedKey]
                as? NSDictionary else {
            throw DentalSegmentationError.modelContract("it has no creator-defined provenance metadata")
        }
        var creatorDefined: [String: String] = [:]
        for (key, value) in rawMetadata {
            guard let key = key as? String, let value = value as? String else {
                throw DentalSegmentationError.modelContract("its creator-defined metadata holds a value that is not text")
            }
            creatorDefined[key] = value
        }
        try validateCreatorDefinedMetadata(creatorDefined)
    }

    static func validateCreatorDefinedMetadata(
        _ metadata: [String: String]
    ) throws {
        for (key, expectedValue) in DentalModelInfo.requiredCreatorDefinedMetadata {
            guard metadata[key] == expectedValue else {
                throw DentalSegmentationError.modelContract(
                    "its provenance metadata \(key) does not match the pinned DentalSegmentator checkpoint and conversion"
                )
            }
        }
        guard let rawLabels = metadata[DentalModelInfo.creatorMetadataLabelsKey],
              let data = rawLabels.data(using: .utf8),
              let labels = try? JSONDecoder().decode([String: Int].self, from: data),
              labels == DentalModelInfo.expectedLabelMap else {
            throw DentalSegmentationError.modelContract("its label map is not the six DentalSegmentator classes")
        }
    }

    static func tileStarts(length: Int, patch: Int) -> [Int] {
        guard length > patch else { return [0] }
        let step = max(patch / 2, 1)
        var starts = Array(stride(from: 0, through: length - patch, by: step))
        if starts.last != length - patch { starts.append(length - patch) }
        return starts
    }

    private static func corners(minimum: Vector3, maximum: Vector3) -> [Vector3] {
        [minimum.x, maximum.x].flatMap { x in
            [minimum.y, maximum.y].flatMap { y in
                [minimum.z, maximum.z].map { z in Vector3(x: x, y: y, z: z) }
            }
        }
    }

    private static func checkCancellation(
        _ isCancelled: @escaping @Sendable () -> Bool
    ) throws {
        if Task.isCancelled || isCancelled() { throw CancellationError() }
    }
}

/// Read-only source voxels shared by the resampling workers.
private struct ResampleSource: @unchecked Sendable {
    let pointer: UnsafePointer<UInt16>

    init(_ pointer: UnsafePointer<UInt16>) {
        self.pointer = pointer
    }
}

/// The model input; each resampling worker writes only its own planes.
private struct ResampleDestination: @unchecked Sendable {
    let pointer: UnsafeMutablePointer<Float16>

    init(_ pointer: UnsafeMutablePointer<Float16>) {
        self.pointer = pointer
    }
}

/// The first error any resampling worker reports.
private final class ResampleFailure: @unchecked Sendable {
    private let lock = NSLock()
    private var firstError: Error?

    var hasFailed: Bool {
        lock.lock()
        defer { lock.unlock() }
        return firstError != nil
    }

    var error: Error? {
        lock.lock()
        defer { lock.unlock() }
        return firstError
    }

    func record(_ error: Error) {
        lock.lock()
        if firstError == nil { firstError = error }
        lock.unlock()
    }
}
