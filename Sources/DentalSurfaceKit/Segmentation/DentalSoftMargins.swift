// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Sub-voxel boundary evidence kept from the blended DentalSegmentator logits.
///
/// For every model-grid voxel whose winning class leads the runner-up by less
/// than `saturationLogit`, this stores the checkpoint source classes of the
/// winner and runner-up plus that logit margin quantized to one byte:
/// `min(l_winner - l_runnerUp, 8) * 255 / 8` (step 0.031 logit). Linear
/// interpolation of the two competing logits between face-adjacent voxels
/// then places the class boundary inside the voxel pair, which is what nnU-Net's
/// resample-then-argmax export does, instead of on the hard voxel face.
///
/// Storage is sparse by default: one sorted 8-byte record per unsaturated voxel
/// (usually a small share of the model grid, at most about 1 byte per model
/// voxel). If a scan is so uncertain that more than one voxel
/// in eight is unsaturated, the builder switches to a dense 2-byte-per-voxel
/// table instead, so the stored margins never exceed 2 bytes per voxel. While
/// it switches, the grown sparse array and the new table briefly coexist.
/// Saturated voxels carry no record: their winner is the voxel's base label.
struct DentalSoftMargins: Sendable {
    /// Logit margins at or above this value are treated as certain.
    static let saturationLogit: Float = 8
    /// Sparse records switch to dense storage above voxelCount / this value.
    static let sparseVoxelFraction = 8

    enum Storage: String, Sendable {
        case sparse, dense
    }

    enum Sample: Equatable, Sendable {
        /// The base label's class leads every other class by at least
        /// `saturationLogit`.
        case saturated
        /// Checkpoint source classes (0 background ... 5 canal) and the
        /// quantized winner-minus-runner-up logit margin.
        case margin(winner: UInt8, runnerUp: UInt8, code: UInt8)
        /// The base label changed after inference (cleanup removed the voxel),
        /// so the logits no longer describe it; use the hard voxel face.
        case invalid
    }

    let voxelCount: Int
    let storage: Storage
    /// Sparse: `index << 16 | record`, sorted by index, one per voxel.
    private let sparseRecords: [UInt64]
    /// Dense: one record per voxel.
    private let denseRecords: [UInt16]

    /// Records pack winner (3 bits), runner-up (3 bits) and margin code (8 bits).
    fileprivate static let saturatedRecord: UInt16 = 0xFFFF
    fileprivate static let invalidRecord: UInt16 = 0xFFFE

    fileprivate init(voxelCount: Int, storage: Storage, sparseRecords: [UInt64], denseRecords: [UInt16]) {
        self.voxelCount = voxelCount
        self.storage = storage
        self.sparseRecords = sparseRecords
        self.denseRecords = denseRecords
    }

    /// Bytes retained by the table.
    var byteCount: Int { sparseRecords.count * MemoryLayout<UInt64>.stride + denseRecords.count * MemoryLayout<UInt16>.stride }

    /// Bytes the arrays have allocated, including any spare capacity.
    var allocatedByteCount: Int {
        sparseRecords.capacity * MemoryLayout<UInt64>.stride + denseRecords.capacity * MemoryLayout<UInt16>.stride
    }

    /// Voxels with an unsaturated or invalidated record.
    var recordCount: Int {
        switch storage {
        case .sparse: sparseRecords.count
        case .dense: denseRecords.reduce(0) { $0 + ($1 == Self.saturatedRecord ? 0 : 1) }
        }
    }

    func sample(at index: Int) -> Sample {
        guard index >= 0, index < voxelCount else { return .invalid }
        switch storage {
        case .dense:
            return Self.decodeRecord(denseRecords[index])
        case .sparse:
            let key = UInt64(index)
            var lower = 0
            var upper = sparseRecords.count
            while lower < upper {
                let middle = (lower + upper) / 2
                let entry = sparseRecords[middle]
                let entryIndex = entry >> 16
                if entryIndex == key { return Self.decodeRecord(UInt16(truncatingIfNeeded: entry)) }
                if entryIndex < key { lower = middle + 1 } else { upper = middle }
            }
            return .saturated
        }
    }

    /// Calls `body` with every voxel index whose record was invalidated, in
    /// ascending order.
    func forEachInvalidIndex(_ body: (Int) throws -> Void) rethrows {
        switch storage {
        case .sparse:
            for entry in sparseRecords where UInt16(truncatingIfNeeded: entry) == Self.invalidRecord {
                try body(Int(entry >> 16))
            }
        case .dense:
            for (index, record) in denseRecords.enumerated() where record == Self.invalidRecord {
                try body(index)
            }
        }
    }

    /// Fraction of the centre-to-centre step from `index` toward the
    /// face-adjacent `neighbor` at which the blended logit difference of their
    /// two classes changes sign; 0.5 is the hard voxel face. Classes are
    /// checkpoint source classes of each voxel's current base label.
    ///
    /// Returns nil when either side cannot describe that pair of classes: a
    /// voxel whose recorded winner is not its own class (cleanup), whose
    /// runner-up is a third class, or that was invalidated. A saturated side
    /// contributes the capped margin `saturationLogit`, the 8 logits at which
    /// the one-byte margin code saturates. Callers must also skip voxels whose
    /// labels they changed after the segmentation was made.
    func crossingFraction(at index: Int, sourceClass: UInt8, neighbor: Int, neighborSourceClass: UInt8) -> Double? {
        guard sourceClass != neighborSourceClass,
              let own = margin(at: index, winner: sourceClass, toward: neighborSourceClass),
              let other = margin(at: neighbor, winner: neighborSourceClass, toward: sourceClass) else { return nil }
        let total = own + other
        guard total > 0 else { return 0.5 }
        return Double(own / total)
    }

    private func margin(at index: Int, winner: UInt8, toward other: UInt8) -> Float? {
        switch sample(at: index) {
        case .saturated:
            return Self.saturationLogit
        case let .margin(recordedWinner, runnerUp, code):
            guard recordedWinner == winner, runnerUp == other else { return nil }
            return Self.decode(code)
        case .invalid:
            return nil
        }
    }

    static func encode(logitMargin: Float) -> UInt8 {
        guard logitMargin.isFinite, logitMargin > 0 else { return 0 }
        return UInt8((min(logitMargin, saturationLogit) * 255 / saturationLogit).rounded())
    }

    static func decode(_ code: UInt8) -> Float {
        Float(code) * saturationLogit / 255
    }

    /// Checkpoint source class of a retained label, or nil for labels the
    /// DentalSegmentator checkpoint does not produce. Both canal sides are
    /// source class 5.
    static func sourceClass(forRetainedLabel label: UInt8) -> UInt8? {
        switch label {
        case DentalAnatomyLabel.background.rawValue: 0
        case DentalAnatomyLabel.upperJawbone.rawValue: 1
        case DentalAnatomyLabel.lowerJawbone.rawValue: 2
        case DentalAnatomyLabel.aggregateUpperTeeth.rawValue: 3
        case DentalAnatomyLabel.aggregateLowerTeeth.rawValue: 4
        case DentalAnatomyLabel.leftInferiorAlveolarCanal.rawValue,
             DentalAnatomyLabel.rightInferiorAlveolarCanal.rawValue: 5
        default: nil
        }
    }

    fileprivate static func record(winner: Int, runnerUp: Int, code: UInt8) -> UInt16 {
        UInt16(winner & 7) << 11 | UInt16(runnerUp & 7) << 8 | UInt16(code)
    }

    private static func decodeRecord(_ record: UInt16) -> Sample {
        switch record {
        case saturatedRecord: return .saturated
        case invalidRecord: return .invalid
        default:
            return .margin(winner: UInt8(record >> 11 & 7), runnerUp: UInt8(record >> 8 & 7), code: UInt8(record & 0xFF))
        }
    }
}

/// Collects margins while slabs finalize, in any slab order, then sorts once.
///
/// Contract: at most one margin record per voxel, which an invalidation may
/// follow; an invalidation always wins, in either storage. Recording a second
/// margin for a voxel breaks the contract, because the storages would then
/// disagree: dense storage keeps the latest record, sparse `build()` the
/// largest packed one.
struct DentalSoftMarginsBuilder {
    let voxelCount: Int
    private var sparse: [UInt64] = []
    private var dense: [UInt16] = []
    private var isDense = false

    init(voxelCount: Int) {
        self.voxelCount = max(voxelCount, 0)
    }

    /// Records a voxel whose winner leads by less than the saturation margin.
    /// Call it at most once per voxel.
    mutating func record(index: Int, winner: Int, runnerUp: Int, logitMargin: Float) {
        let code = DentalSoftMargins.encode(logitMargin: logitMargin)
        store(index: index, record: DentalSoftMargins.record(winner: winner, runnerUp: runnerUp, code: code))
    }

    /// Marks a voxel whose base label changed after inference.
    mutating func invalidate(index: Int) {
        store(index: index, record: DentalSoftMargins.invalidRecord)
    }

    private mutating func store(index: Int, record: UInt16) {
        guard index >= 0, index < voxelCount else { return }
        if isDense {
            // Invalidation is final; a later margin cannot revive the voxel.
            if dense[index] != DentalSoftMargins.invalidRecord { dense[index] = record }
            return
        }
        sparse.append(UInt64(index) << 16 | UInt64(record))
        if sparse.count > voxelCount / DentalSoftMargins.sparseVoxelFraction { switchToDense() }
    }

    private mutating func switchToDense() {
        dense = [UInt16](repeating: DentalSoftMargins.saturatedRecord, count: voxelCount)
        // Appending order keeps the latest record; invalidation always wins.
        for entry in sparse {
            let index = Int(entry >> 16)
            let record = UInt16(truncatingIfNeeded: entry)
            if dense[index] != DentalSoftMargins.invalidRecord { dense[index] = record }
        }
        sparse = []
        isDense = true
    }

    /// Hands the collected records over; the builder is empty afterwards. A
    /// dense table moves without copying. Sparse records are sorted and
    /// deduplicated, then copied to an exactly sized array: the growth
    /// capacity and duplicates would otherwise stay allocated for as long as
    /// the segmentation is cached. Call this after the blend ring is freed.
    mutating func build() -> DentalSoftMargins {
        if isDense {
            let records = dense
            dense = []
            isDense = false
            return DentalSoftMargins(voxelCount: voxelCount, storage: .dense, sparseRecords: [], denseRecords: records)
        }
        var records = sparse
        sparse = []
        // Sorting the packed keys orders by index, then by record. The invalid
        // record is larger than every margin record, so keeping the last record
        // of each index keeps an invalidation.
        records.sort()
        var count = 0
        for position in records.indices {
            let entry = records[position]
            if count > 0, records[count - 1] >> 16 == entry >> 16 {
                records[count - 1] = entry
            } else {
                records[count] = entry
                count += 1
            }
        }
        // A fresh allocation: Array(records[..<count]) would adopt the grown
        // buffer whenever no duplicate was removed.
        let exact = [UInt64](unsafeUninitializedCapacity: count) { buffer, initialized in
            records.withUnsafeBufferPointer { source in
                _ = buffer.initialize(from: source[..<count])
            }
            initialized = count
        }
        records = []
        return DentalSoftMargins(voxelCount: voxelCount, storage: .sparse, sparseRecords: exact, denseRecords: [])
    }
}
