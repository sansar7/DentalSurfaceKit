// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Stable internal anatomy label IDs, numbered as in Dental CBCT Studio.
/// DentalSegmentator yields only the jaw, aggregate teeth and canal labels;
/// the other IDs are classes of an earlier per-tooth model, which nothing in
/// this package produces.
struct DentalAnatomyLabel: RawRepresentable, Hashable, Sendable {
    static let retainedLabelCount = 80

    let rawValue: UInt8

    init?(rawValue: UInt8) {
        guard Int(rawValue) < Self.retainedLabelCount else { return nil }
        self.rawValue = rawValue
    }

    private init(_ rawValue: UInt8) { self.rawValue = rawValue }

    static let background = DentalAnatomyLabel(0)
    static let lowerJawbone = DentalAnatomyLabel(1)
    static let upperJawbone = DentalAnatomyLabel(2)
    static let leftInferiorAlveolarCanal = DentalAnatomyLabel(3)
    static let rightInferiorAlveolarCanal = DentalAnatomyLabel(4)
    static let leftMaxillarySinus = DentalAnatomyLabel(5)
    static let rightMaxillarySinus = DentalAnatomyLabel(6)
    static let crown = DentalAnatomyLabel(9)
    static let implant = DentalAnatomyLabel(10)
    static let leftMandibularIncisiveCanal = DentalAnatomyLabel(43)
    static let rightMandibularIncisiveCanal = DentalAnatomyLabel(44)
    static let lingualCanal = DentalAnatomyLabel(45)
    static let aggregateUpperTeeth = DentalAnatomyLabel(78)
    static let aggregateLowerTeeth = DentalAnatomyLabel(79)
}

/// Immutable release information for the DentalSegmentator model this package
/// expects. The package ships no model; users convert the published weights
/// themselves with `Tools/ModelConversion`. This holds the Core ML contract and
/// provenance that loading checks, the attribution and provenance written to
/// every JSON sidecar, and the checksums of the source download and of the
/// reference conversion.
enum DentalModelInfo {
    static let identifier = "org.dentalsegmentator.dataset112.coreml"
    static let sourceModelIdentifier = "DentalSegmentator-Dataset112-v100-fold0"
    static let displayName = "DentalSegmentator"
    static let version = "Dataset112-v100-coreml-logits-1"
    static let sourceCommit = "05f2d57820a2eac0f2f021c408dccf51b545834d"
    static let sourceArtifactURL = URL(
        string: "https://zenodo.org/api/records/10829675/files/Dataset112_DentalSegmentator_v100.zip/content"
    )!
    static let trainingDatasetURL = URL(string: "https://zenodo.org/records/10829675")!
    static let licenseURL = URL(string: "https://creativecommons.org/licenses/by/4.0/")!
    static let licenseName = "Creative Commons Attribution 4.0"
    static let originalWorkTitle = "DentalSegmentator nnU-Net pretrained model for CBCT image segmentation"
    static let creator = "Gauthier Dot and DentalSegmentator contributors"
    /// The changes made to the original model, as listed in MODEL_LICENSE.
    static let adaptationSummary = "Converted Dataset112 v100 fold 0 to Core ML with mixed precision, rewritten normalization and six-class logit output. Native Swift code adds resampling, Gaussian-weighted blending of overlapping tiles, label mapping, canal laterality and disconnected-island cleanup."
    static let sourceArchiveSHA256 = "bc5510cc93bc2100ab1faccb63512e09c1ca326c738b0a9939c074d82b38a4ac"
    static let sourceCheckpointSHA256 = "a3a91ae0f8d7ab403d8662e47d2f0bdf7fc51e7783b46632841274dff8266c32"
    static let convertedPackageTreeSHA256 = "fded5104ad8909ef6f7939fd882da7722b5d20d2d4b015d2e1eeb8d41914dbaf"
    static let provenanceChecksum = "mlpackage-tree-sha256:\(convertedPackageTreeSHA256)"
    static let convertedManifestSHA256 = "6f3aebdf920f0ba0cbeb444b725fae849496da702cc001f12998883864dedfd1"
    static let convertedWeightsSHA256 = "9f6856a2fccf70b584ff2d384da11e91aa19c75f2cf918eddb0df1c9be020641"
    /// Raw `model.mlmodel` bytes of the reference conversion.
    static let convertedSpecificationSHA256 = "e03bf5c6d1c87b725618d3e18112f68de7d30ff8395973d372ff2fd6f206e0d7"

    static let inputFeatureName = "volume"
    /// logits-v1: raw Float16 class logits [1, classCount] + tensorShape, with
    /// no softmax or argmax, so overlapping tiles can be blended as in nnU-Net.
    static let outputFeatureName = "logits"
    static let outputContract = "logits-v1"
    /// Canonical geometry/tiling uses superior, anterior, patient-right.
    /// The native gather/scatter converts these to the checkpoint's unchanged
    /// posterior/superior/left tensor axes; Core ML itself needs no transpose.
    static let patchShape = [160, 128, 112]
    static let tensorShape = [128, 160, 112]
    static let spacing = [0.31200000643730164, 0.43164101243019104, 0.43164101243019104]
    /// Six checkpoint classes. Retained IDs are mapped separately
    /// (`DentalSegmentatorEngine.retainedLabel(forSourceLabel:)`); the
    /// aggregate teeth classes become the upper and lower teeth surfaces.
    static let classCount = 6
    static let normalizationLower = -208.0
    static let normalizationUpper = 3070.0
    static let normalizationMean = 1178.261474609375
    static let normalizationStandardDeviation = 611.7098999023438

    static let creatorMetadataIdentifierKey = "com.dentalcbct.model.identifier"
    static let creatorMetadataArchiveURLKey = "com.dentalcbct.model.archive_url"
    static let creatorMetadataArchiveSHA256Key = "com.dentalcbct.model.archive_sha256"
    static let creatorMetadataCheckpointSHA256Key = "com.dentalcbct.model.checkpoint_sha256"
    static let creatorMetadataSourceCommitKey = "com.dentalcbct.model.source_commit"
    static let creatorMetadataSpacingKey = "com.dentalcbct.model.spacing"
    static let creatorMetadataLabelsKey = "com.dentalcbct.model.labels"
    static let creatorMetadataOrientationKey = "com.dentalcbct.model.orientation"
    static let creatorMetadataNormalizationKey = "com.dentalcbct.model.normalization"
    static let creatorMetadataOutputContractKey = "com.dentalcbct.model.output_contract"

    static let requiredCreatorDefinedMetadata = [
        creatorMetadataIdentifierKey: sourceModelIdentifier,
        creatorMetadataArchiveURLKey: sourceArtifactURL.absoluteString,
        creatorMetadataArchiveSHA256Key: sourceArchiveSHA256,
        creatorMetadataCheckpointSHA256Key: sourceCheckpointSHA256,
        creatorMetadataSourceCommitKey: sourceCommit,
        creatorMetadataSpacingKey: "0.43164101243019104,0.31200000643730164,0.43164101243019104",
        creatorMetadataOrientationKey: "posterior,superior,left",
        creatorMetadataNormalizationKey: "clip[-208,3070];mean=1178.261474609375;std=611.7098999023438",
        creatorMetadataOutputContractKey: outputContract
    ]

    /// The upstream checkpoint's exact semantic map. Upper Skull includes the
    /// maxilla; it is not an isolated-maxilla prediction. Canal is bilateral.
    static let expectedLabelMap: [String: Int] = [
        "background": 0,
        "Upper Skull": 1,
        "Mandible": 2,
        "Upper Teeth": 3,
        "Lower Teeth": 4,
        "Mandibular canal": 5
    ]
}

/// Geometry of a memory-bounded, canonically oriented dental label grid.
///
/// Native gather/scatter restores the checkpoint's tensor permutation and
/// returns canonical axes increasing superior, anterior, and patient-right. Sampling those directions explicitly keeps left/right labels
/// correct in flipped, feet-first, and oblique source reconstructions.
struct DentalSegmentationGeometry: Hashable, Sendable {
    let superiorCount: Int
    let anteriorCount: Int
    let rightCount: Int
    let superiorOrigin: Double
    let anteriorOrigin: Double
    let rightOrigin: Double
    let superiorSpacing: Double
    let anteriorSpacing: Double
    let rightSpacing: Double
    let volumeXDirection: Vector3
    let volumeYDirection: Vector3
    let volumeZDirection: Vector3

    var voxelCount: Int {
        let first = superiorCount.multipliedReportingOverflow(by: anteriorCount)
        guard !first.overflow else { return 0 }
        let second = first.partialValue.multipliedReportingOverflow(by: rightCount)
        return second.overflow ? 0 : second.partialValue
    }

    var isValid: Bool {
        guard superiorCount > 0, anteriorCount > 0, rightCount > 0,
              voxelCount > 0,
              superiorOrigin.isFinite, anteriorOrigin.isFinite, rightOrigin.isFinite,
              superiorSpacing.isFinite, superiorSpacing > 0,
              anteriorSpacing.isFinite, anteriorSpacing > 0,
              rightSpacing.isFinite, rightSpacing > 0,
              Self.isFinite(volumeXDirection),
              Self.isFinite(volumeYDirection),
              Self.isFinite(volumeZDirection) else { return false }

        let tolerance = 0.001
        return abs(volumeXDirection.magnitude - 1) <= tolerance
            && abs(volumeYDirection.magnitude - 1) <= tolerance
            && abs(volumeZDirection.magnitude - 1) <= tolerance
            && abs(volumeXDirection.dot(volumeYDirection)) <= tolerance
            && abs(volumeXDirection.dot(volumeZDirection)) <= tolerance
            && abs(volumeYDirection.dot(volumeZDirection)) <= tolerance
    }

    @inline(__always)
    func linearIndex(superior: Int, anterior: Int, right: Int) -> Int {
        (superior * anteriorCount + anterior) * rightCount + right
    }

    @inline(__always)
    func patientPoint(superior: Int, anterior: Int, right: Int) -> Vector3 {
        // DICOM patient space is LPS: x left, y posterior, z superior.
        Vector3(
            x: -(rightOrigin + Double(right) * rightSpacing),
            y: -(anteriorOrigin + Double(anterior) * anteriorSpacing),
            z: superiorOrigin + Double(superior) * superiorSpacing
        )
    }

    /// Inverse of AnatomicalFrame.patientOffset. Its axes are orthonormal, so
    /// the inverse is the three dot products.
    @inline(__always)
    func volumePoint(superior: Int, anterior: Int, right: Int) -> Vector3 {
        let patient = patientPoint(superior: superior, anterior: anterior, right: right)
        return volumePoint(patient: patient)
    }

    @inline(__always)
    func volumePoint(patient: Vector3) -> Vector3 {
        Vector3(
            x: patient.dot(volumeXDirection),
            y: patient.dot(volumeYDirection),
            z: patient.dot(volumeZDirection)
        )
    }

    private static func isFinite(_ vector: Vector3) -> Bool {
        vector.x.isFinite && vector.y.isFinite && vector.z.isFinite
    }
}

/// A compact multiclass prediction over the inferred dental field. Labels take
/// one byte per grid voxel. Bit-packed structure masks are materialized only
/// when a surface builder requests one.
///
/// Copied from Dental CBCT Studio. The app's canal-centreline extraction
/// (used for its editable canal traces) and arch bookkeeping are left out.
struct DentalSegmentation: Sendable {
    let geometry: DentalSegmentationGeometry
    let labels: [UInt8]
    /// Runner-up class and quantized logit margin of the blended model output,
    /// for sub-voxel surface placement. Nil for labels made without logits.
    let softMargins: DentalSoftMargins?
    /// Labels whose remote-island cleanup was skipped because the label was
    /// too large or too fragmented for the cleanup's working limits; see
    /// `DentalSegmentationCleanupReport.labelsWithoutRemoteIslandCleanup`.
    let labelsWithoutRemoteIslandCleanup: Set<UInt8>
    /// Built while validating the label volume, so callers can ask whether a
    /// structure exists, or how many voxels it has, without rescanning tens of
    /// millions of voxels or materializing a bit mask.
    private let labelCounts: [Int]

    init(
        geometry: DentalSegmentationGeometry,
        labels: [UInt8],
        softMargins: DentalSoftMargins? = nil,
        labelsWithoutRemoteIslandCleanup: Set<UInt8> = [],
        isCancelled: @escaping @Sendable () -> Bool = { false }
    ) throws {
        guard geometry.isValid,
              labels.count == geometry.voxelCount,
              softMargins.map({ $0.voxelCount == labels.count }) ?? true else {
            throw DentalSegmentationError.invalidLabelVolume
        }
        var counts = [Int](repeating: 0, count: DentalAnatomyLabel.retainedLabelCount)
        for (index, label) in labels.enumerated() {
            if index.isMultiple(of: 65_536) {
                try Self.checkCancellation(isCancelled)
            }
            guard Int(label) < DentalAnatomyLabel.retainedLabelCount else {
                throw DentalSegmentationError.invalidLabelVolume
            }
            counts[Int(label)] += 1
        }
        try Self.checkCancellation(isCancelled)
        self.geometry = geometry
        self.labels = labels
        self.softMargins = softMargins
        self.labelsWithoutRemoteIslandCleanup = labelsWithoutRemoteIslandCleanup
        self.labelCounts = counts
    }

    /// Sub-voxel boundary between two face-adjacent model voxels whose base
    /// labels belong to different checkpoint classes, as a fraction of the
    /// step from `index` toward `neighbor` (0.5 is the hard face). Nil without
    /// soft margins or when either side cannot describe this class pair; see
    /// `DentalSoftMargins.crossingFraction`. The margins describe the labels
    /// as inference and its cleanup left them: a caller that changes labels
    /// afterwards must not use them for the changed voxels.
    func softCrossingFraction(at index: Int, neighbor: Int) -> Double? {
        guard let softMargins,
              labels.indices.contains(index), labels.indices.contains(neighbor),
              let own = DentalSoftMargins.sourceClass(forRetainedLabel: labels[index]),
              let other = DentalSoftMargins.sourceClass(forRetainedLabel: labels[neighbor]) else { return nil }
        return softMargins.crossingFraction(at: index, sourceClass: own, neighbor: neighbor, neighborSourceClass: other)
    }

    func voxelCount(for label: DentalAnatomyLabel) -> Int {
        labelCounts[Int(label.rawValue)]
    }

    private static func checkCancellation(
        _ isCancelled: @escaping @Sendable () -> Bool
    ) throws {
        if Task.isCancelled || isCancelled() { throw CancellationError() }
    }
}

enum DentalSegmentationError: LocalizedError, Sendable {
    /// The model file breaks the contract this package expects: wrong inputs
    /// or outputs (such as a package converted with `--output-kind labels`),
    /// or provenance metadata that does not match. The detail says which.
    case modelContract(String)
    /// The study cannot be run through the model: its field of view needs
    /// more model voxels than the limit, or its rescale slope and intercept
    /// give values that are not finite. The detail is a complete sentence
    /// with the numbers and a remedy.
    case studyNotSupported(String)
    /// The scan's geometry gives no finite field of view with a positive
    /// extent along every axis, or its orientation axes are not orthonormal.
    case regionUnavailable
    /// A label volume, or the blend that produced it, failed an internal
    /// consistency check: a size that does not match the geometry, a label
    /// outside the expected set, a non-finite blended logit, or an
    /// incomplete tile sweep.
    case invalidLabelVolume
    /// Another internal consistency check failed; the detail names it. Not
    /// expected for any study or model: it points at a defect in this package.
    case internalCheck(String)

    var errorDescription: String? {
        switch self {
        case .modelContract(let detail):
            "This model file is not the \(DentalModelInfo.displayName) model DentalSurfaceKit expects (\(detail)). "
                + "Make it with Tools/ModelConversion/convert_dentalsegmentator.py, keeping the default --output-kind logits."
        case .studyNotSupported(let detail):
            detail
        case .regionUnavailable:
            "The scan's geometry does not describe a usable field of view."
        case .invalidLabelVolume:
            "The segmentation's label volume failed an internal consistency check."
        case .internalCheck(let detail):
            "Segmentation stopped at an internal consistency check (\(detail))."
        }
    }

    /// The most model voxels one study may need: the whole field of view on
    /// the model's grid is held in memory several times over during
    /// inference.
    static let maximumModelVoxelCount = 160_000_000

    /// The message for a field of view over `maximumModelVoxelCount`.
    /// `requiredVoxelCount` is nil when the count is too large to compute.
    static func fieldOfViewTooLarge(requiredVoxelCount: Double?) -> DentalSegmentationError {
        let limit = Double(maximumModelVoxelCount) / 1_000_000
        let limitText = "\(String(format: "%.0f", limit)) million"
        let needed: String
        if let requiredVoxelCount, requiredVoxelCount.isFinite, requiredVoxelCount < 1e12 {
            // Rounded up to a tenth, so a count just over the limit never
            // prints as equal to it.
            let millions = (requiredVoxelCount / 100_000).rounded(.up) / 10
            needed = "it needs \(String(format: "%.1f", millions)) million model voxels (the limit is \(limitText))"
        } else {
            needed = "it needs far more than the limit of \(limitText) model voxels"
        }
        let grid = DentalModelInfo.spacing.map { String(format: "%.2f", $0) }.joined(separator: " x ")
        return .studyNotSupported(
            "This scan's field of view is too large for the \(DentalModelInfo.displayName) model: "
                + "\(needed) on the model's \(grid) mm grid. "
                + "Export a smaller field of view from the scanner software."
        )
    }

    /// The message for a rescale slope or intercept that makes stored
    /// values non-finite.
    static let nonFiniteRescale = DentalSegmentationError.studyNotSupported(
        "This scan's rescale slope or intercept (DICOM Rescale Slope and Rescale Intercept) turns its stored "
            + "values into numbers that are not finite, so they cannot be converted to Hounsfield units for the model. "
            + "Export the series again from the scanner software, or check those two values in its DICOM headers."
    )

    /// The message for a sampled voxel whose rescaled or normalized value is
    /// not finite.
    static let nonFiniteSampledValue = DentalSegmentationError.studyNotSupported(
        "A voxel value of this scan is not a finite number after its rescale slope and intercept are applied, "
            + "so the scan cannot be prepared for the model. "
            + "Export the series again from the scanner software, or check its DICOM Rescale Slope and Rescale Intercept."
    )
}
