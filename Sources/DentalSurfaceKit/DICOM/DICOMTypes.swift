// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

// Value types shared by DICOM loading, segmentation and surface building.
// Copied from Dental CBCT Studio's `DICOMTypes.swift`; the viewer's plane,
// workspace, tool and annotation types are left out because nothing in this
// package draws an image.

struct Vector3: Hashable, Sendable {
    var x: Double
    var y: Double
    var z: Double

    static let zero = Vector3(x: 0, y: 0, z: 0)

    static func cross(_ lhs: Vector3, _ rhs: Vector3) -> Vector3 {
        Vector3(
            x: lhs.y * rhs.z - lhs.z * rhs.y,
            y: lhs.z * rhs.x - lhs.x * rhs.z,
            z: lhs.x * rhs.y - lhs.y * rhs.x
        )
    }

    func dot(_ other: Vector3) -> Double {
        x * other.x + y * other.y + z * other.z
    }

    var magnitude: Double {
        sqrt(x * x + y * y + z * z)
    }

    var normalized: Vector3 {
        let length = magnitude
        guard length > 0 else { return .zero }
        return Vector3(x: x / length, y: y / length, z: z / length)
    }

    static prefix func - (value: Vector3) -> Vector3 {
        Vector3(x: -value.x, y: -value.y, z: -value.z)
    }
}

struct DICOMOrientation: Hashable, Sendable {
    let rowDirection: Vector3
    let columnDirection: Vector3

    static let standardAxial = DICOMOrientation(
        rowDirection: Vector3(x: 1, y: 0, z: 0),
        columnDirection: Vector3(x: 0, y: 1, z: 0)
    )

    var normal: Vector3 {
        Vector3.cross(rowDirection, columnDirection).normalized
    }
}

struct VoxelSpacing: Hashable, Sendable {
    let row: Double
    let column: Double
    let slice: Double
}

/// Which study and series a loaded volume came from.
///
/// The loader reads these UIDs and the series description from the DICOM
/// header. Nothing in this package writes them to an output file: STL files
/// and JSON sidecars carry no patient or study identifiers. The parser does
/// not keep patient names or study dates at all; it keeps the patient ID
/// only to check that every file of a series belongs to one patient, and a
/// loaded volume does not keep it.
struct StudyIdentity: Hashable, Sendable {
    var studyInstanceUID: String = ""
    var seriesInstanceUID: String = ""
    var seriesDescription: String = ""
}

struct DICOMSeriesInfo: Hashable, Sendable {
    let identity: StudyIdentity
    let columns: Int
    let rows: Int
    let slices: Int
    let spacing: VoxelSpacing
    let orientation: DICOMOrientation
    let modality: String
    /// Files that supplied the volume's slices.
    let sourceFileCount: Int
    /// Files in the folder that did not supply a slice: other series, copies
    /// of a slice, DICOM objects without an image, and unreadable files.
    let ignoredFileCount: Int
    /// Files that look like image slices but could not be read or decoded:
    /// no permission to read them, empty, cut short, or damaged. DICOM
    /// objects that are not slices (reports, key-object notes, presentation
    /// states, documents, colour pictures, secondary captures such as
    /// screenshots, and complete images without slice position and
    /// orientation) are not counted. These files are also counted in
    /// `ignoredFileCount`.
    var unreadableImageFileCount: Int = 0
    let photometricInterpretation: String
    let bitsStored: Int
    let isSigned: Bool
    let rescaleSlope: Double
    let rescaleIntercept: Double
    /// Stored 16-bit voxels are biased at decode time so that modality value is
    /// `Double(stored) * valueSlope + valueIntercept` for signed and unsigned
    /// series alike. Keeping the map affine lets every consumer read values
    /// through one formula instead of re-deriving the sign per voxel.
    let valueSlope: Double
    let valueIntercept: Double
    let defaultWindowCenter: Double
    let defaultWindowWidth: Double
    let valueMinimum: Double
    let valueMaximum: Double
    /// Patient-space position of the first sorted source slice. Exported
    /// surfaces use it to place their vertices in DICOM patient coordinates.
    var firstImagePosition: Vector3? = nil
    /// Values padding the area outside the reconstructed field of view, which
    /// threshold statistics skip; nil when the study has none.
    var pixelPadding: PixelPadding? = nil
}

/// A loaded study.
///
/// Unchecked because it holds a raw pointer into `storage`. That is sound: the
/// buffer is filled once during load and never written again, and `storage`
/// keeps it alive for the volume's lifetime. Caching the pointer here keeps
/// `rawVoxel` a single dereference on the hot sampling paths.
struct DICOMVolume: @unchecked Sendable {
    let storage: VoxelStorage
    let info: DICOMSeriesInfo

    private let base: UnsafePointer<UInt16>

    init(storage: VoxelStorage, info: DICOMSeriesInfo) {
        self.storage = storage
        self.info = info
        self.base = storage.pointer
    }

    init(voxels: [UInt16], info: DICOMSeriesInfo) {
        self.init(storage: VoxelStorage(voxels: voxels), info: info)
    }

    /// Hands the whole buffer to a body that walks it directly.
    @inline(__always)
    func withVoxels<Result>(_ body: (UnsafePointer<UInt16>) throws -> Result) rethrows -> Result {
        try body(base)
    }

    var voxelCount: Int { storage.count }

    var columns: Int { info.columns }
    var rows: Int { info.rows }
    var slices: Int { info.slices }

    @inline(__always)
    func rawVoxel(x: Int, y: Int, z: Int) -> UInt16 {
        base[(z * rows + y) * columns + x]
    }

    @inline(__always)
    func scaledValue(x: Int, y: Int, z: Int) -> Double {
        Double(rawVoxel(x: x, y: y, z: z)) * info.valueSlope + info.valueIntercept
    }

    @inline(__always)
    func modalityValue(stored: UInt16) -> Double {
        Double(stored) * info.valueSlope + info.valueIntercept
    }

    /// Number of voxels in one axial slice.
    var voxelsPerSlice: Int { columns * rows }
}

enum DICOMLoadError: LocalizedError, Sendable {
    /// Nothing exists at the path that was passed in.
    case sourceNotFound
    case folderCouldNotBeRead
    case directoryIndexSelected
    case noDICOMFiles
    /// No image was found, and the folder holds links to subfolders, which
    /// the scan does not follow.
    case noDICOMFilesLinkedFoldersSkipped
    case noSupportedSeries
    /// The file could not be opened or read (for example, no permission).
    case fileCouldNotBeRead(String)
    /// The file is a ZIP archive, which has to be unpacked first.
    case archiveNotExtracted(String)
    /// A DICOM object that holds no grayscale image: a structured or dose
    /// report, a key-object note, a presentation state, an encapsulated
    /// document, or a colour picture such as a screenshot.
    case notAnImage(String)
    /// A complete grayscale DICOM image that is not a slice of a scan: a
    /// secondary capture (a screenshot saved by scanner software), or an
    /// image without slice position and orientation. `reason` is the check
    /// it failed, reported when nothing else in the folder could be used;
    /// nil for a secondary capture.
    indirect case notASlice(String, reason: DICOMLoadError?)
    case malformedFile(String)
    case unsupportedTransferSyntax(String)
    case unsupportedPixelFormat(String)
    case decompressionMemoryLimit
    case inconsistentSeries(String)
    /// Slice spacing failed while files that look like slices could not be
    /// read; a missing slice leaves exactly such a gap.
    case inconsistentSpacingWithUnreadableFiles(String, unreadableFileCount: Int)
    case loadCancelled
    /// The folder holds several volume-sized series. Not a failure: the
    /// caller lists the candidates and resumes with
    /// `DICOMSeriesLoader.load(_:selecting:progress:cancellation:)`.
    case seriesSelectionRequired(DICOMSeriesSelectionRequest)

    var errorDescription: String? {
        switch self {
        case .seriesSelectionRequired:
            "This folder contains several DICOM series. Specify which one to load."
        case .directoryIndexSelected:
            "DICOMDIR is a directory index, not a CT image. Pass the folder that contains DICOMDIR to find its image series."
        case .sourceNotFound:
            "Nothing exists at this path. Check the folder or file name; the scan may have been moved or renamed, or its disc or drive may not be connected."
        case .folderCouldNotBeRead:
            "The folder or file could not be read. Check that you have permission to read it and every folder inside it."
        case .noDICOMFiles:
            "No readable DICOM images were found in this folder."
        case .noDICOMFilesLinkedFoldersSkipped:
            "No readable DICOM images were found in this folder. Subfolders reached through a symbolic link are not searched; pass the folder the link points to instead."
        case .noSupportedSeries:
            "No supported grayscale DICOM series or multi-frame study was found."
        case .fileCouldNotBeRead(let name):
            "\(name) could not be opened or read. Check that you have permission to read it and that it has finished copying or downloading."
        case .archiveNotExtracted(let name):
            "\(name) is a ZIP archive, not a DICOM file. Unzip it first, then pass the folder it unpacks to."
        case .notAnImage(let name):
            "\(name) holds no grayscale CT image: it is a DICOM report, note, document or colour picture. Pass the folder that holds the scan's slices."
        case .notASlice(let name, let reason):
            reason?.errorDescription
                ?? "\(name) is a secondary capture (a picture saved by the scanner software, such as a screenshot), not a slice of a CT scan. Pass the folder that holds the scan's slices."
        case .malformedFile(let detail):
            "A DICOM file is incomplete or malformed (\(detail))."
        case .unsupportedTransferSyntax(let syntax):
            "The DICOM transfer syntax \(syntax) is not supported."
        case .decompressionMemoryLimit:
            "The deflated study exceeds the available decompression memory budget. Export uncompressed DICOM and try again."
        case .unsupportedPixelFormat(let detail):
            "This pixel format is not supported (\(detail))."
        case .inconsistentSeries(let detail):
            "The DICOM series is inconsistent (\(detail))."
        case .inconsistentSpacingWithUnreadableFiles(let detail, let count):
            "The DICOM series is inconsistent (\(detail)). \(count) file(s) in this folder look like slices but could not be read, and a missing slice causes this error. Check that the folder was copied completely and that every file in it can be opened, then try again."
        case .loadCancelled:
            "Loading was cancelled."
        }
    }
}
