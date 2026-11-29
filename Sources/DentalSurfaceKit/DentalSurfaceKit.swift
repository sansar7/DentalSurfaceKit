// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import CoreML
import Foundation

// The public interface of DentalSurfaceKit. Everything behind it is internal
// code copied from Dental CBCT Studio's Surface Export; this file only calls
// it in the same order the app does:
//
//   CBCTStudy.load            DICOM folder -> volume          (DICOMSeriesLoader)
//   DentalSegmenter.segment   volume -> labels                (DentalSegmentatorEngine)
//   result.surface(for:)      labels -> source-grid masks     (DentalSourceLabelMapping)
//                             masks -> mesh                   (DentalSmoothSurfaceBuilder or
//                                                              DentalSegmentSurfaceBuilder)
//   surface.writeSTL(to:)     mesh -> STL in patient LPS mm   (STLExporter, SurfaceExportFrame)
//   surface.writeSidecar(to:) record of how it was made       (SurfaceExportManifest)

/// The package version recorded in every JSON sidecar.
public enum DentalSurfaceKitVersion {
    public static let string = "0.1.0"
}

// MARK: - Structures and styles

/// The five structures DentalSegmentator labels and this package can export.
public enum DentalStructure: String, CaseIterable, Sendable, Codable {
    /// Upper jaw together with the rest of the upper skull in the field of
    /// view. The model has no isolated-maxilla class.
    case upperJaw = "upper-jaw"
    case lowerJaw = "lower-jaw"
    /// All upper teeth as one structure; teeth are not identified or numbered.
    case upperTeeth = "upper-teeth"
    /// All lower teeth as one structure; teeth are not identified or numbered.
    case lowerTeeth = "lower-teeth"
    /// Both inferior alveolar (mandibular) canals. The mask is the bony canal,
    /// not the nerve itself.
    case canals = "canals"

    /// A readable title, such as "Lower jaw". The canals are titled
    /// "Mandibular canals (IAN)"; the mask is the bony canal, not the nerve.
    public var title: String {
        self == .canals ? "Mandibular canals (IAN)" : segment.title
    }

    /// A lower-case name for use inside a sentence, such as "lower jaw".
    public var name: String {
        switch self {
        case .upperJaw: "upper jaw and skull"
        case .lowerJaw: "lower jaw"
        case .upperTeeth: "upper teeth"
        case .lowerTeeth: "lower teeth"
        case .canals: "mandibular canals"
        }
    }

    var segment: DentalSegment {
        switch self {
        case .upperJaw: .maxilla
        case .lowerJaw: .mandible
        case .upperTeeth: .upperTeeth
        case .lowerTeeth: .lowerTeeth
        case .canals: .inferiorAlveolarNerves
        }
    }

    init?(segment: DentalSegment) {
        guard let match = Self.allCases.first(where: { $0.segment == segment }) else { return nil }
        self = match
    }
}

/// How a structure's voxels become a surface.
public enum SurfaceStyle: String, CaseIterable, Sendable, Codable {
    /// A printable solid: marrow filled, specks removed, extracted on the
    /// model's label grid with sub-voxel placement, smoothed, refined onto
    /// the CT's bone edge (jaws), simplified and checked for closed,
    /// manifold geometry.
    case smooth
    /// The source-grid surface that keeps every voxel step. Not checked or
    /// closed; it usually needs repair before 3D printing.
    case exactVoxels = "exact-voxels"

}

// MARK: - Errors

/// What a surface build was making, for the errors of a failed build.
public enum SurfaceBuildTarget: Sendable, Hashable, CustomStringConvertible {
    /// One structure's surface, from `DentalSegmentationResult.surface(for:style:)`.
    case structure(DentalStructure)
    /// One Smooth surface of these structures, from
    /// `DentalSegmentationResult.combinedSurface(for:)`.
    case combined([DentalStructure])

    /// The words used inside a sentence: the structure's `name`, such as
    /// "lower jaw", or "combined".
    public var description: String {
        switch self {
        case .structure(let structure): structure.name
        case .combined: "combined"
        }
    }
}

public enum DentalSurfaceKitError: LocalizedError, Sendable {
    /// The folder holds several volume-sized series; pass one of these
    /// indices to `CBCTStudy.load(from:seriesIndex:progress:)`.
    case seriesSelectionRequired([DICOMSeriesSummary])
    /// The series index passed to `CBCTStudy.load(from:seriesIndex:progress:)`
    /// is not one of the folder's series. `seriesCount` is how many there are
    /// (indices 0 to `seriesCount - 1`); zero means the folder has no series
    /// that can be chosen by index, so it should be loaded without one.
    case seriesIndexOutOfRange(Int, seriesCount: Int)
    /// The DICOM folder or file could not be loaded as a CBCT study: no
    /// DICOM files, files that cannot be read, a series that is
    /// inconsistent or incomplete, or a compression or pixel format the
    /// package cannot decode. The text says what is wrong and what to try.
    /// Thrown by `CBCTStudy.load(from:seriesIndex:progress:)` and
    /// `CBCTStudy.listSeries(in:)`.
    case studyCouldNotBeLoaded(String)
    /// The model path is not a `.mlpackage`, `.mlmodel` or `.mlmodelc`.
    case unsupportedModelFile(String)
    /// The model file is not the DentalSegmentator model this package
    /// expects: for example a package converted with `--output-kind labels`,
    /// another model, an edited one, or a file Core ML cannot read as a model
    /// at all (damaged or cut short). The text says what does not match and
    /// how to make the right file.
    case modelNotSupported(String)
    /// This study cannot be segmented: its field of view needs more model
    /// voxels than the limit, its rescale values are not finite, or its
    /// geometry describes no usable field of view. The text gives the
    /// numbers where there are any, and a remedy.
    case studyNotSupported(String)
    /// Segmentation failed for another reason: Core ML could not load or run
    /// the model, the device lacks memory or support for it, or an internal
    /// consistency check failed. The text says which.
    case segmentationFailed(String)
    /// The model found no voxels of this structure in the study.
    case structureNotFound(DentalStructure)
    /// A combined surface needs at least one structure, all of them present.
    case noStructuresForCombinedSurface
    /// The model labelled the structure, but nothing large enough to form a
    /// surface is left: for Smooth surfaces every piece is below the minimum
    /// piece size; for Exact voxels the mask gave no triangles.
    case surfaceTooSmall(SurfaceBuildTarget)
    /// The surface would not fit in the memory one surface build may use.
    /// A build may use what is free at the time, but never more than one
    /// eighth of the device's RAM (at most 16 GiB). `style` is the style of
    /// the build that failed (always `.smooth` for a combined surface).
    /// `deviceLimitReached` is true when that cap set the limit, so freeing
    /// memory cannot help; it is false when less memory was free than the
    /// cap. Library callers can free memory by dropping surfaces they no
    /// longer need and calling `DentalSegmenter.releaseMemory()` once
    /// segmentation is done.
    case notEnoughMemory(SurfaceBuildTarget, style: SurfaceStyle, deviceLimitReached: Bool)
    /// The surface could not be built for another reason, such as an
    /// internal consistency check; `reason` says what failed.
    case surfaceBuildFailed(SurfaceBuildTarget, reason: String)
    /// Output files are never overwritten silently.
    case outputExists(String)

    public var errorDescription: String? {
        switch self {
        case .seriesSelectionRequired(let series):
            "This folder contains \(series.count) DICOM series. Choose one by its index."
        case .seriesIndexOutOfRange(let index, 0):
            "Series index \(index) is out of range: this folder has no series to choose by index (each needs at least three slices). Load it without a series index."
        case .seriesIndexOutOfRange(let index, let count):
            "Series index \(index) is out of range; this folder has \(count) series (0 to \(count - 1))."
        case .unsupportedModelFile(let name):
            "\(name) is not a Core ML model. Pass the .mlpackage made by Tools/ModelConversion, a .mlmodel, or a compiled .mlmodelc."
        case .studyCouldNotBeLoaded(let text), .modelNotSupported(let text), .studyNotSupported(let text),
             .segmentationFailed(let text):
            text
        case .structureNotFound(let structure):
            "The model found no \(structure.name) in this study."
        case .noStructuresForCombinedSurface:
            "A combined surface needs at least one structure that the model found."
        case .surfaceTooSmall(.combined):
            "The model labelled only small fragments of the chosen structures; none is large enough to form a combined surface."
        case .surfaceTooSmall(let target):
            "The model labelled only small fragments of the \(target); none is large enough to form a surface."
        case .notEnoughMemory(let target, let style, let deviceLimitReached):
            Self.notEnoughMemoryDescription(target, style: style, deviceLimitReached: deviceLimitReached)
        case .surfaceBuildFailed(let target, let reason):
            "The \(target) surface could not be built. \(reason)"
        case .outputExists(let name):
            "\(name) already exists. Choose another file name or folder."
        }
    }

    /// Says which limit was reached and gives advice that can work for it.
    /// A combined surface can be split up; a single Smooth surface can be
    /// built as Exact voxels instead, which needs less memory. Closing other
    /// apps is suggested only where it can free memory for this build: on
    /// iPhone and iPad the build's memory is the app's own allowance, which
    /// other apps do not change.
    private static func notEnoughMemoryDescription(
        _ target: SurfaceBuildTarget, style: SurfaceStyle, deviceLimitReached: Bool
    ) -> String {
        let smaller: String = switch (target, style) {
        case (.combined, _): " Combine fewer structures, or build each structure as its own surface."
        case (.structure, .smooth): " Exact voxels surfaces need less memory than Smooth ones."
        case (.structure, .exactVoxels): ""
        }
        if deviceLimitReached {
            return "The \(target) surface needs more memory than one surface build may use on this device "
                + "(one eighth of its RAM, at most 16 GiB), so closing other apps will not help.\(smaller)"
        }
        #if os(iOS) && !targetEnvironment(simulator)
        return "The app has too little memory available right now to build the \(target) surface; "
            + "closing other apps does not give it more.\(smaller)"
        #else
        return "There is not enough free memory right now to build the \(target) surface. "
            + "Close other apps and try again.\(smaller)"
        #endif
    }
}

// MARK: - Loading DICOM

/// One series found in a DICOM folder. It holds no patient identifiers, but
/// the series description is free text typed at the scanner, and folder and
/// file names are chosen by whoever exported the scan (some exports name
/// folders after the patient). Both can contain anything, so treat them as
/// private.
public struct DICOMSeriesSummary: Sendable, CustomStringConvertible {
    /// Pass this to `CBCTStudy.load(from:seriesIndex:progress:)`.
    public let index: Int
    public let seriesDescription: String
    public let modality: String
    public let frameCount: Int
    public let columns: Int
    public let rows: Int
    /// Distance between neighbouring slices in millimetres: the median gap
    /// between slice positions, or for a single slice its declared spacing
    /// or thickness. Nil when neither is known.
    public let sliceSpacing: Double?
    /// The folder holding the series, relative to the folder that was
    /// listed, with "/" between folder names (for example "pre-op/DICOM").
    /// Nil when the files sit directly in that folder or a single file was
    /// listed. Two scans with the same description and size are told apart
    /// by this.
    ///
    /// Folder names are chosen by whoever exported the scan, and some
    /// exports name folders after the patient: do not log or share this
    /// value. `description` leaves it out.
    public let folder: String?
    /// The file name when the whole series is one multi-frame file; nil for
    /// a series of single-slice files.
    ///
    /// Like `folder`, it can contain a patient's name: do not log or share
    /// it. `description` leaves it out.
    public let fileName: String?
    /// Image Type says DERIVED or LOCALIZER: a reformat, scout or capture.
    public let isDerivedOrLocalizer: Bool
    /// The series the loader would choose on its own.
    public let isPreferred: Bool

    /// One line, for example
    /// `1: CBCT, CT, 400 x 400 x 300, slice spacing 0.3 mm [preferred]`.
    /// It holds no folder or file name (see `location`); the series
    /// description can still be any text typed at the scanner.
    public var description: String {
        let name = seriesDescription.isEmpty ? "(no description)" : seriesDescription
        let spacing = sliceSpacing.map { ", slice spacing \(String(format: "%.3g", $0)) mm" } ?? ""
        let kind = isDerivedOrLocalizer ? ", derived" : ""
        let preferred = isPreferred ? " [preferred]" : ""
        return "\(index): \(name), \(modality), \(columns) x \(rows) x \(frameCount)\(spacing)\(kind)\(preferred)"
    }

    /// Where the series sits, relative to the folder that was listed: the
    /// folder, the multi-frame file name, or both joined by "/". Nil when
    /// the series' files sit directly in that folder. Private, like `folder`
    /// and `fileName`: show it only to the person who chose the folder, and
    /// only when `description` alone cannot tell two series apart.
    public var location: String? {
        switch (folder, fileName) {
        case let (folder?, file?): "\(folder)/\(file)"
        case let (folder?, nil): folder
        case let (nil, file?): file
        case (nil, nil): nil
        }
    }

    init(index: Int, candidate: DICOMSeriesCandidate) {
        self.index = index
        seriesDescription = candidate.seriesDescription
        modality = candidate.modality
        frameCount = candidate.frameCount
        columns = candidate.columns
        rows = candidate.rows
        sliceSpacing = candidate.sliceSpacing
        folder = candidate.relativeFolder
        fileName = candidate.sourceFileName
        isDerivedOrLocalizer = candidate.isDerivedOrLocalizer
        isPreferred = candidate.isPreferred
    }
}

/// A CBCT volume loaded from DICOM files.
///
/// A study holds every voxel of the scan in memory, along with the study's
/// identifiers. `print`, `dump`, string interpolation and the debugger's
/// summary show only its size and voxel spacing (see the extension at the
/// end of this file), never an identifier.
public struct CBCTStudy: Sendable {
    let volume: DICOMVolume

    public var columns: Int { volume.columns }
    public var rows: Int { volume.rows }
    public var slices: Int { volume.slices }
    /// Voxel size in millimetres along columns, rows and slices.
    public var voxelSpacing: (column: Double, row: Double, slice: Double) {
        (volume.info.spacing.column, volume.info.spacing.row, volume.info.spacing.slice)
    }
    /// The words the sidecar uses for the STL coordinates. The loader
    /// requires Image Position (Patient) on every image, so for a loaded
    /// study this is always "DICOM patient LPS millimeters".
    public var coordinateSystem: String { SurfaceExportFrame.coordinateSystem(volume: volume) }
    /// Files in the folder that look like image slices but could not be
    /// read or decoded: no permission to read them, empty, cut short, or
    /// damaged. DICOM objects that are not slices (dose and structured reports,
    /// key-object notes, presentation states, documents, colour pictures,
    /// secondary captures such as screenshots, and complete images without
    /// slice position and orientation) and files of other series that read
    /// correctly are not counted. When
    /// this is not zero, check the surfaces with extra care: slices missing
    /// at either end of a stack shorten the volume without an error.
    public var unreadableFileCount: Int { volume.info.unreadableImageFileCount }

    init(volume: DICOMVolume) {
        self.volume = volume
    }

    /// Lists the series in a folder (or a single multi-frame file) that can
    /// form a volume (at least three frames), without decoding pixels.
    ///
    /// Errors: `DentalSurfaceKitError.studyCouldNotBeLoaded` when the folder
    /// or file cannot be read as DICOM (the text says what is wrong and what
    /// to try), and `CancellationError` for a cancelled task.
    public static func listSeries(in url: URL) throws -> [DICOMSeriesSummary] {
        do {
            let request = try DICOMSeriesLoader.inspect(sourceURL: url)
            return request.candidates.enumerated().map { DICOMSeriesSummary(index: $0.offset, candidate: $0.element) }
        } catch {
            throw publicLoadError(error)
        }
    }

    /// The public error for a failed load: the loader's cancellation becomes
    /// `CancellationError`, the package's own errors pass through, and any
    /// other failure becomes `studyCouldNotBeLoaded` with its message
    /// unchanged.
    static func publicLoadError(_ error: Error) -> Error {
        switch error {
        case DICOMLoadError.loadCancelled: CancellationError()
        case is CancellationError, is DentalSurfaceKitError: error
        default: DentalSurfaceKitError.studyCouldNotBeLoaded(error.localizedDescription)
        }
    }

    /// Loads a CBCT series from a folder of DICOM files or one multi-frame
    /// file. When the folder holds several volume-sized series and
    /// `seriesIndex` is nil, this throws
    /// `DentalSurfaceKitError.seriesSelectionRequired` listing them.
    ///
    /// Errors: `DentalSurfaceKitError.seriesSelectionRequired`,
    /// `.seriesIndexOutOfRange` (an index that is not one of the folder's
    /// series), `.studyCouldNotBeLoaded` for anything else (no DICOM files,
    /// an unreadable or inconsistent series, an unsupported compression; the
    /// text says what is wrong and what to try), and `CancellationError` for
    /// a cancelled task.
    public static func load(
        from url: URL,
        seriesIndex: Int? = nil,
        progress: (@Sendable (String) -> Void)? = nil
    ) throws -> CBCTStudy {
        do {
            return try loadVolume(from: url, seriesIndex: seriesIndex, progress: progress)
        } catch {
            throw publicLoadError(error)
        }
    }

    private static func loadVolume(
        from url: URL,
        seriesIndex: Int? = nil,
        progress: (@Sendable (String) -> Void)? = nil
    ) throws -> CBCTStudy {
        var handler: DICOMSeriesLoader.ProgressHandler?
        if let progress {
            handler = { stage in
                switch stage {
                case .scanning(let count):
                    progress("Scanning DICOM files (\(count) inspected)")
                case .decoding(let fraction):
                    progress("Decoding slices (\(Int((fraction * 100).rounded()))%)")
                }
            }
        }
        if let seriesIndex {
            let request = try DICOMSeriesLoader.inspect(sourceURL: url, progress: handler)
            guard request.candidates.indices.contains(seriesIndex) else {
                throw DentalSurfaceKitError.seriesIndexOutOfRange(seriesIndex, seriesCount: request.candidates.count)
            }
            return CBCTStudy(volume: try DICOMSeriesLoader.load(request, selecting: seriesIndex, progress: handler))
        }
        do {
            return CBCTStudy(volume: try DICOMSeriesLoader.load(sourceURL: url, progress: handler))
        } catch DICOMLoadError.seriesSelectionRequired(let request) {
            throw DentalSurfaceKitError.seriesSelectionRequired(
                request.candidates.enumerated().map { DICOMSeriesSummary(index: $0.offset, candidate: $0.element) }
            )
        }
    }
}

// MARK: - Segmentation

/// Runs the DentalSegmentator Core ML model on a study.
///
/// Make the model with `Tools/ModelConversion/convert_dentalsegmentator.py`.
/// The model is checked against the expected inputs, outputs and provenance
/// metadata before any study is segmented. Segmentation needs a Mac or a
/// physical iPhone or iPad; the iOS Simulator cannot run this 3D model.
public final class DentalSegmenter: Sendable {
    let engine: DentalSegmentatorEngine
    /// The temporary files loading made: the compiled copy of a
    /// `.mlpackage` or `.mlmodel` (in a `DentalSurfaceKit-<process ID>-<UUID>` folder of
    /// the temporary directory) and the empty folders Core ML leaves.
    /// Removed when the segmenter is released.
    private let temporaryFiles: TemporaryModelFiles.Token

    private init(engine: DentalSegmentatorEngine, temporaryFiles: TemporaryModelFiles.Token) {
        self.engine = engine
        self.temporaryFiles = temporaryFiles
    }

    deinit {
        TemporaryModelFiles.remove(temporaryFiles)
    }

    /// The model file extensions `load(modelAt:)` accepts, in lower case.
    package static let modelFileExtensions = ["mlpackage", "mlmodel", "mlmodelc"]

    /// Loads and checks the model at `url`: a `.mlpackage` or `.mlmodel`
    /// (compiled into a temporary folder of its own first, which is removed
    /// when the segmenter is released or when loading fails) or a compiled
    /// `.mlmodelc`. Nothing is cached between loads.
    ///
    /// Errors:
    /// - `DentalSurfaceKitError.unsupportedModelFile`: the extension is not
    ///   `.mlpackage`, `.mlmodel` or `.mlmodelc` (in any letter case); thrown
    ///   before anything is read.
    /// - `.modelNotSupported`: Core ML cannot read the file as a model
    ///   (damaged, cut short, or not a model), or it is a model but not the
    ///   expected DentalSegmentator model.
    /// - `.segmentationFailed`: Core ML could not load the model on this
    ///   device, or the compiled model could not be stored (a full disk).
    /// - `CancellationError`: the task was cancelled.
    ///
    /// Core ML ends the whole process, without an error, on some damaged
    /// `.mlpackage` folders (for example a `Manifest.json` without its
    /// format version); this cannot be caught.
    public static func load(modelAt url: URL) async throws -> DentalSegmenter {
        let compiled: URL
        let temporaryFiles: TemporaryModelFiles.Token
        switch url.pathExtension.lowercased() {
        case "mlmodelc":
            compiled = url
            temporaryFiles = TemporaryModelFiles.makeToken()
        case "mlpackage", "mlmodel":
            (temporaryFiles, compiled) = try await compile(url)
        default:
            throw DentalSurfaceKitError.unsupportedModelFile(url.lastPathComponent)
        }
        // Released (and its temporary files removed) if loading fails.
        let segmenter = DentalSegmenter(
            engine: DentalSegmentatorEngine(modelURL: compiled),
            temporaryFiles: temporaryFiles
        )
        do {
            try await TemporaryModelFiles.noteEmptyFolders(for: temporaryFiles) {
                try await segmenter.engine.prepareModel()
            }
        } catch {
            throw DentalSurfaceKitError.segmentation(error)
        }
        return segmenter
    }

    /// Compiles a `.mlpackage` or `.mlmodel` and moves Core ML's compiled
    /// copy into a temporary folder the package owns.
    private static func compile(_ url: URL) async throws -> (TemporaryModelFiles.Token, URL) {
        let (token, folder): (TemporaryModelFiles.Token, URL)
        do {
            (token, folder) = try TemporaryModelFiles.makeFolder()
        } catch {
            throw DentalSurfaceKitError.segmentationFailed(
                "The model could not be compiled: no temporary folder could be made for it (\(error.localizedDescription))."
            )
        }
        var source = url
        do {
            let byCoreML = try await TemporaryModelFiles.compile(url, in: folder, for: token) { link in
                source = link
                return try await MLModel.compileModel(at: link)
            }
            let compiled = folder.appendingPathComponent(byCoreML.lastPathComponent, isDirectory: true)
            do {
                try FileManager.default.moveItem(at: byCoreML, to: compiled)
            } catch {
                try? FileManager.default.removeItem(at: byCoreML)
                throw DentalSurfaceKitError.segmentationFailed(
                    "The compiled model could not be stored in the temporary folder: \(error.localizedDescription)"
                )
            }
            try Task.checkCancellation()
            return (token, compiled)
        } catch {
            TemporaryModelFiles.remove(token)
            throw compileError(error, modelName: url.lastPathComponent, compiled: source, given: url)
        }
    }

    /// The public error for a failed compile. Core ML's own errors mean the
    /// file is not a model it can read; file-system errors (a full disk, a
    /// temporary folder that cannot be written) are not about the model.
    ///
    /// Core ML's message names the file it compiled: for a `.mlpackage`, a
    /// link in the temporary folder (`compiled`). The message names the
    /// model the caller gave (`given`) instead, since the link is removed.
    private static func compileError(_ error: Error, modelName: String, compiled: URL, given: URL) -> Error {
        if error is CancellationError || error is DentalSurfaceKitError { return error }
        let description = error.localizedDescription
            .replacingOccurrences(of: compiled.absoluteString, with: given.absoluteString)
            .replacingOccurrences(of: compiled.path, with: given.path)
        let domain = (error as NSError).domain
        if domain == NSCocoaErrorDomain || domain == NSPOSIXErrorDomain {
            return DentalSurfaceKitError.segmentationFailed(
                "The model could not be compiled: \(description)"
            )
        }
        return DentalSurfaceKitError.modelNotSupported(
            "Core ML could not read \(modelName) as a model: \(description) The file may be damaged "
                + "or cut short. Make it again with Tools/ModelConversion/convert_dentalsegmentator.py."
        )
    }

    /// Frees the loaded model and the last segmentation the segmenter keeps.
    /// The next `segment(_:progress:)` call loads the model again.
    ///
    /// It does not free the scan's voxels: each `CBCTStudy`, and each
    /// `DentalSegmentationResult` made from it, holds them until it is
    /// released.
    public func releaseMemory() async {
        await engine.releaseMemory()
    }

    /// Segments the whole field of view: upper jaw and skull, lower jaw,
    /// upper and lower teeth, and the mandibular canals, from one prediction.
    ///
    /// The segmenter keeps the latest result, so segmenting the same study
    /// again returns it at once; it holds that memory until the next study
    /// is segmented or `releaseMemory()` is called.
    ///
    /// Errors are `DentalSurfaceKitError.studyNotSupported`,
    /// `.modelNotSupported` or `.segmentationFailed`; a cancelled task stops
    /// the segmentation with `CancellationError`.
    public func segment(
        _ study: CBCTStudy,
        progress: (@Sendable (String) -> Void)? = nil
    ) async throws -> DentalSegmentationResult {
        do {
            let segmentation = try await engine.segmentation(
                volume: study.volume,
                progress: progress,
                isCancelled: { Task.isCancelled }
            )
            try Task.checkCancellation()
            return try DentalSegmentationResult(study: study, segmentation: segmentation)
        } catch {
            throw DentalSurfaceKitError.segmentation(error)
        }
    }
}

/// The labels DentalSegmentator predicted for one study, ready to turn into
/// surfaces.
///
/// A result keeps its whole study alive, with every voxel of the scan,
/// because the surfaces are built on the scan's own grid. That memory is
/// freed only when the result (and every other copy of the study) is
/// released; `DentalSegmenter.releaseMemory()` does not free it. Surfaces
/// keep neither the study nor the result.
///
/// `print`, `dump` and string interpolation show only the scan's size and
/// the structures found, never a study identifier.
public struct DentalSegmentationResult: Sendable {
    let study: CBCTStudy
    let segmentation: DentalSegmentation
    let mapping: DentalSourceLabelMapping
    /// The study's own air level for the Smooth surface's air guard; nil
    /// turns the guard off, as in the app when no histogram is available.
    let airThreshold: Double?

    init(study: CBCTStudy, segmentation: DentalSegmentation) throws {
        self.study = study
        self.segmentation = segmentation
        mapping = try DentalSourceLabelMapping(segmentationGeometry: segmentation.geometry, volume: study.volume)
        // The app's study histogram: every second voxel along each axis.
        airThreshold = VolumeHistogram.make(volume: study.volume, shouldCancel: { false })?
            .airThreshold(info: study.volume.info)
    }

    /// The structures with at least one labelled voxel.
    public var structuresFound: [DentalStructure] {
        DentalStructure.allCases.filter { $0.segment.isPresent(in: segmentation) }
    }

    /// Labelled voxels of `structure` on the model's grid (about 0.3 x 0.43 x
    /// 0.43 mm per voxel).
    public func modelVoxelCount(of structure: DentalStructure) -> Int {
        structure.segment.rawLabels.reduce(0) { total, raw in
            total + (DentalAnatomyLabel(rawValue: raw).map { segmentation.voxelCount(for: $0) } ?? 0)
        }
    }

    /// Builds one structure's surface with the steps and settings described
    /// in docs/METHODS.md.
    ///
    /// Errors:
    /// - `DentalSurfaceKitError.structureNotFound`: the model labelled none
    ///   of `structure` (check `structuresFound` first).
    /// - `.surfaceTooSmall`: only fragments too small for a surface.
    /// - `.notEnoughMemory`: the build would not fit in the memory one
    ///   surface build may use.
    /// - `.surfaceBuildFailed`: any other failure, with the reason.
    /// - `CancellationError`: the task was cancelled.
    public func surface(for structure: DentalStructure, style: SurfaceStyle = .smooth) throws -> DentalSurface {
        let segment = structure.segment
        guard segment.isPresent(in: segmentation) else { throw DentalSurfaceKitError.structureNotFound(structure) }
        let (budget, deviceLimitReached) = try Self.workingBytes(for: .structure(structure), style: style)
        let volume = study.volume
        do {
            // The builders check for cancellation on their worker threads,
            // where `Task.isCancelled` is always false; this hands them a
            // check that reads the calling task instead.
            return try withCallerCancellation({ false }) { isCancelled in
                switch style {
                case .smooth:
                    // A jaw reads its own-arch teeth (and the mandible its canal)
                    // to seal sockets and marrow.
                    let helpers = DentalSmoothSurfaceBuilder.requiredHelperSegments(for: segment)
                    let masks = try mapping.makeMasks(
                        for: [segment] + helpers, segmentation: segmentation, isCancelled: isCancelled
                    )
                    let built = try DentalSmoothSurfaceBuilder.makeMesh(
                        for: segment,
                        masks: masks,
                        segmentationGeometry: segmentation.geometry,
                        segmentation: segmentation,
                        volume: volume,
                        airThreshold: airThreshold,
                        maximumWorkingBytes: budget,
                        isCancelled: isCancelled
                    )
                    return DentalSurface(
                        mesh: built.mesh, smoothReport: built.report, style: style, structures: [structure],
                        sourceVoxelCounts: [structure: masks[segment]?.count ?? 0], volume: volume
                    )
                case .exactVoxels:
                    let mask = try mapping.makeMask(for: segment, segmentation: segmentation, isCancelled: isCancelled)
                    let mesh = try DentalSegmentSurfaceBuilder.makeMesh(
                        for: segment,
                        mask: mask,
                        volume: volume,
                        maximumWorkingBytes: budget,
                        isCancelled: isCancelled
                    )
                    return DentalSurface(
                        mesh: mesh, smoothReport: nil, style: style, structures: [structure],
                        sourceVoxelCounts: [structure: mask.count], volume: volume
                    )
                }
            }
        } catch {
            throw Self.publicError(error, building: .structure(structure), style: style, deviceLimitReached: deviceLimitReached)
        }
    }

    /// One Smooth surface for several structures, written as a single STL.
    /// A jaw and its teeth fuse; structures of the two arches are prepared
    /// separately, so they stay separate solids unless they touch.
    ///
    /// Errors:
    /// - `DentalSurfaceKitError.noStructuresForCombinedSurface`: `structures`
    ///   is empty.
    /// - `.structureNotFound`: the model labelled none of one of them.
    /// - `.surfaceTooSmall`, `.notEnoughMemory`, `.surfaceBuildFailed`: as
    ///   for `surface(for:style:)`, with target `.combined`.
    /// - `CancellationError`: the task was cancelled.
    public func combinedSurface(for structures: [DentalStructure]) throws -> DentalSurface {
        let selected = DentalStructure.allCases.filter(structures.contains)
        guard !selected.isEmpty else { throw DentalSurfaceKitError.noStructuresForCombinedSurface }
        for structure in selected where !structure.segment.isPresent(in: segmentation) {
            throw DentalSurfaceKitError.structureNotFound(structure)
        }
        let segments = selected.map(\.segment)
        let (budget, deviceLimitReached) = try Self.workingBytes(for: .combined(selected), style: .smooth)
        do {
            // See `surface(for:style:)`.
            return try withCallerCancellation({ false }) { isCancelled in
                let helpers = DentalSmoothSurfaceBuilder.requiredHelperSegments(forCombined: segments)
                let masks = try mapping.makeMasks(
                    for: segments + helpers, segmentation: segmentation, isCancelled: isCancelled
                )
                let built = try DentalSmoothSurfaceBuilder.makeCombinedMesh(
                    segments: segments,
                    masks: masks,
                    segmentationGeometry: segmentation.geometry,
                    segmentation: segmentation,
                    volume: study.volume,
                    airThreshold: airThreshold,
                    maximumWorkingBytes: budget,
                    isCancelled: isCancelled
                )
                var counts: [DentalStructure: Int] = [:]
                for structure in selected { counts[structure] = masks[structure.segment]?.count ?? 0 }
                return DentalSurface(
                    mesh: built.mesh, smoothReport: built.report, style: .smooth, structures: selected,
                    sourceVoxelCounts: counts, volume: study.volume
                )
            }
        } catch {
            throw Self.publicError(error, building: .combined(selected), style: .smooth, deviceLimitReached: deviceLimitReached)
        }
    }

    /// The package's own error for a failed build, so callers only ever see
    /// `DentalSurfaceKitError` or `CancellationError`. Memory and size
    /// failures get their own cases; any other failure (an internal check, a
    /// full disk for a large temporary field) becomes `surfaceBuildFailed`.
    private static func publicError(
        _ error: Error, building target: SurfaceBuildTarget, style: SurfaceStyle, deviceLimitReached: Bool
    ) -> Error {
        switch error {
        case is CancellationError, is DentalSurfaceKitError:
            error
        case SkullMeshBuildError.tooComplex:
            DentalSurfaceKitError.notEnoughMemory(target, style: style, deviceLimitReached: deviceLimitReached)
        case SkullMeshBuildError.emptySurface:
            DentalSurfaceKitError.surfaceTooSmall(target)
        default:
            DentalSurfaceKitError.surfaceBuildFailed(target, reason: error.localizedDescription)
        }
    }

    /// The memory one surface build may use: the free memory that
    /// `SurfaceResourceBudget` estimates right now, capped at one eighth of
    /// RAM (at most 16 GiB). For Smooth surfaces it decides whether a build
    /// fits and whether simplification runs in parallel, never the surface
    /// itself. For Exact voxels it can also choose a coarser fallback
    /// sampling, which the sidecar records. `deviceLimitReached` is true
    /// when the cap, not the free memory, set the budget.
    static func workingBytes(
        for target: SurfaceBuildTarget, style: SurfaceStyle
    ) throws -> (bytes: Int, deviceLimitReached: Bool) {
        let mebibyte = UInt64(1_024 * 1_024)
        let cacheLimit = Int(min(ProcessInfo.processInfo.physicalMemory / 8, 16_384 * mebibyte))
        let available = max(SurfaceResourceBudget.capture().workingBytes, 0)
        let bytes = min(cacheLimit, available)
        guard bytes > 0 else { throw DentalSurfaceKitError.notEnoughMemory(target, style: style, deviceLimitReached: false) }
        return (bytes, available >= cacheLimit)
    }
}

// MARK: - Surfaces and files

/// A triangle surface built from one or more structures.
///
/// The mesh is held by reference. Its bounds are SIMD vectors, and an Xcode
/// optimizer defect could corrupt memory when such values sit in an async
/// function across an `await`; a reference keeps them out of async frames,
/// so a surface is safe to keep and pass around in async code.
public struct DentalSurface: Sendable {
    private final class MeshStorage: Sendable {
        let mesh: SkullMesh
        init(_ mesh: SkullMesh) { self.mesh = mesh }
    }

    private let storage: MeshStorage
    var mesh: SkullMesh { storage.mesh }
    let smoothReport: DentalSmoothSurfaceReport?
    public let style: SurfaceStyle
    public let structures: [DentalStructure]
    /// Source-grid voxels of each structure's mask before surface building.
    public let sourceVoxelCounts: [DentalStructure: Int]
    /// Maps the mesh's scene-frame vertices to DICOM patient millimetres.
    /// Kept instead of the volume, so a surface never holds the scan's voxels.
    let patientTransform: @Sendable (SIMD3<Float>) -> SIMD3<Float>
    /// The words the sidecar uses for the STL coordinates.
    let coordinateSystem: String

    init(
        mesh: SkullMesh, smoothReport: DentalSmoothSurfaceReport?, style: SurfaceStyle,
        structures: [DentalStructure], sourceVoxelCounts: [DentalStructure: Int], volume: DICOMVolume
    ) {
        storage = MeshStorage(mesh)
        self.smoothReport = smoothReport
        self.style = style
        self.structures = structures
        self.sourceVoxelCounts = sourceVoxelCounts
        patientTransform = SurfaceExportFrame.patientVertexTransform(volume: volume)
        coordinateSystem = SurfaceExportFrame.coordinateSystem(volume: volume)
    }

    public var triangleCount: Int { mesh.triangleCount }

    /// Smooth surfaces: closed, manifold, no pinched vertices and positive
    /// volume. Nil for Exact voxels surfaces, which are not checked.
    public var isPrintReady: Bool? { smoothReport?.isPrintReady }

    /// A readable name: the structure's title, or the titles joined by commas.
    public var title: String { structures.map(\.title).joined(separator: ", ") }

    /// Writes a binary STL in DICOM patient (LPS) millimetres, so it lines up
    /// with the source study in other DICOM-based software. The file appears
    /// complete or not at all: it is written to a hidden
    /// `.<name>.<UUID>.partial` file beside `url` and then renamed.
    ///
    /// Write the sidecar first (`writeSidecar(to:)`), so an STL never exists
    /// without the record that says it is unreviewed.
    ///
    /// Errors: `DentalSurfaceKitError.outputExists` when a file is already
    /// at `url`; `POSIXError(.EEXIST)` when one appears there during the
    /// write; another `POSIXError` when the file cannot be created, written
    /// or renamed (no permission, a full disk); an error whose
    /// `localizedDescription` says the geometry is invalid; and
    /// `CancellationError` for a cancelled task.
    public func writeSTL(to url: URL) throws {
        guard !FileManager.default.fileExists(atPath: url.path) else {
            throw DentalSurfaceKitError.outputExists(url.lastPathComponent)
        }
        let what = structures.count > 2 ? "combined" : structures.map(\.rawValue).joined(separator: "+")
        let header = "Not reviewed - DentalSurfaceKit - \(what)"
        try STLExporter.writeBinary(
            for: mesh,
            title: header,
            to: url,
            vertexTransform: patientTransform,
            isCancelled: { Task.isCancelled }
        )
    }

    /// The JSON sidecar: how the surface was made, which model made the
    /// labels and under which license, and that nobody has reviewed it.
    /// It holds no patient or study identifiers and no file paths.
    ///
    /// Errors: only an `EncodingError`, which cannot happen for the values a
    /// surface holds.
    public func sidecarJSON(generatedAt: Date = Date()) throws -> Data {
        try SurfaceExportManifest(surface: self, generatedAt: generatedAt).jsonData()
    }

    /// Writes `sidecarJSON()` to `url`.
    ///
    /// Errors: `DentalSurfaceKitError.outputExists` when a file is already
    /// at `url`, and Foundation's file-writing error (a `CocoaError`) when
    /// the file cannot be written or appears during the write.
    public func writeSidecar(to url: URL, generatedAt: Date = Date()) throws {
        guard !FileManager.default.fileExists(atPath: url.path) else {
            throw DentalSurfaceKitError.outputExists(url.lastPathComponent)
        }
        try sidecarJSON(generatedAt: generatedAt).write(to: url, options: .withoutOverwriting)
    }
}

extension DentalSurface {
    /// For a Smooth surface that is not print-ready, the sidecar fields that
    /// say why, each with its value and the value it should have, such as
    /// "smoothSurface.pinchedVertexCount is 3 (should be 0)". Empty for a
    /// print-ready surface and for Exact voxels surfaces.
    package var printReadinessProblems: [String] {
        guard let report = smoothReport else { return [] }
        var problems: [String] = []
        if !report.closedManifold { problems.append("smoothSurface.closedManifold is false (should be true)") }
        if report.pinchedVertexCount != 0 {
            problems.append("smoothSurface.pinchedVertexCount is \(report.pinchedVertexCount) (should be 0)")
        }
        if !(report.volumeCubicMillimetres > 0) {
            problems.append("smoothSurface.volumeCubicMillimetres is \(report.volumeCubicMillimetres) (should be above 0)")
        }
        return problems
    }
}

// MARK: - Descriptions

// Swift's default `print`, `dump` and debugger output list every stored
// property, including internal ones such as the study and series UIDs, the
// series description and the scan's position. These show only sizes,
// spacing and counts, so a printed value can be shared safely.

extension CBCTStudy: CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    public var description: String {
        let spacing = voxelSpacing
        return "CBCTStudy(\(columns) x \(rows) x \(slices) voxels at "
            + "\(Self.millimetres(spacing.column)) x \(Self.millimetres(spacing.row)) x \(Self.millimetres(spacing.slice)) mm)"
    }

    public var debugDescription: String { description }

    public var customMirror: Mirror {
        let spacing = voxelSpacing
        return Mirror(self, children: [
            "columns": columns, "rows": rows, "slices": slices,
            "voxelSpacing": "\(Self.millimetres(spacing.column)) x \(Self.millimetres(spacing.row)) x \(Self.millimetres(spacing.slice)) mm",
            "unreadableFileCount": unreadableFileCount,
        ], displayStyle: .struct)
    }

    static func millimetres(_ value: Double) -> String { String(format: "%.3g", value) }
}

extension DentalSegmentationResult: CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    public var description: String {
        let found = structuresFound.map(\.rawValue).joined(separator: ", ")
        return "DentalSegmentationResult(\(study.columns) x \(study.rows) x \(study.slices) voxels, found: "
            + (found.isEmpty ? "nothing" : found) + ")"
    }

    public var debugDescription: String { description }

    public var customMirror: Mirror {
        Mirror(self, children: [
            "study": study,
            "structuresFound": structuresFound.map(\.rawValue),
            "modelVoxelCounts": structuresFound.map { "\($0.rawValue): \(modelVoxelCount(of: $0))" },
        ], displayStyle: .struct)
    }
}

extension DentalSurface: CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    public var description: String {
        let check = isPrintReady.map { $0 ? ", print-ready" : ", not print-ready" } ?? ""
        return "DentalSurface(\(structures.map(\.rawValue).joined(separator: "+")), \(style.rawValue), "
            + "\(triangleCount) triangles\(check))"
    }

    public var debugDescription: String { description }

    public var customMirror: Mirror {
        Mirror(self, children: [
            "structures": structures.map(\.rawValue),
            "style": style.rawValue,
            "triangleCount": triangleCount,
            "isPrintReady": isPrintReady as Any,
            "sourceVoxelCounts": structures.map { "\($0.rawValue): \(sourceVoxelCounts[$0] ?? 0)" },
        ], displayStyle: .struct)
    }
}

extension DentalSegmenter: CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    // The segmenter keeps its latest study and result, and the model's path.
    public var description: String { "DentalSegmenter" }
    public var debugDescription: String { description }
    public var customMirror: Mirror { Mirror(self, children: [], displayStyle: .class) }
}
