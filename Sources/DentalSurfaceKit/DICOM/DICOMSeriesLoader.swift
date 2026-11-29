// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// A cancellation flag shared with the Dispatch workers that inspect and
/// decode DICOM files.
///
/// Those workers run outside the calling Swift task, so `Task.isCancelled`
/// is false on them. The calling thread, however, runs some of the
/// `concurrentPerform` iterations itself and checks this flag before every
/// file. When it finds its task cancelled, it sets the flag, and every
/// other worker stops at its next check. A caller holding the object can
/// also call `cancel()` directly.
final class DICOMLoadCancellation: @unchecked Sendable {
    private let lock = NSLock()
    private var cancellationRequested = false

    var isCancellationRequested: Bool {
        // `Task.isCancelled` is true only on the thread running the cancelled
        // task; recording it here passes the request to the other workers.
        if Task.isCancelled { cancel() }
        lock.lock()
        defer { lock.unlock() }
        return cancellationRequested
    }

    func cancel() {
        lock.lock()
        cancellationRequested = true
        lock.unlock()
    }

    func throwIfCancellationRequested() throws {
        if isCancellationRequested {
            throw DICOMLoadError.loadCancelled
        }
    }
}

enum DICOMSeriesLoader {
    /// Coarse stages reported while a study opens, so a caller can say what
    /// is happening.
    enum Stage: Sendable {
        case scanning(filesInspected: Int)
        case decoding(fraction: Double)
    }

    typealias ProgressHandler = @Sendable (Stage) -> Void

    /// Fewest frames an original series needs to win over derived volumes.
    static let minimumOriginalVolumeFrames = 3

    /// Vendor exports often place reformats (DERIVED), scouts (LOCALIZER) and
    /// secondary captures beside the original axial scan, and a reformat can
    /// have more slices than the scan. Original series with at least
    /// `minimumOriginalVolumeFrames` frames and a quarter of the largest
    /// series' frames rank first, then everything else; each group by frame
    /// count, ties by the lower key. `load(sourceURL:)` asks the caller to
    /// choose whenever two series could form a volume, so the series decoded
    /// is the first-ranked one or the caller's choice.
    static func rankedSeries(_ groups: [[DICOMFileMetadata]]) -> [[DICOMFileMetadata]] {
        let largestCount = groups.map(\.count).max() ?? 0
        let originalMinimum = minimumCandidateFrames(largestCount: largestCount)
        func isPreferredOriginal(_ group: [DICOMFileMetadata]) -> Bool {
            group.count >= originalMinimum && !group.contains(where: \.isDerivedOrLocalizer)
        }
        return groups.filter { !$0.isEmpty }.sorted { a, b in
            let preferredA = isPreferredOriginal(a), preferredB = isPreferredOriginal(b)
            if preferredA != preferredB { return preferredA }
            if a.count != b.count { return a.count > b.count }
            return (a.first?.seriesGroupingKey ?? "") < (b.first?.seriesGroupingKey ?? "")
        }
    }

    private static func minimumCandidateFrames(largestCount: Int) -> Int {
        // Round up: three frames are a quarter of twelve, but do not qualify
        // against thirteen to fifteen. Divide first to avoid integer overflow.
        max(minimumOriginalVolumeFrames, largestCount / 4 + (largestCount.isMultiple(of: 4) ? 0 : 1))
    }

    static func load(
        folderURL: URL,
        progress: ProgressHandler? = nil,
        cancellation: DICOMLoadCancellation = DICOMLoadCancellation()
    ) throws -> DICOMVolume {
        try load(sourceURL: folderURL, progress: progress, cancellation: cancellation)
    }

    /// A file grants access only to that object; never scan its parent folder.
    /// Multi-frame objects supply the whole stack through their frame metadata.
    /// A folder with more than one volume-sized series throws
    /// `DICOMLoadError.seriesSelectionRequired`; the caller shows its
    /// candidates and resumes with `load(_:selecting:progress:cancellation:)`.
    static func load(
        sourceURL: URL,
        progress: ProgressHandler? = nil,
        cancellation: DICOMLoadCancellation = DICOMLoadCancellation()
    ) throws -> DICOMVolume {
        try coordinated(sourceURL) { url in
            let inspection = try inspectSeries(sourceURL: url, progress: progress, cancellation: cancellation)
            if inspection.plausibleCandidateCount > 1 {
                throw DICOMLoadError.seriesSelectionRequired(DICOMSeriesSelectionRequest(inspection: inspection))
            }
            return try decodeSeries(inspection, selecting: nil, progress: progress, cancellation: cancellation)
        }
    }

    /// Lists the series in a folder without decoding any of them.
    static func inspect(
        sourceURL: URL,
        progress: ProgressHandler? = nil,
        cancellation: DICOMLoadCancellation = DICOMLoadCancellation()
    ) throws -> DICOMSeriesSelectionRequest {
        try coordinated(sourceURL) { url in
            DICOMSeriesSelectionRequest(inspection: try inspectSeries(sourceURL: url, progress: progress,
                                                                      cancellation: cancellation))
        }
    }

    /// Resumes an import with the caller's choice. The chosen series is
    /// opened on its own: a geometry failure is reported, not skipped.
    static func load(
        _ request: DICOMSeriesSelectionRequest,
        selecting index: Int,
        progress: ProgressHandler? = nil,
        cancellation: DICOMLoadCancellation = DICOMLoadCancellation()
    ) throws -> DICOMVolume {
        guard request.candidates.indices.contains(index) else { throw DICOMLoadError.noSupportedSeries }
        return try coordinated(request.sourceURL) { _ in
            try decodeSeries(request.inspection, selecting: index, progress: progress, cancellation: cancellation)
        }
    }

    private static func coordinated<Output>(
        _ sourceURL: URL, _ body: (URL) throws -> Output
    ) throws -> Output {
        #if os(iOS)
        // File providers may need to materialize or synchronize the source
        // folder or file. Read under coordination, using the provider's accessor URL.
        // The caller retains any security-scoped grant until decoding completes.
        let coordinator = NSFileCoordinator()
        var coordinationError: NSError?
        var result: Result<Output, Error>?
        coordinator.coordinate(readingItemAt: sourceURL, options: [], error: &coordinationError) { url in
            result = Result { try body(url) }
        }
        if let coordinationError { throw coordinationError }
        guard let result else { throw DICOMLoadError.folderCouldNotBeRead }
        return try result.get()
        #else
        return try body(sourceURL)
        #endif
    }

    /// Everything a folder scan learns before any pixel is decoded.
    struct SeriesInspection: Sendable {
        let sourceURL: URL
        /// Every series in the loader's order of preference, small ones
        /// included. Without a choice the first is decoded: `load(sourceURL:)`
        /// asks for one whenever another series could also form a volume.
        let ranked: [[DICOMFileMetadata]]
        /// The series offered to the caller: only those with enough frames
        /// to form a volume, in rank order.
        let candidates: [DICOMSeriesCandidate]
        /// `ranked` index of each candidate, so a caller's choice resolves to
        /// the series it names even when small series sit between them.
        let candidateRanks: [Int]
        /// Files that look like image slices but could not be read or
        /// decoded. Every one is counted, whichever series it might have
        /// belonged to: a file that cannot be read cannot be assigned to one.
        let unreadableImageFileCount: Int
        /// DICOM objects that are not slices (reports, notes, documents,
        /// colour pictures, secondary captures, images without slice
        /// geometry). They are not reported as a possible missing slice.
        let nonImageObjectCount: Int
        let inspectedFileCount: Int
        /// Series with enough frames to stand in for the preferred one;
        /// equals `candidates.count`.
        let plausibleCandidateCount: Int
    }

    private static func inspectSeries(
        sourceURL requestedURL: URL,
        progress: ProgressHandler?,
        cancellation: DICOMLoadCancellation
    ) throws -> SeriesInspection {
        try cancellation.throwIfCancellationRequested()
        let sourceURL = isSymbolicLink(requestedURL) ? requestedURL.resolvingSymlinksInPath() : requestedURL
        // A path that does not exist is not a malformed DICOM file. A link
        // whose target is gone resolves to a path that does not exist.
        guard FileManager.default.fileExists(atPath: sourceURL.path) else {
            throw DICOMLoadError.sourceNotFound
        }
        let isDirectory = (try? sourceURL.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
        if !isDirectory, sourceURL.lastPathComponent.uppercased() == "DICOMDIR" {
            throw DICOMLoadError.directoryIndexSelected
        }
        let listing = isDirectory
            ? try regularFileURLs(in: sourceURL, cancellation: cancellation)
            : FolderListing(files: [sourceURL], skippedLinkedFolderCount: 0)
        // Said when no image is found, so a folder of links to subfolders
        // does not look empty without a reason.
        let noImagesError = listing.skippedLinkedFolderCount > 0
            ? DICOMLoadError.noDICOMFilesLinkedFoldersSkipped : DICOMLoadError.noDICOMFiles
        guard !listing.files.isEmpty else { throw noImagesError }

        let inspection: InspectionResult
        if isDirectory {
            inspection = try inspectInParallel(listing.files, progress: progress, cancellation: cancellation)
        } else {
            let frames: [DICOMFileMetadata]
            do {
                frames = try DICOMParser.inspectFrames(url: sourceURL, cancellation: cancellation)
            } catch let error as DICOMLoadError {
                throw reported(error)
            }
            inspection = InspectionResult(candidates: frames,
                                          firstRelevantError: nil, unreadableImageFileCount: 0, nonImageObjectCount: 0)
        }
        guard !inspection.candidates.isEmpty else {
            throw inspection.firstRelevantError ?? noImagesError
        }

        let grouped = Dictionary(grouping: inspection.candidates, by: \.seriesGroupingKey)
        let ranked = rankedSeries(grouped.values.map(withoutDuplicateInstances))
        guard !ranked.isEmpty else { throw DICOMLoadError.noSupportedSeries }
        // Scouts and other series below the volume minimum are never offered,
        // so every listed series can form a volume.
        // Relative size is only a ranking heuristic. A parent folder may hold
        // an unrelated small-FOV CT beside a much larger scan; both must be
        // offered even when the smaller scan has fewer than a quarter as many
        // slices. Otherwise opening a broad folder silently chooses a study.
        let candidateRanks = ranked.indices.filter { ranked[$0].count >= minimumOriginalVolumeFrames }
        let candidates = candidateRanks.map { rank in
            candidate(for: ranked[rank], sourceURL: sourceURL, isPreferred: rank == 0)
        }
        return SeriesInspection(
            sourceURL: sourceURL, ranked: ranked, candidates: candidates, candidateRanks: candidateRanks,
            unreadableImageFileCount: inspection.unreadableImageFileCount,
            nonImageObjectCount: inspection.nonImageObjectCount,
            inspectedFileCount: Set(inspection.candidates.map(\.url)).count,
            plausibleCandidateCount: candidateRanks.count
        )
    }

    private static func candidate(
        for group: [DICOMFileMetadata], sourceURL: URL, isPreferred: Bool
    ) -> DICOMSeriesCandidate {
        var files = group
        sort(&files)
        let reference = files[0]
        let sourceFiles = Set(files.map(\.url))
        var sliceSpacing: Double?
        if files.count > 1, let normal = reference.orientation?.normal {
            let positions = files.compactMap { $0.imagePosition?.dot(normal) }
            let gaps = zip(positions.dropFirst(), positions).map { abs($0 - $1) }.sorted()
            if gaps.count == files.count - 1 { sliceSpacing = gaps[gaps.count / 2] }
        } else if let declared = reference.spacingBetweenSlices ?? Optional(reference.sliceThickness),
                  declared.isFinite, declared > 0 {
            sliceSpacing = declared
        }
        return DICOMSeriesCandidate(
            id: reference.seriesGroupingKey,
            seriesInstanceUID: reference.seriesInstanceUID,
            seriesDescription: reference.seriesDescription,
            modality: reference.modality,
            frameCount: files.count,
            columns: reference.columns, rows: reference.rows,
            sliceSpacing: sliceSpacing,
            isDerivedOrLocalizer: files.contains(where: \.isDerivedOrLocalizer),
            isPreferred: isPreferred,
            relativeFolder: relativeFolder(for: files, sourceURL: sourceURL),
            sourceFileName: sourceFiles.count == 1 ? reference.url.lastPathComponent : nil
        )
    }

    /// Location within the folder that was opened, useful when different
    /// studies use the same generic series description. Relative, so this
    /// field never holds an absolute path. The candidate's internal `id` can:
    /// without a Series UID, `seriesGroupingKey` names the object's file or
    /// its folder by path, so `id` is never output.
    private static func relativeFolder(for files: [DICOMFileMetadata], sourceURL: URL) -> String? {
        let folders = Set(files.map { $0.url.deletingLastPathComponent() })
        guard let first = folders.first else { return nil }
        let source = sourceURL.standardizedFileURL.pathComponents
        var common = first.standardizedFileURL.pathComponents
        for folder in folders.dropFirst() {
            let components = folder.standardizedFileURL.pathComponents
            common = Array(zip(common, components).prefix(while: { $0 == $1 }).map(\.0))
        }
        guard common.count > source.count, Array(common.prefix(source.count)) == source else { return nil }
        return common.dropFirst(source.count).joined(separator: "/")
    }

    private static func decodeSeries(
        _ inspection: SeriesInspection,
        selecting chosen: Int?,
        progress: ProgressHandler?,
        cancellation: DICOMLoadCancellation
    ) throws -> DICOMVolume {
        let ranked = inspection.ranked
        guard let largestCount = ranked.map(\.count).max() else { throw DICOMLoadError.noSupportedSeries }
        // A chosen series is tried alone; otherwise the top-ranked one is.
        // `load(sourceURL:)` asks for a choice whenever two series could form
        // a volume, so falling through to another volume-sized series after
        // a geometry failure is only a defensive guard. The first error is
        // reported if no series passes.
        let fallbackMinimum = minimumCandidateFrames(largestCount: largestCount)
        // `chosen` indexes `candidates`, not `ranked`.
        let chosenRank: Int?
        if let chosen {
            guard inspection.candidateRanks.indices.contains(chosen) else { throw DICOMLoadError.noSupportedSeries }
            chosenRank = inspection.candidateRanks[chosen]
        } else {
            chosenRank = nil
        }
        var firstError: Error?
        var accepted: (series: [DICOMFileMetadata], orientation: DICOMOrientation, sliceSpacing: Double)?
        for (rank, candidate) in ranked.enumerated()
        where chosenRank.map({ $0 == rank }) ?? (rank == 0 || candidate.count >= fallbackMinimum) {
            try cancellation.throwIfCancellationRequested()
            var series = candidate
            sort(&series)
            let reference = series[0]
            do {
                guard let orientation = reference.orientation else {
                    throw DICOMLoadError.inconsistentSeries(String(localized: "patient orientation is missing"))
                }
                try validateConsistency(of: series, against: reference)
                let sliceSpacing = try resolvedSliceSpacing(
                    for: series, fallback: reference, unreadableFileCount: inspection.unreadableImageFileCount)
                let extents = [Double(reference.columns) * reference.pixelSpacingColumn,
                               Double(reference.rows) * reference.pixelSpacingRow,
                               Double(series.count) * sliceSpacing]
                guard extents.allSatisfy({ Float($0).isFinite && Float($0) > 0 }),
                      [reference.pixelSpacingColumn, reference.pixelSpacingRow, sliceSpacing]
                        .allSatisfy({ Float($0).isFinite && Float($0) > 0 }) else {
                    throw DICOMLoadError.inconsistentSeries(String(localized: "physical geometry exceeds the supported numeric range"))
                }
                accepted = (series, orientation, sliceSpacing)
                break
            } catch DICOMLoadError.loadCancelled {
                throw DICOMLoadError.loadCancelled
            } catch {
                if firstError == nil { firstError = error }
            }
        }
        guard let accepted else { throw firstError ?? DICOMLoadError.noSupportedSeries }
        let selected = accepted.series
        let reference = selected[0]
        let orientation = accepted.orientation
        let sliceSpacing = accepted.sliceSpacing
        try cancellation.throwIfCancellationRequested()

        let (sliceVoxelCount, sliceOverflow) = reference.rows.multipliedReportingOverflow(
            by: reference.columns
        )
        let (totalVoxelCount, totalOverflow) = sliceVoxelCount.multipliedReportingOverflow(
            by: selected.count
        )
        guard !sliceOverflow,
              !totalOverflow,
              sliceVoxelCount > 0,
              totalVoxelCount > 0 else {
            throw DICOMLoadError.inconsistentSeries(String(localized: "empty slice geometry"))
        }

        let decoded = try decodeInParallel(
            selected,
            sliceVoxelCount: sliceVoxelCount,
            totalVoxelCount: totalVoxelCount,
            progress: progress,
            cancellation: cancellation
        )
        try cancellation.throwIfCancellationRequested()

        let bitsStored = min(max(reference.bitsStored, 1), 16)
        let signBias = reference.isSigned ? Double(1 << (bitsStored - 1)) : 0
        // Decoding biased signed values into an unsigned range, so modality
        // value is affine in the stored value for every supported encoding.
        // A zero or non-finite slope would collapse the whole volume to one
        // value and make the inverse map used by thresholding undefined.
        let valueSlope = reference.rescaleSlope.isFinite && reference.rescaleSlope != 0
            ? reference.rescaleSlope
            : 1
        let valueIntercept = (reference.rescaleIntercept.isFinite ? reference.rescaleIntercept : 0)
            - signBias * valueSlope

        let storedMinimum = Double(decoded.minimumStored)
        let storedMaximum = Double(decoded.maximumStored)
        var valueMinimum = min(
            storedMinimum * valueSlope + valueIntercept,
            storedMaximum * valueSlope + valueIntercept
        )
        var valueMaximum = max(
            storedMinimum * valueSlope + valueIntercept,
            storedMaximum * valueSlope + valueIntercept
        )

        try cancellation.throwIfCancellationRequested()
        let padding = PixelPaddingDetector.resolve(
            voxels: decoded.storage.pointer,
            columns: reference.columns,
            rows: reference.rows,
            slices: selected.count,
            storedRange: decoded.minimumStored...max(decoded.minimumStored, decoded.maximumStored),
            valueSlope: valueSlope,
            declared: reference.pixelPaddingStoredValues,
            isCancelled: { cancellation.isCancellationRequested }
        )
        try cancellation.throwIfCancellationRequested()

        // Padding is not image data. The fallback window spans the image
        // range, and a declared window that reaches into the padding, as a
        // converter's minimum-to-maximum window does, has that edge moved to
        // the image's.
        let image = padding.map {
            let range = Self.modalityRange(of: $0.imageStoredValues, slope: valueSlope, intercept: valueIntercept)
            return (minimum: range.lowerBound, maximum: range.upperBound)
        } ?? (minimum: valueMinimum, maximum: valueMaximum)
        let fallbackWidth = max(1, image.maximum - image.minimum)
        let requestedWidth = reference.windowWidth ?? fallbackWidth
        var defaultWindowWidth = Float(requestedWidth).isFinite && requestedWidth > 0
            ? max(1, requestedWidth)
            : fallbackWidth
        let requestedCenter = reference.windowCenter ?? ((image.minimum + image.maximum) / 2)
        var defaultWindowCenter = Float(requestedCenter).isFinite
            && Float(requestedCenter - defaultWindowWidth / 2).isFinite
            && Float(requestedCenter + defaultWindowWidth / 2).isFinite
            ? requestedCenter
            : (image.minimum + image.maximum) / 2
        if let padding {
            let padded = Self.modalityRange(of: padding.storedValues, slope: valueSlope, intercept: valueIntercept)
            var lower = defaultWindowCenter - defaultWindowWidth / 2
            var upper = defaultWindowCenter + defaultWindowWidth / 2
            // An edge nearer the padding than the image reaches into it, so a
            // window written with rounded or truncated DS values still counts.
            if padded.upperBound < image.minimum, lower < (padded.upperBound + image.minimum) / 2 { lower = image.minimum }
            if padded.lowerBound > image.maximum, upper > (padded.lowerBound + image.maximum) / 2 { upper = image.maximum }
            if upper - lower < 1 {
                lower = image.minimum
                upper = image.minimum + fallbackWidth
            }
            defaultWindowCenter = (lower + upper) / 2
            defaultWindowWidth = upper - lower
        }
        valueMinimum = min(valueMinimum, defaultWindowCenter - defaultWindowWidth / 2)
        valueMaximum = max(valueMaximum, defaultWindowCenter + defaultWindowWidth / 2)

        let info = DICOMSeriesInfo(
            identity: StudyIdentity(
                studyInstanceUID: reference.studyInstanceUID,
                seriesInstanceUID: reference.seriesInstanceUID,
                seriesDescription: reference.seriesDescription
            ),
            columns: reference.columns,
            rows: reference.rows,
            slices: selected.count,
            spacing: VoxelSpacing(
                row: reference.pixelSpacingRow,
                column: reference.pixelSpacingColumn,
                slice: sliceSpacing
            ),
            orientation: orientation,
            modality: reference.modality,
            sourceFileCount: Set(selected.map(\.url)).count,
            ignoredFileCount: inspection.unreadableImageFileCount + inspection.nonImageObjectCount
                + inspection.inspectedFileCount - Set(selected.map(\.url)).count,
            unreadableImageFileCount: inspection.unreadableImageFileCount,
            photometricInterpretation: reference.photometricInterpretation,
            bitsStored: reference.bitsStored,
            isSigned: reference.isSigned,
            rescaleSlope: reference.rescaleSlope,
            rescaleIntercept: reference.rescaleIntercept,
            valueSlope: valueSlope,
            valueIntercept: valueIntercept,
            defaultWindowCenter: defaultWindowCenter,
            defaultWindowWidth: defaultWindowWidth,
            valueMinimum: valueMinimum,
            valueMaximum: valueMaximum,
            firstImagePosition: reference.imagePosition,
            pixelPadding: padding
        )

        try cancellation.throwIfCancellationRequested()
        return DICOMVolume(storage: decoded.storage, info: info)
    }

    /// The files a folder scan inspects, and how many links to subfolders it
    /// skipped (so an apparently empty folder can say why).
    private struct FolderListing {
        let files: [URL]
        let skippedLinkedFolderCount: Int
    }

    private static func regularFileURLs(
        in folderURL: URL,
        cancellation: DICOMLoadCancellation
    ) throws -> FolderListing {
        var enumerationFailed = false
        guard let enumerator = FileManager.default.enumerator(
            at: folderURL,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey],
            options: [.skipsHiddenFiles, .skipsPackageDescendants],
            errorHandler: { _, _ in
                enumerationFailed = true
                return false
            }
        ) else {
            throw DICOMLoadError.folderCouldNotBeRead
        }

        var urls: [URL] = []
        var linkTargets: [URL] = []
        var skippedLinkedFolderCount = 0
        for case let enumeratedURL as URL in enumerator {
            try cancellation.throwIfCancellationRequested()
            let isLink = isSymbolicLink(enumeratedURL)
            let fileURL = isLink ? enumeratedURL.resolvingSymlinksInPath() : enumeratedURL
            guard (try? fileURL.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else {
                if isLink, (try? fileURL.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
                    skippedLinkedFolderCount += 1
                }
                continue
            }
            // Files ending in .cbctstate or .cbctreview are Dental CBCT
            // Studio's saved files and are skipped, even when their bytes
            // resemble a DICOM dataset.
            guard !["cbctstate", "cbctreview"].contains(fileURL.pathExtension.lowercased()) else { continue }
            if isLink { linkTargets.append(fileURL) } else { urls.append(fileURL) }
        }
        // An unreadable subtree must not look like a complete single-series
        // scan of a parent folder containing several studies.
        guard !enumerationFailed else { throw DICOMLoadError.folderCouldNotBeRead }
        guard !linkTargets.isEmpty else {
            return FolderListing(files: urls, skippedLinkedFolderCount: skippedLinkedFolderCount)
        }
        // A link to a file the scan lists already, directly or through
        // another link, must not add that file a second time.
        var listed = Set(urls.map { $0.resolvingSymlinksInPath().path })
        return FolderListing(files: urls + linkTargets.filter { listed.insert($0.path).inserted },
                             skippedLinkedFolderCount: skippedLinkedFolderCount)
    }

    /// Resource values describe a symbolic link itself, which is neither a
    /// folder nor a regular file. A linked source path (the folder or file
    /// passed in) and linked files inside a folder are therefore read through
    /// their targets. Linked subfolders are skipped: the folder enumerator
    /// does not follow them, and their targets are not regular files. Only
    /// links are resolved: every other path keeps its exact spelling.
    private static func isSymbolicLink(_ url: URL) -> Bool {
        (try? url.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == true
    }

    private struct InspectionResult {
        var candidates: [DICOMFileMetadata]
        var firstRelevantError: DICOMLoadError?
        var unreadableImageFileCount: Int
        var nonImageObjectCount: Int
    }

    /// What a folder scan makes of a file it could not use.
    private enum RejectedFile {
        /// Looks like an image slice but could not be read or decoded.
        case unreadableImage(DICOMLoadError)
        /// A DICOM object without an image: a report, a note, a document.
        case nonImage(DICOMLoadError)
        /// A ZIP archive, which may hold the scan still packed.
        case archive(DICOMLoadError)
        case decompressionMemoryLimit
    }

    /// Parsing headers is independent per file and dominated by page faults, so
    /// the scan runs across every core instead of one file at a time.
    private static func inspectInParallel(
        _ fileURLs: [URL],
        progress: ProgressHandler?,
        cancellation: DICOMLoadCancellation
    ) throws -> InspectionResult {
        let count = fileURLs.count
        var metadata = [[DICOMFileMetadata]?](repeating: nil, count: count)
        var rejections = [RejectedFile?](repeating: nil, count: count)
        let completed = Counter()

        metadata.withUnsafeMutableBufferPointer { metadataBuffer in
            rejections.withUnsafeMutableBufferPointer { rejectionBuffer in
                let metadataAddress = UnsafeSendable(metadataBuffer.baseAddress!)
                let rejectionAddress = UnsafeSendable(rejectionBuffer.baseAddress!)
                DispatchQueue.concurrentPerform(iterations: count) { index in
                    guard !cancellation.isCancellationRequested else { return }
                    let fileURL = fileURLs[index]
                    do {
                        let inspected = try autoreleasepool {
                            // Do not retain every candidate object's bytes.
                            // Only the selected series is opened for decoding.
                            try DICOMParser.inspectFrames(url: fileURL, cancellation: cancellation,
                                                          retainingMultiFrameData: false)
                        }
                        guard !cancellation.isCancellationRequested else { return }
                        metadataAddress.value[index] = inspected
                    } catch {
                        guard !cancellation.isCancellationRequested else { return }
                        rejectionAddress.value[index] = classify(error, at: fileURL)
                    }
                    guard !cancellation.isCancellationRequested else { return }
                    let completedCount = completed.increment()
                    if let progress, completedCount.isMultiple(of: 32) {
                        progress(.scanning(filesInspected: completedCount))
                    }
                }
            }
        }

        try cancellation.throwIfCancellationRequested()
        let rejected = rejections.compactMap { $0 }
        // A resource limit must never produce an apparently complete volume
        // after silently dropping the slices that could not be inflated.
        if rejected.contains(where: { if case .decompressionMemoryLimit = $0 { true } else { false } }) {
            throw DICOMLoadError.decompressionMemoryLimit
        }
        let unreadable = rejected.compactMap { if case .unreadableImage(let error) = $0 { error } else { nil } }
        let nonImage = rejected.compactMap { if case .nonImage(let error) = $0 { error } else { nil } }
        let archives = rejected.compactMap { if case .archive(let error) = $0 { error } else { nil } }
        return InspectionResult(
            candidates: metadata.compactMap { $0 }.flatMap { $0 },
            // Reported only when no series is found. A non-image object such
            // as a structured report can sort ahead of the slices; it must not
            // hide a named cause such as an unsupported transfer syntax, and a
            // generic "malformed" comes after a named cause too. A packed ZIP
            // archive is named when nothing else explains the empty result.
            firstRelevantError: unreadable.first(where: {
                if case .malformedFile = $0 { false } else { true }
            }) ?? unreadable.first ?? archives.first
                ?? nonImage.first(where: hasReason).map(reported)
                ?? nonImage.first.map(reported),
            unreadableImageFileCount: unreadable.count,
            nonImageObjectCount: nonImage.count
        )
    }

    /// The error to show for a file: an image that is not a slice is shown
    /// by the check it failed (such as missing slice geometry), when known.
    private static func reported(_ error: DICOMLoadError) -> DICOMLoadError {
        if case .notASlice(_, let reason?) = error { return reason }
        return error
    }

    private static func hasReason(_ error: DICOMLoadError) -> Bool {
        if case .notASlice(_, _?) = error { return true }
        return false
    }

    /// Sorts a file the scan could not use. Only files that look like image
    /// slices are reported as unreadable; anything else is skipped quietly,
    /// as unrelated files on a disc (a viewer program, a README) must be.
    ///
    /// A file counts as a possible slice when its name ends in .dcm or
    /// .dicom, or it starts with the DICOM Part 10 preamble, as before. It
    /// also counts when it could not be opened or read, or is empty or
    /// shorter than a DICOM preamble (132 bytes), and its name looks like a
    /// slice name: no extension or a numeric one (`IM000123`,
    /// `1.2.840.113619.2.55`), with at least one digit in it. So `README`,
    /// `README.txt`, `autorun.inf`, `viewer.exe`, `DICOMDIR` and
    /// `LOCKFILE` stay quiet, and an unreadable `IM000123` does not.
    private static func classify(_ error: Error, at url: URL) -> RejectedFile? {
        guard let error = error as? DICOMLoadError else {
            return isRecognizedDICOMObject(url) ? .unreadableImage(.malformedFile(url.lastPathComponent)) : nil
        }
        switch error {
        case .decompressionMemoryLimit:
            return .decompressionMemoryLimit
        case .notAnImage, .notASlice:
            // Counted only when the file is recognisably DICOM, as every
            // rejected object was before; never reported as a missing slice.
            return isRecognizedDICOMObject(url) ? .nonImage(error) : nil
        case .archiveNotExtracted:
            return .archive(error)
        case .fileCouldNotBeRead:
            return isRecognizedDICOMObject(url) || hasSliceLikeName(url) ? .unreadableImage(error) : nil
        default:
            if isRecognizedDICOMObject(url) { return .unreadableImage(error) }
            let size = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            return size < 132 && hasSliceLikeName(url) ? .unreadableImage(error) : nil
        }
    }

    /// Whether a file that failed inspection should be reported as a rejected
    /// DICOM object rather than skipped as unrelated. Disc exports often name
    /// slices without an extension (IM000001), so the Part 10 preamble counts
    /// as well as the name. A DICOMDIR is a media index, never an image, and a
    /// bare dataset without a preamble is sniffed too loosely to report.
    private static func isRecognizedDICOMObject(_ url: URL) -> Bool {
        if url.lastPathComponent.uppercased() == "DICOMDIR" { return false }
        return hasDICOMFileExtension(url) || DICOMParser.hasPart10Preamble(url: url)
    }

    private static func hasDICOMFileExtension(_ url: URL) -> Bool {
        ["dcm", "dicom"].contains(url.pathExtension.lowercased())
    }

    /// No extension or a numeric one, and at least one digit in the name:
    /// how disc exports and scanners name slice files.
    private static func hasSliceLikeName(_ url: URL) -> Bool {
        let name = url.lastPathComponent
        let suffix = url.pathExtension
        return name.uppercased() != "DICOMDIR"
            && name.contains(where: { $0.isASCII && $0.isNumber })
            && (suffix.isEmpty || suffix.allSatisfy { $0.isASCII && $0.isNumber })
    }

    private struct DecodedSeries {
        let storage: VoxelStorage
        let minimumStored: UInt16
        let maximumStored: UInt16
    }

    /// Decodes every slice straight into its final offset in the volume buffer,
    /// which removes the serial append and lets the copies overlap across cores.
    private static func decodeInParallel(
        _ files: [DICOMFileMetadata],
        sliceVoxelCount: Int,
        totalVoxelCount: Int,
        progress: ProgressHandler?,
        cancellation: DICOMLoadCancellation
    ) throws -> DecodedSeries {
        try cancellation.throwIfCancellationRequested()
        // Decoding writes straight into the study's final buffer, which may be
        // a mapped scratch file, so a large volume never exists twice.
        let storage = try VoxelStorage(count: totalVoxelCount)
        var minimums = [UInt16](repeating: .max, count: files.count)
        var maximums = [UInt16](repeating: .min, count: files.count)
        var failures = [DICOMLoadError?](repeating: nil, count: files.count)
        let completed = Counter()
        // Read/map an object once, even when it supplies hundreds of frames.
        // Separate objects remain independent; their data is released as soon
        // as their frames finish instead of accumulating across the series.
        let groups = Array(Dictionary(grouping: files.indices, by: { files[$0].url }).values)
        // One unreadable frame fails the series; the other workers stop
        // instead of decoding every remaining slice first.
        let failed = WorkerStopFlag()

        minimums.withUnsafeMutableBufferPointer { minimumBuffer in
            maximums.withUnsafeMutableBufferPointer { maximumBuffer in
                failures.withUnsafeMutableBufferPointer { failureBuffer in
                    let voxelAddress = UnsafeSendable(storage.mutablePointer)
                    let minimumAddress = UnsafeSendable(minimumBuffer.baseAddress!)
                    let maximumAddress = UnsafeSendable(maximumBuffer.baseAddress!)
                    let failureAddress = UnsafeSendable(failureBuffer.baseAddress!)

                    DispatchQueue.concurrentPerform(iterations: groups.count) { group in
                        guard !cancellation.isCancellationRequested, !failed.isSet else { return }
                        let indices = groups[group]
                        autoreleasepool {
                            do {
                                try DICOMParser.withPixelData(from: files[indices[0]], cancellation: cancellation) { data in
                                    // One index per object, shared by its frame workers. Rebuilding
                                    // it for every slice repeatedly walked the entire compressed study.
                                    let reference = files[indices[0]]
                                    let jpegFrames = reference.isJPEGLosslessCompressed
                                        ? try DICOMParser.encapsulatedFrameFragments(
                                            in: data, from: reference.pixelDataOffset,
                                            end: reference.pixelDataOffset + reference.pixelDataLength,
                                            frameCount: reference.numberOfFrames)
                                        : nil
                                    DispatchQueue.concurrentPerform(iterations: indices.count) { frame in
                                        let index = indices[frame]
                                        guard !cancellation.isCancellationRequested, !failed.isSet else { return }
                                        do {
                                            let decoded = try DICOMParser.decodePixels(
                                                from: files[index], data: data,
                                                jpegFragments: jpegFrames?[files[index].frameIndex],
                                                isCancelled: { cancellation.isCancellationRequested || failed.isSet },
                                                into: UnsafeMutableBufferPointer(
                                                    start: voxelAddress.value.advanced(by: index * sliceVoxelCount),
                                                    count: sliceVoxelCount
                                                )
                                            )
                                            minimumAddress.value[index] = decoded.minimumStored
                                            maximumAddress.value[index] = decoded.maximumStored
                                        } catch let error as DICOMLoadError {
                                            failureAddress.value[index] = error
                                            failed.set()
                                        } catch {
                                            failureAddress.value[index] = .malformedFile(files[index].url.lastPathComponent)
                                            failed.set()
                                        }
                                        guard !cancellation.isCancellationRequested else { return }
                                        if let progress {
                                            let done = completed.increment()
                                            if done.isMultiple(of: 8) || done == files.count {
                                                progress(.decoding(fraction: Double(done) / Double(files.count)))
                                            }
                                        }
                                    }
                                }
                            } catch let error as DICOMLoadError {
                                failureAddress.value[indices[0]] = error
                                failed.set()
                            } catch {
                                failureAddress.value[indices[0]] = .malformedFile(
                                    files[indices[0]].url.lastPathComponent
                                )
                                failed.set()
                            }
                        }
                    }
                }
            }
        }

        try cancellation.throwIfCancellationRequested()
        // Workers stopped by the first failure report `.loadCancelled`;
        // report the failure that stopped them.
        let recorded = failures.compactMap { $0 }
        let cancelledByFailure: (DICOMLoadError) -> Bool = {
            if case .loadCancelled = $0 { return true } else { return false }
        }
        if let failure = recorded.first(where: { !cancelledByFailure($0) }) ?? recorded.first { throw failure }

        return DecodedSeries(
            storage: storage,
            minimumStored: minimums.min() ?? 0,
            maximumStored: maximums.max() ?? 0
        )
    }

    /// Two files carrying one SOP Instance UID at one position are copies of
    /// the same object (a re-exported disc, a merged folder). Only one copy
    /// of each frame is kept, the lowest path for a reproducible choice, so
    /// the pair is not reported as duplicate slice positions and the copies
    /// do not count toward the series' frames. A file that merely reuses a
    /// UID at another position, orientation or instance number is a distinct
    /// image (a non-conformant export) and stays, so such a series still
    /// loads with every slice. Objects without a UID stay distinct, and
    /// different objects at one position still fail the spacing checks.
    static func withoutDuplicateInstances(_ files: [DICOMFileMetadata]) -> [DICOMFileMetadata] {
        var kept: [DICOMFileMetadata] = []
        var indicesByInstance: [InstanceLocation: [Int]] = [:]
        for file in files {
            guard !file.sopInstanceUID.isEmpty else {
                kept.append(file)
                continue
            }
            let key = InstanceLocation(file)
            let copies = indicesByInstance[key] ?? []
            if let index = copies.first(where: { isSameImage(kept[$0], file) }) {
                if file.url.path < kept[index].url.path { kept[index] = file }
            } else {
                indicesByInstance[key] = copies + [kept.count]
                kept.append(file)
            }
        }
        return kept
    }

    /// Some exports reuse one SOP UID across thousands of slices. Index by
    /// spatial location as well, so finding a copied image does not compare
    /// every slice against every preceding slice in those exports.
    private struct InstanceLocation: Hashable {
        let uid: String
        let frame: Int
        let instance: Int
        let position: Vector3?
        let orientation: DICOMOrientation?

        init(_ file: DICOMFileMetadata) {
            uid = file.sopInstanceUID
            frame = file.frameIndex
            instance = file.instanceNumber
            position = file.imagePosition
            orientation = file.orientation
        }
    }

    /// Whether two objects sharing a SOP Instance UID describe one image.
    private static func isSameImage(_ first: DICOMFileMetadata, _ second: DICOMFileMetadata) -> Bool {
        func sameCalibration(_ a: Double, _ b: Double) -> Bool { a == b || (a.isNaN && b.isNaN) }
        return first.studyInstanceUID == second.studyInstanceUID
            && first.patientIdentifier == second.patientIdentifier
            && first.frameOfReferenceUID == second.frameOfReferenceUID
            && first.imagePosition == second.imagePosition
            && first.orientation == second.orientation
            && first.instanceNumber == second.instanceNumber
            && first.rows == second.rows && first.columns == second.columns
            && sameCalibration(first.pixelSpacingRow, second.pixelSpacingRow)
            && sameCalibration(first.pixelSpacingColumn, second.pixelSpacingColumn)
            && first.bitsAllocated == second.bitsAllocated
            && first.bitsStored == second.bitsStored
            && first.highBit == second.highBit
            && first.isSigned == second.isSigned
            && first.rescaleSlope == second.rescaleSlope
            && first.rescaleIntercept == second.rescaleIntercept
            && first.rescaleType == second.rescaleType
            && first.photometricInterpretation == second.photometricInterpretation
            && first.pixelPaddingStoredValues == second.pixelPaddingStoredValues
    }

    private static func sort(_ files: inout [DICOMFileMetadata]) {
        // Folder enumerators do not promise an order. Choose a reproducible
        // provisional axis; spacing is then measured on the sorted first
        // image's axis, which also becomes the volume's orientation.
        let orderingReference = files.min {
            if $0.instanceNumber != $1.instanceNumber { return $0.instanceNumber < $1.instanceNumber }
            if $0.url != $1.url { return $0.url.path < $1.url.path }
            return $0.frameIndex < $1.frameIndex
        }
        if let normal = orderingReference?.orientation?.normal,
           files.allSatisfy({ $0.imagePosition != nil }) {
            // All positions must use one coordinate axis. Projecting onto
            // each image's own rounded normal turns a distant patient origin
            // into a false inter-slice offset (and can reverse slice order).
            files.sort {
                let left = $0.imagePosition?.dot(normal) ?? 0
                let right = $1.imagePosition?.dot(normal) ?? 0
                return left == right ? $0.instanceNumber < $1.instanceNumber : left < right
            }
        } else {
            files.sort {
                if $0.instanceNumber == $1.instanceNumber {
                    return $0.url.lastPathComponent.localizedStandardCompare($1.url.lastPathComponent) == .orderedAscending
                }
                return $0.instanceNumber < $1.instanceNumber
            }
        }
    }

    private static func validateConsistency(
        of files: [DICOMFileMetadata],
        against reference: DICOMFileMetadata
    ) throws {
        guard Set(files.compactMap(\.frameOfReferenceUID)).count <= 1 else {
            throw DICOMLoadError.inconsistentSeries(String(localized: "frame of reference differs"))
        }
        for file in files {
            guard file.studyInstanceUID == reference.studyInstanceUID,
                  file.patientIdentifier == reference.patientIdentifier else {
                throw DICOMLoadError.inconsistentSeries(String(localized: "study identity differs"))
            }
            guard file.rows == reference.rows, file.columns == reference.columns else {
                throw DICOMLoadError.inconsistentSeries(String(localized: "slice dimensions differ"))
            }
            // Padding is one shared stored-value mask for the whole volume.
            // A differing or absent declaration on another slice cannot use
            // the first slice's mask without hiding that slice's image data.
            guard file.bitsAllocated == reference.bitsAllocated,
                  file.bitsStored == reference.bitsStored,
                  file.highBit == reference.highBit,
                  file.isSigned == reference.isSigned,
                  file.pixelPaddingStoredValues == reference.pixelPaddingStoredValues else {
                throw DICOMLoadError.inconsistentSeries(String(localized: "pixel encoding differs"))
            }
            // One shared affine map is used for the complete volume. An
            // absolute epsilon would treat materially different small slopes
            // (even opposite signs) as equivalent and corrupt later frames.
            let slopeTolerance = min(0.000_001,
                                     max(abs(file.rescaleSlope), abs(reference.rescaleSlope)) * 0.000_001)
            guard abs(file.rescaleSlope - reference.rescaleSlope) <= slopeTolerance,
                  abs(file.rescaleIntercept - reference.rescaleIntercept) < 0.000_001,
                  file.rescaleType?.uppercased() == reference.rescaleType?.uppercased() else {
                throw DICOMLoadError.inconsistentSeries(String(localized: "rescale values differ"))
            }

            guard approximatelyEqual(file.pixelSpacingRow, reference.pixelSpacingRow),
                  approximatelyEqual(file.pixelSpacingColumn, reference.pixelSpacingColumn) else {
                throw DICOMLoadError.inconsistentSeries(String(localized: "pixel spacing differs"))
            }

            guard (file.orientation == nil) == (reference.orientation == nil) else {
                throw DICOMLoadError.inconsistentSeries(String(localized: "slice orientation is missing from part of the series"))
            }

            let geometryTolerance = max(0.01, min(reference.pixelSpacingRow, reference.pixelSpacingColumn) * 0.02)
            if let firstOrientation = reference.orientation, let orientation = file.orientation {
                guard firstOrientation.rowDirection.magnitude > 0.99,
                      firstOrientation.columnDirection.magnitude > 0.99,
                      firstOrientation.normal.magnitude > 0.99,
                      orientation.rowDirection.magnitude > 0.99,
                      orientation.columnDirection.magnitude > 0.99,
                      orientation.normal.magnitude > 0.99,
                      orientation.rowDirection.dot(firstOrientation.rowDirection) > 0.999,
                      orientation.columnDirection.dot(firstOrientation.columnDirection) > 0.999 else {
                    throw DICOMLoadError.inconsistentSeries(String(localized: "slice orientation differs"))
                }

                // A fixed angular tolerance alone permits several degrees of
                // rotation, moving the image edges by many voxels. We do not
                // resample each slice, so also bound the displacement at all
                // three non-origin corners in the volume's physical units.
                func edgeDifference(_ first: Vector3, _ current: Vector3, extent: Double) -> Vector3 {
                    Vector3(x: (current.x - first.x) * extent,
                            y: (current.y - first.y) * extent,
                            z: (current.z - first.z) * extent)
                }
                let rowEdge = edgeDifference(
                    firstOrientation.rowDirection, orientation.rowDirection,
                    extent: Double(reference.columns - 1) * reference.pixelSpacingColumn
                )
                let columnEdge = edgeDifference(
                    firstOrientation.columnDirection, orientation.columnDirection,
                    extent: Double(reference.rows - 1) * reference.pixelSpacingRow
                )
                let oppositeCorner = Vector3(x: rowEdge.x + columnEdge.x,
                                             y: rowEdge.y + columnEdge.y,
                                             z: rowEdge.z + columnEdge.z)
                guard rowEdge.magnitude <= geometryTolerance,
                      columnEdge.magnitude <= geometryTolerance,
                      oppositeCorner.magnitude <= geometryTolerance else {
                    throw DICOMLoadError.inconsistentSeries(String(localized: "slice orientation differs across the image extent"))
                }
            }

            guard (file.imagePosition == nil) == (reference.imagePosition == nil) else {
                throw DICOMLoadError.inconsistentSeries(String(localized: "slice position is missing from part of the series"))
            }

            if let first = reference.imagePosition, let position = file.imagePosition,
               let orientation = reference.orientation {
                let displacement = Vector3(x: position.x - first.x, y: position.y - first.y, z: position.z - first.z)
                // The volume is one orthogonal rectangular grid. A
                // translated/tilted stack needs resampling that we do not do.
                guard abs(displacement.dot(orientation.rowDirection)) <= geometryTolerance,
                      abs(displacement.dot(orientation.columnDirection)) <= geometryTolerance else {
                    throw DICOMLoadError.inconsistentSeries(String(localized: "slice origins shift within the image plane"))
                }
            }
        }
    }

    /// `unreadableFileCount` files that look like slices could not be read.
    /// When it is not zero, a spacing failure says so: a missing slice
    /// leaves a gap that fails these checks.
    private static func resolvedSliceSpacing(
        for files: [DICOMFileMetadata],
        fallback: DICOMFileMetadata,
        unreadableFileCount: Int
    ) throws -> Double {
        func spacingError(_ detail: String) -> DICOMLoadError {
            unreadableFileCount > 0
                ? .inconsistentSpacingWithUnreadableFiles(detail, unreadableFileCount: unreadableFileCount)
                : .inconsistentSeries(detail)
        }
        let positions = files.compactMap { file in
            fallback.orientation.flatMap { file.imagePosition?.dot($0.normal) }
        }
        if !positions.isEmpty, positions.count != files.count {
            throw DICOMLoadError.inconsistentSeries(String(localized: "slice position is missing from part of the series"))
        }
        if positions.count > 1 {
            let differences = zip(positions.dropFirst(), positions)
                .map { abs($0 - $1) }
                .sorted()
            guard differences.allSatisfy({ $0 > 0.000_001 }) else {
                throw DICOMLoadError.inconsistentSeries(String(localized: "duplicate slice positions"))
            }
            let median = differences[differences.count / 2]
            let tolerance = max(0.01, median * 0.02)
            // Positions written to two decimals put neighbouring gaps exactly
            // 0.01 mm apart whenever the pitch is not a multiple of that
            // (0.125 mm gives 0.12 and 0.13). In binary the difference lands
            // a few ulps either side of the tolerance, so the limit itself is
            // accepted with a picometre to spare.
            let inclusiveTolerance = tolerance + 0.000_000_001
            guard differences.allSatisfy({ abs($0 - median) <= inclusiveTolerance }) else {
                throw spacingError(String(localized: "slice spacing is irregular"))
            }
            // The volume represents a single regular grid. Adjacent gaps can
            // each pass tolerance while their errors accumulate into a large
            // displacement, misplacing anatomy and measurements downstream.
            let origin = positions[0]
            // Keep the median spacing byte-for-byte when it fits within the
            // exact tolerance, so a regular stack keeps exactly the spacing
            // its positions measure. Only fit the complete span when
            // decimal-rounded gaps would otherwise accumulate drift.
            let medianFits = positions.enumerated().allSatisfy { index, position in
                abs((position - origin) - Double(index) * median) <= tolerance
            }
            let spacing = medianFits ? median
                : (positions[positions.count - 1] - origin) / Double(positions.count - 1)
            guard positions.enumerated().allSatisfy({ index, position in
                abs((position - origin) - Double(index) * spacing) <= inclusiveTolerance
            }) else {
                throw spacingError(String(localized: "slice positions drift from a regular spatial grid"))
            }
            return spacing
        }
        let spacing = fallback.spacingBetweenSlices ?? fallback.sliceThickness
        guard spacing.isFinite, spacing > 0 else {
            throw DICOMLoadError.inconsistentSeries(String(localized: "a single image requires a known slice thickness or spacing"))
        }
        return spacing
    }

    private static func modalityRange(
        of stored: ClosedRange<UInt16>, slope: Double, intercept: Double
    ) -> ClosedRange<Double> {
        let first = Double(stored.lowerBound) * slope + intercept
        let last = Double(stored.upperBound) * slope + intercept
        return min(first, last)...max(first, last)
    }

    private static func approximatelyEqual(_ first: Double, _ second: Double) -> Bool {
        guard first.isFinite, second.isFinite else { return false }
        // Pixel spacing supplies one calibration for every slice. An absolute
        // epsilon can hide arbitrarily large relative changes in small, valid
        // pitches, so preserve the existing relative rounding allowance at
        // every supported scale.
        return abs(first - second) <= max(abs(first), abs(second)) * 0.000_1
    }

}

/// A folder's candidate series, waiting for the caller's choice. Carries
/// the completed header scan so the chosen series decodes without a second
/// scan. Nothing here is remembered after the import finishes.
struct DICOMSeriesSelectionRequest: Sendable {
    let sourceURL: URL
    let candidates: [DICOMSeriesCandidate]
    let inspection: DICOMSeriesLoader.SeriesInspection

    init(inspection: DICOMSeriesLoader.SeriesInspection) {
        sourceURL = inspection.sourceURL
        candidates = inspection.candidates
        self.inspection = inspection
    }

    /// The candidate the loader would open on its own.
    var preferredIndex: Int { candidates.firstIndex(where: \.isPreferred) ?? 0 }
}

/// Atomic-enough progress counter for `concurrentPerform` bodies.
private final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0

    @discardableResult
    func increment() -> Int {
        lock.lock()
        defer { lock.unlock() }
        count += 1
        return count
    }
}

/// Hands a raw destination pointer to `concurrentPerform` workers that each
/// write to a disjoint slice of the buffer.
private struct UnsafeSendable<Value>: @unchecked Sendable {
    let value: UnsafeMutablePointer<Value>

    init(_ value: UnsafeMutablePointer<Value>) {
        self.value = value
    }
}
