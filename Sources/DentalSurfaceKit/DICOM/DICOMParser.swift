// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Accelerate
import CryptoKit
import Foundation
import simd
import zlib
#if os(iOS) && !targetEnvironment(simulator)
import os
#endif

/// Header values for one frame of a DICOM object. A multi-frame file is
/// split into one value per frame (`frameIndex`), each with its own position.
///
/// `pixelDataOffset` and `pixelDataLength` locate the bytes this frame is
/// decoded from: its share of native pixel data, its RLE fragment, or for
/// JPEG Lossless the whole encapsulated value, from which `frameIndex` picks
/// the frame's fragments. `pixelDataValueOffset` and `pixelDataValueLength`
/// locate the whole Pixel Data element's value, the same for every frame;
/// 8-bit big-endian OW data needs it because its byte swap runs across the
/// complete value. RLE leaves them zero.
struct DICOMFileMetadata: Sendable {
    let url: URL
    var transferSyntax = "1.2.840.10008.1.2.1"
    var seriesInstanceUID = ""
    var studyInstanceUID = ""
    /// DICOM (0020,0052) identifies the patient coordinate system shared by
    /// registered source and derived series. Missing/empty values stay unknown.
    var frameOfReferenceUID: String?
    /// SOP Instance UID (0008,0018). Two files carrying one UID are copies of
    /// the same object; the series loader keeps one of them.
    var sopInstanceUID = ""
    /// SOP Class UID (0008,0016). Read only to tell a secondary capture (a
    /// picture saved by scanner software) from a slice when it fails to load.
    var sopClassUID = ""
    var seriesDescription = ""
    /// Image Type (0008,0008), upper-cased, values separated by backslashes.
    var imageType = ""
    /// Patient ID (0010,0020), kept only so the loader can check that every
    /// file of a series belongs to one patient. It never reaches an error
    /// message, a description, a log or an output file. Patient name and
    /// study date are not read at all.
    var patientIdentifier = ""
    var modality = ""
    var instanceNumber = 0
    var imagePosition: Vector3?
    var orientation: DICOMOrientation?
    var rows = 0
    var columns = 0
    // Missing geometry must never masquerade as 1 mm physical calibration.
    var pixelSpacingRow = Double.nan
    var pixelSpacingColumn = Double.nan
    var sliceThickness = Double.nan
    var spacingBetweenSlices: Double?
    var samplesPerPixel = 1
    var photometricInterpretation = "MONOCHROME2"
    var numberOfFrames = 1
    var bitsAllocated = 0
    var bitsStored = 0
    var highBit = 0
    var isSigned = false
    var rescaleSlope = 1.0
    var rescaleIntercept = 0.0
    /// DICOM (0028,1054). Only an explicit HU/Hounsfield declaration lets a
    /// CBCT reading be presented as Hounsfield units; modality alone is not
    /// sufficient because many cone-beam scanners store device-specific grey
    /// values while still identifying the series as CT.
    var rescaleType: String?
    var windowCenter: Double?
    var windowWidth: Double?
    /// Pixel Padding Value (0028,0120) and Pixel Padding Range Limit
    /// (0028,0121) as raw 16-bit words; Pixel Representation decides their
    /// sign.
    var pixelPaddingValue: UInt16?
    var pixelPaddingRangeLimit: UInt16?
    var pixelDataOffset = 0
    var pixelDataLength = 0
    var pixelDataValueOffset = 0
    var pixelDataValueLength = 0
    var pixelDataVR = "OW"
    /// One shared, bounded allocation per deflated file, released when loading
    /// finishes. Frames never re-inflate the full study or write decoded PHI.
    fileprivate var inflatedDataset: DICOMInflatedDataset?
    /// Folder scans release decoded candidates. Reopen selected deflated
    /// objects from the same file-meta boundary and verify both header layers.
    fileprivate var deflatedDatasetOffset: Int?
    fileprivate var inspectedFileMetaDigest: Data?
    /// Multi-frame metadata shares the one read/mapping used for inspection.
    /// Reopening the full object for every frame is especially costly when a
    /// file provider cannot map it and Foundation falls back to a heap read.
    fileprivate var multiFrameData: Data?
    /// Folder inspection releases native datasets before selected files are
    /// reopened. Keep their header identity so old offsets, geometry and
    /// intensity mappings cannot be applied to a replacement object's pixels.
    fileprivate var inspectedHeaderLength = 0
    fileprivate var inspectedHeaderDigest: Data?
    var isBigEndian: Bool { transferSyntax == "1.2.840.10008.1.2.2" }
    /// Each inspected entry describes one frame, even when its file contains many.
    var frameIndex = 0
    var isRLECompressed: Bool { transferSyntax == "1.2.840.10008.1.2.5" }
    /// JPEG Lossless, Process 14 (1.2.840.10008.1.2.4.57) and its first-order
    /// prediction form, Selection Value 1 (1.2.840.10008.1.2.4.70).
    var isJPEGLosslessCompressed: Bool {
        transferSyntax == "1.2.840.10008.1.2.4.57" || transferSyntax == "1.2.840.10008.1.2.4.70"
    }
    /// Pixel Data is a sequence of fragments rather than native words.
    var isEncapsulated: Bool { isRLECompressed || isJPEGLosslessCompressed }

    /// The declared padding as an inclusive range of the sign-biased stored
    /// values decoding produces, clipped to what Bits Stored can hold; nil
    /// without Pixel Padding Value or when no stored value can carry it.
    var pixelPaddingStoredValues: ClosedRange<UInt16>? {
        guard let pixelPaddingValue else { return nil }
        let bits = min(max(bitsStored, 1), 16)
        func stored(_ word: UInt16) -> Int {
            isSigned ? Int(Int16(bitPattern: word)) + (1 << (bits - 1)) : Int(word)
        }
        let first = stored(pixelPaddingValue)
        let last = stored(pixelPaddingRangeLimit ?? pixelPaddingValue)
        let low = max(min(first, last), 0)
        let high = min(max(first, last), (1 << bits) - 1)
        guard low <= high else { return nil }
        return UInt16(low)...UInt16(high)
    }

    /// A derived image (reformat, secondary capture) or a scout, which should
    /// not be opened in place of an original scan in the same folder.
    var isDerivedOrLocalizer: Bool {
        let values = imageType.split(separator: "\\", omittingEmptySubsequences: false)
            .map { $0.trimmingCharacters(in: .whitespaces) }
        return values.first == "DERIVED" || values.contains("LOCALIZER")
    }

    var seriesGroupingKey: String {
        let series: String
        if !seriesInstanceUID.isEmpty {
            series = seriesInstanceUID
        } else if numberOfFrames > 1 {
            // Each multi-frame object already contains a complete volume.
            // Without a Series UID there is no evidence that independent
            // objects in one folder belong to the same acquisition.
            series = "object:\(url.standardizedFileURL.path)"
        } else {
            series = "folder:\(url.deletingLastPathComponent().standardizedFileURL.path)"
        }
        // Broken/re-exported archives sometimes reuse a Series UID for
        // different studies. Keep those separate before instance deduplication.
        return "\(studyInstanceUID)|\(series)|\(columns)x\(rows)|\(bitsAllocated)|\(photometricInterpretation)"
    }
}

enum DICOMParser {
    private static let longValueRepresentations: Set<String> = [
        "OB", "OD", "OF", "OL", "OV", "OW", "SQ", "SV", "UC", "UR", "UT", "UN", "UV"
    ]

    /// First header read. CBCT slice headers are usually a few kilobytes; the
    /// read grows while a header (a large private element, a long sequence)
    /// runs past it and never includes a native object's pixel bytes.
    static let initialHeaderReadLength = 64 * 1_024
    /// Largest prefix the growing read copies into memory. A header still
    /// incomplete past it belongs to an object without image pixels (an
    /// encapsulated document, raw data, a large private blob) or to a file
    /// that only resembles DICOM; that file is parsed once from its mapping.
    static let maximumIncrementalHeaderBytes = 4 * 1_024 * 1_024

    static func inspectFrames(
        url: URL, cancellation: DICOMLoadCancellation = DICOMLoadCancellation(),
        retainingMultiFrameData: Bool = true,
        inflationBudget: DICOMInflationBudget = .shared,
        initialHeaderBytes: Int = initialHeaderReadLength,
        headerReadObserver: ((Int) -> Void)? = nil
    ) throws -> [DICOMFileMetadata] {
        try cancellation.throwIfCancellationRequested()
        // A folder scan needs each object's header only. Reading whole files
        // pulled every slice's pixels through memory, and where Foundation
        // cannot map a file (network shares, some removable media and file
        // providers) that was a heap copy of the complete study.
        let reader = try HeaderReader(url: url)
        var header = try reader.read(upTo: max(132, initialHeaderBytes))
        headerReadObserver?(header.count)
        guard header.count >= 8, looksLikeDICOM(header) else {
            if isZipArchive(header) { throw DICOMLoadError.archiveNotExtracted(url.lastPathComponent) }
            throw DICOMLoadError.malformedFile(url.lastPathComponent)
        }
        do {
            return try inspectFrames(reader: reader, header: &header, url: url, cancellation: cancellation,
                                     retainingMultiFrameData: retainingMultiFrameData,
                                     inflationBudget: inflationBudget, headerReadObserver: headerReadObserver)
        } catch {
            // A report, note or document that fails to parse (an unsupported
            // transfer syntax, a damaged header) is still not an image. Its
            // file meta header says so, and the folder scan then does not
            // count it as an unreadable slice.
            switch error {
            case DICOMLoadError.loadCancelled, DICOMLoadError.decompressionMemoryLimit,
                 DICOMLoadError.notAnImage, DICOMLoadError.notASlice, DICOMLoadError.fileCouldNotBeRead:
                throw error
            default:
                if let sopClass = mediaStorageSOPClassUID(in: header), isNonImageStorageClass(sopClass) {
                    throw DICOMLoadError.notAnImage(url.lastPathComponent)
                }
                throw error
            }
        }
    }

    /// The growing-read loop of `inspectFrames(url:)`: parses the header
    /// held so far, and reads more of the file while the header runs past it.
    private static func inspectFrames(
        reader: HeaderReader, header: inout Data, url: URL,
        cancellation: DICOMLoadCancellation,
        retainingMultiFrameData: Bool,
        inflationBudget: DICOMInflationBudget,
        headerReadObserver: ((Int) -> Void)?
    ) throws -> [DICOMFileMetadata] {
        while true {
            var completeHeader = false
            do {
                return try inspectFrames(data: header, fileSize: reader.fileSize, url: url,
                                         cancellation: cancellation,
                                         retainingMultiFrameData: retainingMultiFrameData,
                                         inflationBudget: inflationBudget,
                                         completeHeader: &completeHeader)
            } catch HeaderInspectionNeed.wholeFile {
                // Deflated and encapsulated objects, and multi-frame objects
                // whose bytes are kept for decoding, need the complete file.
                let data = try readFile(url)
                return try inspectFrames(data: data, fileSize: data.count, url: url,
                                         cancellation: cancellation,
                                         retainingMultiFrameData: retainingMultiFrameData,
                                         inflationBudget: inflationBudget,
                                         completeHeader: &completeHeader)
            } catch DICOMLoadError.loadCancelled {
                throw DICOMLoadError.loadCancelled
            } catch DICOMLoadError.unsupportedTransferSyntax(let syntax) where completeHeader {
                // The header up to Pixel Data was read and still looks like a
                // slice. More pixel bytes cannot make the codec readable.
                // Before that, more of the header may show it is a picture.
                throw DICOMLoadError.unsupportedTransferSyntax(syntax)
            } catch {
                // A header that runs past the bytes read so far fails exactly
                // like a truncated file. Read more and parse again; the error
                // is final once the whole file has been read.
                // Once Pixel Data's header is present, or a complete source
                // attribute fails validation, more native pixel bytes cannot
                // repair the header.
                guard !completeHeader, header.count < reader.fileSize else { throw error }
                // Doubling a heap copy past this would read such an object
                // whole, parsing it again at every step, and parallel scan
                // workers would each hold one. The mapping pages in only the
                // element headers the parse visits.
                guard header.count < maximumIncrementalHeaderBytes else {
                    let data = try readFile(url)
                    completeHeader = true
                    return try inspectFrames(data: data, fileSize: data.count, url: url,
                                             cancellation: cancellation,
                                             retainingMultiFrameData: retainingMultiFrameData,
                                             inflationBudget: inflationBudget,
                                             completeHeader: &completeHeader)
                }
                let more = try reader.read(upTo: header.count)
                guard !more.isEmpty else { throw error }
                headerReadObserver?(more.count)
                header.append(more)
            }
        }
    }

    /// Parses the header held in `data`, the leading `data.count` bytes of a
    /// `fileSize`-byte object. Pixel offsets are validated against the file
    /// size, so a native object's pixel bytes need not have been read.
    private static func inspectFrames(
        data initial: Data, fileSize: Int, url: URL,
        cancellation: DICOMLoadCancellation,
        retainingMultiFrameData: Bool,
        inflationBudget: DICOMInflationBudget,
        completeHeader: inout Bool
    ) throws -> [DICOMFileMetadata] {
        try cancellation.throwIfCancellationRequested()
        var data = initial
        let isComplete = data.count >= fileSize
        // The byte count offsets are checked against: the file for native
        // objects, the inflated dataset for deflated ones.
        var availableBytes = fileSize
        var inflationOwner: DICOMInflatedDataset?
        defer { withExtendedLifetime(inflationOwner) {} }
        let hasPreamble = data.count >= 132 && data.ascii(at: 128, count: 4) == "DICM"
        var offset = hasPreamble ? 132 : 0
        var metadata = DICOMFileMetadata(url: url)
        // File Meta Information is always Explicit VR Little Endian, even
        // when the following dataset is big endian or deflated (PS3.10 7.1).
        var declaredSyntax = false
        var mediaStorageSOPClass = ""
        var fileMetaEnd: Int?
        while offset + 8 <= data.count, offset < (fileMetaEnd ?? data.count),
              try data.littleEndianUInt16(at: offset) == 0x0002 {
            let element = try data.littleEndianUInt16(at: offset + 2)
            let header = try elementHeader(in: data, at: offset, explicitVR: true)
            guard header.length != UInt32.max,
                  Int(header.length) <= data.count - header.valueOffset else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid file meta information"))
            }
            if element == 0x0000 {
                guard fileMetaEnd == nil, header.length == 4 else {
                    throw DICOMLoadError.malformedFile(String(localized: "invalid file meta group length"))
                }
                let remainingLength = Int(try data.littleEndianUInt32(at: header.valueOffset))
                let start = header.valueOffset + 4
                guard remainingLength <= data.count - start else {
                    throw DICOMLoadError.malformedFile(String(localized: "truncated file meta information"))
                }
                fileMetaEnd = start + remainingLength
            } else if element == 0x0002 {
                mediaStorageSOPClass = data.dicomString(at: header.valueOffset, length: Int(header.length))
            } else if element == 0x0010 {
                guard !declaredSyntax else { throw DICOMLoadError.malformedFile(String(localized: "duplicate transfer syntax")) }
                declaredSyntax = true
                metadata.transferSyntax = data.dicomString(at: header.valueOffset, length: Int(header.length))
            }
            offset = header.valueOffset + Int(header.length)
        }
        if let fileMetaEnd, offset != fileMetaEnd {
            throw DICOMLoadError.malformedFile(String(localized: "file meta elements do not match their group length"))
        }
        if !declaredSyntax {
            metadata.transferSyntax = data.looksLikeValueRepresentation(at: offset + 4)
                ? "1.2.840.10008.1.2.1" : "1.2.840.10008.1.2"
        }
        let explicitVR: Bool
        switch metadata.transferSyntax {
        case "1.2.840.10008.1.2": explicitVR = false
        case "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2":
            explicitVR = true
        case "1.2.840.10008.1.2.5":
            explicitVR = true
            // Encapsulated fragments interleave item headers with pixel bytes.
            guard isComplete else { throw HeaderInspectionNeed.wholeFile }
        case "1.2.840.10008.1.2.4.57", "1.2.840.10008.1.2.4.70":
            // JPEG Lossless: the fragment layout is read when a frame is
            // decoded, so a folder scan still reads only the header.
            explicitVR = true
        case "1.2.840.10008.1.2.1.99":
            explicitVR = true
            guard isComplete else { throw HeaderInspectionNeed.wholeFile }
            let inflated = try DICOMInflatedDataset(compressed: data, offset: offset,
                                                    cancellation: cancellation, budget: inflationBudget)
            inflationOwner = inflated
            if retainingMultiFrameData { metadata.inflatedDataset = inflated }
            metadata.deflatedDatasetOffset = offset
            metadata.inspectedFileMetaDigest = Data(SHA256.hash(data: data.prefix(offset)))
            data = inflated.data
            availableBytes = data.count
            offset = 0
        default:
            // The pixels cannot be decoded, but the header still tells a
            // picture saved beside the scan from a slice in a codec this
            // package does not read, so only the slice is reported.
            throw unsupportedCodecError(
                DICOMLoadError.unsupportedTransferSyntax(describedTransferSyntax(metadata.transferSyntax)),
                data: data, from: offset, fileSize: fileSize, metadata: metadata,
                mediaStorageSOPClass: mediaStorageSOPClass, completeHeader: &completeHeader)
        }
        let bigEndian = metadata.isBigEndian
        var specificCharacterSet = ""
        var shared: FunctionalGroupValues?
        var perFrame: [FunctionalGroupValues]?
        var fragments: [Range<Int>]?
        var encapsulatedJPEG = false

        while offset + 8 <= data.count {
            let group = try data.dicomUInt16(at: offset, bigEndian: bigEndian)
            let element = try data.dicomUInt16(at: offset + 2, bigEndian: bigEndian)
            let tag = (UInt32(group) << 16) | UInt32(element)
            let usesExplicitVR = explicitVR
            let header = try elementHeader(in: data, at: offset, explicitVR: usesExplicitVR, bigEndian: bigEndian)
            if tag == 0x7FE0_0010 {
                metadata.inspectedHeaderLength = header.valueOffset
                completeHeader = true
            }
            if tag == 0x5200_9229 || tag == 0x5200_9230 {
                let sequence = try sequenceItems(in: data, header: header, explicitVR: usesExplicitVR, bigEndian: bigEndian)
                if tag == 0x5200_9229 {
                    guard shared == nil, sequence.items.count == 1 else {
                        throw DICOMLoadError.malformedFile(String(localized: "invalid shared functional groups"))
                    }
                    shared = try functionalGroupValues(in: data, item: sequence.items[0], explicitVR: usesExplicitVR, bigEndian: bigEndian)
                } else {
                    guard perFrame == nil else {
                        throw DICOMLoadError.malformedFile(String(localized: "duplicate per-frame functional groups"))
                    }
                    perFrame = try sequence.items.map {
                        try functionalGroupValues(in: data, item: $0, explicitVR: usesExplicitVR, bigEndian: bigEndian)
                    }
                }
                offset = sequence.end
                continue
            }
            if tag == 0x7FE0_0010, header.length == UInt32.max {
                if metadata.isRLECompressed {
                    fragments = try rleFrameRanges(in: data, from: header.valueOffset, frameCount: metadata.numberOfFrames)
                } else if metadata.isJPEGLosslessCompressed {
                    // Record where the encapsulated value starts and how far
                    // the file runs. The Basic Offset Table and fragments are
                    // walked when the frame is decoded, never during a scan.
                    guard header.valueOffset < availableBytes else {
                        throw DICOMLoadError.malformedFile(String(localized: "invalid or truncated pixel data"))
                    }
                    metadata.pixelDataOffset = header.valueOffset
                    metadata.pixelDataLength = availableBytes - header.valueOffset
                    metadata.pixelDataValueOffset = header.valueOffset
                    metadata.pixelDataValueLength = metadata.pixelDataLength
                    metadata.pixelDataVR = header.valueRepresentation ?? "OB"
                    encapsulatedJPEG = true
                } else {
                    // The header before Pixel Data is complete, so it still
                    // says whether this unreadable object could be a slice.
                    throw undecodableObjectError(
                        DICOMLoadError.unsupportedPixelFormat(String(localized: "encapsulated pixel data")),
                        metadata: metadata,
                        sopClass: mediaStorageSOPClass.isEmpty ? metadata.sopClassUID : mediaStorageSOPClass,
                        hasFunctionalGroups: shared != nil || perFrame != nil, hasPerFrameGroups: perFrame != nil)
                }
                break
            }
            if header.length == UInt32.max {
                let unknown = header.isUndefinedLengthUnknown
                offset = try skipUndefinedContainer(in: data, from: header.valueOffset,
                                                   explicitVR: usesExplicitVR && !unknown, bigEndian: bigEndian && !unknown,
                                                   delimiterElement: 0xE0DD)
                continue
            }
            let length = Int(header.length)
            // Pixel Data is recorded, never read, so its bounds come from the
            // file size; every other value must lie within the bytes read.
            let bound = tag == 0x7FE0_0010 ? availableBytes : data.count
            guard header.valueOffset <= bound, length <= bound - header.valueOffset else {
                throw DICOMLoadError.malformedFile(metadata.url.lastPathComponent)
            }
            do {
                try applyValue(tag: tag, header: header, data: data, metadata: &metadata,
                               specificCharacterSet: &specificCharacterSet)
            } catch {
                // The value's bounds were checked above. Invalid orientation,
                // calibration or pixel-encoding values are definitive even
                // before Pixel Data, so do not reread the full object.
                completeHeader = true
                throw error
            }
            offset = header.valueOffset + length
            if tag == 0x7FE0_0010 { break }
        }

        // A complete object without a Pixel Data element that declares
        // itself a report, a key-object note, a presentation state or a
        // document is not an image. The declaration matters: a slice cut
        // short before its Pixel Data also ends without one.
        if isComplete, metadata.inspectedHeaderLength == 0,
           nonImageModalities.contains(metadata.modality.uppercased()) || isNonImageStorageClass(mediaStorageSOPClass) {
            throw DICOMLoadError.notAnImage(url.lastPathComponent)
        }
        do {
            guard metadata.numberOfFrames > 0,
                  perFrame == nil || perFrame?.count == metadata.numberOfFrames else {
                throw DICOMLoadError.malformedFile(String(localized: "per-frame geometry count does not match Number of Frames"))
            }
            if metadata.numberOfFrames > 1, perFrame == nil {
                throw DICOMLoadError.inconsistentSeries(String(localized: "multi-frame images require per-frame patient geometry"))
            }
            if retainingMultiFrameData, metadata.numberOfFrames > 1, !isComplete {
                throw HeaderInspectionNeed.wholeFile
            }
            let frameRanges: [Range<Int>]
            if metadata.isRLECompressed {
                guard let fragments else { throw DICOMLoadError.malformedFile(String(localized: "RLE pixel data must be encapsulated")) }
                frameRanges = fragments
            } else if metadata.isJPEGLosslessCompressed {
                guard encapsulatedJPEG else {
                    throw DICOMLoadError.malformedFile(String(localized: "JPEG pixel data must be encapsulated"))
                }
                // Every frame shares the encapsulated value; `frameIndex` selects
                // its fragments at decode time.
                let encapsulated = metadata.pixelDataOffset..<(metadata.pixelDataOffset + metadata.pixelDataLength)
                frameRanges = [Range<Int>](repeating: encapsulated, count: metadata.numberOfFrames)
            } else {
                let (pixels, pixelOverflow) = metadata.rows.multipliedReportingOverflow(by: metadata.columns)
                let (bytes, byteOverflow) = pixels.multipliedReportingOverflow(by: metadata.bitsAllocated / 8)
                let (total, totalOverflow) = bytes.multipliedReportingOverflow(by: metadata.numberOfFrames)
                guard !pixelOverflow, !byteOverflow, !totalOverflow, bytes > 0,
                      metadata.pixelDataOffset > 0, metadata.pixelDataOffset <= availableBytes,
                      total <= metadata.pixelDataLength,
                      metadata.pixelDataLength <= availableBytes - metadata.pixelDataOffset else {
                    throw DICOMLoadError.malformedFile(metadata.numberOfFrames > 1
                        ? String(localized: "invalid or truncated multi-frame pixel data")
                        : String(localized: "invalid or truncated pixel data"))
                }
                if metadata.isBigEndian, metadata.pixelDataVR == "OW",
                   !metadata.pixelDataLength.isMultiple(of: 2) {
                    throw DICOMLoadError.malformedFile(String(localized: "big-endian word data has an odd value length"))
                }
                frameRanges = (0..<metadata.numberOfFrames).map {
                    let start = metadata.pixelDataOffset + $0 * bytes
                    return start..<(start + bytes)
                }
            }
            if retainingMultiFrameData, metadata.numberOfFrames > 1, metadata.inflatedDataset == nil {
                metadata.multiFrameData = data
            }
            if metadata.inflatedDataset == nil, metadata.multiFrameData == nil {
                metadata.inspectedHeaderDigest = Data(SHA256.hash(data: data.prefix(metadata.inspectedHeaderLength)))
            }
            return try frameRanges.enumerated().map { index, range in
                var frame = metadata
                frame.frameIndex = index
                frame.pixelDataOffset = range.lowerBound
                frame.pixelDataLength = range.count
                let local = perFrame?[index]
                guard shared?.macros.isDisjoint(with: local?.macros ?? []) != false else {
                    throw DICOMLoadError.inconsistentSeries(String(localized: "a functional group occurs in both shared and per-frame metadata"))
                }
                if metadata.numberOfFrames > 1, local?.values[0x0020_0032] == nil {
                    throw DICOMLoadError.inconsistentSeries(String(localized: "every frame requires Image Position (Patient)"))
                }
                for values in [shared?.values ?? [:], local?.values ?? [:]] {
                    for (tag, header) in values {
                        try applyValue(tag: tag, header: header, data: data, metadata: &frame,
                                       specificCharacterSet: &specificCharacterSet)
                    }
                }
                do {
                    try validate(frame, availableBytes: availableBytes)
                } catch let error as DICOMLoadError where frame.orientation == nil && frame.imagePosition == nil {
                    // A complete image with neither slice position nor
                    // orientation is a picture, not a slice that failed to
                    // read. One that lacks only one of them may be a damaged
                    // slice and still counts as one. The reason is kept for
                    // when nothing else in the folder explains itself.
                    switch error {
                    case .notAnImage, .notASlice, .loadCancelled: throw error
                    default: throw DICOMLoadError.notASlice(url.lastPathComponent, reason: error)
                    }
                }
                return frame
            }
        } catch let error as DICOMLoadError {
            // A secondary capture (a screenshot or other picture the scanner
            // software saves beside the slices) whose header and Pixel Data
            // are complete is not a slice, whatever else stops it loading.
            // One cut short, or that cannot be read, still counts as a slice.
            switch error {
            case .notAnImage, .loadCancelled, .decompressionMemoryLimit, .fileCouldNotBeRead:
                throw error
            default:
                let sopClass = mediaStorageSOPClass.isEmpty ? metadata.sopClassUID : mediaStorageSOPClass
                if isSecondaryCaptureClass(sopClass),
                   hasCompletePixelData(metadata, availableBytes: availableBytes, rleFragmentsFound: fragments != nil) {
                    throw DICOMLoadError.notASlice(url.lastPathComponent, reason: nil)
                }
                // A complete multi-frame object with no per-frame positions
                // is a picture sequence, not a stack of slices.
                if metadata.numberOfFrames > 1, perFrame == nil,
                   hasCompletePixelData(metadata, availableBytes: availableBytes, rleFragmentsFound: fragments != nil) {
                    throw DICOMLoadError.notASlice(url.lastPathComponent, reason: error)
                }
                throw error
            }
        }
    }

    /// Thrown while parsing a header prefix when the object can only be
    /// inspected from its complete bytes.
    private enum HeaderInspectionNeed: Error {
        case wholeFile
    }

    /// Reads a file's leading bytes in growing steps without mapping or
    /// loading the rest.
    private final class HeaderReader {
        private let handle: FileHandle
        private let name: String
        private var consumed = 0
        let fileSize: Int

        init(url: URL) throws {
            guard let handle = try? FileHandle(forReadingFrom: url),
                  let end = try? handle.seekToEnd(),
                  (try? handle.seek(toOffset: 0)) != nil else {
                throw DICOMLoadError.fileCouldNotBeRead(url.lastPathComponent)
            }
            self.handle = handle
            name = url.lastPathComponent
            fileSize = Int(clamping: end)
        }

        deinit { try? handle.close() }

        /// The next `count` bytes, fewer at the end of the file.
        func read(upTo count: Int) throws -> Data {
            guard consumed < fileSize else { return Data() }
            do {
                let data = try handle.read(upToCount: min(max(count, 1), fileSize - consumed)) ?? Data()
                consumed += data.count
                return data
            } catch { throw DICOMLoadError.fileCouldNotBeRead(name) }
        }
    }

    private static func applyValue(
        tag: UInt32, header: ElementHeader, data: Data,
        metadata: inout DICOMFileMetadata, specificCharacterSet: inout String
    ) throws {
        let length = Int(header.length)
        if [0x0028_0002, 0x0028_0010, 0x0028_0011, 0x0028_0100,
            0x0028_0101, 0x0028_0102, 0x0028_0103].contains(tag), length != 2 {
            throw DICOMLoadError.malformedFile(String(localized: "invalid pixel-encoding value length"))
        }
        // Text never refuses a study. A value that cannot be decoded from
        // its declared character set stays empty.
        func text() -> String {
            data.dicomText(at: header.valueOffset, length: length, characterSet: specificCharacterSet) ?? ""
        }
        switch tag {
        case 0x0008_0005:
            specificCharacterSet = data.dicomString(at: header.valueOffset, length: length)
        case 0x0008_0016:
            metadata.sopClassUID = data.dicomString(at: header.valueOffset, length: length)
        case 0x0008_0018:
            metadata.sopInstanceUID = data.dicomString(at: header.valueOffset, length: length)
        case 0x0008_0008:
            metadata.imageType = data.dicomString(at: header.valueOffset, length: length).uppercased()
        case 0x0008_0060:
            metadata.modality = data.dicomString(at: header.valueOffset, length: length)
        case 0x0008_103E:
            metadata.seriesDescription = text()
        case 0x0010_0020:
            metadata.patientIdentifier = text()
        case 0x0020_000D:
            metadata.studyInstanceUID = data.dicomString(at: header.valueOffset, length: length)
        case 0x0018_0050:
            // Slice Thickness is Type 2 in the Image Plane Module: the
            // element must exist there, but a zero-length value is legal.
            // Slice positions still provide calibrated inter-slice
            // spacing, so do not discard an otherwise usable series.
            guard !data.dicomString(at: header.valueOffset, length: length).isEmpty else {
                break
            }
            guard let thickness = data.firstDICOMDouble(at: header.valueOffset, length: length),
                  thickness >= 0 else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid slice thickness"))
            }
            // Some exporters write 0 for "unknown"; treat it like an empty value.
            if thickness > 0 { metadata.sliceThickness = thickness }
        case 0x0018_0088:
            guard !data.dicomString(at: header.valueOffset, length: length).isEmpty else {
                break
            }
            guard let spacing = data.firstDICOMDouble(at: header.valueOffset, length: length),
                  spacing >= 0 else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid spacing between slices"))
            }
            if spacing > 0 { metadata.spacingBetweenSlices = spacing }
        case 0x0020_000E:
            metadata.seriesInstanceUID = data.dicomString(at: header.valueOffset, length: length)
        case 0x0020_0052:
            let uid = data.dicomString(at: header.valueOffset, length: length)
            metadata.frameOfReferenceUID = uid.isEmpty ? nil : uid
        case 0x0020_0013:
            // Instance Number may be empty (Type 2). Physical positions
            // still determine slice order without inventing an IS value.
            guard !data.dicomString(at: header.valueOffset, length: length).isEmpty else { break }
            guard let instanceNumber = data.firstDICOMInt(
                at: header.valueOffset,
                length: length
            ) else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid instance number"))
            }
            metadata.instanceNumber = instanceNumber
        case 0x0020_0032:
            let values = data.dicomDoubles(at: header.valueOffset, length: length)
            guard values.count == 3 else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid image position"))
            }
            metadata.imagePosition = Vector3(x: values[0], y: values[1], z: values[2])
        case 0x0020_0037:
            let values = data.dicomDoubles(at: header.valueOffset, length: length)
            guard values.count == 6 else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid image orientation"))
            }
            let rawRow = Vector3(x: values[0], y: values[1], z: values[2])
            let rawColumn = Vector3(x: values[3], y: values[4], z: values[5])
            // Direction cosines must already be unit vectors. Validate
            // before normalising so corrupt geometry such as (100, 0, 0)
            // is not silently made to look calibrated.
            guard abs(rawRow.magnitude - 1) <= 0.01,
                  abs(rawColumn.magnitude - 1) <= 0.01 else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid image orientation"))
            }
            let row = rawRow.normalized
            let column = rawColumn.normalized
            guard row.magnitude > 0.99,
                  column.magnitude > 0.99,
                  abs(row.dot(column)) <= 0.001,
                  Vector3.cross(row, column).magnitude > 0.99 else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid image orientation"))
            }
            metadata.orientation = DICOMOrientation(
                rowDirection: row,
                columnDirection: column
            )
        case 0x0028_0002:
            metadata.samplesPerPixel = Int(try data.dicomUInt16(at: header.valueOffset, bigEndian: metadata.isBigEndian))
        case 0x0028_0004:
            metadata.photometricInterpretation = data.dicomString(at: header.valueOffset, length: length)
        case 0x0028_0008:
            guard let numberOfFrames = data.firstDICOMInt(
                at: header.valueOffset,
                length: length
            ), numberOfFrames > 0 else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid frame count"))
            }
            metadata.numberOfFrames = numberOfFrames
        case 0x0028_0010:
            metadata.rows = Int(try data.dicomUInt16(at: header.valueOffset, bigEndian: metadata.isBigEndian))
        case 0x0028_0011:
            metadata.columns = Int(try data.dicomUInt16(at: header.valueOffset, bigEndian: metadata.isBigEndian))
        case 0x0028_0030:
            let values = data.dicomDoubles(at: header.valueOffset, length: length)
            guard values.count == 2, values[0] > 0, values[1] > 0 else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid pixel spacing"))
            }
            metadata.pixelSpacingRow = values[0]
            metadata.pixelSpacingColumn = values[1]
        case 0x0028_0100:
            metadata.bitsAllocated = Int(try data.dicomUInt16(at: header.valueOffset, bigEndian: metadata.isBigEndian))
        case 0x0028_0101:
            metadata.bitsStored = Int(try data.dicomUInt16(at: header.valueOffset, bigEndian: metadata.isBigEndian))
        case 0x0028_0102:
            metadata.highBit = Int(try data.dicomUInt16(at: header.valueOffset, bigEndian: metadata.isBigEndian))
        case 0x0028_0103:
            let representation = try data.dicomUInt16(at: header.valueOffset, bigEndian: metadata.isBigEndian)
            guard representation <= 1 else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid pixel representation"))
            }
            metadata.isSigned = representation == 1
        case 0x0028_0120 where length == 2:
            metadata.pixelPaddingValue = try data.dicomUInt16(at: header.valueOffset, bigEndian: metadata.isBigEndian)
        case 0x0028_0121 where length == 2:
            metadata.pixelPaddingRangeLimit = try data.dicomUInt16(at: header.valueOffset, bigEndian: metadata.isBigEndian)
        case 0x0028_1050:
            metadata.windowCenter = data.firstDICOMDouble(at: header.valueOffset, length: length)
        case 0x0028_1051:
            metadata.windowWidth = data.firstDICOMDouble(at: header.valueOffset, length: length)
        case 0x0028_1052:
            guard let intercept = data.firstDICOMDouble(at: header.valueOffset, length: length) else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid rescale intercept"))
            }
            metadata.rescaleIntercept = intercept
        case 0x0028_1053:
            guard let slope = data.firstDICOMDouble(at: header.valueOffset, length: length),
                  slope != 0 else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid rescale slope"))
            }
            metadata.rescaleSlope = slope
        case 0x0028_1054:
            let value = data.dicomString(at: header.valueOffset, length: length)
            metadata.rescaleType = value.isEmpty ? nil : value
        case 0x7FE0_0010:
            metadata.pixelDataOffset = header.valueOffset
            metadata.pixelDataLength = length
            metadata.pixelDataValueOffset = header.valueOffset
            metadata.pixelDataValueLength = length
            metadata.pixelDataVR = header.valueRepresentation ?? "OW"
        default:
            break
        }
    }

    private static func validate(_ metadata: DICOMFileMetadata, availableBytes: Int) throws {
        // A colour picture (a screenshot, a photograph) is never a CT slice,
        // whatever else its header lacks.
        if metadata.samplesPerPixel > 1 || colourPhotometricInterpretations.contains(metadata.photometricInterpretation) {
            throw DICOMLoadError.notAnImage(metadata.url.lastPathComponent)
        }
        guard metadata.rows > 0,
              metadata.columns > 0,
              metadata.pixelDataLength > 0,
              metadata.bitsAllocated > 0 else {
            throw DICOMLoadError.malformedFile(metadata.url.lastPathComponent)
        }
        // Exported STL vertices are placed in DICOM patient space. That
        // requires the source Image Plane attributes (PS3.3 C.7.6.2), not an
        // assumed spacing or standard axial orientation.
        guard metadata.pixelSpacingRow.isFinite, metadata.pixelSpacingColumn.isFinite,
              metadata.pixelSpacingRow > 0, metadata.pixelSpacingColumn > 0,
              metadata.orientation != nil, metadata.imagePosition != nil else {
            throw DICOMLoadError.inconsistentSeries(
                String(localized: "physical measurement requires Pixel Spacing, Image Orientation (Patient), and Image Position (Patient) on every image")
            )
        }
        guard metadata.samplesPerPixel == 1,
              ["MONOCHROME1", "MONOCHROME2"].contains(metadata.photometricInterpretation) else {
            throw DICOMLoadError.unsupportedPixelFormat(metadata.photometricInterpretation)
        }
        guard metadata.bitsAllocated == 8 || metadata.bitsAllocated == 16 else {
            throw DICOMLoadError.unsupportedPixelFormat(String(localized: "\(metadata.bitsAllocated)-bit allocation"))
        }
        guard metadata.bitsStored > 0,
              metadata.bitsStored <= metadata.bitsAllocated,
              metadata.highBit >= metadata.bitsStored - 1,
              metadata.highBit < metadata.bitsAllocated else {
            throw DICOMLoadError.unsupportedPixelFormat(String(localized:
                "Bits Stored \(metadata.bitsStored) and High Bit \(metadata.highBit) are invalid for \(metadata.bitsAllocated)-bit allocation"))
        }
        if metadata.isBigEndian {
            guard ["OB", "OW"].contains(metadata.pixelDataVR),
                  metadata.bitsAllocated == 8 || metadata.pixelDataVR == "OW" else {
                throw DICOMLoadError.unsupportedPixelFormat(String(localized: "big-endian pixel data must use the declared OB/OW word encoding"))
            }
        }

        _ = try validatedPixelCount(metadata, availableBytes: availableBytes)
        // Resampling and surface building use Float. Reject an affine map that
        // would overflow those buffers before any volume is allocated.
        let bias = metadata.isSigned ? Double(1 << (metadata.bitsStored - 1)) : 0
        let intercept = metadata.rescaleIntercept - bias * metadata.rescaleSlope
        let maximum = Double((1 << metadata.bitsStored) - 1)
        guard Float(metadata.rescaleSlope).isFinite, Float(metadata.rescaleSlope) != 0,
              Float(intercept).isFinite,
              Float(maximum * metadata.rescaleSlope).isFinite,
              Float(maximum * metadata.rescaleSlope + intercept).isFinite else {
            throw DICOMLoadError.malformedFile(String(localized: "rescale exceeds supported numeric range"))
        }
    }

    private static func validatedPixelCount(_ metadata: DICOMFileMetadata, availableBytes: Int) throws -> Int {
        let (count, countOverflow) = metadata.rows.multipliedReportingOverflow(by: metadata.columns)
        let (bytes, byteOverflow) = count.multipliedReportingOverflow(by: metadata.bitsAllocated / 8)
        guard metadata.rows > 0, metadata.columns > 0, !countOverflow, !byteOverflow,
              metadata.bitsAllocated == 8 || metadata.bitsAllocated == 16,
              metadata.bitsStored > 0, metadata.bitsStored <= metadata.bitsAllocated,
              metadata.highBit >= metadata.bitsStored - 1, metadata.highBit < metadata.bitsAllocated,
              metadata.pixelDataOffset >= 0, metadata.pixelDataOffset <= availableBytes,
              metadata.pixelDataLength > 0,
              metadata.isEncapsulated || bytes <= metadata.pixelDataLength,
              metadata.pixelDataLength <= availableBytes - metadata.pixelDataOffset else {
            throw DICOMLoadError.malformedFile(String(localized: "invalid or truncated pixel data"))
        }
        return count
    }

    /// The series loader shares this read across all selected frames of an
    /// object, then releases it when that object's frames finish.
    static func withPixelData<Result>(
        from metadata: DICOMFileMetadata,
        cancellation: DICOMLoadCancellation = DICOMLoadCancellation(),
        inflationBudget: DICOMInflationBudget = .shared,
        _ body: (Data) throws -> Result
    ) throws -> Result {
        try cancellation.throwIfCancellationRequested()
        if let inflated = metadata.inflatedDataset {
            return try withExtendedLifetime(inflated) { try body(inflated.data) }
        }
        if let data = metadata.multiFrameData { return try body(data) }
        func decode(_ data: Data) throws -> Result {
            if let expected = metadata.inspectedHeaderDigest {
                guard metadata.inspectedHeaderLength > 0, metadata.inspectedHeaderLength <= data.count,
                      Data(SHA256.hash(data: data.prefix(metadata.inspectedHeaderLength))) == expected else {
                    throw DICOMLoadError.malformedFile(metadata.url.lastPathComponent)
                }
            }
            return try body(data)
        }
        let data = try readFile(metadata.url)
        if let offset = metadata.deflatedDatasetOffset {
            guard offset > 0, offset <= data.count,
                  Data(SHA256.hash(data: data.prefix(offset))) == metadata.inspectedFileMetaDigest else {
                throw DICOMLoadError.malformedFile(metadata.url.lastPathComponent)
            }
            let inflated = try DICOMInflatedDataset(compressed: data, offset: offset,
                                                    cancellation: cancellation, budget: inflationBudget)
            // The reservation must cover the whole parallel decode, not just
            // inflation: Data alone would keep bytes alive without their budget.
            return try withExtendedLifetime(inflated) { try decode(inflated.data) }
        }
        return try decode(data)
    }

    private static func readFile(_ url: URL) throws -> Data {
        do { return try Data(contentsOf: url, options: [.mappedIfSafe]) }
        catch { throw DICOMLoadError.fileCouldNotBeRead(url.lastPathComponent) }
    }

    /// Secondary Capture Image Storage and its multi-frame forms (PS3.4 B.5):
    /// pictures saved by software, such as screenshots.
    static func isSecondaryCaptureClass(_ uid: String) -> Bool {
        let base = "1.2.840.10008.5.1.4.1.1.7"
        return uid == base || ["1", "2", "3", "4"].contains { uid == "\(base).\($0)" }
    }

    /// Visible Light image storage (PS3.4 B.5): photographs, endoscopic and
    /// microscopic pictures, never slices of a scan.
    static func isVisibleLightClass(_ uid: String) -> Bool {
        uid.hasPrefix("1.2.840.10008.5.1.4.1.1.77.1.")
    }

    /// Walks the header of an object whose transfer syntax cannot be decoded
    /// up to Pixel Data, then counts it as a readable object would be: a
    /// colour picture is not an image, and a secondary capture, a photograph
    /// or an image without slice geometry is not a slice. Anything that
    /// could be a slice keeps `codecError`, so the user is still warned.
    /// A header that cannot be walked keeps it too; `completeHeader` stays
    /// false until Pixel Data is reached, so a short read asks for more.
    private static func unsupportedCodecError(
        _ codecError: DICOMLoadError, data: Data, from start: Int, fileSize: Int,
        metadata initial: DICOMFileMetadata, mediaStorageSOPClass: String,
        completeHeader: inout Bool
    ) -> DICOMLoadError {
        // Standard compressed transfer syntaxes encode the dataset in
        // Explicit VR Little Endian. One that does not, such as a deflated
        // one, fails the walk and keeps `codecError`.
        var metadata = initial
        var specificCharacterSet = ""
        var offset = start
        var shared = false
        var perFrame = false
        do {
            while offset + 8 <= data.count {
                let group = try data.littleEndianUInt16(at: offset)
                let element = try data.littleEndianUInt16(at: offset + 2)
                let tag = (UInt32(group) << 16) | UInt32(element)
                let header = try elementHeader(in: data, at: offset, explicitVR: true)
                if tag == 0x5200_9229 { shared = true }
                if tag == 0x5200_9230 { perFrame = true }
                if tag == 0x7FE0_0010 {
                    guard header.valueOffset < fileSize else { return codecError }
                    completeHeader = true
                    let sopClass = mediaStorageSOPClass.isEmpty ? metadata.sopClassUID : mediaStorageSOPClass
                    return undecodableObjectError(codecError, metadata: metadata, sopClass: sopClass,
                                                  hasFunctionalGroups: shared || perFrame, hasPerFrameGroups: perFrame)
                }
                if header.length == UInt32.max {
                    let unknown = header.isUndefinedLengthUnknown
                    offset = try skipUndefinedContainer(in: data, from: header.valueOffset, explicitVR: !unknown,
                                                       delimiterElement: 0xE0DD)
                    continue
                }
                let length = Int(header.length)
                guard header.valueOffset <= data.count, length <= data.count - header.valueOffset else {
                    return codecError
                }
                try applyValue(tag: tag, header: header, data: data, metadata: &metadata,
                               specificCharacterSet: &specificCharacterSet)
                offset = header.valueOffset + length
            }
        } catch {
            return codecError
        }
        return codecError
    }

    /// How an object whose complete header was read but whose pixels cannot
    /// be decoded is counted, by the tests a readable object meets: colour
    /// is not an image; a secondary capture, a photograph, an image with
    /// neither slice position nor orientation, or a multi-frame object
    /// without per-frame geometry is not a slice. The reason is kept, so a
    /// picture passed on its own still names what could not be read.
    private static func undecodableObjectError(
        _ error: DICOMLoadError, metadata: DICOMFileMetadata, sopClass: String,
        hasFunctionalGroups: Bool, hasPerFrameGroups: Bool
    ) -> DICOMLoadError {
        let name = metadata.url.lastPathComponent
        if metadata.samplesPerPixel > 1 || colourPhotometricInterpretations.contains(metadata.photometricInterpretation) {
            return .notAnImage(name)
        }
        if isSecondaryCaptureClass(sopClass) || isVisibleLightClass(sopClass) {
            return .notASlice(name, reason: error)
        }
        if metadata.numberOfFrames > 1, !hasPerFrameGroups {
            return .notASlice(name, reason: error)
        }
        if !hasFunctionalGroups, metadata.orientation == nil, metadata.imagePosition == nil {
            return .notASlice(name, reason: error)
        }
        return error
    }

    /// Whether the object's Pixel Data element is present and lies wholly
    /// within the file, and (for native data) holds every declared frame.
    /// A file cut short fails this; a complete picture passes it.
    private static func hasCompletePixelData(
        _ metadata: DICOMFileMetadata, availableBytes: Int, rleFragmentsFound: Bool
    ) -> Bool {
        guard metadata.inspectedHeaderLength > 0 else { return false }
        if metadata.isRLECompressed { return rleFragmentsFound }
        guard metadata.pixelDataOffset > 0, metadata.pixelDataLength > 0,
              metadata.pixelDataOffset <= availableBytes,
              metadata.pixelDataLength <= availableBytes - metadata.pixelDataOffset else { return false }
        if metadata.isEncapsulated { return true }
        let (pixels, pixelOverflow) = metadata.rows.multipliedReportingOverflow(by: metadata.columns)
        let (bytes, byteOverflow) = pixels.multipliedReportingOverflow(by: max(metadata.bitsAllocated, 8) / 8)
        let (total, totalOverflow) = bytes.multipliedReportingOverflow(by: metadata.numberOfFrames)
        return !pixelOverflow && !byteOverflow && !totalOverflow && bytes > 0 && total <= metadata.pixelDataLength
    }

    /// Modality (0008,0060) values of objects that hold no image.
    private static let nonImageModalities: Set<String> = [
        "SR", "KO", "PR", "DOC", "REG", "PLAN", "FID", "RTPLAN", "RTSTRUCT", "RTRECORD"
    ]

    /// Photometric Interpretation values of colour images (PS3.3 C.7.6.3.1.2).
    private static let colourPhotometricInterpretations: Set<String> = [
        "RGB", "PALETTE COLOR", "YBR_FULL", "YBR_FULL_422", "YBR_PARTIAL_422", "YBR_PARTIAL_420",
        "YBR_ICT", "YBR_RCT", "HSV", "ARGB", "CMYK"
    ]

    /// Whether the bytes start like a ZIP archive (local file header, or the
    /// end record of an empty archive).
    static func isZipArchive(_ prefix: Data) -> Bool {
        guard prefix.count >= 4 else { return false }
        let start = Array(prefix.prefix(4))
        return start == [0x50, 0x4B, 0x03, 0x04] || start == [0x50, 0x4B, 0x05, 0x06]
    }

    /// Media Storage SOP Class UID (0002,0002) from a Part 10 file meta
    /// header held in `data`; nil when there is none or it cannot be read.
    static func mediaStorageSOPClassUID(in data: Data) -> String? {
        guard data.count >= 132, data.ascii(at: 128, count: 4) == "DICM" else { return nil }
        var offset = 132
        while offset + 8 <= data.count, (try? data.littleEndianUInt16(at: offset)) == 0x0002 {
            guard let element = try? data.littleEndianUInt16(at: offset + 2),
                  let header = try? elementHeader(in: data, at: offset, explicitVR: true),
                  header.length != UInt32.max,
                  Int(header.length) <= data.count - header.valueOffset else { return nil }
            if element == 0x0002 { return data.dicomString(at: header.valueOffset, length: Int(header.length)) }
            offset = header.valueOffset + Int(header.length)
        }
        return nil
    }

    /// SOP classes that never hold an image: structured reports (including
    /// dose reports and key-object notes), presentation states, encapsulated
    /// documents, raw data and spatial registrations, radiotherapy objects
    /// and waveforms.
    static func isNonImageStorageClass(_ uid: String) -> Bool {
        let families = ["1.2.840.10008.5.1.4.1.1.88", "1.2.840.10008.5.1.4.1.1.11",
                        "1.2.840.10008.5.1.4.1.1.104", "1.2.840.10008.5.1.4.1.1.66",
                        "1.2.840.10008.5.1.4.1.1.481", "1.2.840.10008.5.1.4.1.1.9"]
        return families.contains { uid == $0 || uid.hasPrefix($0 + ".") }
    }

    /// Reads at most `count` leading bytes without mapping or loading the rest.
    private static func readPrefix(_ url: URL, count: Int) throws -> Data {
        do {
            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            return try handle.read(upToCount: count) ?? Data()
        } catch {
            throw DICOMLoadError.malformedFile(url.lastPathComponent)
        }
    }

    /// Whether a file starts with the PS3.10 preamble and `DICM` prefix, so a
    /// folder scan can tell a rejected DICOM object from an unrelated file.
    static func hasPart10Preamble(url: URL) -> Bool {
        guard let prefix = try? readPrefix(url, count: 132), prefix.count == 132 else { return false }
        return prefix.ascii(at: 128, count: 4) == "DICM"
    }

    static func decodePixels(
        from metadata: DICOMFileMetadata,
        data: Data,
        jpegFragments: [Range<Int>]? = nil,
        isCancelled: @Sendable () -> Bool = { false },
        into destination: UnsafeMutableBufferPointer<UInt16>
    ) throws -> (minimumStored: UInt16, maximumStored: UInt16) {
        try checkDecodeCancellation(isCancelled)
        let pixelCount = try validatedPixelCount(metadata, availableBytes: data.count)
        guard destination.count >= pixelCount, let output = destination.baseAddress else {
            throw DICOMLoadError.malformedFile(String(localized: "pixel destination is too small"))
        }
        if metadata.isRLECompressed {
            return try decodeRLE(from: metadata, data: data, pixelCount: pixelCount,
                                 isCancelled: isCancelled, into: destination)
        }
        if metadata.isJPEGLosslessCompressed {
            return try decodeJPEGLossless(from: metadata, data: data, pixelCount: pixelCount,
                                         fragments: jpegFragments, isCancelled: isCancelled, into: destination)
        }
        let bytesPerPixel = metadata.bitsAllocated / 8
        let lowBit = max(0, metadata.highBit - metadata.bitsStored + 1)
        let bitsStored = min(max(metadata.bitsStored, 1), 16)
        let mask: UInt16 = bitsStored == 16 ? .max : UInt16((1 << bitsStored) - 1)
        // Biasing signed values by the sign bit turns two's complement into a
        // monotone unsigned range, so modality value stays affine in the stored
        // value and the whole pipeline can window through one lookup table.
        let signBias: UInt16 = metadata.isSigned ? UInt16(1 << (bitsStored - 1)) : 0
        // Keep cancellation outside the native kernels, bounding a frame's
        // work without blocking the compiler's copy/range vectorization.
        let canonicalWords = bytesPerPixel == 2 && !metadata.isBigEndian
            && lowBit == 0 && mask == .max && signBias == 0
        let swappedBytes = bytesPerPixel == 1 && metadata.isBigEndian && metadata.pixelDataVR == "OW"
        let relativeStart = metadata.pixelDataOffset - metadata.pixelDataValueOffset
        if swappedBytes {
            // OW swaps words across the complete value, even when a frame
            // starts on the second byte of a word.
            let maximumAddress = (relativeStart + pixelCount - 1) | 1
            guard relativeStart >= 0, maximumAddress < metadata.pixelDataValueLength,
                  metadata.pixelDataValueOffset >= 0,
                  metadata.pixelDataValueLength <= data.count - metadata.pixelDataValueOffset else {
                throw DICOMLoadError.malformedFile(String(localized: "truncated big-endian 8-bit word data"))
            }
        }
        var minimum = UInt16.max, maximum = UInt16.min
        try data.withUnsafeBytes { rawBuffer in
            let source = rawBuffer.baseAddress! + metadata.pixelDataOffset
            for start in stride(from: 0, to: pixelCount, by: 65_536) {
                try checkDecodeCancellation(isCancelled)
                let count = min(65_536, pixelCount - start)
                let range: (minimumStored: UInt16, maximumStored: UInt16)
                if canonicalWords {
                    range = copyNativeWords(from: source + start * 2, count: count, into: output + start)
                } else if swappedBytes {
                    range = decodeNativeWordBytes(from: rawBuffer.baseAddress! + metadata.pixelDataValueOffset,
                                                  start: relativeStart + start, count: count,
                                                  lowBit: lowBit, mask: mask, signBias: signBias, into: output + start)
                } else {
                    range = decodeNativeValues(from: source + start * bytesPerPixel, count: count,
                                               bytesPerPixel: bytesPerPixel, bigEndian: metadata.isBigEndian,
                                               lowBit: lowBit, mask: mask, signBias: signBias, into: output + start)
                }
                minimum = min(minimum, range.minimumStored)
                maximum = max(maximum, range.maximumStored)
            }
        }
        try checkDecodeCancellation(isCancelled)
        return (minimum, maximum)
    }

    private static func copyNativeWords(
        from source: UnsafeRawPointer, count: Int, into output: UnsafeMutablePointer<UInt16>
    ) -> (minimumStored: UInt16, maximumStored: UInt16) {
        memcpy(output, source, count * 2)
        var minimum = UInt16.max, maximum = UInt16.min
        for index in 0..<count {
            let value = output[index]
            if value < minimum { minimum = value }
            if value > maximum { maximum = value }
        }
        return (minimum, maximum)
    }

    private static func decodeNativeWordBytes(
        from source: UnsafeRawPointer, start: Int, count: Int,
        lowBit: Int, mask: UInt16, signBias: UInt16, into output: UnsafeMutablePointer<UInt16>
    ) -> (minimumStored: UInt16, maximumStored: UInt16) {
        let bytes = source.assumingMemoryBound(to: UInt8.self)
        var minimum = UInt16.max, maximum = UInt16.min
        for index in 0..<count {
            let value = ((UInt16(bytes[(start + index) ^ 1]) >> lowBit) & mask) ^ signBias
            output[index] = value
            minimum = min(minimum, value)
            maximum = max(maximum, value)
        }
        return (minimum, maximum)
    }

    private static func decodeNativeValues(
        from source: UnsafeRawPointer, count: Int, bytesPerPixel: Int, bigEndian: Bool,
        lowBit: Int, mask: UInt16, signBias: UInt16, into output: UnsafeMutablePointer<UInt16>
    ) -> (minimumStored: UInt16, maximumStored: UInt16) {
        var minimumLanes = SIMD8<UInt16>(repeating: .max)
        var maximumLanes = SIMD8<UInt16>(repeating: .min)
        let shift = SIMD8<UInt16>(repeating: UInt16(lowBit))
        let maskLanes = SIMD8<UInt16>(repeating: mask)
        let biasLanes = SIMD8<UInt16>(repeating: signBias)
        let vectorEnd = count - count % SIMD8<UInt16>.scalarCount
        let outputBytes = UnsafeMutableRawPointer(output)
        for index in stride(from: 0, to: vectorEnd, by: SIMD8<UInt16>.scalarCount) {
            let packed: SIMD8<UInt16>
            if bytesPerPixel == 1 {
                packed = SIMD8<UInt16>(truncatingIfNeeded:
                    (source + index).loadUnaligned(as: SIMD8<UInt8>.self))
            } else {
                let words = (source + index * 2).loadUnaligned(as: SIMD8<UInt16>.self)
                packed = bigEndian ? (words &<< 8) | (words &>> 8) : words
            }
            let values = ((packed &>> shift) & maskLanes) ^ biasLanes
            (outputBytes + index * 2).storeBytes(of: values, as: SIMD8<UInt16>.self)
            minimumLanes = simd_min(minimumLanes, values)
            maximumLanes = simd_max(maximumLanes, values)
        }
        var minimum = minimumLanes.min(), maximum = maximumLanes.max()
        for index in vectorEnd..<count {
            let packed = bytesPerPixel == 1 ? UInt16((source + index).load(as: UInt8.self))
                : (source + index * 2).loadUnaligned(as: UInt16.self)
            let ordered = bytesPerPixel == 2 && bigEndian ? packed.byteSwapped : packed
            let value = ((ordered >> lowBit) & mask) ^ signBias
            output[index] = value
            minimum = min(minimum, value)
            maximum = max(maximum, value)
        }
        return (minimum, maximum)
    }

    private struct FunctionalGroupValues {
        var macros: Set<UInt32> = []
        var values: [UInt32: ElementHeader] = [:]
    }

    /// Read only the measurement/display macros belonging to this frame. In
    /// particular, never mistake geometry in a referenced source image for the
    /// geometry of the current image (PS3.3 C.7.6.16).
    private static func functionalGroupValues(
        in data: Data, item: Range<Int>, explicitVR: Bool, bigEndian: Bool
    ) throws -> FunctionalGroupValues {
        let attributes: [UInt32: Set<UInt32>] = [
            0x0028_9110: [0x0018_0050, 0x0018_0088, 0x0028_0030], // Pixel Measures
            0x0020_9113: [0x0020_0032], // Plane Position (Patient)
            0x0020_9116: [0x0020_0037], // Plane Orientation (Patient)
            0x0028_9145: [0x0028_1052, 0x0028_1053, 0x0028_1054], // Modality map
            0x0028_9132: [0x0028_1050, 0x0028_1051] // Frame VOI
        ]
        var result = FunctionalGroupValues()
        var seen: Set<UInt32> = []
        try walkElements(in: data, range: item, explicitVR: explicitVR, bigEndian: bigEndian) { tag, header in
            guard let allowed = attributes[tag] else { return }
            guard seen.insert(tag).inserted else {
                throw DICOMLoadError.malformedFile(String(localized: "duplicate functional group"))
            }
            let sequence = try sequenceItems(in: data, header: header, explicitVR: explicitVR, bigEndian: bigEndian)
            guard sequence.items.count <= 1, sequence.end <= item.upperBound else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid functional group item count"))
            }
            // Some vendors (Carestream CS 9300 Enhanced objects among them)
            // write an empty sequence for the macro that lives in the other
            // group: Plane Position with no item in the shared group, Plane
            // Orientation with no item in every per-frame item. An empty
            // macro carries nothing, so it is absent, not present twice.
            guard let macroItem = sequence.items.first else { return }
            result.macros.insert(tag)
            try walkElements(in: data, range: macroItem, explicitVR: explicitVR, bigEndian: bigEndian) { attribute, value in
                guard allowed.contains(attribute) else { return }
                guard value.length != UInt32.max, result.values[attribute] == nil else {
                    throw DICOMLoadError.malformedFile(String(localized: "invalid functional group value"))
                }
                result.values[attribute] = value
            }
        }
        return result
    }

    private static func walkElements(
        in data: Data, range: Range<Int>, explicitVR: Bool, bigEndian: Bool,
        visit: (UInt32, ElementHeader) throws -> Void
    ) throws {
        var offset = range.lowerBound
        while offset < range.upperBound {
            guard range.upperBound - offset >= 8 else {
                throw DICOMLoadError.malformedFile(String(localized: "truncated functional group"))
            }
            let tag = (UInt32(try data.dicomUInt16(at: offset, bigEndian: bigEndian)) << 16)
                | UInt32(try data.dicomUInt16(at: offset + 2, bigEndian: bigEndian))
            let header = try elementHeader(in: data, at: offset, explicitVR: explicitVR, bigEndian: bigEndian)
            let end: Int
            if header.length == UInt32.max {
                let unknown = header.isUndefinedLengthUnknown
                end = try skipUndefinedContainer(in: data, from: header.valueOffset,
                                                 explicitVR: explicitVR && !unknown, bigEndian: bigEndian && !unknown,
                                                 delimiterElement: 0xE0DD)
            } else {
                end = header.valueOffset + Int(header.length)
            }
            guard end <= range.upperBound else {
                throw DICOMLoadError.malformedFile(String(localized: "functional group exceeds its item"))
            }
            try visit(tag, header)
            offset = end
        }
    }

    /// Accept both explicit and undefined sequence/item lengths, with each
    /// child's bounds checked against its parent before using any attributes.
    private static func sequenceItems(
        in data: Data, header: ElementHeader, explicitVR: Bool, bigEndian: Bool
    ) throws -> (items: [Range<Int>], end: Int) {
        let undefined = header.length == UInt32.max
        let limit = undefined ? data.count : header.valueOffset + Int(header.length)
        guard limit <= data.count else { throw DICOMLoadError.malformedFile(String(localized: "truncated sequence")) }
        var offset = header.valueOffset
        var items: [Range<Int>] = []
        while offset + 8 <= limit {
            let group = try data.dicomUInt16(at: offset, bigEndian: bigEndian)
            let element = try data.dicomUInt16(at: offset + 2, bigEndian: bigEndian)
            let length = try data.dicomUInt32(at: offset + 4, bigEndian: bigEndian)
            if group == 0xFFFE, element == 0xE0DD, undefined, length == 0 {
                return (items, offset + 8)
            }
            guard group == 0xFFFE, element == 0xE000 else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid sequence item"))
            }
            let start = offset + 8
            if length == UInt32.max {
                offset = try skipUndefinedContainer(in: data, from: start, explicitVR: explicitVR,
                                                   bigEndian: bigEndian, delimiterElement: 0xE00D)
                guard offset <= limit else { throw DICOMLoadError.malformedFile(String(localized: "item exceeds sequence")) }
                items.append(start..<(offset - 8))
            } else {
                guard Int(length) <= limit - start else {
                    throw DICOMLoadError.malformedFile(String(localized: "truncated sequence item"))
                }
                offset = start + Int(length)
                items.append(start..<offset)
            }
        }
        guard !undefined, offset == limit else { throw DICOMLoadError.malformedFile(String(localized: "unterminated sequence")) }
        return (items, offset)
    }

    /// RLE requires exactly one fragment per frame (PS3.5 A.4.2). The Basic
    /// Offset Table may be empty; when supplied, it must agree with the items.
    private static func rleFrameRanges(in data: Data, from start: Int, frameCount: Int) throws -> [Range<Int>] {
        guard frameCount > 0, start + 8 <= data.count,
              try data.littleEndianUInt16(at: start) == 0xFFFE,
              try data.littleEndianUInt16(at: start + 2) == 0xE000 else {
            throw DICOMLoadError.malformedFile(String(localized: "missing RLE offset table"))
        }
        let tableLength = Int(try data.littleEndianUInt32(at: start + 4))
        guard tableLength <= data.count - start - 8, tableLength.isMultiple(of: 4),
              tableLength == 0 || tableLength / 4 == frameCount else {
            throw DICOMLoadError.malformedFile(String(localized: "invalid RLE offset table"))
        }
        let firstItem = start + 8 + tableLength
        var offset = firstItem
        var frames: [Range<Int>] = []
        while offset + 8 <= data.count {
            let group = try data.littleEndianUInt16(at: offset)
            let element = try data.littleEndianUInt16(at: offset + 2)
            let length = Int(try data.littleEndianUInt32(at: offset + 4))
            if group == 0xFFFE, element == 0xE0DD, length == 0 {
                guard frames.count == frameCount else {
                    throw DICOMLoadError.malformedFile(String(localized: "RLE frame count differs from Number of Frames"))
                }
                return frames
            }
            guard group == 0xFFFE, element == 0xE000,
                  length >= 64, length.isMultiple(of: 2), length <= data.count - offset - 8,
                  frames.count < frameCount else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid RLE frame fragment"))
            }
            if tableLength > 0 {
                let relative = Int(try data.littleEndianUInt32(at: start + 8 + frames.count * 4))
                guard relative == offset - firstItem else {
                    throw DICOMLoadError.malformedFile(String(localized: "RLE offset table does not match frame boundaries"))
                }
            }
            frames.append((offset + 8)..<(offset + 8 + length))
            offset += 8 + length
        }
        throw DICOMLoadError.malformedFile(String(localized: "unterminated RLE pixel data"))
    }

    /// Decode DICOM PackBits byte planes directly into the final slice buffer.
    /// Segments are most-significant byte first, independent of little-endian
    /// file headers (PS3.5 Annex G). Runs must fit both source and destination.
    private static func decodeRLE(
        from metadata: DICOMFileMetadata, data: Data, pixelCount: Int,
        isCancelled: @Sendable () -> Bool,
        into destination: UnsafeMutableBufferPointer<UInt16>
    ) throws -> (minimumStored: UInt16, maximumStored: UInt16) {
        let start = metadata.pixelDataOffset
        let length = metadata.pixelDataLength
        let expectedSegments = metadata.bitsAllocated / 8
        guard length >= 64, Int(try data.littleEndianUInt32(at: start)) == expectedSegments else {
            throw DICOMLoadError.malformedFile(String(localized: "RLE segment count does not match pixel encoding"))
        }
        var offsets: [Int] = []
        for index in 0..<15 {
            let value = Int(try data.littleEndianUInt32(at: start + 4 + index * 4))
            if index < expectedSegments { offsets.append(value) }
            else if value != 0 { throw DICOMLoadError.malformedFile(String(localized: "unused RLE segment offset is nonzero")) }
        }
        guard offsets.first == 64 else { throw DICOMLoadError.malformedFile(String(localized: "invalid first RLE segment offset")) }
        offsets.append(length)
        try data.withUnsafeBytes { raw in
            let source = raw.bindMemory(to: UInt8.self)
            for segment in 0..<expectedSegments {
                guard offsets[segment] >= 64, offsets[segment] < offsets[segment + 1],
                      offsets[segment + 1] <= length else {
                    throw DICOMLoadError.malformedFile(String(localized: "invalid RLE segment boundaries"))
                }
                var input = start + offsets[segment]
                var nextCancellationOffset = input
                let end = start + offsets[segment + 1]
                var output = 0
                let shift = (expectedSegments - segment - 1) * 8
                while output < pixelCount {
                    if input >= nextCancellationOffset {
                        try checkDecodeCancellation(isCancelled)
                        nextCancellationOffset = input + 4096
                    }
                    guard input < end else { throw DICOMLoadError.malformedFile(String(localized: "truncated RLE segment")) }
                    let control = Int(Int8(bitPattern: source[input]))
                    input += 1
                    if control == -128 { continue }
                    let count = control >= 0 ? control + 1 : 1 - control
                    let sourceCount = control >= 0 ? count : 1
                    guard count <= pixelCount - output, sourceCount <= end - input else {
                        throw DICOMLoadError.malformedFile(String(localized: "RLE run exceeds its frame"))
                    }
                    for index in 0..<count {
                        let value = UInt16(source[input + (control >= 0 ? index : 0)]) << shift
                        if segment == 0 { destination[output + index] = value }
                        else { destination[output + index] |= value }
                    }
                    input += sourceCount
                    output += count
                }
                // A segment can end in no-op controls and one even-length pad.
                while input < end, source[input] == 128 {
                    if input >= nextCancellationOffset {
                        try checkDecodeCancellation(isCancelled)
                        nextCancellationOffset = input + 4096
                    }
                    input += 1
                }
                guard input == end || (input == end - 1 && source[input] == 0) else {
                    throw DICOMLoadError.malformedFile(String(localized: "RLE segment contains excess pixel data"))
                }
            }
        }
        return try normalizeCompressedPixels(from: metadata, count: pixelCount,
                                              isCancelled: isCancelled, into: destination)
    }

    /// Names the compression behind a rejected transfer syntax, so the error
    /// says "JPEG 2000" rather than only its UID.
    static func describedTransferSyntax(_ uid: String) -> String {
        let names: [String: String] = [
            "1.2.840.10008.1.2.4.50": "JPEG Baseline, lossy",
            "1.2.840.10008.1.2.4.51": "JPEG Extended, lossy",
            "1.2.840.10008.1.2.4.80": "JPEG-LS Lossless",
            "1.2.840.10008.1.2.4.81": "JPEG-LS Near-Lossless",
            "1.2.840.10008.1.2.4.90": "JPEG 2000 Lossless",
            "1.2.840.10008.1.2.4.91": "JPEG 2000",
            "1.2.840.10008.1.2.4.92": "JPEG 2000 Part 2 Lossless",
            "1.2.840.10008.1.2.4.93": "JPEG 2000 Part 2",
            "1.2.840.10008.1.2.4.201": "HTJ2K Lossless",
            "1.2.840.10008.1.2.4.202": "HTJ2K Lossless RPCL",
            "1.2.840.10008.1.2.4.203": "HTJ2K"
        ]
        guard let name = names[uid] else { return uid }
        return "\(name), \(uid)"
    }

    /// Encapsulated Pixel Data (PS3.5 A.4): a Basic Offset Table item, then
    /// the frames' fragments, closed by a sequence delimiter. The offset table
    /// gives each frame's first fragment when present; otherwise one fragment
    /// per frame, every fragment for a single frame, or a fragment starting
    /// with a JPEG SOI marker starts the next frame.
    static func encapsulatedFrameFragments(
        in data: Data, from start: Int, end: Int, frameCount: Int
    ) throws -> [[Range<Int>]] {
        guard frameCount > 0, start >= 0, end <= data.count, start + 8 <= end,
              try data.littleEndianUInt16(at: start) == 0xFFFE,
              try data.littleEndianUInt16(at: start + 2) == 0xE000 else {
            throw DICOMLoadError.malformedFile(String(localized: "missing basic offset table"))
        }
        let tableLength = Int(try data.littleEndianUInt32(at: start + 4))
        guard tableLength <= end - start - 8, tableLength.isMultiple(of: 4),
              tableLength == 0 || tableLength / 4 == frameCount else {
            throw DICOMLoadError.malformedFile(String(localized: "invalid basic offset table"))
        }
        let firstItem = start + 8 + tableLength
        var offset = firstItem
        var fragments: [Range<Int>] = []
        var terminated = false
        while offset + 8 <= end {
            let group = try data.littleEndianUInt16(at: offset)
            let element = try data.littleEndianUInt16(at: offset + 2)
            let length = Int(try data.littleEndianUInt32(at: offset + 4))
            if group == 0xFFFE, element == 0xE0DD, length == 0 {
                terminated = true
                break
            }
            guard group == 0xFFFE, element == 0xE000, length > 0,
                  length.isMultiple(of: 2), length <= end - offset - 8 else {
                throw DICOMLoadError.malformedFile(String(localized: "invalid pixel data fragment"))
            }
            fragments.append((offset + 8)..<(offset + 8 + length))
            offset += 8 + length
        }
        guard terminated else { throw DICOMLoadError.malformedFile(String(localized: "unterminated encapsulated pixel data")) }
        guard !fragments.isEmpty else { throw DICOMLoadError.malformedFile(String(localized: "no pixel data fragments")) }
        var starts: [Int]
        if tableLength > 0 {
            let indicesByOffset = Dictionary(uniqueKeysWithValues: fragments.enumerated().map {
                ($0.element.lowerBound - 8 - firstItem, $0.offset)
            })
            starts = []
            starts.reserveCapacity(frameCount)
            for frame in 0..<frameCount {
                let relative = Int(try data.littleEndianUInt32(at: start + 8 + frame * 4))
                guard let index = indicesByOffset[relative],
                      starts.last.map({ index > $0 }) ?? (index == 0) else {
                    throw DICOMLoadError.malformedFile(String(localized: "basic offset table does not match fragment boundaries"))
                }
                starts.append(index)
            }
        } else if fragments.count == frameCount {
            starts = Array(fragments.indices)
        } else if frameCount == 1 {
            starts = [0]
        } else {
            starts = fragments.indices.filter {
                let range = fragments[$0]
                return range.count >= 2 && data[range.lowerBound] == 0xFF && data[range.lowerBound + 1] == 0xD8
            }
            guard starts.count == frameCount, starts.first == 0 else {
                throw DICOMLoadError.malformedFile(String(localized: "fragment count does not match Number of Frames"))
            }
        }
        return starts.indices.map { frame in
            let last = frame + 1 < starts.count ? starts[frame + 1] : fragments.count
            return Array(fragments[starts[frame]..<last])
        }
    }

    /// Decodes one JPEG Lossless frame straight into the slice buffer, then
    /// applies the same Bits Stored mask and sign bias as native words.
    private static func decodeJPEGLossless(
        from metadata: DICOMFileMetadata, data: Data, pixelCount: Int,
        fragments preparedFragments: [Range<Int>]?, isCancelled: @Sendable () -> Bool,
        into destination: UnsafeMutableBufferPointer<UInt16>
    ) throws -> (minimumStored: UInt16, maximumStored: UInt16) {
        let fragments: [Range<Int>]
        if let preparedFragments {
            fragments = preparedFragments
        } else {
            let end = metadata.pixelDataOffset + metadata.pixelDataLength
            let frames = try encapsulatedFrameFragments(in: data, from: metadata.pixelDataOffset, end: end,
                                                        frameCount: metadata.numberOfFrames)
            guard frames.indices.contains(metadata.frameIndex) else {
                throw DICOMLoadError.malformedFile(String(localized: "fragment count does not match Number of Frames"))
            }
            fragments = frames[metadata.frameIndex]
        }
        // One fragment, the usual case, decodes in place; several are joined.
        let stream: Data
        if fragments.count == 1 {
            stream = data[fragments[0]]
        } else {
            var joined = Data(capacity: fragments.reduce(0) { $0 + $1.count })
            for fragment in fragments { joined.append(data[fragment]) }
            stream = joined
        }
        do {
            _ = try JPEGLosslessDecoder.decode(stream, expectedWidth: metadata.columns, expectedHeight: metadata.rows,
                                               isCancelled: isCancelled, into: destination)
        } catch is CancellationError {
            throw DICOMLoadError.loadCancelled
        } catch let error as JPEGLosslessDecoder.DecodeError {
            switch error {
            case .multipleComponents, .unsupportedProcess, .unsupportedPrecision:
                throw DICOMLoadError.unsupportedPixelFormat(error.detail)
            default:
                throw DICOMLoadError.malformedFile(error.detail)
            }
        }
        return try normalizeCompressedPixels(from: metadata, count: pixelCount,
                                              isCancelled: isCancelled, into: destination)
    }

    /// RLE and JPEG deliver the original stored words. Both use the same
    /// mask and sign bias, in bounded blocks so cancellation can interrupt
    /// the final pass without a check on every pixel.
    private static func normalizeCompressedPixels(
        from metadata: DICOMFileMetadata, count: Int,
        isCancelled: @Sendable () -> Bool,
        into destination: UnsafeMutableBufferPointer<UInt16>
    ) throws -> (minimumStored: UInt16, maximumStored: UInt16) {
        let lowBit = metadata.highBit - metadata.bitsStored + 1
        let mask: UInt16 = metadata.bitsStored == 16 ? .max : UInt16((1 << metadata.bitsStored) - 1)
        let bias: UInt16 = metadata.isSigned ? UInt16(1 << (metadata.bitsStored - 1)) : 0
        var minimum = UInt16.max
        var maximum = UInt16.min
        for start in stride(from: 0, to: count, by: 16_384) {
            try checkDecodeCancellation(isCancelled)
            for index in start..<min(start + 16_384, count) {
                let value = ((destination[index] >> lowBit) & mask) ^ bias
                destination[index] = value
                minimum = min(minimum, value)
                maximum = max(maximum, value)
            }
        }
        return (minimum, maximum)
    }

    @inline(__always)
    private static func checkDecodeCancellation(_ isCancelled: @Sendable () -> Bool) throws {
        if isCancelled() || Task.isCancelled { throw DICOMLoadError.loadCancelled }
    }

    /// Rejects files that are neither a preamble-tagged DICOM object nor a
    /// bare dataset starting with a plausible group-length or file-meta tag.
    private static func looksLikeDICOM(_ data: Data) -> Bool {
        if data.count >= 132, data.ascii(at: 128, count: 4) == "DICM" { return true }
        guard data.count >= 8 else { return false }
        // A bare dataset is tag-ordered, so its first element sits in a low,
        // even (public) group. That rejects images, archives, and text without
        // parsing them, which keeps mixed folders cheap to scan.
        let group = UInt16(data[0]) | (UInt16(data[1]) << 8)
        return group.isMultiple(of: 2) && group > 0 && group <= 0x0028
    }

    private struct ElementHeader {
        let valueOffset: Int
        let length: UInt32
        var valueRepresentation: String? = nil

        /// An undefined-length UN value is a sequence of items encoded in
        /// Implicit VR Little Endian, whatever the dataset's transfer syntax
        /// (PS3.5 6.2.2); PACS and anonymizers write private sequences so.
        var isUndefinedLengthUnknown: Bool { length == UInt32.max && valueRepresentation == "UN" }
    }

    private static func elementHeader(
        in data: Data,
        at offset: Int,
        explicitVR: Bool,
        bigEndian: Bool = false
    ) throws -> ElementHeader {
        guard offset + 8 <= data.count else {
            throw DICOMLoadError.malformedFile(String(localized: "element header"))
        }

        let group = try data.dicomUInt16(at: offset, bigEndian: bigEndian)
        if group == 0xFFFE || !explicitVR {
            return ElementHeader(
                valueOffset: offset + 8,
                length: try data.dicomUInt32(at: offset + 4, bigEndian: bigEndian)
            )
        }

        let valueRepresentation = data.ascii(at: offset + 4, count: 2)
        if longValueRepresentations.contains(valueRepresentation) {
            guard offset + 12 <= data.count else {
                throw DICOMLoadError.malformedFile(String(localized: "long element header"))
            }
            guard try data.dicomUInt16(at: offset + 6, bigEndian: bigEndian) == 0 else {
                throw DICOMLoadError.malformedFile(String(localized: "nonzero reserved value representation bytes"))
            }
            return ElementHeader(
                valueOffset: offset + 12,
                length: try data.dicomUInt32(at: offset + 8, bigEndian: bigEndian),
                valueRepresentation: valueRepresentation
            )
        }

        return ElementHeader(
            valueOffset: offset + 8,
            length: UInt32(try data.dicomUInt16(at: offset + 6, bigEndian: bigEndian)),
            valueRepresentation: valueRepresentation
        )
    }

    private static func skipUndefinedContainer(
        in data: Data,
        from start: Int,
        explicitVR: Bool,
        bigEndian: Bool = false,
        delimiterElement: UInt16,
        depth: Int = 0
    ) throws -> Int {
        guard depth < 64 else { throw DICOMLoadError.malformedFile(String(localized: "sequence nesting is too deep")) }
        var offset = start
        while offset + 8 <= data.count {
            let group = try data.dicomUInt16(at: offset, bigEndian: bigEndian)
            let element = try data.dicomUInt16(at: offset + 2, bigEndian: bigEndian)

            if group == 0xFFFE && element == delimiterElement {
                guard try data.dicomUInt32(at: offset + 4, bigEndian: bigEndian) == 0 else {
                    throw DICOMLoadError.malformedFile(String(localized: "invalid sequence delimiter"))
                }
                return offset + 8
            }

            if group == 0xFFFE && element == 0xE000 {
                let itemLength = try data.dicomUInt32(at: offset + 4, bigEndian: bigEndian)
                if itemLength == UInt32.max {
                    offset = try skipUndefinedContainer(
                        in: data,
                        from: offset + 8,
                        explicitVR: explicitVR,
                        bigEndian: bigEndian,
                        delimiterElement: 0xE00D,
                        depth: depth + 1
                    )
                } else {
                    guard Int(itemLength) <= data.count - offset - 8 else {
                        throw DICOMLoadError.malformedFile(String(localized: "truncated sequence item"))
                    }
                    offset += 8 + Int(itemLength)
                }
                continue
            }

            let header = try elementHeader(in: data, at: offset, explicitVR: explicitVR, bigEndian: bigEndian)
            if header.length == UInt32.max {
                let unknown = header.isUndefinedLengthUnknown
                offset = try skipUndefinedContainer(
                    in: data,
                    from: header.valueOffset,
                    explicitVR: explicitVR && !unknown,
                    bigEndian: bigEndian && !unknown,
                    delimiterElement: 0xE0DD,
                    depth: depth + 1
                )
            } else {
                let length = Int(header.length)
                guard header.valueOffset <= data.count, length <= data.count - header.valueOffset else {
                    throw DICOMLoadError.malformedFile(String(localized: "undefined-length sequence"))
                }
                offset = header.valueOffset + length
            }
        }

        throw DICOMLoadError.malformedFile(String(localized: "unterminated sequence"))
    }
}

/// Bounds all simultaneously retained deflated datasets, including parallel
/// folder inspection. A failed or cancelled inflation releases its reservation.
final class DICOMInflationBudget: @unchecked Sendable {
    static let shared = DICOMInflationBudget(
        maximumBytes: Int(min(ProcessInfo.processInfo.physicalMemory / 8, 1_024 * 1_024 * 1_024)),
        availableMemory: {
            #if os(iOS) && !targetEnvironment(simulator)
            UInt64(os_proc_available_memory())
            #else
            // Simulator processes have no physical-device jetsam allowance.
            nil
            #endif
        }
    )
    /// Leave room for the decoded source, segmentation, surface building and
    /// allocation growth.
    /// The installed-RAM ceiling remains an independent aggregate bound.
    static let mobileMemoryReserve: UInt64 = 256 * 1_024 * 1_024
    private let lock = NSLock()
    private var retainedBytes = 0
    let maximumBytes: Int
    private let availableMemory: @Sendable () -> UInt64?

    init(maximumBytes: Int, availableMemory: @escaping @Sendable () -> UInt64? = { nil }) {
        self.maximumBytes = max(0, maximumBytes)
        self.availableMemory = availableMemory
    }

    func reserve(_ bytes: Int, transientBytes: Int = 0) throws {
        lock.lock()
        defer { lock.unlock() }
        guard bytes >= 0, transientBytes >= 0, bytes <= maximumBytes - retainedBytes else {
            throw DICOMLoadError.decompressionMemoryLimit
        }
        // Recheck before every bounded inflate chunk, not just once when the
        // process starts. Current headroom already accounts for retained data;
        // do not subtract retainedBytes a second time. Data may move its entire
        // existing allocation while growing, so include that transient copy.
        // Keep half the post-reserve headroom free for concurrent allocations.
        if bytes > 0, let available = availableMemory() {
            let growth = UInt64(bytes) + UInt64(transientBytes)
            guard available > Self.mobileMemoryReserve,
                  growth <= (available - Self.mobileMemoryReserve) / 2 else {
                throw DICOMLoadError.decompressionMemoryLimit
            }
        }
        retainedBytes += bytes
    }

    func release(_ bytes: Int) {
        lock.lock()
        retainedBytes -= bytes
        lock.unlock()
    }
}

final class DICOMInflatedDataset: Sendable {
    let data: Data
    private let budget: DICOMInflationBudget

    /// PS3.5 A.5 requires an RFC 1951 raw deflate stream, with at most one
    /// trailing NULL to make its encoded length even. Zlib/gzip wrappers and
    /// concatenated streams are rejected instead of guessed or truncated.
    init(
        compressed: Data, offset: Int, cancellation: DICOMLoadCancellation,
        budget: DICOMInflationBudget = .shared
    ) throws {
        self.budget = budget
        guard offset >= 0, offset < compressed.count,
              compressed.count - offset <= Int(UInt32.max) else {
            throw DICOMLoadError.malformedFile(String(localized: "invalid deflated dataset length"))
        }
        var stream = z_stream()
        guard inflateInit2_(&stream, -MAX_WBITS, ZLIB_VERSION,
                           Int32(MemoryLayout<z_stream>.size)) == Z_OK else {
            throw DICOMLoadError.malformedFile(String(localized: "could not initialize DICOM decompression"))
        }
        defer { inflateEnd(&stream) }
        var decoded = Data()
        var reserved = 0
        var succeeded = false
        defer { if !succeeded { budget.release(reserved) } }
        try compressed.withUnsafeBytes { source in
            stream.next_in = UnsafeMutablePointer(mutating: source.bindMemory(to: UInt8.self).baseAddress! + offset)
            stream.avail_in = UInt32(compressed.count - offset)
            var chunk = [UInt8](repeating: 0, count: 64 * 1_024)
            while true {
                try cancellation.throwIfCancellationRequested()
                let availableBefore = stream.avail_in
                let (status, written) = chunk.withUnsafeMutableBufferPointer { destination in
                    stream.next_out = destination.baseAddress
                    stream.avail_out = UInt32(destination.count)
                    let status = inflate(&stream, Z_NO_FLUSH)
                    return (status, destination.count - Int(stream.avail_out))
                }
                guard status == Z_OK || status == Z_STREAM_END else {
                    throw DICOMLoadError.malformedFile(String(localized: "invalid or truncated deflated dataset"))
                }
                try budget.reserve(written, transientBytes: decoded.count)
                reserved += written
                decoded.append(contentsOf: chunk.prefix(written))
                if status == Z_STREAM_END {
                    let consumed = compressed.count - offset - Int(stream.avail_in)
                    let padding = Int(stream.avail_in)
                    guard padding == 0 || (padding == 1 && !consumed.isMultiple(of: 2)
                        && compressed[compressed.count - 1] == 0), !decoded.isEmpty else {
                        throw DICOMLoadError.malformedFile(String(localized: "unexpected data after deflated dataset"))
                    }
                    break
                }
                guard written > 0 || stream.avail_in < availableBefore else {
                    throw DICOMLoadError.malformedFile(String(localized: "truncated deflated dataset"))
                }
            }
        }
        data = decoded
        succeeded = true
    }

    deinit { budget.release(data.count) }
}

private extension Data {
    func dicomUInt16(at offset: Int, bigEndian: Bool) throws -> UInt16 {
        let value = try littleEndianUInt16(at: offset)
        return bigEndian ? value.byteSwapped : value
    }

    func dicomUInt32(at offset: Int, bigEndian: Bool) throws -> UInt32 {
        let value = try littleEndianUInt32(at: offset)
        return bigEndian ? value.byteSwapped : value
    }

    func littleEndianUInt16(at offset: Int) throws -> UInt16 {
        guard offset >= 0, offset + 2 <= count else {
            throw DICOMLoadError.malformedFile(String(localized: "16-bit value"))
        }
        return UInt16(self[offset]) | (UInt16(self[offset + 1]) << 8)
    }

    func littleEndianUInt32(at offset: Int) throws -> UInt32 {
        guard offset >= 0, offset + 4 <= count else {
            throw DICOMLoadError.malformedFile(String(localized: "32-bit value"))
        }
        return UInt32(self[offset])
            | (UInt32(self[offset + 1]) << 8)
            | (UInt32(self[offset + 2]) << 16)
            | (UInt32(self[offset + 3]) << 24)
    }

    func ascii(at offset: Int, count length: Int) -> String {
        guard offset >= 0, length >= 0, offset + length <= count else { return "" }
        return String(decoding: self[offset..<(offset + length)], as: UTF8.self)
    }

    func dicomString(at offset: Int, length: Int) -> String {
        ascii(at: offset, count: length)
            .trimmingCharacters(in: CharacterSet(charactersIn: " \0"))
    }

    /// DICOM's LO/PN values use Specific Character Set, unlike its numeric and
    /// UID fields. Decoding is best effort and never refuses a study: nil means
    /// the bytes cannot be rendered faithfully, and the caller leaves the field
    /// empty rather than carrying U+FFFD or mojibake in a patient's name into
    /// another DICOM object.
    func dicomText(at offset: Int, length: Int, characterSet: String) -> String? {
        guard offset >= 0, length >= 0, offset <= count, length <= count - offset else { return "" }
        let bytes = self[offset..<(offset + length)]
        let padding = CharacterSet(charactersIn: " \0")
        // ASCII remains unambiguous in every supported repertoire. ESC signals
        // code extension and must not be rendered as literal text.
        if bytes.allSatisfy({ $0 < 0x80 && $0 != 0x1B }) {
            return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: padding)
        }
        func decode(_ encoding: String.Encoding) -> String? {
            String(data: bytes, encoding: encoding)?.trimmingCharacters(in: padding)
        }
        func decode(iana name: String) -> String? {
            let cfEncoding = CFStringConvertIANACharSetNameToEncoding(name as CFString)
            guard cfEncoding != kCFStringEncodingInvalidId else { return nil }
            return decode(String.Encoding(rawValue: CFStringConvertEncodingToNSStringEncoding(cfEncoding)))
        }
        // Multi-valued sets list the code extensions in use; an empty first
        // value means the default repertoire (PS3.3 C.12.1.1.2).
        let declared = characterSet.split(separator: "\\", omittingEmptySubsequences: false)
            .map { $0.trimmingCharacters(in: .whitespaces).uppercased() }
        // Japanese code extension: JIS X 0201 (IR 13), JIS X 0208 (IR 87) and
        // JIS X 0212 (IR 159) switched by escape sequences, which Foundation's
        // ISO-2022-JP family decodes. IR 13 without escapes is the single-byte
        // JIS X 0201 katakana that Shift_JIS shares.
        if declared.contains(where: { ["ISO 2022 IR 13", "ISO 2022 IR 87", "ISO 2022 IR 159"].contains($0) }) {
            let japanese: [CFStringEncodings] = [.ISO_2022_JP, .ISO_2022_JP_2, .ISO_2022_JP_1, .ISO_2022_JP_3]
            for encoding in japanese {
                let rawValue = CFStringConvertEncodingToNSStringEncoding(CFStringEncoding(encoding.rawValue))
                if let text = decode(String.Encoding(rawValue: rawValue)) { return text }
            }
            return bytes.contains(0x1B) ? nil : decode(iana: "Shift_JIS")
        }
        guard !bytes.contains(0x1B) else { return nil }
        let ianaNames = [
            "ISO_IR 100": "ISO-8859-1", "ISO_IR 101": "ISO-8859-2",
            "ISO_IR 109": "ISO-8859-3", "ISO_IR 110": "ISO-8859-4",
            "ISO_IR 144": "ISO-8859-5", "ISO_IR 127": "ISO-8859-6",
            "ISO_IR 126": "ISO-8859-7", "ISO_IR 138": "ISO-8859-8",
            "ISO_IR 148": "ISO-8859-9", "ISO_IR 203": "ISO-8859-15",
            "ISO_IR 166": "TIS-620", "ISO_IR 13": "Shift_JIS", "ISO_IR 192": "UTF-8",
            "GB18030": "GB18030", "GBK": "GBK"
        ]
        // "ISO 2022 IR 6" (or "ISO_IR 6") names the default repertoire
        // explicitly, which PS3.3 Table C.12-3 makes equivalent to an empty
        // first value: it is skipped, so "ISO 2022 IR 6\ISO 2022 IR 100"
        // decodes like "\ISO 2022 IR 100" and "...\ISO 2022 IR 144" stays
        // Cyrillic instead of being read as Latin-1.
        let primary = declared.first(where: { !$0.isEmpty && $0 != "ISO 2022 IR 6" && $0 != "ISO_IR 6" }) ?? ""
        // An undeclared or default repertoire with 8-bit bytes is almost always
        // an unlabelled Latin-1 export, which this reads rather than refuses.
        if primary.isEmpty { return decode(iana: "ISO-8859-1") }
        if let name = ianaNames[primary] { return decode(iana: name) }
        // A single-byte code extension used without escapes is its own set.
        if primary.hasPrefix("ISO 2022 IR "), let name = ianaNames["ISO_IR " + primary.dropFirst("ISO 2022 IR ".count)] {
            return decode(iana: name)
        }
        return nil
    }

    func dicomDoubles(at offset: Int, length: Int) -> [Double] {
        let components = dicomString(at: offset, length: length)
            .split(separator: "\\", omittingEmptySubsequences: false)
        guard !components.isEmpty else { return [] }
        var values: [Double] = []
        values.reserveCapacity(components.count)
        for component in components {
            guard let value = Double(component.trimmingCharacters(in: .whitespaces)),
                  value.isFinite else { return [] }
            values.append(value)
        }
        return values
    }

    func firstDICOMDouble(at offset: Int, length: Int) -> Double? {
        dicomDoubles(at: offset, length: length).first
    }

    func firstDICOMInt(at offset: Int, length: Int) -> Int? {
        guard let first = dicomString(at: offset, length: length)
            .split(separator: "\\", maxSplits: 1)
            .first else { return nil }
        let component = first.trimmingCharacters(in: .whitespaces)
        return Int(component)
    }

    func looksLikeValueRepresentation(at offset: Int) -> Bool {
        guard offset >= 0, offset + 2 <= count else { return false }
        let first = self[offset]
        let second = self[offset + 1]
        return (65...90).contains(first) && (65...90).contains(second)
    }
}
