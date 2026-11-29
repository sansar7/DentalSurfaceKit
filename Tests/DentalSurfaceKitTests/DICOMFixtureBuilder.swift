// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
@testable import DentalSurfaceKit

/// Explicit VR Little Endian Part 10 writer for synthetic fixtures, with
/// encapsulated (fragmented) Pixel Data and defined-length sequences for
/// multi-frame functional groups. Test-only.
struct DICOMFixtureBuilder {
    private(set) var data = Data(repeating: 0, count: 128) + Data("DICM".utf8)

    private static let longVRs: Set<String> = ["OB", "OW", "SQ", "UN", "UT"]

    static func elementBytes(_ tag: UInt32, _ vr: String, _ value: Data, undefinedLength: Bool = false) -> Data {
        var bytes = Data()
        bytes += u16(UInt16(tag >> 16)) + u16(UInt16(tag & 0xFFFF))
        bytes += Data(vr.utf8)
        if longVRs.contains(vr) {
            bytes += Data([0, 0])
            bytes += u32(undefinedLength ? UInt32.max : UInt32(value.count))
        } else {
            bytes += u16(UInt16(value.count))
        }
        bytes += value
        return bytes
    }

    static func textBytes(_ tag: UInt32, _ vr: String, _ value: String) -> Data {
        var bytes = Data(value.utf8)
        if !bytes.count.isMultiple(of: 2) { bytes.append(vr == "UI" ? 0 : 0x20) }
        return elementBytes(tag, vr, bytes)
    }

    static func u16(_ value: UInt16) -> Data { Data([UInt8(value & 0xFF), UInt8(value >> 8)]) }
    static func u32(_ value: UInt32) -> Data { Data((0..<4).map { UInt8((value >> ($0 * 8)) & 0xFF) }) }

    /// A defined-length item.
    static func item(_ content: Data) -> Data {
        Data([0xFE, 0xFF, 0x00, 0xE0]) + u32(UInt32(content.count)) + content
    }

    static func sequenceBytes(_ tag: UInt32, items: [Data]) -> Data {
        elementBytes(tag, "SQ", items.reduce(Data()) { $0 + item($1) })
    }

    /// An SQ element with no item: a defined length of zero, or an undefined
    /// length closed at once by the sequence delimiter. Some vendors write
    /// one for the functional group macro that lives in the other group.
    static func emptySequenceBytes(_ tag: UInt32, undefinedLength: Bool) -> Data {
        undefinedLength
            ? elementBytes(tag, "SQ", Data([0xFE, 0xFF, 0xDD, 0xE0, 0, 0, 0, 0]), undefinedLength: true)
            : elementBytes(tag, "SQ", Data())
    }

    mutating func text(_ tag: UInt32, _ vr: String, _ value: String) { data += Self.textBytes(tag, vr, value) }
    mutating func us(_ tag: UInt32, _ value: UInt16) { data += Self.elementBytes(tag, "US", Self.u16(value)) }
    mutating func sequence(_ tag: UInt32, items: [Data]) { data += Self.sequenceBytes(tag, items: items) }
    mutating func raw(_ bytes: Data) { data += bytes }

    mutating func nativePixelData(_ words: [UInt16]) {
        var value = Data(capacity: words.count * 2)
        for word in words { value += Self.u16(word) }
        data += Self.elementBytes(0x7FE0_0010, "OW", value)
    }

    /// Undefined-length Pixel Data: a Basic Offset Table item (one entry per
    /// frame when `offsetTable`), then every fragment, then the delimiter.
    /// Odd fragments are padded with one byte, as PS3.5 requires.
    mutating func encapsulatedPixelData(frames: [[Data]], offsetTable: Bool) {
        var table = Data()
        var fragments = Data()
        for frame in frames {
            if offsetTable { table += Self.u32(UInt32(fragments.count)) }
            for fragment in frame {
                var padded = fragment
                if !padded.count.isMultiple(of: 2) { padded.append(0xFF) }
                fragments += Data([0xFE, 0xFF, 0x00, 0xE0]) + Self.u32(UInt32(padded.count)) + padded
            }
        }
        var value = Data([0xFE, 0xFF, 0x00, 0xE0]) + Self.u32(UInt32(table.count)) + table
        value += fragments
        value += Data([0xFE, 0xFF, 0xDD, 0xE0, 0, 0, 0, 0])
        data += Self.elementBytes(0x7FE0_0010, "OB", value, undefinedLength: true)
    }

    /// A CT slice header up to, not including, Pixel Data. For a multi-frame
    /// object, `framePositions` writes one Plane Position macro per frame
    /// (plus `perFrameFunctionalGroups`, appended to every frame item),
    /// `sharedFunctionalGroups` fills the one Shared Functional Groups item,
    /// and `imageOrientation` nil leaves the top-level orientation out.
    static func ctSlice(
        transferSyntax: String, rows: Int, columns: Int, bitsStored: Int, signed: Bool,
        instance: Int, position z: Double, seriesUID: String = "1.2.826.0.1.3680043.2.1125.1",
        studyUID: String = "1.2.826.0.1.3680043.2.1125.0", sopUID: String? = nil,
        patientName: String = "Synthetic^Phantom", patientID: String = "SYNTH-0001", seriesDescription: String? = nil,
        imageType: String? = nil, rescaleSlope: String = "1", rescaleIntercept: String = "0",
        frames: Int? = nil, framePositions: [Double]? = nil, pixelSpacing: String = "0.5\\0.5",
        modality: String = "CT", imageOrientation: String? = "1\\0\\0\\0\\1\\0",
        sharedFunctionalGroups: [Data]? = nil, perFrameFunctionalGroups: [Data] = []
    ) -> DICOMFixtureBuilder {
        var file = DICOMFixtureBuilder()
        file.text(0x0002_0010, "UI", transferSyntax)
        if let imageType { file.text(0x0008_0008, "CS", imageType) }
        file.text(0x0008_0018, "UI", sopUID ?? "\(seriesUID).\(instance)")
        file.text(0x0008_0020, "DA", "20260101")
        file.text(0x0008_0060, "CS", modality)
        if let seriesDescription { file.text(0x0008_103E, "LO", seriesDescription) }
        file.text(0x0010_0010, "PN", patientName)
        file.text(0x0010_0020, "LO", patientID)
        file.text(0x0018_0050, "DS", "1.0")
        file.text(0x0020_000D, "UI", studyUID)
        file.text(0x0020_000E, "UI", seriesUID)
        file.text(0x0020_0013, "IS", "\(instance)")
        if framePositions == nil {
            file.text(0x0020_0032, "DS", "0\\0\\\(z)")
        }
        if let imageOrientation { file.text(0x0020_0037, "DS", imageOrientation) }
        file.us(0x0028_0002, 1)
        file.text(0x0028_0004, "CS", "MONOCHROME2")
        if let frames { file.text(0x0028_0008, "IS", "\(frames)") }
        file.us(0x0028_0010, UInt16(rows))
        file.us(0x0028_0011, UInt16(columns))
        file.text(0x0028_0030, "DS", pixelSpacing)
        file.us(0x0028_0100, 16)
        file.us(0x0028_0101, UInt16(bitsStored))
        file.us(0x0028_0102, UInt16(bitsStored - 1))
        file.us(0x0028_0103, signed ? 1 : 0)
        file.text(0x0028_1052, "DS", rescaleIntercept)
        file.text(0x0028_1053, "DS", rescaleSlope)
        if let sharedFunctionalGroups {
            file.sequence(0x5200_9229, items: [sharedFunctionalGroups.reduce(Data(), +)])
        }
        if let framePositions {
            let extra = perFrameFunctionalGroups.reduce(Data(), +)
            let items = framePositions.map { position in
                sequenceBytes(0x0020_9113, items: [textBytes(0x0020_0032, "DS", "0\\0\\\(position)")]) + extra
            }
            file.sequence(0x5200_9230, items: items)
        }
        return file
    }
}
