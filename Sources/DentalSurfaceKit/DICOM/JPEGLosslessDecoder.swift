// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation

/// Decodes JPEG Lossless (ITU-T T.81 process 14: SOF3 with Huffman coding),
/// the compression behind the DICOM transfer syntaxes 1.2.840.10008.1.2.4.57
/// and 1.2.840.10008.1.2.4.70. One grayscale component with 2 to 16 bits of
/// precision, predictors 1–7 with a point transform, and restart intervals
/// are supported. Lossy, hierarchical, arithmetic-coded and multi-component
/// streams are refused with a named error, never decoded partially.
///
/// Samples come out row-major as the words the predictor reconstructed,
/// shifted back by the point transform. The caller applies Bits Stored, the
/// sign and the rescale exactly as it does for native pixel data.
enum JPEGLosslessDecoder {
    enum DecodeError: Error, Equatable {
        case notJPEG
        case truncated
        /// A JPEG process other than lossless Huffman, named for the message.
        case unsupportedProcess(String)
        case multipleComponents(Int)
        case unsupportedPrecision(Int)
        case invalidHuffmanTable
        case missingHuffmanTable(Int)
        case invalidPredictor(Int)
        case invalidPointTransform(Int)
        case dimensionMismatch(width: Int, height: Int)
        case malformed(String)
        case destinationTooSmall

        /// Short English detail for the importer's malformed-file message.
        var detail: String {
            switch self {
            case .notJPEG: "not a JPEG stream"
            case .truncated: "truncated JPEG stream"
            case .unsupportedProcess(let name): name
            case .multipleComponents(let count): "\(count)-component JPEG"
            case .unsupportedPrecision(let bits): "\(bits)-bit JPEG precision"
            case .invalidHuffmanTable: "invalid Huffman table"
            case .missingHuffmanTable(let index): "missing Huffman table \(index)"
            case .invalidPredictor(let value): "invalid predictor \(value)"
            case .invalidPointTransform(let value): "invalid point transform \(value)"
            case .dimensionMismatch(let width, let height): "JPEG frame is \(width) × \(height)"
            case .malformed(let what): what
            case .destinationTooSmall: "pixel destination is too small"
            }
        }
    }

    struct Frame: Equatable, Sendable {
        let precision: Int
        let width: Int
        let height: Int
        let predictor: Int
        let pointTransform: Int
        let restartInterval: Int
    }

    /// Decodes a complete stream into a new row-major array.
    static func decode(
        _ data: Data, expectedWidth: Int? = nil, expectedHeight: Int? = nil,
        isCancelled: @Sendable () -> Bool = { false }
    ) throws -> (samples: [UInt16], frame: Frame) {
        if isCancelled() || Task.isCancelled { throw CancellationError() }
        let header = try data.withUnsafeBytes { raw in
            try frameHeader(raw.bindMemory(to: UInt8.self))
        }
        let height = header.height > 0 ? header.height : (expectedHeight ?? 0)
        guard header.width > 0, height > 0 else { throw DecodeError.malformed("JPEG frame size") }
        try validateDimensions(width: header.width, height: height,
                               expectedWidth: expectedWidth, expectedHeight: expectedHeight)
        let count = header.width.multipliedReportingOverflow(by: height)
        guard !count.overflow else { throw DecodeError.malformed("JPEG frame size") }
        var samples = [UInt16](repeating: 0, count: count.partialValue)
        let frame = try samples.withUnsafeMutableBufferPointer { destination in
            try decode(data, expectedWidth: expectedWidth, expectedHeight: expectedHeight,
                       isCancelled: isCancelled, into: destination)
        }
        return (samples, frame)
    }

    /// Decodes into `destination`, which must hold width × height samples.
    static func decode(
        _ data: Data, expectedWidth: Int? = nil, expectedHeight: Int? = nil,
        isCancelled: @Sendable () -> Bool = { false },
        into destination: UnsafeMutableBufferPointer<UInt16>
    ) throws -> Frame {
        try data.withUnsafeBytes { raw in
            try decode(raw.bindMemory(to: UInt8.self), expectedWidth: expectedWidth,
                       expectedHeight: expectedHeight, isCancelled: isCancelled, into: destination)
        }
    }

    static func decode(
        _ bytes: UnsafeBufferPointer<UInt8>, expectedWidth: Int? = nil, expectedHeight: Int? = nil,
        isCancelled: @Sendable () -> Bool = { false },
        into destination: UnsafeMutableBufferPointer<UInt16>
    ) throws -> Frame {
        if isCancelled() || Task.isCancelled { throw CancellationError() }
        var parser = MarkerParser(bytes: bytes)
        try parser.expectStartOfImage()
        var tables: [Int: HuffmanTable] = [:]
        var frame: FrameHeader?
        var restartInterval = 0
        var decoded: Frame?
        while true {
            let marker = try parser.nextMarker()
            switch marker {
            case 0xD9: // EOI
                guard let decoded else { throw DecodeError.malformed("JPEG stream has no scan") }
                return decoded
            case 0xC3: // SOF3: lossless, Huffman
                guard frame == nil else { throw DecodeError.malformed("duplicate frame header") }
                frame = try parser.frameHeader()
            case 0xC4: // DHT
                try parser.huffmanTables(into: &tables)
            case 0xDD: // DRI
                restartInterval = try parser.restartInterval()
            case 0xDA: // SOS
                guard let header = frame else { throw DecodeError.malformed("scan before frame header") }
                guard decoded == nil else { throw DecodeError.malformed("more than one scan") }
                let scan = try parser.scanHeader(precision: header.precision, componentIdentifier: header.componentIdentifier)
                guard let table = tables[scan.tableIndex] else { throw DecodeError.missingHuffmanTable(scan.tableIndex) }
                let height = header.height > 0 ? header.height : (expectedHeight ?? 0)
                guard height > 0 else { throw DecodeError.malformed("JPEG frame height requires a DNL marker") }
                try validateDimensions(width: header.width, height: height,
                                       expectedWidth: expectedWidth, expectedHeight: expectedHeight)
                let result = Frame(precision: header.precision, width: header.width, height: height,
                                   predictor: scan.predictor, pointTransform: scan.pointTransform,
                                   restartInterval: restartInterval)
                let count = result.width.multipliedReportingOverflow(by: result.height)
                guard !count.overflow, destination.count >= count.partialValue else { throw DecodeError.destinationTooSmall }
                try decodeScan(bytes: bytes, from: &parser.offset, table: table, frame: result,
                               isCancelled: isCancelled, into: destination)
                decoded = result
            case 0xDC: // DNL: the line count after the first scan; the frame already gave or implied it.
                let lines = try parser.definedNumberOfLines()
                if let decoded, lines != decoded.height { throw DecodeError.dimensionMismatch(width: decoded.width, height: lines) }
            case 0xC0, 0xC1, 0xC2, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF:
                throw DecodeError.unsupportedProcess(Self.processName(marker))
            case 0xD0...0xD7:
                throw DecodeError.malformed("restart marker outside a scan")
            case 0x01: // TEM has no segment
                break
            default:
                // APPn, COM, DQT and other parameter segments carry a length.
                try parser.skipSegment()
            }
        }
    }

    private static func validateDimensions(
        width: Int, height: Int, expectedWidth: Int?, expectedHeight: Int?
    ) throws {
        if expectedWidth.map({ $0 != width }) == true || expectedHeight.map({ $0 != height }) == true {
            throw DecodeError.dimensionMismatch(width: width, height: height)
        }
    }

    /// The frame header alone, for sizing an output buffer before decoding.
    private static func frameHeader(_ bytes: UnsafeBufferPointer<UInt8>) throws -> FrameHeader {
        var parser = MarkerParser(bytes: bytes)
        try parser.expectStartOfImage()
        while true {
            let marker = try parser.nextMarker()
            switch marker {
            case 0xC3: return try parser.frameHeader()
            case 0xC0, 0xC1, 0xC2, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF:
                throw DecodeError.unsupportedProcess(Self.processName(marker))
            case 0xD9, 0xDA: throw DecodeError.malformed("JPEG stream has no frame header")
            case 0x01: break
            default: try parser.skipSegment()
            }
        }
    }

    private static func processName(_ marker: UInt8) -> String {
        switch marker {
        case 0xC0: "JPEG baseline (lossy)"
        case 0xC1: "JPEG extended sequential (lossy)"
        case 0xC2: "JPEG progressive (lossy)"
        case 0xC5, 0xC6, 0xC7, 0xCD, 0xCE, 0xCF: "hierarchical JPEG"
        case 0xC9, 0xCA: "arithmetic-coded lossy JPEG"
        case 0xCB: "arithmetic-coded lossless JPEG"
        default: "unsupported JPEG process"
        }
    }

    struct FrameHeader {
        let precision: Int
        let width: Int
        let height: Int
        let componentIdentifier: Int
    }

    struct ScanHeader {
        let tableIndex: Int
        let predictor: Int
        let pointTransform: Int
    }

    // MARK: - Marker segments

    struct MarkerParser {
        let bytes: UnsafeBufferPointer<UInt8>
        var offset = 0

        init(bytes: UnsafeBufferPointer<UInt8>) {
            self.bytes = bytes
        }

        private func byte(_ at: Int) throws -> Int {
            guard at < bytes.count else { throw DecodeError.truncated }
            return Int(bytes[at])
        }

        private func word(_ at: Int) throws -> Int {
            (try byte(at) << 8) | (try byte(at + 1))
        }

        mutating func expectStartOfImage() throws {
            guard bytes.count >= 2 else { throw DecodeError.notJPEG }
            guard bytes[0] == 0xFF, bytes[1] == 0xD8 else { throw DecodeError.notJPEG }
            offset = 2
        }

        /// The next marker code, skipping fill bytes (any number of 0xFF).
        mutating func nextMarker() throws -> UInt8 {
            guard try byte(offset) == 0xFF else { throw DecodeError.malformed("expected a JPEG marker") }
            while try byte(offset) == 0xFF { offset += 1 }
            let marker = UInt8(try byte(offset))
            offset += 1
            guard marker != 0 else { throw DecodeError.malformed("stuffed byte outside the scan") }
            return marker
        }

        private mutating func segmentLength() throws -> Int {
            let length = try word(offset)
            guard length >= 2, offset + length <= bytes.count else { throw DecodeError.truncated }
            return length
        }

        mutating func skipSegment() throws {
            offset += try segmentLength()
        }

        mutating func frameHeader() throws -> FrameHeader {
            let length = try segmentLength()
            let precision = try byte(offset + 2)
            let height = try word(offset + 3)
            let width = try word(offset + 5)
            let components = try byte(offset + 7)
            guard length == 8 + 3 * components else { throw DecodeError.malformed("frame header length") }
            guard components > 0 else { throw DecodeError.malformed("frame without components") }
            guard components == 1 else { throw DecodeError.multipleComponents(components) }
            guard (2...16).contains(precision) else { throw DecodeError.unsupportedPrecision(precision) }
            guard width > 0 else { throw DecodeError.malformed("frame width") }
            let identifier = try byte(offset + 8)
            offset += length
            return FrameHeader(precision: precision, width: width, height: height, componentIdentifier: identifier)
        }

        /// One or more tables in a DHT segment. Lossless scans use the DC
        /// class; AC tables are accepted and ignored.
        mutating func huffmanTables(into tables: inout [Int: HuffmanTable]) throws {
            let length = try segmentLength()
            let end = offset + length
            var cursor = offset + 2
            while cursor < end {
                guard cursor + 17 <= end else { throw DecodeError.invalidHuffmanTable }
                let classAndIndex = try byte(cursor)
                let tableClass = classAndIndex >> 4, index = classAndIndex & 0x0F
                guard tableClass <= 1, index <= 3 else { throw DecodeError.invalidHuffmanTable }
                var counts = [Int](repeating: 0, count: 16)
                var total = 0
                for bit in 0..<16 {
                    counts[bit] = try byte(cursor + 1 + bit)
                    total += counts[bit]
                }
                guard total <= 256, cursor + 17 + total <= end else { throw DecodeError.invalidHuffmanTable }
                var values = [UInt8](repeating: 0, count: total)
                for index in 0..<total { values[index] = UInt8(try byte(cursor + 17 + index)) }
                if tableClass == 0 {
                    tables[index] = try HuffmanTable(counts: counts, values: values)
                }
                cursor += 17 + total
            }
            guard cursor == end else { throw DecodeError.invalidHuffmanTable }
            offset = end
        }

        mutating func restartInterval() throws -> Int {
            let length = try segmentLength()
            guard length == 4 else { throw DecodeError.malformed("restart interval length") }
            let interval = try word(offset + 2)
            offset += length
            return interval
        }

        mutating func definedNumberOfLines() throws -> Int {
            let length = try segmentLength()
            guard length == 4 else { throw DecodeError.malformed("DNL length") }
            let lines = try word(offset + 2)
            offset += length
            return lines
        }

        mutating func scanHeader(precision: Int, componentIdentifier: Int) throws -> ScanHeader {
            let length = try segmentLength()
            let components = try byte(offset + 2)
            guard components > 0 else { throw DecodeError.malformed("scan without components") }
            guard components == 1 else { throw DecodeError.multipleComponents(components) }
            guard length == 6 + 2 * components else { throw DecodeError.malformed("scan header length") }
            guard try byte(offset + 3) == componentIdentifier else {
                throw DecodeError.malformed("scan component does not match frame header")
            }
            let selectors = try byte(offset + 4)
            let tableIndex = selectors >> 4
            let predictor = try byte(offset + 5)
            let pointTransform = try byte(offset + 7) & 0x0F
            guard tableIndex <= 3 else { throw DecodeError.missingHuffmanTable(tableIndex) }
            guard (1...7).contains(predictor) else { throw DecodeError.invalidPredictor(predictor) }
            guard pointTransform < precision else { throw DecodeError.invalidPointTransform(pointTransform) }
            offset += length
            return ScanHeader(tableIndex: tableIndex, predictor: predictor, pointTransform: pointTransform)
        }
    }

    // MARK: - Huffman decoding

    /// Canonical table (T.81 Annex C) with a 9-bit lookahead for the common
    /// short codes and the MAXCODE/VALPTR walk (F.2.2.3) for longer ones.
    struct HuffmanTable {
        static let lookupBits = 9
        fileprivate var lookupLength = [UInt8](repeating: 0, count: 1 << lookupBits)
        fileprivate var lookupSymbol = [UInt8](repeating: 0, count: 1 << lookupBits)
        fileprivate var maxCode = [Int](repeating: -1, count: 17)
        fileprivate var minCode = [Int](repeating: 0, count: 17)
        fileprivate var valuePointer = [Int](repeating: 0, count: 17)
        fileprivate var values: [UInt8]

        init(counts: [Int], values: [UInt8]) throws {
            guard counts.count == 16, counts.reduce(0, +) == values.count else { throw DecodeError.invalidHuffmanTable }
            // Lossless difference categories run from 0 to 16; a larger
            // symbol would ask for more than 16 extra bits.
            guard values.allSatisfy({ $0 <= 16 }) else { throw DecodeError.invalidHuffmanTable }
            self.values = values
            var code = 0
            var next = 0
            for length in 1...16 {
                let count = counts[length - 1]
                if count > 0 {
                    minCode[length] = code
                    valuePointer[length] = next
                    for _ in 0..<count {
                        // More codes than a prefix code of this length can hold.
                        guard code < (1 << length) else { throw DecodeError.invalidHuffmanTable }
                        if length <= Self.lookupBits {
                            let shift = Self.lookupBits - length
                            let base = code << shift
                            for fill in 0..<(1 << shift) {
                                lookupLength[base + fill] = UInt8(length)
                                lookupSymbol[base + fill] = values[next]
                            }
                        }
                        code += 1
                        next += 1
                    }
                    maxCode[length] = code - 1
                }
                code <<= 1
            }
        }
    }

    /// Reads the entropy-coded segment: 0xFF 0x00 is a stuffed data byte; any
    /// other 0xFF pair is a marker, where the reader stops without consuming
    /// it. Peeks past the end are zero-padded; consuming past it is an error.
    struct BitReader {
        let bytes: UnsafeBufferPointer<UInt8>
        var offset: Int
        var buffer: UInt64 = 0
        var count = 0
        var stopped = false

        @inline(__always)
        mutating func fill() {
            while count <= 56, !stopped {
                guard offset < bytes.count else { stopped = true; return }
                let byte = bytes[offset]
                if byte == 0xFF {
                    guard offset + 1 < bytes.count, bytes[offset + 1] == 0x00 else { stopped = true; return }
                    offset += 2
                } else {
                    offset += 1
                }
                buffer = (buffer << 8) | UInt64(byte)
                count += 8
            }
        }

        @inline(__always)
        mutating func peek(_ bits: Int) -> Int {
            if count < bits { fill() }
            let mask = (UInt64(1) << UInt64(bits)) - 1
            if count >= bits { return Int((buffer >> UInt64(count - bits)) & mask) }
            return Int((buffer << UInt64(bits - count)) & mask)
        }

        @inline(__always)
        mutating func consume(_ bits: Int) throws {
            guard count >= bits else { throw DecodeError.truncated }
            count -= bits
        }

        @inline(__always)
        mutating func read(_ bits: Int) throws -> Int {
            let value = peek(bits)
            try consume(bits)
            return value
        }

        /// Drops the padding bits before a marker and restarts byte-aligned.
        mutating func discardToMarker() {
            buffer = 0
            count = 0
            stopped = false
        }
    }

    @inline(__always)
    private static func decodeSymbol(
        _ reader: inout BitReader,
        lookupLength: UnsafePointer<UInt8>, lookupSymbol: UnsafePointer<UInt8>,
        table: HuffmanTable
    ) throws -> Int {
        let look = reader.peek(HuffmanTable.lookupBits)
        let length = Int(lookupLength[look])
        if length > 0 {
            try reader.consume(length)
            return Int(lookupSymbol[look])
        }
        for codeLength in (HuffmanTable.lookupBits + 1)...16 {
            let code = reader.peek(codeLength)
            if table.maxCode[codeLength] >= 0, code <= table.maxCode[codeLength], code >= table.minCode[codeLength] {
                try reader.consume(codeLength)
                return Int(table.values[table.valuePointer[codeLength] + code - table.minCode[codeLength]])
            }
        }
        throw DecodeError.malformed("invalid Huffman code")
    }

    /// Difference categories (T.81 H.1.2.2): SSSS extra bits with the usual
    /// sign extension; category 16 is 32768 and carries no extra bits.
    @inline(__always)
    private static func decodeDifference(
        _ reader: inout BitReader,
        lookupLength: UnsafePointer<UInt8>, lookupSymbol: UnsafePointer<UInt8>,
        table: HuffmanTable
    ) throws -> Int {
        let category = try decodeSymbol(&reader, lookupLength: lookupLength, lookupSymbol: lookupSymbol, table: table)
        if category == 0 { return 0 }
        if category == 16 { return 32768 }
        let value = try reader.read(category)
        return value < (1 << (category - 1)) ? value - (1 << category) + 1 : value
    }

    // MARK: - Scan

    /// Predictions (T.81 H.1.2.1) are modulo 2^16. The first sample of the
    /// scan and of every restart interval predicts 2^(P − Pt − 1); the rest of
    /// that line uses the left neighbour, the first column of later lines the
    /// sample above, and everything else the selected predictor.
    private static func decodeScan(
        bytes: UnsafeBufferPointer<UInt8>, from offset: inout Int,
        table: HuffmanTable, frame: Frame,
        isCancelled: @Sendable () -> Bool,
        into destination: UnsafeMutableBufferPointer<UInt16>
    ) throws {
        var reader = BitReader(bytes: bytes, offset: offset)
        let width = frame.width, height = frame.height
        let initial = 1 << (frame.precision - frame.pointTransform - 1)
        let predictor = frame.predictor
        let restart = frame.restartInterval
        guard let output = destination.baseAddress else { throw DecodeError.destinationTooSmall }
        try table.lookupLength.withUnsafeBufferPointer { lengths in
            try table.lookupSymbol.withUnsafeBufferPointer { symbols in
                let lookupLength = lengths.baseAddress!, lookupSymbol = symbols.baseAddress!
                var samplesInInterval = 0
                var intervalRow = 0, intervalColumn = 0, restartIndex = 0
                for y in 0..<height {
                    if isCancelled() || Task.isCancelled { throw CancellationError() }
                    let row = output + y * width
                    for x in 0..<width {
                        if restart > 0, samplesInInterval == restart {
                            try expectRestartMarker(&reader, index: restartIndex & 7)
                            restartIndex += 1
                            samplesInInterval = 0
                            intervalRow = y
                            intervalColumn = x
                        }
                        let prediction: Int
                        if y == intervalRow {
                            prediction = x == intervalColumn ? initial : Int(row[x - 1])
                        } else if x == 0 {
                            prediction = Int(row[-width])
                        } else {
                            let a = Int(row[x - 1]), b = Int(row[x - width]), c = Int(row[x - width - 1])
                            switch predictor {
                            case 1: prediction = a
                            case 2: prediction = b
                            case 3: prediction = c
                            case 4: prediction = a + b - c
                            case 5: prediction = a + ((b - c) >> 1)
                            case 6: prediction = b + ((a - c) >> 1)
                            default: prediction = (a + b) >> 1
                            }
                        }
                        let difference = try decodeDifference(&reader, lookupLength: lookupLength,
                                                              lookupSymbol: lookupSymbol, table: table)
                        row[x] = UInt16(truncatingIfNeeded: prediction + difference)
                        samplesInInterval += 1
                    }
                }
            }
        }
        if frame.pointTransform > 0 {
            let shift = UInt16(frame.pointTransform)
            for index in 0..<(width * height) { output[index] = output[index] << shift }
        }
        // The segment ends at the next marker; its padding bits are dropped.
        reader.discardToMarker()
        offset = reader.offset
    }

    private static func expectRestartMarker(_ reader: inout BitReader, index: Int) throws {
        reader.discardToMarker()
        var cursor = reader.offset
        let bytes = reader.bytes
        guard cursor < bytes.count, bytes[cursor] == 0xFF else { throw DecodeError.malformed("missing restart marker") }
        while cursor < bytes.count, bytes[cursor] == 0xFF { cursor += 1 }
        guard cursor < bytes.count else { throw DecodeError.truncated }
        guard Int(bytes[cursor]) == 0xD0 + index else { throw DecodeError.malformed("unexpected restart marker") }
        reader.offset = cursor + 1
    }
}
