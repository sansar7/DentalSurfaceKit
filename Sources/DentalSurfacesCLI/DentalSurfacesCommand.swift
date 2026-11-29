// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
#if os(macOS)
import DentalSurfaceKit
import Darwin
#endif

/// `dental-surfaces <dicom-folder> --model <path> --out <folder>`
///
/// Loads a CBCT DICOM series, runs DentalSegmentator on this Mac and writes
/// one STL plus one JSON sidecar per structure. The file bookkeeping (what
/// `--overwrite` replaces, removes and puts back) is `OutputFolderSession` in
/// the library, where the tests can reach it; this file parses the command
/// line, handles Ctrl-C and prints.
@main
struct DentalSurfacesCommand {
    static func main() async {
        #if os(macOS)
        // A closed pipe or a lost terminal makes a write fail (see
        // `writeText`) rather than end the process: with `2>&1 | tee log`,
        // Ctrl-C ends tee too, and the stop must still reach a safe point.
        signal(SIGPIPE, SIG_IGN)
        let arguments = Array(CommandLine.arguments.dropFirst())
        let options: Options
        do {
            options = try Options.parse(arguments)
        } catch let error as UsageError {
            switch error {
            case .help:
                writeText(Options.usage + "\n", to: STDOUT_FILENO)
                exit(0)
            case .version:
                writeText("dental-surfaces \(DentalSurfaceKitVersion.string)\n", to: STDOUT_FILENO)
                exit(0)
            default:
                printError("\(error.message)\n\n\(Options.usage)")
                exit(2)
            }
        } catch {
            printError(error.localizedDescription)
            exit(2)
        }
        let context = RunContext()
        // Ignored from before the run starts until the handlers below take
        // over, so an early Ctrl-C can never end the process half-way.
        for stopSignal in RunContext.stopSignals { signal(stopSignal, SIG_IGN) }
        let work = Task { try await run(options, context: context) }
        stopOnSignals(work, context: context)

        var succeeded = false
        var failure: Error?
        do {
            succeeded = try await work.value
        } catch {
            failure = error
        }
        let progress = context.progress
        // A stop that came after the last check (during the summary, say)
        // still ends the run as a stop.
        let stopped = context.stopSignal != nil || failure is CancellationError
        if let failure, !stopped {
            report(failure, progress: progress)
        }
        // Only a run that succeeded removes earlier files it did not write. A
        // run that exits 1 (a structure that failed to build or write, a
        // --structures name not found) keeps them, so a failed structure's
        // earlier pair survives.
        let cleanEnding = context.finish(completed: succeeded && failure == nil && !stopped)
        if stopped { endStopped(context) }
        exit(succeeded && failure == nil && cleanEnding ? 0 : 1)
        #else
        FileHandle.standardError.write(Data("dental-surfaces runs on macOS only.\n".utf8))
        exit(1)
        #endif
    }
}

#if os(macOS)

/// Prints a run's error in words that say what to do.
private func report(_ error: Error, progress: ProgressPrinter) {
    switch error {
    case DentalSurfaceKitError.outputExists(let name):
        progress.note("error: \(name) already exists in the output folder. Use --overwrite to replace it.")
    case DentalSurfaceKitError.seriesSelectionRequired(let series):
        progress.note("This folder contains \(series.count) DICOM series. Run again with --series <index>:")
        // Folder and file names can hold a patient's name, so a line shows
        // its location only when it would otherwise read exactly like
        // another line.
        let counts = Dictionary(series.map { (lineText($0), 1) }, uniquingKeysWith: +)
        for summary in series {
            let place = counts[lineText(summary), default: 0] > 1 ? summary.location.map { " (in \($0))" } ?? "" : ""
            progress.note("  \(summary)\(place)")
        }
        let example = series.first(where: \.isPreferred) ?? series.first
        if let example {
            let which = example.isPreferred ? "the series marked [preferred]" : "the first series"
            progress.note("Run the same command again with --series and the number of the series you want "
                + "added; for \(which), add --series \(example.index).")
        }
    default:
        progress.note("error: \(error.localizedDescription)")
    }
}

/// A series line without its index and its [preferred] mark, to find
/// lines that read alike.
private func lineText(_ summary: DICOMSeriesSummary) -> String {
    let line = String(summary.description.drop { $0 != ":" })
    return line.hasSuffix(" [preferred]") ? String(line.dropLast(" [preferred]".count)) : line
}

// MARK: - Stopping

/// The state a stop or a quit needs: the folders this run created, the
/// output folder session, the first stop signal and the interrupt gate.
private final class RunContext: @unchecked Sendable {
    static let stopSignals = [SIGINT, SIGTERM, SIGHUP]

    let progress = ProgressPrinter()
    let gate = InterruptGate()
    private let lock = NSLock()
    private var createdFolders: [URL] = []
    private var session: OutputFolderSession?
    private var firstSignal: Int32?
    /// Keeps the signal sources alive for the life of the process.
    var sources: [DispatchSourceSignal] = []

    var stopSignal: Int32? { lock.withLock { firstSignal } }

    /// Records the first stop signal; returns false for any later one.
    func recordStop(_ signal: Int32) -> Bool {
        lock.withLock {
            guard firstSignal == nil else { return false }
            firstSignal = signal
            return true
        }
    }

    /// Notes a folder before it is created, deepest first, so a failure
    /// part-way through creating them still removes the ones made.
    func willCreate(_ folders: [URL]) { lock.withLock { createdFolders = folders } }

    func opened(_ session: OutputFolderSession) { lock.withLock { self.session = session } }

    /// Removes the folders this run created, deepest first, if they are
    /// empty: rmdir only ever removes an empty folder.
    func removeEmptyCreatedFolders() {
        for created in lock.withLock({ createdFolders }) {
            _ = created.withUnsafeFileSystemRepresentation { $0.map { rmdir($0) } }
        }
    }

    /// Ends the output folder session and prints what it removed and left.
    /// Returns false when something could not be removed or put back.
    func finish(completed: Bool) -> Bool {
        guard let session = lock.withLock({ self.session }) else {
            removeEmptyCreatedFolders()
            return true
        }
        let ending = session.finish(completed: completed)
        if !ending.replaced.isEmpty {
            progress.note("Replaced \(ending.replaced.count) files of an earlier run (--overwrite).")
        }
        if !ending.removed.isEmpty {
            progress.note("Removed \(ending.removed.count) files of an earlier run that this run did not write "
                + "(--overwrite):\n  " + ending.removed.joined(separator: "\n  "))
        }
        for (name, reason) in ending.notRemoved {
            progress.note("Warning: the earlier \(name) could not be removed: \(reason).")
        }
        for file in ending.stranded {
            progress.note("Warning: the earlier \(file.name) could not be put back (\(file.reason)). It is kept as "
                + "the hidden file \(file.backup) in the output folder; rename it to \(file.name) to get it back. "
                + "In Finder, press Command-Shift-. (full stop) to show hidden files.")
        }
        // Listed only beside files this run wrote, where they could be
        // mistaken for its own.
        if !ending.fromOtherRuns.isEmpty, !session.writtenNames.isEmpty {
            progress.note("These files in the output folder were not written by this run. They are from an earlier "
                + "run and may come from a different scan or segmentation:\n  "
                + ending.fromOtherRuns.joined(separator: "\n  "))
        }
        removeEmptyCreatedFolders()
        return ending.notRemoved.isEmpty && ending.stranded.isEmpty
    }
}

/// Ctrl-C, SIGTERM and SIGHUP cancel the run instead of ending the
/// process, so the run stops at its next check and removes its temporary
/// files. A second one quits at once, except while a file pair is being
/// written or swapped: that is finished or undone first. The signals must
/// already be ignored, so the dispatch sources receive them.
private func stopOnSignals(_ work: Task<Bool, Error>, context: RunContext) {
    for stopSignal in RunContext.stopSignals {
        let source = DispatchSource.makeSignalSource(signal: stopSignal, queue: .global())
        source.setEventHandler {
            // Signals that arrive close together are delivered as one event
            // with a count.
            var count = max(Int(source.data), 1)
            if context.recordStop(stopSignal) {
                context.progress.note("Stopping at the next safe point. Press Ctrl-C again to quit at once; "
                    + "a file pair being written is finished or undone first.")
                work.cancel()
                count -= 1
            }
            guard count > 0 else { return }
            let waits = context.gate.quitWhenSafe { quitNow(stopSignal, context: context) }
            if waits { context.progress.note("Quitting once the file pair being written is finished or undone.") }
        }
        source.resume()
        context.sources.append(source)
    }
}

/// Quits at once: removes the temporary compiled model and the empty
/// folders this run created, then ends the process by the signal itself.
private func quitNow(_ stopSignal: Int32, context: RunContext) -> Never {
    TemporaryModelFiles.removeAllNow()
    context.removeEmptyCreatedFolders()
    signal(stopSignal, SIG_DFL)
    raise(stopSignal)
    exit(128 + stopSignal)
}

/// Reports a stopped run, then ends the process by the stop signal itself
/// rather than with an exit status, so a shell script that ran the tool
/// stops as well (the shell reports status 130 for Ctrl-C).
private func endStopped(_ context: RunContext) -> Never {
    context.progress.note("Stopped. Each file this run wrote is complete, and no partial file was left.")
    let stopSignal = context.stopSignal ?? SIGINT
    signal(stopSignal, SIG_DFL)
    raise(stopSignal)
    exit(128 + stopSignal)
}

/// A problem with the command's inputs, found before the run starts.
private struct InputError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

// MARK: - Run

/// Returns whether the run wrote what was asked for (see `Options.usage`).
private func run(_ options: Options, context: RunContext) async throws -> Bool {
    let progress = context.progress
    progress.note("DentalSurfaceKit \(DentalSurfaceKitVersion.string). For education and research only: not a medical device. Check every surface against the source images.")

    // Fail before the long run rather than after it: the inputs and the
    // output folder first, then the model, then the scan.
    for (what, url) in [("DICOM folder or file", options.dicomFolder), ("model", options.modelURL)]
    where !FileManager.default.fileExists(atPath: url.path) {
        throw InputError("The \(what) \(url.path) does not exist.")
    }
    let folder = options.outputFolder
    try prepareOutputFolder(folder, context: context)
    guard FileManager.default.isWritableFile(atPath: folder.path) else {
        throw InputError("The output folder \(folder.path) cannot be written to.")
    }
    let session = try OutputFolderSession(
        folder: folder, plannedNames: options.plannedFileNames, overwrite: options.overwrite, gate: context.gate
    )
    context.opened(session)
    for note in session.startNotes { progress.note(note) }
    try session.refuseEarlierFiles()
    if session.lockState == .unsupported {
        progress.note("Note: this disk cannot lock the output folder (FAT, exFAT and some network disks cannot), "
            + "so make sure no other dental-surfaces run writes to it at the same time.")
    }

    progress.note("Loading the model.")
    let segmenter = try await DentalSegmenter.load(modelAt: options.modelURL)

    let study = try CBCTStudy.load(from: options.dicomFolder, seriesIndex: options.seriesIndex) { message in
        progress.update(message)
    }
    let spacing = study.voxelSpacing
    progress.note("Loaded \(study.columns) x \(study.rows) x \(study.slices) voxels at "
        + "\(format(spacing.column)) x \(format(spacing.row)) x \(format(spacing.slice)) mm.")
    if study.unreadableFileCount > 0 {
        progress.note("Warning: \(study.unreadableFileCount) file(s) in this folder look like scan slices but could "
            + "not be read (no permission to read them, empty, cut short or damaged). If any of them belong to "
            + "this scan, the volume is missing slices and the surfaces may stop short; check that the folder "
            + "was copied completely, and check the surfaces against the scan.")
    }

    let started = Date()
    let result = try await segmenter.segment(study) { message in
        progress.update(message)
    }
    progress.note("Segmented in \(Int(Date().timeIntervalSince(started).rounded())) s. Found: "
        + (result.structuresFound.isEmpty ? "nothing" : result.structuresFound.map(\.title).joined(separator: ", ")) + ".")

    return try writeSurfaces(result, options: options, session: session, progress: progress)
}

/// Creates the output folder, after checking everything that can be
/// checked first: an existing file in the way, a folder name that is too
/// long, a parent that cannot be written to. The folders it creates are
/// noted before creating them, so they are removed again if creation fails
/// part-way or the run writes nothing.
private func prepareOutputFolder(_ folder: URL, context: RunContext) throws {
    let fileManager = FileManager.default
    var isFolder: ObjCBool = false
    if fileManager.fileExists(atPath: folder.path, isDirectory: &isFolder) {
        guard isFolder.boolValue else {
            throw InputError("The output folder \(folder.path) is a file, not a folder. Choose another --out.")
        }
        return
    }
    var missing: [URL] = []
    var parent = folder.standardizedFileURL
    while !fileManager.fileExists(atPath: parent.path, isDirectory: &isFolder), parent.pathComponents.count > 1 {
        missing.append(parent)
        parent = parent.deletingLastPathComponent()
    }
    guard isFolder.boolValue else {
        throw InputError("The output folder cannot be created: \(parent.path) is a file, not a folder.")
    }
    for created in missing where created.lastPathComponent.utf8.count > Int(NAME_MAX) {
        throw InputError("The output folder cannot be created: the folder name \"\(created.lastPathComponent.prefix(40))…\" "
            + "is longer than the \(NAME_MAX) bytes a folder name may have.")
    }
    guard folder.path.utf8.count < Int(PATH_MAX) else {
        throw InputError("The output folder cannot be created: its path is longer than the \(PATH_MAX) bytes a path may have.")
    }
    guard fileManager.isWritableFile(atPath: parent.path) else {
        throw InputError("The output folder cannot be created: \(parent.path) cannot be written to.")
    }
    context.willCreate(missing)
    do {
        try fileManager.createDirectory(at: folder, withIntermediateDirectories: true)
    } catch {
        context.removeEmptyCreatedFolders()
        throw InputError("The output folder \(folder.path) could not be created: \(error.localizedDescription)")
    }
}

/// Builds and writes every requested surface, then prints what was
/// written. A structure that cannot be built or written is skipped with a
/// note; the run carries on with the others.
///
/// With `--overwrite`, an earlier run's pair is set aside just before this
/// run writes the same names, and put back if that write fails. What else
/// is removed is decided when the run ends (`OutputFolderSession.finish`).
private func writeSurfaces(
    _ result: DentalSegmentationResult, options: Options, session: OutputFolderSession, progress: ProgressPrinter
) throws -> Bool {
    var written: [String] = []
    let outcome = try buildAndWrite(result, options: options, session: session, written: &written, progress: progress)
    progress.note(written.isEmpty
        ? "No surfaces were written."
        : "Wrote \(written.count) files to the output folder:\n  " + written.joined(separator: "\n  "))
    // Success: something was written, no found structure failed to build
    // or write, and nothing named with --structures (or --combined) was
    // left out. Without --structures, structures the model did not find (or
    // found only as fragments) are simply skipped.
    if written.isEmpty || outcome.buildFailed || outcome.combinedFailed { return false }
    return options.structures == nil || outcome.missed.isEmpty
}

private func buildAndWrite(
    _ result: DentalSegmentationResult, options: Options, session: OutputFolderSession,
    written: inout [String], progress: ProgressPrinter
) throws -> (missed: [DentalStructure], buildFailed: Bool, combinedFailed: Bool) {
    let found = Set(result.structuresFound)
    let requested = options.structures ?? DentalStructure.allCases
    var missed: [DentalStructure] = []
    for structure in requested where !found.contains(structure) {
        progress.note("Skipping the \(structure.name): the model found none in this study.")
        missed.append(structure)
    }
    var built: [DentalStructure] = []
    var buildFailed = false
    for structure in requested where found.contains(structure) {
        progress.note("Building the \(structure.name) surface (\(options.style.rawValue)).")
        do {
            let surface = try result.surface(for: structure, style: options.style)
            written += try write(surface, stem: options.stem(for: structure), session: session)
            built.append(structure)
        } catch let error as OutputFolderError {
            progress.note("error: \(error.localizedDescription)")
            buildFailed = true
        } catch let error as DentalSurfaceKitError {
            switch error {
            case .surfaceTooSmall:
                // Only fragments were labelled: treated like a structure not found.
                progress.note("Skipping the \(structure.name): \(error.localizedDescription)")
                missed.append(structure)
            case .notEnoughMemory, .surfaceBuildFailed:
                // Both messages name the structure.
                progress.note(error.localizedDescription)
                buildFailed = true
            default:
                throw error
            }
        }
    }
    var combinedFailed = false
    if options.combined, !built.isEmpty {
        progress.note("Building the combined surface (smooth).")
        do {
            let surface = try result.combinedSurface(for: built)
            written += try write(surface, stem: OutputFileNames.combinedStem, session: session)
        } catch let error as OutputFolderError {
            progress.note("error: \(error.localizedDescription)")
            combinedFailed = true
        } catch let error as DentalSurfaceKitError {
            switch error {
            case .surfaceTooSmall, .notEnoughMemory, .surfaceBuildFailed:
                progress.note("Skipping the combined surface: \(error.localizedDescription)")
                combinedFailed = true
            default:
                throw error
            }
        }
    } else if options.combined {
        combinedFailed = true
    }
    return (missed, buildFailed, combinedFailed)
}

/// Writes the sidecar and then the STL (see `OutputFolderSession.writePair`),
/// and returns the two lines for the summary.
private func write(_ surface: DentalSurface, stem: String, session: OutputFolderSession) throws -> [String] {
    try session.writePair(stem: stem, sidecar: try surface.sidecarJSON()) { url in
        try surface.writeSTL(to: url)
    }
    let problems = surface.printReadinessProblems
    let check = surface.isPrintReady.map { ready in
        ready ? "closed manifold" : "NOT print-ready: in the sidecar, " + problems.joined(separator: "; ")
    } ?? "exact voxels; not checked or closed"
    return ["\(stem).stl (\(surface.triangleCount) triangles, \(check))", "\(stem).json"]
}

private func format(_ value: Double) -> String {
    String(format: "%.3g", value)
}

/// For errors before a run starts (argument parsing), when no progress line
/// can be open.
private func printError(_ message: String) {
    writeText(message + "\n")
}

/// Writes all of `text`, dropping what cannot be written. With SIGPIPE
/// ignored, a closed pipe or a lost terminal gives EPIPE or EIO here, and a
/// lost message is better than a run ended outside its safe points.
/// `FileHandle.write(_:)` is not used: it raises an Objective-C exception on
/// those errors, which ends the process.
private func writeText(_ text: String, to descriptor: Int32 = STDERR_FILENO) {
    Array(text.utf8).withUnsafeBytes { bytes in
        var offset = 0
        while offset < bytes.count, let base = bytes.baseAddress {
            let count = Darwin.write(descriptor, base + offset, bytes.count - offset)
            if count < 0, errno == EINTR { continue }
            guard count > 0 else { return }
            offset += count
        }
    }
}

// MARK: - Options

private enum UsageError: Error {
    case help
    case version
    case missingValue(String)
    case unexpectedValue(String)
    case unknownOption(String)
    case missingArgument(String)
    case invalidValue(String, String)
    case noStructures
    case unsupportedModel(String)
    case extraArgument(String)

    var message: String {
        switch self {
        case .help, .version: ""
        case .missingValue(let option): "error: \(option) needs a value."
        case .unexpectedValue(let option): "error: \(option) takes no value."
        case .unknownOption(let option): "error: unknown option \(option)."
        case .missingArgument(let what): "error: missing \(what)."
        case .invalidValue(let option, let value): "error: \(value) is not a valid value for \(option)."
        case .noStructures:
            "error: --structures needs at least one of "
                + DentalStructure.allCases.map(\.rawValue).joined(separator: ", ") + "."
        case .unsupportedModel(let name): "error: \(DentalSurfaceKitError.unsupportedModelFile(name).localizedDescription)"
        case .extraArgument(let value): "error: unexpected argument \(value)."
        }
    }
}

private struct Options {
    var dicomFolder: URL
    var modelURL: URL
    var outputFolder: URL
    var style: SurfaceStyle = .smooth
    var structures: [DentalStructure]?
    var combined = false
    var seriesIndex: Int?
    var overwrite = false

    static let usage = """
    USAGE: dental-surfaces <dicom-folder> --model <path> --out <folder> [options]

    Builds STL surfaces of the jaws, teeth and mandibular canals from a CBCT
    DICOM series, running DentalSegmentator on this Mac. Each surface gets a
    JSON sidecar describing how it was made. For education and research only:
    not a medical device. Check every surface against the source images.

    ARGUMENTS:
      <dicom-folder>        Folder of DICOM files, or one multi-frame DICOM file.

    OPTIONS:
      --model <path>        DentalSegmentator.mlpackage made by
                            Tools/ModelConversion (or a .mlmodel, or a
                            compiled .mlmodelc).
      --out <folder>        Output folder; created if it does not exist.
      --style <style>       smooth (default) or exact-voxels.
      --structures <list>   Comma-separated subset of: upper-jaw, lower-jaw,
                            upper-teeth, lower-teeth, canals (default: all).
      --combined            Also write one smooth STL of the structures built
                            in this run (a jaw and its teeth fuse).
      --series <index>      Series to load when the folder holds several.
      --overwrite           Replace the files an earlier run wrote here under
                            the names this run uses. When the run completes,
                            earlier files under those names that it did not
                            write again (a structure not found this time) are
                            removed too. Files under other names stay, even
                            when an earlier run wrote them: structures left
                            out with --structures, the other --style, or
                            combined_smooth without --combined; the run lists
                            them at the end. A run that is stopped or fails
                            keeps every earlier file it did not replace.
      --version             Print the version.
      -h, --help            Show this help.
      --                    End of options: what follows is the DICOM folder,
                            even if its name starts with "-".

    An option's value can follow it or be joined to it with "=", as in
    --out=surfaces. A path starting with ~ starts in your home folder.

    Ctrl-C stops the run at the next safe point; files already written are
    complete, and earlier files this run did not replace are kept. A second
    Ctrl-C quits at once, but never in the middle of writing a file pair.

    EXIT STATUS:
      0    The surfaces were written. Without --structures, structures the
           model did not find (or found only as fragments) are skipped.
      1    An error, including: the DICOM folder or the model does not exist;
           the output folder cannot be created or written to, or another run
           is using it; the folder holds several series (the tool lists them;
           run again with --series); the model or the scan cannot be read;
           no surface written; a found structure that could not be built or
           written; a structure named with --structures (or the --combined
           surface) that could not be written; an earlier file --overwrite
           could not remove or put back.
      2    The command line was not valid.
      130  Stopped with Ctrl-C (129 for SIGHUP, 143 for SIGTERM).
    """

    /// The file name stem for a structure, such as "lower-jaw_smooth".
    func stem(for structure: DentalStructure) -> String { OutputFileNames.stem(for: structure, style: style) }

    /// Every file a run could write, for the up-front overwrite check.
    var plannedFileNames: [String] {
        var stems = (structures ?? DentalStructure.allCases).map(stem(for:))
        if combined { stems.append(OutputFileNames.combinedStem) }
        return stems.flatMap(OutputFileNames.names(forStem:))
    }

    static func parse(_ arguments: [String]) throws -> Options {
        // Help and version win over any mistake elsewhere on the line.
        let optionPart = arguments.prefix { $0 != "--" }
        if optionPart.contains(where: { $0 == "-h" || $0 == "--help" }) { throw UsageError.help }
        if optionPart.contains("--version") { throw UsageError.version }

        var positional: [String] = []
        var model: String?
        var output: String?
        var style = SurfaceStyle.smooth
        var structures: [DentalStructure]?
        var combined = false
        var series: Int?
        var overwrite = false
        var index = 0
        while index < arguments.count {
            var argument = arguments[index]
            if argument == "--" {
                positional += arguments[(index + 1)...]
                break
            }
            var joinedValue: String?
            if argument.hasPrefix("--"), let equals = argument.firstIndex(of: "=") {
                joinedValue = String(argument[argument.index(after: equals)...])
                argument = String(argument[..<equals])
            }
            func value() throws -> String {
                if let joinedValue {
                    guard !joinedValue.isEmpty else { throw UsageError.missingValue(argument) }
                    return joinedValue
                }
                index += 1
                guard index < arguments.count else { throw UsageError.missingValue(argument) }
                return arguments[index]
            }
            if joinedValue != nil, ["--combined", "--overwrite", "--version"].contains(argument) {
                throw UsageError.unexpectedValue(argument)
            }
            switch argument {
            case "--model": model = try value()
            case "--out": output = try value()
            case "--style":
                let raw = try value()
                guard let parsed = SurfaceStyle(rawValue: raw) else { throw UsageError.invalidValue(argument, raw) }
                style = parsed
            case "--structures":
                let raw = try value()
                var parsed: [DentalStructure] = []
                for name in raw.split(separator: ",").map({ $0.trimmingCharacters(in: .whitespaces) })
                where !name.isEmpty {
                    guard let structure = DentalStructure(rawValue: name) else {
                        throw UsageError.invalidValue(argument, name)
                    }
                    if !parsed.contains(structure) { parsed.append(structure) }
                }
                guard !parsed.isEmpty else { throw UsageError.noStructures }
                structures = parsed
            case "--combined": combined = true
            case "--series":
                let raw = try value()
                guard let parsed = Int(raw), parsed >= 0 else { throw UsageError.invalidValue(argument, raw) }
                series = parsed
            case "--overwrite": overwrite = true
            default:
                if argument.hasPrefix("-") { throw UsageError.unknownOption(arguments[index]) }
                positional.append(argument)
            }
            index += 1
        }
        guard let folder = positional.first else { throw UsageError.missingArgument("<dicom-folder>") }
        guard positional.count == 1 else { throw UsageError.extraArgument(positional[1]) }
        guard let model else { throw UsageError.missingArgument("--model <path>") }
        guard let output else { throw UsageError.missingArgument("--out <folder>") }
        let modelURL = URL(fileURLWithPath: expandingTilde(model))
        guard DentalSegmenter.modelFileExtensions.contains(modelURL.pathExtension.lowercased()) else {
            throw UsageError.unsupportedModel(modelURL.lastPathComponent)
        }
        return Options(
            dicomFolder: URL(fileURLWithPath: expandingTilde(folder)),
            modelURL: modelURL,
            outputFolder: URL(fileURLWithPath: expandingTilde(output), isDirectory: true),
            style: style,
            structures: structures,
            combined: combined,
            seriesIndex: series,
            overwrite: overwrite
        )
    }

    /// A leading ~ (your home folder) or ~name (another user's), which the
    /// shell does not expand inside quotes or after "=".
    private static func expandingTilde(_ path: String) -> String {
        path.hasPrefix("~") ? (path as NSString).expandingTildeInPath : path
    }
}

// MARK: - Progress

/// Prints progress to standard error. On a terminal, repeated messages of
/// the same kind (tile counts, decoding percentages) replace each other;
/// otherwise they are printed at most every five seconds.
private final class ProgressPrinter: @unchecked Sendable {
    private let lock = NSLock()
    private let isTerminal = isatty(STDERR_FILENO) != 0
    private var lastKind: String?
    private var lastPrinted = Date.distantPast
    private var lineOpen = false

    func note(_ message: String) {
        lock.lock()
        defer { lock.unlock() }
        writeText((lineOpen ? "\n" : "") + message + "\n")
        lineOpen = false
        lastKind = nil
    }

    func update(_ message: String) {
        lock.lock()
        defer { lock.unlock() }
        // The kind is the message without its numbers.
        let kind = message.filter { !$0.isNumber }
        if isTerminal {
            let prefix = lineOpen && kind == lastKind ? "\r\u{1B}[K" : (lineOpen ? "\n" : "")
            writeText(prefix + message)
            lineOpen = true
        } else if kind != lastKind || Date().timeIntervalSince(lastPrinted) >= 5 {
            writeText(message + "\n")
            lastPrinted = Date()
        }
        lastKind = kind
    }
}

#endif
