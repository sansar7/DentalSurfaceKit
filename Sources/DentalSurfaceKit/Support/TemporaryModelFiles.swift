// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Darwin
import Foundation

/// The temporary files that loading a model makes, so they can be removed
/// when the segmenter is released, and all at once if the process has to
/// quit early (`removeAllNow()`).
///
/// - Core ML compiles a `.mlpackage` or `.mlmodel` straight into the
///   temporary directory, named after the file it is given: `<name>.mlmodelc`,
///   or `<name>_<UUID>.mlmodelc` when that name is taken. `DentalSegmenter`
///   moves that into a folder of its own, `DentalSurfaceKit-<process ID>-<UUID>`,
///   and removes the whole folder when it is released. A process that is
///   killed outright (`kill -9`, a crash) cannot remove it; the next load
///   removes such folders once the process that made them has ended.
/// - Loading a model makes empty `NSIRD_<process name>_*` folders in
///   `TemporaryItems` that Core ML never removes. The ones that appear while
///   a segmenter loads its model are removed with it, and only while empty.
package enum TemporaryModelFiles {
    /// What one segmenter made.
    struct Token: Hashable, Sendable {
        fileprivate let id = UUID()
    }

    private struct Entry {
        var folder: URL?
        var emptyFolders: [URL] = []
        /// Set while Core ML compiles: the name of the file it compiles, the
        /// compiled models of that name that were already there, and when
        /// it started.
        var compiling: (name: String, before: Set<String>, started: Date)?
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var entries: [Token: Entry] = [:]

    private static var temporaryDirectory: URL { FileManager.default.temporaryDirectory }
    private static var temporaryItems: URL { temporaryDirectory.appendingPathComponent("TemporaryItems", isDirectory: true) }

    /// Makes `DentalSurfaceKit-<UUID>` in the temporary directory and
    /// records it under a new token.
    static func makeFolder() throws -> (Token, URL) {
        removeFoldersOfEndedProcesses()
        let folder = temporaryDirectory.appendingPathComponent(
            "DentalSurfaceKit-\(getpid())-\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        let token = Token()
        lock.withLock { entries[token] = Entry(folder: folder) }
        return (token, folder)
    }

    /// A token with no folder, for a model that needs no compiling.
    static func makeToken() -> Token {
        let token = Token()
        lock.withLock { entries[token] = Entry() }
        return token
    }

    /// Runs Core ML's compile (`body`, given the file to compile), noting
    /// what it may be writing so that `removeAllNow()` can remove a
    /// half-written copy.
    ///
    /// Another process compiling a model of the same name writes its copy
    /// into the same temporary directory. So a `.mlpackage` is compiled
    /// through a link in `folder` named `<name>-<UUID>.mlpackage`: Core ML
    /// names its copy after the link, and no other process can have made a
    /// copy under that name. A `.mlmodel` is compiled where it is, because
    /// Core ML looks for an ML program's `weights` folder next to the path
    /// it is given, which a link elsewhere would break; its copy is known
    /// only by the model's name, the copies already there and the time.
    static func compile(
        _ modelURL: URL, in folder: URL, for token: Token, _ body: (URL) async throws -> URL
    ) async throws -> URL {
        var source = modelURL
        if modelURL.pathExtension.lowercased() == "mlpackage" {
            let name = "\(modelURL.deletingPathExtension().lastPathComponent)-\(UUID().uuidString)"
            source = folder.appendingPathComponent("\(name).\(modelURL.pathExtension)", isDirectory: true)
            try FileManager.default.createSymbolicLink(at: source, withDestinationURL: modelURL.absoluteURL)
        }
        let name = source.deletingPathExtension().lastPathComponent
        let before = Set(compiledModelNames(of: name))
        lock.withLock { entries[token]?.compiling = (name, before, Date()) }
        defer { lock.withLock { entries[token]?.compiling = nil } }
        return try await body(source)
    }

    /// Runs `body` (loading the model) and records the empty
    /// `NSIRD_<process name>_*` folders that appeared meanwhile.
    static func noteEmptyFolders<T>(for token: Token, during body: () async throws -> T) async rethrows -> T {
        let before = Set(itemReplacementFolders())
        defer {
            let made = itemReplacementFolders().filter { !before.contains($0) }
                .map { temporaryItems.appendingPathComponent($0, isDirectory: true) }
            lock.withLock { entries[token]?.emptyFolders += made }
        }
        return try await body()
    }

    /// Removes what `token` made and forgets it.
    static func remove(_ token: Token) {
        guard let entry = lock.withLock({ entries.removeValue(forKey: token) }) else { return }
        removeFiles(of: entry)
    }

    /// Removes every temporary model file this process made and still
    /// holds, including a compile in progress. For a process that quits at
    /// once; any segmenter still in use can no longer load its model.
    package static func removeAllNow() {
        let all = lock.withLock { () -> [Entry] in
            defer { entries.removeAll() }
            return Array(entries.values)
        }
        for entry in all {
            removeFiles(of: entry)
            // A compile in progress: Core ML's copy of the file it compiles,
            // new since the compile began.
            if let compiling = entry.compiling {
                for name in compiledModelNames(of: compiling.name) where !compiling.before.contains(name) {
                    let url = temporaryDirectory.appendingPathComponent(name)
                    let created = (try? url.resourceValues(forKeys: [.creationDateKey]))?.creationDate
                    if let created, created >= compiling.started.addingTimeInterval(-1) {
                        try? FileManager.default.removeItem(at: url)
                    }
                }
            }
        }
    }

    private static func removeFiles(of entry: Entry) {
        if let folder = entry.folder { try? FileManager.default.removeItem(at: folder) }
        // rmdir only ever removes an empty folder.
        for folder in entry.emptyFolders {
            _ = folder.withUnsafeFileSystemRepresentation { $0.map { rmdir($0) } }
        }
    }

    /// Removes `DentalSurfaceKit-<process ID>-<UUID>` folders whose process
    /// no longer runs. A process ID that has since been reused keeps its
    /// folder; that is the safe side.
    private static func removeFoldersOfEndedProcesses() {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: temporaryDirectory.path)) ?? []
        for name in names where name.hasPrefix("DentalSurfaceKit-") {
            let parts = name.dropFirst("DentalSurfaceKit-".count).split(separator: "-", maxSplits: 1)
            guard parts.count == 2, let pid = pid_t(parts[0]), pid > 0, UUID(uuidString: String(parts[1])) != nil
            else { continue }
            if kill(pid, 0) != 0, errno == ESRCH {
                try? FileManager.default.removeItem(at: temporaryDirectory.appendingPathComponent(name))
            }
        }
    }

    /// The names Core ML gives a compiled copy of a file named `name`:
    /// `<name>.mlmodelc`, or `<name>_<UUID>.mlmodelc` when that is taken.
    private static func compiledModelNames(of name: String) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: temporaryDirectory.path)) ?? []).filter { entry in
            guard entry.hasSuffix(".mlmodelc") else { return false }
            let stem = entry.dropLast(".mlmodelc".count)
            if stem == name { return true }
            guard stem.hasPrefix(name + "_") else { return false }
            return UUID(uuidString: String(stem.dropFirst(name.count + 1))) != nil
        }
    }

    private static func itemReplacementFolders() -> [String] {
        let prefix = "NSIRD_\(ProcessInfo.processInfo.processName)_"
        return ((try? FileManager.default.contentsOfDirectory(atPath: temporaryItems.path)) ?? [])
            .filter { $0.hasPrefix(prefix) }
    }
}
