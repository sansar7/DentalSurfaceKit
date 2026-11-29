// Copyright 2026 Sansar Gupta. Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE).
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import Foundation
import XCTest
@testable import DentalSurfaceKit

/// The metadata DentalSurfaceKit requires of a model package, compared with
/// `Tools/ModelConversion/expected_model_metadata.json`. The converter's
/// Python test compares its own definition with the same file, so editing
/// only one side fails one of the two tests.
final class DentalSegmentationModelMetadataTests: XCTestCase {
    private struct Fixture: Decodable {
        let requiredCreatorMetadata: [String: String]
        let labelsMetadataKey: String
        let labels: [String: Int]

        enum CodingKeys: String, CodingKey {
            case requiredCreatorMetadata = "required_creator_metadata"
            case labelsMetadataKey = "labels_metadata_key"
            case labels
        }
    }

    private static func fixture() throws -> Fixture {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Tools/ModelConversion/expected_model_metadata.json")
        return try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
    }

    func testRequiredMetadataMatchesTheConverterFixture() throws {
        let fixture = try Self.fixture()
        XCTAssertEqual(DentalModelInfo.requiredCreatorDefinedMetadata, fixture.requiredCreatorMetadata)
        XCTAssertEqual(DentalModelInfo.creatorMetadataLabelsKey, fixture.labelsMetadataKey)
        XCTAssertEqual(DentalModelInfo.expectedLabelMap, fixture.labels)
    }

    func testFixtureMetadataPassesTheLoaderCheck() throws {
        let fixture = try Self.fixture()
        var metadata = fixture.requiredCreatorMetadata
        let labels = try JSONSerialization.data(withJSONObject: fixture.labels, options: [.sortedKeys])
        metadata[fixture.labelsMetadataKey] = String(decoding: labels, as: UTF8.self)
        XCTAssertNoThrow(try DentalSegmentatorEngine.validateCreatorDefinedMetadata(metadata))
    }

    func testAMismatchNamesTheKeyAndTheRemedy() throws {
        var metadata = try Self.fixture().requiredCreatorMetadata
        metadata[DentalModelInfo.creatorMetadataCheckpointSHA256Key] = "0"
        XCTAssertThrowsError(try DentalSegmentatorEngine.validateCreatorDefinedMetadata(metadata)) { error in
            XCTAssertEqual(
                error.localizedDescription,
                "This model file is not the DentalSegmentator model DentalSurfaceKit expects (its provenance metadata "
                    + "com.dentalcbct.model.checkpoint_sha256 does not match the pinned DentalSegmentator checkpoint "
                    + "and conversion). Make it with Tools/ModelConversion/convert_dentalsegmentator.py, keeping the "
                    + "default --output-kind logits."
            )
        }
    }
}
