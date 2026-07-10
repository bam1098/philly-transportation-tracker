from src.chunking.chunker import chunk_matter_record, split_into_sections


def test_split_into_sections_breaks_on_whereas_and_resolved():
    text = (
        "RESOLUTION\n\n"
        "Calling on the state to do a thing.\n\n"
        "WHEREAS, Bike safety matters a great deal to the city and its residents; and\n\n"
        "WHEREAS, The current rules are outdated and need reform; and\n\n"
        "BE IT RESOLVED, That Council supports this change."
    )
    sections = split_into_sections(text)

    assert len(sections) >= 2
    assert any("outdated" in s for s in sections)
    assert any("BE IT RESOLVED" in s for s in sections)


def test_split_into_sections_merges_short_fragments():
    text = "WHEREAS, ok; and\n\nWHEREAS, this next part is long enough to stand on its own as a real section of text; and"
    sections = split_into_sections(text)

    # the short first fragment should be merged into the next section, not left as its own tiny chunk
    assert all(len(s) >= 20 for s in sections)


def test_chunk_matter_record_produces_citable_chunks_with_matter_file():
    record = {
        "matter": {
            "MatterId": 25225,
            "MatterFile": "240768",
            "MatterTitle": "Calling on the state to pass a bike lane bill.",
            "MatterTypeName": "Resolution",
            "MatterStatusName": "ADOPTED",
            "MatterIntroDate": "2024-09-12T00:00:00",
        },
        "histories": [],
        "attachments": [
            {
                "MatterAttachmentId": 1,
                "MatterAttachmentName": "Resolution No. 240768",
                "MatterAttachmentHyperlink": "https://example.com/res.pdf",
                "extracted_text": (
                    "WHEREAS, Bike safety matters a great deal to working families in this city; and\n\n"
                    "WHEREAS, This is a second whereas clause that is long enough to be its own section; and"
                ),
            }
        ],
    }

    chunks = chunk_matter_record(record)

    assert len(chunks) >= 2  # at least a title chunk + one text chunk
    assert all(c.matter_file == "240768" for c in chunks)
    assert all(c.trust_tier == "official" for c in chunks)
    assert any(c.text == record["matter"]["MatterTitle"] for c in chunks)
