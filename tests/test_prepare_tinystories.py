import hashlib
import json

from scripts.prepare_tinystories import create_sample, sample_unique_stories


def test_sampling_is_deterministic_and_removes_exact_duplicates(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(
        b"Story A.\n<|endoftext|>\nStory B.\n<|endoftext|>\n"
        b"Story A.\n<|endoftext|>\nStory C.\n<|endoftext|>\n"
    )

    first, stats = sample_unique_stories(source, sample_count=2, seed=17)
    second, _ = sample_unique_stories(source, sample_count=2, seed=17)

    assert first == second
    assert len(first) == 2
    assert stats == {
        "source_records": 4,
        "unique_records": 3,
        "exact_duplicates_removed": 1,
        "selected_records": 2,
    }


def test_sample_writes_exact_hash_and_valid_manifest(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(b"Alpha story.\n<|endoftext|>\nBeta story.\n<|endoftext|>\n")
    output = tmp_path / "data" / "train.txt"
    manifest = tmp_path / "data" / "manifest.json"

    stats = create_sample(source, output, manifest, sample_count=10, seed=42)
    content = output.read_bytes()
    metadata = json.loads(manifest.read_text(encoding="utf-8"))

    assert stats["selected_records"] == 2
    assert metadata["content_bytes"] == len(content)
    assert metadata["content_sha256"] == hashlib.sha256(content).hexdigest()
    assert metadata["license"] == "CDLA-Sharing-1.0 (as stated on the dataset card)"
    records = content.split(b"\n<|endoftext|>\n")
    assert len(records) == stats["selected_records"] + 1
    assert records[-1] == b""
    assert all(records[:-1])
    assert metadata["retrieved_at_utc"].endswith("Z")
