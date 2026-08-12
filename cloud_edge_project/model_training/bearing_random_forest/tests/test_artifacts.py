from pathlib import Path

from cloud_edge_project.model_training.bearing_random_forest.verify_artifacts import (
    verify_sha256sums,
    write_sha256sums,
)


def test_sha256_manifest_verifies_files_and_detects_tampering(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.joblib"
    first.write_bytes(b'{"ok":true}\n')
    second.write_bytes(b"model-bytes")
    sums_path = tmp_path / "SHA256SUMS"

    written = write_sha256sums(
        sums_path,
        {"reports/first.json": first, "model/second.joblib": second},
    )

    assert set(written) == {"reports/first.json", "model/second.joblib"}
    assert verify_sha256sums(sums_path, {"reports/first.json": first, "model/second.joblib": second}) == ()

    second.write_bytes(b"tampered")
    errors = verify_sha256sums(
        sums_path,
        {"reports/first.json": first, "model/second.joblib": second},
    )
    assert errors == ("SHA-256 不匹配: model/second.joblib",)
