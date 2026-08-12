from pathlib import Path

import pytest

from cloud_edge_project.model_training.bearing_random_forest.dataset import (
    DatasetLayoutError,
    load_dataset_manifest,
    validate_dataset_layout,
)


from .dataset_env import DATASET_ROOT, REQUIRES_DATASET


pytestmark = REQUIRES_DATASET


def test_manifest_freezes_all_32_bearings_and_four_groups() -> None:
    manifest = load_dataset_manifest(DATASET_ROOT)

    assert len(manifest.bearings) == 32
    assert len({item.bearing_id for item in manifest.bearings}) == 32
    assert manifest.split_counts == {
        "01_主开发集_真实损伤": 14,
        "02_最终测试集_锁定": 3,
        "03_混合损伤挑战集": 3,
        "04_人工损伤辅助集": 12,
    }
    assert manifest.fold_counts == {1: 4, 2: 4, 3: 3, 4: 3}


def test_layout_contains_exactly_80_matching_mat_files_per_bearing() -> None:
    manifest = load_dataset_manifest(DATASET_ROOT)

    audit = validate_dataset_layout(manifest)

    assert audit.bearing_count == 32
    assert audit.mat_count == 2_560
    assert audit.errors == ()


def test_non_development_bearing_in_fold_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "dataset_split.csv").write_text(
        '"bearing_id","label","damage_source","split","source_directory","target_directory","mat_count"\n'
        '"K006","healthy","healthy_reference","02_最终测试集_锁定","x","y","80"\n',
        encoding="utf-8",
    )
    (tmp_path / "cv_folds.csv").write_text(
        '"bearing_id","label","validation_fold"\n"K006","healthy","1"\n',
        encoding="utf-8",
    )

    with pytest.raises(DatasetLayoutError, match="只能包含主开发集"):
        load_dataset_manifest(tmp_path)
