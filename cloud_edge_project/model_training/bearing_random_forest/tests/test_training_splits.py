import json
from pathlib import Path

import pandas as pd

from cloud_edge_project.model_training.bearing_random_forest.dataset import (
    ARTIFICIAL_SPLIT,
    DEVELOPMENT_SPLIT,
    load_dataset_manifest,
)
from cloud_edge_project.model_training.bearing_random_forest.train import (
    balance_training_rows,
    build_fold_split,
)


from .dataset_env import DATASET_ROOT, REQUIRES_DATASET


pytestmark = REQUIRES_DATASET


def test_each_fold_validates_only_unseen_real_development_bearings() -> None:
    manifest = load_dataset_manifest(DATASET_ROOT)

    all_validation_ids: set[str] = set()
    for fold in range(1, 5):
        split = build_fold_split(manifest, fold, include_artificial=False)
        assert split.train_bearing_ids.isdisjoint(split.validation_bearing_ids)
        assert all(
            item.split == DEVELOPMENT_SPLIT
            for item in manifest.bearings
            if item.bearing_id in split.validation_bearing_ids
        )
        assert not split.artificial_bearing_ids
        all_validation_ids.update(split.validation_bearing_ids)

    development_ids = {
        item.bearing_id for item in manifest.bearings if item.split == DEVELOPMENT_SPLIT
    }
    assert all_validation_ids == development_ids


def test_b_experiment_adds_artificial_bearings_to_training_only() -> None:
    manifest = load_dataset_manifest(DATASET_ROOT)
    split = build_fold_split(manifest, 1, include_artificial=True)
    artificial_ids = {
        item.bearing_id for item in manifest.bearings if item.split == ARTIFICIAL_SPLIT
    }

    assert split.artificial_bearing_ids == artificial_ids
    assert artificial_ids <= split.train_bearing_ids
    assert artificial_ids.isdisjoint(split.validation_bearing_ids)


def test_balancing_uses_equal_rows_and_equal_total_weight_per_bearing() -> None:
    frame = pd.DataFrame(
        {
            "source_bearing_code": ["A"] * 5 + ["B"] * 3 + ["C"] * 4,
            "label": ["healthy"] * 5 + ["outer_ring_damage"] * 3 + ["inner_ring_damage"] * 4,
            "value": range(12),
        }
    )

    balanced, weights = balance_training_rows(frame, random_state=20260811)

    assert balanced.groupby("source_bearing_code").size().to_dict() == {"A": 3, "B": 3, "C": 3}
    weight_totals = pd.Series(weights, index=balanced.index).groupby(
        balanced["source_bearing_code"]
    ).sum()
    assert weight_totals.round(12).nunique() == 1


def test_experiment_file_freezes_exactly_four_comparable_runs() -> None:
    path = Path(__file__).parents[1] / "experiments.json"
    config = json.loads(path.read_text(encoding="utf-8"))

    assert [item["name"] for item in config["experiments"]] == ["A1", "A2", "B1", "B2"]
    assert config["random_seed"] == 20260811
    assert config["random_forest"]["n_jobs"] == 6
    assert config["selection"]["macro_f1_tie_tolerance"] == 0.002
