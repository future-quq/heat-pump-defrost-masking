"""Keep original tests intact. Only the named integration tests require a rebuild."""
import pytest

REBUILD = {
    "test_calibration_order",
    "test_cnn_and_reference_provenance",
    "test_cv_original",
    "test_dynamic_budget_and_capacity",
    "test_figure_deliverables",
    "test_figure_exports",
    "test_figures",
    "test_flip_and_paired_reference",
    "test_full_metrics",
    "test_identity_and_cap",
    "test_isolated_prefixes_and_frozen_folds",
    "test_manifest",
    "test_no_future_features",
    "test_reference_archives",
    "test_remove_trigger_and_labels",
    "test_same_weather_pairs",
    "test_sprint1_immutable",
    "test_tail_recall_uses_unmasked_forecasts",
    "test_tensor",
    "test_training_only_tau",
}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.path.name.startswith("test_sprint") and item.originalname in REBUILD:
            item.add_marker(pytest.mark.rebuild)
