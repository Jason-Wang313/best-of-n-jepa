from __future__ import annotations

from experiments import artifact_integrity as integrity


def test_integrity_contract_covers_all_core_curve_tables():
    assert set(integrity.CURVE_TABLES) == {
        "latent_distortion_curves.csv",
        "learned_jepa_curves.csv",
        "visual_jepa_curves.csv",
        "multimodal_latent_curves.csv",
        "observability_ablation_curves.csv",
        "representation_comparison_curves.csv",
    }


def test_integrity_contract_requires_selected_tail_metrics():
    required = {
        "exact_selected_real",
        "exact_selected_score",
        "mc_selected_real_mean",
        "tail_rank_correlation",
        "latent_tail_real_gap",
        "high_n_regret",
        "deployment_gate",
    }
    assert required.issubset(integrity.CURVE_COLUMNS)


def test_integrity_contract_tracks_scorecards_and_visual_artifacts():
    assert "visual_jepa_summary.json" in integrity.REQUIRED_JSON
    assert "observability_ablation_summary.json" in integrity.REQUIRED_JSON
    assert "paper_scorecard_summary.json" in integrity.REQUIRED_JSON
    assert "exact_law_scorecard_summary.json" in integrity.REQUIRED_JSON
    assert "interval_scorecard_summary.json" in integrity.REQUIRED_JSON
    assert "deployment_gate_scorecard_summary.json" in integrity.REQUIRED_JSON
    assert "tail_false_positive_scorecard_summary.json" in integrity.REQUIRED_JSON
    assert "rank_preservation_scorecard_summary.json" in integrity.REQUIRED_JSON
    assert "inference_scaling_scorecard_summary.json" in integrity.REQUIRED_JSON
    assert "overselection_scorecard_summary.json" in integrity.REQUIRED_JSON
    assert "central_claim_scorecard_summary.json" in integrity.REQUIRED_JSON
    assert "claim_margin_scorecard_summary.json" in integrity.REQUIRED_JSON
    assert "fig7_visual_jepa_tail_hallucination.png" in integrity.REQUIRED_FIGURES
    assert "fig15_observability_ablation.png" in integrity.REQUIRED_FIGURES
    assert "fig16_tail_false_positive_scorecard.png" in integrity.REQUIRED_FIGURES
    assert "fig17_rank_preservation_scorecard.png" in integrity.REQUIRED_FIGURES
    assert "fig18_inference_scaling_scorecard.png" in integrity.REQUIRED_FIGURES
    assert "fig19_overselection_scorecard.png" in integrity.REQUIRED_FIGURES
    assert "fig20_central_claim_scorecard.png" in integrity.REQUIRED_FIGURES
    assert "fig21_claim_margin_scorecard.png" in integrity.REQUIRED_FIGURES
