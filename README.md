# Counterfactual Explanations for Interpretable Prompted Breast Lesion Segmentation

Code accompanying the paper:

> S. Salii, P. Goktas, M. Graf, and M. Selimi, "Counterfactual Explanations for Interpretable Prompted Breast Lesion Segmentation," submitted to *IEEE Journal of Biomedical and Health Informatics*.

The repository contains the segmentation backbones (LSAM, decoder-only fine-tuned SAM), the evaluation of zero-shot SAM and MedSAM, the minimal counterfactual search with six perturbation operators, and all analysis scripts used for the reported results.

## Setup

```bash
conda create -n lsam python=3.10
conda activate lsam
pip install -r requirements.txt
```

Download the pretrained weights and place them in `checkpoints/`:

- SAM ViT-B: `sam_vit_b_01ec64.pth` from the [segment-anything](https://github.com/facebookresearch/segment-anything) repository
- MedSAM ViT-B: `medsam_vit_b.pth` from the [MedSAM](https://github.com/bowang-lab/MedSAM) repository (set the path in `evaluate_medsam.py`)

Trained LSAM and decoder-only checkpoints are provided as release assets (see Releases).

## Data

The datasets are not redistributed here. Download them from their original sources:

- **Curated BUSI**: Aumente-Maestro et al., *Comput. Methods Programs Biomed.* 260 (2025) 108540
- **BUS-BRA**: Gómez-Flores et al., *Med. Phys.* 51(4) (2024) 3110–3123

Prepare them into `data/<name>/images`, `data/<name>/masks` and split files with:

```bash
python prepare_curated_busi_dataset.py   # 70/10/20 split, fixed seed
python prepare_busbra_dataset.py         # all 1,875 images as test set
```

## Reproducing the results

| Analysis | Script(s) |
|---|---|
| Preprocessing | `preprocessing.py` |
| LSAM training | `train_lsam_v2_from_scratch.py --data_root data/Curated_BUSI_prepared` |
| Decoder-only fine-tuned SAM training | `train_decoder_only.py --data_root data/Curated_BUSI_prepared` |
| Segmentation evaluation | `evaluate_sam_baseline_busi.py`, `evaluate_lsam_v2.py`, `evaluate_decoder_only.py`, `evaluate_medsam.py` (each with `--data_root`) |
| Paired model comparisons (SAM, LSAM, decoder-only, MedSAM) | `stats/compare_models.py` |
| BUS-BRA patient-level tests | `analyze_busbra_clustered.py`, `stats/busbra_patient_level.py` |
| Perturbation operators and minimal counterfactual search | `perturbation_ops.py`, `counterfactual_search.py`, `validate_search_monotonicity.py` |
| Counterfactual batch (operator sensitivity, dominance by class) | `run_counterfactual_batch.py --data_root ...` |
| Counterfactual batch with the decoder-only backbone | `run_cf_decoder_only.py --data_root data/Curated_BUSI_prepared`, then `stats/backbone_comparison.py` |
| Lesion-size responsiveness | `analyze_lesion_size_responsiveness.py`, `plot_responsiveness_distribution.py` |
| BUS-BRA malignancy association | `analyze_busbra_malignancy_clustered.py` |
| Explanation reliability (fragility vs. segmentation quality) | `derive_thresholds_from_validation.py`, `validate_explanation_framework.py` |
| Disagreement maps and error localization | `compute_disagreement_maps.py`, `compute_operator_specific_maps.py`, `analyze_disagreement_regions.py` |
| Boundary-distance baseline | `compute_disagreement_boundary_baseline.py`, `stats/boundary_baseline_summary.py` |
| Image characteristics | `analyze_failure_characteristics.py`, `correlate_operator_fragility_with_characteristics.py` |
| Figures | `plot_*.py`, `generate_summary_figures.py` |

Per-case result files used for the reported tables are included in `results/`.

## Notes

- All models use ground-truth-derived bounding-box prompts at evaluation.
- Training uses random seed 42; the checkpoint with the lowest mean training loss is retained.
- Some scripts contain absolute paths from the original environment (for example the MedSAM checkpoint path); adjust these to your setup.

## License

Released under the MIT License (see `LICENSE`).
