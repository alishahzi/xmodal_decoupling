# xmodal_decoupling

Code for *Beyond Local Coupling: Whole-Brain Atrophy Predicts Regional FDG Hypometabolism across the Alzheimer's Disease Continuum* (DATA 2027).

A label-free ridge model predicts each person's regional FDG hypometabolism from their whole-brain grey-matter atrophy (ADNI, n = 1,530, AAL2 atlas). It is tested on held-out participants, and the fitted model is then interpreted spatially: local vs remote contributions to the expected FDG deficit, and regions where metabolism falls below that expectation (decoupling).

## Requirements

- Python 3.10+
- `pip install -r requirements.txt`
- ADNI data (`mydata_ADNI.xlsx`), not included; path set in `config.yaml`
- AAL2 atlas image in `../atlas/aal/` (for brain-surface figures)

## Usage

Run the modules in order from the repository root. The parcellation is set by `--atlas` (`aal2`, the default, or `dk`
for FreeSurfer Desikan-Killiany cortex plus aseg subcortex); data go to `../data/<atlas>/`, results to
`../outputs/<atlas>/<module>/` and figures to `../outputs/<atlas>/figures/`.

```bash
python m00_build_dataset.py        # cohort and analysis dataset
python m01_normative_gate.py       # held-out prediction against local, global and shuffled models
python m02_heldout_robustness.py   # robustness to training-set size and clinical stage
python m03_baselines_ablations.py  # stronger baseline, medial temporal ablation, within-stage shuffle
python m04_sensitivity.py          # sensitivity analyses (atlas, field strength, ComBat, reference group)
python m05_interpretation.py       # spatial interpretation: local/remote contributions, decoupling, CDR-SB
```

For the DK analysis, add `--atlas dk` to every command (e.g. `python m01_normative_gate.py --atlas dk`).

Figures are produced by the scripts in `Figure_scripts/` (one script per figure), or all at once with the runner:

```bash
python Figure_scripts/run_figures.py                                   # all figures, PNG, 600 dpi
python Figure_scripts/run_figures.py --figures fig2 fig4a --formats pdf tiff --dpi 300
python Figure_scripts/run_figures.py --atlas dk                        # DK figures (brain-surface figures skipped)
python Figure_scripts/run_figures.py --list                            # available figures
```

## Structure

```
config.yaml        paths and settings
xmodal/            shared library (harmonisation, normative models, cross-modal model, metrics, plotting)
m00 … m05          analysis pipeline (prediction and checks first, interpretation last)
Figure_scripts/    paper figures
```
