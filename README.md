# Structure–metabolism coupling in Alzheimer's disease: whole-brain atrophy predicts regional FDG-PET hypometabolism beyond local atrophy

A label-free ridge model predicts each person's regional FDG hypometabolism from their whole-brain grey-matter atrophy, using regional measures in the AAL2 atlas. It is tested on held-out participants, and the fitted model is then interpreted spatially: local vs remote contributions to the expected FDG deficit, and regions where metabolism falls below that expectation (decoupling).

## Requirements

- Python 3.10+
- `pip install -r requirements.txt`
- Input data (not included): regional sMRI and FDG-PET measures, for example from ADNI (adni.loni.usc.edu, available on application); set the input path in `config.yaml`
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

