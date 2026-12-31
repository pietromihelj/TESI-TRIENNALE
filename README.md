# EEG representation learning: VAEEG vs. classical decompositions

Code of my Bachelor's thesis. It compares **VAEEG**, a band-wise variational autoencoder for EEG, with linear and kernel decompositions (**PCA, FastICA, Kernel PCA**) as ways of building compact EEG representations.

## What is evaluated

1. **Signal reconstruction** (Pearson correlation, NRMSE and related metrics)
2. **Age regression** from the latent features
3. **Seizure detection**
4. **Sleep stage classification** (W, N1, N2, N3, REM)

## Method

EEG is resampled to 250 Hz and split into the whole band (1–30 Hz) and five sub-bands: delta, theta, alpha, low beta and high beta. One VAEEG is trained per sub-band (latent size 8–12) and the baselines are fitted on the whole band.

## Repository layout

| Path | Content |
|---|---|
| `model.py` | VAEEG encoder, decoder and losses |
| `pre_process*.py`, `dataset.py` | Filtering, artefact removal, clip generation |
| `model_training.py`, `baseline_models_training.py` | Training of VAEEG and baselines |
| `deploy.py`, `eval.py`, `evaluation_functions.py` | Inference and reconstruction evaluation |
| `age_regression.py`, `age_reg_vaeeg.py` | Age regression |
| `seizure_dataset_creation.py`, `sezure_detection.py` | Seizure detection |
| `sleep_stage_prediction.py` | Sleep staging |
| `models/` | Trained weights |
| `results/` | Metrics and figures |
| `sh_files/` | SLURM scripts used on the university cluster |

## Requirements

Python with `torch`, `mne`, `numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`, `pywt`, `portion`, `joblib`, `tqdm`, `tensorboard`.

## Running

The EEG datasets are not included (the code refers to CHB-MIT for seizures and the NCH Sleep DataBank for sleep). The paths inside `sh_files/` and some scripts point to my own machines and must be adapted.

```bash
python pre_process_and_dataset_creation.py --input_edf_dir <edf_dir>
python model_training.py --help
python eval.py --help
```

## Status

Research code, kept as used for the thesis. Comments are in Italian.
