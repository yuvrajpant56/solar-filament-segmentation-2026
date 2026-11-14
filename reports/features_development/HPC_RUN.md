# Run the frozen configuration on HPC

Copy or pull the current project code and `reports/` onto HPC first.
Keep the Stage 3 holdout `run.json` files, plus
`reports/features_holdout/evaluation_manifest.json`; they prevent reuse of the
10 holdout images already evaluated. Do not remove those manifests.

Use Python 3.11 or newer and run from the project root inside a CPU allocation:

```bash
cd /ABSOLUTE/PATH/TO/solar-filament-segmentation-2026
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[stage3]'

bash scripts/run_feature_evaluation.sh \
  /ABSOLUTE/PATH/TO/MAGFiLO_1.0_Kaggle_2026 \
  reports/features_development/frozen.json \
  /ABSOLUTE/PATH/TO/NEW_RESULTS_FOLDER
```

Replace the first path in `cd` with the project directory on HPC.
Replace the dataset path with the **extracted dataset root** containing
`train/train_images/` and `train/MAGFiLO_1.0_Annotations_kaggle2026_train.json`.
Do not point to the ZIP, `train/`, or `train_images/` itself.
Replace the final path with a new, empty output directory outside `data/raw/`.
Keep the middle argument unchanged; it contains the frozen model settings.

The command evaluates all 131 still-unused holdout images with the frozen winner
and two matched baselines. It saves metrics, summaries, and example error figures.
It processes one image at a time, uses CPU only, and needs no GUI. Allocate one CPU
and start with 8 GB memory, then check your scheduler's measured memory usage;
full-run runtime has not been benchmarked. Scheduler/account directives depend on
your site and are not included. This command does not submit the job itself.

If your environment is already installed, activate it and run only the last
command. Do not recreate an existing environment unnecessarily. Once this final
set is evaluated, do not use its scores for parameter tuning.
