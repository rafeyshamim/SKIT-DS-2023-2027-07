# Models Directory

This directory is the place for the Keras 3D CNN model weights, architecture artifacts, and training checkpoints.

## Directory Structure

```
models/
└── checkpoints/   # ModelCheckpoint saves (e.g. best_model.keras)
```

## Checkpoint Generation

Training checkpoints are automatically populated by `ModelTrainer` in `src/model/trainer.py` when running:

```bash
python main.py train
```

## Model used by the web backend

The 3D CNN of the web backend is stored in `backend/app/model_files/` (ONNX file and metrics file).
It is trained with `python scripts/train_nodule_model.py`. The Keras checkpoints of this folder are
used only by the command line pipeline (`main.py`); no Keras checkpoint is part of the repository.
