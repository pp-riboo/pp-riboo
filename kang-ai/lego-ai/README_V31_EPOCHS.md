# V3.1 epoch diagnostic
Requires the existing `training/train_v31_pilot.py` from the previous pilot package. No new dependencies. Do not overwrite the old report or dataset.

On the GPU server, after `source scripts/setup_gpu.sh`, run:

```
python3 training/train_v31_epochs.py --epochs 100 --batch-size 8
```

Frozen DINOv3 feature extraction uses the one visible GPU, then the lightweight MLP runs on CPU. The original two feature sets are retained. Each outer fold holds out one product; each inner validation split holds out one stage from each of the other two products. Train and validation metrics are logged each epoch, with class-weighted training and unweighted loss for comparison. Select by validation macro F1, break ties by validation loss, refit on the outer training pool for the selected number of epochs, then evaluate the outer product once. The same inner split is used to report Ridge training and validation metrics. Hyperparameters are fixed defaults, not tuned. No mask or depth inputs or localization head training. Small pilot curves are exploratory, not a final generalization estimate.

Outputs: `results/v31_epochs/report.json` and `results/v31_epochs/history.csv`.

Tests: `python3 -m unittest discover -s tests -p 'test_v31_epochs.py' -v`.
