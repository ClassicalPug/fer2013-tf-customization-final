# FER-2013 TensorFlow customization final

Seven-class facial expression classification using FER-2013. The corrected implementation uses the Week 8 architecture and component specifications. Previous experiments are preserved separately in `results/previous/`, `previous_artifacts/`, and `notebooks/`. Their numbers are not results of the corrected code.

## Environment

Local: Python 3.11 and `pip install -r requirements.txt`. TensorFlow 2.15.1 and Addons 0.23 are paired for compatibility. Addons is listed as requested but is not needed by the custom components. On Kaggle, use its installed TensorFlow and do not downgrade the GPU runtime.

Download https://www.kaggle.com/datasets/msambare/fer2013 and extract it into `data/` containing `train/` and `test/`. Raw data is excluded from Git. The corrected run uses a seeded stratified 80/20 split of the official training partition, batch size 32, and 15 epochs per stage. Non-transfer images are normalized then standardized per image; MobileNetV2 instead uses its required [-1,1] preprocessing after RGB conversion and resizing.

## Run commands

From the project root:

```bash
python -m pytest -q
python -m src.train --data data --model baseline
python -m src.train --data data --model augmented
python -m src.train --data data --model transfer
python -m src.train --data data --model custom
python -m src.ablation --data data --study all
python -m src.evaluate --data data --model results/corrected/custom_export
```

Use `--transfer` for the evaluator if evaluating a MobileNetV2 export. For Kaggle substitute the attached dataset directory for `data`. The evaluator expects the corrected exports, not the earlier exports. `python -m src.train --data data --model all` runs all main models. The transfer run needs internet or cached ImageNet weights. VS Code launch configurations are supplied, and GitHub Actions runs pytest.

## Results and artifacts

All corrected runs are complete. See [the final report](report.md) for the analysis and recommendation.

| Model / setting | Test top-1 | Test top-5 | Macro F1 | Val. top-1 | Loss | Parameters | ms/image | Weights MiB | Export MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 43.93% | 95.61% | 0.3255 | 43.59% | 1.7078 | 94,471 | 12.81 | 0.36 | 1.30 |
| augmented | 47.44% | 95.81% | 0.3715 | 47.28% | 1.4174 | 94,471 | 13.10 | 0.36 | 1.30 |
| transfer_frozen | 43.69% | 95.60% | 0.3721 | 43.68% | 1.4462 | 2,266,951 | 151.22 | 8.65 | 10.55 |
| transfer_finetuned | 58.39% | 98.50% | 0.5404 | 58.52% | 1.1662 | 2,266,951 | 149.60 | 8.65 | 22.14 |
| custom | 61.37% | 98.48% | 0.5504 | 61.86% | 1.2300 | 308,577 | 41.05 | 1.18 | 4.28 |

### Activation (validation)

| Model / setting | Top-1 | Top-5 | Macro F1 | Loss | Parameters |
| --- | --- | --- | --- | --- | --- |
| ReLU | 58.39% | 98.14% | 0.5472 | 1.3557 | 308,568 |
| Swish | 61.69% | 98.15% | 0.5703 | 1.6765 | 308,578 |
| HardSwish | 61.11% | 97.96% | 0.5811 | 1.6506 | 308,568 |

### Loss (validation)

| Model / setting | Top-1 | Top-5 | Macro F1 | Loss | Parameters |
| --- | --- | --- | --- | --- | --- |
| CE | 61.69% | 98.15% | 0.5703 | 1.6765 | 308,578 |
| LabelSmoothing | 61.04% | 95.94% | 0.5765 | 1.4120 | 308,578 |
| Focal | 60.05% | 98.03% | 0.5747 | 0.9945 | 308,578 |

### Layer (validation)

| Model / setting | Top-1 | Top-5 | Macro F1 | Loss | Parameters |
| --- | --- | --- | --- | --- | --- |
| Without | 61.29% | 94.53% | 0.5724 | 1.4686 | 305,646 |
| With | 61.04% | 95.94% | 0.5765 | 1.4120 | 308,578 |

The best model by final validation top-1 accuracy is CustomNet. Its [SavedModel](results/corrected/custom_export/) was independently evaluated in Kaggle and reproduced its test scores. All nine pytest cases passed in Kaggle (TensorFlow 2.21.0, Python 3.13). The local pinned environment and GitHub Actions still need verification.

Artifacts: [main results](results/corrected/model_results.csv), [activation results](results/corrected/activation_results.csv), [loss results](results/corrected/loss_results.csv), [layer results](results/corrected/layer_results.csv), [CustomNet confusion matrix](results/corrected/custom_confusion.csv), [training histories, weights and exports](results/corrected/). Earlier notebooks and artifacts are retained as historical work, not corrected results. See `results/previous/` for their metrics.

## Submission

Instructor GitHub username(s): **fill in before submission** and grant repository access if private.

Grading commit: **fill in the tested code commit hash** after uploading. Commit the README update and tag the submission snapshot `v1.0-submission`; a commit cannot contain its own hash. The tag identifies the final snapshot.

AI assistance: ChatGPT helped generate and revise Python implementations, tests, experiment commands, recovery steps, and documentation. Experiments were executed in Colab and Kaggle; the reported results come from saved experiment files.
