# FER-2013 final report

## Design and setup

I compared four model designs for seven-class facial expression recognition using FER-2013. The official test set was kept separate. A stratified split of the training partition produced 22,967 training and 5,742 validation images, with 7,178 test images. Grayscale inputs were normalized and standardized per image; MobileNetV2 used 224×224 RGB inputs scaled to [-1, 1]. Training used seed 42, Adam, batch size 32 and 15 epochs per stage. The initial learning rate was 0.001 and fine-tuning used 0.0001 to avoid changing pretrained features too quickly. Horizontal flips, rotation and zoom were applied only to training images for the augmented, transfer and main custom models.

The baseline uses Conv-BN-ReLU blocks and global average pooling. CustomNet uses learnable Swish, HardSwish in the head, channel-preserving residual blocks with learnable scaling and dropout, and squeeze-excitation gates to emphasize useful channels. Label smoothing (0.1) reduces overconfidence; focal loss (gamma 2) was tested as an alternative. The models output logits and the custom losses use stable logit-based calculations.

## Main results

| Model / setting | Test top-1 | Test top-5 | Macro F1 | Val. top-1 | Loss | Parameters | ms/image | Weights MiB | Export MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 43.93% | 95.61% | 0.3255 | 43.59% | 1.7078 | 94,471 | 12.81 | 0.36 | 1.30 |
| augmented | 47.44% | 95.81% | 0.3715 | 47.28% | 1.4174 | 94,471 | 13.10 | 0.36 | 1.30 |
| transfer_frozen | 43.69% | 95.60% | 0.3721 | 43.68% | 1.4462 | 2,266,951 | 151.22 | 8.65 | 10.55 |
| transfer_finetuned | 58.39% | 98.50% | 0.5404 | 58.52% | 1.1662 | 2,266,951 | 149.60 | 8.65 | 22.14 |
| custom | 61.37% | 98.48% | 0.5504 | 61.86% | 1.2300 | 308,577 | 41.05 | 1.18 | 4.28 |

Augmentation raised test accuracy by 3.51 percentage points without adding parameters. Fine-tuning improved MobileNetV2 by 14.70 points over its frozen stage. CustomNet had the highest final validation accuracy and was selected for export. Its test accuracy was 17.44 points above the baseline and its weight size was about 86% smaller than MobileNetV2. The baseline was faster, so CustomNet trades some speed for accuracy. Fine-tuned MobileNetV2 had slightly higher top-5 accuracy. Raw losses are not directly comparable between objectives. Timing uses 100 single-image eager predictions after five warm-ups on Kaggle; it is not an on-device benchmark.

## Controlled ablations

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

Each ablation used the same seed, split, optimizer and epoch count, without augmentation. Swish gave the best top-1 accuracy, while HardSwish gave the best macro F1. Cross entropy led in accuracy and label smoothing led in macro F1. Adding both custom layers increased macro F1 and top-5 accuracy but slightly decreased top-1 accuracy (61.29% to 61.04%), adding less than 1% more parameters. These are single-run comparisons, not proof of statistical significance. The main CustomNet uses augmentation and a HardSwish head, unlike the layer ablation.

## Error analysis and recommendation

CustomNet's test confusion matrix shows that happy was recognized well (1,467/1,774, 82.7% recall), while disgust was difficult (20/111, 18.0%). Fear was often predicted as sad (246 images), and sad as neutral (307). The small disgust class and visually similar expressions likely contribute to these errors. Macro F1 helps account for class imbalance. Future work could test class weighting and evaluate performance on a separate real-world dataset. I recommend CustomNet for further deployment testing because of its accuracy, compact weights and moderate inference latency. Facial expressions do not reliably establish a person's internal emotional state; the model should not be used to make consequential judgments about people.

The SavedModel export was independently evaluated in Kaggle and reproduced 61.37% top-1, 98.48% top-5 and 0.5504 macro F1. Nine standalone tests passed in Kaggle. Earlier experiments are preserved separately and are not used in these tables.
