# Smart Campus Waste Classification using Deep Learning

**Submitted by Yaduraj Singh**\
**Student ID 245UAI130**\
[Live Vercel demo](https://campus-waste-245uai130.vercel.app)

## Abstract

CampusSort is an image-classification prototype for identifying the material of
a single discarded item. It compares a convolutional neural network trained from
random initialization with an ImageNet-pretrained MobileNetV2 whose final
classifier is trained on TrashNet. Both models use the same stratified data split
and are evaluated on the same held-out images. The model selected by validation
macro F1 is exported to ONNX and deployed in a browser app.

## 1. Problem and objective

Waste photographs can contain visually similar materials. A silver wrapper may
look like metal, and a clear plastic bottle can resemble glass. This project asks
how well a small CNN and a pretrained image model distinguish six waste
categories when trained on a limited labeled dataset.

The app accepts a photo with one dominant object. Its output includes a material
prediction and the three highest model scores. Local waste collection rules
depend on the campus and the condition of the item.

## 2. Dataset and split

TrashNet is a collection by Gary Thung and Mindy Yang with 2,527 images.
Most photos show an object against white posterboard under room light or
sunlight. The dataset is imbalanced, especially for the trash category.
[TrashNet dataset and original project](https://github.com/garythung/trashnet)

| Category | Images |
| --- | ---: |
| Cardboard | 403 |
| Glass | 501 |
| Metal | 410 |
| Paper | 594 |
| Plastic | 482 |
| Trash | 137 |

The split is approximately 70% training, 15% validation, and 15% test, with
class proportions preserved using seed 42. Model weights are fitted on training
images. Validation macro F1 determines the checkpoint for each model and the
model shipped in the app. Test images are reserved for final evaluation.

## 3. Method

All inputs are resized to 128 × 128 RGB and normalized using the ImageNet
channel means and standard deviations. The custom CNN uses three convolution
blocks, spatial pooling, dropout, and a six-class output layer. Its training
images undergo random horizontal flips, small rotations, and brightness and
contrast changes.

The transfer-learning pipeline freezes the ImageNet-pretrained MobileNetV2
feature extractor. It computes 1,280 features per image and learns a six-class
linear classification head. Both pipelines use AdamW and cross-entropy loss. The custom CNN was trained
for 12 epochs at a learning rate of 0.001, and the MobileNetV2 head for 20
epochs at 0.002. Both use a batch size of 64.
The transfer model is a feature-extraction baseline with a fixed backbone.
This experiment compares the two pipelines as configured. It does not isolate
the effect of pretraining from architecture or augmentation.

```text
Training images → preprocessing → model training → validation checkpoint selection
Held-out images → preprocessing → both selected checkpoints → accuracy, macro F1, confusion matrices
Browser photo → 128 × 128 RGB tensor → ONNX inference → softmax → ranked predictions
```

## 4. Evaluation

Accuracy is the share of correct test predictions. Macro F1 averages the F1
score of each category equally, so the smaller trash category has the same
weight as paper. In the confusion matrix, rows are actual classes and columns
are model predictions. Off-diagonal cells count errors.

The run used **1768 training**, **379 validation**, and **380 test** images.

| Model | Best validation macro F1 | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: |
| Custom CNN | 70.4% | 68.7% | 66.9% |
| MobileNetV2 | 78.5% | 80.3% | 78.0% |

**Selected for deployment:** MobileNetV2.

### Custom CNN confusion matrix

| Actual / predicted | Cardboard | Glass | Metal | Paper | Plastic | Trash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cardboard | 52 | 2 | 1 | 2 | 3 | 0 |
| Glass | 5 | 48 | 8 | 1 | 13 | 1 |
| Metal | 2 | 11 | 33 | 5 | 5 | 6 |
| Paper | 2 | 3 | 5 | 71 | 5 | 3 |
| Plastic | 4 | 10 | 7 | 7 | 45 | 0 |
| Trash | 0 | 6 | 2 | 0 | 0 | 12 |

### MobileNetV2 confusion matrix

| Actual / predicted | Cardboard | Glass | Metal | Paper | Plastic | Trash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cardboard | 54 | 2 | 0 | 3 | 0 | 1 |
| Glass | 0 | 60 | 7 | 1 | 7 | 1 |
| Metal | 0 | 5 | 49 | 3 | 4 | 1 |
| Paper | 7 | 0 | 3 | 74 | 2 | 3 |
| Plastic | 0 | 8 | 5 | 3 | 56 | 1 |
| Trash | 2 | 1 | 1 | 3 | 1 | 12 |

The largest off-diagonal count for the deployed model was 8 plastic images predicted as glass.

## 5. Deployment and limitations

Vercel serves the page, model and ONNX Runtime Web files. The browser runs
inference locally using WebAssembly. Its softmax scores are relative model
scores and have not been calibrated against real-world probabilities.

The released models were measured on TrashNet. A separate campus photo study
would quantify performance on clutter, shadows, outdoor lighting, and local
waste items. No campus-photo accuracy is claimed. Mixed or unfamiliar items
can receive high scores for one of the six known categories. The classifier
can assist a demonstration of sorting by material, while actual disposal
depends on campus guidance.

## 6. Demo and viva

1. Open the app and classify a built-in sample. The sample photos are curated
   from the held-out set for the demo.
2. Upload a fresh photo of one item and compare the top three scores.
3. Show the model comparison and discuss one confusion-matrix error.

**Why use transfer learning?** ImageNet features provide a starting
representation of shapes, textures, and edges when task-specific data is limited.

**Why reserve a test set?** Reusing it during checkpoint selection would bias
the final estimate. Validation data supports tuning, and test data measures
performance after selection.

**Why do campus photos matter?** The background and lighting differ from
TrashNet. An independent set would measure performance under those conditions.

## References

- Gary Thung and Mindy Yang, *Classification of Trash for Recyclability Status*. [Dataset and project](https://github.com/garythung/trashnet)
- Mark Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. [CVPR paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.html)
- Microsoft, *ONNX Runtime Web*. [Documentation](https://onnxruntime.ai/docs/get-started/with-javascript/web.html)
