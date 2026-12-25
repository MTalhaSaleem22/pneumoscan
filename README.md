# PneumoScan

**PneumoScan** is a final-year project that uses deep learning to classify chest X-ray images into four dataset-defined categories: **Normal, Pneumonia, Mass (possible lung cancer) and Tuberculosis (TB)**.

It combines a DenseNet121 transfer-learning model with a Streamlit web app, Grad-CAM heatmaps, upload validation and PneumoBot, a chatbot powered by the Google Gemini API.

> **Important:** PneumoScan is an educational prototype, not a medical device. Its predictions are not diagnoses and must not be used for clinical decisions. A qualified healthcare professional must interpret medical images and confirm any suspected condition.

> **Known issues:** the model does not generalise well to images from outside its training sources, and it gives confident answers on blank or noise images. See [External and Sanity Checks](#external-and-sanity-checks) and [Limitations](#limitations).

**Live demo:** [pneumoscan-thelungdiseasedetectionapp.streamlit.app](https://pneumoscan-thelungdiseasedetectionapp.streamlit.app/)

## Contents

- [Features](#features)
- [Screenshots](#screenshots)
- [Model Classes](#model-classes)
- [Dataset](#dataset)
- [Model and Training](#model-and-training)
- [Training Notebooks](#training-notebooks)
- [Validation Results](#validation-results)
- [External and Sanity Checks](#external-and-sanity-checks)
- [How the App Works](#how-the-app-works)
- [Project Structure](#project-structure)
- [Setup and Run Locally](#setup-and-run-locally)
- [Deploy on Streamlit Community Cloud](#deploy-on-streamlit-community-cloud)
- [Limitations](#limitations)
- [Next Steps](#next-steps)
- [License](#license)
- [Acknowledgements](#acknowledgements)
- [Contributors](#contributors)

## Features

- **Four-class classification** with an ImageNet-pretrained DenseNet121 backbone.
- **Class probabilities** for all four classes, with a "Result uncertain" warning when the top confidence is below 60%.
- **Grad-CAM heatmap** overlaid on the uploaded X-ray, with an adjustable strength slider.
- **Upload validation** that rejects obvious non-X-rays: colour images, photos containing faces, nearly black or white images, document-like images and images that are too small.
- **PneumoBot**, a chatbot that answers general questions about lung conditions and the app. It is instructed not to diagnose and to decline off-topic questions. If the AI service is busy, it retries and switches to backup models automatically.
- **Built-in safety messaging:** a permanent disclaimer, and wording that treats the mass class as a finding, not a confirmed cancer.

## Screenshots


<p align="center">
  <img src="screenshots/app.png" alt="PneumoScan home screen" width="900">
</p>


### Prediction and class probabilities

Upload a chest X-ray and get the predicted class, the model's confidence and the probability for every class. Low-confidence results are flagged as uncertain instead of being presented as a firm answer.

<p align="center">
  <img src="screenshots/class_probabilities.png" alt="Prediction with class probabilities" width="900">
</p>

### Grad-CAM explainability

A heatmap is overlaid on the X-ray to show which regions influenced the prediction, so the result is not a black box. It is an interpretability aid, not a lesion outline.

<p align="center">
  <img src="screenshots/grad_cam.png" alt="Grad-CAM heatmap overlay" width="900">
</p>

### PneumoBot assistant

Ask follow-up questions about the predicted condition or the app. PneumoBot gives general information only, does not diagnose and points users to a doctor.

<p align="center">
  <img src="screenshots/pneumobot_ai_chat_assistant.png" alt="PneumoBot chat assistant" width="900">
</p>

## Model Classes

| Class folder | Meaning in this project |
|---|---|
| `lung_cancer` | Mass-related chest X-ray images, shown in the app as "Mass (possible lung cancer)" |
| `normal` | Normal images pooled from several sources |
| `pneumonia` | Pneumonia-labelled images |
| `tuberculosis` | Tuberculosis-labelled images |

The mass class should not be read as pathology-confirmed lung cancer. A mass on an X-ray is not proof of malignancy. The `lung_cancer` name describes the training class, not a clinical diagnosis.

## Dataset

The training set was built by combining images from several public chest X-ray collections. Normal images were pooled from multiple sources into one folder, and disease images were organised into their class folders.

The original download folders and a source manifest are no longer available, so the links below are source references, not a verified file-by-file record of where each image came from.

**Tuberculosis**
- [Tuberculosis (TB) Chest X-ray Database, Tawsifur Rahman et al.](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset). A composite collection whose description lists NLM (Montgomery and Shenzhen), NIAID TB Portal, RSNA and Belarus among its sources.
- [Shenzhen and Montgomery chest X-ray datasets](https://www.kaggle.com/datasets/kmader/pulmonary-chest-xray-abnormalities)
- [TBX11K Simplified](https://www.kaggle.com/datasets/vbookshelf/tbx11k-simplified)
- [Dataset of Tuberculosis Chest X-rays Images, Mendeley Data](https://data.mendeley.com/datasets/8j2g3csprk/1). 2,494 TB and 514 normal images from a hospital in Pakistan.

**Pneumonia**
- [Chest X-Ray Images (Pneumonia), Paul Mooney, Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

**Mass / lung-cancer-related**
- [NIH Chest X-rays, Kaggle](https://www.kaggle.com/datasets/nih-chest-xrays/data). Likely source of the mass-related images; the exact download could not be independently confirmed.

**Provenance note:** the Tawsifur Rahman composite lists the Belarus collection among its underlying sources. If that release was used, some Belarus-origin images may be included even though the standalone Belarus dataset was not downloaded separately. The original folders would be needed to settle this.

### Final class counts

| Class | Images |
|---|---:|
| Mass (lung cancer class) | 5,353 |
| Normal | 5,353 |
| Pneumonia | 5,353 |
| Tuberculosis | 4,330 |
| **Total** | **20,389** |

The data was split 80/20: **16,313 training** and **4,076 validation** images. These are the final counts recorded by the training notebook, not the sizes of the original source datasets.

## Model and Training

| Setting | Value |
|---|---|
| Backbone | DenseNet121 (ImageNet weights) |
| Input size | 224 × 224 × 3 |
| Batch size | 16 |
| Maximum epochs | 20 (early stopping may end training sooner) |
| Optimizer / learning rate | Adam / 0.00001 |
| Loss | Categorical cross-entropy |
| Random seed | 42 |
| Early stopping | Monitors validation loss, patience 4, restores best weights |

**Classification head:** Global Average Pooling, Dropout (0.3), Dense (256, ReLU), Dense (4, Softmax).

**Preprocessing and augmentation:** images are resized to 224 × 224 and rescaled to 0–1. Training augmentation includes rotation, zoom, shear and horizontal flipping. Class weights account for the smaller tuberculosis class, and a model checkpoint is saved during training.

## Training Notebooks

The `training/` folder holds the notebooks used to build and test the model. They are not needed to run the app.

| Notebook | Purpose |
|---|---|
| `pneumoscan_final_training.ipynb` | Main DenseNet121 training run |
| `resume_training_normal_focus.ipynb` | Continued training with a focus on the normal class |
| `pneumoscan_gradcam_fixed.ipynb` | Grad-CAM development and fixes |
| `pneumoscan_prediction_notebook.ipynb` | Running predictions on sample images |

Training used a public dataset that is not included in this repository.

## Validation Results

The training notebook reports **80% accuracy** on its validation split.

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Mass (lung cancer class) | 0.92 | 0.91 | 0.92 |
| Normal | 0.72 | 0.59 | 0.65 |
| Pneumonia | 0.77 | 1.00 | 0.87 |
| Tuberculosis | 0.79 | 0.70 | 0.74 |
| **Overall accuracy** | | | **0.80** |

Read these figures with care:

- They are validation results, not evidence of clinical performance or of generalisation to other hospitals or patient populations.
- The model over-predicts pneumonia (recall 1.00, precision 0.77) and misses many normal images (recall 0.59).
- Each class comes largely from different source datasets, so the model may partly learn dataset-specific traits such as scanner style, borders or markers instead of disease.
- The notebook's validation pipeline appears to use the configured image generator, so the figures are not an independent test result.

## External and Sanity Checks

These checks are small and informal. They show weaknesses of the model and are not a proper evaluation. They call the model directly, so they bypass the app's upload validation.

### Outside tuberculosis sample

I tried the model on a small sample of images from a separate public tuberculosis dataset that was not used in training. It labelled most of them as Mass (possible lung cancer) instead of tuberculosis. I have not confirmed why. One possible reason is that the model learned traits of the data sources instead of the disease.

### Blank and noise inputs

I fed the model images with no content. Every time it gave a confident answer, and the answer was tuberculosis:

| Input | Mass | Normal | Pneumonia | Tuberculosis |
|---|---:|---:|---:|---:|
| Black | 0.001 | 0.121 | 0.270 | 0.608 |
| Gray | 0.072 | 0.030 | 0.054 | 0.843 |
| White | 0.063 | 0.037 | 0.027 | 0.873 |
| Random noise | 0.001 | 0.000 | 0.000 | 0.999 |

None of these falls below the 60% threshold, so the "Result uncertain" warning would not flag them. Random noise was a single random draw, so its exact numbers can change between runs.

The two findings are separate: blank inputs lean towards tuberculosis, while real images from an outside tuberculosis dataset were mostly labelled Mass.

## How the App Works

1. The user uploads a JPG, JPEG or PNG chest X-ray.
2. Validation checks run on the original image: size, brightness, colour, document-like content, face detection and edge density.
3. The image is resized to 224 × 224 and passed to DenseNet121, which outputs four class probabilities.
4. The app shows the predicted class, confidence and optional probabilities. Results under 60% confidence are marked uncertain.
5. If enabled, Grad-CAM produces a heatmap from the last convolutional layer (`conv5_block16_concat`) and overlays it on the X-ray.
6. PneumoBot can answer general questions, using the current prediction as context.

Prediction and Grad-CAM run once per uploaded image, so chatting does not re-run the model.

**Grad-CAM** highlights regions that influenced the model's output. It is an interpretability aid, not a lesion outline or clinical localisation.

**PneumoBot** calls the Google Gemini API directly over HTTPS using the `requests` library. The default model is `gemini-3.5-flash-lite`, with `gemini-3.8-flash` and `gemini-3.6-flash` as automatic backups. It does not use retrieval (RAG), fine-tuning or autonomous agents.

## Project Structure

```text
PneumoScan/
├── app.py                              # Streamlit app
├── utils.py                            # Model loading, validation, prediction, Grad-CAM
├── model.keras                         # Trained model
├── face_detection_yunet_2023mar.onnx   # Face detector used by upload validation
├── requirements.txt
├── .env.example                        # Template for local API key
├── .gitignore
├── README.md
├── LICENSE
├── screenshots/                        # Images used in this README
│   ├── app.png
│   ├── class_probabilities.png
│   ├── grad_cam.png
│   └── pneumobot_ai_chat_assistant.png
└── training/
    ├── pneumoscan_final_training.ipynb
    ├── resume_training_normal_focus.ipynb
    ├── pneumoscan_gradcam_fixed.ipynb
    └── pneumoscan_prediction_notebook.ipynb
```

The app loads `model.keras` from its own folder. Save the trained model under that name in the notebook.

## Setup and Run Locally

Developed and tested with **Python 3.11**.

### 1. Clone the repository

```bash
git clone https://github.com/MTalhaSaleem22/PneumoScan.git
cd PneumoScan
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

Linux / macOS:
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your Gemini API key

Get a key from [Google AI Studio](https://aistudio.google.com/). Copy `.env.example` to `.env` and fill it in:

```
GEMINI_API_KEY=your_key_here
```

Optional settings:

```
LLM_MODEL=gemini-3.5-flash-lite
LLM_FALLBACK_MODEL=gemini-3.8-flash
```

Never commit `.env` or API keys to GitHub. The `.gitignore` already excludes `.env`. Without a key, the classifier still works and only PneumoBot is turned off.

### 5. Run

```bash
streamlit run app.py
```

Open the local URL shown in the terminal.

## Deploy on Streamlit Community Cloud

1. Push the project to GitHub, including `model.keras` (about 88 MB, under GitHub's 100 MB limit) and the `.onnx` face model.
2. Create the app at [share.streamlit.io](https://share.streamlit.io), set `app.py` as the main file and choose **Python 3.11** under Advanced settings.
3. Under **Settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   ```
4. Reboot the app after changing code or secrets.

## Limitations

- PneumoScan is an academic prototype, not approved or validated for clinical use.
- Combining datasets can introduce differences in image quality, equipment and patient populations, and the model may learn dataset source instead of disease.
- The mass class is not equivalent to pathology-confirmed lung cancer.
- The reported 80% accuracy comes from a validation split and is not an independent evaluation.
- The model gives confident predictions on inputs with no content (blank and noise images), and the 60% uncertainty warning does not catch them. See [External and Sanity Checks](#external-and-sanity-checks).
- On a small sample from an outside tuberculosis dataset, the model mostly predicted Mass, so predictions on images from outside the training sources can be wrong.
- The pneumonia source dataset (Paul Mooney) is described as chest X-rays of children aged one to five, so the model may have learned age-related appearance instead of disease. This is untested.
- Upload validation uses heuristic filters. They reject obvious non-X-rays but cannot prove that an image is a chest X-ray. A grayscale image without a face, such as a scanned page, can still pass.
- Grad-CAM shows model-relevant regions, not confirmed disease.
- PneumoBot's answers may be incomplete or wrong and do not replace professional medical advice. Free-tier Gemini API usage may be rate-limited or unavailable at busy times.

## Next Steps

- Test on more outside datasets and report results per data source.
- Split training and validation by data source instead of at random.
- Check for duplicate images across the merged source datasets.
- Look at calibration and add an "unknown" option for inputs the model has not seen.
- Check whether the tuberculosis class relies on low-level texture or contrast.

## License

The source code is released under the [MIT License](LICENSE). The datasets used for training keep their own licences, and PneumoScan is provided for educational use only, with no warranty.

## Acknowledgements

- Face detection uses the YuNet model from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo).
- Chest X-ray data comes from the public collections listed above. Please follow each dataset's licence and citation requirements.

## Contributors

**M Talha Saleem**
- [GitHub](https://github.com/MTalhaSaleem22)
- [LinkedIn](https://www.linkedin.com/in/m-talha-saleem/)

**Hasnain Ikram**
- [GitHub](https://github.com/HasnainMARS)
- [LinkedIn](https://www.linkedin.com/in/muhammad-hasnain-software/)

---

*PneumoScan: an academic exploration of deep learning for chest X-ray image classification.*