# IISc rt-MRI-Project

# AI-Based Glottis Localization and Voiced/Unvoiced Classification from rt-MRI

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-PyTorch-orange)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-OpenCV-green)
![Research](https://img.shields.io/badge/Project-AI%2FML%20Research-6B7280)

**An end-to-end multimodal AI pipeline for glottis localization and voiced/unvoiced speech-frame classification using real-time MRI (rt-MRI) data.**

The project combines computer vision, deep learning and engineered physiological features to analyze glottal structures and classify speech frames.

---

## 1. Overview

The glottis plays an important role in human speech production. Analyzing its movement in real-time MRI sequences can provide useful information about speech activity.

This project develops a pipeline that processes rt-MRI frames, localizes the glottis region, extracts visual and geometric information, and classifies each frame as **voiced** or **unvoiced**.

The system combines:
- rt-MRI sequences and anatomical annotations.
- Glottis localization and region-of-interest (ROI) extraction.
- CNN-based visual feature learning.
- Geometric and physiological feature engineering.
- Multimodal feature fusion for classification.

## 2. How It Works

The pipeline follows these stages:

1. **MRI input:** Load rt-MRI frames and corresponding annotations.
2. **Preprocessing:** Prepare the frames for localization and feature extraction.
3. **Glottis localization:** Identify the glottis region and extract a focused ROI.
4. **Visual feature extraction:** Resize the ROI and process it using ResNet18.
5. **Physiological feature extraction:** Calculate eight geometric and physiological features.
6. **Feature fusion:** Combine the visual and physiological representations.
7. **Classification:** Predict whether the frame is voiced or unvoiced.

### Pipeline Architecture

<p align="center">
  <img src="image.png"
       alt="rt-MRI Speech Analysis Pipeline"
       width="850">
</p>

<p align="center">
  <img src="rt-MRI%20Speech%20Analysis%20Pipeline.png"
       alt="rt-MRI Speech Analysis Pipeline"
       width="850">
</p>


## 3. Glottis Localization and ROI Extraction

The localization stage identifies the glottis in each MRI frame and extracts a focused region of interest for downstream processing.

The localized ROI is resized to **224 × 224 × 3** before being passed to the visual feature extraction branch.

Image preprocessing and contour-based operations are used to derive the region and prepare it for feature analysis.

## 4. Model Architecture

The core model uses two parallel branches to learn complementary information from the localized glottis region:

<img width="711" height="413" alt="Screenshot 2026-10-08 at 9 49 25 PM" src="https://github.com/user-attachments/assets/b1d5f472-166a-4682-8eb1-da65acce76f2" />

### 4.1 Visual Feature Branch

- **Input:** 224 × 224 × 3 glottis ROI.
- **Backbone:** ResNet18.
- **Output:** 512-dimensional visual representation.

The CNN learns spatial and visual patterns from the MRI region containing the glottis.

### 4.2 Physiological Feature Branch

A fully connected network processes eight engineered features describing the glottal region:

1. Air pixels
2. Tissue pixels
3. Air-to-tissue ratio
4. Glottis length
5. ROI radius
6. ROI area
7. Contour curvature
8. Bulge depth

The branch transforms these eight input features into a **32-dimensional physiological representation**.

### 4.3 Multimodal Feature Fusion

The outputs of both branches are concatenated before classification.

| Feature branch | Output dimension |
|---|---:|
| ResNet18 visual branch | 512 |
| Physiological feature branch | 32 |
| **Combined representation** | **544** |

The fused 544-dimensional representation is passed to the classification network to predict:

- **Voiced**
- **Unvoiced**

## 5. Technology Stack

| Area | Technologies |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch, ResNet18 |
| Image processing | OpenCV |
| Numerical processing | NumPy |
| Model architecture | CNN, fully connected network |
| Feature learning | Visual and physiological feature fusion |

## 6. Repository Structure

```text
rtMRI-Project/
├── dataset/
│   └── dataset.py
├── model/
│   └── hybrid_model.py
├── preprocessing/
│   ├── circle.py
│   ├── endpoint.py
│   ├── loader.py
│   └── physiology.py
├── outputs/
├── config.py
├── main.py
├── train.py
└── README.md
```

## 7. Results and Evaluation

The project focuses on two connected tasks:

- **Glottis localization:** Identifying and extracting the glottis region from rt-MRI frames.
- **Voiced/unvoiced classification:** Classifying speech frames using the fused visual and physiological representation.

For a complete evaluation, report measured results for the relevant task, including:

| Task | Evaluation metrics |
|---|---|
| Glottis localization | IoU, Dice score or localization error, where applicable |
| Voiced/unvoiced classification | Accuracy, precision, recall and F1-score |

<p align="center">
  <img src="image1.png"
       alt="rt-MRI Speech Analysis Pipeline"
       width="550">
</p>

<img width="600" height="500" alt="Screenshot 2026-02-08 at 6 58 41 PM" src="https://github.com/user-attachments/assets/37eb7b3e-6a9b-4417-8711-fe67f91e0c4a" />
<img width="600" height="500" alt="Screenshot 2026-06-04 at 12 27 07 PM" src="https://github.com/user-attachments/assets/21cd4f34-e52c-4085-baef-020d705fca0f" />

The voiced/unvoiced classification model achieved the following results:

| Metric | Score |
|---|---:|
| Accuracy | 99.18% |
| Precision | 99.48% |
| Recall | 99.65% |
| F1-score | 99.57% |
| Macro F1-score | 0.95 |

- Evaluation samples: 607
- Correct predictions: 602
- Total samples generated by the pipeline: 3,033

## 8. Setup and Execution

The project uses Python and the dependencies configured for the research environment.

1. Clone the repository:

```bash
git clone <repository-url>
cd <repository-folder>
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

3. Install the dependencies listed in the repository's environment or requirements file.

4. Configure the dataset paths and parameters in the project configuration.

5. Run the appropriate training or inference entry point. The repository includes `train.py` and `main.py`; use the arguments and configuration expected by the selected script.

> The rt-MRI dataset and annotation files may need to be obtained separately. Configure their paths locally; do not commit restricted or sensitive research data to the repository.

## 9. Limitations

- Localization and classification performance depend on image quality and annotation consistency.
- Generalization should be evaluated across different subjects and recording sessions.
- Classification results depend on the available labels and the frame-level evaluation protocol.
- Reported performance should be interpreted in the context of the dataset, preprocessing and evaluation split.

## 10. Research Context

This work was carried out as an AI/ML research project at **SPIRE Lab, Indian Institute of Science (IISc), Bangalore**.

---

*The README describes the implemented pipeline and model design. Add measured evaluation results and representative outputs when reporting experimental performance.*
 README_IISc_rtMRI_Project (1).md…]()




