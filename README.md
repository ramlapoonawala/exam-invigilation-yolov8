# Exam Invigilation — Automated Cheating Detection System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0-orange?logo=pytorch)](https://pytorch.org/)
[![Roboflow](https://img.shields.io/badge/Dataset-Roboflow-blue)](https://roboflow.com/)
[![Google Colab](https://img.shields.io/badge/Run%20on-Google%20Colab-yellow?logo=google-colab)](https://colab.research.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A real-time computer vision system that automatically monitors exam halls and detects student behavior — flagging **cheating**, **phone use**, and **non-cheating** activity using a fine-tuned **YOLOv8** object detection model.

---

## Demo

| Non-Cheating | Cheating Detected | Phone Detected |
|:---:|:---:|:---:|
| Student focused on paper | Student looking sideways / copying | Unauthorized mobile device visible |

> Inference produces bounding boxes with class labels and confidence scores over exam hall footage.

---

## Problem Statement

Manual exam invigilation is labor-intensive and prone to human error. A single invigilator cannot monitor every student simultaneously. This project automates behavioral monitoring using deep learning, enabling scalable, consistent, and objective detection of suspicious activity in examination environments.

---

## Key Features

- **3-Class Detection** — Classifies every student bounding box as `cheating`, `non-cheating`, or `phone`
- **Transfer Learning** — Fine-tunes a pre-trained YOLOv8n (COCO) model on domain-specific exam data
- **High Accuracy** — Achieves **mAP50 of 85.74%** on the held-out test set
- **End-to-End Pipeline** — Dataset download → Training → Evaluation → Inference in a single notebook
- **Cloud-Ready** — Designed for Google Colab with GPU acceleration (Tesla T4) and Google Drive persistence
- **Annotated Output** — Saves prediction images with bounding boxes and confidence scores

---

## Model Performance

| Metric | Score |
|--------|-------|
| **mAP50** | **0.8574** |
| mAP50-95 | 0.4909 |
| Precision | 0.8699 |
| Recall | 0.7933 |

### Per-Class mAP50

| Class | mAP50 |
|-------|-------|
| Non-Cheating | 0.885 |
| Phone | 0.873 |
| Cheating | 0.814 |

---

## Dataset

- **Source:** [Offline Exam Monitoring — Roboflow Universe](https://universe.roboflow.com/)
- **Total Images:** 1,802 annotated exam hall images
- **Resolution:** 640 × 640 px
- **Annotation Format:** YOLOv8 bounding box labels
- **Classes:** `cheating` · `non-cheating` · `phone`

| Split | Images | Percentage |
|-------|--------|------------|
| Train | 1,492 | 83% |
| Val | 209 | 12% |
| Test | 101 | 6% |

---

## Architecture

```
YOLOv8n (nano)
├── Pre-trained on COCO (3.2 MB)
├── Fine-tuned via transfer learning
├── Input: 640 × 640 RGB images
└── Output: Bounding boxes + class labels + confidence scores
```

**Training Configuration:**

| Parameter | Value |
|-----------|-------|
| Epochs | 50 |
| Batch Size | 16 |
| Optimizer | AdamW (auto) |
| Early Stopping Patience | 10 |
| Augmentation | Flips, crops, color jitter |
| Hardware | Tesla T4 GPU (Google Colab) |

---

## Project Structure

```
ExamInvigilation Project/
├── Copy of ExamInvigilation.ipynb   # Main notebook (setup → train → evaluate → infer)
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation
└── LICENSE                           # MIT License
```

**Generated outputs (saved to Google Drive):**
```
outputs/
├── best.pt                           # Best trained model weights
├── results.png                       # Training loss & metric curves
├── confusion_matrix.png              # Per-class confusion matrix
├── PR_curve.png                      # Precision-Recall curve
└── predictions/                      # Annotated test set images
```

---

## Getting Started

### Option 1 — Google Colab (Recommended)

1. Open [Google Colab](https://colab.research.google.com/) and upload `Copy of ExamInvigilation.ipynb`
2. Set runtime to **GPU** (Runtime → Change runtime type → T4 GPU)
3. Mount your Google Drive when prompted
4. Add your Roboflow API key in the Dataset section
5. Run all cells sequentially

### Option 2 — Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/exam-invigilation.git
cd exam-invigilation

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter
jupyter notebook "Copy of ExamInvigilation.ipynb"
```

> A GPU is strongly recommended for training. CPU inference is supported but slower.

---

## Tech Stack

| Category | Technology |
|----------|-----------|
| Language | Python 3.10+ |
| Deep Learning | PyTorch 2.10.0 |
| Object Detection | Ultralytics YOLOv8 |
| Dataset Management | Roboflow |
| Visualization | Matplotlib, PIL |
| Compute | Google Colab (Tesla T4 GPU) |
| Storage | Google Drive |

---

## Limitations

- **Class imbalance** — The `phone` class has fewer training samples, slightly reducing phone detection reliability
- **Background confusion** — Model may occasionally confuse background elements with behavioral classes
- **Small object detection** — Phones at a distance are harder to reliably detect
- **Domain generalization** — Performance may vary in real-world classrooms with different lighting, camera angles, or seat arrangements not represented in the training data

---

## Future Improvements

- [ ] Expand dataset with more diverse classroom environments and camera angles
- [ ] Upgrade to YOLOv8s/m for improved accuracy at the cost of speed
- [ ] Implement real-time video stream inference (RTSP / webcam)
- [ ] Add alert system (email / SMS notifications) for flagged behavior
- [ ] Build a web dashboard for live monitoring

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics) for the YOLOv8 framework
- [Roboflow](https://roboflow.com/) for dataset hosting and management tools
- [Atom Camp](https://atomcamp.com/) — Project developed as part of the AI Engineering program

---

*Built with PyTorch & YOLOv8 | Atom Camp AI Engineering Assignment*
