# Real-Time-Dynamic-Sign-Language-Recognition-System-with-LLM-Based-Sentence-Formation
Developed an offline, real-time sign language translation system to bridge communication gaps for the hearing-impaired by converting dynamic ASL gestures into coherent speech. Built using Python, MediaPipe, LSTM, and an on-device LLM to capture gesture sequences and refine them into grammatically accurate sentences.

# Real-Time Dynamic Sign Language Recognition System with LLM-Based Sentence Formation

An end-to-end, low-latency assistive communication system that translates dynamic American Sign Language (ASL) gestures into fluent spoken English in real time (< 500 ms latency).

> **Research Publication:** Presented at the *IEEE 5th Asian Conference on Innovation in Technology (ASIANCON 2025)*.  
> **DOI:** [10.1109/ASIANCON66527.2025.11280661](https://doi.org/10.1109/ASIANCON66527.2025.11280661)

---

## Overview
- **Problem:** Bridging communication barriers for the Deaf and hard-of-hearing community without bulky sensor gloves or high-latency cloud dependencies.
- **Pipeline:** Live Webcam (`OpenCV`) → Keypoint Extraction (`MediaPipe Holistic`) → Sequence Modeling (`LSTM / BiLSTM / GRU / 1D-CNN + Custom Temporal Attention`) → Sentence Refinement (On-Premise `LLM`) → Speech Output (`pyttsx3`).

## Key Features
- **Custom Dataset:** 2,400 video sequences (20 dynamic ASL words × 120 sequences × 30 frames) collected across varied lighting, backgrounds, and signers.
- **1,680-Dimensional Feature Vector:** Combines 1,662 pose, face, and hand landmarks from MediaPipe Holistic with 18 custom 3D Euclidean spatial distances.
- **Custom Temporal Attention:** Focuses on gesture-defining peak frames rather than redundant transitional frames.
- **Offline Speech Translation:** Converts raw recognized ASL keywords into grammatically correct sentences using a local LLM and vocalizes them via `pyttsx3`.

## Model Performance
| Model Architecture | Test Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **BiLSTM + Custom Attention** | 96.67% | 97.66% | 95.83% | 96.74% |
| **GRU + Custom Attention** | 96.46% | 97.25% | 95.83% | 96.54% |
| **LSTM + Custom Attention** | 95.00% | 96.15% | 93.75% | 94.94% |
| **1D-CNN + Custom Attention** | 94.79% | 95.59% | 94.79% | 95.19% |
| **1D-CNN (Without Attention)** | 89.17% | 89.98% | 87.92% | 88.94% |

## Tech Stack
- **Language:** Python 3.10+
- **Computer Vision:** OpenCV, MediaPipe Holistic
- **Deep Learning:** TensorFlow / Keras
- **NLP & Speech:** On-Premise LLM (Llama 3 / Qwen2 / SmolLM2), `pyttsx3`
- **Data Processing:** NumPy, Scikit-learn

## Setup
```bash
pip install -r requirements.txt
