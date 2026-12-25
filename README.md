<div align="center">

# CaptionAI — LoRA Fine-Tuned ViT-GPT2 & BLIP Image Captioning

[![Live Demo](https://img.shields.io/badge/Live_Demo-Vercel-10b981?style=for-the-badge&logo=vercel&logoColor=white)](https://caption-ai-alpha.vercel.app)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-PEFT_LoRA-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Flask](https://img.shields.io/badge/Flask-3.0-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)

</div>

## Problem & Solution

- **Problem:** Fine-tuning vision-language captioning models like ViT-GPT2 typically exceeds consumer 4 GB GPU memory limits, blocking local experimentation and reproducible evaluation.
- **Solution:** **ImageCaption** freezes the ViT encoder, applies **LoRA (PEFT)** adapters exclusively to GPT-2 decoder attention layers with `fp16`, batch size `1`, gradient accumulation (`16`), and gradient checkpointing—serving captions via a **Flask** backend with automatic **BLIP** fallback and **SacreBLEU / ROUGE-L** evaluation.

---

## Key Features

- **4 GB VRAM-Friendly LoRA Training:** Trains `nlpconnect/vit-gpt2-image-captioning` on Flickr30k within an RTX 3050 4 GB memory envelope (`configs/train_config.yaml`).
- **Dual-Model Runtime Switching:** Supports toggling between the custom LoRA-adapted ViT-GPT2 checkpoint and a pre-trained BLIP model with graceful fallback (`backend/app.py`).
- **Quantitative Evaluation Pipeline:** Includes reproducible split preparation (`src/prepare_data.py`), beam-search inference (`src/generate.py`), and validation scoring (`src/quick_eval.py`) using **SacreBLEU** and **ROUGE-L**.
- **Drag-and-Drop Web Interface:** Responsive upload UI (`frontend/templates/index.html`) with client/server file validation and instant caption generation.

---

## Architecture & Tech Stack

| Component | Stack |
| :--- | :--- |
| **Deep Learning & PEFT** | PyTorch, Hugging Face `transformers`, `peft` (LoRA), `accelerate`, ViT-GPT2, BLIP |
| **Evaluation & Data** | `evaluate`, `sacrebleu`, `rouge-score`, Pandas, Pillow, PyYAML |
| **Backend & Frontend** | Flask 3.0 REST server (`backend/app.py`), HTML5 / CSS / JS drag-and-drop UI |

---

## Local Setup & Quick Start

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. Prepare train/validation splits
bash scripts/run_prepare.sh

# 3. Run smoke check or full LoRA training
bash scripts/run_smoke_train.sh
bash scripts/run_train.sh

# 4. Evaluate on validation set (SacreBLEU & ROUGE-L)
python3 src/quick_eval.py --max_samples 500

# 5. Start the web app (http://127.0.0.1:7860)
bash scripts/run_web.sh
```

---

## Live Demo & Author

- **Live Demo:** [caption-ai-alpha.vercel.app](https://caption-ai-alpha.vercel.app)
- **Author:** [R. Praveen Prakash](https://github.com/praveen01-pr) · [Portfolio](https://praveenprakash.vercel.app) · [LinkedIn](https://www.linkedin.com/in/praveenprakash04)
