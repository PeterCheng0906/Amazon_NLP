# Amazon E-commerce Customer Support NLP Pipeline

## Badges

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Flask](https://img.shields.io/badge/Demo-Flask-teal)
![ML](https://img.shields.io/badge/ML-scikit--learn%20%7C%20Transformers-orange)
![Tests](https://img.shields.io/badge/tests-pytest-green)

## Recruiter Summary

This repository demonstrates a complete applied MLE workflow: streaming data ingestion, raw data preservation, preprocessing, weak supervision, train/validation/test splitting, baseline and transformer model comparison, semantic retrieval, safe response generation, and an interactive Flask demo. The project is designed to be cloned, reviewed, and run without shipping private data, raw datasets, model weights, or local virtual environments.

## Table Of Contents

- [Project Overview](#project-overview)
- [Business Problem](#business-problem)
- [Dataset](#dataset)
- [Data Pipeline](#data-pipeline)
- [System Architecture](#system-architecture)
- [Modeling](#modeling)
- [Quick Start](#quick-start)
- [Tech Stack](#tech-stack)
- [Metrics](#metrics)
- [Visualizations](#visualizations)
- [Semantic Retrieval](#semantic-retrieval)
- [Response Generation](#response-generation)
- [Flask Demo](#flask-demo)
- [How To Run The Full Pipeline](#how-to-run-the-full-pipeline)
- [Repository Structure](#repository-structure)
- [Limitations](#limitations)
- [Future Work](#future-work)

## Project Overview

This project is an end-to-end machine learning engineering pipeline for customer-support automation using Amazon customer review data. It ingests large-scale review data, cleans and labels it, trains intent and sentiment classifiers, evaluates TF-IDF baselines against DistilBERT, and builds a semantic retrieval layer with FAISS. The final system detects customer intent, sentiment, and urgency, retrieves similar historical cases, and generates safe template-based support responses. A polished Flask demo ties the pipeline together for interactive recruiter-facing review.

## Business Problem

E-commerce platforms receive high-volume customer feedback across refunds, delivery issues, product quality complaints, questions, and positive experiences. Support teams need fast triage signals so they can route issues, detect frustration, and respond consistently without inventing account-specific details. This system helps classify support intent, estimate customer sentiment and urgency, retrieve similar historical cases, and draft safe response language that can be reviewed by a human support workflow.

## Dataset

- Source: HuggingFace dataset `kevykibbz/Amazon_Customer_Review_2023`
- Approximate scale: about 21M reviews / large-scale Amazon customer review data, based on the dataset card.
- Local workflow: sampled subsets were used for rapid prototyping and CPU-safe model iteration.
- Raw data is preserved under `data/raw/` and is not modified directly.
- Cleaned and model-ready artifacts are written into downstream data folders.

## Data Pipeline

```text
data/raw/        immutable raw samples
data/interim/    cleaned reviews and weak labels
data/processed/  train/validation/test splits and full processed retrieval data
```

Pipeline flow:

```text
raw data -> cleaned data -> weak labels -> processed splits
```

The loader streams review data from HuggingFace and writes sampled raw copies into `data/raw/`. Preprocessing normalizes text, removes missing and short reviews, creates `combined_text`, and writes cleaned files into `data/interim/`. Labeling adds weak supervision labels, and splitting creates model-ready files in `data/processed/` while preserving a full processed dataset for retrieval and demo use.

## Weak Labeling Strategy

Sentiment labels are derived from review ratings:

- `1-2`: negative
- `3`: neutral
- `4-5`: positive

Intent labels are keyword-based weak labels:

- `refund_return`
- `delivery_issue`
- `product_quality`
- `product_inquiry`
- `general_complaint`
- `positive_feedback`
- `other`

Urgency labels are assigned as `high`, `medium`, or `low` using high-risk keywords, negative sentiment, and support-critical intents. These intent labels are weak supervision labels, not human-annotated support-ticket labels, so model results should be interpreted as a practical MLE prototype rather than a fully supervised production classifier.

## System Architecture

```text
HuggingFace Amazon Reviews
-> Streaming sample
-> Raw data preservation
-> Preprocessing
-> Weak labeling
-> Train/val/test split
-> Baseline TF-IDF + Logistic Regression
-> DistilBERT comparison
-> Evaluation + visualization
-> FAISS semantic retrieval
-> Template-safe response generation
-> Flask web demo
```

## Modeling

The production-default model is a baseline sklearn pipeline using `TfidfVectorizer` and `LogisticRegression` with `class_weight="balanced"`. Hyperparameters are selected using validation macro F1, and the test set is evaluated once after model selection.

DistilBERT fine-tuning was implemented as an experimental comparison using `distilbert-base-uncased`. Under the current CPU-capped training run and keyword-driven weak labels, the TF-IDF baseline achieved stronger test macro F1 and lower inference cost, so it is selected as the production default for the Flask demo.

## Quick Start

Clone the repository, create a virtual environment, and install pinned dependencies:

```bash
git clone https://github.com/<your-username>/amazon-ecommerce-customer-support-nlp-pipeline.git
cd amazon-ecommerce-customer-support-nlp-pipeline
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Run tests and launch the Flask demo:

```bash
pytest
python app/app.py
```

If port 5000 is occupied:

```bash
PORT=5001 python app/app.py
```

Then open `http://127.0.0.1:5001`.

## Tech Stack

- Python
- scikit-learn
- HuggingFace Transformers
- PyTorch
- sentence-transformers
- FAISS
- Flask
- matplotlib
- seaborn

## Metrics

| Task | Model | Accuracy | Macro F1 | Weighted F1 | Macro Precision | Macro Recall |
|---|---:|---:|---:|---:|---:|---:|
| sentiment | baseline | 0.7487 | 0.7137 | 0.7547 | 0.7140 | 0.7167 |
| sentiment | BERT | 0.7680 | 0.7050 | 0.7539 | 0.7220 | 0.7051 |
| intent | baseline | 0.8804 | 0.8633 | 0.8806 | 0.8605 | 0.8685 |
| intent | BERT | 0.7620 | 0.6127 | 0.7415 | 0.8066 | 0.6161 |

BERT did not outperform the baseline in this run because training used a capped CPU sample and intent labels are keyword-driven weak labels. This is a model selection result, not a failure: the simpler model is cheaper, easier to serve, and better aligned with the weak-label signal available in this prototype.

## Visualizations

![Sentiment Macro F1](demo_assets/sentiment_macro_f1_comparison.png)

![Intent Macro F1](demo_assets/intent_macro_f1_comparison.png)

![Sentiment Accuracy](demo_assets/sentiment_accuracy_comparison.png)

![Intent Accuracy](demo_assets/intent_accuracy_comparison.png)

![Sentiment Confusion Matrix](demo_assets/sentiment_confusion_matrix.png)

![Intent Confusion Matrix](demo_assets/intent_confusion_matrix.png)

## Semantic Retrieval

The retrieval layer uses `sentence-transformers/all-MiniLM-L6-v2` to embed processed reviews and FAISS to search over normalized embeddings. It retrieves similar historical review cases for a new customer message, returning compact context such as similarity score, rating, sentiment, intent, and urgency. Retrieved cases are used only as contextual support signals for response generation and are not treated as identical customer cases.

## Response Generation

Response generation is deterministic and template-based. It does not require OpenAI, Claude, or any paid API. The generator uses predicted intent, sentiment, urgency, and optional retrieved cases to produce:

- `reply`
- `safety_notes`
- `recommended_next_step`
- `tone`

The generator is intentionally conservative: it avoids hallucinated refund approvals, order IDs, shipping dates, policy details, replacement guarantees, or unsupported escalation promises.

## Flask Demo

![Flask Demo Screenshot](demo_assets/flask_demo_screenshot.png)

Run the demo:

```bash
python app/app.py
```

If port 5000 is occupied:

```bash
PORT=5001 python app/app.py
```

Then open:

```text
http://127.0.0.1:5001
```

The UI includes a customer-message input, example buttons, sentiment/intent/urgency cards, confidence scores when available, similar historical cases, a generated support reply, recommended next step, and safety notes. The app defaults to the TF-IDF + Logistic Regression baseline models. If FAISS retrieval is unavailable in the local environment, the app remains usable and displays a clear retrieval warning.

## How To Run The Full Pipeline

```bash
python -m src.data_loader --balanced-by-rating --per-rating 10000
python -m src.preprocess
python -m src.labeler
python -m src.split_data
python -m src.train_baseline --task all
python -m src.train_bert --task sentiment --max-train-samples 2000 --max-val-samples 500 --max-test-samples 500 --epochs 1 --batch-size 4 --learning-rates 2e-5 --max-length 128
python -m src.train_bert --task intent --max-train-samples 2000 --max-val-samples 500 --max-test-samples 500 --epochs 1 --batch-size 4 --learning-rates 2e-5 --max-length 128
python -m src.evaluate
python -m src.retriever --build-index --max-index-size 30000
python -m src.response_generator --message "The product broke after two days and I want a refund" --intent refund_return --sentiment negative --urgency high
python app/app.py
```

## Repository Structure

```text
app/
data/
models/
notebooks/
outputs/
src/
tests/
requirements.txt
README.md
```

## Key Engineering Practices

- Raw data preservation under `data/raw/`
- Modular reusable code in `src/`
- CLI-runnable pipeline stages
- Train/validation/test split discipline
- Validation-based model selection
- Test set evaluated once after model selection
- Baseline vs BERT comparison
- FAISS semantic retrieval
- Safe template-based response generation
- Flask deployment demo
- Pytest coverage for core behavior
- Pylint cleanup for maintainable code quality

## Limitations

- Weak intent labels are not human-labeled support tickets.
- BERT was trained on capped CPU samples.
- Template-based generation is safe but less flexible than guarded LLM generation.
- Retrieval quality is qualitative and should be evaluated more rigorously.
- Production deployment would require monitoring, human review, and real support-ticket data.

## Future Work

- Human-labeled support tickets
- Multilingual support
- Guarded LLM generation
- Docker deployment
- MLflow experiment tracking
- Model monitoring and data drift detection
- CI/CD
- Cloud deployment

## Final Project Positioning

This project demonstrates an end-to-end MLE workflow for customer-support automation, from large-scale data ingestion and weak supervision to model comparison, semantic retrieval, safe response generation, and interactive deployment.
