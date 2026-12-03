# Deep Learning Assessment

End-to-end implementation covering Neural Network fundamentals, PyTorch MLP training pipelines, Classical NLP baselines with GloVe embeddings, and DistilBERT fine-tuning with FastAPI serving.

## Project Structure
- `fundamentals.py` — NumPy forward/backward pass, activation & loss functions, and XOR MLP from scratch.
- `pytorchpipeline.py` — PyTorch `Dataset`/`DataLoader` pipeline on the Breast Cancer dataset with BatchNorm, Dropout, early stopping, and `state_dict` verification.
- `baseline.py` — Text preprocessing, TF-IDF + Logistic Regression baseline, GloVe 50d word analogies (`king - man + woman -> queen`), and averaged sentence embeddings.
- `transformers4.py` — DistilBERT tokenization, zero-shot sentiment/NER pipelines, fine-tuning on `dair-ai/emotion`, and model benchmarking.
- `api.py` — FastAPI `/predict` endpoint serving the fine-tuned DistilBERT emotion classifier.
- `api_response.png` — Swagger UI verification screenshot of `POST /predict`.

## Setup & Execution
```bash
pip install numpy torch scikit-learn datasets transformers huggingface_hub fastapi uvicorn
python fundamentals.py
python pytorchpipeline.py
python baseline.py
python transformers4.py
python -m uvicorn api:app --reload