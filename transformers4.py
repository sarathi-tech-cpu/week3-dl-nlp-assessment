import time
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    pipeline,
)
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

sample_sents = [
    "Customer support resolved my billing issue quickly.",
    "The app keeps crashing after the latest update."
]
encoded = tokenizer(sample_sents, padding=True)

print("--- DistilBERT Tokenizer Output ---")
for i, sent in enumerate(sample_sents):
    print(f"Sentence {i+1}: {sent}")
    print("  tokens        :", tokenizer.convert_ids_to_tokens(encoded["input_ids"][i]))
    print("  input_ids     :", encoded["input_ids"][i])
    print("  attention_mask:", encoded["attention_mask"][i])

sent_pipe = pipeline("sentiment-analysis")
ner_pipe = pipeline("ner", aggregation_strategy="simple")

test_3 = [
    "Ravi from apple Technologies paid Rs. 45000 in Chennai.",
    "Priya loves the new analytics dashboard at Zoho.",
    "Arjun reported a server outage in Bengaluru yesterday."
]

print("\n--- Sentiment Analysis Pipeline (3 sentences) ---")
for s, out in zip(test_3, sent_pipe(test_3)):
    print(f"{s} -> {out['label']} ({out['score']:.4f})")

print("\n--- NER Pipeline (3 sentences) ---")
for s in test_3:
    ents = [(e["word"], e["entity_group"]) for e in ner_pipe(s)]
    print(f"{s} -> {ents}")

raw_ds = load_dataset("dair-ai/emotion", split="train[:600]")
label_names = raw_ds.features["label"].names
num_labels = len(label_names)

indices = list(range(len(raw_ds)))
train_idx, test_idx = train_test_split(
    indices, test_size=0.2, random_state=42, stratify=raw_ds["label"]
)
train_raw = raw_ds.select(train_idx)
test_raw = raw_ds.select(test_idx)

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=64)

train_ds = train_raw.map(tokenize, batched=True)
test_ds = test_raw.map(tokenize, batched=True)

id2label = {i: name for i, name in enumerate(label_names)}
label2id = {name: i for i, name in enumerate(label_names)}

model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=num_labels, id2label=id2label, label2id=label2id
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }

training_args = TrainingArguments(
    output_dir="./distilbert_emotion_out",
    learning_rate=3e-5,
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    eval_strategy="epoch",
    save_strategy="no",
    logging_strategy="epoch",
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    compute_metrics=compute_metrics,
)

t0 = time.time()
trainer.train()
ft_train_time = time.time() - t0

t1 = time.time()
ft_out = trainer.predict(test_ds)
ft_inf_time = time.time() - t1

ft_preds = np.argmax(ft_out.predictions, axis=-1)
ft_acc = accuracy_score(test_raw["label"], ft_preds)
ft_f1 = f1_score(test_raw["label"], ft_preds, average="macro")

save_dir = "./saved_emotion_model"
trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)

t2 = time.time()
vec = TfidfVectorizer(max_features=3000, stop_words="english")
X_tr = vec.fit_transform(train_raw["text"])
clf = LogisticRegression(max_iter=1000).fit(X_tr, train_raw["label"])
tfidf_train_time = time.time() - t2

t3 = time.time()
X_te = vec.transform(test_raw["text"])
tfidf_preds = clf.predict(X_te)
tfidf_inf_time = time.time() - t3

tfidf_acc = accuracy_score(test_raw["label"], tfidf_preds)
tfidf_f1 = f1_score(test_raw["label"], tfidf_preds, average="macro")

print("\n--- Model Comparison Table (Same Split) ---")
print(f"{'Model':<24} | {'Accuracy':<8} | {'Macro F1':<8} | {'Train Time':<10} | {'Inference (120 rows)'}")
print("-" * 78)
print(f"{'TF-IDF + LogReg':<24} | {tfidf_acc:<8.2f} | {tfidf_f1:<8.2f} | {tfidf_train_time:<9.3f}s | {tfidf_inf_time:.4f}s")
print(f"{'DistilBERT (Fine-tuned)':<24} | {ft_acc:<8.2f} | {ft_f1:<8.2f} | {ft_train_time:<9.2f}s | {ft_inf_time:.3f}s")

# 4. BERT vs GPT:
# BERT uses an encoder-only architecture that reads tokens bidirectionally (both left and right context at once).
# GPT uses a decoder-only architecture that reads left-to-right and generates text one token at a time.
# For customer feedback/emotion classification, full-sentence context is needed to understand tone and intent.
# Therefore, an encoder model like BERT/DistilBERT is the better choice because it maps whole inputs to labels accurately.
# GPT would be chosen only if we needed to generate free-form replies to customers rather than classify tickets.