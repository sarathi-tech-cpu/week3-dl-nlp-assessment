import os
import re
import zipfile
import numpy as np
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

raw_ds = load_dataset("dair-ai/emotion", split="train[:600]")
texts = raw_ds["text"]
labels = raw_ds["label"]
label_names = raw_ds.features["label"].names

def clean_and_tokenise(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.split()

cleaned_texts = [" ".join(clean_and_tokenise(t)) for t in texts]

X_train, X_test, y_train, y_test = train_test_split(
    cleaned_texts, labels, test_size=0.2, random_state=42, stratify=labels
)

tfidf_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=3000, stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000)),
])

tfidf_pipe.fit(X_train, y_train)
tfidf_preds = tfidf_pipe.predict(X_test)

tfidf_acc = accuracy_score(y_test, tfidf_preds)
tfidf_f1 = f1_score(y_test, tfidf_preds, average="macro")

print(f"TF-IDF baseline: accuracy {tfidf_acc:.2f}, macro F1 {tfidf_f1:.2f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, tfidf_preds))

vec = tfidf_pipe.named_steps["tfidf"]
clf = tfidf_pipe.named_steps["clf"]
feature_names = np.array(vec.get_feature_names_out())

print("\n--- Top 10 Most Important Words per Class ---")
for idx, cls_name in enumerate(label_names):
    top_indices = np.argsort(clf.coef_[idx])[-10:][::-1]
    print(f"{cls_name:8s}: {', '.join(feature_names[top_indices])}")

def load_glove_50d():
    txt_path = "glove.6B.50d.txt"
    if not os.path.exists(txt_path):
        zip_path = hf_hub_download(
            repo_id="stanfordnlp/glove",
            filename="glove.6B.zip",
        )
        print("Extracting glove.6B.50d.txt...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extract(txt_path)

    words, vecs = [], []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            words.append(parts[0])
            vecs.append(np.asarray(parts[1:], dtype=np.float32))

    matrix = np.vstack(vecs)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normed_matrix = matrix / np.maximum(norms, 1e-12)
    word2idx = {w: i for i, w in enumerate(words)}
    return words, matrix, normed_matrix, word2idx

print("\nLoading GloVe (glove.6B.50d)...")
words, raw_vecs, norm_vecs, word2idx = load_glove_50d()

def most_similar(positive, negative=None, topn=5):
    negative = negative or []
    query = np.zeros(raw_vecs.shape[1], dtype=np.float32)
    exclude = set()

    for w in positive:
        query += norm_vecs[word2idx[w]]
        exclude.add(w)
    for w in negative:
        query -= norm_vecs[word2idx[w]]
        exclude.add(w)

    query /= np.linalg.norm(query)
    scores = norm_vecs @ query
    best_ids = np.argsort(scores)[::-1]

    results = []
    for idx in best_ids:
        w = words[idx]
        if w not in exclude:
            results.append((w, float(scores[idx])))
            if len(results) == topn:
                break
    return results

for word in ["happy", "computer"]:
    similar = [w for w, _ in most_similar([word], topn=5)]
    print(f"5 nearest words to '{word}': {similar}")

analogy_word, analogy_score = most_similar(
    positive=["king", "woman"], negative=["man"], topn=1
)[0]
print(f"king - man + woman -> {analogy_word} (similarity: {analogy_score:.3f})")

def get_sentence_vector(text, dim=50):
    tokens = text.split()
    vecs = [raw_vecs[word2idx[w]] for w in tokens if w in word2idx]
    return np.mean(vecs, axis=0) if vecs else np.zeros(dim, dtype=np.float32)

X_train_emb = np.vstack([get_sentence_vector(t) for t in X_train])
X_test_emb = np.vstack([get_sentence_vector(t) for t in X_test])

emb_clf = LogisticRegression(max_iter=1000)
emb_clf.fit(X_train_emb, y_train)
emb_preds = emb_clf.predict(X_test_emb)

emb_acc = accuracy_score(y_test, emb_preds)
emb_f1 = f1_score(y_test, emb_preds, average="macro")

print("\n--- TF-IDF vs Averaged GloVe Embeddings ---")
print(f"TF-IDF Features      -> Accuracy: {tfidf_acc:.2f} | Macro F1: {tfidf_f1:.2f}")
print(f"Averaged GloVe (50d) -> Accuracy: {emb_acc:.2f} | Macro F1: {emb_f1:.2f}")
