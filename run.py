"""A small reproducible CPU LoRA experiment on Financial PhraseBank."""
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
import json
import random
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

MODEL = "google/bert_uncased_L-2_H-128_A-2"
URL = "https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip"
LABELS = ["negative", "neutral", "positive"]


def parse(text):
    rows = {}
    for line in text.splitlines():
        sentence, label = line.rsplit("@", 1)
        key = " ".join(sentence.lower().split())
        rows.setdefault(key, set()).add(LABELS.index(label.strip()))
    return sorted((k, next(iter(v))) for k, v in rows.items() if len(v) == 1)


def data():
    with ZipFile(BytesIO(urlopen(URL, timeout=90).read())) as z:
        f = next(n for n in z.namelist() if n.split("/")[-1] == "Sentences_AllAgree.txt")
        return parse(z.read(f).decode("latin1"))


def score(y, pred):
    return round(float(f1_score(y, pred, average="macro")), 4)


def main():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from peft import LoraConfig, get_peft_model, TaskType
    torch.manual_seed(17)
    torch.set_num_threads(2)
    random.seed(17)
    x, y = zip(*data())
    train, test = train_test_split(np.arange(len(y)), test_size=.25, random_state=17, stratify=y)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    baseline = LogisticRegression(class_weight="balanced", max_iter=400)
    baseline.fit(vectorizer.fit_transform([x[i] for i in train]), np.array(y)[train])
    target = np.array(y)[test]
    base = score(target, baseline.predict(vectorizer.transform([x[i] for i in test])))
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    encoded = tokenizer(list(x), padding=True, truncation=True, max_length=96, return_tensors="pt")
    backbone = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3)
    cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=.05,
                     target_modules=["query", "value"])
    model = get_peft_model(backbone, cfg)
    trainable, total = model.get_nb_trainable_parameters()
    if trainable >= total:
        raise RuntimeError("Backbone was not frozen")
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.0015)
    labels = torch.tensor(y)
    weights = 1/torch.bincount(labels[train]).float()
    for epoch in range(5):
        model.train()
        for ids in torch.tensor(train)[torch.randperm(len(train))].split(32):
            opt.zero_grad()
            logits = model(**{k: v[ids] for k, v in encoded.items()}).logits
            loss = torch.nn.functional.cross_entropy(logits, labels[ids], weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
    model.eval()
    model.save_pretrained("/tmp/adapter")
    def evaluate(net):
        with torch.inference_mode():
            pred = torch.cat([net(**{k: v[ids] for k, v in encoded.items()}).logits.argmax(1)
                              for ids in torch.tensor(test).split(32)])
        return score(target, pred.numpy())
    merged = model.merge_and_unload()
    tuned = evaluate(merged)
    quant = torch.ao.quantization.quantize_dynamic(merged, {torch.nn.Linear}, dtype=torch.qint8)
    return dict(train=len(train), holdout=len(test), trainable=trainable, total=total,
                tfidf_f1=base, lora_f1=tuned, int8_f1=evaluate(quant))


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False, default=str))
