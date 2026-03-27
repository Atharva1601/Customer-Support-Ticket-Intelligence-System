import os
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from datasets import Dataset
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)


DATA_PATH = "data/processed/intent_dataset.csv"
MODEL_SAVE_PATH = "app/models/artifacts/intent_classifier"

MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)


df = pd.read_csv(DATA_PATH)

print("Dataset size:", len(df))


label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["intent"])

num_labels = len(label_encoder.classes_)
print("Number of classes:", num_labels)

os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
pd.DataFrame({"label": range(num_labels), "intent": label_encoder.classes_}).to_csv(
    os.path.join(MODEL_SAVE_PATH, "label_mapping.csv"), index=False
)


train_df, val_df = train_test_split(
    df, test_size=0.1, stratify=df["label"], random_state=42
)

print("Train size:", len(train_df))
print("Val size:", len(val_df))

tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")


def tokenize(batch):
    return tokenizer(
        batch["text"], padding="max_length", truncation=True, max_length=MAX_LEN
    )


train_dataset = Dataset.from_pandas(train_df[["text", "label"]])
val_dataset = Dataset.from_pandas(val_df[["text", "label"]])

train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset = val_dataset.map(tokenize, batched=True)

train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])
val_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=num_labels
).to(DEVICE)


training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_dir="./logs",
    learning_rate=2e-5,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    report_to="none",
)


import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
    }


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)


print("\n🚀 Starting training...")
trainer.train()


print("\n📊 Evaluating...")
results = trainer.evaluate()
print(results)


print("\n💾 Saving model...")
trainer.save_model(MODEL_SAVE_PATH)
tokenizer.save_pretrained(MODEL_SAVE_PATH)

print(f"\n✅ Model saved to: {MODEL_SAVE_PATH}")
