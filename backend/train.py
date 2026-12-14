"""Fine-tune DistilBERT with LoRA for 6-class emotion classification.

NOTE: this script was rebuilt from the saved training run (batch size 32,
3 epochs, 450 steps per epoch, default learning rate, 6 labels in the order
below). The original script was overwritten by an earlier IMDB experiment, so
the dataset name and max_length are best reconstructions, not recorded values.
"""
import json

import numpy as np
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "trained_model"
LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]  # dair-ai/emotion label ids 0-5

print("Loading dataset...")
dataset = load_dataset("dair-ai/emotion", split="train")  # 16,000 examples
dataset = dataset.train_test_split(test_size=0.1, seed=42)  # 14,400 train / 1,600 eval

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=128, padding="max_length")


tokenized = dataset.map(tokenize, batched=True)
tokenized = tokenized.rename_column("label", "labels")
tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(LABELS))

lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["q_lin", "v_lin"],
)
model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    return {"accuracy": accuracy_score(labels, np.argmax(logits, axis=-1))}


args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_steps=50,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    compute_metrics=compute_metrics,
)
trainer.train()
print(trainer.evaluate())

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
with open(f"{OUTPUT_DIR}/label_mapping.json", "w") as f:
    json.dump(LABELS, f)
print(f"Model saved to {OUTPUT_DIR}")
