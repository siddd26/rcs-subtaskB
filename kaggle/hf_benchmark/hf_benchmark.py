"""Fine-tune and compare four Hugging Face encoders on Kaggle GPU.

Protocol (matches the local baselines):
- train on the `train` split only;
- pick the best epoch by validation macro-F1;
- evaluate that checkpoint once on the held-out `test` split.

Outputs (written to /kaggle/working/outputs):
- summary.csv                 one row per model, validation + test metrics
- per_language.csv            per-model, per-split, per-language metrics
- history_<model>.csv         per-epoch training loss and validation metrics
- predictions_<model>.csv     test predictions with HATE probability
- run_info.json               environment, hyperparameters, timings
Model weights are not saved, to keep the output small.
"""

import gc
import glob
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

SEED = 42
MAX_LENGTH = 256
TEXT_COLUMN = "model_text"
OUTPUT_DIR = "/kaggle/working/outputs"

# name, learning rate, batch size, grad accumulation, epochs, use fp16
MODELS = [
    # Planned project model; strong multilingual baseline covering all 4 languages.
    ("FacebookAI/xlm-roberta-base", 2e-5, 16, 1, 4, True),
    # XLM-R further pre-trained on ~198M multilingual tweets: closest domain to YouTube comments.
    ("cardiffnlp/twitter-xlm-roberta-base", 2e-5, 16, 1, 4, True),
    # Multilingual DeBERTa-v3: usually beats XLM-R-base at the same size. fp32 (fp16 can overflow).
    ("microsoft/mdeberta-v3-base", 3e-5, 16, 1, 4, False),
    # Larger XLM-R: the strongest expected encoder that still fits a 16 GB Kaggle GPU.
    ("FacebookAI/xlm-roberta-large", 1e-5, 8, 2, 4, True),
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_data():
    matches = glob.glob("/kaggle/input/**/multilingual_colab.csv", recursive=True)
    if not matches:
        raise FileNotFoundError("multilingual_colab.csv not found under /kaggle/input")
    return matches[0]


class TextDataset(Dataset):
    def __init__(self, frame, tokenizer):
        self.encodings = tokenizer(
            frame[TEXT_COLUMN].tolist(), truncation=True, max_length=MAX_LENGTH
        )
        self.labels = frame["label"].astype(int).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {key: values[index] for key, values in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def make_collate(tokenizer):
    def collate(batch):
        labels = torch.tensor([item.pop("labels") for item in batch])
        padded = tokenizer.pad(batch, return_tensors="pt")
        padded["labels"] = labels
        return padded

    return collate


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "hate_precision": precision_score(y_true, y_pred, zero_division=0),
        "hate_recall": recall_score(y_true, y_pred, zero_division=0),
        "hate_f1": f1_score(y_true, y_pred, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


@torch.no_grad()
def predict(model, loader, device, use_fp16):
    model.eval()
    probabilities = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        batch.pop("labels")
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
            logits = model(**batch).logits
        probabilities.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probabilities)


def load_tokenizer(name):
    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception as error:  # some sentencepiece models fail the fast conversion
        print(f"Fast tokenizer failed for {name} ({error}); using slow tokenizer")
        return AutoTokenizer.from_pretrained(name, use_fast=False)


def run_model(spec, frames, device):
    name, lr, batch_size, accumulation, epochs, use_fp16 = spec
    short = name.split("/")[-1]
    print(f"\n===== {name} =====", flush=True)
    set_seed(SEED)
    started = time.time()

    tokenizer = load_tokenizer(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name,
        num_labels=2,
        id2label={0: "NOT_HATE", 1: "HATE"},
        label2id={"NOT_HATE": 0, "HATE": 1},
        ignore_mismatched_sizes=True,  # cardiffnlp checkpoints may carry a head
    )
    # Recent transformers load weights in the checkpoint's stored dtype; keep the
    # trainable master weights in fp32 (fp16 weights + AdamW diverge to NaN).
    model = model.float().to(device)
    print(f"param dtype: {next(model.parameters()).dtype}", flush=True)

    collate = make_collate(tokenizer)
    generator = torch.Generator().manual_seed(SEED)
    loaders = {
        "train": DataLoader(
            TextDataset(frames["train"], tokenizer),
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate,
            generator=generator,
        ),
        "validation": DataLoader(
            TextDataset(frames["validation"], tokenizer), batch_size=64, collate_fn=collate
        ),
        "test": DataLoader(
            TextDataset(frames["test"], tokenizer), batch_size=64, collate_fn=collate
        ),
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = (len(loaders["train"]) // accumulation) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.1 * total_steps), total_steps
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    history = []
    best_f1 = -1.0
    best_state = None
    best_epoch = None
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(loaders["train"], start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                loss = model(**batch).loss / accumulation
            if epoch == 1 and step <= 20 and not torch.isfinite(loss):
                raise RuntimeError(
                    f"{name}: non-finite loss at step {step} "
                    f"(param dtype {next(model.parameters()).dtype}, fp16 autocast={use_fp16})"
                )
            scaler.scale(loss).backward()
            running_loss += loss.item() * accumulation
            if step % accumulation == 0 or step == len(loaders["train"]):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        val_prob = predict(model, loaders["validation"], device, use_fp16)
        val_metrics = metrics(frames["validation"]["label"], (val_prob >= 0.5).astype(int))
        row = {
            "epoch": epoch,
            "train_loss": running_loss / len(loaders["train"]),
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)
        if not np.isfinite(row["train_loss"]):
            pd.DataFrame(history).to_csv(f"{OUTPUT_DIR}/history_{short}.csv", index=False)
            raise RuntimeError(f"{name}: training loss is not finite at epoch {epoch}")
        print(
            f"epoch {epoch}: loss={row['train_loss']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} acc={val_metrics['accuracy']:.4f}",
            flush=True,
        )
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    pd.DataFrame(history).to_csv(f"{OUTPUT_DIR}/history_{short}.csv", index=False)
    model.load_state_dict(best_state)

    per_language_rows = []
    split_metrics = {}
    for split in ("validation", "test"):
        frame = frames[split]
        prob = predict(model, loaders[split], device, use_fp16)
        pred = (prob >= 0.5).astype(int)
        split_metrics[split] = metrics(frame["label"], pred)
        for language in ["en", "it", "nl", "fa"]:
            mask = (frame["language"] == language).to_numpy()
            if mask.any():
                per_language_rows.append(
                    {
                        "model": name,
                        "split": split,
                        "language": language,
                        **metrics(frame["label"].to_numpy()[mask], pred[mask]),
                    }
                )
        if split == "test":
            out = frame[["language", "source_dataset", TEXT_COLUMN, "label"]].copy()
            out["prediction"] = pred
            out["hate_probability"] = prob
            out.to_csv(f"{OUTPUT_DIR}/predictions_{short}.csv", index=False)

    elapsed = time.time() - started
    summary = {
        "model": name,
        "best_epoch": best_epoch,
        "learning_rate": lr,
        "effective_batch_size": batch_size * accumulation,
        "fp16": use_fp16,
        "minutes": round(elapsed / 60, 1),
        **{f"val_{key}": value for key, value in split_metrics["validation"].items()},
        **{f"test_{key}": value for key, value in split_metrics["test"].items()},
    }
    print(
        f"{name}: best epoch {best_epoch}, val macro-F1 {summary['val_macro_f1']:.4f}, "
        f"test macro-F1 {summary['test_macro_f1']:.4f} ({summary['minutes']} min)",
        flush=True,
    )

    del model, optimizer, scheduler, best_state
    gc.collect()
    torch.cuda.empty_cache()
    return summary, per_language_rows


def main():
    global OUTPUT_DIR, MODELS
    # One notebook per model: the notebook sets SELECTED_MODEL before running this script.
    selected = globals().get("SELECTED_MODEL") or os.environ.get("SELECTED_MODEL")
    if selected:
        MODELS = [spec for spec in MODELS if spec[0] == selected]
        if not MODELS:
            raise ValueError(f"Unknown SELECTED_MODEL: {selected}")
        OUTPUT_DIR = f"{OUTPUT_DIR}/{selected.split('/')[-1]}"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GPU is required; enable a GPU accelerator for this kernel")
    print("GPU:", torch.cuda.get_device_name(0))

    data = pd.read_csv(find_data(), keep_default_na=False)
    data["label"] = data["label"].astype(int)
    frames = {
        split: data[data["split"] == split].reset_index(drop=True)
        for split in ("train", "validation", "test")
    }
    print({split: len(frame) for split, frame in frames.items()})

    summaries, per_language = [], []
    failures = {}
    for spec in MODELS:
        try:
            summary, rows = run_model(spec, frames, device)
            summaries.append(summary)
            per_language.extend(rows)
        except Exception as error:  # keep going so one failure doesn't lose the others
            print(f"FAILED {spec[0]}: {error!r}", flush=True)
            failures[spec[0]] = repr(error)
            gc.collect()
            torch.cuda.empty_cache()
        # Write after every model so partial results survive a timeout.
        pd.DataFrame(summaries).to_csv(f"{OUTPUT_DIR}/summary.csv", index=False)
        pd.DataFrame(per_language).to_csv(f"{OUTPUT_DIR}/per_language.csv", index=False)

    import transformers

    with open(f"{OUTPUT_DIR}/run_info.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "seed": SEED,
                "max_length": MAX_LENGTH,
                "text_column": TEXT_COLUMN,
                "selection": "best epoch by validation macro-F1; test evaluated once",
                "models": [
                    {
                        "name": n,
                        "lr": lr,
                        "batch_size": bs,
                        "grad_accumulation": acc,
                        "epochs": ep,
                        "fp16": fp16,
                    }
                    for n, lr, bs, acc, ep, fp16 in MODELS
                ],
                "failures": failures,
            },
            handle,
            indent=2,
        )

    print("\n===== Summary (ranked by validation macro-F1) =====")
    if summaries:
        table = pd.DataFrame(summaries).sort_values("val_macro_f1", ascending=False)
        print(
            table[
                ["model", "best_epoch", "val_macro_f1", "test_macro_f1", "test_accuracy",
                 "test_hate_precision", "test_hate_recall", "minutes"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
