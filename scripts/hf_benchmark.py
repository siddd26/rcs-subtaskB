"""Fine-tune Hugging Face encoders on Kaggle GPU for Subtask B (multiclass hate speech).

Labels: 0 NOT_HATE, 1 IMPLICIT_HATE, 2 EXPLICIT_HATE.

Protocol (matches the local baselines):
- train on the `train` split only;
- pick the best epoch by validation macro-F1;
- evaluate that checkpoint once on the held-out `test` split.

Input: `multilingual_colab.csv` (path in DATA_PATH, else searched under /kaggle).
USE_CONTEXT=1 adds the video title and description (`context_text`) as a second
segment after the comment.

Outputs (written to /kaggle/working/outputs):
- summary.csv                 one row per model, validation + test metrics
- per_language.csv            per-model, per-split, per-language metrics
- history_<model>.csv         per-epoch training loss and validation metrics
- predictions_<model>.csv     validation and test predictions with class probabilities
- run_info.json               environment, hyperparameters, timings

The selected checkpoint is saved separately, with its tokenizer, to
/kaggle/working/models/<model>[_context]/ (Hugging Face format, safetensors) plus
inference_config.json describing the labels and input. SAVE_MODEL=0 skips this.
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
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

SEED = 42
MAX_LENGTH = 256
CONTEXT_MAX_LENGTH = 384
TEXT_COLUMN = "model_text"
CONTEXT_COLUMN = "context_text"
OUTPUT_DIR = "/kaggle/working/outputs"
MODEL_DIR = "/kaggle/working/models"
LABEL_NAMES = ["NOT_HATE", "IMPLICIT_HATE", "EXPLICIT_HATE"]
LABELS = list(range(len(LABEL_NAMES)))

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
    explicit = os.environ.get("DATA_PATH")
    if explicit:
        return explicit
    for pattern in (
        "/kaggle/working/**/multilingual_colab.csv",
        "/kaggle/input/**/multilingual_colab.csv",
    ):
        matches = glob.glob(pattern, recursive=True)
        if matches:
            return matches[0]
    raise FileNotFoundError("multilingual_colab.csv not found under /kaggle")


def use_context():
    value = globals().get("USE_CONTEXT", os.environ.get("USE_CONTEXT", "0"))
    return str(value).strip().lower() in {"1", "true", "yes"}


class TextDataset(Dataset):
    def __init__(self, frame, tokenizer):
        if use_context():
            # Comment first, video title/description second; the longer segment is
            # truncated first, so short comments are kept whole.
            self.encodings = tokenizer(
                frame[TEXT_COLUMN].tolist(),
                frame[CONTEXT_COLUMN].tolist(),
                truncation="longest_first",
                max_length=CONTEXT_MAX_LENGTH,
            )
        else:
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
    """Macro scores average all classes (missing classes count as 0, as in sklearn)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    confusion = confusion_matrix(y_true, y_pred, labels=LABELS)
    result = {
        "n": int(len(y_true)),
        "macro_f1": float(np.mean(f1)),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
    }
    for index, name in enumerate(LABEL_NAMES):
        key = name.lower()
        result[f"{key}_f1"] = float(f1[index])
        result[f"{key}_precision"] = float(precision[index])
        result[f"{key}_recall"] = float(recall[index])
        result[f"{key}_support"] = int(support[index])
    # Confusion matrix cells: cm_<true>_<predicted>
    for true_index in LABELS:
        for pred_index in LABELS:
            result[f"cm_{true_index}_{pred_index}"] = int(confusion[true_index, pred_index])
    return result


@torch.no_grad()
def predict(model, loader, device, use_fp16):
    model.eval()
    probabilities = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        batch.pop("labels")
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
            logits = model(**batch).logits
        probabilities.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(probabilities)


def load_tokenizer(name):
    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception as error:  # some sentencepiece models fail the fast conversion
        print(f"Fast tokenizer failed for {name} ({error}); using slow tokenizer")
        return AutoTokenizer.from_pretrained(name, use_fast=False)


def save_model_enabled():
    value = globals().get("SAVE_MODEL", os.environ.get("SAVE_MODEL", "1"))
    return str(value).strip().lower() not in {"0", "false", "no"}


def save_model(model, tokenizer, name, best_epoch, best_f1):
    """Write the selected checkpoint and its tokenizer to MODEL_DIR/<model>[_context]."""
    run_name = name.split("/")[-1] + ("_context" if use_context() else "")
    target = os.path.join(MODEL_DIR, run_name)
    os.makedirs(target, exist_ok=True)
    model.save_pretrained(target, safe_serialization=True)
    tokenizer.save_pretrained(target)
    with open(os.path.join(target, "inference_config.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "base_model": name,
                "labels": dict(enumerate(LABEL_NAMES)),
                "input_column": TEXT_COLUMN,
                "context_column": CONTEXT_COLUMN if use_context() else None,
                "max_length": CONTEXT_MAX_LENGTH if use_context() else MAX_LENGTH,
                "truncation": "longest_first" if use_context() else True,
                "preprocessing": "configs/preprocessing.yaml (model_text column)",
                "selected_epoch": best_epoch,
                "validation_macro_f1": best_f1,
            },
            handle,
            indent=2,
        )
    size = sum(
        os.path.getsize(os.path.join(root, f)) for root, _, files in os.walk(target) for f in files
    )
    print(f"saved model to {target} ({size / 1e9:.2f} GB)", flush=True)


def run_model(spec, frames, device):
    name, lr, batch_size, accumulation, epochs, use_fp16 = spec
    short = name.split("/")[-1]
    print(f"\n===== {name} =====", flush=True)
    set_seed(SEED)
    started = time.time()

    tokenizer = load_tokenizer(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name,
        num_labels=len(LABEL_NAMES),
        id2label=dict(enumerate(LABEL_NAMES)),
        label2id={name: index for index, name in enumerate(LABEL_NAMES)},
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
        val_metrics = metrics(frames["validation"]["label"], val_prob.argmax(axis=1))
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
    if save_model_enabled():
        save_model(model, tokenizer, name, best_epoch, best_f1)

    per_language_rows = []
    split_metrics = {}
    prediction_parts = []
    for split in ("validation", "test"):
        frame = frames[split]
        prob = predict(model, loaders[split], device, use_fp16)
        pred = prob.argmax(axis=1)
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
        out = frame[["language", "source_dataset", TEXT_COLUMN, "label"]].copy()
        out.insert(0, "split", split)
        out["prediction"] = pred
        for index, label_name in enumerate(LABEL_NAMES):
            out[f"prob_{label_name.lower()}"] = prob[:, index]
        prediction_parts.append(out)

    pd.concat(prediction_parts, ignore_index=True).to_csv(
        f"{OUTPUT_DIR}/predictions_{short}.csv", index=False
    )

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
        suffix = "_context" if use_context() else ""
        OUTPUT_DIR = f"{OUTPUT_DIR}/{selected.split('/')[-1]}{suffix}"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GPU is required; enable a GPU accelerator for this kernel")
    print("GPU:", torch.cuda.get_device_name(0))

    data_path = find_data()
    print("data:", data_path, "| use_context:", use_context(), flush=True)
    data = pd.read_csv(data_path, keep_default_na=False)
    data["label"] = data["label"].astype(int)
    found = sorted(data["label"].unique())
    if found != LABELS:
        raise ValueError(
            f"Expected Subtask B labels {LABELS} ({LABEL_NAMES}), found {found}. "
            "Upload the current multilingual_colab.csv export."
        )
    print(data.groupby("split")["label"].value_counts().unstack().to_string())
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
                "max_length": CONTEXT_MAX_LENGTH if use_context() else MAX_LENGTH,
                "text_column": TEXT_COLUMN,
                "context_column": CONTEXT_COLUMN if use_context() else None,
                "selection": "best epoch by validation macro-F1; test evaluated once",
                "labels": LABEL_NAMES,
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
                 "test_macro_precision", "test_macro_recall", "minutes"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
