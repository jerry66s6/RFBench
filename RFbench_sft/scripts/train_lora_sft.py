#!/usr/bin/env python3
"""Train a Qwen-VL LoRA/QLoRA adapter on the converted RFbench SFT JSONL.

This script expects chat-style rows:
system/user prompt tokens are context, and assistant tokens are the supervised
target. The loss is cross entropy on assistant tokens only.
"""

from __future__ import annotations

import argparse
import gzip
import inspect
import json
import math
import os
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sft-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="RFbench_sft workspace root.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Config JSON. Defaults to configs/exp1_sft_config.json under sft-root.",
    )
    parser.add_argument("--model-name-or-path", default=None)
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--eval-file", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--num-train-epochs", type=float, default=None)
    parser.add_argument("--per-device-train-batch-size", type=int, default=None)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument("--logging-steps", type=int, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help=(
            "Checkpoint path or 'latest'. If 'latest', Trainer resumes from the "
            "latest checkpoint in output_dir."
        ),
    )
    parser.add_argument("--skip-bad-samples", action="store_true", default=None)
    parser.add_argument("--no-skip-bad-samples", dest="skip_bad_samples", action="store_false")
    parser.add_argument("--skip-overlength-samples", action="store_true", default=None)
    parser.add_argument(
        "--no-skip-overlength-samples",
        dest="skip_overlength_samples",
        action="store_false",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate options and print estimated steps without loading the model.",
    )
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> dict[str, Any]:
    config_path = args.config or args.sft_root / "configs" / "exp1_sft_config.json"
    with config_path.open() as handle:
        config = json.load(handle)
    config["_config_path"] = str(config_path)
    return config


def cfg_get(config: dict[str, Any], args: argparse.Namespace, key: str, default: Any = None) -> Any:
    cli_key = key.replace("-", "_")
    cli_value = getattr(args, cli_key, None)
    if cli_value is not None:
        return cli_value
    if key in config:
        return config[key]
    if key in config.get("training", {}):
        return config["training"][key]
    if key in config.get("lora", {}):
        return config["lora"][key]
    return default


def resolve_under_root(sft_root: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return sft_root / path


def append_bad_row(path: Path, row: dict[str, Any], reason: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "id": row.get("id"),
        "task": row.get("task"),
        "design_id": row.get("design_id"),
        "reason": reason,
    }
    with path.open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def validate_row(row: dict[str, Any], sft_root: Path) -> None:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        raise ValueError("messages must be a 3-item system/user/assistant list")
    if [message.get("role") for message in messages] != ["system", "user", "assistant"]:
        raise ValueError("messages must have system, user, assistant roles")
    assistant = messages[-1].get("content", "")
    if not isinstance(assistant, str) or not assistant.strip():
        raise ValueError("assistant target is empty")
    image = row.get("image")
    if image:
        path = Path(image)
        if not path.is_absolute():
            path = sft_root / path
        if not path.exists():
            raise FileNotFoundError(f"image does not exist: {image}")


def load_rows(
    path: Path,
    sft_root: Path,
    bad_rows_path: Path,
    skip_bad_samples: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
                row["_line_number"] = line_number
                validate_row(row, sft_root)
                rows.append(row)
            except Exception as exc:
                if skip_bad_samples:
                    append_bad_row(bad_rows_path, {"id": f"{path}:{line_number}"}, str(exc))
                    continue
                raise
    return rows


def estimate_steps(
    train_count: int,
    *,
    epochs: float,
    per_device_batch: int,
    grad_accum: int,
) -> dict[str, int | float]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    micro_batch = per_device_batch * world_size
    effective_batch = micro_batch * grad_accum
    update_steps_per_epoch = math.ceil(train_count / effective_batch)
    total_update_steps = math.ceil(update_steps_per_epoch * epochs)
    return {
        "world_size": world_size,
        "micro_batch": micro_batch,
        "effective_batch": effective_batch,
        "update_steps_per_epoch": update_steps_per_epoch,
        "total_update_steps": total_update_steps,
    }


def make_training_arguments(training_arguments_cls: Any, **kwargs: Any) -> Any:
    """Build TrainingArguments across Transformers API name changes."""
    parameters = inspect.signature(training_arguments_cls.__init__).parameters
    if "evaluation_strategy" not in parameters and "eval_strategy" in parameters:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
    unsupported = sorted(key for key in kwargs if key not in parameters)
    for key in unsupported:
        kwargs.pop(key)
    if unsupported:
        print(f"Dropped unsupported TrainingArguments fields: {unsupported}")
    return training_arguments_cls(**kwargs)


def dry_run(config: dict[str, Any], args: argparse.Namespace) -> None:
    sft_root = args.sft_root.resolve()
    train_file = resolve_under_root(sft_root, cfg_get(config, args, "train_file"))
    eval_file = resolve_under_root(sft_root, cfg_get(config, args, "test_file"))
    bad_rows_path = sft_root / "data_converted" / "train_bad_rows.jsonl"
    skip_bad = bool(cfg_get(config, args, "skip_bad_samples", True))
    train_rows = load_rows(train_file, sft_root, bad_rows_path, skip_bad)
    eval_rows = load_rows(eval_file, sft_root, bad_rows_path, skip_bad)
    epochs = float(cfg_get(config, args, "num_train_epochs", 1))
    per_device_batch = int(cfg_get(config, args, "per_device_train_batch_size", 1))
    grad_accum = int(cfg_get(config, args, "gradient_accumulation_steps", 1))
    steps = estimate_steps(
        len(train_rows),
        epochs=epochs,
        per_device_batch=per_device_batch,
        grad_accum=grad_accum,
    )
    save_steps = int(cfg_get(config, args, "save_steps", 500))

    print("RFbench LoRA SFT dry run")
    print(f"config: {config['_config_path']}")
    print(f"train rows: {len(train_rows)}")
    print(f"eval rows: {len(eval_rows)}")
    print(f"epochs: {epochs}")
    print(f"per-device train batch size: {per_device_batch}")
    print(f"gradient accumulation steps: {grad_accum}")
    print(f"effective batch size: {steps['effective_batch']}")
    print(f"optimizer update steps per epoch: {steps['update_steps_per_epoch']}")
    print(f"total optimizer update steps: {steps['total_update_steps']}")
    print(f"checkpoint save_steps: {save_steps}")
    if save_steps:
        checkpoints = int(steps["total_update_steps"]) // save_steps
        print(f"estimated scheduled checkpoints: {checkpoints}")


def train(config: dict[str, Any], args: argparse.Namespace) -> None:
    try:
        import torch
        from PIL import Image
        from torch.utils.data import Dataset
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
        try:
            from transformers import AutoModelForImageTextToText
        except ImportError:
            from transformers import AutoModelForCausalLM as AutoModelForImageTextToText
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    except ImportError as exc:
        raise SystemExit(
            "Missing training dependencies. Install transformers, peft, torch, pillow, "
            "and bitsandbytes for QLoRA."
        ) from exc

    sft_root = args.sft_root.resolve()
    model_name = cfg_get(config, args, "model_name_or_path")
    train_file = resolve_under_root(sft_root, cfg_get(config, args, "train_file"))
    eval_file = resolve_under_root(sft_root, cfg_get(config, args, "test_file"))
    output_dir = resolve_under_root(sft_root, cfg_get(config, args, "output_dir"))
    bad_rows_path = sft_root / "data_converted" / "train_bad_rows.jsonl"
    skip_bad = bool(cfg_get(config, args, "skip_bad_samples", True))
    skip_overlength = bool(cfg_get(config, args, "skip_overlength_samples", True))
    max_seq_length = int(cfg_get(config, args, "max_seq_length", 32768))

    class JsonlDataset(Dataset):
        def __init__(self, path: Path) -> None:
            self.rows = load_rows(path, sft_root, bad_rows_path, skip_bad)

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            return self.rows[index]

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    if getattr(processor, "tokenizer", None) is not None:
        tokenizer = processor.tokenizer
        if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

    use_qlora = bool(cfg_get(config, args, "use_qlora", True))
    quantization_config = None
    if use_qlora:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=bool(cfg_get(config, args, "load_in_4bit", True)),
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        trust_remote_code=True,
        device_map="auto",
        quantization_config=quantization_config,
    )
    if bool(cfg_get(config, args, "gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
    if use_qlora:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=int(cfg_get(config, args, "lora_r", 16)),
        lora_alpha=int(cfg_get(config, args, "lora_alpha", 32)),
        lora_dropout=float(cfg_get(config, args, "lora_dropout", 0.05)),
        target_modules=list(cfg_get(config, args, "target_modules", [])),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    def normalize_messages(row: dict[str, Any]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for message in row["messages"]:
            content = message["content"]
            if isinstance(content, list):
                parts = []
                for part in content:
                    if part.get("type") == "image":
                        image_path = Path(part["image"])
                        if not image_path.is_absolute():
                            image_path = sft_root / image_path
                        parts.append({"type": "image", "image": str(image_path)})
                    else:
                        parts.append({"type": "text", "text": part.get("text", "")})
                normalized.append({"role": message["role"], "content": parts})
            else:
                normalized.append({"role": message["role"], "content": content})
        return normalized

    def load_images(row: dict[str, Any]) -> list[Any]:
        images = []
        for message in row["messages"]:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if part.get("type") != "image":
                    continue
                image_path = Path(part["image"])
                if not image_path.is_absolute():
                    image_path = sft_root / image_path
                images.append(Image.open(image_path).convert("RGB"))
        return images

    def preflight_rows(rows: list[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
        good_rows: list[dict[str, Any]] = []
        skipped = 0
        for row in rows:
            try:
                messages = normalize_messages(row)
                full_text = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                approx_tokens = len(processor.tokenizer(full_text).input_ids)
                if max_seq_length and approx_tokens > max_seq_length:
                    raise ValueError(
                        f"sample length {approx_tokens} exceeds max_seq_length {max_seq_length}"
                    )
                good_rows.append(row)
            except Exception as exc:
                if skip_bad or skip_overlength:
                    skipped += 1
                    append_bad_row(bad_rows_path, row, f"{split_name}: {exc}")
                    continue
                raise
        if skipped:
            print(f"Skipped {skipped} {split_name} rows. See {bad_rows_path}")
        return good_rows

    class QwenVlCollator:
        def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
            valid: list[tuple[dict[str, Any], str, str, list[Any], int]] = []
            for row in features:
                try:
                    messages = normalize_messages(row)
                    prompt_messages = messages[:2]
                    images = load_images(row)
                    full_text = processor.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                    prompt_text = processor.apply_chat_template(
                        prompt_messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    prompt_inputs = processor(
                        text=[prompt_text],
                        images=images or None,
                        return_tensors="pt",
                        padding=False,
                    )
                    prompt_len = int(prompt_inputs["attention_mask"].sum().item())
                    approx_tokens = len(processor.tokenizer(full_text).input_ids)
                    if max_seq_length and approx_tokens > max_seq_length:
                        raise ValueError(
                            f"sample length {approx_tokens} exceeds max_seq_length {max_seq_length}"
                        )
                    valid.append((row, full_text, prompt_text, images, prompt_len))
                except Exception as exc:
                    if skip_bad or skip_overlength:
                        append_bad_row(bad_rows_path, row, str(exc))
                        continue
                    raise

            if not valid:
                raise ValueError("all samples in this batch failed collation")

            texts = [item[1] for item in valid]
            flat_images: list[Any] = []
            for item in valid:
                flat_images.extend(item[3])
            batch = processor(
                text=texts,
                images=flat_images or None,
                return_tensors="pt",
                padding=True,
            )
            labels = batch["input_ids"].clone()
            for index, item in enumerate(valid):
                labels[index, : item[4]] = -100
            labels[batch["attention_mask"] == 0] = -100
            batch["labels"] = labels
            return batch

    train_dataset = JsonlDataset(train_file)
    eval_dataset = JsonlDataset(eval_file)
    train_dataset.rows = preflight_rows(train_dataset.rows, "train")
    eval_dataset.rows = preflight_rows(eval_dataset.rows, "eval")
    training_args = make_training_arguments(
        TrainingArguments,
        output_dir=str(output_dir),
        num_train_epochs=float(cfg_get(config, args, "num_train_epochs", 1)),
        per_device_train_batch_size=int(cfg_get(config, args, "per_device_train_batch_size", 1)),
        per_device_eval_batch_size=int(cfg_get(config, args, "per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=int(cfg_get(config, args, "gradient_accumulation_steps", 16)),
        learning_rate=float(cfg_get(config, args, "learning_rate", 0.0002)),
        weight_decay=float(cfg_get(config, args, "weight_decay", 0.0)),
        warmup_ratio=float(cfg_get(config, args, "warmup_ratio", 0.03)),
        lr_scheduler_type=str(cfg_get(config, args, "lr_scheduler_type", "cosine")),
        logging_steps=int(cfg_get(config, args, "logging_steps", 10)),
        save_steps=int(cfg_get(config, args, "save_steps", 500)),
        eval_steps=int(cfg_get(config, args, "eval_steps", 500)),
        save_total_limit=int(cfg_get(config, args, "save_total_limit", 3)),
        save_strategy="steps",
        evaluation_strategy="steps",
        bf16=bool(cfg_get(config, args, "bf16", True)),
        fp16=bool(cfg_get(config, args, "fp16", False)),
        gradient_checkpointing=bool(cfg_get(config, args, "gradient_checkpointing", True)),
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=QwenVlCollator(),
    )
    resume_from_checkpoint = cfg_get(config, args, "resume_from_checkpoint", None)
    if resume_from_checkpoint == "latest":
        resume_from_checkpoint = True
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    final_dir = output_dir / "final_adapter"
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)


def main() -> None:
    args = parse_args()
    config = load_config(args)
    if args.dry_run:
        dry_run(config, args)
    else:
        train(config, args)


if __name__ == "__main__":
    main()
