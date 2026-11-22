"""Training setup for the mT5 simplifier: arguments, callbacks and run records.

Seq2SeqTrainer does the training loop. This module decides its settings:
evaluate and save every epoch, keep every checkpoint, stop early when dev
loss stops falling, bf16 when the GPU supports it and full precision
otherwise (never fp16: mT5 gives NaN losses under fp16). Logs are plain
files beside the model, and so are the config, the token-length report and
the git commit, so a trained model can always be traced to its inputs.

Example:
    plan = full_run_plan(MODELS_DIR / "main", max_epochs=10)
    trainer = make_trainer(plan, model, tokenizer, train_examples, dev_examples)
    trainer.train()
"""

import json
import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import (
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
)

from hebsimp import config
from hebsimp.config import (
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    RANDOM_SEED,
    REHEARSAL,
    REHEARSAL_SEQ2SEQ_MODEL_NAME,
    REHEARSAL_SEQ2SEQ_MODEL_REVISION,
    REHEARSAL_TRAIN_PAIRS,
    REHEARSAL_TRAIN_STEPS,
    REPO_ROOT,
    SANITY_EPOCHS,
    SEQ2SEQ_MODEL_NAME,
    SEQ2SEQ_MODEL_REVISION,
    TIME_PROJECTION_STEPS,
    TRAIN_BATCH_SIZE,
)
from hebsimp.jsonl_io import append_jsonl

TRAIN_LOG_NAME = "train_log.jsonl"
RUN_INFO_NAME = "run_info.json"
OPTIMIZER_FILE_NAME = "optimizer.pt"
SECONDS_PER_HOUR = 3600


@dataclass(frozen=True)
class RunPlan:
    """The settings of one training run."""

    output_dir: Path
    epochs: int
    batch_size: int
    # Evaluate on dev and save a checkpoint each epoch (False for sanity runs).
    evaluate: bool


def model_name_and_revision() -> tuple[str, str]:
    """Return the base model to fine-tune: mT5-base, or mT5-small in rehearsal."""
    if REHEARSAL:
        return REHEARSAL_SEQ2SEQ_MODEL_NAME, REHEARSAL_SEQ2SEQ_MODEL_REVISION
    return SEQ2SEQ_MODEL_NAME, SEQ2SEQ_MODEL_REVISION


def load_base_model() -> tuple[Any, Any]:
    """Return the pinned base model and its tokenizer."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    name, revision = model_name_and_revision()
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(name, revision=revision)
    return model, tokenizer


def bf16_supported() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def full_run_plan(output_dir: Path, max_epochs: int) -> RunPlan:
    """Return the full run's plan; in rehearsal, 2 steps over 20 pairs."""
    if REHEARSAL:
        # One batch holds all 20 pairs, so each epoch is one step.
        return RunPlan(
            output_dir, REHEARSAL_TRAIN_STEPS, REHEARSAL_TRAIN_PAIRS, evaluate=True
        )
    return RunPlan(output_dir, max_epochs, TRAIN_BATCH_SIZE, evaluate=True)


def sanity_plan(output_dir: Path) -> RunPlan:
    """Return the sanity run's plan: many epochs over a few pairs, no dev set."""
    if REHEARSAL:
        return RunPlan(output_dir, REHEARSAL_TRAIN_STEPS, REHEARSAL_TRAIN_PAIRS, False)
    return RunPlan(output_dir, SANITY_EPOCHS, TRAIN_BATCH_SIZE, evaluate=False)


def training_arguments(plan: RunPlan) -> Seq2SeqTrainingArguments:
    """Return the Trainer arguments for a plan."""
    per_epoch = "epoch" if plan.evaluate else "no"
    return Seq2SeqTrainingArguments(
        output_dir=str(plan.output_dir),
        num_train_epochs=plan.epochs,
        per_device_train_batch_size=plan.batch_size,
        per_device_eval_batch_size=plan.batch_size,
        learning_rate=LEARNING_RATE,
        eval_strategy=per_epoch,
        save_strategy=per_epoch,
        # Keep every checkpoint: gpu_3_pick_checkpoint.py scores them all.
        save_total_limit=None,
        load_best_model_at_end=plan.evaluate,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=bf16_supported(),
        fp16=False,
        logging_steps=10,
        report_to="none",
        seed=RANDOM_SEED,
        data_seed=RANDOM_SEED,
    )


class PlainFileLog(TrainerCallback):
    """Append every log entry (losses, learning rate) to train_log.jsonl."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            append_jsonl(self.path, {"step": state.global_step, **logs})


class TimeProjection(TrainerCallback):
    """After TIME_PROJECTION_STEPS steps, print the projected total training time."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.start_step = 0

    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()
        self.start_step = state.global_step

    def on_step_end(self, args, state, control, **kwargs):
        done = state.global_step - self.start_step
        if done != TIME_PROJECTION_STEPS:
            return
        per_step = (time.monotonic() - self.started) / done
        hours = per_step * state.max_steps / SECONDS_PER_HOUR
        print(
            f"\nProjected training time: {hours:.1f} hours for "
            f"{state.max_steps:,} steps at most ({per_step:.2f} s per step); "
            "early stopping may end it sooner."
        )


class PruneOptimizerState(TrainerCallback):
    """Delete the optimizer state from every checkpoint but the newest.

    The optimizer state is about twice the model's size and only matters
    for --resume, which uses the newest checkpoint. Without this, keeping
    every checkpoint of mT5-base for 10 epochs takes about 70 GB.
    """

    def on_save(self, args, state, control, **kwargs):
        checkpoints = sorted(
            Path(args.output_dir).glob("checkpoint-*"),
            key=lambda path: int(path.name.split("-")[-1]),
        )
        for checkpoint in checkpoints[:-1]:
            (checkpoint / OPTIMIZER_FILE_NAME).unlink(missing_ok=True)


def make_trainer(
    plan: RunPlan,
    model: Any,
    tokenizer: Any,
    train_examples: list[dict],
    dev_examples: list[dict] | None,
) -> Seq2SeqTrainer:
    """Return a Trainer with the plan's settings, logs and callbacks."""
    from datasets import Dataset

    callbacks = [
        PlainFileLog(plan.output_dir / TRAIN_LOG_NAME),
        TimeProjection(),
        PruneOptimizerState(),
    ]
    if plan.evaluate:
        callbacks.append(EarlyStoppingCallback(EARLY_STOPPING_PATIENCE))
    dev = Dataset.from_list(dev_examples) if dev_examples else None
    return Seq2SeqTrainer(
        model=model,
        args=training_arguments(plan),
        train_dataset=Dataset.from_list(train_examples),
        eval_dataset=dev,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        processing_class=tokenizer,
        callbacks=callbacks,
    )


def has_checkpoint(output_dir: Path) -> bool:
    return any(output_dir.glob("checkpoint-*"))


def final_train_loss(trainer: Seq2SeqTrainer) -> float:
    """Return the last logged training loss (NaN if none was logged)."""
    losses = []
    for entry in trainer.state.log_history:
        if "loss" in entry:
            losses.append(entry["loss"])
        elif "train_loss" in entry:
            losses.append(entry["train_loss"])
    return losses[-1] if losses else math.nan


# --- Run records ------------------------------------------------------------------


def git_commit() -> str:
    """Return the repository's current commit, or "unknown" outside git."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def config_snapshot() -> dict[str, str]:
    """Return every upper-case constant in config.py, as text."""
    snapshot = {}
    for name in dir(config):
        if name.isupper():
            snapshot[name] = str(getattr(config, name))
    return snapshot


def save_run_info(output_dir: Path, token_lengths: dict, extra: dict) -> Path:
    """Write run_info.json: config, token lengths, git commit and run facts."""
    name, revision = model_name_and_revision()
    info = {
        "base_model": name,
        "base_model_revision": revision,
        "git_commit": git_commit(),
        "token_lengths": token_lengths,
        **extra,
        "config": config_snapshot(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / RUN_INFO_NAME
    path.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return path
