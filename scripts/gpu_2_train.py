"""GPU step 2: fine-tune mT5 on the simplification pairs.

    --sanity   train on 100 pairs for 50 epochs, then check the model can
               reproduce them. Exits with an error if the loss is NaN or
               above SANITY_MAX_LOSS. Run this first (about 5-10 minutes).
    (default)  the full run: evaluate dev loss and save a checkpoint every
               epoch, keep them all, stop early when dev loss stops falling.
               Prints the projected total time after 100 steps.
    --resume   continue the full run from its last checkpoint.

Everything is written to models/<run-name>/: checkpoints, train_log.jsonl
and run_info.json (config, token lengths, git commit).

Usage:
    uv run python scripts/gpu_2_train.py --sanity
    uv run python scripts/gpu_2_train.py --run-name main [--max-epochs 5]
    uv run python scripts/gpu_2_train.py --run-name main --resume
"""

import math
from pathlib import Path

from hebsimp.cli import make_parser, print_mode
from hebsimp.config import (
    DATA_DIR,
    MAX_EPOCHS,
    MODELS_DIR,
    REHEARSAL,
    REHEARSAL_TRAIN_PAIRS,
    SANITY_MAX_LOSS,
    SANITY_PAIRS,
)
from hebsimp.device import detect_device, set_seed
from hebsimp.seq2seq_data import (
    drop_long_pairs,
    load_pairs,
    report_token_lengths,
    tokenize_pairs,
)
from hebsimp.seq2seq_generator import Seq2SeqGenerator
from hebsimp.training import (
    bf16_supported,
    final_train_loss,
    full_run_plan,
    has_checkpoint,
    load_base_model,
    make_trainer,
    model_name_and_revision,
    sanity_plan,
    save_run_info,
)

SANITY_RUN_NAME = "sanity"


def print_setup(output_dir: Path) -> None:
    name, revision = model_name_and_revision()
    precision = "bf16" if bf16_supported() else "full precision (fp32)"
    print(f"Base model {name} @ {revision[:10]}, device {detect_device()}, {precision}")
    print(f"Output: {output_dir}")


def check_sanity(trainer, model, tokenizer, pairs: list[dict]) -> None:
    """Print the final loss and exact reproductions; exit on a bad loss."""
    loss = final_train_loss(trainer)
    generator = Seq2SeqGenerator(
        model.eval(), tokenizer, detect_device(), num_candidates=1
    )
    outputs = generator.generate_many([pair["source"] for pair in pairs])
    exact = 0
    for pair, candidates in zip(pairs, outputs, strict=True):
        if candidates and candidates[0] == pair["output"].strip():
            exact += 1
    print(f"\nFinal training loss: {loss:.4f}")
    print(f"Targets reproduced exactly: {exact} of {len(pairs)}")
    if math.isnan(loss):
        raise SystemExit("FAIL: the loss is NaN. Do not start the full run.")
    if REHEARSAL:
        print("REHEARSAL: the loss limit is not checked after 2 steps.")
        return
    if loss > SANITY_MAX_LOSS:
        raise SystemExit(
            f"FAIL: loss {loss:.3f} is above SANITY_MAX_LOSS ({SANITY_MAX_LOSS}). "
            "Do not start the full run; take this output to Claude Code."
        )
    print("PASS: the model can learn the pairs. Start the full run.")


def run_sanity(data_dir: Path) -> None:
    output_dir = MODELS_DIR / SANITY_RUN_NAME
    print_setup(output_dir)
    model, tokenizer = load_base_model()
    pairs, _dropped = drop_long_pairs(load_pairs("train", data_dir), tokenizer)
    pairs = pairs[: REHEARSAL_TRAIN_PAIRS if REHEARSAL else SANITY_PAIRS]
    trainer = make_trainer(
        sanity_plan(output_dir),
        model,
        tokenizer,
        tokenize_pairs(pairs, tokenizer),
        None,
    )
    trainer.train()
    check_sanity(trainer, model, tokenizer, pairs)


def run_full(args) -> None:
    output_dir = args.output_dir or MODELS_DIR / args.run_name
    if has_checkpoint(output_dir) and not args.resume:
        raise SystemExit(
            f"{output_dir} already has checkpoints. Pass --resume to continue, "
            "or choose another --run-name."
        )
    print_setup(output_dir)
    model, tokenizer = load_base_model()
    train, train_dropped = drop_long_pairs(
        load_pairs("train", args.data_dir), tokenizer
    )
    dev, dev_dropped = drop_long_pairs(load_pairs("dev", args.data_dir), tokenizer)
    if REHEARSAL:
        train = train[:REHEARSAL_TRAIN_PAIRS]
    print(f"Training pairs {len(train):,}, dev pairs {len(dev):,}")
    lengths = report_token_lengths(train, tokenizer)
    print(f"Token lengths (train): {lengths}")
    save_run_info(
        output_dir,
        lengths,
        {
            "train_pairs": len(train),
            "dev_pairs": len(dev),
            "dropped_train": train_dropped,
            "dropped_dev": dev_dropped,
        },
    )
    plan = full_run_plan(output_dir, args.max_epochs)
    trainer = make_trainer(
        plan,
        model,
        tokenizer,
        tokenize_pairs(train, tokenizer),
        tokenize_pairs(dev, tokenizer),
    )
    trainer.train(resume_from_checkpoint=args.resume or None)
    print(f"\nDone. Checkpoints in {output_dir}. Next: gpu_3_pick_checkpoint.py")


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--run-name", default="main", help="folder name under models/")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="pairs folder")
    parser.add_argument("--output-dir", type=Path, help="default models/<run-name>")
    parser.add_argument("--sanity", action="store_true", help="the short sanity run")
    parser.add_argument("--resume", action="store_true", help="continue a full run")
    parser.add_argument(
        "--max-epochs", type=int, default=MAX_EPOCHS, help=f"default {MAX_EPOCHS}"
    )
    args = parser.parse_args()
    print_mode()
    set_seed()
    if args.sanity:
        run_sanity(args.data_dir)
    else:
        run_full(args)


if __name__ == "__main__":
    main()
