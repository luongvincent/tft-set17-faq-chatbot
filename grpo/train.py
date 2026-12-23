"""
Train Qwen3-0.6B (chat) with LoRA on item-pick prompts. Run from chatbot/ with the finetune venv:

  finetune/venv/Scripts/python grpo/train.py grpo --steps 10        # smoke test, prints seconds per step
  finetune/venv/Scripts/python grpo/train.py grpo --steps 300       # real run
  finetune/venv/Scripts/python grpo/train.py sft  --steps 300       # supervised baseline on the same prompts

Needs data/raw/grpo/train.jsonl (grpo/build_dataset.py). Adapters go to data/raw/grpo/runs/<mode>. Each run's args,
loss and rewards are logged to MLflow (data/raw/grpo/mlflow.db, experiment tft-item-pick-post-training). fp32 on purpose:
the GTX 1060 has no bf16 and fp16 training of a 0.6B model was not tried. Thinking mode is off.
"""

import argparse
import json
import os
import sys

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rewards import format_reward, placement_reward  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"
DATA = os.path.join("data", "raw", "grpo")
MLFLOW_URI = "sqlite:///data/raw/grpo/mlflow.db"  # view with: mlflow ui --backend-store-uri sqlite:///data/raw/grpo/mlflow.db
MLFLOW_EXPERIMENT = "tft-item-pick-post-training"


def mlflow_experiment():
    """Create the experiment with artifacts under data/raw/grpo (gitignored) instead of the default ./mlruns."""
    import mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", MLFLOW_URI))
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=os.path.abspath(os.path.join(DATA, "mlartifacts")))
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
SYSTEM = "You are a Teamfight Tactics expert. Be brief."
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])


def load_rows(split):
    with open(os.path.join(DATA, f"{split}.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def chat(row):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["prompt"]}]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["grpo", "sft", "grpo_sft"], help="grpo_sft: GRPO continuing the trained sft adapter")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-5 for grpo, 1e-4 for sft")
    ap.add_argument("--generations", type=int, default=4)
    ap.add_argument("--max-completion", type=int, default=96)
    args = ap.parse_args()

    rows = load_rows("train")
    out = os.path.join(DATA, "runs", args.mode)
    # transformers' MLflowCallback reads these; it logs every training arg as a param and loss/reward every 5 steps
    os.environ.setdefault("MLFLOW_TRACKING_URI", MLFLOW_URI)
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", MLFLOW_EXPERIMENT)
    mlflow_experiment()
    os.environ["MLFLOW_TAGS"] = json.dumps({"mode": args.mode, "adapter_dir": out, "train_prompts": str(len(rows)),
                                            "init": "runs/sft adapter" if args.mode == "grpo_sft" else MODEL})
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    peft_config = LoraConfig(**LORA)
    if args.mode == "grpo_sft":
        from peft import PeftModel
        model.enable_input_require_grads()  # needed for gradient checkpointing through a pre-built PeftModel
        model = PeftModel.from_pretrained(model, os.path.join(DATA, "runs", "sft"), is_trainable=True)
        peft_config = None  # keep training the sft adapter instead of adding a fresh one
    common = dict(output_dir=out, max_steps=args.steps, per_device_train_batch_size=2, gradient_accumulation_steps=4,  # batch 2: batch 4 peaked at 5.5 of 6 GB
                  gradient_checkpointing=True, report_to="mlflow", run_name=f"train:{args.mode}",
                  logging_steps=5, save_strategy="no",
                  seed=0, bf16=False, fp16=False)  # TRL defaults bf16=True, which crashes on a GTX 1060 (compute capability 6.1)

    if args.mode in ("grpo", "grpo_sft"):
        from trl import GRPOConfig, GRPOTrainer
        ds = Dataset.from_list([{"prompt": chat(r), "avgs": r["avgs"]} for r in rows])
        cfg = GRPOConfig(**common, chat_template_kwargs={"enable_thinking": False},
                         learning_rate=args.lr or 1e-5, num_generations=args.generations,
                         max_completion_length=args.max_completion, temperature=1.0, beta=0.0)
        trainer = GRPOTrainer(model=model, reward_funcs=[placement_reward, format_reward], args=cfg,
                              train_dataset=ds, processing_class=tok, peft_config=peft_config)
    else:
        from trl import SFTConfig, SFTTrainer
        letter = lambda r: "ABC"[r["best"]]
        # SFTConfig has no chat_template_kwargs, so render the prompt as text exactly as eval.py does (thinking off);
        # TRL appends the EOS token (<|im_end|>) to a plain-text completion.
        ds = Dataset.from_list([{"prompt": tok.apply_chat_template(chat(r), tokenize=False, add_generation_prompt=True,
                                                                   enable_thinking=False),
                                 "completion": f"<answer>{letter(r)}</answer>"} for r in rows])
        cfg = SFTConfig(**common, learning_rate=args.lr or 1e-4, max_length=512)
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=LoraConfig(**LORA))

    result = trainer.train()
    trainer.save_model(out)
    print(f"{args.mode}: {args.steps} steps in {result.metrics['train_runtime']:.0f}s "
          f"({result.metrics['train_runtime'] / args.steps:.1f}s/step) -> {out}")


if __name__ == "__main__":
    main()
