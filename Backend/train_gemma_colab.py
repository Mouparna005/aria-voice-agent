"""
Fine-tune Gemma 3 1B for Aria's grounded answers (Google Colab, free T4 GPU, ~20-40 minutes).

How to run
  1. colab.research.google.com -> New notebook -> Runtime -> Change runtime type -> T4 GPU.
  2. Upload this file and, from training_data/:
        gemma_grounded_train.jsonl
        gemma_grounded_val.jsonl
  3. In a cell:
        !pip install -q unsloth
        !python train_gemma_colab.py
  4. Download the two files it makes (left panel -> Files):
        beas-gemma-3-1b-grounded-Q4_K_M.gguf     (~0.8 GB, fastest; the default in .env)
        beas-gemma-3-1b-grounded-Q8_0.gguf       (~1.1 GB, a little slower, a little more exact)
     and put them in models_cache\\ on the agent machine.

What is different from the first training run
  - LoRA on the 16-bit model (not 4-bit): a better adapter for Bengali and Hindi names.
  - The loss is computed on the ANSWER only (train_on_responses_only), not on the system prompt and
    the facts: the model learns to answer, not to recite prompts.
  - The data was made by generate_training_data.py from agent/brain_prompts.py, so it is exactly the
    live prompt, in the same Gemma 3 chat format that agent/brain_gguf.py writes.
  - The GGUF files are made with llama.cpp's own converter and quantizer.
"""
import json
import os
import subprocess
import sys

MODEL = "unsloth/gemma-3-1b-it"
MAX_SEQ = 1536
TRAIN_FILE = "gemma_grounded_train.jsonl"
VAL_FILE = "gemma_grounded_val.jsonl"
MERGED_DIR = "beas-gemma-3-1b-grounded"
GGUF_F16 = "beas-gemma-3-1b-grounded-F16.gguf"
OUT_FILES = {"Q4_K_M": "beas-gemma-3-1b-grounded-Q4_K_M.gguf", "Q8_0": "beas-gemma-3-1b-grounded-Q8_0.gguf"}
EPOCHS = float(os.getenv("EPOCHS", "2"))


def sh(cmd: str):
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def main():
    for f in (TRAIN_FILE, VAL_FILE):
        if not os.path.exists(f):
            sys.exit(f"Upload {f} first (made by generate_training_data.py).")

    import torch
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from datasets import load_dataset
    from trl import SFTTrainer, SFTConfig

    print("Loading the base model ...")
    model, tokenizer = FastModel.from_pretrained(
        model_name=MODEL,
        max_seq_length=MAX_SEQ,
        load_in_4bit=False,
        load_in_8bit=False,
        full_finetuning=False,
    )
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        random_state=3407,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")

    data = load_dataset("json", data_files={"train": TRAIN_FILE, "validation": VAL_FILE})

    def to_text(batch):
        # The trainer adds <bos> itself, so it is removed from the template text here.
        texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False).removeprefix("<bos>")
                 for m in batch["messages"]]
        return {"text": texts}

    data = data.map(to_text, batched=True, remove_columns=["messages"])
    print("Example of the training text:\n" + data["train"][0]["text"][:1200])

    config_args = dict(
            dataset_text_field="text",
            per_device_train_batch_size=8,
            gradient_accumulation_steps=2,
            warmup_steps=30,
            num_train_epochs=EPOCHS,
            learning_rate=2e-4,
            logging_steps=20,
            eval_strategy="steps",
            eval_steps=200,
            save_strategy="no",
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            output_dir="outputs",
            report_to="none",
    )
    # TRL renamed some arguments between versions (max_seq_length -> max_length, tokenizer ->
    # processing_class). Try the names one after another so the script works with the version Colab installs.
    sft_config = None
    for length_name in ("max_seq_length", "max_length"):
        try:
            sft_config = SFTConfig(**config_args, **{length_name: MAX_SEQ})
            break
        except TypeError:
            continue
    if sft_config is None:
        sft_config = SFTConfig(**config_args)
    trainer = None
    for tok_name in ("tokenizer", "processing_class"):
        try:
            trainer = SFTTrainer(model=model, train_dataset=data["train"], eval_dataset=data["validation"],
                                 args=sft_config, **{tok_name: tokenizer})
            break
        except TypeError:
            continue
    if trainer is None:
        sys.exit("Could not create the trainer - send the error above to Claude.")
    # Learn only the answers (the model part of each conversation)
    trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n",
                                      response_part="<start_of_turn>model\n")
    print(f"\nTraining on {len(data['train'])} examples for {EPOCHS:g} epochs (about 20-40 minutes on a T4) ...")
    trainer.train()
    print("Validation:", trainer.evaluate())

    # Quick look: answers to 5 validation questions
    FastModel.for_inference(model)
    with open(VAL_FILE, encoding="utf-8") as f:
        examples = [json.loads(line) for line in f][:5]
    for ex in examples:
        prompt = tokenizer.apply_chat_template(ex["messages"][:-1], tokenize=False, add_generation_prompt=True)
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        out = model.generate(**ids, max_new_tokens=120, do_sample=False)
        answer = tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        print("\nQ:", ex["messages"][-2]["content"].split("\n\n")[-1][:200])
        print("expected:", ex["messages"][-1]["content"][:200])
        print("model   :", answer.strip()[:200])

    print("\nSaving the merged 16-bit model ...")
    model.save_pretrained_merged(MERGED_DIR, tokenizer, save_method="merged_16bit")

    print("\nConverting to GGUF with llama.cpp ...")
    if not os.path.exists("llama.cpp"):
        sh("git clone --depth 1 https://github.com/ggml-org/llama.cpp")
    sh("pip install -q -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt")
    sh(f"python llama.cpp/convert_hf_to_gguf.py {MERGED_DIR} --outfile {GGUF_F16} --outtype f16")
    if not os.path.exists("llama.cpp/build/bin/llama-quantize"):
        sh("cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF")
        sh("cmake --build llama.cpp/build --config Release --target llama-quantize -j 4")
    for quant, name in OUT_FILES.items():
        sh(f"llama.cpp/build/bin/llama-quantize {GGUF_F16} {name} {quant}")

    print("\nDone. Download these files into models_cache\\ on the agent machine:")
    for name in OUT_FILES.values():
        print(f"  {name}  ({os.path.getsize(name) / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()