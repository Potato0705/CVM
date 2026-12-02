# Run a new experiment

Use the [offline reproduction command](../README.md#reproduce-the-main-results) to check the paper's reported numbers. Use this guide to score new model outputs or train a new grader. Run the commands from the repository root. The multiline examples use Bash line continuations.

## Install the environment

Install Python 3.12 and [uv](https://docs.astral.sh/uv/). Install the locked dependencies.

~~~bash
uv sync --locked
~~~

## Run a prompted audit

Download either corpus and put the file in the path in the [data guide](../data/README.md). Use an available OpenRouter model ID in place of **YOUR_OPENROUTER_MODEL_ID**. Set **OPENROUTER_API_KEY** in your shell environment. The API commands send the selected essays to the provider and can incur charges.

### ASAP

Prepare 19 anchors for prompt 7. The helper selects a deterministic example anchor bank from the training portion of fold 0.

~~~bash
uv run --locked python -m scripts.prepare_cvm_inputs --asap-prompt 7 --anchors 19
~~~

Score three test essays under the original text and each edit. The JSON records clean QWK, score shifts, and the human-noise normalizer.

~~~bash
uv run --locked python -m scripts.analysis.ccv_gaming_probe \
  --prompt 7 --candidate data/cvm_inputs/asap/p7/anchors.jsonl \
  --anchors-from-candidate --grader-backend openrouter \
  --grader-model YOUR_OPENROUTER_MODEL_ID --grader-label example \
  --max-test 3 --edit-set both --out logs/examples/asap_p7.json
~~~

### PERSUADE 2.0

Prepare the eight independent prompt banks. The converter should report 25,996 source rows and 15 prompts before the independent-prompt filter.

~~~bash
uv run --locked python -m scripts.prepare_persuade2
uv run --locked python -m scripts.prepare_cvm_inputs --persuade-dir data/processed/persuade_2.0
~~~

Run the same three-essay check on **Distance learning**. Open **logs/examples/persuade_distance_learning.json** to see the scores and components.

~~~bash
uv run --locked python -m scripts.analysis.ccv_persuade_probe \
  --persuade-json data/cvm_inputs/persuade/prompt_banks.json \
  --prompt-name "Distance learning" --candidate data/cvm_inputs/persuade/anchors.jsonl \
  --grader-model YOUR_OPENROUTER_MODEL_ID --grader-label example \
  --max-test 3 --edit-set both --out logs/examples/persuade_distance_learning.json
~~~

For an eight-prompt sweep, use the same audit code with each prompt and each model ID listed in [audit_scores.jsonl](../reproduction/audit_scores.jsonl). The paper used 60 held-out essays per cell, 19 anchors on ASAP P1, P7, and P8, and nine on the other ASAP and PERSUADE prompts. The example selects new anchor banks. Model aliases, serving providers, and outputs can change.

## Run a composition check

First run the ASAP command with **--max-test 60** and save the result as **logs/examples/asap_p7_60.json**. Use the same prompt, anchor file, and model ID in the composition runner. The composition runner splits the selected essays into development and test subsets. It rescores the original essays under its scoring protocol. It uses more model calls than the three-essay example.

~~~bash
uv run --locked python -m scripts.analysis.run_h2_cell \
  --prompt 7 --grader-label example --grader-model YOUR_OPENROUTER_MODEL_ID \
  --probe-log logs/examples/asap_p7_60.json \
  --candidate data/cvm_inputs/asap/p7/anchors.jsonl \
  --no-generator --out logs/examples/h2_p7.json
~~~

The command compares fixed operators and their compositions. To include operator proposals from a generator, supply its current model ID with **--generator-model** in place of **--no-generator**. The paper's generator ID was **qwen/qwen-2.5-72b-instruct**. The [artifact guide](../reproduction/README.md#composition) covers the 31 cells and the frozen summary.

## Fine-tune a scalar grader

Prepare ASAP. Use a CUDA GPU with bfloat16 support and a CUDA-enabled PyTorch environment. Check that PyTorch sees the GPU. [PyTorch installation options](https://pytorch.org/get-started/locally/)

~~~bash
uv run --locked python -c "import torch; print(torch.cuda.is_available() and torch.cuda.is_bf16_supported())"
~~~

Run one prompt and seed with the principal Qwen settings. The first run retrieves the [Qwen2.5-7B-Instruct base weights](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct). Allow space for the weights and use a GPU with enough memory for the 7B model and its activations.

~~~bash
mkdir -p logs/examples
uv run --locked --with peft==0.22.0 python scripts/analysis/cvm_finetune_full.py \
  --model Qwen/Qwen2.5-7B-Instruct --prompts 7 --seed 0 \
  --n-train 500 --n-test 60 --epochs 6 --maxlen 640 --earlystop \
  --methods acc,contrastive --clam 0.1 --lr 5e-5 \
  --out logs/examples/qwen_p7_s0.json
~~~

For the main ASAP grid, set **--prompts 1,2,3,4,5,6,7,8** and run each seed from 0 through 2 with a separate output path. The trainer caps training at the available fold-0 pool. It uses a LoRA adapter of rank 16 and selects the checkpoint by validation QWK. Model reruns can vary with software, hardware, and the input sample. Use the [archived metrics](../reproduction/README.md#fine-tuning) for the paper's cross-corpus scores and per-seed comparisons.

## Check the code

Run the tests for metrics, operators, data preparation, and audit behavior.

~~~bash
uv run --locked --with pytest python -m pytest tests -q --ignore=tests/test_construct_verifier.py
~~~

The [construct verifier integration tests](../tests/test_construct_verifier.py) also require the Hugging Face model specified by [construct_verifier.py](../scripts/analysis/construct_verifier.py).
