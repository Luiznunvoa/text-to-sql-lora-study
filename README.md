# Text-to-SQL Generative Model Comparison

Jupyter notebook comparing a zero-shot baseline, prompt engineering, and LoRA fine-tuning for translating natural-language questions into SQLite SQL.

## Features

- Compares a baseline model, few-shot prompt engineering, and LoRA adaptation.
- Uses `b-mc2/sql-create-context`.
- Evaluates exact-match and execution accuracy.
- Builds read-only synthetic SQLite databases for behavioral testing.
- Includes error analysis and responsible-use considerations.

## Requirements

- Python 3.10+
- PyTorch
- Transformers, PEFT, Pandas, Hugging Face Hub
- Internet access

## Usage

1. Open `notebook.ipynb` (original) or `notebook_improved.ipynb` (reviewed/corrected version).
2. Create and activate the virtual environment.
3. Run the notebook cells sequentially.
4. If a previously trained adapter exists in `lora_adapter_qwen25coder_sql/`, section 6 loads it instead of retraining.
5. See the results then enter a SQLite schema and ask questions in the final chat cell.

## Model

The experiment uses `Qwen/Qwen2.5-Coder-0.5B-Instruct` with LoRA:

- Rank: 32, alpha: 64, dropout: 0.05, target modules: all-linear
- Training examples: 10,000 (see `N_TRAIN` in section 1.2)
- Epochs: 2, learning rate: 2e-4 (cosine schedule), effective batch size: 32
- Training: GPU recommended (a ~15 GB T4 was used for the recorded run); CPU works but is much slower and may need a smaller `N_TRAIN`

## Limitations

Synthetic execution is an approximation of query correctness, not a proof of it on real databases. Results depend on the dataset, SQLite dialect, schema, and available hardware. Only one training run/seed was executed, so the reported confidence intervals reflect sampling uncertainty over the test set, not variance across training runs. Generated SQL should be validated and reviewed before real-world use, and the model must never be relied on for access control.
