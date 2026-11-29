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

1. Open `Generative_AI_in_Action_Luiz_Pinheiro.ipynb`.
2. Create and activate the virtual environment.
3. Run the notebook cells sequentially.
4. See the results then enter a SQLite schema and ask questions in the final chat cell.

## Model

The experiment uses `Qwen/Qwen2.5-Coder-0.5B-Instruct` with LoRA:

- Rank: 8
- Training examples: 600
- Epochs: 2
- Training: CPU or GPU

## Limitations

Synthetic execution is an approximation of query correctness. Results depend on the dataset, SQLite dialect, schema, and available hardware. Generated SQL should be validated and reviewed before real-world use.
