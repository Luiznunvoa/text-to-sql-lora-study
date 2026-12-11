# Zero-Shot Prompting, Prompt Engineering and LoRA Fine-Tuning for Text-to-SQL with a 0.5B Code Model

**Author: Luiz Gabriel Moraes Pinheiro**

## Abstract

This report compares three ways of adapting `Qwen/Qwen2.5-Coder-0.5B-Instruct` to the Text-to-SQL task on `b-mc2/sql-create-context`: zero-shot prompting, a rule-based prompt with three fixed demonstrations, and LoRA fine-tuning on 10,000 examples. Because the dataset ships schemas without rows, correctness is measured by executing reference and predicted queries against in-memory SQLite databases populated with synthetic rows biased towards the literals in the reference query. On a held-out test set of 200 examples (193 evaluable), execution accuracy rises from 33.7% (zero-shot) to 41.9% (prompt engineering) and 88.1% (LoRA), with the invalid-SQL rate falling from 6.0% to 2.0%. Prompt engineering mainly corrects surface form (exact match 8.5% → 32.5%) with a modest effect on execution results; fine-tuning changes the error profile from literal and formatting mistakes to residual semantic errors. Limitations of the synthetic-data evaluator and the security implications of natural-language database interfaces are discussed.


## 1. Introduction

Text-to-SQL systems map a natural-language question and a database schema to an executable query. Sub-1B code models are attractive for this task because they run on a single commodity GPU, but out of the box they tend to paraphrase string literals, choose the wrong aggregate and hallucinate columns that are not in the schema. The question addressed here is how much of that gap can be closed without updating weights (prompting) and how much requires parameter-efficient fine-tuning.

Three configurations of the same backbone are compared under identical decoding and evaluation conditions:

1. **Zero-shot**: a short system instruction and the schema/question pair.
2. **Prompt engineering**: the same instruction extended with explicit translation rules and three demonstrations chosen to target observed baseline failures.
3. **LoRA fine-tuning**: supervised training of low-rank adapters on all linear layers, with the loss restricted to the target SQL tokens.

All experiments were run on a single NVIDIA T4 (15 GB) in `float16`. The code is in the accompanying notebook; this report covers design decisions, results and their interpretation.


## 2. Data

### 2.1 Source and format

`b-mc2/sql-create-context` (file `sql_create_context_v4.json`, 78,577 records) combines WikiSQL and Spider questions with the `CREATE TABLE` statements of the tables they refer to. Each record has three string fields: `question`, `context` (one or more DDL statements) and `answer` (the reference SQL). The dataset is released under CC BY 4.0 and contains no personal data; the tables are derived from Wikipedia and academic benchmark schemas.

The dataset was chosen over raw WikiSQL for three reasons. First, the DDL is included in every instance, so the model must condition on actual identifiers rather than memorised table names. Second, the DDL is valid SQLite and can be executed, which makes execution-based evaluation possible. Third, sequences are short (prompts ≲ 120 tokens, targets ≲ 80 tokens), so full-sequence training fits comfortably in T4 memory with `MAX_SOURCE_LEN = 512` and `MAX_TARGET_LEN = 128`.

Two properties constrain the design. The corpus is dominated by single-table `SELECT … WHERE` queries with simple aggregates; multi-table joins and nested queries are rare. More importantly, no row data is provided, so execution accuracy has to be computed on synthetic tables (Section 3.2). WikiSQL-derived queries also use double-quoted string literals (`WHERE date = "30 january 1938"`), which SQLite tolerates but which complicates literal extraction and exact-match comparison.

### 2.2 Splits

Records were deduplicated on `(question, context)` and shuffled with `SEED = 42`. The test set (200) and validation set (200) were sliced first, then the training set (10,000), so the evaluation sets do not change if `N_TRAIN` is varied. Set-intersection assertions confirm there is no `(question, context)` overlap between splits.

Because several questions can share one schema, each test record carries a flag `schema_seen_in_train` indicating whether its exact `context` string appears in the training split. In practice the overlap is small: the training split contains 9,864 distinct schemas and only 7 of the 200 test schemas (3.5%) occur in it. Results on the test set are therefore almost entirely a measure of generalisation to unseen schemas.


## 3. Methodology

### 3.1 Model selection

Three candidates were screened with a tokeniser round-trip test (`strip_ws(decode(encode(sql))) == strip_ws(sql)`) over the SQL comparison operators (`<`, `>`, `<=`, `>=`, `!=`, `<>`, `LIKE`, `||`) and every training target.

* `google-t5/t5-small`: SentencePiece vocabulary maps `<` to `<unk>`, so comparison predicates are not recoverable.
* `Salesforce/codet5-small`: round-trips cleanly but has no instruction tuning, which makes a zero-shot baseline meaningless, and requires `extra_special_tokens=[]` under `transformers 5.x`.
* `Qwen/Qwen2.5-Coder-0.5B-Instruct`: byte-level BPE, 0.0% lossy targets, shortest sequences, instruction-tuned with a chat template.

The Qwen model (511.6M parameters) was used for all three configurations. The same prompt format and decoding settings are shared across methods so that the comparison isolates the adaptation strategy.

### 3.2 Execution-based evaluation

Exact string match penalises semantically equivalent queries (different clause order, `age > 30` versus `age >= 31` on an integer column). The evaluator `execution_match` instead compares query results on synthetic databases:

1. **Schema instantiation.** The `context` DDL is executed in a fresh `:memory:` SQLite connection.
2. **Literal-biased population.** Uniformly random rows almost always make selective `WHERE` predicates return empty sets, in which case any two queries that return nothing "agree". `build_synthetic_db` therefore parses `col op literal` predicates from the reference SQL (regex `_COND_RE`, double quotes normalised to single) and generates 40 rows per table in three tiers: five rows that satisfy all extracted predicates simultaneously (`x + 1` for `>`, `a{pattern}b` for `LIKE`, etc.), five rows sampled with probability 0.8 from boundary pools (`x − 1`, `x`, `x + 1` for numbers; exact and substring variants for text) to expose off-by-one operator errors, and thirty background rows drawn from type-affinity-matched domains with a 5% `NULL` rate on non-key columns. Columns whose names end in `id` are drawn from `1..10` so that joins produce matches.
3. **Sandboxed execution over three seeds.** Both queries are run on databases built with `SEEDS = (0, 1, 2)`. A SQLite authoriser admits only `SQLITE_SELECT`, `SQLITE_READ`, `SQLITE_FUNCTION` and `SQLITE_RECURSIVE`; a progress handler aborts after 2 s.
4. **Comparison.** Floats are rounded to six decimal places. Results are compared as ordered lists when the reference contains `ORDER BY` and as multisets (`Counter`) otherwise. A prediction counts as correct only if it matches on all three seeds. Records whose schema or reference query fails to execute are marked `None` and excluded from the denominator (7 of 200 test records).

The evaluator was checked against the validation split (every executable reference query matches itself; `n_false == 0`) and against hand-written cases covering equivalent rewrites, wrong operators, wrong thresholds, dropped predicates and `DROP TABLE`.

### 3.3 Configurations

Decoding is greedy (`do_sample=False`, `num_beams=1`, `repetition_penalty=1.0`, `max_new_tokens=128`) with left-padded batches sorted by prompt length. `extract_sql` removes Markdown fences, truncates at the first semicolon and collapses whitespace.

**Zero-shot.** System message: translate the question into a single SQLite query, output nothing else. User message: `Schema: {context}\nQuestion: {question}`, rendered with the model's chat template.

**Prompt engineering.** Inspection of baseline errors on the validation split showed three recurring habits: altering literal casing or date format, choosing the wrong aggregate, and dropping or inventing `WHERE` conditions. The system message was extended with explicit rules (copy literals verbatim; "how many" → `COUNT`, "highest" → `MAX`, and so on; keep every condition in the question) and three fixed demonstrations drawn deterministically from the training split: one with a quoted literal, one with an aggregate, and one with two `AND`-joined conditions, inserted as prior user/assistant turns.

**LoRA fine-tuning.** Adapters (`peft 0.22.0`) were attached to the frozen backbone using the zero-shot prompt format, so no few-shot overhead is paid at inference.

| Setting | Value |
| :--- | :--- |
| Rank / α / dropout | 32 / 64 / 0.05 |
| Target modules | `all-linear` (attention and MLP projections) |
| Trainable parameters | 17.6M of 511.6M (3.44%) |
| Optimiser | AdamW, lr 2 × 10⁻⁴, cosine schedule, 3% warm-up, grad-norm clip 1.0 |
| Epochs / effective batch | 2 / 32 (16 per device × 2 accumulation) |
| Batching | Length-grouped (sorted within 50-batch windows) |
| Loss | Cross-entropy on target SQL + EOS only; prompt tokens set to −100 |
| Precision | `float16` autocast with `GradScaler` |

Token-weighted validation cross-entropy was logged at step 0, every 100 optimiser steps and at each epoch end; the adapter from the end of epoch 2 was evaluated.

### 3.4 Metrics

On the 200-record test set each method is scored by: **exact match** after `normalize_sql` (keywords lower-cased, whitespace collapsed outside string literals, literals preserved); **execution accuracy** over the 193 evaluable records with a 95% Wilson interval; and **invalid-SQL rate** (parse error, unknown column or table, authoriser rejection or timeout). Incorrect predictions are classified by `rough_error_type` into seven heuristic categories: empty output; invalid SQL; quoting or formatting only; missing part of the reference (token subset); extra elements (token superset); different columns, values or logic; and exact match with different results.


## 4. Results and Discussion

### 4.1 Aggregate results

| Method | Exact match | Execution accuracy (95% CI) | Invalid SQL |
| :--- | ---: | ---: | ---: |
| Zero-shot | 8.5% | 33.7% (27.4–40.6) | 6.0% |
| Prompt engineering | 32.5% | 41.9% (35.2–49.0) | 3.0% |
| LoRA (r = 32, 10k examples) | 81.5% | 88.1% (82.8–91.9) | 2.0% |

Execution accuracies are over the 193 evaluable test records; exact match and invalid-SQL rate are over all 200.

Prompt engineering improves exact match by 24 percentage points but execution accuracy by 8.2 points, and the Wilson intervals of the two prompting conditions overlap. The rules and demonstrations fix how the model writes queries. It learns to copy literals verbatim and to emit WikiSQL-style double quotes, far more than what it writes. Many of the baseline's execution failures were not formatting problems but wrong predicates or wrong aggregates, and a fixed set of three demonstrations does not change that reliably.

LoRA fine-tuning more than doubles execution accuracy relative to the baseline and the interval is clearly separated from both prompting conditions. The exact-match figure (81.5%) is lower than execution accuracy (88.1%), as expected: a proportion of correct queries differ from the reference in clause order, quoting style or an equivalent operator.

### 4.2 Error profile after fine-tuning

Of the 23 incorrect LoRA predictions, 12 involve different columns, values or logic, seven omit part of the reference, two contain extra elements, one differs only in quoting and one fails to execute.

The distribution is informative. Fine-tuning has substantially eliminated the syntactic and formatting failures that dominated the baseline, and most remaining errors are semantic: a wrong column or literal, a dropped condition or an unrequested clause. These are not errors a stricter output grammar would catch; they require either better question understanding or additional context about column contents.

### 4.3 Generalisation to unseen schemas

Only 7 test schemas appear in the training split. The stratified results are: unseen schemas (193 rows; 186 evaluable) achieve 33.9% baseline, 43.0% prompt-engineered and 87.6% LoRA execution accuracy; seen schemas (7 rows) achieve 28.6%, 14.3% and 100.0%, respectively. The seen subset is too small for reliable generalisation claims. LoRA still achieves 87.6% execution accuracy on the 186 evaluable unseen-schema rows, indicating that the adapter has learned a schema-conditioned mapping rather than merely memorising the tables in the training set.

### 4.4 Qualitative comparison

Side-by-side inspection of records where LoRA is correct and both prompting conditions are wrong follows the three baseline habits identified on the validation split: the zero-shot model rewrites literals (changing case or date format), the prompt-engineered model keeps the literal verbatim but still mis-selects the aggregate or drops a condition, and the fine-tuned model reproduces the reference structure. Records where all three fail are predominantly questions whose wording does not identify the target column unambiguously, where the reference reflects a convention of the source table rather than anything recoverable from the schema alone.

### 4.5 Limitations of the evaluation

* **Synthetic data.** Execution accuracy on synthetic rows is an approximation of execution accuracy on real data. The regex predicate extractor handles `col op literal` only; `BETWEEN`, `IN (…)`, `IS NULL` and `HAVING` are not seeded, so queries using them are evaluated on background rows and may be vacuously equal if both return empty results. Three seeds reduce but do not remove this risk.
* **Repeated-column and `OR` predicates.** `_extract_conditions` keeps only the first predicate per column (`conds.setdefault(col, val)`). For a reference such as `WHERE age > 20 AND age < 40`, the five "satisfying" rows are only guaranteed to meet `age > 20`; the second bound is covered by the boundary pool alone. Those rows also treat every extracted predicate as simultaneous, which misrepresents `OR`: the branches are not exercised separately. In both cases the evaluator is less able to separate equivalent from incorrect predictions. Two test references constrain the same column more than once, one of them through `OR`.
* **Empty results.** Two queries that both return no rows are counted as matching, which can produce false equivalences. Of the 193 evaluable test references, 5 return no rows on all three seeds (4 in the validation split). They were not excluded from scoring, so at most 5 correct predictions per method, or 2.6 percentage points of execution accuracy, could be vacuous matches.
* **Reference quality.** Some WikiSQL-derived references are themselves questionable (double-quoted identifiers, literal case mismatches). A prediction that is "more correct" than its reference is scored as wrong.
* **Single run.** Each configuration was trained and evaluated once with a fixed seed. The Wilson intervals express sampling uncertainty over test records, not variance across training runs.
* **Checkpoint selection.** The final epoch adapter was used. Selecting on validation execution accuracy rather than cross-entropy would be preferable but was not done.
* **Query complexity.** The test set inherits the dataset's single-table bias; the figures say little about multi-table joins or nested queries.

### 4.6 Security and ethical considerations

A model that emits SQL directly against a live database is an injection surface. Prompt-injected questions could request `DROP`, `DELETE`, `UPDATE` or `ATTACH`; the evaluator blocks these through SQLite's authoriser and a 2 s timeout. A deployment would need the equivalent, namely a read-only database role, statement allow-listing and resource limits, rather than relying on the model to refuse. Read-only access is not sufficient on its own: the model has no notion of row- or column-level permissions, so the schema presented to it must already be filtered to what the requesting user may see.

The failure mode specific to this task is silent semantic error. An invalid query fails loudly; a valid query with the wrong aggregate or a dropped condition returns plausible numbers. At 88.1% execution accuracy, roughly one query in eight is wrong in a way that is not visible from the output. For decision-support use the generated SQL should be shown to the user, or paraphrased back in natural language, before results are acted on.

Finally, the training data is CC BY 4.0 and free of personal data, but it reflects Wikipedia's coverage: English-language, Western-centric naming and date conventions. A model fine-tuned on it will be less reliable on schemas and literals that depart from those conventions.

### 4.7 AI assistance reflection

AI tools were used in three parts of this work:

* **Code assistance.** GitHub Copilot was used as a coding assistant while writing the notebook.
* **Dataset search and evaluation.** AI was used to find candidate datasets and to assess their suitability for the task.
* **Document review.** AI was used to review the documents of this assignment, including this report.

The experimental design, the reported results and their interpretation remain the author's responsibility.


## 5. Conclusion

On a 0.5B instruction-tuned code model, prompt engineering with rules and three demonstrations improves exact match from 8.5% to 32.5% but execution accuracy only from 33.7% to 41.9%, with overlapping confidence intervals. LoRA fine-tuning on 10,000 examples, with 3.44% of parameters trainable over two epochs and about one T4 session, raises execution accuracy to 88.1% (82.8–91.9) and reduces invalid SQL from 6.0% to 2.0%. The 200-example test set contains 193 unseen-schema rows. The remaining LoRA errors are mainly semantic rather than syntactic, which suggests that further gains would come from richer schema context or validation-based checkpoint selection rather than from output constraints.

The most useful next steps are: replacing the regex predicate extractor with an AST parser (`sqlglot`) so that `BETWEEN`, `IN`, `IS NULL` and join keys are seeded in the synthetic data; running the planned `N_TRAIN ∈ {2,000, 5,000, 10,000}` ablation to locate the point at which fine-tuning overtakes prompting; and evaluating the adapter on Spider or BIRD to measure behaviour on multi-table queries that this dataset under-represents.


## References

### Literature review

**Benchmarks.** WikiSQL [2] established large-scale Text-to-SQL evaluation with single-table questions over Wikipedia tables and reported execution accuracy alongside logical-form match. Spider [3] moved the task to multi-table, cross-domain databases that are unseen at test time, and BIRD [9] added large databases with noisy real values, where execution-based metrics are central. The dataset used here [1] repackages WikiSQL and Spider questions with their `CREATE TABLE` statements, which is why it inherits WikiSQL's single-table bias (Section 2.1).

**Models.** T5 [10] framed NLP tasks as text-to-text generation, and CodeT5 [11] adapted that encoder-decoder design to code with identifier-aware pre-training. Qwen2.5-Coder [4] is a family of instruction-tuned, decoder-only code models whose smallest member (0.5B) is the backbone of this work. All three were candidates in Section 3.1 and were loaded through the Transformers library [7].

**Adaptation and statistics.** LoRA [5] freezes the pre-trained weights and trains low-rank update matrices, reducing the number of trainable parameters to a small fraction of the model; the PEFT library [6] provides the implementation used here. Confidence intervals for execution accuracy follow Wilson's score interval [8], which behaves better than the normal approximation for proportions on small samples.

### Reference list

1. b-mc2. *sql-create-context* (dataset). Hugging Face, 2023. https://huggingface.co/datasets/b-mc2/sql-create-context. Licence: CC BY 4.0.
2. Zhong, V., Xiong, C. and Socher, R. *Seq2SQL: Generating Structured Queries from Natural Language using Reinforcement Learning.* arXiv:1709.00103, 2017. (WikiSQL.)
3. Yu, T. et al. *Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task.* Proceedings of EMNLP, 2018.
4. Hui, B. et al. *Qwen2.5-Coder Technical Report.* arXiv:2409.12186, 2024.
5. Hu, E. J. et al. *LoRA: Low-Rank Adaptation of Large Language Models.* Proceedings of ICLR, 2022.
6. Mangrulkar, S. et al. *PEFT: State-of-the-art Parameter-Efficient Fine-Tuning methods.* GitHub, 2022. https://github.com/huggingface/peft.
7. Wolf, T. et al. *Transformers: State-of-the-Art Natural Language Processing.* Proceedings of EMNLP (System Demonstrations), 2020.
8. Wilson, E. B. *Probable Inference, the Law of Succession, and Statistical Inference.* Journal of the American Statistical Association, 22(158), 209–212, 1927.
9. Li, J. et al. *Can LLM Already Serve as a Database Interface? A Big Bench for Large-Scale Database Grounded Text-to-SQLs (BIRD).* Advances in Neural Information Processing Systems 36, 2023.
10. Raffel, C. et al. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.* Journal of Machine Learning Research, 21(140), 2020. (T5.)
11. Wang, Y. et al. *CodeT5: Identifier-aware Unified Pre-trained Encoder-Decoder Models for Code Understanding and Generation.* Proceedings of EMNLP, 2021.