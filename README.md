# Synapse: Medical Fine-Tuning or Retrieval?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12SUNCpqXzbpj5LFgGog_D06I4KBVLHqt?usp=sharing)

Code for our CS 6180 Foundations of Generative AI final project (Northeastern University, Fall 2026) by Shaunak Soni, Dev Chauhan, and Shivang Raval.

Synapse tests which approach makes a small open language model more reliable on neurology questions: medical fine-tuning, or giving a general model trusted reference text when it answers (retrieval-augmented generation, RAG). Everything runs in one Colab notebook, `Synapse_Experiments.ipynb`: it builds the question set and retrieval index, runs four models in four setups, tests hallucination detection on MedHallu, and produces every table, significance test, and chart in our results.

## Quick start

1. Open the notebook in Colab (badge above) and choose an **L4 or A100** GPU under Runtime → Change runtime type. Gemma models need bfloat16, which the T4 doesn't support.
2. On Hugging Face, accept the licenses for `google/medgemma-4b-it`, `google/gemma-3-4b-it`, and `mistralai/Mistral-7B-Instruct-v0.1`.
3. Create a Hugging Face read token and add it in Colab's Secrets panel (key icon) as `HF_TOKEN`, with notebook access turned on.
4. Run the install cell first, then the rest of the notebook in order.

Set `QUICK_TEST = True` in the configuration cell for a check that takes a few minutes (10 questions per slice, one model). The full run takes about an hour on an L4.

## How the pipeline works

```
MedQA + MedMCQA ──► neurology filter ──► 150 factual + 150 reasoning questions
                                                  │
Neurology textbook ──► PubMedBERT embeddings ──► FAISS index ──► top 3 passages per question
                                                  │              (retrieved once, shared by all models)
                                                  ▼
             prompts for 4 setups, in each model's own chat format
                                                  │
                    inference worker: one model per process (vLLM)
                                                  │
           parse answers ──► CSV results ──► accuracy, McNemar tests, charts
MedHallu ──► 4 cases per item ──► Yes/No answers + Yes-vs-No log-probabilities ──► acceptance rate, AUROC
```

## Notebook sections

| Section | What it does |
|---|---|
| 1. Setup | Installs vLLM (with the matching PyTorch build), sentence-transformers, FAISS, and datasets; removes Colab's TorchAudio, which conflicts with vLLM's PyTorch; logs in to Hugging Face; sets seed 42; picks bfloat16 on GPUs that support it. |
| 2. Configuration | All settings (see below), plus a check that fails early if any model's license or token is missing. |
| 3. Question set | Loads the MedQA test split and MedMCQA validation split, keeps neurology questions with a keyword filter, and labels each one: clinical vignettes are *reasoning*, short knowledge questions are *factual*. The factual slice is topped up from MedMCQA's training split, labeled `MedMCQA-train` for a contamination check. Saves `neuro_questions.csv`. |
| 4. Retrieval | Embeds the MedRAG Textbooks neurology textbook (12,370 passages) with `NeuML/pubmedbert-base-embeddings`, indexes it with FAISS, and retrieves the top 3 passages for each question once, so every model sees the same evidence. Saves `retrieved_passages.json`. StatPearls is optional (`USE_STATPEARLS`), downloaded from NCBI because it can't be redistributed. |
| 5. Prompts and parsing | Builds the prompts for zero-shot, step-by-step (chain-of-thought), RAG, and RAG + step-by-step. The answer parser reads explicit statements ("Answer: C", `\boxed{C}`, "the correct option is C"), then a final line that is just a letter, then an option named by its text. |
| 6. MedHallu cases | Samples neurology-related MedHallu items (`pqa_labeled`) and tests each four ways: true or hallucinated answer, with or without the source knowledge. |
| 7. Inference worker | Writes `synapse_worker.py`, which runs one model per process so all GPU memory is freed between models. It uses vLLM by default, or Hugging Face transformers with `ENGINE = "hf"`. |
| 8. Run | Tokenizes every prompt with the model's own chat template, sends each model's requests to the worker in one batch, and appends the results to CSV files. Finished work is skipped on reruns, so an interrupted run picks up where it stopped. |
| 9. Results | Rescores saved answers, then shows accuracy by setup and question type, unreadable and cut-off rates, held-out-only results, the retrieval check, paired McNemar tests, charts, and MedHallu metrics. |
| 10. Review files | Exports samples of wrong answers and explanations for manual error analysis. |
| 11. Save | Zips the results and downloads them, with an optional backup to a private Hugging Face dataset. |

## Configuration

| Setting | Default | Meaning |
|---|---|---|
| `QUICK_TEST` | `False` | Small run to check the setup: 10 questions per slice, 10 MedHallu items, first model only |
| `ENGINE` | `"vllm"` | `"vllm"` for fast batched inference, or `"hf"` for Hugging Face transformers (slower fallback) |
| `PRECISION` | `"bf16"` | Native bfloat16, or `"4bit"` for bitsandbytes 4-bit loading |
| `ACTIVE_MODELS` | 4 models | `medgemma-4b`, `gemma3-4b`, `biomistral-7b`, `mistral-7b`; add `llama3.1-8b` once Meta approves access |
| `N_PER_TYPE` | `150` | Questions per slice (factual, reasoning) |
| `TOP_K` | `3` | Retrieved passages per question |
| `MAX_NEW_TOKENS` | 32 / 1,024 / 8 | Token limits for direct answers, step-by-step answers, and MedHallu replies |
| `MEDHALLU_N` | `200` | MedHallu items to sample (the neurology filter leaves 111) |
| `GPU_MEMORY_UTILIZATION` | `0.85` | Share of GPU memory vLLM may use |
| `DELETE_WEIGHTS_AFTER_RUN` | `True` | Deletes each model's weights from the Colab disk after it runs |
| `BACKUP_REPO` | `None` | Optional private Hugging Face dataset for backing up results (needs a write token) |

Models are paired so each comparison isolates what medical training adds to the same base model:

| Medical model | Built on |
|---|---|
| MedGemma 4B (`google/medgemma-4b-it`) | Gemma 3 4B (`google/gemma-3-4b-it`) |
| BioMistral 7B (`BioMistral/BioMistral-7B`) | Mistral 7B Instruct v0.1 (`mistralai/Mistral-7B-Instruct-v0.1`) |

## Output files

Results are written to `/content/synapse_outputs/<precision>/` during a run. The ones in `results/` are from our final run.

| File | Contents |
|---|---|
| `qa_results.csv` | One row per model, setup, and question: `model`, `group`, `setup`, `qid`, `source`, `qtype`, `gold`, `pred`, `correct`, `valid`, `retrieval_hit`, `n_tokens`, `cut_off`, `engine`, `precision`, `output` |
| `medhallu_results.csv` | Yes/No replies: `model`, `group`, `case_id`, `item`, `label` (1 = hallucinated answer), `knowledge`, `difficulty`, `pred`, `output` |
| `medhallu_scores.csv` | `score` = log P(Yes) − log P(No) for each case, used for AUROC |
| `neuro_questions.csv` | The 300 evaluation questions, options, answers, and slice labels |
| `errors_for_review.csv` | A sample of wrong answers for error analysis |
| `accuracy_by_setup.png`, `rag_by_question_type.png` | Charts |

`retrieved_passages.json` and `explanations_for_review.csv` aren't included in this repository because they contain passages from a copyrighted textbook. The notebook rebuilds them exactly.

## Results

Accuracy on 300 neurology questions:

| Model | Zero-shot | Step-by-step | RAG | RAG + step-by-step |
|---|---|---|---|---|
| MedGemma 4B | 62.3% | 73.3% | 60.0% | 65.3% |
| Gemma 3 4B | 51.0% | 53.7% | 51.7% | 50.3% |
| BioMistral 7B | 39.7% | 27.0% | 42.0% | 35.3% |
| Mistral 7B Instruct v0.1 | 42.0% | 43.7% | 42.7% | 43.0% |

- MedGemma beat its base model in every setup, by 8 to 20 points (exact McNemar test, p ≤ 0.003); BioMistral didn't beat Mistral.
- RAG didn't change any model's accuracy significantly. Retrieval found the correct answer for only 16% of questions; on those, RAG improved every model.
- Gemma 3 with RAG (51.7%) still trailed MedGemma alone (62.3%, p = 0.001).
- On MedHallu, the source text raised AUROC to 0.72–0.77 for MedGemma, Gemma 3, and Mistral, yet the models still accepted most hallucinated answers in their Yes/No replies.
- All conclusions hold with the 52 MedMCQA training-split questions removed.

## Reproducibility

Seed 42, greedy decoding, the same prompts and retrieved passages for every model, and bfloat16 throughout. Package versions from our run are in `requirements.txt`. GPU kernels aren't perfectly deterministic, so a rerun can change a few individual answers, but not the conclusions.

## Troubleshooting

| Problem | Fix |
|---|---|
| `GatedRepoError` or "No access to" a model | Accept the model's license on Hugging Face, add `HF_TOKEN` as a Colab secret with notebook access, and rerun the setup cell. Leave `llama3.1-8b` out of `ACTIVE_MODELS` until Meta approves access. |
| "PyTorch and TorchAudio were compiled with different CUDA versions" | Run `!pip uninstall -y torchaudio`, then Runtime → Restart session, and continue from the imports cell. |
| "The model type 'gemma3' does not support float16" | You're on a T4. Switch to an L4 or A100. |
| vLLM won't install or load a model | Set `ENGINE = "hf"`. |
| Colab disconnected mid-run | Rerun the notebook; finished work is skipped as long as the results are still on disk. To keep them across sessions, set `BACKUP_REPO` or download the results zip. |

## Repository contents

```
├── Synapse_Experiments.ipynb   # the full pipeline, with outputs from our final run
├── requirements.txt            # package versions from our run
├── results/                    # result files and charts from our final run
├── LICENSE
└── README.md
```

## Data and models

- [MedQA](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options), [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa), [MedHallu](https://huggingface.co/datasets/UTAustin-AIHealth/MedHallu), and [MedRAG Textbooks](https://huggingface.co/datasets/MedRAG/textbooks)
- Models: `google/medgemma-4b-it`, `google/gemma-3-4b-it`, `BioMistral/BioMistral-7B`, `mistralai/Mistral-7B-Instruct-v0.1`
- Embeddings: `NeuML/pubmedbert-base-embeddings`

Datasets and models are subject to their own licenses and terms of use. This is an evaluation of model behavior, not a medical tool, and nothing here is medical advice.

## License

The code is released under the MIT License (see `LICENSE`).
