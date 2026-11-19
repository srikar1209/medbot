# MedBot

A medical chat assistant built by fine-tuning Mistral 7B on real doctor-patient conversations, with answers grounded in NIH health documents. Project site: [srikar1209.github.io/medbot_nlp](https://srikar1209.github.io/medbot_nlp/)

> Educational project. Not medical advice.

## Motivation

People often describe their symptoms online before they see a doctor. General-purpose language models can answer, but they don't sound like a doctor, they rarely say when to get care in person, and they don't show where their facts come from. We wanted a small, open model that replies the way a doctor would on a health Q&A site, and that can point to a trusted source for what it says.

## Overview

You type a message the way a patient would ("I've had a dry cough and fever for five days..."). MedBot replies like a doctor: what the problem may be, what to do next, and when to see someone in person. With RAG turned on, it also looks up the closest passages from NIH health documents (MedQuAD) and lists their source links under the answer.

The model is Mistral 7B, loaded in 4-bit and fine-tuned with LoRA on doctor answers from HealthCareMagic. The whole pipeline runs in one Colab notebook on a free T4 GPU.

## Methodology

1. **Cleaning:** HealthCareMagic answers are full of politeness ("Hi, thanks for your query", "I understand your concern", "Regards, Dr. X"). `clean_answer` fixes glued sentences and removes those sentences so the model learns the medical content. `noise_reason` then drops low-quality pairs and records the reason for each one (too short, contact details or self-promotion, duplicate, too long).
2. **Split:** the cleaned pairs are shuffled once with a fixed seed. 100 questions are held out as a test set and never used for training. 5,000 pairs are used for training.
3. **Prompt:** one prompt format (`build_prompt`) for both training and testing, with an optional reference section for RAG. An end-of-sequence token is added to each training example so the model learns to stop.
4. **Fine-tuning:** Mistral 7B v0.3 in 4-bit with LoRA (r = 16) on all attention and MLP projections, 1 epoch, learning rate 2e-4, using Unsloth and TRL.
5. **RAG:** MedQuAD answers are cut into ~150-word overlapping chunks that each keep their source URL, embedded with `all-MiniLM-L6-v2`. For each question, the 3 closest chunks (cosine similarity) go into the prompt.
6. **Evaluation:** base model vs fine-tuned vs fine-tuned + RAG on the same 100 held-out questions, scored against the real doctor's answer with ROUGE-L and BERTScore F1.

## Results

### Data cleaning (full dataset)

| | |
| --- | --- |
| Conversations | 226,405 |
| Removed | 21,265 (**9.4%**) |
| Boilerplate words stripped from answers | **12%** |

| Removal reason | Count |
| --- | --- |
| Answer too short (no real medical content) | 12,617 |
| Contact details or self-promotion | 7,154 |
| Duplicate question | 538 |
| Answer was only greetings or sign-off | 459 |
| Too long for 1024 tokens | 443 |
| Question too short | 53 |

See [`reports/cleaning_report.md`](reports/cleaning_report.md) and before/after examples in [`data/cleaning_examples.json`](data/cleaning_examples.json).

### Model evaluation (100 held-out questions)

The notebook compares the base model, the fine-tuned model, and the fine-tuned model with RAG, and writes the scores to `results.json` and side-by-side answers to `examples.csv`. These outputs are not committed yet; run [`notebooks/medbot_v2.ipynb`](notebooks/medbot_v2.ipynb) to produce them.

Note: the reference is the real doctor's answer, so these scores measure how close MedBot is to that doctor. RAG adds NIH facts the doctor may not have written, so its score can go down even when the answer is better grounded.

### v1 vs v2

| v1 ([`notebooks/medbot_v1.ipynb`](notebooks/medbot_v1.ipynb)) | v2 ([`notebooks/medbot_v2.ipynb`](notebooks/medbot_v2.ipynb)) |
| --- | --- |
| Only removed extra spaces and cut at "Regards" | Fixes glued sentences; removes greetings, thank-yous, "I understand your concern", sign-offs, doctor names |
| Kept every record | Drops low-quality pairs, with a reason for each |
| Trained on train + test + validation together | 100 test questions held out, never trained on |
| 30 steps (~240 examples) | 1 full epoch over 5,000 examples |
| No end token | EOS added, so the model learns to stop |
| No evaluation | Base vs fine-tuned vs fine-tuned + RAG, on ROUGE-L and BERTScore |
| No RAG | RAG over MedQuAD (NIH) with source URLs |

## Limitations

- HealthCareMagic answers are written by online doctors with varying quality; the model learns their style and their mistakes.
- ROUGE-L and BERTScore measure similarity to one doctor's answer, not medical correctness. No clinician has reviewed the outputs.
- The test set is 100 questions, so small score differences are not meaningful.
- RAG only covers topics in MedQuAD, and the retriever can return a related but wrong topic.

Next step: have clinicians rate a sample of answers for correctness and safety.

## Repository Structure

```
medbot_nlp/
  data/              dataset sources and links, cleaning examples (datasets download from Hugging Face)
  medbot/
    utils.py         parse, clean, filter, split, prompt, RAG chunking, retrieval, ROUGE-L (no GPU)
  notebooks/
    medbot_v1.ipynb  first version: fine-tuning on raw dialogs
    medbot_v2.ipynb  full pipeline: cleaning, held-out eval, fine-tuning, RAG
  reports/           cleaning report (markdown + raw JSON)
  scripts/
    build_notebook.py  builds medbot_v2.ipynb from medbot/utils.py
  tests/
    test_utils.py    tests for medbot/utils.py
  requirements.txt   packages for the local tests and notebook build
  _config.yml        GitHub Pages site settings
```

## Quick Start (Colab)

1. Open [`notebooks/medbot_v2.ipynb`](notebooks/medbot_v2.ipynb) in Google Colab.
2. Runtime > Change runtime type > **T4 GPU**.
3. Runtime > **Run all** (about 1 to 1.5 hours).
4. Section 13 has `ask_medbot(...)` to try your own question.
5. At the end, a zip with the LoRA adapter, results, and examples downloads.

## Running Locally

The helpers in `medbot/utils.py` need no GPU. From the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m tests.test_utils
```

The helper cell in the notebook is copied from `medbot/utils.py`. After changing `utils.py`, rebuild the notebook so they stay the same:

```bash
python scripts/build_notebook.py
```

## References

- [MedDialog / HealthCareMagic](https://huggingface.co/datasets/lighteval/med_dialog): Zeng et al., *MedDialog: Large-scale Medical Dialogue Datasets* (EMNLP 2020)
- [MedQuAD](https://huggingface.co/datasets/lavita/MedQuAD): Ben Abacha and Demner-Fushman, *A Question-Entailment Approach to Question Answering* (BMC Bioinformatics, 2019)
- [Mistral 7B](https://huggingface.co/mistralai/Mistral-7B-v0.3), [Unsloth](https://github.com/unslothai/unsloth), [TRL](https://github.com/huggingface/trl), [PEFT / LoRA](https://github.com/huggingface/peft)
- [ROUGE](https://aclanthology.org/W04-1013/) and [BERTScore](https://arxiv.org/abs/1904.09675)
