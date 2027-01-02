# MedBot

A medical chat assistant built by fine-tuning Mistral 7B on real doctor-patient conversations, with answers grounded in NIH health documents. Project site: [srikar1209.github.io/medbot_nlp](https://srikar1209.github.io/medbot_nlp/)

> Educational project. Not medical advice.

## Motivation

People often describe their symptoms online before they see a doctor. General-purpose language models can answer, but they don't sound like a doctor and they don't show where their facts come from. We wanted a small, open model that replies the way a doctor would on a health Q&A site, and that can point to a trusted source for what it says.

## Overview

You type a message the way a patient would ("I've had a dry cough and fever for five days..."). MedBot replies like a doctor: what the problem may be, what to do next, and when to see someone in person. With RAG turned on, it also looks up the closest passages from NIH health documents (MedQuAD) and lists their source links under the answer.

The model is Mistral 7B, loaded in 4-bit and fine-tuned with LoRA on doctor answers from HealthCareMagic. The whole pipeline runs in one Colab notebook on a free T4 GPU.

## Methodology

1. **Cleaning:** HealthCareMagic answers are full of politeness ("Hi, thanks for your query", "Regards, Dr. X, General & Family Physician"), often glued to the medical text ("HelloThanks for your query,based on..."). `clean_answer` cuts only the polite phrase and keeps the medicine. `noise_reason` then drops low-quality pairs and records the reason for each one (too short, contact details, website phrases still left, duplicate, too long).
2. **Split:** the cleaned pairs are shuffled once with a fixed seed. 300 questions are the test set (used once, for the final score), 60 are for choosing generation settings, and 5,000 are for training.
3. **Prompt:** one prompt format (`build_prompt`) for training and testing, with an optional reference section for RAG. An end-of-sequence token is added so the model learns to stop.
4. **RAG:** general health pages from MedQuAD are cut into ~150-word overlapping pieces that keep their source URL, and embedded with `multi-qa-MiniLM-L6-cos-v1`. At most 2 pages with a similarity of 0.55 or more go into the prompt. If nothing matches, the model gets no text and shows no source.
5. **Fine-tuning:** Mistral 7B v0.3 in 4-bit with LoRA (r = 16) on all attention and MLP projections, 1 epoch, learning rate 2e-4, using Unsloth. The loss is computed only on the doctor's answer. Half of the training examples go through the RAG search, so the model also sees prompts with NIH text.
6. **Evaluation:** four versions (base, base + RAG, fine-tuned, fine-tuned + RAG) answer the same 300 questions. Scores are ROUGE-L and BERTScore F1 against the real doctor's answer, with a 95% bootstrap range for each difference. We also count website phrases, loops, and answers that say to see a doctor.

## Results

### Data cleaning (full dataset)

| | v2 cleaning | v3 cleaning |
| --- | --- | --- |
| Conversations | 226,405 | 226,405 |
| Removed | 21,265 (9.4%) | 35,173 (**15.5%**) |
| Filler words cut from answers | 12.0% | **14.7%** |
| Answers that still have website phrases | 39.4% | **1.7%** |

See [`reports/cleaning_report.md`](reports/cleaning_report.md) and before/after examples in [`data/cleaning_examples.json`](data/cleaning_examples.json).

### Model scores

Four versions answered the same 300 questions. None of these questions were used for training or for choosing settings. Higher is better.

| Model | ROUGE-L | BERTScore F1 | Average words | Polite filler phrases | Says to see a doctor |
| --- | --- | --- | --- | --- | --- |
| Base Mistral 7B | 0.125 | 0.754 | 121 | 62% | 79% |
| Base + RAG | 0.105 | 0.724 | 98 | 53% | 67% |
| Fine-tuned | 0.137 | 0.775 | 51 | 0% | 45% |
| **Fine-tuned + RAG** | **0.139** | **0.777** | 50 | 0% | 42% |
| *Real doctors, for comparison* | | | 77 | 0% | 31% |

Is the difference real or luck? (95% bootstrap range over the 300 questions)

| Comparison | ROUGE-L | BERTScore F1 |
| --- | --- | --- |
| Fine-tuned vs base | +0.013 (+0.006 to +0.020), **better** | +0.021 (+0.017 to +0.024), **better** |
| Fine-tuned + RAG vs fine-tuned | +0.002 (-0.002 to +0.005), no clear difference | +0.002 (+0.000 to +0.004), very small |
| Base + RAG vs base | -0.019 (-0.025 to -0.014), worse | -0.030 (-0.038 to -0.022), worse |

What this means:

- Fine-tuning makes the answers closer to a real doctor's answer. The gain is small but it is not luck. Part of it comes from style: the answers are shorter and have no filler.
- RAG adds sources for 129 of the 300 questions, but almost nothing to the scores. Without fine-tuning it even hurts.
- Closer to the doctor does not mean safer. The fine-tuned model tells people to see a doctor less often than the base model. See [Limitations](#limitations).

Full numbers: [`reports/scores_v3.json`](reports/scores_v3.json). Real answers side by side: [`reports/model_report.md`](reports/model_report.md).

### What went wrong in v2

In the v2 run the fine-tuned model scored **lower** than the base model (BERTScore 0.747 vs 0.750, ROUGE-L 0.108 vs 0.115, 100 questions). Reading the answers showed why:

| Problem in v2 | Fix in v3 |
| --- | --- |
| 39% of the "clean" answers still had greetings or signatures, and the model learned to write them | New cleaning, 1.7% left |
| The model was also trained to write the patient's text | The loss covers only the doctor's answer |
| Answers went in loops ("You can also take... You can also take...") | Each model uses the generation setting that worked best on 60 validation questions |
| NIH text was only in the test, never in training, and often about rare genetic diseases | Half of the training questions go through the search, and only general health pages with a good match are used |
| 100 test questions, no check for luck | 300 test questions and bootstrap ranges |

v2 and v3 scores can't be compared directly, because the test questions and the ROUGE-L word splitting changed. Compare the rows inside one table.

### Versions

| | v1 | v2 | v3 |
| --- | --- | --- | --- |
| Cleaning | Extra spaces, cut at "Regards" | Drops polite sentences | Cuts polite phrases, keeps the medicine |
| Training data | 30 steps (~240 examples) | 5,000 examples | 5,000 examples, learns only from the doctor's answer |
| Test | None | 100 questions | 300 questions, with a check for luck |
| RAG | None | All of MedQuAD | General health pages, good matches only, also in training |
| Result | Not measured | Fine-tuned lost to the base model | Fine-tuned beats the base model |

Notebooks: [v1](notebooks/medbot_v1.ipynb), [v2](notebooks/medbot_v2.ipynb), [v3](notebooks/medbot_v3.ipynb).

## Limitations

- **Not safe for real use.** In the test, a patient wrote that they are allergic to NSAIDs. The fine-tuned model still suggested aceclofenac, which is an NSAID. The base model made the same kind of mistake with ibuprofen.
- The fine-tuned model says to see a doctor in 45% of its answers, the base model in 79%. It copies the real doctors in the data (31%).
- HealthCareMagic answers are written by online doctors with varying quality. The model learns their style and their mistakes.
- ROUGE-L and BERTScore measure similarity to one doctor's answer, not medical correctness. No clinician has reviewed the outputs.
- The search can still return a related but wrong page, for example "Rheumatoid Arthritis" for a question about a wrist tendon problem. 171 of the 300 questions had no good match.
- The cleaning leaves an odd scrap of text in some answers.

Next step: add a check for allergies and risky medicine, and have clinicians rate a sample of answers.

## Repository Structure

```
medbot_nlp/
  data/              dataset sources and links, cleaning examples (datasets download from Hugging Face)
  medbot/
    utils.py         parse, clean, filter, split, prompt, RAG search, scores and answer checks (no GPU)
  notebooks/
    medbot_v1.ipynb  first version: fine-tuning on raw dialogs
    medbot_v2.ipynb  cleaning, held-out test, RAG (the fine-tuned model lost)
    medbot_v3.ipynb  the fixed version: start here
  reports/           cleaning report, model report, raw scores
  scripts/
    build_notebook.py  builds medbot_v3.ipynb from medbot/utils.py
  tests/
    test_utils.py    tests for medbot/utils.py
  requirements.txt   packages for the local tests and notebook build
  _config.yml        GitHub Pages site settings
```

## Quick Start

1. Open [`notebooks/medbot_v3.ipynb`](notebooks/medbot_v3.ipynb) in Google Colab or Kaggle.
2. Choose a **T4 GPU** (Colab: Runtime > Change runtime type).
3. **Run all**. It took 2 hours and 6 minutes on a free Kaggle T4. Set `QUICK = True` for a short try.
4. Section 13 has `ask_medbot(...)` to try your own question.
5. At the end you get a zip with the LoRA adapter, the scores and all answers.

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
- [Mistral 7B](https://huggingface.co/mistralai/Mistral-7B-v0.3), [Unsloth](https://github.com/unslothai/unsloth), [PEFT / LoRA](https://github.com/huggingface/peft)
- [ROUGE](https://aclanthology.org/W04-1013/) and [BERTScore](https://arxiv.org/abs/1904.09675)
