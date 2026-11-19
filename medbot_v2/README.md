# MedBot v2

Fine-tunes Mistral 7B (4-bit + LoRA) on cleaned HealthCareMagic doctor-patient chats,
measures it on a held-out test set, and adds RAG over NIH health documents with source links.

> Educational project. Not medical advice.

## What's new vs v1

| v1 | v2 |
| --- | --- |
| Only removed extra spaces and cut at "Regards" | Fixes glued sentences, removes greetings, thank-yous, "I understand your concern", sign-offs, doctor names |
| Kept every record | Drops low-quality pairs, **with a reason for each** |
| Trained on train + test + validation together | **100 test questions held out**, never trained on |
| 30 steps (~240 examples) | 1 full epoch over 5,000 examples |
| No end token | EOS added, so the model learns to stop |
| No evaluation | Base vs fine-tuned vs fine-tuned + RAG, on ROUGE-L and BERTScore |
| No RAG | RAG over MedQuAD (NIH) with source URLs |

## Cleaning results (real, run on the full dataset)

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

Example: *"FATTY LIVERHi and welcome to Healthcaremagic. Thank you for your query. I am Dr. Rommstein,
I understand your concerns... Kindly regards. Wish you a good health. DR. Ivan Rommstein"*
becomes *"FATTY LIVER. This is possible fatty liver. It can help to avoid drinking..."*
(see `cleaning_examples.json`).

## Run it

1. Open `medbot_v2.ipynb` in Google Colab
2. Runtime → Change runtime type → **T4 GPU**
3. Runtime → **Run all** (about 1 to 1.5 hours)
4. Section 12 prints your resume bullets with your real numbers
5. A zip with the LoRA adapter, results, and examples downloads at the end

## Files

| File | What it does |
| --- | --- |
| `medbot_v2.ipynb` | The full Colab notebook |
| `medbot_utils.py` | Cleaning, filtering, split, prompt, chunking, ROUGE-L (no GPU) |
| `test_utils.py` | Tests for the helpers |
| `build_notebook.py` | Builds the notebook from `medbot_utils.py` |
| `cleaning_report_local.json` | The real cleaning numbers above |
| `cleaning_examples.json` | Before/after cleaning examples |
