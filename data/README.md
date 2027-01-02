# Data

Nothing large is stored in git. The notebook downloads both datasets from Hugging Face.

| Dataset | Used for | Source |
| --- | --- | --- |
| HealthCareMagic (226,405 doctor-patient chats) | Fine-tuning and the held-out test set | [`lighteval/med_dialog`](https://huggingface.co/datasets/lighteval/med_dialog), config `healthcaremagic` |
| MedQuAD (NIH question-answer pairs with source URLs) | RAG retrieval and citations | [`lavita/MedQuAD`](https://huggingface.co/datasets/lavita/MedQuAD) |

## Committed files

- `cleaning_examples.json`: 5 real answers before and after `clean_answer`, for checking the cleaning by eye.
