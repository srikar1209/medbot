# Data

Nothing large is stored in git. The notebooks download both datasets from Hugging Face.

| Dataset | Used for | Source |
| --- | --- | --- |
| HealthCareMagic (226,405 doctor-patient chats) | Fine-tuning and the held-out test set | [`lighteval/med_dialog`](https://huggingface.co/datasets/lighteval/med_dialog), config `healthcaremagic` |
| MedQuAD (NIH question-answer pairs with source URLs) | RAG retrieval and citations | [`lavita/MedQuAD`](https://huggingface.co/datasets/lavita/MedQuAD) |

A copy of the v1 dataset is also kept [here (OneDrive)](https://mahindraecolecentrale-my.sharepoint.com/:f:/g/personal/se21ucse218_mahindrauniversity_edu_in/EpHXevgfI-FAqfH0guQVpTYBKXR-mDhMjdc9272hZNDstg?e=LqnWV6).

## Committed files

- `cleaning_examples.json`: 5 real answers before and after `clean_answer`, for checking the cleaning by eye.
