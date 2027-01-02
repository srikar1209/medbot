# Cleaning Report

Run of `medbot.utils.clean_and_filter` on the full HealthCareMagic dataset (train + validation + test splits). Raw numbers: [`cleaning_report.json`](cleaning_report.json).

| | v2 cleaning | v3 cleaning |
| --- | --- | --- |
| Conversations | 226,405 | 226,405 |
| Kept | 205,140 | 191,232 |
| Removed | 21,265 (9.4%) | 35,173 (15.5%) |
| Filler words cut from answers | 12.0% | 14.7% |
| Kept answers that still have website phrases | 39.4% | 1.7% |

The last row comes from a separate word list ("thank", "welcome", "regards", "hope", "your concern" and so on), not from the cleaning code itself. Part of the 1.7% is normal text, like "if you wish to conceive".

## What went wrong in v2

v2 dropped whole sentences that looked polite. But in the real data the polite words are often glued to the medical part, or the signature is cut in two:

| Raw text | Left by v2 | Left by v3 |
| --- | --- | --- |
| `Hi..thanks for consulting in Health Care magic. It is probably a viral fever.` | the full greeting | `It is probably a viral fever.` |
| `HelloThanks for your query,based on the facts...` | `HelloThanks for your query,based on the facts...` | `Based on the facts...` |
| `...plan for an MRI scan. Regards, Dr. X, General & Family Physician` | `...MRI scan. X, General & Family Physician.` | `...MRI scan.` |
| `No. It is not dangerous.` | `It is not dangerous.` ("No." looked like a name) | `No. It is not dangerous.` |

The fine-tuned v2 model learned these phrases and wrote them in its own answers.

## Removal reasons (v3)

Each pair is dropped for the first rule it fails.

| Reason | Count |
| --- | --- |
| Answer too short (< 25 words after cleaning) | 13,298 |
| Contact details or self-promotion | 10,747 |
| Website phrases still in the answer after cleaning | 10,219 |
| Duplicate question | 480 |
| Too long (> 600 words) | 347 |
| Question too short (< 5 words) | 54 |
| Answer was only greetings or sign-off | 27 |
| Could not parse | 1 |

More examples: [`data/cleaning_examples.json`](../data/cleaning_examples.json).
