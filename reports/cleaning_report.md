# Cleaning Report

Run of `medbot.utils.clean_and_filter` on the full HealthCareMagic dataset (train + validation + test splits). Raw numbers: [`cleaning_report.json`](cleaning_report.json).

| | |
| --- | --- |
| Conversations | 226,405 |
| Kept | 205,140 |
| Removed | 21,265 (9.4%) |
| Boilerplate words stripped from kept answers | 12.0% |

## Removal reasons

Each pair is dropped for the first rule it fails.

| Reason | Count |
| --- | --- |
| Answer too short (< 25 words after cleaning) | 12,617 |
| Contact details or self-promotion | 7,154 |
| Duplicate question | 538 |
| Answer was only greetings or sign-off | 459 |
| Too long for the 1024-token limit (> 600 words) | 443 |
| Question too short (< 5 words) | 53 |
| Could not parse | 1 |

## What the cleaning removes

Greetings ("Hi, thanks for your query"), "I have gone through your question", "I understand your concern", sign-offs ("Hope this helps. Regards"), and doctor names. It also fixes glued sentences such as `LIVERHi` and `advice.As`.

Example:

> **Before:** FATTY LIVERHi and welcome to Healthcaremagic. Thank you for your query. I am Dr. Rommstein, I understand your concerns... Kindly regards. Wish you a good health. DR. Ivan Rommstein
>
> **After:** FATTY LIVER. This is possible fatty liver. It can help to avoid drinking...

More examples: [`data/cleaning_examples.json`](../data/cleaning_examples.json).
