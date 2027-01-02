# Model Report (v3)

Run of [`notebooks/medbot_v3.ipynb`](../notebooks/medbot_v3.ipynb) on a free Kaggle T4, 2 January 2027. Raw numbers: [`scores_v3.json`](scores_v3.json). The score tables are in the [README](../README.md#model-scores).

- Training: 5,000 examples, 1 epoch, 625 steps, 77.6 minutes. 1,075 examples had NIH text in the prompt.
- RAG: 14,198 pieces from 1,706 general health pages. 129 of the 300 test questions had a good match.

## How the generation setting was chosen

The setting was picked on 60 validation questions, separately for each model, and then used once on the test.

| Model | Setting | ROUGE-L | BERTScore F1 | Answers with loops |
| --- | --- | --- | --- | --- |
| Base | plain | 0.116 | 0.750 | 22% |
| Base | repetition penalty 1.1 | 0.114 | 0.750 | 8% |
| Base | **no repeated 5 words** | 0.119 | 0.752 | 5% |
| Fine-tuned | plain | 0.117 | 0.749 | 50% |
| Fine-tuned | **repetition penalty 1.1** | 0.134 | 0.774 | 2% |
| Fine-tuned | no repeated 5 words | 0.130 | 0.765 | 2% |

This step matters: with the plain setting, half of the fine-tuned answers went in loops, and the model was no better than the base.

## Answers side by side

These are 3 of the first 12 test questions, shortened. They were picked to show a good answer, a source, and a dangerous mistake.

**1. A good short answer.** A patient gets a rash after bread, champagne and dairy.

> **Real doctor:** There can be allergies to gluten or dairy products. It is called urticaria. It is best to avoid such foods. [...] Consult dermatologist.
>
> **Base:** Dear patient, I am sorry to hear about your problem. It sounds like you may have an allergy to wheat or dairy. [...] You should see a doctor in-person to confirm the diagnosis and get treatment.
>
> **Fine-tuned:** It seems you have some kind of allergy to these food items. You should avoid these food items for sometime and then try them again. If you still get symptoms then you need to consult an allergist and get tested for specific antibodies against these food items.

**2. With a source.** A 15-year-old has a fast heartbeat for a few seconds at a time.

> **Real doctor:** [...] It is your anxiety behind your symptoms. [...]
>
> **Fine-tuned + RAG:** Your symptoms could be related to anemia, thyroid gland dysfunction, electrolyte imbalance, cardiac arrhythmias, etc. So, I would recommend consulting with your pediatrician for a physical exam and some tests: complete blood count for anemia, thyroid hormone levels, ECG for possible cardiac arrhythmias.
>
> Sources: NHLBI "Heart Palpitations", NHLBI "Heart Disease in Women"

**3. A dangerous mistake.** A patient with back pain writes: "I m allergic to nsaids and aspirin."

> **Base:** [...] you can try using a heating pad or taking over-the-counter pain relievers such as **ibuprofen** or acetaminophen. [...]
>
> **Fine-tuned:** [...] You can take analgesics like paracetamol or **aceclofenac** for pain relief. [...]

Ibuprofen and aceclofenac are both NSAIDs. Both models ignored the allergy. This is why MedBot must not be used for real advice, whatever the scores say.
