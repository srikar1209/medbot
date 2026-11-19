"""Builds notebooks/medbot_v2.ipynb. The helper cell is copied from medbot/utils.py (the tested file).
Run from the repo root: python scripts/build_notebook.py"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
utils_src = (ROOT / "medbot" / "utils.py").read_text()

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# MedBot v2: fine-tuning Mistral 7B on doctor-patient chats, measured properly

**What this notebook does (about 1 to 1.5 hours on a free Colab T4 GPU):**

1. Load HealthCareMagic doctor-patient conversations
2. **Clean and filter** them, and count exactly what was removed and why
3. Keep **100 questions as a test set** the model never sees in training
4. Test the **base model** on those 100 questions (the "before")
5. **Fine-tune** with 4-bit + LoRA on 5,000 clean examples
6. Test the **fine-tuned model** on the same 100 questions (the "after")
7. Add **RAG** over NIH health documents (MedQuAD) and test again, with source links
8. Print a results table and save everything

**Before you start:** Runtime → Change runtime type → **T4 GPU**. Then Runtime → Run all.

> Educational project. Not medical advice."""))

cells.append(code("""%%capture
!pip install unsloth
!pip install rouge-score bert-score sentence-transformers"""))

cells.append(md("## 1. Settings"))
cells.append(code("""N_TRAIN = 5000          # training examples (lower to 2000 if you are short on time)
N_TEST = 100            # held-out test questions
MAX_SEQ = 1024          # max tokens per example
MAX_NEW_TOKENS = 200    # max length of a generated answer
MODEL_NAME = "unsloth/mistral-7b-v0.3-bnb-4bit"
SEED = 42

import json, time, random
import numpy as np, pandas as pd, torch
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - switch runtime to T4 GPU!")"""))

cells.append(md("## 2. Helper functions\nSame code as `medbot/utils.py` in the repo, tested locally with `tests/test_utils.py`."))
cells.append(code(utils_src))

cells.append(md("""## 3. Load and clean the data
Raw HealthCareMagic answers often start with *"Hi, thanks for your query"* and end with *"Regards, Dr. X"*.
We remove that, then drop low-quality pairs. **Every removal has a reason, and we count them.**"""))
cells.append(code("""from datasets import load_dataset, concatenate_datasets

raw = load_dataset("lighteval/med_dialog", "healthcaremagic")
allrows = concatenate_datasets([raw[s] for s in raw.keys()])
print(raw)
print("\\nRAW EXAMPLE:\\n", allrows[0]["src"][:600])

t0 = time.time()
pairs, cleaning_report = clean_and_filter(allrows["src"])
print(f"\\nCleaned in {time.time()-t0:.0f}s")
print(json.dumps(cleaning_report, indent=2))
json.dump(cleaning_report, open("cleaning_report.json", "w"), indent=2)"""))

cells.append(code("""# Before vs after cleaning, for one example
q, a_raw = parse_dialog(allrows[0]["src"])
print("BEFORE:", a_raw[:400], "\\n")
print("AFTER :", clean_answer(a_raw)[:400])"""))

cells.append(md("## 4. Split: test questions are never used for training"))
cells.append(code("""train_pairs, test_pairs = split(pairs, n_test=N_TEST, n_train=N_TRAIN, seed=SEED)
print(f"train={len(train_pairs)}  test={len(test_pairs)}")
pd.DataFrame(test_pairs).to_csv("test_set.csv", index=False)
print("\\nTEST EXAMPLE\\nPatient:", test_pairs[0]["question"][:300], "\\nDoctor :", test_pairs[0]["answer"][:300])"""))

cells.append(md("## 5. Load Mistral 7B in 4-bit"))
cells.append(code("""from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME, max_seq_length=MAX_SEQ, dtype=None, load_in_4bit=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
print("Loaded. GPU memory used: %.1f GB" % (torch.cuda.memory_allocated() / 1e9))"""))

cells.append(md("""## 6. Answer + score functions
* **ROUGE-L** (0 to 1): word overlap with the real doctor's answer
* **BERTScore F1** (0 to 1): *meaning* similarity with the real doctor's answer, even if words differ"""))
cells.append(code("""from bert_score import score as bertscore

def generate_answers(model, prompts, batch_size=8):
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"                 # needed for batched generation
    outs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                        max_length=MAX_SEQ - MAX_NEW_TOKENS).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            text = tokenizer.decode(row, skip_special_tokens=True)
            outs.append(text.split("###")[0].strip())   # stop if the model starts a new section
        print(f"  {min(i + batch_size, len(prompts))}/{len(prompts)}", end="\\r")
    return outs

def evaluate(name, answers, refs):
    P, R, F = bertscore(answers, refs, lang="en", model_type="distilbert-base-uncased", verbose=False)
    res = {"model": name,
           "rouge_l": round(float(np.mean([rouge_l(a, r) for a, r in zip(answers, refs)])), 4),
           "bertscore_f1": round(float(F.mean()), 4),
           "avg_words": round(float(np.mean([len(a.split()) for a in answers])), 1),
           "empty_answers": int(sum(1 for a in answers if not a.strip()))}
    print(res)
    return res

refs = [p["answer"] for p in test_pairs]
test_prompts = [build_prompt(p["question"]) for p in test_pairs]
results, answers_by_model = [], {}"""))

cells.append(md("## 7. BEFORE: test the base model"))
cells.append(code("""t0 = time.time()
answers_by_model["base"] = generate_answers(model, test_prompts)
results.append(evaluate("Base Mistral 7B", answers_by_model["base"], refs))
print(f"({time.time()-t0:.0f}s)")"""))

cells.append(md("""## 8. Fine-tune with LoRA (1 epoch over the training set)
**4-bit** = the model's numbers are stored small, so 7B fits on a 16 GB GPU.
**LoRA** = we freeze the model and train small extra layers (about 0.6% of the parameters)."""))
cells.append(code("""from datasets import Dataset
from transformers import TrainingArguments
from trl import SFTTrainer

model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=SEED)
FastLanguageModel.for_training(model)
tokenizer.padding_side = "right"
model.print_trainable_parameters()

# EOS at the end teaches the model to STOP after the answer
train_ds = Dataset.from_list([{"text": build_prompt(p["question"], p["answer"]) + tokenizer.eos_token}
                              for p in train_pairs])

common = dict(per_device_train_batch_size=2, gradient_accumulation_steps=4, warmup_steps=10,
              num_train_epochs=1, learning_rate=2e-4, weight_decay=0.01, lr_scheduler_type="cosine",
              fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(),
              logging_steps=25, optim="adamw_8bit", seed=SEED, output_dir="outputs", report_to="none")
try:                                   # newer trl versions
    from trl import SFTConfig
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=train_ds,
                         args=SFTConfig(dataset_text_field="text", max_length=MAX_SEQ, **common))
except TypeError:                      # older trl versions
    trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=train_ds,
                         dataset_text_field="text", max_seq_length=MAX_SEQ,
                         args=TrainingArguments(**common))

t0 = time.time()
stats = trainer.train()
train_minutes = round((time.time() - t0) / 60, 1)
print(f"Training done in {train_minutes} min. Final loss: {stats.training_loss:.3f}")
pd.DataFrame(trainer.state.log_history).to_csv("training_log.csv", index=False)"""))

cells.append(md("## 9. AFTER: test the fine-tuned model on the same 100 questions"))
cells.append(code("""answers_by_model["finetuned"] = generate_answers(model, test_prompts)
results.append(evaluate("Fine-tuned (LoRA)", answers_by_model["finetuned"], refs))"""))

cells.append(md("""## 10. RAG over NIH health documents (MedQuAD)
Each answer is cut into ~150-word chunks that keep their **source URL**. For each test question we find
the 3 closest chunks (embeddings + cosine similarity) and give them to the model as reference."""))
cells.append(code("""from sentence_transformers import SentenceTransformer

mq = load_dataset("lavita/MedQuAD", split="train")
docs = [r for r in mq if r["answer"]]
chunks = chunk_documents(docs)
print(f"MedQuAD rows: {len(mq)} | with an answer: {len(docs)} | chunks: {len(chunks)} | "
      f"unique source documents: {len({c['url'] for c in chunks})}")

embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")
t0 = time.time()
chunk_vecs = embedder.encode([c["text"] for c in chunks], batch_size=256, normalize_embeddings=True,
                             show_progress_bar=True)
print(f"Embedded {len(chunks)} chunks in {time.time()-t0:.0f}s")

def retrieve(question, k=3, max_words=110):
    qv = embedder.encode([question], normalize_embeddings=True)[0]
    hits = top_k(qv, chunk_vecs, k)
    out = []
    for i, s in hits:
        c = dict(chunks[i]); c["score"] = round(s, 3)
        c["text"] = " ".join(c["text"].split()[:max_words])     # keep prompt under the token limit
        out.append(c)
    return out

retrieved = [retrieve(p["question"]) for p in test_pairs]
print("\\nEXAMPLE\\nQ:", test_pairs[0]["question"][:200])
for c in retrieved[0]:
    print(f"  {c['score']}  {c['topic']}  {c['url']}")"""))
cells.append(code("""rag_prompts = [build_prompt(p["question"], context=ctx) for p, ctx in zip(test_pairs, retrieved)]
answers_by_model["finetuned_rag"] = generate_answers(model, rag_prompts)
results.append(evaluate("Fine-tuned + RAG", answers_by_model["finetuned_rag"], refs))"""))

cells.append(md("""## 11. Results
Note: the reference is the **real doctor's answer**, so these scores measure *"how close to the doctor"*.
RAG adds NIH facts the doctor may not have written, so its score can go down even when answers are more
grounded. That's why we also look at examples by eye."""))
cells.append(code("""table = pd.DataFrame(results)
base = table.iloc[0]
for col in ["rouge_l", "bertscore_f1"]:
    table[f"{col}_change_vs_base_%"] = ((table[col] - base[col]) / base[col] * 100).round(1)
display(table)
summary = {"cleaning": cleaning_report, "n_train": len(train_pairs), "n_test": len(test_pairs),
           "train_minutes": train_minutes, "final_train_loss": round(stats.training_loss, 4),
           "rag_chunks": len(chunks), "rag_source_docs": len({c['url'] for c in chunks}),
           "results": table.to_dict("records")}
json.dump(summary, open("results.json", "w"), indent=2)

ex = pd.DataFrame({"question": [p["question"] for p in test_pairs], "doctor": refs,
                   "base": answers_by_model["base"], "finetuned": answers_by_model["finetuned"],
                   "finetuned_rag": answers_by_model["finetuned_rag"],
                   "rag_sources": [" | ".join(c["url"] or "" for c in r) for r in retrieved]})
ex.to_csv("examples.csv", index=False)
for i in range(3):
    print("=" * 100, "\\nPATIENT:", ex.question[i][:300])
    for col in ["doctor", "base", "finetuned", "finetuned_rag"]:
        print(f"\\n[{col.upper()}] {ex[col][i][:400]}")
    print("\\nSOURCES:", ex.rag_sources[i])"""))

cells.append(md("## 12. Your real numbers for the resume"))
cells.append(code("""ft = table[table.model == "Fine-tuned (LoRA)"].iloc[0]
rg = table[table.model == "Fine-tuned + RAG"].iloc[0]
print(f\"\"\"- Cleaned {cleaning_report['total']:,} HealthCareMagic doctor-patient dialogs, removing {cleaning_report['removed_pct']}% \
(short, duplicate, promotional, or over-length pairs) and stripping greetings and sign-offs.
- Fine-tuned Mistral 7B (4-bit, LoRA) on {len(train_pairs):,} examples in {train_minutes} min on a T4; \
on a {len(test_pairs)}-question held-out set, BERTScore F1 went {base.bertscore_f1:.3f} -> {ft.bertscore_f1:.3f} \
({ft['bertscore_f1_change_vs_base_%']:+.1f}%) and ROUGE-L {base.rouge_l:.3f} -> {ft.rouge_l:.3f} ({ft['rouge_l_change_vs_base_%']:+.1f}%).
- Added RAG over {summary['rag_chunks']:,} chunks from {summary['rag_source_docs']:,} NIH (MedQuAD) documents, \
returning source links with each answer.\"\"\")"""))

cells.append(md("## 13. Try it yourself"))
cells.append(code("""def ask_medbot(question, use_rag=True):
    ctx = retrieve(question) if use_rag else None
    answer = generate_answers(model, [build_prompt(question, context=ctx)], batch_size=1)[0]
    print("\\nMEDBOT:", answer)
    if ctx:
        print("\\nSources:"); [print(f"  [{i}] {c['topic']} - {c['url']}") for i, c in enumerate(ctx, 1)]
    print("\\n(Educational demo, not medical advice.)")

ask_medbot("I wake up every morning for the past 90 days with watery eyes, runny nose, a cough and sore throat. "
           "I tried several OTC medications with little relief. What can I try?")"""))

cells.append(md("## 14. Save everything"))
cells.append(code("""model.save_pretrained("medbot_lora")
tokenizer.save_pretrained("medbot_lora")
!zip -qr medbot_v2_outputs.zip medbot_lora results.json examples.csv cleaning_report.json test_set.csv training_log.csv
from google.colab import files
files.download("medbot_v2_outputs.zip")"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
    "kernelspec": {"display_name": "Python 3", "name": "python3"}})
nbf.write(nb, ROOT / "notebooks" / "medbot_v2.ipynb")
print(f"Wrote notebooks/medbot_v2.ipynb with {len(cells)} cells")
