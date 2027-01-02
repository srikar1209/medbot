"""Builds notebooks/medbot_v3.ipynb. The helper cell is copied from medbot/utils.py (the tested file).
Run from the repo root: python scripts/build_notebook.py"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
utils_src = (ROOT / "medbot" / "utils.py").read_text()

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# MedBot v3: find out why fine-tuning lost, fix it, and test again

In v2 the fine-tuned model scored **lower** than the normal Mistral 7B. Reading the answers showed four problems:

| Problem in v2 | Fix in v3 |
| --- | --- |
| 39% of the "clean" answers still had greetings or signatures, so the model learned to write them | New cleaning, under 2% left |
| The model was also trained to write the *patient's* text | It now learns only from the doctor's answer |
| Answers went in loops ("You can also take... You can also take...") | Generation settings are chosen on separate validation questions |
| RAG text appeared only in the test, never in training, and often came from pages about rare diseases | Half of the training examples have NIH text, only general health pages, only good matches |

The test is also bigger (300 questions, not 100) and shows if a difference is real or luck.

**Before you start:** use a T4 GPU, then Run all. It takes about 2 to 3 hours. Set `QUICK = True` for a 10 minute try.

> Educational project. Not medical advice."""))

cells.append(code("""%%capture
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"       # Kaggle gives two GPUs, we use one
!pip install unsloth
!pip install bert-score sentence-transformers"""))
cells.append(code("""import accelerate                               # must be loaded before unsloth, or the import can crash
from unsloth import FastLanguageModel"""))

cells.append(md("## 1. Settings"))
cells.append(code("""QUICK = False           # True = tiny run, only to check that everything works
N_TRAIN = 64 if QUICK else 5000      # training examples
N_VAL = 8 if QUICK else 60           # questions to choose the generation settings
N_TEST = 16 if QUICK else 300        # questions for the final score, used only once
MAX_SEQ = 1536          # max tokens per example
MAX_NEW_TOKENS = 256    # max length of a generated answer
MIN_SCORE = 0.55        # an NIH page must match at least this well (0 to 1)
MODEL_NAME = "unsloth/mistral-7b-v0.3-bnb-4bit"
SEED = 42

import json, time, random
import numpy as np, pandas as pd, torch
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE - switch runtime to T4 GPU!")"""))

cells.append(md("## 2. Helper functions\nSame code as `medbot/utils.py` in the repo, tested with `tests/test_utils.py`."))
cells.append(code(utils_src))

cells.append(md("""## 3. Load and clean the data
Raw answers often start with *"Hi, thanks for your query"* and end with *"Regards, Dr. X"*, glued to the medical text.
We cut those phrases, then drop low-quality pairs. **Every removal has a reason, and we count them.**"""))
cells.append(code("""from datasets import load_dataset, concatenate_datasets

raw = load_dataset("lighteval/med_dialog", "healthcaremagic")
allrows = concatenate_datasets([raw[s] for s in ["train", "validation", "test"]])
srcs = allrows["src"][:] if not QUICK else allrows["src"][:5000]

t0 = time.time()
pairs, cleaning_report = clean_and_filter(list(srcs))
print(f"Cleaned in {time.time()-t0:.0f}s")
print(json.dumps(cleaning_report, indent=2))
json.dump(cleaning_report, open("cleaning_report.json", "w"), indent=2)

for src in srcs[:3]:
    q, a_raw = parse_dialog(src)
    print("\\nBEFORE:", a_raw[:300], "\\nAFTER :", clean_answer(a_raw)[:300])"""))

cells.append(md("## 4. Split: test questions are never used for training or for choosing settings"))
cells.append(code("""train_pairs, val_pairs, test_pairs = split(pairs, n_test=N_TEST, n_val=N_VAL, n_train=N_TRAIN, seed=SEED)
print(f"train={len(train_pairs)}  validation={len(val_pairs)}  test={len(test_pairs)}")
pd.DataFrame(test_pairs).to_csv("test_set.csv", index=False)"""))

cells.append(md("""## 5. RAG: find matching NIH pages (MedQuAD)
We keep the general health pages, cut them into ~150-word pieces that keep their **source URL**, and look for the
closest pieces to each question. If nothing matches well, the model gets no text. No source is better than a wrong source."""))
cells.append(code("""from sentence_transformers import SentenceTransformer

mq = load_dataset("lavita/MedQuAD", split="train")
chunks = chunk_documents(everyday_topics(mq))
pages = len({c["url"] for c in chunks})
print(f"MedQuAD rows: {len(mq)} | pieces of general health pages: {len(chunks)} | pages: {pages}")

embedder = SentenceTransformer("multi-qa-MiniLM-L6-cos-v1", device="cuda")      # trained to match questions with answers
chunk_vecs = embedder.encode([c["text"] for c in chunks], batch_size=256, normalize_embeddings=True)

def retrieve(questions, k=2, max_words=110):
    vecs = embedder.encode(questions, batch_size=256, normalize_embeddings=True)
    out = []
    for v in vecs:
        found = pick_passages([(chunks[i], s) for i, s in top_k(v, chunk_vecs, 10)], k=k, min_score=MIN_SCORE)
        out.append([{**c, "text": " ".join(c["text"].split()[:max_words])} for c in found])
    return out

test_ctx = retrieve([p["question"] for p in test_pairs])
has_source = [bool(c) for c in test_ctx]
print(f"Test questions with a matching NIH page: {sum(has_source)} of {len(test_ctx)}")
for p, ctx in list(zip(test_pairs, test_ctx))[:8]:
    print("\\nQ:", p["question"][:160])
    for c in ctx: print(f"   {c['score']}  {c['topic']}  {c['url']}")"""))

cells.append(md("## 6. Load Mistral 7B in 4-bit"))
cells.append(code("""model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME, max_seq_length=MAX_SEQ, dtype=None, load_in_4bit=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
print("Loaded. GPU memory used: %.1f GB" % (torch.cuda.memory_allocated() / 1e9))"""))

cells.append(md("""## 7. Answer and score functions
* **ROUGE-L** (0 to 1): shared words with the real doctor's answer
* **BERTScore F1** (0 to 1): shared *meaning* with the real doctor's answer, even if the words differ
* **Checks:** website phrases, loops, and if the answer says when to see a doctor"""))
cells.append(code("""from bert_score import BERTScorer
scorer = BERTScorer(lang="en", model_type="distilbert-base-uncased", device="cuda")

def generate_answers(model, prompts, settings=None, batch_size=8):
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side, tokenizer.truncation_side = "left", "left"   # never cut the end of the prompt ("### Doctor")
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))   # similar lengths together = faster
    outs = [None] * len(prompts)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                        max_length=MAX_SEQ - MAX_NEW_TOKENS).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id, **(settings or {}))
        for i, row in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
            text = tokenizer.decode(row, skip_special_tokens=True).split("###")[0]
            outs[i] = finish(" ".join(text.split()))
    return outs

def score(answers, refs):
    rouge = [rouge_l(a, r) for a, r in zip(answers, refs)]
    bert = scorer.score([a or "." for a in answers], refs)[2].tolist()
    return rouge, bert

# Three ways to write an answer. Every model uses the one that works best for it on the VALIDATION questions.
OPTIONS = {"plain": {}, "repetition_penalty 1.1": {"repetition_penalty": 1.1}, "no repeated 5 words": {"no_repeat_ngram_size": 5}}

def choose_settings(model, name):
    prompts, refs = [build_prompt(p["question"]) for p in val_pairs], [p["answer"] for p in val_pairs]
    table = {}
    for label, s in OPTIONS.items():
        ans = generate_answers(model, prompts, s)
        rouge, bert = score(ans, refs)
        table[label] = np.mean(rouge) + np.mean(bert)
        print(f"  {name} | {label}: ROUGE-L {np.mean(rouge):.4f}, BERTScore {np.mean(bert):.4f}, loops {answer_checks(ans)['loops_%']}%")
    best = max(table, key=table.get)
    print(f"  -> {name} uses: {best}")
    return best

refs = [p["answer"] for p in test_pairs]
prompts_plain = [build_prompt(p["question"]) for p in test_pairs]
prompts_rag = [build_prompt(p["question"], context=c) for p, c in zip(test_pairs, test_ctx)]
answers, scores, results, used = {}, {}, [], {}

def evaluate(name, model, prompts, label):
    t0 = time.time()
    answers[name] = generate_answers(model, prompts, OPTIONS[label])
    scores[name] = score(answers[name], refs)
    res = {"model": name, "rouge_l": round(float(np.mean(scores[name][0])), 4), "bertscore_f1": round(float(np.mean(scores[name][1])), 4),
           "avg_words": round(float(np.mean([len(a.split()) for a in answers[name]])), 1), **answer_checks(answers[name]), "settings": label}
    results.append(res)
    print("RESULT", json.dumps(res), f"({time.time()-t0:.0f}s)")"""))

cells.append(md("## 8. BEFORE: the normal Mistral 7B"))
cells.append(code("""used["base"] = choose_settings(model, "Base")
evaluate("Base Mistral 7B", model, prompts_plain, used["base"])
evaluate("Base + RAG", model, prompts_rag, used["base"])"""))

cells.append(md("""## 9. Fine-tune with LoRA (1 epoch over the training set)
**4-bit** = the model's numbers are stored small, so 7B fits on a 16 GB GPU.
**LoRA** = we freeze the model and train small extra layers (about 0.6% of the parameters).
**Labels** = `-100` means "do not learn from this word". The patient's text gets -100, so the model learns only from the doctor."""))
cells.append(code("""from datasets import Dataset
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16, lora_dropout=0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=SEED)
FastLanguageModel.for_training(model)
tokenizer.padding_side = "right"
model.print_trainable_parameters()

# Every second training example gets NIH text (if a page matches), so the model knows that format
half = [p["question"] for p in train_pairs[::2]]
train_ctx = [None] * len(train_pairs)
train_ctx[::2] = retrieve(half)

def to_features(pair, ctx):
    prompt = build_prompt(pair["question"], context=ctx)
    p_ids = tokenizer(prompt)["input_ids"]
    ids = tokenizer(prompt + pair["answer"])["input_ids"]
    if ids[:len(p_ids)] != p_ids:                     # the two parts were joined in an unusual way
        ids = p_ids + tokenizer(pair["answer"], add_special_tokens=False)["input_ids"]
    ids = ids + [tokenizer.eos_token_id]              # end sign: teaches the model to STOP
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(p_ids) + ids[len(p_ids):]}

features = [to_features(p, c) for p, c in zip(train_pairs, train_ctx)]
features = [f for f in features if len(f["input_ids"]) <= MAX_SEQ]
ex = features[0]
print(f"{len(features)} training examples, {sum(bool(c) for c in train_ctx)} with NIH text")
print("The model learns to write only this part:", tokenizer.decode([t for t in ex["labels"] if t != -100])[:300])

args = TrainingArguments(
    output_dir="outputs", per_device_train_batch_size=2, gradient_accumulation_steps=4, num_train_epochs=1,
    learning_rate=2e-4, warmup_steps=2 if QUICK else 20, weight_decay=0.01, lr_scheduler_type="cosine",
    fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(), logging_steps=25,
    optim="adamw_8bit", seed=SEED, report_to="none", save_strategy="no", remove_unused_columns=False)
trainer = Trainer(model=model, args=args, train_dataset=Dataset.from_list(features),
                  data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100))
t0 = time.time()
stats = trainer.train()
train_minutes = round((time.time() - t0) / 60, 1)
print(f"Training done in {train_minutes} min. Average loss: {stats.training_loss:.3f}")
log = pd.DataFrame(trainer.state.log_history); log.to_csv("training_log.csv", index=False)
print("Loss:", [round(x, 3) for x in log["loss"].dropna().tolist()])"""))

cells.append(md("## 10. AFTER: the fine-tuned model on the same questions"))
cells.append(code("""used["finetuned"] = choose_settings(model, "Fine-tuned")
evaluate("Fine-tuned", model, prompts_plain, used["finetuned"])
evaluate("Fine-tuned + RAG", model, prompts_rag, used["finetuned"])"""))

cells.append(md("""## 11. Results: is the difference real or luck?
For every question we compare the two models. Then we draw the questions again 5,000 times (bootstrap) to see how much the
average can move by luck. If the whole range is above 0 or below 0, the difference is probably real.

The reference is **one real doctor's answer**, so the scores mean "how close to that doctor", not "how correct"."""))
cells.append(code("""table = pd.DataFrame(results)
print(table.to_string(index=False))

compare = []
def versus(new, old):
    for metric, j in [("ROUGE-L", 0), ("BERTScore F1", 1)]:
        avg, low, high = difference(scores[new][j], scores[old][j])
        verdict = "better" if low > 0 else "worse" if high < 0 else "no clear difference"
        compare.append({"new": new, "old": old, "metric": metric, "change": round(avg, 4), "low": round(low, 4), "high": round(high, 4), "verdict": verdict})
        print(f"{new} vs {old} | {metric}: {avg:+.4f} (range {low:+.4f} to {high:+.4f}) -> {verdict}")
versus("Fine-tuned", "Base Mistral 7B")
versus("Base + RAG", "Base Mistral 7B")
versus("Fine-tuned + RAG", "Fine-tuned")
versus("Fine-tuned + RAG", "Base Mistral 7B")

summary = {"cleaning": cleaning_report, "n_train": len(features), "n_val": len(val_pairs), "n_test": len(test_pairs),
           "train_minutes": train_minutes, "train_loss": round(stats.training_loss, 4), "rag_pieces": len(chunks), "rag_pages": pages,
           "test_questions_with_source": int(sum(has_source)), "results": results, "compare": compare}
json.dump(summary, open("results.json", "w"), indent=2)
print("SUMMARY_JSON", json.dumps(summary))

ex = pd.DataFrame({"question": [p["question"] for p in test_pairs], "doctor": refs, **answers,
                   "rag_sources": [" | ".join(c["url"] or "" for c in r) for r in test_ctx]})
for name in scores:
    ex[f"rouge_l: {name}"], ex[f"bertscore: {name}"] = scores[name]
ex.to_csv("examples.csv", index=False)"""))

cells.append(md("## 12. Read real answers\nNumbers are not enough. In v2, reading the answers is what showed the problem."))
cells.append(code("""for i in range(min(12, len(ex))):
    print("=" * 100, "\\nPATIENT:", ex.question[i][:600], "\\n\\n[REAL DOCTOR]", ex.doctor[i][:700])
    for name in answers:
        print(f"\\n[{name.upper()}]", ex[name][i][:900])
    print("\\nSOURCES:", ex.rag_sources[i] or "none")"""))

cells.append(md("## 13. Try it yourself"))
cells.append(code("""def ask_medbot(question, use_rag=True):
    ctx = retrieve([question])[0] if use_rag else None
    print("\\nPATIENT:", question, "\\n\\nMEDBOT:", generate_answers(model, [build_prompt(question, context=ctx)], OPTIONS[used["finetuned"]])[0])
    for i, c in enumerate(ctx or [], 1):
        print(f"  [{i}] {c['topic']} - {c['url']}")
    print("(Educational demo, not medical advice.)")

ask_medbot("I wake up every morning for the past 90 days with watery eyes, runny nose, a cough and sore throat. "
           "I tried several OTC medications with little relief. What can I try?")
ask_medbot("My 7 month old baby keeps rubbing her eyes and has a mild rash on her face. Should I worry?")"""))

cells.append(md("## 14. Save everything"))
cells.append(code("""model.save_pretrained("medbot_lora")
tokenizer.save_pretrained("medbot_lora")
!zip -qr medbot_v3_outputs.zip medbot_lora results.json examples.csv cleaning_report.json test_set.csv training_log.csv
try:
    from google.colab import files
    files.download("medbot_v3_outputs.zip")
except Exception:
    print("Saved medbot_v3_outputs.zip")"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
    "kernelspec": {"display_name": "Python 3", "name": "python3"}})
nbf.write(nb, ROOT / "notebooks" / "medbot_v3.ipynb")
print(f"Wrote notebooks/medbot_v3.ipynb with {len(cells)} cells")
