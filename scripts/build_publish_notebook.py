"""Builds notebooks/publish_model.ipynb: put the trained model on Hugging Face, also as one small file for Ollama.
Run from the repo root: python scripts/build_publish_notebook.py"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [md("""# Publish MedBot

Takes the LoRA weights made by `medbot.ipynb` and puts them on Hugging Face in two forms:

1. **LoRA** (about 120 MB): for a server with a GPU
2. **GGUF, 4-bit** (about 4 GB, one file): for a normal laptop, with Ollama

**Before you start (Kaggle):** no GPU needed. Turn the internet on, add the output of `medbot.ipynb` as input, and save a Hugging Face *write* token as a Kaggle secret with the name `HF_TOKEN`."""),
code("""import glob, json, os, re, shutil, subprocess, sys, tarfile, urllib.request, zipfile
from pathlib import Path

USER = "srikar1209"
LORA_REPO, GGUF_REPO = f"{USER}/medbot-mistral-7b-lora", f"{USER}/medbot-mistral-7b-gguf"
BASE = os.environ.get("MEDBOT_BASE", "unsloth/mistral-7b-v0.3")      # the same Mistral, not compressed
WORK = Path(os.environ.get("MEDBOT_WORK", "/tmp/medbot")); WORK.mkdir(parents=True, exist_ok=True)
UPLOAD = os.environ.get("MEDBOT_UPLOAD", "1") == "1"

def run(*cmd, **kw):
    print("$", " ".join(map(str, cmd))[:200])
    subprocess.run(list(map(str, cmd)), check=True, **kw)

run(sys.executable, "-m", "pip", "install", "-q", "-U", "peft", "huggingface_hub")
free = shutil.disk_usage(WORK).free / 1e9
print(f"free disk: {free:.0f} GB, CPUs: {os.cpu_count()}")"""),
md("## 1. Find the LoRA weights"),
code("""found = sorted(glob.glob(os.environ.get("MEDBOT_INPUT", "/kaggle/input") + "/**/medbot_lora/adapter_config.json", recursive=True))
if not found:
    zips = glob.glob("/kaggle/input/**/*outputs.zip", recursive=True)
    assert zips, "add the output of medbot.ipynb as input first"
    zipfile.ZipFile(zips[0]).extractall(WORK / "zip"); found = sorted(glob.glob(str(WORK / "zip/**/adapter_config.json"), recursive=True))
src = Path(found[0]).parent
lora = WORK / "lora"; shutil.rmtree(lora, ignore_errors=True); shutil.copytree(src, lora)
(lora / "README.md").unlink(missing_ok=True)
cfg = json.loads((lora / "adapter_config.json").read_text())
print(src, "| r =", cfg["r"], "| base:", cfg["base_model_name_or_path"])
for f in sorted(lora.iterdir()): print(f"  {f.stat().st_size / 1e6:8.2f} MB  {f.name}")"""),
md("## 2. Add the LoRA weights to the full model"),
code("""import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = snapshot_download(BASE, local_dir=WORK / "base", ignore_patterns=["consolidated*", "*.bin", "*.gguf"]) if not Path(BASE).exists() else BASE
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16, low_cpu_mem_usage=True)
name = "model.layers.0.self_attn.q_proj.weight"
before = model.state_dict()[name].float().clone()
model = PeftModel.from_pretrained(model, str(lora)).merge_and_unload()
after = model.state_dict()[name].float()
print("first layer changed by", float((after - before).norm() / before.norm()))
assert not torch.equal(before, after), "the LoRA weights were not added"
merged = WORK / "merged"; model.save_pretrained(merged, safe_serialization=True)
for f in Path(base).glob("tokenizer*"): shutil.copy(f, merged)             # Mistral's own tokenizer files
for f in Path(base).glob("special_tokens_map.json"): shutil.copy(f, merged)
del model, before, after
if str(base).startswith(str(WORK)): shutil.rmtree(base)
print(sorted(f.name for f in merged.iterdir()))"""),
md("## 3. Make one small file for laptops (GGUF, 4-bit)"),
code("""run("git", "clone", "-q", "--depth", "1", "https://github.com/ggml-org/llama.cpp", WORK / "llama.cpp")
run(sys.executable, "-m", "pip", "install", "-q", WORK / "llama.cpp/gguf-py", "sentencepiece")
run("cmake", "-S", WORK / "llama.cpp", "-B", WORK / "build", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_SERVER=OFF", "-DCMAKE_BUILD_TYPE=Release", stdout=subprocess.DEVNULL)
run("cmake", "--build", WORK / "build", "-j", os.cpu_count(), "--target", "llama-quantize", "llama-completion", stdout=subprocess.DEVNULL)

big, small = WORK / "medbot-f16.gguf", WORK / "medbot-mistral-7b-q4_k_m.gguf"
run(sys.executable, WORK / "llama.cpp/convert_hf_to_gguf.py", merged, "--outfile", big, "--outtype", "f16", stdout=subprocess.DEVNULL)
shutil.rmtree(merged)
run(WORK / "build/bin/llama-quantize", big, small, "Q4_K_M", stdout=subprocess.DEVNULL)
big.unlink()
print(f"{small.name}: {small.stat().st_size / 1e9:.2f} GB")"""),
md("## 4. Try it on real test questions\nThe answers should look like the fine-tuned answers in the training run."),
code("""INSTRUCTION = __INSTRUCTION__
ask = lambda q: f"### Instruction\\n{INSTRUCTION}\\n\\n### Patient\\n{q}\\n\\n### Doctor\\n"
TRY = ["I have a burning feeling in my chest after I eat, and it is worse at night. What can I do?",
       "My 5 year old has had a dry cough for a week but no fever. Should I worry?",
       "I get a headache on one side with nausea and light hurts my eyes. What is it?"]
for q in TRY:
    out = subprocess.run([str(WORK / "build/bin/llama-completion"), "-m", str(small), "-p", ask(q), "-n", "120", "--temp", "0", "--repeat-penalty", "1.1",
                          "-no-cnv", "--no-display-prompt", "-c", "1024"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    print("Q:", q, "\\nA:", out.stdout.strip() or out.stderr[-600:], "\\n")"""),
md("## 5. Put both on Hugging Face"),
code("""LORA_CARD = __LORA_CARD__
GGUF_CARD = __GGUF_CARD__
MODELFILE = __MODELFILE__
if UPLOAD:
    from huggingface_hub import HfApi
    from kaggle_secrets import UserSecretsClient
    api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN").strip())        # the token is never printed
    me = api.whoami()["name"]; assert me == USER, f"this token belongs to {me}"
    (lora / "README.md").write_text(LORA_CARD)
    api.create_repo(LORA_REPO, exist_ok=True)
    api.upload_folder(repo_id=LORA_REPO, folder_path=lora, commit_message="MedBot LoRA weights")
    out = WORK / "gguf"; out.mkdir(exist_ok=True); shutil.move(small, out / small.name)
    (out / "README.md").write_text(GGUF_CARD); (out / "Modelfile").write_text(MODELFILE)
    (out / "template").write_text(MODELFILE.split('"' * 3)[1])      # Ollama reads these two by itself
    (out / "params").write_text(json.dumps({"temperature": 0, "repeat_penalty": 1.1, "num_predict": 256, "stop": ["###"]}))
    api.create_repo(GGUF_REPO, exist_ok=True)
    api.upload_folder(repo_id=GGUF_REPO, folder_path=out, commit_message="MedBot 4-bit GGUF for Ollama")
    for r in (LORA_REPO, GGUF_REPO): print("https://huggingface.co/" + r, api.list_repo_files(r))""")]

import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
from medbot.utils import INSTRUCTION  # noqa: E402

SCORES = """| Model (300 test questions) | ROUGE-L | BERTScore F1 | Words per answer | Says "see a doctor" |
| --- | --- | --- | --- | --- |
| Normal Mistral 7B | 0.125 | 0.754 | 121 | 79% |
| **MedBot** | **0.137** | **0.775** | 51 | 45% |
| MedBot with NIH text | 0.139 | 0.777 | 50 | 42% |
| Real doctors | | | 77 | 31% |"""
LIMITS = """## Do not use it for medical advice

This is a student project to learn fine-tuning. In tests the model made dangerous mistakes: it suggested **aceclofenac** to a patient who wrote that he is allergic to NSAIDs.
The scores only say how close the answers are to what real doctors wrote. They do not say that an answer is right.
The [MedBot app](https://github.com/srikar1209/medbot) puts a safety check and NIH sources around the model. Do not use the model without them."""
ABOUT = """Mistral 7B v0.3, fine-tuned with LoRA on 5,000 cleaned doctor-patient chats (HealthCareMagic, from MedDialog), so that it answers short and direct like a doctor in a chat.

- Code, cleaning report, training notebook and full scores: [github.com/srikar1209/medbot](https://github.com/srikar1209/medbot)
- Training: 1 epoch, 625 steps, 78 minutes on one free Kaggle T4. LoRA r=16. The loss is counted only on the doctor's answer."""
FORMAT = f"""## Prompt

```
### Instruction
{INSTRUCTION}

### Patient
<question>

### Doctor
```

Use greedy decoding with `repetition_penalty=1.1`. Without it, half of the answers go in loops."""
LORA_CARD = f"""---
license: apache-2.0
base_model: unsloth/mistral-7b-v0.3-bnb-4bit
library_name: peft
pipeline_tag: text-generation
language: en
tags: [medical, lora, unsloth, mistral]
---
# MedBot: Mistral 7B, LoRA

{ABOUT}

{SCORES}

{LIMITS}

{FORMAT}

## Use

```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
model = AutoPeftModelForCausalLM.from_pretrained("srikar1209/medbot-mistral-7b-lora", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("srikar1209/medbot-mistral-7b-lora")
```

A file for laptops (Ollama) is in [medbot-mistral-7b-gguf](https://huggingface.co/srikar1209/medbot-mistral-7b-gguf).
"""
GGUF_CARD = f"""---
license: apache-2.0
base_model: srikar1209/medbot-mistral-7b-lora
pipeline_tag: text-generation
language: en
tags: [medical, gguf, mistral, ollama]
---
# MedBot: Mistral 7B, 4-bit GGUF for laptops

{ABOUT}

## Use with Ollama

```
ollama run hf.co/srikar1209/medbot-mistral-7b-gguf
```

Or start the full app with search, safety check and sources: see [github.com/srikar1209/medbot](https://github.com/srikar1209/medbot).

{SCORES}

The scores are from the model before it was made smaller for laptops (4-bit GGUF). Answers of this file can be a bit different.

{LIMITS}

{FORMAT}
"""
MODELFILE = f'''FROM ./medbot-mistral-7b-q4_k_m.gguf
TEMPLATE """### Instruction
{INSTRUCTION}

### Patient
{{{{ .Prompt }}}}

### Doctor
"""
PARAMETER temperature 0
PARAMETER repeat_penalty 1.1
PARAMETER num_predict 256
PARAMETER stop "###"
'''
for c in cells:
    for k, v in (("__INSTRUCTION__", INSTRUCTION), ("__LORA_CARD__", LORA_CARD), ("__GGUF_CARD__", GGUF_CARD), ("__MODELFILE__", MODELFILE)):
        if k in c.source:
            c.source = c.source.replace(k, repr(v) if "\n" not in v else "r'''" + v.replace("'''", "''\\'") + "'''")
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
for n, c in enumerate(nb.cells):
    c["id"] = f"publish-{n}"
nbf.write(nb, ROOT / "notebooks" / "publish_model.ipynb")
print("notebooks/publish_model.ipynb,", len(cells), "cells")
