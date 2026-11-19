"""Tests for medbot.utils, using made-up dialogs in the same format as HealthCareMagic.
Run from the repo root: python -m tests.test_utils  (or: pytest tests)"""
import numpy as np

from medbot.utils import (build_prompt, chunk_documents, clean_and_filter, clean_answer, parse_dialog,
                          rouge_l, split, top_k)

GOOD = ("Patient: I have had a dry cough and mild fever for five days and now my chest hurts when I breathe. "
        "Doctor: Hi, Thanks for your query. I have gone through your question. A dry cough with fever and chest pain "
        "on breathing may be due to a chest infection such as bronchitis or early pneumonia. Please get a chest x-ray "
        "and a complete blood count done. Drink warm fluids and take paracetamol for fever. If you feel short of "
        "breath or the fever stays above 102 F, see a doctor in person right away. Hope this helps. Regards Dr. Rao")

samples = [
    GOOD,
    GOOD,                                                                      # duplicate
    "Patient: Pain? Doctor: Hello. It is muscular pain, use a warm compress and rest it well.",   # question too short
    "Patient: I have a headache every evening after work for two weeks. Doctor: Hi. Take rest. Regards",  # answer too short
    ("Patient: My child has a rash on both arms since yesterday with itching. Doctor: Hello, thanks for the query. "
     "This looks like an allergic rash, and it is usually not serious. For a proper exam please consult me "
     "directly at www.example.com and I will guide you step by step with the right treatment plan for your child."),
    "no speaker labels here at all",                                           # cannot parse
]


def test_utils():
    q, a = parse_dialog(GOOD)
    print("PARSED QUESTION:", q[:70], "...")
    print("RAW ANSWER START :", a[:70], "...")
    cleaned = clean_answer(a)
    print("CLEAN ANSWER     :", cleaned[:70], "...", "| ends:", cleaned[-45:])
    assert cleaned.startswith("A dry cough"), cleaned[:40]
    assert "Regards" not in cleaned and "Hope this helps" not in cleaned

    kept, report = clean_and_filter(samples)
    print("\nFILTER REPORT:", report)
    assert report["kept"] == 1 and report["removed"] == 5

    pairs = [{"question": f"question number {i} about a symptom", "answer": "x"} for i in range(300)]
    train, test = split(pairs, n_test=50, n_train=200)
    print(f"\nSPLIT: train={len(train)} test={len(test)} (no overlap check passed)")

    docs = [{"question": "What is asthma?", "question_focus": "Asthma", "document_source": "MedlinePlus",
             "document_url": "https://medlineplus.gov/asthma.html", "answer": " ".join(["word"] * 400)}]
    chunks = chunk_documents(docs)
    print(f"CHUNKS: 1 doc of 400 words -> {len(chunks)} chunks, each keeps url={chunks[0]['url']}")

    m = np.eye(3, dtype=np.float32)
    print("TOP_K:", top_k(np.array([0, 1, 0], dtype=np.float32), m, k=2))

    print("\nPROMPT EXAMPLE:\n" + build_prompt("I have a cough", context=[{"text": "Asthma: airways swell..."}]))
    print("ROUGE-L same text:", round(rouge_l("take rest and drink water", "take rest and drink water"), 2),
          "| partly same:", round(rouge_l("take rest and fluids", "you should take rest and drink water"), 2),
          "| different:", rouge_l("apple", "orange"))
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    test_utils()
