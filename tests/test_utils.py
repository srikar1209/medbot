"""Tests for medbot.utils, using made-up dialogs in the same format as HealthCareMagic.
Run from the repo root: python -m tests.test_utils  (or: pytest tests)"""
import numpy as np

from medbot.utils import (LEFTOVER, answer_checks, build_prompt, chunk_documents, clean_and_filter, clean_answer, difference,
                          everyday_topics, finish, is_loop, parse_dialog, pick_passages, rouge_l, split, top_k)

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
    train, val, test = split(pairs, n_test=50, n_val=20, n_train=200)
    assert (len(train), len(val), len(test)) == (200, 20, 50)
    names = [r["question"] for r in train + val + test]
    assert len(set(names)) == 270
    print(f"\nSPLIT: train={len(train)} val={len(val)} test={len(test)} (no overlap check passed)")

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


# Real kinds of answers where the greeting is glued to the medical part, and what should be left
CLEAN_CASES = [
    ("Hi..thanks for consulting in Health Care magic. I have gone through your query. It is probably a viral fever.", "It is probably a viral fever."),
    ("HIThank for asking to HCMI really appreciate your concern, this may be a muscle strain, have a nice day.", "This may be a muscle strain."),
    ("HelloThanks for your query,based on the facts you have an umbilical hernia .Dr.Patil.", "Based on the facts you have an umbilical hernia."),
    ("Hello, The pain is from a sprained muscle. Apply ice. Hope I have answered your query. Let me know if I can assist you further. "
     "Regards, Dr. Shinas Hussain, General & Family Physician", "The pain is from a sprained muscle. Apply ice."),
    ("Hello and Welcome to 'Ask A Doctor' service. I have reviewed your query and here is my advice. It looks like acne.", "It looks like acne."),
]
# Medical advice that must NOT be cut
KEEP_CASES = ["No. It is not dangerous.", "Yes, you can take it with food.", "Consult a general physician.", "Take care of the wound every day.",
              "If you have any doubts you should do an MRI scan.", "I suggest you not to worry much."]


def test_cleaning_cases():
    for raw, want in CLEAN_CASES:
        got = clean_answer(raw)
        assert got == want, f"\nraw : {raw}\ngot : {got}\nwant: {want}"
        assert not LEFTOVER.search(got)
    for text in KEEP_CASES:
        assert clean_answer(text) == text, f"cut by mistake: {text} -> {clean_answer(text)}"
    print("CLEANING CASES PASSED")


def test_answer_checks():
    loop = "You can also take zinc. You can also take iron. You can also take calcium."
    assert is_loop(loop) and not is_loop("Take rest and drink water. See a doctor if the fever stays.")
    c = answer_checks([loop, "Thanks for your query. Rest.", "Please see a doctor today.", "Drink water."])
    assert c == {"website_phrases_%": 25.0, "loops_%": 25.0, "says_see_a_doctor_%": 25.0}, c
    assert finish("Drink plenty of warm water. Then you can") == "Drink plenty of warm water."
    avg, low, high = difference([0.5] * 50 + [0.4] * 50, [0.3] * 100)
    assert low > 0 and abs(avg - 0.15) < 1e-9
    docs = everyday_topics([{"answer": "x", "document_source": "GHR"}, {"answer": "x", "document_source": "NHLBI"}, {"answer": None, "document_source": "CDC"}])
    assert len(docs) == 1
    got = pick_passages([({"url": "a"}, .9), ({"url": "a"}, .8), ({"url": "b"}, .7), ({"url": "c"}, .2)], k=3, min_score=.5)
    assert [g["url"] for g in got] == ["a", "b"]
    print("ANSWER CHECKS PASSED")


if __name__ == "__main__":
    test_utils()
    test_cleaning_cases()
    test_answer_checks()
