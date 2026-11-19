"""
MedBot v2 helpers: plain Python, no GPU needed. Tested locally with tests/test_utils.py and copied
into notebooks/medbot_v2.ipynb by scripts/build_notebook.py.

  1. parse_dialog      raw "Patient: ... Doctor: ..." text -> (question, answer)
  2. clean_answer      remove greetings and sign-offs, so the model learns the medical content
  3. noise_reason      why a pair is low quality (or None if it's fine)
  4. clean_and_filter  runs 1-3 on every row and counts what was removed and why
  5. split             held-out test set that the model NEVER sees in training
  6. build_prompt      the one prompt format used for training AND testing
  7. chunk_documents   cut NIH answers into small pieces for RAG, keeping the source URL
  8. rouge_l           how much a model answer overlaps the real doctor's answer
"""
import random
import re
from collections import Counter

# ----------------------------------------------------------------------------- 1. parse
def parse_dialog(src: str):
    """'Patient: I have a cough... Doctor: Hi, thanks for query. It may be...' -> (question, answer)."""
    if not src or "Patient:" not in src or "Doctor:" not in src:
        return None, None
    after_patient = src.split("Patient:", 1)[1]
    question, answer = after_patient.rsplit("Doctor:", 1)
    norm = lambda s: " ".join(s.split())          # collapse extra spaces and new lines
    return norm(question), norm(answer)


# ----------------------------------------------------------------------------- 2. clean
# Found by reading real HealthCareMagic answers. Sentences that are only politeness, not medicine.
FLUFF = re.compile(
    r"\b(?:welcome to|thanks?(?: you)? for (?:your |the |using |posting |writing |contacting |asking )"
    r"|(?:i|we) (?:have |had )?(?:gone through|went through|read|reviewed|carefully read|do understand|understand|"
    r"can understand|completely understand)|here is my advice|i am dr\b|my name is dr|i will try to help"
    r"|ask a doctor|healthcare ?magic|chat ?doctor|hcm\b|hope (?:this|i have|that|my|you find)"
    r"|(?:kind |best |warm )?regards|take care|wish(?:ing)? you|good luck|get well soon|feel free"
    r"|(?:further|more) (?:quer|question|doubt|help)|let me know|contact us|any other quer|stay healthy"
    r"|have a (?:nice|good|great) day)", re.IGNORECASE)
GREETING_START = re.compile(r"^(?:hi+|hello|hey|dear|greetings|good (?:morning|evening|afternoon))\b"
                            r"(?:\s+(?:there|sir|madam|mam|dear|friend|user|and))*\s*[,.!:]?\s*", re.IGNORECASE)
NAME_LINE = re.compile(r"^(?:dr\.?|doctor)\s*[a-z. ]{0,40}$", re.IGNORECASE)


def fix_spacing(text: str) -> str:
    """Real answers often lose the space between sentences: 'concernsI went', 'advice.As per', 'Hello,You'."""
    text = text.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"([.!?,])(?=[A-Z])", r"\1 ", text)                 # 'advice.As' -> 'advice. As'
    text = re.sub(r"(?<=[a-z]{3})(?=I\s)", ". ", text)                 # 'concernsI went' -> 'concerns. I went'
    text = re.sub(r"(?<=[A-Z]{3})(?=[A-Z][a-z])", ". ", text)          # 'LIVERHi' -> 'LIVER. Hi'
    return " ".join(text.split())


def clean_answer(answer: str) -> str:
    """Keep the medical content. Drop greetings, thank-yous, 'I understand your concern', sign-offs, names."""
    sentences = re.split(r"(?<=[.!?])\s+", fix_spacing(answer or ""))
    kept = []
    for s in sentences:
        for _ in range(2):                                # 'Hi, dear.' has two greeting words
            s = GREETING_START.sub("", s).strip()
        if not s:
            continue
        if FLUFF.search(s) and len(s.split()) <= 25:     # short politeness sentence -> drop
            continue
        if NAME_LINE.match(s) or (len(s.split()) <= 4 and s.istitle()):   # 'Dr. Ivan Rommstein'
            continue
        kept.append(s)
    text = " ".join(kept).strip(" ,-")
    return text + "." if text and not text.endswith((".", "!", "?")) else text


# ----------------------------------------------------------------------------- 3. noise rules
CONTACT = re.compile(r"https?://|www\.|@[a-z0-9]+\.|\b\d{3}[-\s.]\d{3}[-\s.]\d{4}\b|"
                     r"\b(?:consult me|contact me|write to me|ask me directly|private (?:chat|consult)"
                     r"|book an? (?:appointment|consultation))\b", re.IGNORECASE)


def noise_reason(question: str, answer: str, min_q_words=5, min_a_words=25, max_total_words=600):
    """Return the FIRST reason this pair is low quality, or None if it's fine."""
    if not answer:
        return "answer was only greetings or sign-off"
    if not question:
        return "missing question"
    q_words, a_words = len(question.split()), len(answer.split())
    if q_words < min_q_words:
        return "question too short"
    if a_words < min_a_words:
        return "answer too short (no real medical content)"
    if CONTACT.search(answer):
        return "answer has contact details or self-promotion"
    if q_words + a_words > max_total_words:
        return "too long for 1024-token limit"
    non_ascii = sum(ord(c) > 127 for c in answer) / max(len(answer), 1)
    if non_ascii > 0.05:
        return "garbled or non-English text"
    return None


# ----------------------------------------------------------------------------- 4. run all
def clean_and_filter(srcs):
    """srcs = list of raw dialog strings. Returns (kept_pairs, report)."""
    kept, reasons, seen = [], Counter(), set()
    words_before = words_after = 0
    for src in srcs:
        q, a = parse_dialog(src)
        if q is None:
            reasons["could not parse"] += 1
            continue
        words_before += len(a.split())
        a = clean_answer(a)
        words_after += len(a.split())
        why = noise_reason(q, a)
        key = re.sub(r"\W+", " ", q.lower()).strip()
        if why is None and key in seen:
            why = "duplicate question"
        if why:
            reasons[why] += 1
            continue
        seen.add(key)
        kept.append({"question": q, "answer": a})
    total = len(srcs)
    removed = total - len(kept)
    report = {"total": total, "kept": len(kept), "removed": removed,
              "removed_pct": round(100 * removed / max(total, 1), 1),
              "boilerplate_words_removed_pct": round(100 * (1 - words_after / max(words_before, 1)), 1),
              "by_reason": dict(reasons.most_common())}
    return kept, report


# ----------------------------------------------------------------------------- 5. split
def split(pairs, n_test=100, n_train=5000, seed=42):
    """Shuffle once. First n_test = test (never trained on). Next n_train = training."""
    rows = pairs[:]
    random.Random(seed).shuffle(rows)
    test, train = rows[:n_test], rows[n_test:n_test + n_train]
    overlap = {r["question"] for r in test} & {r["question"] for r in train}
    assert not overlap, "test questions leaked into training!"
    return train, test


# ----------------------------------------------------------------------------- 6. prompt
INSTRUCTION = ("You are a careful medical assistant. Read the patient's message and reply like a doctor: "
               "say what the problem may be, what to do next, and when to see a doctor in person. "
               "Do not invent facts.")


def build_prompt(question, answer="", context=None):
    """Same format for training and testing. context = list of retrieved chunks (RAG)."""
    ctx = ""
    if context:
        refs = "\n".join(f"[{i}] {c['text']}" for i, c in enumerate(context, start=1))
        ctx = f"\n### Reference information (NIH)\n{refs}\n"
    return (f"### Instruction\n{INSTRUCTION}\n{ctx}\n### Patient\n{question}\n\n### Doctor\n{answer}")


# ----------------------------------------------------------------------------- 7. RAG chunks
def chunk_documents(rows, max_words=150, overlap=30):
    """rows = MedQuAD records with 'question', 'answer', 'document_url', 'document_source', 'question_focus'.
    Long answers are cut into overlapping pieces. Every piece keeps its source URL (for citations)."""
    chunks = []
    for r in rows:
        words = (r.get("answer") or "").split()
        if len(words) < 20:
            continue
        step = max_words - overlap
        for start in range(0, len(words), step):
            piece = words[start:start + max_words]
            if len(piece) < 20 and start > 0:
                break
            chunks.append({"text": f"{r.get('question_focus') or ''}: {' '.join(piece)}".strip(": "),
                           "topic": r.get("question_focus"), "question": r.get("question"),
                           "source": r.get("document_source"), "url": r.get("document_url")})
            if start + max_words >= len(words):
                break
    return chunks


def top_k(query_vec, matrix, k=3):
    """matrix rows and query_vec are unit-length vectors -> dot product = cosine similarity."""
    scores = matrix @ query_vec
    idx = scores.argsort()[::-1][:k]
    return [(int(i), float(scores[i])) for i in idx]


# ----------------------------------------------------------------------------- 8. metric
def _lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l(prediction, reference):
    """ROUGE-L F1: longest shared word sequence between the model answer and the doctor answer (0 to 1)."""
    p, r = prediction.lower().split(), reference.lower().split()
    if not p or not r:
        return 0.0
    lcs = _lcs(p, r)
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)
