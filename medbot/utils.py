"""
MedBot v3 helpers: plain Python, no GPU needed. Tested locally with tests/test_utils.py and copied
into notebooks/medbot_v3.ipynb by scripts/build_notebook.py.

  1. parse_dialog      raw "Patient: ... Doctor: ..." text -> (question, answer)
  2. clean_answer      remove greetings and sign-offs, so the model learns the medical content
  3. noise_reason      why a pair is low quality (or None if it's fine)
  4. clean_and_filter  runs 1-3 on every row and counts what was removed and why
  5. split             held-out test set that the model NEVER sees in training
  6. build_prompt      the one prompt format used for training AND testing
  7. chunk_documents   cut NIH answers into small pieces for RAG, keeping the source URL
  8. rouge_l           how much a model answer overlaps the real doctor's answer
  9. answer_checks     website phrases, loops, "see a doctor" advice, and is a difference real or luck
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
# Found by reading real HealthCareMagic answers. Polite words are often glued to the medical part
# ("HiThanks for your query,based on..."), so we cut only the polite PHRASE and keep the medicine.
TOPIC = (r"(?:quer\w*|question\w*|concern\w*|cases?|histor\w*|details?|complain\w*|posts?|posting|message|problems?|issues?|mail|"
         r"reports?|description|worry|worries|anxiety|situation|condition|symptoms|info\w*|text|apprehension)")
HOW = r"(?: (?:very |most )?(?:carefully|thoroughly|patiently|diligently|well|in (?:detail|depth)|with (?:diligence|care|interest)|(?:at|under|on) hcm(?: platform)?))*"
X = r"[^.!?,;:]"                                                       # any letter up to the next punctuation mark

OPENING = re.compile(r"(?:" + "|".join([
    r"^(?:hi+|hai|hello+|helo|hallo|hey|dear|greetings|namaste|respected)\b(?:\s+(?:there|sir|madam|mam|maam|dear|friend|user|patient|ms|mr|mrs|hi|hello|parents?)\b)*",
    r"^(?:very )?good (?:morning|evening|afternoon|day)\b",
    r"\b(?:welcomes?|well come)\b(?: you)?(?: back| again)*(?: (?:to|at|on|in)\b" + X + r"{0,30}?\b(?:hcm|forum|clinic|website|platform|site|service|us)\b(?: (?:forum|clinic|website|platform|site|service|team)\b)*)?",
    r"\b(?:many )?(?:thanks?|thankyou|thanx|thanking)\b(?: you| u)?(?: a lot| so much| very much)?"
    r"(?: (?:for|to)\b" + X + r"{0,60}?\b(?:hcm|" + TOPIC + r"|consult\w*|contact\w*|asking(?: (?:a |the |your |this |me )?quer\w+| (?:a |the |your |this |me )?question\w*)?|writing|trust\w*|choosing|using|us|here|forum|clinic|opportunity)\b(?: (?:forum|platform|service|website)\b)?)*",
    r"\b(?:for )?(?:asking|posting|writing|choosing|using|consulting|contacting|sending|sharing)\b(?: (?:to|in|at|with|on|your|the|this|a|us|me|hcm|here|such))*(?: " + TOPIC + r")?\b",
    r"^(?:your|ur|the|this) " + TOPIC + r"\b(?=\s*[.,!;]|$)", r"^(?:on|in|at|to|under) (?:health ?care|ask a doctor|our (?:site|forum|website|clinic))\b",
    r"\bappreciate\b(?: for)? you\w*\b(?: " + X + r"{0,25}?" + TOPIC + r")?",
    r"\b(?:gone|went|going|read|reviewed|studied|evaluated|analy[sz]ed|understood|understand|understands|understanding|noted|seen|passed|assessed|attending|aware)\b"
    + X + r"{0,45}?\b(?:your?|the|ur)\b" + X + r"{0,30}?\b" + TOPIC + r"\b(?: " + TOPIC + r")*(?: and " + TOPIC + r")?" + HOW,
    r"\b(?:i am|i'm|this is|my name is|myself|it is)?\s*dr\b(?:[ .]+(?!and\b|would\b|i\b)[a-z]+){1,5}?(?: (?:here|this side|(?:would be |shall be |will be )?answering|to answer|responding|from)\b" + X + r"{0,30})?(?=\s*[.,!?;:&]| and\b| i\b|$)",
    r"^(?:infectious diseases? |general )?(?:specialist|physician)\b,?(?: answering your " + TOPIC + r")?",
    r"\b(?:here|following|below) (?:is|are) my (?:advice|opinion|answer|suggestions?|response|view)s?\b",
    r"\b(?:happy|glad|pleased|try|like|going|let me|trying|be) (?:to |be )?(?:help|helping|assist|assisting|answer|answering|guide|address)\b" + X + r"{0,40}?(?:\b(?:you|" + TOPIC + r"|advice|suggestions?)\b)*",
    r"^(?:as per|regarding|with regards? to|in response to|according to|based on) (?:your|the) (?:quer\w*|question\w*|concern\w*|complain\w*)",
    r"^(?:at|from|on|to|in|with|under|by)? ?(?:the )?hcm\b(?: team| forum| clinic| platform| service| website)?", r"\bvirtual clinic\b",
]) + r")", re.IGNORECASE)
# Small words that are left over after a polite phrase was cut: "... and would explain that"
JOINERS = re.compile(r"^(?:(?:and|so|that|then|also|hence|thus|now|here(?! is)|&)\b[\s,.;:!*\-]*|&\s*)*"
                     r"(?:(?:i |we )?(?:would|will|shall)(?: like to)? (?:explain|say|tell you|inform you|opine|let you know|like you to know)(?: to you)?(?: that)?\b"
                     r"|(?:i|we|you|i will|i would|i am|and i)(?=\s*[.,;:!]))?[\s,.;:!*\-')]*", re.IGNORECASE)

CLOSING = re.compile(r"(?:" + "|".join([
    r"\b(?:hope|hoping|trust) (?:this|that|these|the|above|i|my|you|u|your|it|we|now|to)\b(?=" + X + r"*\b(?:help|answer|clear|clarif|useful|satisf|resolv|solve|inform|well|better|best|recover|concern|doubt|quer|question|assist|guid|suffic|advi[cs]e|benefit|take care))", r"\b(?:always |you are )*welcome\b",
    r"\b(?:have|having) (?:a |an )?(?:very )?(?:nice|good|great|healthy|lovely|wonderful|pleasant|blessed)\b" + X + r"{0,25}\b(?:day|time|health|life|night|evening|weekend|week|year|one)\b",
    r"\bgood day\b", r"\btake care\b(?! (?:of|to|that|not|about|with|while|in|when|if)\b)", r"\bthank(?:s|ing|you)?\b(?! to\b)", r"\b(?:kind |best |warm )?regards\b(?! to\b)",
    r"\b(?:good luck|best of luck|all the (?:very )?best|best wish\w*|get well soon|speedy recovery|god bless|may god|cheers|sincerely|yours truly|stay (?:healthy|blessed|safe|fit)|warmly)\b",
    r"\bwish(?:es|ing)?\b (?:you|u|your|him|her|them|for|all|a|good|this)\b", r"\bwishes\b", r"\bfeel free\b", r"\bhesitate\b", r"\blet me know\b",
    r"\b(?:revert|get|write|come) back (?:to (?:me|us)|in case|if|with|for)\b",
    r"\b(?:happy|glad|pleased|available|delighted|there) (?:to (?:help|answer|assist|guide|clarify|have|reply|respond|discuss)|for (?:any|further|you|your|follow))\b",
    r"\bif (?:you|u|there)\b" + X + r"{0,45}?\b(?:quer\w*|questions?|doubts?|clarif\w*|answer|further (?:help|assistance|information)|more help|any help|helpful)\b",
    r"\b(?:for|in case of|with|have|need) (?:any|more|further|additional|other|some)\b" + X + r"{0,25}?\b(?:quer\w*|questions?|doubts?|clarif\w*|assistance)\b",
    r"\b(?:any|further|more) (?:further |more |other )?(?:quer(?:y|ies)|questions?|doubts?|clarif\w*)\b",
    r"\b(?:ask|contact|consult|write to|message|reach) (?:me|us)\b", r"\b(?:rate|hit|click|accept|close|mark|vote)\b" + X + r"{0,40}\b(?:answer|thank|helpful|discussion|button|star|thread|question)\b",
    r"\bi (?:have|had|'ve)? ?(?:answered|clarified|cleared|addressed|solved)\b", r"\bfollow ?-?up (?:question|quer)\w*\b", r"\bhelp(?:ed)? you further\b",
    r"\b(?:at|on|from|with|to|in|using|choosing|by)? ?\bhcm\b", r"\bhcmlink\b",
]) + r")" + X + r"*", re.IGNORECASE)
# A "polite" part that holds one of these words is real advice, so it stays: "if you have any doubt, do an MRI scan"
ADVICE = re.compile(r"\b(?:mri|ct|x-?ray|scan\w*|ultrasound|test\w*|medic\w*|tablet\w*|dose|drug\w*|pain|fever|bleed\w*|swelling|emergency|hospital|surgery|biopsy|"
                    r"antibiotic\w*|dizzy|breath\w*|vomit\w*|infection|cancer|pregnan\w*|symptoms? (?:persist|worsen)\w*)\b", re.IGNORECASE)
# Small words that stand alone once the polite phrase is gone: "If you ... I will be" -> nothing
SCRAPS = set("i we you u he she it me my your will would shall can could may might be am is are do not to for if in on at and or so but also please kindly "
             "then just always surely future still wish need want any more further time again with of the a this that here there have has had get as sir madam "
             "dear friend doctor dr love peace ok okay yes very much query else otherwise case us soon now".split())

# Names and job titles, like "Shinas Hussain, General & Family Physician"
TITLE = re.compile(r"\b(?:m\.?d|mbbs|dch|dnb|dgo|frcs|mrcp|mch|ms|facs|dm|phd|physician|specialist\w*|surgeon|consultant|professor|\w+ologist|"
                   r"\w+iatrist|pa?ediatrician|dentist|dietitian|nutritionist|cvts|ortho)\b", re.IGNORECASE)
JOB_WORDS = set("and of in the for diseases disease specialist specialists physician surgeon consultant senior junior general family medicine internal "
                "professor associate assistant department addiction infectious dr md mbbs expert head chief pediatrics".split())


def fix_spacing(text: str) -> str:
    """Real answers often lose the space between sentences: 'concernsI went', 'advice.As per', 'HiThanks'."""
    text = text.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"(?:https?://)?(?:www\.)?\bhealth[\s-]*care[\s-]*ma(?:gic|jic|ngic|gc|gi|ic)(?:\s*\.\s*com)?|\bH\.\s?C\.\s?M\.?", "HCM", text, flags=re.I)
    text = re.sub(r"(?:https?://)?(?:www\.)?\bbit\s*\.?\s*ly\s*/?\s*\S*", "HCMLINK", text, flags=re.I)
    text = re.sub(r"\b(?i:hcm)I(?=\s)", "HCM I", text)                       # 'come to HCMI appreciate' -> 'HCM I appreciate'
    text = re.sub(r"\bHCM(?!LINK)(?=[A-Za-z])", "HCM. ", text)              # 'HCMWe understand' -> 'HCM. We understand'
    text = re.sub(r"^\W*(hi+|hai|hello|hey|dear)(?=[A-Z]|thank|welcome|well come)(?-i:(?<![a-z])|(?=[A-Zwt]))", r"\1, ", text, flags=re.I)
    text = re.sub(r"(?<=[a-z]{3})(?=(?:thanks?\b|thank you|regards\b|all the best|hope this|take care\b|wish you|best of luck))", ". ", text)
    text = re.sub(r"\b(thanks|regards|care|luck|welcome|day|best|wishes)(?=(?-i:[A-Z])|feel free|it is|i\b|this\b|lets\b|your\b)", r"\1. ", text, flags=re.I)
    text = re.sub(r"\b(Dr|Mr|Mrs|Ms|Prof|DR)\s*\.\s*", r"\1 ", text)    # 'Dr. Rao' is not the end of a sentence
    text = re.sub(r"\.{2,}", ". ", text)                               # 'Hi..thanks' -> 'Hi. thanks'
    text = re.sub(r"\s+([.,!?])", r"\1", text)                         # 'query .You' -> 'query.You'
    text = re.sub(r"([.!?,])(?=[A-Z])", r"\1 ", text)                  # 'advice.As' -> 'advice. As'
    text = re.sub(r"(?<=[a-z]{2}),(?=[a-z])", ", ", text)              # 'query,based' -> 'query, based'
    text = re.sub(r"(?<=[a-z]{3})\.(?=(?!com\b|org\b|net\b|html?\b)[a-z]{2})", ". ", text)     # 'pain.take' -> 'pain. take'
    text = re.sub(r"(?<=[a-z]{3})(?=I\s)", ". ", text)                 # 'concernsI went' -> 'concerns. I went'
    text = re.sub(r"\b([a-z]{3,})(?=[A-Z][a-z]+)", r"\1. ", text)      # 'reportsCanal' -> 'reports. Canal'
    text = re.sub(r"(?<=[A-Z]{3})(?=[A-Z][a-z]{2})", ". ", text)       # 'LIVERHi' -> 'LIVER. Hi'
    return " ".join(text.split())


def cut_opening(text: str) -> str:
    """Cut polite phrases from the front, one by one, as long as they are right at the start."""
    for _ in range(15):
        m = OPENING.search(text[:400])
        before = text[:m.start()] if m else ""
        if not m or len(before.split()) > 5 or re.search(r"\b(?:yes|no|not|never|don't)\b", before, re.I):
            break                                         # 'Yes, you can. I understand your worry' -> keep the yes
        text = JOINERS.sub("", text[m.end():].lstrip(" ,.;:!*-')"), count=1)
    return text


def cut_closing(sentence: str) -> str:
    """Cut polite phrases and keep what is left, if it still says something."""
    keep_it = lambda t: re.match(r"(?:if|for|in case|with|have|need|any|further|more)\b", t, re.I) and ADVICE.search(t)
    cut = CLOSING.sub(lambda m: m.group(0) if keep_it(m.group(0)) else " ; ", sentence)
    parts = [p.strip(" ,;:-*") for p in re.split(r"[,;:]\s", cut)] if cut != sentence else [sentence]
    keep = [p for p in parts if any(w.lower() not in SCRAPS for w in re.findall(r"[A-Za-z']+", p))]
    return ", ".join(keep).strip()


def is_signature(s: str) -> bool:
    """'Shinas Hussain, General & Family Physician' -> True.   'Consult a general physician' -> False."""
    words = re.findall(r"[A-Za-z']+", s)
    if not words or len(words) > 16 or words[0].lower() in {"consult", "see", "visit", "meet", "take", "refer", "need", "get", "find"}:
        return False
    normal = [w for w in words if w[0].islower() and w.lower() not in JOB_WORDS]      # words like 'consult' or 'a'
    if words[0].lower() == "dr" and len(words) <= 4:                                  # 'Dr Parth goswami'
        return True
    return not normal and (words[0].lower() == "dr" or (len(words) >= 2 and bool(TITLE.search(s))))


def clean_answer(answer: str) -> str:
    """Keep the medical content. Cut greetings, thank-yous, 'I understand your concern', sign-offs, names."""
    kept = []
    for s in re.split(r"(?<=[.!?])\s+", cut_opening(fix_spacing(answer or ""))):
        s = re.sub(r",?\s*\bdear\b(?=\s*[,.!?]|$)", "", cut_closing(s), flags=re.I).strip(" ,;:-*/").lstrip(".!? ")
        words = re.findall(r"[A-Za-z0-9']+", s)
        yes_no = words and words[0].lower() in {"yes", "no", "not", "yeah", "nope"}         # 'No.' is an answer, not a name
        if not words or is_signature(s) or (len(words) <= 4 and s.istitle() and not yes_no):       # 'Dr. Ivan Rommstein'
            continue
        if not kept and len(words) <= 2 and words[0].lower() in {"question", "query", "forum", "service", "platform", "website", "team", "clinic", "concern", "here"}:
            continue                                                                                # scrap of 'Welcome to ... forum.'
        s = s[0].upper() + s[1:]
        kept.append(s if s.endswith((".", "!", "?")) else s + ".")
    return " ".join(kept)


# ----------------------------------------------------------------------------- 3. noise rules
CONTACT = re.compile(r"https?://|www\.|@[a-z0-9]+\.|\b\d{3}[-\s.]\d{3}[-\s.]\d{4}\b|"
                     r"\b(?:consult me|contact me|write to me|ask me directly|private (?:chat|consult)"
                     r"|book an? (?:appointment|consultation))\b", re.IGNORECASE)


# If any of these is still there after cleaning, the pair is thrown away. There are 200,000 chats, so we can be strict.
LEFTOVER = re.compile(r"\b(?:thank\w*|welcome\w*|hcm\w*|hesitate|feel free|regards ?dr\w*|best wishes|good luck|virtual clinic|5 star|write a review|feedback"
                      r"|(?:hope|wish) (?:this|that|these|my|i|u|ur|you|it|the|a|for|fast|quick)|hoping|wishing|happy to|glad to"
                      r"|your (?:quer\w*|questions?)|understand your \w+|(?:can |could )?(?:understand|feel|appreciate) (?:your|ur) \w+"
                      r"|i am dr|my name is|dear (?:patient|friend|sir|madam|user)|general & family|follow.?up quer\w*)|thanks|regards ?dr", re.IGNORECASE)


def noise_reason(question: str, answer: str, raw_answer="", min_q_words=5, min_a_words=25, max_total_words=600):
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
    if CONTACT.search(answer) or CONTACT.search(raw_answer):
        return "answer has contact details or self-promotion"
    if LEFTOVER.search(answer):
        return "website phrases still in the answer after cleaning"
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
        raw = a
        words_before += len(raw.split())
        a = clean_answer(raw)
        words_after += len(a.split())
        why = noise_reason(q, a, raw)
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
def split(pairs, n_test=300, n_val=60, n_train=5000, seed=42):
    """Shuffle once, then cut: test (only for the final score), validation (to choose settings), training."""
    rows = pairs[:]
    random.Random(seed).shuffle(rows)
    test, val = rows[:n_test], rows[n_test:n_test + n_val]
    train = rows[n_test + n_val:n_test + n_val + n_train]
    hidden = {r["question"] for r in test + val}
    assert not hidden & {r["question"] for r in train}, "test questions leaked into training!"
    return train, val, test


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


def everyday_topics(rows):
    """Keep the general NIH health pages. Two thirds of MedQuAD is about rare genetic diseases (GHR, GARD),
    and those pages were shown for everyday questions, like 'X-linked nystagmus' for a baby rubbing its eyes."""
    return [r for r in rows if r.get("answer") and r.get("document_source") not in ("GHR", "GARD")]


def pick_passages(scored, k=2, min_score=0.55):
    """scored = [(chunk, score)], best first. Keep at most k, only good matches, and only one per page."""
    out, urls = [], set()
    for c, score in scored:
        if score < min_score or len(out) == k:
            break
        if c["url"] not in urls:
            urls.add(c["url"])
            out.append({**c, "score": round(float(score), 3)})
    return out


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
    """ROUGE-L F1: longest shared word sequence between the model answer and the doctor answer (0 to 1).
    Words only, no punctuation, like Google's rouge-score package."""
    words = lambda t: re.findall(r"[a-z0-9]+", t.lower())
    p, r = words(prediction), words(reference)
    if not p or not r:
        return 0.0
    lcs = _lcs(p, r)
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)


# ----------------------------------------------------------------------------- 9. checks on the answers
SEE_DOCTOR = re.compile(r"\b(?:consult|see|visit|meet|contact|talk to|go to|seek|speak (?:to|with)|refer\w* to|check(?:ed)? by|evaluat\w* by|follow up with)\b[^.!?]{0,60}"
                        r"\b(?:doctor|physician|specialist|hospital|clinic|emergency|er|dentist|surgeon|pa?ediatrician|\w+ologist|\w+iatrist|medical (?:help|care|attention))\b", re.IGNORECASE)


def finish(text):
    """Cut a half sentence at the end (the model ran out of space)."""
    end = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
    return text[:end + 1] if end > 20 else text


def is_loop(text, n=4, times=3):
    """True if the same 4 words in a row come back 3 times or more: 'You can also take... You can also take...'"""
    w = re.findall(r"[a-z0-9']+", text.lower())
    return any(c >= times for c in Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1)).values())


def answer_checks(answers):
    """Share of answers (in %) with website phrases, with loops, and with advice to see a doctor."""
    share = lambda f: round(100 * sum(bool(f(a)) for a in answers) / max(len(answers), 1), 1)
    return {"website_phrases_%": share(LEFTOVER.search), "loops_%": share(is_loop), "says_see_a_doctor_%": share(SEE_DOCTOR.search)}


def difference(scores_new, scores_old, n=5000, seed=42):
    """Average difference on the same questions, and the range it can have by luck (95% bootstrap range).
    If the range does not include 0, the difference is probably real."""
    d = [a - b for a, b in zip(scores_new, scores_old)]
    rnd = random.Random(seed)
    means = sorted(sum(rnd.choices(d, k=len(d))) / len(d) for _ in range(n))
    return sum(d) / len(d), means[int(0.025 * n)], means[int(0.975 * n)]
