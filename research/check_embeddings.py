"""Check whether a sentence-embedding model understands Hindi, on a few hand-written sentence pairs.

Usage:
    python research/check_embeddings.py

Each pair below says the same thing in two different ways. A model that understands the
language gives a pair a higher similarity than two unrelated sentences, and finds each
sentence's partner as its nearest neighbour. This is a small sanity check, not a benchmark.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",                       # English-only, the plan's choice
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",  # 50+ languages, also 384 numbers
]

PAIRS = {
    "hindi": [
        ("सिकंदर ने भारत पर हमला किया", "सिकंदर की सेना भारत में घुस आई"),
        ("हर महीने बजट बनाने से पैसे बचते हैं", "हर महीने खर्च का हिसाब रखो तो बचत होगी"),
        ("मौर्य साम्राज्य बहुत बड़ा था", "मौर्य वंश का राज्य विशाल था"),
        ("राजा युद्ध में हार गया", "राजा को लड़ाई में हार मिली"),
        ("यह वीडियो भौतिकी के बारे में है", "इस वीडियो का विषय फिजिक्स है"),
        ("मुझे बचपन में डर लगता था", "जब मैं छोटा था तब मैं डरता था"),
    ],
    "english": [
        ("Alexander attacked India", "Alexander's army invaded India"),
        ("Making a budget every month saves money", "Track your spending monthly and you will save"),
        ("The Maurya empire was very large", "The Maurya dynasty ruled a vast kingdom"),
        ("The king lost the war", "The king was defeated in battle"),
        ("This video is about physics", "The topic of this video is physics"),
        ("I was scared as a child", "When I was little I used to be afraid"),
    ],
}


def evaluate(model: SentenceTransformer, pairs: list[tuple[str, str]]) -> dict:
    left = model.encode([a for a, _ in pairs], normalize_embeddings=True)
    right = model.encode([b for _, b in pairs], normalize_embeddings=True)
    sim = left @ right.T                       # cosine similarity, every left vs every right
    matched = np.diag(sim)
    unrelated = sim[~np.eye(len(pairs), dtype=bool)]
    nearest_ok = (sim.argmax(axis=1) == np.arange(len(pairs))).mean()
    return {
        "same_meaning": round(float(matched.mean()), 3),
        "unrelated": round(float(unrelated.mean()), 3),
        "gap": round(float(matched.mean() - unrelated.mean()), 3),
        "partner_found": f"{int(nearest_ok * len(pairs))}/{len(pairs)}",
    }


def main() -> None:
    for name in MODELS:
        model = SentenceTransformer(name, device="cpu")
        for language, pairs in PAIRS.items():
            r = evaluate(model, pairs)
            print(f"{name.split('/')[-1]:<40} {language:<8} same-meaning {r['same_meaning']:.3f}  "
                  f"unrelated {r['unrelated']:.3f}  gap {r['gap']:.3f}  partner found {r['partner_found']}")


if __name__ == "__main__":
    main()
