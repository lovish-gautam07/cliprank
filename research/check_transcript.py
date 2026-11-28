"""Compare a Whisper transcript with YouTube's automatic captions for the same video.

Usage:
    python research/check_transcript.py data/transcripts/ID.small.json data/captions/ID.hi-orig.json3

YouTube's automatic captions are not ground truth (they come from another speech
recogniser), so the error rates measure how much two recognisers disagree. High
disagreement means at least one of them is bad; low disagreement suggests both are usable.
"""

import argparse
import json
import re
import unicodedata

import jiwer

NUKTA = "़"  # dot below some Devanagari letters; spelled inconsistently, so ignored

# First-person words for the "talks about themself" feature.
FIRST_PERSON = {
    "en": {"i", "me", "my", "mine", "myself"},
    "hi": {"मैं", "मुझे", "मुझको", "मेरा", "मेरी", "मेरे", "मैंने", "हम", "हमें", "हमको", "हमारा", "हमारी", "हमारे", "हमने"},
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace(NUKTA, "").lower()
    # Drop punctuation and symbols (including the Hindi danda ।) but keep vowel signs:
    # a regex like [^\w\s] would treat signs such as ि and ् as punctuation and split words.
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


def script_mix(text: str) -> dict:
    letters = [c for c in text if c.isalpha()]
    def share(lo, hi):
        return round(sum(lo <= ord(c) <= hi for c in letters) / max(1, len(letters)), 3)
    return {"devanagari": share(0x0900, 0x097F), "arabic_urdu": share(0x0600, 0x06FF), "latin": share(0x0041, 0x024F)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("whisper_json")
    parser.add_argument("captions_json3")
    parser.add_argument("--start", type=float, default=0, help="compare only from this second")
    parser.add_argument("--end", type=float, default=float("inf"), help="compare only up to this second")
    args = parser.parse_args()

    segments = [s for s in json.load(open(args.whisper_json)) if args.start <= s["start"] < args.end]
    whisper_raw = " ".join(s["text"] for s in segments)
    events = [e for e in json.load(open(args.captions_json3))["events"]
              if args.start <= e.get("tStartMs", 0) / 1000 < args.end]
    youtube_raw = " ".join(seg.get("utf8", "") for e in events for seg in e.get("segs", []))

    w, y = normalize(whisper_raw), normalize(youtube_raw)
    words = w.split()
    result = {
        "whisper_words": len(words),
        "youtube_words": len(y.split()),
        "WER_vs_youtube": round(jiwer.wer(y, w), 3),
        "CER_vs_youtube": round(jiwer.cer(y, w), 3),
        "whisper_script": script_mix(whisper_raw),
        "youtube_script": script_mix(youtube_raw),
        "whisper_question_marks": whisper_raw.count("?"),
        "whisper_first_person_hi": sum(t in FIRST_PERSON["hi"] for t in words),
        "whisper_first_person_en": sum(t in FIRST_PERSON["en"] for t in words),
    }
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
