import numpy as np

from cliprank.audio import SAMPLE_RATE
from cliprank.transcript import (Transcript, Word, detect_language, model_for_language,
                                 split_sentences)


def words_from(text, start=0.0, step=0.4, gap_after=None):
    """Make evenly spaced words; gap_after maps word index -> extra silence after it."""
    gap_after = gap_after or {}
    out, t = [], start
    for i, token in enumerate(text.split()):
        out.append(Word(t, t + step * 0.8, token))
        t += step + gap_after.get(i, 0.0)
    return out


def test_sentences_end_at_punctuation():
    s = split_sentences(words_from("Hello there. How are you? I am fine!"))
    assert [x.text for x in s] == ["Hello there.", "How are you?", "I am fine!"]


def test_hindi_danda_ends_a_sentence():
    s = split_sentences(words_from("मैं घर गया। फिर क्या हुआ?"))
    assert [x.text for x in s] == ["मैं घर गया।", "फिर क्या हुआ?"]


def test_long_pause_ends_a_sentence_without_punctuation():
    s = split_sentences(words_from("so we went there and then it rained", gap_after={4: 2.0}))
    assert [x.text for x in s] == ["so we went there and", "then it rained"]


def test_long_sentence_is_split_at_its_longest_pause():
    # 40 words at 0.4 s = 16 s with no punctuation; the biggest pause is after word 24.
    text = " ".join(f"w{i}" for i in range(40))
    s = split_sentences(words_from(text, gap_after={9: 0.5, 24: 1.0}), max_s=15)
    assert len(s) == 2
    assert s[0].words[-1].text == "w24"
    assert all(x.end - x.start <= 15 for x in s)


def test_comma_wins_a_near_tie():
    text = " ".join(f"w{i}" for i in range(30)).replace("w9", "w9,")
    s = split_sentences(words_from(text, gap_after={9: 0.4, 20: 0.5}), max_s=10)
    assert s[0].words[-1].text == "w9,"


def test_no_words_gives_no_sentences():
    assert split_sentences([]) == []


def test_transcript_json_round_trip():
    t = Transcript(language="hi", model="large-v3-turbo", words=words_from("नमस्ते दुनिया"),
                   language_prob=0.9, transcribe_s=12.5)
    back = Transcript.from_json(t.to_json())
    assert back.language == "hi" and back.model == "large-v3-turbo"
    assert [w.text for w in back.words] == ["नमस्ते", "दुनिया"]


def test_model_choice_follows_language():
    assert model_for_language("en") == "small"
    assert model_for_language("hi") == "large-v3-turbo"


def test_unpunctuated_stretch_is_not_peeled_into_single_words():
    # 150 back-to-back words (60 s, every gap 0.0 s), as when Whisper drops punctuation.
    words = [Word(i * 0.4, (i + 1) * 0.4, f"w{i}") for i in range(150)]
    s = split_sentences(words, max_s=15)
    lengths = [x.end - x.start for x in s]
    assert all(3.0 <= d <= 15 for d in lengths)
    assert len(s) < 10  # the old splitter returned 140+ pieces, most of them one word


class FakeModel:
    """Returns a fixed list of (language, probability) pairs for each slice it sees."""
    def __init__(self, per_slice):
        self.per_slice = per_slice
        self.calls = []

    def detect_language(self, audio):
        probs = self.per_slice[len(self.calls)]
        self.calls.append(len(audio))
        return probs[0][0], probs[0][1], probs


def detect(per_slice):
    model = FakeModel(per_slice)
    lang, prob = detect_language(np.zeros(600 * SAMPLE_RATE, dtype=np.float32), model)
    assert model.calls == [30 * SAMPLE_RATE] * 3
    return lang, round(prob, 3)


def test_language_probabilities_are_averaged_over_three_slices():
    hindi_intro = [("hi", 0.6), ("en", 0.3)]
    english = [("en", 0.9), ("hi", 0.05)]
    assert detect([hindi_intro, english, english]) == ("en", 0.7)


def test_unsure_unsupported_language_falls_back_to_english_or_hindi():
    # The real per-slice output for a British TEDx talk (nXcU8x_xK18) from Whisper small.
    welsh = [[("cy", 0.764), ("en", 0.179)], [("cy", 0.526), ("en", 0.389)], [("cy", 0.461), ("en", 0.351)]]
    assert detect(welsh)[0] == "en"


def test_confident_other_language_is_kept():
    spanish = [("es", 0.97), ("pt", 0.02)]
    assert detect([spanish] * 3) == ("es", 0.97)
