import itertools

import numpy as np
import pytest

from cliprank.candidates import (PROMO, Candidate, drop_promo, drop_used, intro_cutoff, make_candidates, overlaps,
                                 pick_top)
from cliprank.features import FEATURE_NAMES, candidate_features, hook_strength, rms_db_frames
from cliprank.score import heatmap_scores, position_scores, rule_scores, zscore
from cliprank.transcript import Sentence, Word


def sentence(start, end, text):
    toks = text.split()
    step = (end - start) / len(toks)
    return Sentence([Word(start + i * step, start + (i + 0.9) * step, t) for i, t in enumerate(toks)])


def ten_second_sentences(n=30):
    return [sentence(10.0 * i, 10.0 * i + 9.5, f"this is sentence number {i}.") for i in range(n)]


# --- candidates ---------------------------------------------------------------

def test_candidates_respect_length_bounds_and_sentence_edges():
    sents = ten_second_sentences()
    cands = make_candidates(sents, min_s=20, max_s=60)
    assert cands
    for c in cands:
        assert 20 <= c.duration <= 60
        assert c.start == sents[c.first].start and c.end == sents[c.last].end


def test_promo_and_outro_sentences_are_never_clipped():
    sents = ten_second_sentences(10)
    sents[7] = sentence(70.0, 79.5, "Do you agree? Let me know in the comments below.")
    cands = drop_promo(make_candidates(sents, min_s=20, max_s=60), sents)
    assert cands and all(not (c.first <= 7 <= c.last) for c in cands)
    assert PROMO.search("This video is sponsored by Squarespace")
    assert PROMO.search("thanks to my Patreon and Ko-fi members")
    assert not PROMO.search("the subscription model changed how software is sold")
    assert not PROMO.search("the comments section of the report was redacted")


def test_candidates_skip_the_intro():
    cands = make_candidates(ten_second_sentences(), skip_before=60)
    assert min(c.start for c in cands) >= 60


def test_intro_cutoff_rule():
    assert intro_cutoff(300) == 60       # short video: at least 60 s
    assert intro_cutoff(1800) == 180     # long video: 10%
    assert intro_cutoff(90) == 45        # never more than half the video


def test_sentence_longer_than_max_gives_no_candidate():
    assert make_candidates([sentence(0, 70, "one very long sentence.")], max_s=60) == []


# --- greedy pick --------------------------------------------------------------

def test_pick_top_never_returns_overlapping_clips():
    rng = np.random.default_rng(0)
    cands = make_candidates(ten_second_sentences(), min_s=20, max_s=60)
    for _ in range(50):
        chosen = pick_top(cands, rng.random(len(cands)), k=5)
        for a, b in itertools.combinations(chosen, 2):
            assert not overlaps(cands[a], cands[b])


def test_pick_top_takes_the_best_first_and_skips_overlaps():
    cands = [Candidate(0, 30, 0, 0), Candidate(20, 50, 1, 1), Candidate(40, 70, 2, 2)]
    assert pick_top(cands, [0.5, 0.9, 0.1], k=3) == [1]          # 1 overlaps both others
    assert pick_top(cands, [0.9, 0.5, 0.8], k=3) == [0, 2]


def test_touching_clips_do_not_overlap():
    assert not overlaps(Candidate(0, 30, 0, 0), Candidate(30, 60, 1, 1))


def test_pick_top_ties_keep_the_earlier_candidate():
    cands = [Candidate(0, 30, 0, 0), Candidate(10, 40, 1, 1)]
    assert pick_top(cands, [1.0, 1.0], k=1) == [0]


# --- features -----------------------------------------------------------------

def test_rms_frames_are_louder_for_louder_audio():
    quiet = rms_db_frames(np.full(16000, 0.01, dtype=np.float32))
    loud = rms_db_frames(np.full(16000, 0.5, dtype=np.float32))
    assert len(quiet) == 10 and loud.mean() > quiet.mean() + 30


def test_hook_strength_rewards_questions_and_you():
    plain = hook_strength(sentence(0, 3, "the weather was fine that day."))
    hook = hook_strength(sentence(0, 3, "why do you never save 50 rupees?"))
    assert hook > plain


def test_hindi_question_word_counts_as_question():
    assert hook_strength(sentence(0, 3, "क्या आप जानते हैं")) >= 1.0


def test_feature_arrays_match_candidate_count_and_are_rates():
    sents = ten_second_sentences()
    sents[5] = sentence(50, 59.5, "and then what did I do?")
    cands = make_candidates(sents, min_s=20, max_s=40)
    feats = candidate_features(cands, sents, rms_db_frames(np.zeros(300 * 16000, dtype=np.float32)))
    assert set(feats) == set(FEATURE_NAMES)
    assert all(len(v) == len(cands) for v in feats.values())
    starts_at_5 = [i for i, c in enumerate(cands) if c.first == 5]
    assert all(feats["dangling_start"][i] == 1.0 for i in starts_at_5)
    assert all(feats["questions"][i] > 0 for i in starts_at_5)
    assert np.all((feats["pause_ratio"] >= 0) & (feats["pause_ratio"] <= 1))


# --- scorers ------------------------------------------------------------------

def test_zscore_of_constant_is_zero():
    assert np.all(zscore(np.ones(5)) == 0)


def test_rule_scores_follow_the_weight_signs():
    feats = {"hook": np.array([0.0, 2.0]), "dangling_start": np.array([1.0, 0.0])}
    scores = rule_scores(feats, weights={"hook": 1.0, "dangling_start": -1.0})
    assert scores[1] > scores[0]


def test_heatmap_score_is_time_weighted_mean():
    heat = [[0, 10, 0.0], [10, 20, 1.0], [20, 30, 0.5]]
    cands = [Candidate(5, 15, 0, 0), Candidate(10, 30, 0, 0), Candidate(40, 50, 0, 0)]
    assert heatmap_scores(cands, heat) == pytest.approx([0.5, 0.75, 0.0])


def test_position_prefers_earlier():
    cands = [Candidate(100, 130, 0, 0), Candidate(70, 100, 0, 0)]
    assert pick_top(cands, position_scores(cands), k=1) == [1]


def test_stretches_already_posted_are_left_out():
    cands = make_candidates(ten_second_sentences(10), min_s=20, max_s=30)
    left = drop_used(cands, [(30.0, 60.0)])
    assert left and all(c.end <= 29.0 or c.start >= 61.0 for c in left)
    assert drop_used(cands, []) == cands
