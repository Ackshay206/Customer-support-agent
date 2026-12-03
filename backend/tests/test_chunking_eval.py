"""Tests for the chunking eval's answer key, chunkers and scores."""
from evals.answers import covered, plain_document, recall_of, reciprocal_rank, section_spans
from evals.chunking_eval import across_policies, best_threshold_mistakes, separation, strategies


def test_every_answer_passage_is_found_in_the_document():
    plain = plain_document()
    sections = section_spans(plain)
    assert len(sections) == 51
    assert all(plain[s["start"]:s["end"]] in s["text"] for s in sections)


def test_chunks_point_back_at_their_text():
    plain = plain_document()
    assert all(plain[c["start"]:c["end"]] == c["text"] for c in across_policies(400, plain))


def test_only_chunks_that_cross_policies_mix_plans():
    plain = plain_document()
    chunkings = strategies(plain, section_spans(plain))
    assert all(len(c["tiers"]) == 1 for c in chunkings["inside each policy, 400 chars (the app)"])
    assert any(len(c["tiers"]) > 1 for c in chunkings["across policies, 1600 chars"])


def test_covered_counts_overlapping_hits_once_and_recall_needs_most_of_a_passage():
    sections = {"a": {"start": 10, "end": 20}}
    assert covered(sections["a"], [{"start": 0, "end": 15}, {"start": 12, "end": 30}]) == 10
    assert recall_of(["a"], [{"start": 10, "end": 19}], sections) == 1.0
    assert recall_of(["a"], [{"start": 10, "end": 15}], sections) == 0.0


def test_reciprocal_rank_counts_the_first_chunk_that_is_mostly_the_answer():
    sections = {"a": {"start": 100, "end": 200}}
    tail = {"start": 50, "end": 110}       # only 10 of its 60 characters are the answer
    inside = {"start": 120, "end": 180}    # all of it is the answer
    assert reciprocal_rank(["a"], [tail, inside], sections) == 0.5
    assert reciprocal_rank(["a"], [tail], sections) == 0.0


def test_separation_and_threshold_mistakes():
    assert separation([0.8, 0.9], [0.5, 0.6]) == 1.0
    assert best_threshold_mistakes([0.8, 0.9], [0.5, 0.6]) == 0
    assert best_threshold_mistakes([0.6, 0.9], [0.7]) == 1
