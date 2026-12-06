from pipeline.chunk import spans


def covered(result):
    return {i for a, b in result for i in range(a, b)}


def test_short_text_is_one_piece():
    assert spans([1] * 30, budget=190) == [(0, 30)]


def test_every_word_is_covered_with_overlap_and_within_budget():
    counts = [1 + i % 3 for i in range(1000)]
    result = spans(counts, budget=190)
    assert covered(result) == set(range(1000))
    assert all(sum(counts[a:b]) <= 190 for a, b in result)
    assert all(next_a < b for (_, b), (next_a, _) in zip(result, result[1:]))


def test_a_huge_word_does_not_loop_forever():
    assert covered(spans([5, 900, 5, 5], budget=100)) == {0, 1, 2, 3}


def test_empty_text():
    assert spans([], budget=100) == []
