import pytest

from app.answer import (
    NO_EVIDENCE,
    HistoryTurn,
    Source,
    build_messages,
    claim_for_verification,
    is_not_found,
    normalize_citations,
)
from tests.conftest import ingest_text

PAPER = (
    "The transformer model was trained for 20 epochs with the Adam optimizer. "
    "The learning rate was 0.001 and the batch size was 64. "
    "The final model reached 91 percent accuracy on the benchmark."
)


def run(services, question, **kw):
    events = list(services.answers.answer(question, **kw))
    assert events[0]["type"] == "sources"
    return events[0]["sources"], events[-1]


# --- pure helpers -------------------------------------------------------


def test_normalize_citations_variants():
    text, used, invalid = normalize_citations("A [1, 2]. B [Source 3]. C [2-3]. D [9]. E [1;2 and 3].", 3)
    assert text == "A [1][2]. B [3]. C [2][3]. D. E [1][2][3]."
    assert used == [1, 2, 3]
    assert invalid == [9]


@pytest.mark.parametrize(
    "sentence,expected",
    [
        ("The review concluded that patients with RPD decline faster [2][3].", "Patients with RPD decline faster."),
        (
            "According to the UG Ordinance, students must attend 75% of lectures [1].",
            "Students must attend 75% of lectures.",
        ),
        ("Additionally, the authors found that Adam was used [1].", "Adam was used."),
        ("- The study reports a 91% accuracy [1]", "A 91% accuracy"),
        ("The model reached 91% accuracy [1].", "The model reached 91% accuracy."),
        ("The results were significant [1].", "The results were significant."),
        ("The work involves training a small CNN [1].", "Training a small CNN."),
    ],
)
def test_claim_for_verification_strips_framing(sentence, expected):
    assert claim_for_verification(sentence) == expected


def test_detached_citations_are_reattached():
    text, used, _ = normalize_citations("First point.\n\n[1] [2]\n- Second point. [2]\nThird [1], [2].", 2)
    assert text == "First point [1][2].\n- Second point [2].\nThird [1][2]."
    assert used == [1, 2]


def test_is_not_found():
    assert is_not_found("I couldn't find this in your documents.")
    assert is_not_found("The sources do not contain information about that.")
    assert not is_not_found("The model was trained with Adam [1].")


def test_build_messages_respects_budget_and_strips_old_citations(settings):
    settings.max_context_chars = 250
    sources = [Source(n=i, kind="document", title=f"Doc {i}", text="x" * 200, page=i) for i in range(1, 4)]
    history = [HistoryTurn("user", "Earlier question"), HistoryTurn("assistant", "Earlier answer [2].")]
    msgs = build_messages("Now?", sources, history, settings)
    assert msgs[0]["role"] == "system"
    assert msgs[1:3] == [
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer."},
    ]
    user = msgs[-1]["content"]
    assert "[1] Doc 1 — page 1" in user and "[2]" not in user  # second source exceeds the budget
    assert user.endswith("Question: Now?")


# --- service ------------------------------------------------------------


def test_no_evidence_answers_without_calling_llm(services, fakes):
    ingest_text(services, "paper.txt", PAPER)
    sources, done = run(services, "Who won the football world cup?")
    assert sources == []
    assert done["grounding"] == "no_evidence" and done["answer"] == NO_EVIDENCE
    assert fakes["llm"].calls == []


def test_cited_answer_is_verified(services, fakes):
    ingest_text(services, "paper.txt", PAPER)
    fakes["llm"].reply = "The transformer was trained with the Adam optimizer [1]."
    sources, done = run(services, "Which optimizer trained the transformer model?")
    assert sources[0]["kind"] == "document" and sources[0]["filename"] == "paper.txt"
    assert done["grounding"] == "cited"
    assert done["cited_sources"] == [1]
    assert done["flagged_sentences"] == []
    assert done["evidence"] in {"strong", "moderate"}


def test_unsupported_cited_sentence_is_flagged(services, fakes):
    ingest_text(services, "paper.txt", PAPER)
    fakes[
        "llm"
    ].reply = "The transformer was trained with the Adam optimizer [1]. It was funded by a large grant from NASA [1]."
    _, done = run(services, "Which optimizer trained the transformer model?")
    assert done["flagged_sentences"] == ["It was funded by a large grant from NASA [1]."]
    assert any("not clearly stated" in w for w in done["warnings"])


def test_invalid_citations_removed_and_uncited_warned(services, fakes):
    ingest_text(services, "paper.txt", PAPER)
    fakes["llm"].reply = "Adam was used [7]."
    _, done = run(services, "Which optimizer trained the transformer model?")
    assert done["answer"] == "Adam was used."
    assert done["grounding"] == "uncited"
    assert any("non-existent" in w for w in done["warnings"])
    assert any("no citations" in w for w in done["warnings"])


def test_llm_failure_becomes_error_event(services, fakes):
    ingest_text(services, "paper.txt", PAPER)
    fakes["llm"].error = "Cannot reach Ollama"
    events = list(services.answers.answer("Which optimizer trained the transformer model?"))
    assert events[-1] == {"type": "error", "message": "Cannot reach Ollama"}


def test_doc_filter_limits_sources(services, fakes):
    a = ingest_text(services, "a.txt", PAPER)
    b = ingest_text(services, "b.txt", "The transformer model in this other study used the SGD optimizer.")
    sources, _ = run(services, "transformer optimizer", doc_ids=[b.id])
    assert sources and {s["doc_id"] for s in sources} == {b.id}
    sources, _ = run(services, "transformer optimizer", doc_ids=[a.id])
    assert {s["doc_id"] for s in sources} == {a.id}


def test_web_search_is_opt_in_and_labelled(services, fakes):
    fakes["llm"].reply = "Zorblax is a fictional planet [1]."
    sources, done = run(services, "What is Zorblax?")
    assert sources == [] and done["grounding"] == "no_evidence"

    sources, done = run(services, "What is Zorblax?", use_web=True)
    assert [s["kind"] for s in sources] == ["web"] and sources[0]["url"] == "https://example.com"
    assert "(web)" in fakes["llm"].calls[-1][-1]["content"]
    assert done["grounding"] == "cited"


def test_web_search_failure_degrades_gracefully(services, fakes):
    ingest_text(services, "paper.txt", PAPER)
    fakes["search_web"].fail = True
    fakes["llm"].reply = "Adam [1]."
    _, done = run(services, "Which optimizer trained the transformer model?", use_web=True)
    assert done["type"] == "done"
    assert any("Web search failed" in w for w in done["warnings"])


def test_follow_up_question_uses_previous_question(services, fakes):
    ingest_text(services, "paper.txt", PAPER)
    history = [
        HistoryTurn("user", "How was the transformer model trained?"),
        HistoryTurn("assistant", "With Adam [1]."),
    ]
    sources, _ = run(services, "and the learning rate?", history=history)
    assert sources  # "and the learning rate?" alone is too vague; combined with the previous question it matches


def test_short_list_fragments_are_not_claim_checked(services, fakes):
    ingest_text(services, "paper.txt", PAPER)
    fakes["llm"].reply = (
        "Training details:\n- Adam optimizer [1]\n"
        "- Funded by a very large NASA grant for space research purposes overall [1]"
    )
    _, done = run(services, "Which optimizer trained the transformer model?")
    # the short fragment is skipped; the long unsupported list item is still flagged, without its "- " marker
    assert done["flagged_sentences"] == ["Funded by a very large NASA grant for space research purposes overall [1]"]


def test_uncited_sentences_get_citations_from_supporting_source(services, fakes):
    ingest_text(services, "paper.txt", PAPER)
    fakes["llm"].reply = (
        "The transformer model was trained for 20 epochs with the Adam optimizer. "
        "It was funded by a very large grant from NASA."
    )
    _, done = run(services, "Which optimizer trained the transformer model?")
    assert done["answer"] == (
        "The transformer model was trained for 20 epochs with the Adam optimizer [1]. "
        "It was funded by a very large grant from NASA."
    )
    assert done["grounding"] == "cited" and done["cited_sources"] == [1]
    assert done["flagged_sentences"] == ["It was funded by a very large grant from NASA."]


def test_not_found_despite_strong_evidence_is_warned(services, fakes):
    ingest_text(services, "paper.txt", PAPER)
    fakes["llm"].reply = "I couldn't find this in your documents."
    _, done = run(services, "Which optimizer trained the transformer model?")
    assert done["grounding"] == "not_found"
    assert any("closely matching passages were found" in w for w in done["warnings"])


def test_short_list_items_are_cited_when_supported_but_never_flagged(services, fakes):
    ingest_text(services, "paper.txt", PAPER)
    fakes["llm"].reply = "Key points:\n- Trained with the Adam optimizer\n- Funded by a NASA grant"
    _, done = run(services, "Which optimizer trained the transformer model?")
    assert done["answer"] == "Key points:\n- Trained with the Adam optimizer [1]\n- Funded by a NASA grant"
    assert done["flagged_sentences"] == []
