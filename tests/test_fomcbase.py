from ai_trader.research.fomcbase.text import chair_parts, chunks, lex_scores, parse_transcript

RAW = """June 17, 2026  Chairman Warsh’s Press Conference FINAL
Page 1 of 21
Transcript of Chairman Warsh’s Press Conference
June 17, 2026
CHAIRMAN WARSH.  Good day.  Inflation remains elevated and we stand ready to tighten.
MICHELLE SMITH.  Howard Schneider.
HOWARD SCHNEIDER.  Hi, Chairman.  What about the SEP.  Is it changing?
CHAIRMAN WARSH.  I think it, it depends.  Risks to employment could rise and we may cut.
"""


def test_parse_turns_and_parts():
    turns = parse_transcript(RAW)
    assert [t.speaker for t in turns] == ["CHAIRMAN WARSH", "MICHELLE SMITH", "HOWARD SCHNEIDER", "CHAIRMAN WARSH"]
    chair, opening, answers = chair_parts(turns)
    assert chair == "CHAIRMAN WARSH" and len(opening) == 1 and len(answers) == 1
    assert "SEP" in turns[2].text  # an all-caps acronym ending a sentence is not a speaker


def test_lexicon_signs():
    hawk = lex_scores("Inflation remains elevated and we stand ready to tighten.")
    dove = lex_scores("Downside risks to employment; we may cut as the economy is slowing.")
    assert hawk["hawk_text"] > 0 > dove["hawk_text"]
    assert lex_scores("I think it, it depends")["disfluency_rate"] > 0


def test_chunks_merge_short_tail():
    out = chunks(" ".join(["w"] * 160), 75)
    assert len(out) == 2 and sum(len(c.split()) for c in out) == 160
