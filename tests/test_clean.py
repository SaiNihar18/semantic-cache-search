from pipeline import clean

RAW = """From: bob@nasa.gov (Bob)
Subject: Re: F-16 costs
 in 1993
Newsgroups: sci.space

In article <123@host.edu>
alice@host.edu (Alice) writes:
>How much was it?
|> And when?

The F-16 cost $20 million.
Mail me at bob@nasa.gov for the 486 figures.
--
Bob, NASA
"""


def test_headers_and_continuation_lines():
    headers, body = clean.split_message(RAW)
    assert headers["subject"] == "Re: F-16 costs in 1993"
    assert body.startswith("In article")


def test_display_text_keeps_the_article_but_hides_emails():
    text = clean.display_text(clean.split_message(RAW)[1])
    assert "The F-16 cost $20 million.\n" in text
    assert ">How much was it?" in text
    assert "bob@nasa.gov" not in text and "[email]" in text


def test_search_text_is_only_the_authors_words():
    body = clean.search_body(clean.split_message(RAW)[1])
    assert body == "The F-16 cost $20 million. Mail me at for the 486 figures."


def test_attribution_variants():
    for line in ["In article <1@x>, a@b.com (A) writes...", "In article <1@x> Joe writes,", "Joe wrote"]:
        assert clean.search_body(f"{line}\n>quoted\nMy reply.") == "My reply."


def test_ordinary_sentences_are_not_attributions():
    assert clean.search_body("The manual says\nto unplug it first.") == "The manual says to unplug it first."


def test_long_text_after_dashes_is_not_a_signature():
    body = "Intro\n--\n" + "\n".join(f"line {i}" for i in range(30))
    assert "line 29" in clean.search_body(body)


def test_encoded_files_are_removed():
    line = "M" + "9<>'!\"#$%&" * 6
    body = f"Here it is:\nbegin 644 pic.gif\n{line[:61]}\n{line[:61]}\nend\nEnjoy"
    assert clean.display_text(body) == "Here it is:\n[encoded file removed]\nEnjoy"
    assert clean.search_body(body) == "Here it is: Enjoy"
