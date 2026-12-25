import pytest

from pixvault import takedown

GOOD = dict(name="A. Person", email="a@example.com", platform="Example", links=["https://example.com/p/1"], confirmed=True, original="A selfie from June")


@pytest.mark.parametrize("route", takedown.ROUTES)
def test_every_route_has_what_it_needs(route):
    result = takedown.write(takedown.Notice(route=route, **GOOD), "1 July 2026")
    text = result["text"]
    for part in ("To: Example", "https://example.com/p/1", "Signed: A. Person", "Contact: a@example.com"):
        assert part in text
    assert "None" not in text and "{" not in text
    assert result["deadline"] and result["next"]


def test_required_statements():
    text = lambda r: takedown.write(takedown.Notice(route=r, **GOOD), "today")["text"]
    assert "good faith belief" in text("us_intimate") and "48 hours" in text("us_intimate")
    assert "bona fide belief" in text("eu")
    assert "penalty of perjury" in text("copyright")


def test_acting_for_someone_else():
    text = takedown.write(takedown.Notice(route="general", representing="B. Friend", **GOOD), "today")["text"]
    assert "authorised to act for B. Friend" in text
    assert "I am the person shown" not in text


def test_each_missing_detail_is_named():
    with pytest.raises(takedown.NoticeError) as err:
        takedown.write(takedown.Notice(route="copyright", name="", email="nope", platform="", links=["javascript:alert(1)"]), "today")
    assert set(err.value.fields) == {"name", "email", "platform", "links", "original", "confirmed"}
