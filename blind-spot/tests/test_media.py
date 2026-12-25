"""Film and card texts must quote the same results as the study."""
from pathlib import Path

from test_page import ROOT, pred


def test_film_and_cards_quote_the_results():
    even, eig = (round(100 * pred("c2c", "A3")[k]) for k in ("mean_b", "mean_a"))
    film = (ROOT / "film" / "film.html").read_text(); cards = (ROOT / "cards" / "make_cards.py").read_text()
    for s in (f"{even} 队被骗", f"{eig} 队被骗", f"{even} teams fooled", f"{eig} fooled", f"537,{even},", f"1383,{eig},"):
        assert s in film
    for s in (f"均匀检查为 {even} 队", f"只查能区分的为 {eig} 队", f"{even} teams in 100", f"and {eig} if"):
        assert s in cards
    assert all((ROOT / "film" / f"blind-spot-{l}.mp4").exists() and (ROOT / "cards" / f"cards-{l}.pdf").exists() for l in ("zh", "en"))
