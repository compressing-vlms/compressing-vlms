"""The table reader on a small page in the shape that arXiv's LaTeXML converter produces."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "survey" / "evidence"))
from htmltables import grid, number, read  # noqa: E402

PAGE = """<html><body><article>
<p>Intro text.</p>
<figure class="ltx_table"><figcaption>Table 1: Results on LLaVA-1.5-7B.</figcaption>
<table class="ltx_tabular">
<tr><td>Method</td><td>GQA</td><td><span class="ltx_tabular"><span class="ltx_tr"><span class="ltx_td">Avg.</span></span></span></td></tr>
<tr><td colspan="3">Retain 64 Tokens (↓ 88.9%)</td></tr>
<tr><td rowspan="2">FastV</td><td><b>46.1</b></td><td>85.4%</td></tr>
<tr><td>(−9.2)</td><td>1,862</td></tr>
</table></figure>
<section class="ltx_bibliography"><p>Reference list.</p></section>
</article></body></html>"""


class TestRead(unittest.TestCase):
    def setUp(self):
        self.path = Path(__file__).with_name("_page.html")
        self.path.write_text(PAGE)

    def tearDown(self):
        self.path.unlink()

    def test_nested_header_and_spans(self):
        d = read(self.path)
        self.assertEqual(len(d["tables"]), 1)
        g = d["tables"][0]["grid"]
        self.assertEqual(g[0], ["Method", "GQA", "Avg."])               # the nested header stays one cell
        self.assertEqual(g[1], ["Retain 64 Tokens (↓ 88.9%)"] * 3)       # colspan
        self.assertEqual(g[3][0], "FastV")                              # rowspan
        self.assertIn("Results on LLaVA-1.5-7B", d["tables"][0]["caption"])
        self.assertIn("Intro text", d["text"])
        self.assertNotIn("Reference list", d["text"])

    def test_numbers(self):
        self.assertEqual(number("46.1"), 46.1)
        self.assertEqual(number("1,862"), 1862.0)
        self.assertEqual(number("85.4%"), 85.4)
        self.assertEqual(number("−9.2"), -9.2)
        self.assertIsNone(number("FastV"))

    def test_grid(self):
        self.assertEqual(grid([[("a", 2, 1), ("b", 1, 1)], [("c", 1, 1)]]), [["a", "b"], ["a", "c"]])


if __name__ == "__main__":
    unittest.main()
