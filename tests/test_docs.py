"""The tables in the docs are the ones the results file gives."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("docs_tables", ROOT / "tools" / "docs_tables.py")
docs_tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(docs_tables)


def test_every_table_matches_the_results():
    tables = docs_tables.build()
    seen = set()
    for name in docs_tables.DOCS:
        text = (ROOT / name).read_text()
        assert docs_tables.fill(text, tables) == text, f"{name}: run python tools/docs_tables.py"
        seen |= set(docs_tables.re.findall(r"<!-- table:(\w+) -->", text))
    assert seen == set(tables)


def test_markers_never_swallow_text():
    text = "a\n<!-- table:x -->\n<!-- /table -->\nkeep\n<!-- table:y -->\nold\n<!-- /table -->\nb\n"
    done = docs_tables.fill(text, {"x": "X", "y": "Y"})
    assert done == "a\n<!-- table:x -->\nX\n<!-- /table -->\nkeep\n<!-- table:y -->\nY\n<!-- /table -->\nb\n"
    assert docs_tables.fill(done, {"x": "X", "y": "Y"}) == done
    for broken in ("<!-- table:x -->\nno end\n", "<!-- table:x -->\n<!-- table:y -->\n<!-- /table -->\n"):
        with pytest.raises(ValueError):
            docs_tables.fill(broken, {"x": "X", "y": "Y"})
