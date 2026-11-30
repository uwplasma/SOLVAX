"""Every public name is documented: API page, inputs and outputs, README entry.

Infrastructure test, no physics anchor. It reads the sources only, without building
Sphinx. Rules:

* every name in ``solvax.__all__`` is a plain function or class defined in a module
  that ``docs/api.md`` or a page of ``docs/api/*.md`` renders with ``automodule`` and
  ``:members:``, or is named in an explicit ``auto*::`` directive (constants, wrapped
  functions);
* every public function names each of its parameters in an ``Args:`` section and,
  unless it is annotated ``-> None``, has a ``Returns:`` section;
* every public class (result container, configuration, operator) names each of its
  fields (or, for other classes, its constructor parameters) in an ``Attributes:``
  or ``Args:`` section;
* every name in ``solvax.__all__`` has its own row in a ``README.md`` table.
"""

import dataclasses
import inspect
import re
from pathlib import Path

import solvax

ROOT = Path(__file__).resolve().parents[1]
API_SOURCES = [ROOT / "docs" / "api.md", *sorted((ROOT / "docs" / "api").glob("*.md"))]
PAGES = "\n".join(p.read_text() for p in API_SOURCES)


def _owner(name):
    return getattr(getattr(solvax, name), "__module__", None)


def _section(doc, titles):
    """Text of the Google-style sections whose heading is in ``titles``."""
    parts = re.split(r"^(\w[\w ]*):\s*$", doc, flags=re.M)
    return "\n".join(parts[i + 1] for i in range(1, len(parts), 2) if parts[i] in titles)


def _fields(obj):
    if hasattr(obj, "_fields"):
        return list(obj._fields)
    if dataclasses.is_dataclass(obj):
        return [f.name for f in dataclasses.fields(obj) if not f.name.startswith("_")]
    return [p for p in inspect.signature(obj).parameters if p != "self"]


def _missing_io(name):
    obj = getattr(solvax, name)
    doc = inspect.getdoc(obj) or ""
    if inspect.isclass(obj):
        text = _section(doc, {"Attributes", "Args"})
        return [f for f in _fields(obj) if not re.search(rf"\b{f}\b", text)]
    if not callable(obj):
        return []
    params = [p for p in inspect.signature(obj).parameters if p != "self"]
    text = _section(doc, {"Args"})
    gaps = [p for p in params if not re.search(rf"\b{p}\b", text)]
    returns = inspect.signature(obj).return_annotation
    if returns not in (None, "None") and not _section(doc, {"Returns", "Yields"}).strip():
        gaps.append("Returns")
    return gaps


def _rendered_by_automodule(name, automodules):
    obj = getattr(solvax, name)
    plain = inspect.isfunction(obj) or inspect.isclass(obj)
    return plain and _owner(name) in automodules


def test_every_public_name_has_an_api_page():
    automodules = set(re.findall(r"automodule:: (\S+)\s*\n(?:\s+:[^\n]*\n)*?\s+:members:", PAGES))
    directives = set(re.findall(r"\.\. auto\w+:: solvax\.(?:\w+\.)*(\w+)\s*$", PAGES, re.M))
    missing = [
        n
        for n in solvax.__all__
        if not _rendered_by_automodule(n, automodules) and n not in directives
    ]
    assert not missing, missing


def test_every_public_callable_documents_inputs_and_outputs():
    gaps = {n: g for n in solvax.__all__ if (g := _missing_io(n))}
    assert not gaps, "\n".join(f"{n}: {g}" for n, g in sorted(gaps.items()))


def test_every_public_name_is_in_the_readme():
    readme = (ROOT / "README.md").read_text()
    missing = [
        n for n in solvax.__all__ if not re.search(rf"^\| `{re.escape(n)}` \|", readme, re.M)
    ]
    assert not missing, missing
