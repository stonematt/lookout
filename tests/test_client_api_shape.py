"""
test_client_api_shape.py: What `/api/v1` promised keeps its shape (ADR-0012).

An installed app reads `/api/v1/dashboard` and `/api/v1/stations`, and cannot
be fixed quickly. `tests/golden/frozen/client-api-v1.json` records every field
it was promised, by path, with the JSON types each may hold. These tests fail
when a promised field is gone, changes type, or can be null where it never
was. A field added since passes.

The record is not a golden: no command regenerates it. When a test here
fails, the change is breaking for installed apps. Make it additive, or give
v1 its own document first (ADR-0012, point 4) and point `V1_DOCUMENTS` at it.
Add a new field's line to the record by hand once a client reads it.

The record holds types, not values: a new or renamed word in a field that
holds words ("above", "rain_event") passes here.
"""

import json
import typing
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Set

import pytest

from lookout.snapshot.model import Snapshot, Station
from lookout.snapshot.station_index import StationIndex

Shape = Dict[str, FrozenSet[str]]

GOLDEN = Path(__file__).parent / "golden"
RECORD = GOLDEN / "frozen" / "client-api-v1.json"

# Each v1 document: the class it is built from, and its published goldens.
V1_DOCUMENTS = {
    "dashboard": (Snapshot, "snapshots/*.dashboard.json"),
    "stations": (StationIndex, "stations/*.stations.json"),
}
V1_SCHEMA_VERSIONS = {"dashboard": 5, "stations": 1}
SCALARS = {
    bool: "boolean",
    int: "integer",
    float: "number",
    str: "string",
    type(None): "null",
}
# The document's own head, and the coordinates no document publishes.
HEAD: Shape = {
    "schema_version": frozenset({"integer"}),
    "kind": frozenset({"string"}),
}
UNPUBLISHED = {(Station, "location")}


def declared_shape(cls: type) -> Shape:
    """
    The shape of the document a dataclass publishes, from its annotations.

    :param cls: The dataclass.
    :return: Each field's path and the JSON types it may hold. `a.b` is a
        field of an object, `a[]` an item of a list.
    """
    shape: Dict[str, Set[str]] = {}

    def note(hint: Any, path: str) -> None:
        origin, args = typing.get_origin(hint), typing.get_args(hint)
        kinds = shape.setdefault(path, set())
        if is_dataclass(hint):
            kinds.add("object")
            fields(hint, f"{path}.")
        elif origin is typing.Union:
            for arg in args:
                note(arg, path)
        elif origin is typing.Literal:
            kinds.update(SCALARS[type(arg)] for arg in args)
        elif origin is tuple:
            kinds.add("array")
            for arg in args:
                if arg is not Ellipsis:
                    note(arg, f"{path}[]")
        else:
            kinds.add(SCALARS[hint])

    def fields(owner: Any, prefix: str) -> None:
        for name, hint in typing.get_type_hints(owner).items():
            if (owner, name) not in UNPUBLISHED:
                note(hint, f"{prefix}{name}")

    fields(cls, "")
    return {**HEAD, **{path: frozenset(kinds) for path, kinds in shape.items()}}


def fits(kinds: FrozenSet[str], promised: FrozenSet[str]) -> bool:
    """
    Whether a reader of the promised types can read these.

    :param kinds: The types a field holds now.
    :param promised: The types it was promised to hold.
    :return: True when each is promised; an integer is also a number.
    """
    return all(
        k in promised or (k, "number" in promised) == ("integer", True) for k in kinds
    )


def breaks(promised: Shape, now: Shape) -> List[str]:
    """
    What a reader of the promised shape can no longer read.

    :param promised: The recorded shape.
    :param now: The shape now.
    :return: One line for each broken field; empty when none is.
    """
    lines = []
    for path, kinds in promised.items():
        if path not in now:
            lines.append(f"{path} is gone")
        elif not fits(now[path], kinds):
            lines.append(f"{path} was {sorted(kinds)}, is {sorted(now[path])}")
    return lines


def published_breaks(promised: Shape, document: Dict[str, Any]) -> List[str]:
    """
    Where a published document departs from the promised shape.

    :param promised: The recorded shape.
    :param document: The parsed document.
    :return: One line for each missing field or unpromised type.
    """
    lines: List[str] = []
    children: Dict[str, List[str]] = {}
    for path in promised:
        parent, _, name = path.rpartition(".")
        if not name.endswith("[]"):
            children.setdefault(parent, []).append(name)

    def check(value: Any, path: str) -> None:
        if path and path not in promised:
            return
        kind = {dict: "object", list: "array"}.get(type(value)) or SCALARS[type(value)]
        if path and not fits(frozenset({kind}), promised[path]):
            lines.append(f"{path} is {kind}, promised {sorted(promised[path])}")
        if isinstance(value, dict):
            for name in children.get(path, []):
                child = f"{path}.{name}" if path else name
                if name in value:
                    check(value[name], child)
                else:
                    lines.append(f"{child} is missing")
        if isinstance(value, list):
            for item in value:
                check(item, f"{path}[]")

    check(document, "")
    return lines


def recorded(name: str) -> Shape:
    """
    The shape v1 promised for a document.

    :param name: "dashboard" or "stations".
    :return: The record.
    """
    record = json.loads(RECORD.read_text())[name]
    return {path: frozenset(kinds.split("|")) for path, kinds in record.items()}


@pytest.mark.parametrize("name", sorted(V1_DOCUMENTS))
def test_every_promised_field_keeps_its_type(name: str) -> None:
    cls, _ = V1_DOCUMENTS[name]

    assert breaks(recorded(name), declared_shape(cls)) == []


@pytest.mark.parametrize("name", sorted(V1_DOCUMENTS))
def test_published_documents_hold_what_was_promised(name: str) -> None:
    documents = [
        json.loads(path.read_text())
        for path in sorted(GOLDEN.glob(V1_DOCUMENTS[name][1]))
    ]

    assert documents
    for document in documents:
        assert document["schema_version"] == V1_SCHEMA_VERSIONS[name]
        assert published_breaks(recorded(name), document) == []


class TestWhatCountsAsBreaking:
    promised: Shape = {
        "at_ms": frozenset({"integer"}),
        "rain_in": frozenset({"number", "null"}),
    }

    def test_an_added_field_does_not(self) -> None:
        now = {**self.promised, "new": frozenset({"string"})}

        assert breaks(self.promised, now) == []

    def test_a_removed_field_does(self) -> None:
        now = {"at_ms": self.promised["at_ms"]}

        assert breaks(self.promised, now) == ["rain_in is gone"]

    @pytest.mark.parametrize("kind", ["string", "number", "null"])
    def test_a_type_an_integer_reader_cannot_take_does(self, kind: str) -> None:
        now = {**self.promised, "at_ms": frozenset({"integer", kind})}

        assert len(breaks(self.promised, now)) == 1

    def test_a_narrower_type_does_not(self) -> None:
        now = {**self.promised, "rain_in": frozenset({"integer"})}

        assert breaks(self.promised, now) == []

    def test_a_document_that_lacks_a_field_or_retypes_it_does(self) -> None:
        assert published_breaks(self.promised, {"at_ms": "soon"}) == [
            "at_ms is string, promised ['integer']",
            "rain_in is missing",
        ]
