"""
Contract tests: the fake Ambient answers pages the way the real API does.

`tests/fixtures/ambient/contract.json` holds real page answers recorded by
`tests/fixtures/probe_ambient.py`: for each request, its `endDate` and `limit`,
the status, and the `dateutc` of each row served. Each case here gives the fake
every recorded row as its history, asks it the same request through the Ambient
client, and checks it answers the same rows, or fails the same way.

Re-record with the probe when the API changes; these tests then show where the
fake no longer matches.
"""

import json
from pathlib import Path

import pytest

from lookout.api import ambient_client
from tests.fixtures.ambient import AmbientReplay
from tests.fixtures.archive import FAKE_MAC

CONTRACT = json.loads(
    (Path(__file__).parent / "fixtures" / "ambient" / "contract.json").read_text()
)
PAGE_CASES = {
    name: case for name, case in CONTRACT["cases"].items() if case["status"] == 200
}
ERROR_CASES = {
    name: case for name, case in CONTRACT["cases"].items() if case["status"] != 200
}


@pytest.fixture
def recorded(ambient_replay: AmbientReplay) -> AmbientReplay:
    """
    Serve every recorded row as the default station's history.

    :param ambient_replay: The fake Ambient.
    :return: The fake, holding the recorded rows.
    """
    ambient_replay.history = [{"dateutc": t} for t in CONTRACT["rows"]]
    return ambient_replay


@pytest.mark.parametrize("name", sorted(PAGE_CASES))
def test_the_fake_serves_the_recorded_page(recorded: AmbientReplay, name: str) -> None:
    """
    The fake answers a page request with the rows the real API served.

    :param recorded: The fake, holding the recorded rows.
    :param name: The recorded case.
    """
    case = PAGE_CASES[name]
    rows = ambient_client.get_device_history_raw(
        FAKE_MAC, limit=case["limit"], end_date=case["endDate"], strict=True
    )
    assert [row["dateutc"] for row in rows] == case["dateutc"]


@pytest.mark.parametrize("name", sorted(ERROR_CASES))
def test_the_fake_refuses_what_the_api_refuses(
    recorded: AmbientReplay, name: str
) -> None:
    """
    The fake fails a request the real API refused, with the same status.

    :param recorded: The fake, holding the recorded rows.
    :param name: The recorded case.
    """
    case = ERROR_CASES[name]
    with pytest.raises(ambient_client.AmbientRequestError, match=str(case["status"])):
        ambient_client.get_device_history_raw(
            FAKE_MAC, limit=case["limit"], end_date=case["endDate"], strict=True
        )


def test_the_recording_holds_no_station_identity() -> None:
    """The contract file keeps only request ends, statuses and row times."""
    allowed = {"endDate", "limit", "status", "dateutc", "error"}
    assert set(CONTRACT) == {"probed", "rows", "cases"}
    for case in CONTRACT["cases"].values():
        assert set(case) <= allowed
