import pandas as pd
import pytest

from electricity_moe.data.entsoe import parse_market_xml
from electricity_moe.data.errors import FutureInformationError
from electricity_moe.data.idaep_snapshots import WEATHER_FEATURES, snapshots, verify_snapshots
from electricity_moe.data.phase6_sources import idaep_availability, parse_idaep
from electricity_moe.features.expert_inputs import DA_PRICE, ID_PRICE, ISSUE


def test_idaep_preserves_utc_and_waits_until_after_the_berlin_release_day():
    contents = b"Date;From;Zone;To;Zone;ID AEP in EUR/MWh\n" + (
        b"30.03.2025;01:30;UTC;01:45;UTC;-5,15\n30.03.2025;01:45;UTC;02:00;UTC;\n"
    )
    frame = parse_idaep(contents)
    assert frame["actual_price"].iloc[0] == -5.15
    assert pd.isna(frame["actual_price"].iloc[1])
    assert frame["target_observed_at"].eq(pd.Timestamp("2025-03-31T22:00Z")).all()


def test_point_in_time_weather_ignores_future_revisions_and_rejects_bad_rows():
    delivery = pd.date_range("2026-01-03T11:00Z", periods=2, freq="D")
    target = pd.DataFrame({"delivery_start": delivery, "actual_price": [25, 30]})
    target["delivery_end"] = target["delivery_start"] + pd.Timedelta(minutes=15)
    target["target_observed_at"] = idaep_availability(target["delivery_start"])
    auction = pd.DataFrame(
        {
            "delivery_start": delivery,
            DA_PRICE: [18, 30],
            "auction_available_at": delivery.floor("D"),
        }
    )
    issue = delivery[0] - pd.Timedelta(hours=1)
    before = issue - pd.Timedelta(hours=1)
    after = issue + pd.Timedelta(minutes=1)
    weather = pd.DataFrame(
        [
            {
                "valid_hour": delivery[0],
                "initialization_time": clock - pd.Timedelta(hours=8),
                "available_at": clock,
                **dict.fromkeys(WEATHER_FEATURES.values(), wind),
            }
            for clock, wind in [(before, 7.0), (after, 900.0)]
        ]
    )
    known = snapshots(target, auction, weather)
    assert known["wind_speed_ms"].iloc[0] == 7.0
    assert known[ID_PRICE].isna().iloc[:96].all()
    with pytest.raises(FutureInformationError, match="wind_speed_ms"):
        verify_snapshots(
            known.assign(wind_speed_ms_available_at=known[ISSUE] + pd.Timedelta("1min"))
        )
    with pytest.raises(FutureInformationError, match=r"D\+1"):
        verify_snapshots(
            known.assign(target_observed_at=known["delivery_end"] + pd.Timedelta("1h"))
        )
    with pytest.raises(FutureInformationError, match="dissemination"):
        snapshots(target, auction, weather.assign(available_at=weather["initialization_time"]))


def test_entsoe_keeps_auction_sequence_and_expands_only_observed_period():
    xml = b"""<Publication_MarketDocument xmlns="urn:publication">
    <mRID>receipt</mRID><revisionNumber>1</revisionNumber>
    <createdDateTime>2026-12-25T00:00Z</createdDateTime><type>A44</type>
    <TimeSeries><mRID>test</mRID><auction.type>A01</auction.type><curveType>A03</curveType>
    <classificationSequence_AttributeInstanceComponent.position>1</classificationSequence_AttributeInstanceComponent.position>
    <Period><timeInterval><start>2026-01-01T00:00Z</start><end>2026-01-01T01:00Z</end>
    </timeInterval><resolution>PT15M</resolution>
    <Point><position>2</position><price.amount>-5.15</price.amount></Point>
    <Point><position>4</position><price.amount>7.5</price.amount></Point>
    </Period></TimeSeries></Publication_MarketDocument>"""
    frame = parse_market_xml(xml)
    assert frame["auction_sequence"].eq("1").all()
    assert frame["value"].isna().iloc[0]
    assert frame["value"].iloc[1:].tolist() == [-5.15, -5.15, 7.5]
    assert "available_at" not in frame
