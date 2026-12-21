import json
from zipfile import ZipFile

import pytest

from evaluation import cross_encoder
from evaluation.blind import export, validate
from evaluation.language import CatalogLanguage
from evaluation.run import HERE, cases
from search.catalog import Catalog
from search.engine import Engine
from search.ranking import eligible_items


def test_catalog_inflection_preserves_names_and_codes():
    language = CatalogLanguage(Engine(Catalog.load(), lexical_only=True))
    assert language.resolve("speakers") == "speaker"
    assert language.resolve("پنجرهها") == "پنجره"
    assert language.resolve("GTX S42") == "gtx s42"


def test_packet_has_no_rankings_and_accepts_explicit_absence(tmp_path):
    catalog = Catalog.load()
    packet = tmp_path / "packet.zip"
    export(catalog, packet)
    with ZipFile(packet) as data:
        records = json.loads(data.read("catalog.json"))
        assert len(records) == len(catalog.products) + len(catalog.posts)
        assert not any("grades" in r or "score" in r for r in records)
        assert json.loads(data.read("judgments.json"))[0]["grades"] == {}
    path = tmp_path / "review.json"
    row = {
        "id": "x",
        "style": "need",
        "language": "en",
        "query": "replacement bicycle wheel",
        "why": "No matching category",
        "grades": {},
    }
    path.write_text(json.dumps([row]))
    assert validate(catalog, path)[0].grades == {}
    row["grades"] = {"unknown": 2}
    path.write_text(json.dumps([row]))
    with pytest.raises(ValueError):
        validate(catalog, path)
    row["grades"] = {}
    row["query"] = cases(catalog)[0].query
    path.write_text(json.dumps([row]))
    with pytest.raises(ValueError):
        validate(catalog, path)


def test_missing_cross_encoder_requires_explicit_download(tmp_path, monkeypatch):
    monkeypatch.setattr(cross_encoder, "FOLDER", tmp_path)
    with pytest.raises(RuntimeError):
        cross_encoder.verify()


def test_experiment_preserves_pools_and_constraints():
    catalog = Catalog.load()
    path = HERE / "challenge-results.json"
    report = json.loads(path.read_bytes())
    for split in ("queries", "spellings", "check", "filtered", "fresh"):
        for row in cases(catalog, split):
            results = report[split]["queries"][row.id]
            eligible, _ = eligible_items(catalog, row.filters)
            assert set(results["cross"]["top10"]) == set(results["current"]["top10"])
            for result in results.values():
                ids = result["top10"]
                assert len(ids) == len(set(ids)) and set(ids) <= eligible
