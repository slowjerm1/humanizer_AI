import json
from pathlib import Path

from ai_engine.lexicon import build_asset_lexicon, export_writing_examples, load_lexicon

FIXTURE = Path(__file__).parent / "fixtures" / "asset"


def test_build_asset_lexicon(tmp_path):
    output = build_asset_lexicon(base=tmp_path, source_dir=FIXTURE, min_count=1, force=True)
    payload = json.loads(output.read_text())
    assert payload["meta"]["license"] == "CC BY-NC 4.0"
    assert payload["substitutions"]["numerous"]["many"] >= 1
    assert payload["substitutions"]["approximately"]["about"] >= 1


def test_load_lexicon_uses_asset(tmp_path):
    output = build_asset_lexicon(base=tmp_path, source_dir=FIXTURE, min_count=1, force=True)
    lexicon = load_lexicon(output)
    assert lexicon.size > 0
    assert "many" in lexicon.candidates("numerous")


def test_export_writing_examples(tmp_path):
    destination = tmp_path / "examples.jsonl"
    export_writing_examples(tmp_path, destination, source_dir=FIXTURE)
    records = [json.loads(line) for line in destination.read_text().splitlines()]
    assert records
    assert records[0]["source_dataset"] == "ASSET"
    assert records[0]["license"] == "CC BY-NC 4.0"