import json

from ai_engine.cli import main


def test_cli_info(capsys):
    assert main(["info"]) == 0
    assert "HumaniseAI" in capsys.readouterr().out


def test_cli_detect_writes_reports(tmp_path, capsys):
    source = tmp_path / "input.txt"
    source.write_text(
        "Furthermore, it is important to note that the framework plays a crucial role."
    )
    assert main(["detect", str(source), "--output-dir", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert "Score:" in output
    reports = list(tmp_path.glob("HAI-DX4K-*.json"))
    assert reports
    payload = json.loads(reports[0].read_text())
    assert payload["metadata"]["word_count"] > 0


def test_cli_evaluate(tmp_path, capsys):
    source = tmp_path / "input.txt"
    source.write_text("Furthermore, we utilize this method. The committee comprises numerous members.")
    assert main(["evaluate", str(source), "--modes", "human_written,simple"]) == 0
    output = capsys.readouterr().out
    assert "human_written" in output
    assert "simple" in output


def test_cli_write_with_config(tmp_path, capsys):
    source = tmp_path / "input.txt"
    source.write_text("Furthermore, we utilize this method.")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"mode": "simple", "language": "american_english"}))
    assert main(["write", str(source), "--config", str(config)]) == 0
    assert "use" in capsys.readouterr().out.lower()


def test_cli_storage_reports_and_clears_cache(capsys):
    assert main(["storage", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert {"database", "cache"} <= set(payload)
    assert payload["database"]["journal_mode"]

    assert main(["storage", "--clear-cache", "--namespace", "writing"]) == 0
    assert "Cleared" in capsys.readouterr().out
