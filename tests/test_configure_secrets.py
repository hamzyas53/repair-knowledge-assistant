import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deploy import configure_secrets as setup

KEY = "sk-or-test-key"


@pytest.mark.parametrize(
    ("project", "key"), [("abc", KEY), ("abc", "pasted-something-else"), ("missing", KEY)]
)
def test_setup_stores_secrets_without_printing_them(tmp_path, monkeypatch, capsys, project, key):
    listing = "Warning: old flag\n" + json.dumps({"projects": [{"ref": "other"}, {"ref": "abc"}]})
    sent, stored = [], {}

    def run(command, **_):
        if "list" in command:
            return SimpleNamespace(stdout=listing)
        assert KEY not in "".join(map(str, command)) and "--remote=abc" in command
        sent.append(Path(command[-1]))
        stored["supabase"] = Path(command[-1]).read_text(encoding="utf-8")

    space = SimpleNamespace(
        whoami=lambda: {"name": "hmzysn"},
        add_space_secret=lambda repo, name, value: stored.update({name: value}),
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda: space))
    monkeypatch.setattr(setup.subprocess, "run", run)
    monkeypatch.setattr(setup, "getpass", lambda _: key)
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["configure_secrets.py", project])
    if (project, key) != ("abc", KEY):
        with pytest.raises(SystemExit, match="Nothing was changed"):
            setup.main()
        assert not stored and not (tmp_path / ".env").exists()
        return
    setup.main()
    secret = stored["REPAIR_LOOKUP_SECRET"]
    assert len(secret) >= 64 and stored["REPAIR_LOOKUP_URL"].startswith("https://abc.supabase.co/")
    assert f"REPAIR_LOOKUP_SECRET={secret}\n" in stored["supabase"]
    assert "REPAIR_LIVE_ENABLED=false" in stored["supabase"] and KEY in stored["supabase"]
    assert KEY not in (tmp_path / ".env").read_text(encoding="utf-8")
    assert not sent[0].exists()
    output = capsys.readouterr().out
    assert secret not in output and KEY not in output
