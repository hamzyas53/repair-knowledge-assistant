"""Store the lookup secrets in Supabase and the Space. The owner runs this in a terminal."""

import json
import secrets
import subprocess
from getpass import getpass
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / ".check-deps/supabase/supabase.exe"
PROJECT = "repair-knowledge-assistant"
SPACE = "hmzysn/repair-knowledge-assistant"


def find_project(listing: str) -> str:
    projects = json.loads(listing[listing.index("{") :])["projects"]
    refs = [project["ref"] for project in projects if project["name"] == PROJECT]
    if len(refs) != 1:
        raise SystemExit(f"Create one Supabase project named {PROJECT}, then run this again.")
    return refs[0]


def main() -> None:
    from huggingface_hub import HfApi

    listing = subprocess.run(
        [CLI, "projects", "list", "--output-format", "json"],
        capture_output=True,
        text=True,
        check=True,
    )
    ref = find_project(listing.stdout)
    space = HfApi()
    if space.whoami()["name"] != SPACE.split("/")[0]:
        raise SystemExit("Sign in to the Hugging Face account that owns the Space.")
    print(f"Supabase project {ref}. Hugging Face Space {SPACE}.")
    key = getpass("OpenRouter API key (hidden): ").strip()
    if not key.startswith("sk-or-") or not key.isascii() or not key.isprintable():
        raise SystemExit("That is not an OpenRouter key. Nothing was changed.")
    lookup = {
        "REPAIR_LOOKUP_URL": f"https://{ref}.supabase.co/functions/v1/repair-lookup",
        "REPAIR_LOOKUP_SECRET": secrets.token_urlsafe(48),
    }
    with TemporaryDirectory() as folder:
        file = Path(folder) / "secrets.env"
        file.write_text(
            f"OPENROUTER_API_KEY={key}\n"
            f"REPAIR_LOOKUP_SECRET={lookup['REPAIR_LOOKUP_SECRET']}\n"
            "REPAIR_LIVE_ENABLED=false\n",
            encoding="utf-8",
        )
        subprocess.run(
            [CLI, "secrets", "set", f"--remote={ref}", "--env-file", str(file)], check=True
        )
    # The release checks read the Git-ignored copy. It has no OpenRouter key.
    (ROOT / ".env").write_text(
        "".join(f"{name}={value}\n" for name, value in lookup.items()), encoding="utf-8"
    )
    for name, value in lookup.items():
        space.add_space_secret(SPACE, name, value)
    print("Done. The secrets are stored and live calls are still off.")


if __name__ == "__main__":
    main()
