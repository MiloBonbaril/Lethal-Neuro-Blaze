"""Extract the character portraits from your own LLBlaze installation.

    uv run --no-project --python 3.12 --with UnityPy python tools/portraits.py [game folder]

The game files are only read. The images go to your user cache, outside this
repository: do not commit or redistribute them.
"""

import os
import sys
from pathlib import Path

import UnityPy

NAMES = "kid robot candy boom croc pong boss cop electro skate graf bag".split()


def main():
    game = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else Path.home() / ".local/share/Steam/steamapps/common/LLBlaze"
    )
    out = (
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        / "lethal-neuro-blaze/portraits"
    )
    out.mkdir(parents=True, exist_ok=True)
    wanted = {f"{name}_portrait": name for name in NAMES}
    # Dust & Ashes is a DLC stored in its own bundle.
    for bundle in ("menu_sprites", "characters/bag"):
        path = game / "Bundles" / bundle
        if not path.is_file():
            print(f"Absent : {path}")
            continue
        for item in UnityPy.load(str(path)).objects:
            if item.type.name == "Sprite" and item.peek_name() in wanted:
                name = wanted.pop(item.peek_name())
                item.read().image.save(out / f"{name}.png")
    print(f"{len(NAMES) - len(wanted)}/{len(NAMES)} portraits dans {out}")
    if wanted:
        print("Avatars originaux pour :", ", ".join(wanted.values()))


if __name__ == "__main__":
    main()
