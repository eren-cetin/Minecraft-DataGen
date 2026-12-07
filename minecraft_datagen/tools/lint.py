"""Developer convenience: run ruff lint (with fixes) then formatting.

Exposed as the ``lint`` console script so the whole pipeline is one command:

    uv run lint            # lint --fix + format the project
    uv run lint minecraft_datagen/   # restrict to given paths
"""

import subprocess
import sys


def main() -> int:
    """Run ``ruff check --fix`` then ``ruff format``; return the first failure."""
    targets = sys.argv[1:] or ["."]
    for cmd in (["ruff", "check", "--fix", *targets], ["ruff", "format", *targets]):
        code = subprocess.run(cmd).returncode
        if code != 0:
            return code

    return 0


if __name__ == "__main__":
    sys.exit(main())
