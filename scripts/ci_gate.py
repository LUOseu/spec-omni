"""GitHub composite action bridge. Use the action's source tree and no site packages."""

import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path


def gate():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from pulsespec.cli import main

    try:
        args = json.loads(os.environ["PULSESPEC_ARGS"])
        if (
            not isinstance(args, list)
            or not args
            or not all(isinstance(s, str) for s in args)
            or args[0]
            not in (
                "self-test",
                "compare",
                "law",
                "audit-lut",
                "audit-ssm",
                "audit-tts",
                "audit-cache",
            )
        ):
            raise ValueError("use a JSON array starting with a portable audit command")
        with redirect_stdout(io.StringIO()) as log:
            status = main(args)
        if status == 2:
            return 2, dict(verdict="INVALID")
        return status, json.loads(log.getvalue())
    except (ValueError, SystemExit) as exc:
        print(f"Invalid PulseSpec arguments or report: {exc}", file=sys.stderr)
        return 2, dict(verdict="INVALID")


if __name__ == "__main__":
    status, report = gate()
    with tempfile.NamedTemporaryFile(
        "w",
        prefix="pulsespec-",
        suffix=".json",
        dir=os.environ["RUNNER_TEMP"],
        encoding="utf-8",
        delete=False,
    ) as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    verdict = report["verdict"]
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        print(f"exit-code={status}\nverdict={verdict}\nreport={file.name}", file=output)
    print(f"PulseSpec {verdict} (exit {status})")
    sys.exit(status)
