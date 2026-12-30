"""Run the synthetic bakery demand-planning evaluation."""

from __future__ import annotations

import json

from evaluate import write_results


def main() -> None:
    print(json.dumps(write_results(), indent=2))


if __name__ == "__main__":
    main()
