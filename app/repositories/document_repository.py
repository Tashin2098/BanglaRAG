import json
from pathlib import Path
from typing import Any


class JSONRepository:
    @staticmethod
    def save(path: Path, data: dict[str, Any]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = path.with_suffix(
            path.suffix + ".tmp"
        )

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as output_file:
            json.dump(
                data,
                output_file,
                ensure_ascii=False,
                indent=2,
            )

        temporary_path.replace(path)

        return path

    @staticmethod
    def load(path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None

        with path.open(
            "r",
            encoding="utf-8",
        ) as input_file:
            return json.load(input_file)