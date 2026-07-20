import os

import pytesseract

from app.core.config import get_settings


def main() -> None:
    settings = get_settings()

    pytesseract.pytesseract.tesseract_cmd = str(
        settings.tesseract_cmd
    )

    os.environ["TESSDATA_PREFIX"] = str(
        settings.tessdata_dir.resolve()
    )

    print(f"Executable: {settings.tesseract_cmd}")
    print(f"Tessdata: {settings.tessdata_dir}")
    print(
        f"TESSDATA_PREFIX: "
        f"{os.environ.get('TESSDATA_PREFIX')}"
    )

    print(
        f"Tesseract version: "
        f"{pytesseract.get_tesseract_version()}"
    )

    languages = pytesseract.get_languages(
        config=""
    )

    print(f"Languages: {languages}")

    required = {"ben", "eng"}
    missing = required - set(languages)

    if missing:
        raise RuntimeError(
            "Missing language files: "
            + ", ".join(sorted(missing))
        )

    print("\nTesseract setup is working correctly.")


if __name__ == "__main__":
    main()