from google import genai

from app.core.config import get_settings


def main() -> None:
    settings = get_settings()

    client = genai.Client(api_key=settings.gemini_api_key)

    print("\nAvailable Gemini models:\n")

    found = False

    for model in client.models.list():
        model_name = getattr(model, "name", "")
        supported_actions = getattr(model, "supported_actions", None)

        if "gemini" not in model_name.lower():
            continue

        found = True
        print(f"Model: {model_name}")

        if supported_actions:
            print(f"Supported actions: {supported_actions}")

        print("-" * 70)

    if not found:
        print("No Gemini generation models were returned for this API key.")


if __name__ == "__main__":
    main()