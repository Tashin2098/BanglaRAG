from app.services.generation.groq_client import groq_service


def main() -> None:
    system_instruction = """
তুমি একটি বাংলা শিক্ষামূলক প্রশ্নোত্তর সহকারী।

নিয়ম:
১. শুধুমাত্র প্রদত্ত প্রসঙ্গের ভিত্তিতে উত্তর দেবে।
২. প্রসঙ্গে উত্তর না থাকলে অনুমান করবে না।
৩. প্রশ্ন বাংলায় হলে বাংলায় উত্তর দেবে।
৪. সরাসরি ও সংক্ষিপ্ত উত্তর দেবে।
৫. কোনো তথ্য বানিয়ে বলবে না।
""".strip()

    prompt = """
প্রসঙ্গ:
আজ আমার বয়স সাতাশ মাত্র। এ জীবনটা না দৈর্ঘ্যের হিসাবে বড়,
না গুণের হিসাবে।

প্রশ্ন:
অনুপমের বয়স কত?

উত্তর:
""".strip()

    answer = groq_service.generate_text(
        prompt=prompt,
        system_instruction=system_instruction,
        temperature=0.1,
    )

    print("\nModel:")
    print(groq_service.settings.groq_model)

    print("\nQuestion:")
    print("অনুপমের বয়স কত?")

    print("\nGroq response:")
    print(answer)


if __name__ == "__main__":
    main()