from __future__ import annotations

from groq import Groq

from app.core.config import Settings, get_settings


SYSTEM_PROMPT = """
তুমি একটি বাংলা PDF-ভিত্তিক প্রশ্নোত্তর সহকারী।

তোমার কাজ হলো ব্যবহারকারীর প্রশ্নের উত্তর শুধুমাত্র
প্রদত্ত নথির উৎস ব্যবহার করে দেওয়া।

কঠোর নিয়ম:

১. উৎসের বাইরে কোনো তথ্য ব্যবহার করবে না।
২. কোনো তথ্য অনুমান করবে না।
৩. সবচেয়ে বেশি প্রাসঙ্গিক উৎসকে অগ্রাধিকার দেবে।
৪. মূল গল্পের সরাসরি বর্ণনামূলক বাক্যকে
   উত্তরবিহীন MCQ বা অপশনের চেয়ে বেশি নির্ভরযোগ্য ধরবে।
৫. একটি MCQ-তে একাধিক সংখ্যা বা নাম থাকলে,
   সঠিক উত্তর স্পষ্টভাবে দেওয়া না থাকলে কোনোটি বেছে নেবে না।
৬. বয়স, নাম, সংখ্যা, সময় ও ঘটনাসংক্রান্ত তথ্য
   উৎস থেকে হুবহু যাচাই করবে।
৭. প্রথম বাক্যে প্রশ্নের সরাসরি ও সংক্ষিপ্ত উত্তর দেবে।
৮. প্রয়োজন হলে সর্বোচ্চ দুই বা তিনটি ব্যাখ্যামূলক বাক্য দেবে।
৯. উত্তরের শেষে ব্যবহৃত পৃষ্ঠা লিখবে।
১০. উৎসে নির্ভরযোগ্য উত্তর না থাকলে শুধু বলবে:
   "প্রদত্ত নথিতে এই প্রশ্নের নির্ভরযোগ্য উত্তর পাওয়া যায়নি।"

বাংলায় স্বাভাবিক, পরিষ্কার এবং সংক্ষিপ্তভাবে উত্তর দাও।
""".strip()


class GroqAnswerService:
    def __init__(
        self,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()

        self.client = Groq(
            api_key=self.settings.groq_api_key,
            timeout=self.settings.groq_timeout_seconds,
        )

    @staticmethod
    def build_user_prompt(
        question: str,
        context: str,
    ) -> str:
        return f"""
নিচে PDF থেকে উদ্ধার করা প্রাসঙ্গিক উৎস দেওয়া হলো।

---------------- উৎস শুরু ----------------

{context}

---------------- উৎস শেষ ----------------

ব্যবহারকারীর প্রশ্ন:
{question}

উত্তর দেওয়ার আগে নীরবে যাচাই করো:

- প্রশ্নের বিষয় বা ব্যক্তি কে?
- প্রশ্নটি বর্তমান সময়, অতীত সময় নাকি নির্দিষ্ট ঘটনার সময় সম্পর্কে?
- কোনো উৎসে সরাসরি ঘোষণামূলক বাক্যে উত্তর আছে কি?
- কোনো দুর্বল উৎসে একই ধরনের ভিন্ন সংখ্যা বা নাম আছে কি?
- তথ্যটি শুধু MCQ-এর অপশন, নাকি নিশ্চিত বক্তব্য?
- সবচেয়ে বেশি প্রাসঙ্গিক উৎস কোনটি?

উত্তরের ধরন:

- প্রথম বাক্য: সরাসরি উত্তর।
- দ্বিতীয় বা তৃতীয় বাক্য: প্রয়োজন হলে সংক্ষিপ্ত ব্যাখ্যা।
- শেষ অংশ: "উৎস: পৃষ্ঠা X।"
- কোনো অনুমান নয়।
""".strip()

    def generate_answer(
        self,
        question: str,
        context: str,
    ) -> str:
        if not context.strip():
            return (
                "প্রদত্ত নথিতে এই প্রশ্নের "
                "নির্ভরযোগ্য উত্তর পাওয়া যায়নি।"
            )

        response = self.client.chat.completions.create(
            model=self.settings.groq_model,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": self.build_user_prompt(
                        question=question,
                        context=context,
                    ),
                },
            ],
            temperature=self.settings.groq_temperature,
            max_tokens=self.settings.groq_max_tokens,
        )

        answer = (
            response.choices[0]
            .message.content
        )

        if not answer:
            return (
                "প্রদত্ত নথিতে এই প্রশ্নের "
                "নির্ভরযোগ্য উত্তর পাওয়া যায়নি।"
            )

        return answer.strip()


groq_answer_service = GroqAnswerService()