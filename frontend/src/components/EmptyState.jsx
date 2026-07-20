const suggestedQuestions = [
    "অনুপমের বয়স কত?",
    "গল্পের কথকের বয়স কত বছর?",
    "বিবাহের সময় অনুপমের বয়স কত ছিল?",
    "onupom er boyosh koto?",
];


function EmptyState({ onSuggestionClick }) {
    return (
        <section className="empty-state">
            <div className="empty-icon" aria-hidden="true">
                PDF
            </div>

            <h2>নথি সম্পর্কে প্রশ্ন করুন</h2>

            <p>
                বাংলা অথবা Banglish ভাষায় প্রশ্ন করতে পারেন।
            </p>

            <div className="suggestion-list">
                {suggestedQuestions.map((question) => (
                    <button
                        key={question}
                        type="button"
                        className="suggestion-button"
                        onClick={() => onSuggestionClick(question)}
                    >
                        {question}
                    </button>
                ))}
            </div>
        </section>
    );
}

export default EmptyState;