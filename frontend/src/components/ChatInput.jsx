import { useEffect, useRef } from "react";


function ChatInput({
    question,
    setQuestion,
    onSubmit,
    loading,
    disabled,
}) {
    const textareaRef = useRef(null);

    useEffect(() => {
        const textarea = textareaRef.current;

        if (!textarea) {
            return;
        }

        textarea.style.height = "auto";

        const nextHeight = Math.min(
            textarea.scrollHeight,
            160
        );

        textarea.style.height = `${nextHeight}px`;
    }, [question]);

    function handleKeyDown(event) {
        if (
            event.key === "Enter" &&
            !event.shiftKey
        ) {
            event.preventDefault();

            if (!loading && !disabled) {
                onSubmit(event);
            }
        }
    }

    return (
        <form
            className="chat-input-form"
            onSubmit={onSubmit}
        >
            <textarea
                ref={textareaRef}
                value={question}
                onChange={(event) =>
                    setQuestion(event.target.value)
                }
                onKeyDown={handleKeyDown}
                placeholder="বাংলা বা Banglish-এ প্রশ্ন লিখুন..."
                rows={1}
                maxLength={1000}
                disabled={loading || disabled}
                aria-label="Question"
            />

            <button
                type="submit"
                className="send-button"
                disabled={
                    loading ||
                    disabled ||
                    !question.trim()
                }
            >
                {loading ? "অপেক্ষা করুন" : "পাঠান"}
            </button>
        </form>
    );
}

export default ChatInput;