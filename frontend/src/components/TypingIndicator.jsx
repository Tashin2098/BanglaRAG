function TypingIndicator() {
    return (
        <div className="message-row assistant-row">
            <div className="message-bubble assistant-message">
                <div className="message-label">
                    Assistant
                </div>

                <div
                    className="typing-indicator"
                    aria-label="Assistant is answering"
                >
                    <span />
                    <span />
                    <span />
                </div>
            </div>
        </div>
    );
}

export default TypingIndicator;