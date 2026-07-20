import CitationCard from "./CitationCard";


function ChatMessage({ message }) {
    const isUser = message.role === "user";

    return (
        <article
            className={`message-row ${isUser ? "user-row" : "assistant-row"
                }`}
        >
            <div
                className={`message-bubble ${isUser ? "user-message" : "assistant-message"
                    }`}
            >
                <div className="message-label">
                    {isUser ? "You" : "Assistant"}
                </div>

                <div className="message-text">
                    {message.content}
                </div>

                {!isUser &&
                    Array.isArray(message.citations) &&
                    message.citations.length > 0 && (
                        <details className="citation-section">
                            <summary>
                                View sources ({message.citations.length})
                            </summary>

                            <div className="citation-list">
                                {message.citations.map(
                                    (citation, index) => (
                                        <CitationCard
                                            key={`${citation.page_start}-${citation.page_end}-${index}`}
                                            citation={citation}
                                            index={index}
                                        />
                                    )
                                )}
                            </div>
                        </details>
                    )}

                {!isUser && message.model && (
                    <div className="model-name">
                        Model: {message.model}
                    </div>
                )}
            </div>
        </article>
    );
}

export default ChatMessage;