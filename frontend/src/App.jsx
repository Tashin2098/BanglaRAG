import {
  useEffect,
  useRef,
  useState,
} from "react";

import "./App.css";

import ChatInput from "./components/ChatInput";
import ChatMessage from "./components/ChatMessage";
import EmptyState from "./components/EmptyState";
import Header from "./components/Header";
import TypingIndicator from "./components/TypingIndicator";

import {
  askDocumentQuestion,
  checkBackendHealth,
} from "./services/chatApi";


const DEFAULT_DOCUMENT_ID =
  import.meta.env.VITE_DEFAULT_DOCUMENT_ID ||
  "aparichita";


function createMessageId() {
  return `${Date.now()}-${Math.random()
    .toString(16)
    .slice(2)}`;
}


function App() {
  const [documentId, setDocumentId] = useState(
    DEFAULT_DOCUMENT_ID
  );

  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [errorMessage, setErrorMessage] =
    useState("");

  const [backendStatus, setBackendStatus] =
    useState("checking");

  const chatEndRef = useRef(null);
  const requestControllerRef = useRef(null);

  useEffect(() => {
    const controller = new AbortController();

    async function verifyBackend() {
      try {
        await checkBackendHealth(
          controller.signal
        );

        setBackendStatus("online");
      } catch (error) {
        if (error.name !== "AbortError") {
          setBackendStatus("offline");
        }
      }
    }

    verifyBackend();

    return () => {
      controller.abort();
    };
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({
      behavior: "smooth",
    });
  }, [messages, loading]);

  useEffect(() => {
    return () => {
      requestControllerRef.current?.abort();
    };
  }, []);

  async function submitQuestion(event) {
    event?.preventDefault();

    const trimmedQuestion = question.trim();
    const trimmedDocumentId = documentId.trim();

    if (!trimmedQuestion || loading) {
      return;
    }

    if (!trimmedDocumentId) {
      setErrorMessage(
        "Please enter a document ID."
      );
      return;
    }

    setErrorMessage("");

    const userMessage = {
      id: createMessageId(),
      role: "user",
      content: trimmedQuestion,
    };

    setMessages((currentMessages) => [
      ...currentMessages,
      userMessage,
    ]);

    setQuestion("");
    setLoading(true);

    const controller = new AbortController();
    requestControllerRef.current = controller;

    try {
      const response =
        await askDocumentQuestion({
          documentId: trimmedDocumentId,
          question: trimmedQuestion,
          signal: controller.signal,
        });

      const assistantMessage = {
        id: createMessageId(),
        role: "assistant",
        content:
          response.answer ||
          "No answer was returned.",
        citations: response.citations || [],
        model: response.model || "",
      };

      setMessages((currentMessages) => [
        ...currentMessages,
        assistantMessage,
      ]);

      setBackendStatus("online");
    } catch (error) {
      if (error.name === "AbortError") {
        return;
      }

      setErrorMessage(error.message);

      setMessages((currentMessages) => [
        ...currentMessages,
        {
          id: createMessageId(),
          role: "assistant",
          content:
            "দুঃখিত, প্রশ্নটির উত্তর তৈরি করা যায়নি।",
          citations: [],
        },
      ]);

      setBackendStatus("offline");
    } finally {
      setLoading(false);
      requestControllerRef.current = null;
    }
  }

  function selectSuggestedQuestion(
    suggestedQuestion
  ) {
    setQuestion(suggestedQuestion);
  }

  function clearConversation() {
    if (loading) {
      return;
    }

    setMessages([]);
    setErrorMessage("");
  }

  return (
    <div className="app-shell">
      <Header
        backendStatus={backendStatus}
      />

      <main className="main-layout">
        <aside className="sidebar">
          <div className="sidebar-section">
            <label htmlFor="document-id">
              Document ID
            </label>

            <input
              id="document-id"
              type="text"
              value={documentId}
              onChange={(event) =>
                setDocumentId(event.target.value)
              }
              placeholder="aparichita"
              disabled={loading}
            />

            <p className="field-help">
              Enter the ID of an indexed PDF.
            </p>
          </div>

          <div className="sidebar-section">
            <h2>Current document</h2>

            <div className="document-card">
              <div className="document-icon">
                PDF
              </div>

              <div>
                <strong>
                  {documentId || "No document"}
                </strong>

                <span>
                  Indexed Bengali document
                </span>
              </div>
            </div>
          </div>

          <button
            type="button"
            className="clear-button"
            onClick={clearConversation}
            disabled={
              loading || messages.length === 0
            }
          >
            Clear conversation
          </button>
        </aside>

        <section className="chat-panel">
          <div className="chat-messages">
            {messages.length === 0 ? (
              <EmptyState
                onSuggestionClick={
                  selectSuggestedQuestion
                }
              />
            ) : (
              messages.map((message) => (
                <ChatMessage
                  key={message.id}
                  message={message}
                />
              ))
            )}

            {loading && <TypingIndicator />}

            <div ref={chatEndRef} />
          </div>

          {errorMessage && (
            <div
              className="error-banner"
              role="alert"
            >
              {errorMessage}
            </div>
          )}

          <div className="input-area">
            <ChatInput
              question={question}
              setQuestion={setQuestion}
              onSubmit={submitQuestion}
              loading={loading}
              disabled={
                backendStatus === "offline"
              }
            />

            <p className="input-note">
              Enter sends the question. Shift + Enter
              creates a new line.
            </p>
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;