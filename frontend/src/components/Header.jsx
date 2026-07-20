function Header({ backendStatus }) {
    const statusText =
        backendStatus === "online"
            ? "Backend online"
            : backendStatus === "offline"
                ? "Backend offline"
                : "Checking backend";

    return (
        <header className="app-header">
            <div className="brand-area">
                <div className="brand-icon" aria-hidden="true">
                    ব
                </div>

                <div>
                    <h1>Bangla PDF Chatbot</h1>
                    <p>
                        Ask questions from your indexed Bengali PDF
                    </p>
                </div>
            </div>

            <div
                className={`backend-status ${backendStatus}`}
                title={statusText}
            >
                <span className="status-dot" />
                {statusText}
            </div>
        </header>
    );
}

export default Header;