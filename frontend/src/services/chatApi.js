const API_BASE_URL =
    import.meta.env.VITE_API_BASE_URL ||
    "http://127.0.0.1:8000";


function extractErrorMessage(data, fallbackMessage) {
    if (!data) {
        return fallbackMessage;
    }

    if (typeof data.detail === "string") {
        return data.detail;
    }

    if (Array.isArray(data.detail)) {
        return data.detail
            .map((item) => item.msg || "Validation error")
            .join(", ");
    }

    if (typeof data.message === "string") {
        return data.message;
    }

    return fallbackMessage;
}


export async function askDocumentQuestion({
    documentId,
    question,
    signal,
}) {
    const response = await fetch(
        `${API_BASE_URL}/chat/query`,
        {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                document_id: documentId,
                question,
            }),
            signal,
        }
    );

    let responseData = null;

    try {
        responseData = await response.json();
    } catch {
        responseData = null;
    }

    if (!response.ok) {
        const errorMessage = extractErrorMessage(
            responseData,
            `Request failed with status ${response.status}`
        );

        throw new Error(errorMessage);
    }

    return responseData;
}


export async function checkBackendHealth(signal) {
    const response = await fetch(
        `${API_BASE_URL}/health`,
        {
            method: "GET",
            signal,
        }
    );

    if (!response.ok) {
        throw new Error("Backend health check failed.");
    }

    return response.json();
}


export { API_BASE_URL };