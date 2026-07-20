function formatPages(citation) {
    const pages = citation.source_pages;

    if (Array.isArray(pages) && pages.length > 0) {
        return pages.join(", ");
    }

    if (
        citation.page_start !== undefined &&
        citation.page_end !== undefined
    ) {
        if (citation.page_start === citation.page_end) {
            return String(citation.page_start);
        }

        return `${citation.page_start}-${citation.page_end}`;
    }

    return "Unknown";
}


function CitationCard({ citation, index }) {
    return (
        <article className="citation-card">
            <div className="citation-header">
                <strong>Source {index + 1}</strong>

                <span>
                    Page {formatPages(citation)}
                </span>
            </div>

            {citation.excerpt && (
                <p className="citation-excerpt">
                    {citation.excerpt}
                </p>
            )}

            {citation.retrieval_score !== undefined && (
                <div className="citation-score">
                    Retrieval score:{" "}
                    {Number(citation.retrieval_score).toFixed(4)}
                </div>
            )}
        </article>
    );
}

export default CitationCard;