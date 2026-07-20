from app.core.config import Settings


def choose_page_segmentation_mode(
    page_number: int,
    settings: Settings,
) -> int:
    """
    Document-specific strategy for the Aparichita guide.

    Pages 1–5 contain covers, MCQs and vocabulary tables.
    Later pages mainly contain continuous story/explanation text.
    """

    if page_number == 1:
        return settings.ocr_sparse_psm

    if 2 <= page_number <= 5:
        return settings.ocr_layout_psm

    return settings.ocr_story_psm