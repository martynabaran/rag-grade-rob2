"""
sources.py — Knowledge-base sources for the GRADE and RoB2 chatbots.

Single place for source URLs, PDF folders, cache paths and the up-to-date status
of each GRADE source as labelled on the GRADE Living Map
(https://book.gradepro.org/map). See docs/findings/grade_source_audit.md.

Sources marked "Outdated" on the map are not part of the knowledge base.
"""

STATUS_CURRENT = "current"
STATUS_PARTIAL = "partially_up_to_date"

# ---------------------------------------------------------------------------
# GRADE
# ---------------------------------------------------------------------------

GRADE_BOOK_URL = "https://book.gradepro.org/guideline/"

GRADE_URLS = [
    GRADE_BOOK_URL + "overview-of-the-grade-approach",
    GRADE_BOOK_URL + "the-development-methods-of-grade",
    GRADE_BOOK_URL + "requirements-for-claiming-the-use-of-grade",
    GRADE_BOOK_URL + "questions-about-interventions-diagnostic-test-prognosis-and-exposures",
    GRADE_BOOK_URL + "risk-of-bias-randomized-trials",
    GRADE_BOOK_URL + "inconsistency",
    GRADE_BOOK_URL + "imprecision",
    GRADE_BOOK_URL + "dissemination-bias",
    GRADE_BOOK_URL + "indirectness",
    GRADE_BOOK_URL + "decision-thresholds",
    GRADE_BOOK_URL + "outcomes",
    GRADE_BOOK_URL + "the-history-and-evolution-of-grade",
    GRADE_BOOK_URL + "introduction-to-the-evidence-to-decision-frameworks",
    GRADE_BOOK_URL + "grade-recommendations",
]

GRADE_PDF_DIR = "data/grade_pdfs"
PARSED_GRADE_PDF_DIR = "data/parsed_grade"
GRADE_CACHE_DIR = ".faiss_cache/grade"

# Sources not listed here are Current on the map.
# 9.pdf and 11.pdf are Partially Up-To-Date under one topic and Outdated under another;
# they are kept as partially up-to-date until the instructor decides otherwise.
GRADE_SOURCE_STATUS = {
    "9.pdf": STATUS_PARTIAL,
    "10.pdf": STATUS_PARTIAL,
    "11.pdf": STATUS_PARTIAL,
    "12.pdf": STATUS_PARTIAL,
    "13.pdf": STATUS_PARTIAL,
    "19.pdf": STATUS_PARTIAL,
    "20.pdf": STATUS_PARTIAL,
    "32.pdf": STATUS_PARTIAL,
    "33.pdf": STATUS_PARTIAL,
}

# ---------------------------------------------------------------------------
# Source priority
# ---------------------------------------------------------------------------
# Answers are built from the primary sources (GRADE Book and current articles / documents).
# Partially up-to-date articles are used only when the primary sources do not answer.
CLASS_BOOK = "book"
CLASS_CURRENT = "current"
CLASS_PARTIAL = "partial"

CLASS_LABELS = {
    CLASS_BOOK: "GRADE Book, the most up-to-date source",
    CLASS_CURRENT: "current document",
    CLASS_PARTIAL: "partially up-to-date article",
}
# Subtracted from the retrieval distance (lower is better) when ranking passages, so that a
# GRADE Book passage wins over an article passage of similar relevance.
CLASS_BONUS = {CLASS_BOOK: 0.05, CLASS_CURRENT: 0.0, CLASS_PARTIAL: 0.0}


def source_class(source: str, status: str | None = None) -> str:
    """Priority class of a chunk from its source (file name or URL) and status metadata."""
    if status == STATUS_PARTIAL:
        return CLASS_PARTIAL
    return CLASS_BOOK if source.startswith(GRADE_BOOK_URL) else CLASS_CURRENT


# ---------------------------------------------------------------------------
# RoB2
# ---------------------------------------------------------------------------

ROB2_PDF_DIR = "data/rob2_pdfs"
PARSED_ROB2_PDF_DIR = "data/parsed_rob2"
ROB2_CACHE_DIR = ".faiss_cache/rob2"


def source_status(source: str, status_map: dict[str, str]) -> str:
    """Return the up-to-date status of a source (file name or URL)."""
    return status_map.get(source, STATUS_CURRENT)


# ---------------------------------------------------------------------------
# Links to the ORIGINAL publications (shown in the chat "Sources" list)
# ---------------------------------------------------------------------------
# The index stores the local PDF file name (e.g. "9.pdf") as the chunk source. Users should be
# sent to the original article, not to a copy of the PDF in this repository, so every PDF is
# mapped to a title and a DOI (or the publisher's page). Web sources (GRADE Book) are already
# original URLs; only their titles are mapped here.
#
# DOIs were extracted from the first pages of the PDFs in data/grade_pdfs/ (see
# docs/findings/grade_source_audit.md for the numbering). Add a row here when adding a PDF.

DOI_URL = "https://doi.org/"

# file name -> (title, DOI)
GRADE_ARTICLES: dict[str, tuple[str, str]] = {
    "2.pdf": ("GRADE guidelines 2. Framing the question and deciding on important outcomes", "10.1016/j.jclinepi.2010.09.012"),
    "9.pdf": ("GRADE guidelines 9. Rating up the quality of evidence", "10.1016/j.jclinepi.2011.06.004"),
    "10.pdf": ("GRADE guidelines 10. Considering resource use and rating the quality of economic evidence", "10.1016/j.jclinepi.2012.04.012"),
    "11.pdf": ("GRADE guidelines 11. Making an overall rating of confidence in effect estimates for a single outcome and for all outcomes", "10.1016/j.jclinepi.2012.01.006"),
    "12.pdf": ("GRADE guidelines 12. Preparing Summary of Findings tables - binary outcomes", "10.1016/j.jclinepi.2012.01.012"),
    "13.pdf": ("GRADE guidelines 13. Preparing Summary of Findings tables and evidence profiles - continuous outcomes", "10.1016/j.jclinepi.2012.08.001"),
    "16.pdf": ("GRADE guidelines 16. GRADE evidence to decision frameworks for tests in clinical practice and public health", "10.1016/j.jclinepi.2016.01.032"),
    "17.pdf": ("GRADE guidelines 17. Assessing the risk of bias associated with missing participant outcome data", "10.1016/j.jclinepi.2017.05.005"),
    "18.pdf": ("GRADE guidelines 18. How ROBINS-I and other tools to assess risk of bias in nonrandomized studies should be used to rate the certainty of a body of evidence", "10.1016/j.jclinepi.2018.01.012"),
    "19.pdf": ("GRADE guidelines 19. Assessing the certainty of evidence in the importance of outcomes or values and preferences - risk of bias and indirectness", "10.1016/j.jclinepi.2018.01.013"),
    "20.pdf": ("GRADE guidelines 20. Assessing the certainty of evidence in the importance of outcomes or values and preferences - inconsistency, imprecision, and other domains", "10.1016/j.jclinepi.2018.05.011"),
    "21_1.pdf": ("GRADE guidelines 21 part 1. Study design, risk of bias, and indirectness in rating the certainty across a body of evidence for test accuracy", "10.1016/j.jclinepi.2019.12.020"),
    "21_2.pdf": ("GRADE guidelines 21 part 2. Test accuracy: inconsistency, imprecision, publication bias, and other domains for rating the certainty of evidence", "10.1016/j.jclinepi.2019.12.021"),
    "22.pdf": ("GRADE guidelines 22. The GRADE approach for tests and strategies - from test accuracy to patient-important outcomes and recommendations", "10.1016/j.jclinepi.2019.02.003"),
    "23.pdf": ("GRADE guidance 23. Considering cost-effectiveness evidence in moving from evidence to health system guidelines", "10.1016/j.jclinepi.2023.08.001"),
    "24.pdf": ("GRADE guidance 24. Optimizing the integration of randomized and non-randomized studies of interventions in evidence syntheses and health guidelines", "10.1016/j.jclinepi.2021.11.026"),
    "25.pdf": ("GRADE approach to rate the certainty from a network meta-analysis: addressing incoherence", "10.1016/j.jclinepi.2018.11.025"),
    "26.pdf": ("GRADE guidelines 26. Informative statements to communicate the findings of systematic reviews of interventions", "10.1016/j.jclinepi.2019.10.014"),
    "27.pdf": ("GRADE guidelines 27. How to calculate absolute effects for time-to-event outcomes in summary of findings tables and Evidence Profiles", "10.1016/j.jclinepi.2019.10.015"),
    "28.pdf": ("GRADE guidelines 28. Use of GRADE for the assessment of evidence about prognostic factors", "10.1016/j.jclinepi.2019.12.023"),
    "29.pdf": ("GRADE guidelines 29. Rating the certainty in time-to-event outcomes - study limitations due to censoring of participants", "10.1016/j.jclinepi.2020.09.017"),
    "30.pdf": ("GRADE guidelines 30. The GRADE approach to assessing the certainty of modeled evidence", "10.1016/j.jclinepi.2020.09.018"),
    "31.pdf": ("GRADE guidance 31. Assessing the certainty across a body of evidence for comparative test accuracy", "10.1016/j.jclinepi.2021.04.001"),
    "32.pdf": ("GRADE guidelines 32. GRADE offers guidance on choosing targets of GRADE certainty of evidence ratings", "10.1016/j.jclinepi.2021.03.026"),
    "33.pdf": ("GRADE guidelines 33. Addressing imprecision in a network meta-analysis", "10.1016/j.jclinepi.2021.07.011"),
    "34.pdf": ("GRADE guidance 34. Update on rating imprecision using a minimally contextualized approach", "10.1016/j.jclinepi.2022.07.014"),
    "35.pdf": ("GRADE guidance 35. Update on rating imprecision for assessing contextualized certainty of evidence and making decisions", "10.1016/j.jclinepi.2022.07.015"),
    "36.pdf": ("GRADE guidance 36. Updates to GRADE's approach to addressing inconsistency", "10.1016/j.jclinepi.2023.03.003"),
    "37.pdf": ("GRADE guidance 37. Rating imprecision in a body of evidence on test accuracy", "10.1016/j.jclinepi.2023.10.005"),
    "38.pdf": ("GRADE guidance 38. Updated guidance for rating up certainty of evidence due to a dose-response gradient", "10.1016/j.jclinepi.2023.09.011"),
    "39.pdf": ("GRADE guidance 39. Using GRADE-ADOLOPMENT to adopt, adapt or create contextualized recommendations from source guidelines and evidence syntheses", "10.1016/j.jclinepi.2024.111494"),
    "40.pdf": ("GRADE guidance 40. The GRADE evidence-to-decision framework for environmental and occupational health", "10.1016/j.envint.2025.109314"),
    "41.pdf": ("GRADE certainty ratings: thresholds rather than categories of contextualization (GRADE guidance 41)", "10.7326/ANNALS-25-00548"),
    "44.pdf": ("GRADE guidance 44. Strategies to enhance the utilization of randomized and non-randomized studies", "10.1016/j.jclinepi.2025.112086"),
}

GRADE_BOOK_TITLES: dict[str, str] = {
    "overview-of-the-grade-approach": "Overview of the GRADE approach",
    "the-development-methods-of-grade": "The development methods of GRADE",
    "requirements-for-claiming-the-use-of-grade": "Requirements for claiming the use of GRADE",
    "questions-about-interventions-diagnostic-test-prognosis-and-exposures": "Questions about interventions, diagnostic test, prognosis, and exposures",
    "risk-of-bias-randomized-trials": "Risk of bias (randomized trials)",
    "inconsistency": "Inconsistency",
    "imprecision": "Imprecision",
    "dissemination-bias": "Dissemination bias",
    "indirectness": "Indirectness",
    "decision-thresholds": "Decision thresholds",
    "outcomes": "Outcomes",
    "the-history-and-evolution-of-grade": "The history and evolution of GRADE",
    "introduction-to-the-evidence-to-decision-frameworks": "Introduction to the evidence to decision frameworks",
    "grade-recommendations": "GRADE recommendations",
}

# RoB 2 documents are published by the RoB 2 development group on riskofbias.info (no DOI).
ROB2_DOCUMENTS: dict[str, tuple[str, str]] = {
    "1.pdf": (
        "Revised Cochrane risk-of-bias tool for randomized trials (RoB 2) - guidance (22 August 2019)",
        "https://www.riskofbias.info/welcome/rob-2-0-tool/current-version-of-rob-2",
    ),
    "2.pdf": (
        "RoB 2 - additional considerations for cluster-randomized trials (RoB 2 CRT)",
        "https://www.riskofbias.info/welcome/rob-2-0-tool/rob-2-for-cluster-randomized-trials",
    ),
    "3.pdf": (
        "RoB 2 - additional considerations for crossover trials",
        "https://www.riskofbias.info/welcome/rob-2-0-tool/rob-2-for-crossover-trials",
    ),
}


def resolve_source(domain: str, source: str) -> dict[str, str | None]:
    """Map a chunk's `source` (PDF file name or URL) to a display title and a link to the
    original publication.

    Returns {"id": source, "title": ..., "url": ...}. `url` is None when the source is not in
    the tables above; the frontend then falls back to the PDF served by the backend.
    """
    if source.startswith("http"):
        slug = source.rstrip("/").rsplit("/", 1)[-1]
        title = GRADE_BOOK_TITLES.get(slug)
        return {
            "id": source,
            "title": f"GRADE Book: {title}" if title else source,
            "url": source,
        }
    if domain == "GRADE" and source in GRADE_ARTICLES:
        title, doi = GRADE_ARTICLES[source]
        return {"id": source, "title": title, "url": DOI_URL + doi}
    if domain == "RoB2" and source in ROB2_DOCUMENTS:
        title, url = ROB2_DOCUMENTS[source]
        return {"id": source, "title": title, "url": url}
    return {"id": source, "title": source, "url": None}
