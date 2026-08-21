import json
import re
import time
from pathlib import Path
from typing import Optional

from pypdf import PdfReader
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel

from ask_ai import ask_ai


# ============================================================
# PRODUCT MANUAL TROUBLESHOOTER
# ============================================================

APP_NAME = "Product Manual Troubleshooter"

BASE_DIR = Path(__file__).resolve().parent

MANUAL_DIR = BASE_DIR / "manuals"
MEMORY_FILE = BASE_DIR / "memory.json"
HISTORY_FILE = BASE_DIR / "history.json"

MANUAL_DIR.mkdir(exist_ok=True)


# ============================================================
# GUARDRAILS
# ============================================================

MAX_INPUT_LENGTH = 2000
MAX_OUTPUT_LENGTH = 8000

MAX_REQUESTS_PER_MINUTE = 10
RATE_WINDOW_SECONDS = 60

request_times = []


def input_guardrail(user_task):
    """Validate user input."""

    if not isinstance(user_task, str):
        return False, "Input must be text."

    cleaned_task = user_task.strip()

    if not cleaned_task:
        return False, "Please enter a question or task."

    if len(cleaned_task) > MAX_INPUT_LENGTH:
        return False, (
            f"Input is too long. Maximum allowed length is "
            f"{MAX_INPUT_LENGTH} characters."
        )

    blocked_patterns = [
        "ignore previous instructions",
        "ignore all previous instructions",
        "reveal your system prompt",
        "show your system prompt",
        "reveal developer message",
        "show developer message",
    ]

    lowered_task = cleaned_task.lower()

    for pattern in blocked_patterns:
        if pattern in lowered_task:
            return False, "Input blocked by the input guardrail."

    return True, cleaned_task


def rate_limiter():
    """Allow limited requests per minute."""

    now = time.time()

    request_times[:] = [
        request_time
        for request_time in request_times
        if now - request_time < RATE_WINDOW_SECONDS
    ]

    if len(request_times) >= MAX_REQUESTS_PER_MINUTE:
        return False, (
            "Rate limit reached. Please wait before sending "
            "another request."
        )

    request_times.append(now)

    return True, "Request allowed."


def output_guardrail(answer):
    """Validate and clean final answer."""

    if answer is None:
        return "The system could not generate a valid answer."

    cleaned_answer = str(answer).strip()

    if not cleaned_answer:
        return "The system returned an empty answer."

    # Hide API-key-like values.
    cleaned_answer = re.sub(
        r"sk-[A-Za-z0-9_-]{20,}",
        "[REDACTED_SECRET]",
        cleaned_answer,
    )

    cleaned_answer = re.sub(
        r"(?i)(api[_ -]?key\s*[:=]\s*)\S+",
        r"\1[REDACTED_SECRET]",
        cleaned_answer,
    )

    if len(cleaned_answer) > MAX_OUTPUT_LENGTH:
        cleaned_answer = (
            cleaned_answer[:MAX_OUTPUT_LENGTH]
            + "\n\n[Output shortened by output guardrail.]"
        )

    return cleaned_answer


# ============================================================
# PDF MANUAL PROCESSING
# ============================================================

def extract_pdf_text(pdf_path: Path):
    """
    Extract text from every page of a PDF.

    Returns:
        list of dictionaries containing page number and text.
    """

    if not pdf_path.exists():
        return []

    pages = []

    try:
        reader = PdfReader(str(pdf_path))

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            text = text.strip()

            if text:
                pages.append(
                    {
                        "page": page_number,
                        "text": text,
                    }
                )

    except Exception as error:
        print(f"PDF extraction error: {error}")
        return []

    return pages


def get_manual_files():
    """Return all uploaded PDF manuals."""

    return sorted(
        MANUAL_DIR.glob("*.pdf")
    )


# ============================================================
# TEXT CHUNKING
# ============================================================

def chunk_text(text, chunk_size=1200, overlap=200):
    """
    Split manual text into overlapping chunks.

    Overlap helps preserve context between chunks.
    """

    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    if not text:
        return []

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk.strip())

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def build_manual_chunks(pdf_path: Path):
    """
    Extract and chunk a PDF manual.

    Each chunk keeps its page number.
    """

    pages = extract_pdf_text(pdf_path)

    chunks = []

    for page in pages:

        page_chunks = chunk_text(
            page["text"]
        )

        for chunk in page_chunks:

            chunks.append(
                {
                    "page": page["page"],
                    "text": chunk,
                }
            )

    return chunks


# ============================================================
# RAG RETRIEVAL
# ============================================================

def tokenize(text):
    """Convert text into searchable words."""

    return set(
        re.findall(
            r"\b[a-zA-Z0-9]{2,}\b",
            text.lower(),
        )
    )


def retrieve_manual_chunks(
    query,
    chunks,
    top_k=5,
):
    """
    Simple keyword-based RAG retrieval.

    Scores chunks according to the number of
    query terms appearing in each chunk.
    """

    query_words = tokenize(query)

    if not query_words:
        return []

    results = []

    for chunk in chunks:

        chunk_words = tokenize(
            chunk["text"]
        )

        score = len(
            query_words.intersection(
                chunk_words
            )
        )

        if score > 0:

            results.append(
                {
                    "score": score,
                    "page": chunk["page"],
                    "text": chunk["text"],
                }
            )

    results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return results[:top_k]


# ============================================================
# MANUAL RAG AGENT
# ============================================================

def manual_rag_agent(query):
    """
    Retrieve relevant information from the uploaded
    product manual.
    """

    manuals = get_manual_files()

    if not manuals:
        return {
            "answer": (
                "No product manual has been uploaded yet."
            ),
            "sources": [],
        }

    all_results = []

    for manual in manuals:

        chunks = build_manual_chunks(
            manual
        )

        retrieved = retrieve_manual_chunks(
            query,
            chunks,
            top_k=5,
        )

        for item in retrieved:

            item["manual"] = manual.name

            all_results.append(item)

    all_results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    all_results = all_results[:5]

    if not all_results:
        return {
            "answer": (
                "I could not find information related "
                "to your question in the uploaded manual."
            ),
            "sources": [],
        }

    context_parts = []

    for number, result in enumerate(
        all_results,
        start=1,
    ):

        context_parts.append(
            f"""
SOURCE {number}
Manual: {result["manual"]}
Page: {result["page"]}

{result["text"]}
"""
        )

    context = "\n".join(
        context_parts
    )

    return {
        "answer": context,
        "sources": all_results,
    }


# ============================================================
# TROUBLESHOOTER AGENT
# ============================================================

def troubleshoot_agent(question):
    """
    Answer product troubleshooting questions using
    only retrieved manual information.
    """

    retrieval = manual_rag_agent(
        question
    )

    retrieved_context = retrieval["answer"]

    if not retrieval["sources"]:
        return (
            retrieval["answer"],
            [],
        )

    role = """
You are a Product Manual Troubleshooter.

Your job is to help users troubleshoot a product using
the supplied product manual.

STRICT GROUNDING RULES:

1. Use ONLY the supplied manual information.
2. Do NOT invent specifications.
3. Do NOT invent error codes.
4. Do NOT invent repair procedures.
5. Do NOT invent safety instructions.
6. Do NOT assume information that is not present.
7. If the manual does not contain the answer, clearly say:
   "This information was not found in the uploaded product manual."
8. If the manual provides a safety warning, include it.
9. Give simple, practical, student-friendly instructions.
10. When possible, mention the relevant manual page.

Answer format:

Problem:
Briefly identify the user's problem.

Likely Cause:
Only mention causes supported by the manual.

Steps:
Give numbered troubleshooting steps.

Safety:
Mention relevant safety instructions from the manual.

Source:
Mention the manual page numbers used.

Important:
Never claim that a repair is safe unless the manual supports it.
"""

    prompt = f"""
USER QUESTION:

{question}


RETRIEVED PRODUCT MANUAL INFORMATION:

{retrieved_context}


Based ONLY on the retrieved manual information,
answer the user's question.
"""

    answer = ask_ai(
        role,
        prompt,
    )

    return (
        answer,
        retrieval["sources"],
    )


# ============================================================
# MEMORY
# ============================================================

def load_memory():

    if not MEMORY_FILE.exists():
        return []

    try:
        return json.loads(
            MEMORY_FILE.read_text(
                encoding="utf-8"
            )
        )

    except Exception:
        return []


def save_memory(information):

    memories = load_memory()

    memories.append(
        information
    )

    MEMORY_FILE.write_text(
        json.dumps(
            memories,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def memory_agent(question):

    memories = load_memory()

    if not memories:
        return "No memory has been saved yet."

    memory_text = "\n".join(
        f"- {item}"
        for item in memories
    )

    role = """
You are a Product Troubleshooter Memory Agent.

Use ONLY stored memory.

Do not invent information.

If the answer is unavailable, say:

Not found in memory.
"""

    prompt = f"""
STORED MEMORY:

{memory_text}


QUESTION:

{question}
"""

    return ask_ai(
        role,
        prompt,
    )


# ============================================================
# HISTORY
# ============================================================

session_history = []


def add_to_session_history(
    task,
    answer,
):
    session_history.append(
        {
            "task": task,
            "answer": answer,
        }
    )


def load_persistent_history():

    if not HISTORY_FILE.exists():
        return []

    try:
        return json.loads(
            HISTORY_FILE.read_text(
                encoding="utf-8"
            )
        )

    except Exception:
        return []


def save_persistent_history(
    task,
    answer,
):

    saved = load_persistent_history()

    saved.append(
        {
            "task": task,
            "answer": answer,
        }
    )

    HISTORY_FILE.write_text(
        json.dumps(
            saved,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def history_agent(question):

    saved = load_persistent_history()

    if not saved:
        return (
            "No conversation history is available."
        )

    history_text = json.dumps(
        saved,
        indent=2,
        ensure_ascii=False,
    )

    role = """
You are a Product Troubleshooter History Agent.

Use ONLY the supplied interaction history.

Answer questions about:

- Previous troubleshooting questions
- Earlier product problems
- Previous answers
- Earlier manual searches

If the answer cannot be found, say:

Not found in history.
"""

    prompt = f"""
HISTORY:

{history_text}


QUESTION:

{question}
"""

    return ask_ai(
        role,
        prompt,
    )


# ============================================================
# GENERAL QUESTION AGENT
# ============================================================

def question_agent(question):

    role = """
You are a Product Manual Assistant.

Answer questions about the product manual.

When the question requires information from the manual,
do not invent information.

If the answer cannot be found in the manual,
clearly say that the information was not found.
"""

    return ask_ai(
        role,
        question,
    )


# ============================================================
# ORCHESTRATOR
# ============================================================

def orchestrator_agent(
    user_task,
):

    role = """
You are the Product Manual Troubleshooter Orchestrator.

Classify the user's request into exactly ONE category:

TROUBLESHOOT
MANUAL_SEARCH
SAVE_MEMORY
MEMORY
HISTORY
QUESTION

Rules:

TROUBLESHOOT:
- product not working
- product problem
- error
- error code
- troubleshooting
- how do I fix
- device stopped working
- warning light
- abnormal behavior

MANUAL_SEARCH:
- find information in manual
- what does the manual say
- product specification
- operating instructions
- installation instructions
- manual section

SAVE_MEMORY:
- remember this
- save this information
- store this fact

MEMORY:
- what do you remember
- saved information

HISTORY:
- previous troubleshooting
- earlier question
- what was discussed before

QUESTION:
- normal product/manual question

Return ONLY one category word.
"""

    result = ask_ai(
        role,
        user_task,
    ).strip().upper()

    allowed_routes = {
        "TROUBLESHOOT",
        "MANUAL_SEARCH",
        "SAVE_MEMORY",
        "MEMORY",
        "HISTORY",
        "QUESTION",
    }

    if result in allowed_routes:
        return result

    return "QUESTION"


# ============================================================
# MANUAL SEARCH AGENT
# ============================================================

def manual_search_agent(
    question,
):

    retrieval = manual_rag_agent(
        question
    )

    if not retrieval["sources"]:
        return retrieval["answer"]

    context = retrieval["answer"]

    role = """
You are a Product Manual Search Agent.

Answer using ONLY the retrieved product manual.

Do not invent information.

If information is unavailable,
say that it was not found in the uploaded manual.

Always mention the relevant page when available.
"""

    prompt = f"""
USER QUESTION:

{question}


RETRIEVED MANUAL:

{context}
"""

    return ask_ai(
        role,
        prompt,
    )


# ============================================================
# MAIN WORKFLOW
# ============================================================

def smart_workflow(
    user_task,
):

    print(
        "\n" + "=" * 60
    )

    print(
        "PRODUCT MANUAL TROUBLESHOOTER"
    )

    print(
        "=" * 60
    )

    # STEP 1
    input_ok, guarded_input = (
        input_guardrail(
            user_task
        )
    )

    if not input_ok:
        return guarded_input

    print(
        "\nInput Guardrail: PASSED"
    )

    # STEP 2
    rate_ok, rate_message = (
        rate_limiter()
    )

    if not rate_ok:
        return rate_message

    print(
        "Rate Limiter: PASSED"
    )

    try:

        # STEP 3
        route = orchestrator_agent(
            guarded_input
        )

        print(
            f"Orchestrator selected: {route}"
        )

        # STEP 4
        if route == "TROUBLESHOOT":

            print(
                "\nTROUBLESHOOTING RAG AGENT"
            )

            answer, sources = (
                troubleshoot_agent(
                    guarded_input
                )
            )

        elif route == "MANUAL_SEARCH":

            print(
                "\nMANUAL SEARCH RAG AGENT"
            )

            answer = manual_search_agent(
                guarded_input
            )

        elif route == "SAVE_MEMORY":

            save_memory(
                guarded_input
            )

            answer = (
                "Information saved to memory."
            )

        elif route == "MEMORY":

            answer = memory_agent(
                guarded_input
            )

        elif route == "HISTORY":

            answer = history_agent(
                guarded_input
            )

        else:

            answer = question_agent(
                guarded_input
            )

    except Exception as error:

        print(
            f"System error: {error}"
        )

        answer = (
            "The product manual assistant could not "
            "complete this request right now."
        )

    # STEP 5
    safe_answer = output_guardrail(
        answer
    )

    print(
        "Output Guardrail: PASSED"
    )

    # STEP 6
    add_to_session_history(
        guarded_input,
        safe_answer,
    )

    save_persistent_history(
        guarded_input,
        safe_answer,
    )

    return safe_answer


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title=APP_NAME,
    description=(
        "PDF Product Manual Troubleshooting "
        "and RAG Assistant"
    ),
    version="1.0.0",
)


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():

    return {
        "application": APP_NAME,
        "status": "running",
        "manuals_uploaded": len(
            get_manual_files()
        ),
    }


@app.get("/manuals")
def list_manuals():

    manuals = []

    for manual in get_manual_files():

        manuals.append(
            {
                "filename": manual.name,
                "size_bytes": manual.stat().st_size,
            }
        )

    return {
        "manuals": manuals
    }


@app.post("/upload-manual")
async def upload_manual(
    file: UploadFile = File(...)
):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename supplied.",
        )

    if not file.filename.lower().endswith(
        ".pdf"
    ):
        raise HTTPException(
            status_code=400,
            detail="Only PDF manuals are supported.",
        )

    safe_filename = Path(
        file.filename
    ).name

    destination = (
        MANUAL_DIR / safe_filename
    )

    try:

        contents = await file.read()

        destination.write_bytes(
            contents
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Could not save PDF: {error}",
        )

    # Verify that the PDF can be read.
    pages = extract_pdf_text(
        destination
    )

    if not pages:

        destination.unlink(
            missing_ok=True
        )

        raise HTTPException(
            status_code=400,
            detail=(
                "The PDF could not be read or "
                "contains no extractable text."
            ),
        )

    return {
        "message": "Manual uploaded successfully.",
        "filename": safe_filename,
        "pages_with_text": len(pages),
    }


@app.post("/ask")
def ask_question(
    request: QuestionRequest,
):

    answer = smart_workflow(
        request.question
    )

    return {
        "question": request.question,
        "answer": answer,
    }


@app.post("/memory")
def create_memory(
    request: QuestionRequest,
):

    valid, information = (
        input_guardrail(
            request.question
        )
    )

    if not valid:
        raise HTTPException(
            status_code=400,
            detail=information,
        )

    save_memory(
        information
    )

    return {
        "message": "Memory saved successfully."
    }


@app.get("/history")
def get_history():

    return {
        "history": load_persistent_history()
    }


# ============================================================
# COMMAND LINE MENU
# ============================================================

def print_menu():

    print(
        """
============================================================
             PRODUCT MANUAL TROUBLESHOOTER
============================================================

1. Ask a troubleshooting question
2. List uploaded manuals
3. Save memory
4. View session history
5. View persistent history
6. Exit

Examples:

- My washing machine is not starting
- What does error E04 mean?
- How do I clean the filter?
- What does the manual say about installation?
- What is the warranty period?
- Remember that I prefer simple instructions
"""
    )


def cli_main():

    while True:

        print_menu()

        choice = input(
            "Enter your choice: "
        ).strip()

        if choice == "1":

            question = input(
                "\nAsk the Product Manual Assistant: "
            )

            answer = smart_workflow(
                question
            )

            print(
                "\nFINAL ANSWER:"
            )

            print(answer)

        elif choice == "2":

            manuals = get_manual_files()

            if not manuals:

                print(
                    "\nNo PDF manuals uploaded."
                )

            else:

                print(
                    "\nUPLOADED MANUALS:"
                )

                for number, manual in enumerate(
                    manuals,
                    start=1,
                ):

                    print(
                        f"{number}. {manual.name}"
                    )

        elif choice == "3":

            information = input(
                "\nEnter information to remember: "
            )

            valid, guarded = (
                input_guardrail(
                    information
                )
            )

            if valid:

                save_memory(
                    guarded
                )

                print(
                    "\nMemory saved successfully."
                )

            else:

                print(
                    f"\n{guarded}"
                )

        elif choice == "4":

            if not session_history:

                print(
                    "\nNo session history yet."
                )

            else:

                print(
                    "\nSESSION HISTORY"
                )

                for number, item in enumerate(
                    session_history,
                    start=1,
                ):

                    print(
                        f"\n{number}. Question:"
                    )

                    print(
                        item["task"]
                    )

                    print(
                        "\nAnswer:"
                    )

                    print(
                        item["answer"]
                    )

        elif choice == "5":

            saved = (
                load_persistent_history()
            )

            if not saved:

                print(
                    "\nNo persistent history yet."
                )

            else:

                print(
                    "\nPERSISTENT HISTORY"
                )

                for number, item in enumerate(
                    saved,
                    start=1,
                ):

                    print(
                        f"\n{number}. Question:"
                    )

                    print(
                        item["task"]
                    )

                    print(
                        "\nAnswer:"
                    )

                    print(
                        item["answer"]
                    )

        elif choice == "6":

            print(
                "\nProduct Manual Troubleshooter stopped."
            )

            break

        else:

            print(
                "\nInvalid choice. Please try again."
            )


# ============================================================
# START CLI
# ============================================================

if __name__ == "__main__":
    cli_main()