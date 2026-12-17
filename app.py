"""DataAI — Intelligent Data Analyst.

Local-first Flask application for structured data analysis,
controlled analytical execution and grounded AI insights.
"""

import logging
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
)

from werkzeug.exceptions import (
    HTTPException,
    RequestEntityTooLarge,
)

from werkzeug.utils import secure_filename

from config import (
    APP_DESCRIPTION,
    APP_NAME,
    APP_VERSION,
    FLASK_DEBUG,
    FLASK_HOST,
    FLASK_PORT,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    MAX_HISTORY_ITEMS,
    MAX_QUESTION_LENGTH,
    OLLAMA_MODEL,
)

from dataai.ingestion import DatasetValidationError

from dataai.insights import generate_insights

from dataai.llm import (
    LLMError,
    check_ollama,
)

from dataai.pipeline import (
    analyze_question,
    initialize_dataset,
    validate_json_result,
)

from dataai.reporting import generate_report

from dataai.visualization import generate_visualization


# --------------------------------------------------
# Flask application configuration
# --------------------------------------------------

app = Flask(__name__)

app.config.update(
    MAX_CONTENT_LENGTH=MAX_FILE_SIZE_BYTES + 1024 * 1024,
    TRUSTED_HOSTS=["127.0.0.1", "localhost"],
    JSON_SORT_KEYS=False,
)

app.json.sort_keys = False


# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("dataai")


# --------------------------------------------------
# In-memory application state
# --------------------------------------------------

class ApplicationState:
    """Manage a single active dataset and bounded history."""

    def __init__(self):

        self.lock = threading.RLock()

        self.dataset_id = None
        self.filename = None
        self.dataframe = None
        self.profile = None
        self.uploaded_at = None
        self.file_size = None

        self.history = OrderedDict()

    def set_dataset(
        self,
        filename: str,
        dataframe: pd.DataFrame,
        profile: dict,
        file_size: int,
    ) -> dict:
        """Replace the active dataset and clear previous history."""

        with self.lock:

            self.dataset_id = uuid4().hex
            self.filename = filename
            self.dataframe = dataframe
            self.profile = profile
            self.file_size = file_size

            self.uploaded_at = datetime.now(
                timezone.utc
            ).isoformat()

            self.history.clear()

            return self.dataset_info()

    def clear_dataset(self) -> None:
        """Release the active dataset and associated analyses."""

        with self.lock:

            self.dataset_id = None
            self.filename = None
            self.dataframe = None
            self.profile = None
            self.uploaded_at = None
            self.file_size = None

            self.history.clear()

    def dataset_info(self) -> dict | None:
        """Return frontend-compatible dataset information."""

        with self.lock:

            if self.dataframe is None:
                return None

            return {
                "dataset_id": self.dataset_id,
                "filename": self.filename,
                "file_size": self.file_size,
                "uploaded_at": self.uploaded_at,
                "profile": self.profile,
            }

    def snapshot(self) -> tuple:
        """Return references to the current dataset."""

        with self.lock:

            return (
                self.dataset_id,
                self.filename,
                self.dataframe,
                self.profile,
            )

    def save_analysis(
        self,
        dataset_id: str,
        response: dict,
    ) -> bool:
        """Store an analysis if its source dataset is still active."""

        with self.lock:

            if dataset_id != self.dataset_id:
                return False

            analysis_id = response["analysis_id"]

            self.history[analysis_id] = response

            while len(self.history) > MAX_HISTORY_ITEMS:
                self.history.popitem(last=False)

            return True

    def get_history(self) -> list[dict]:
        """Return lightweight analysis history entries."""

        with self.lock:

            entries = []

            for response in reversed(
                list(self.history.values())
            ):

                entries.append({
                    "analysis_id": response["analysis_id"],
                    "timestamp": response["timestamp"],
                    "question": response["question"],
                    "status": response["status"],
                    "tool": response.get("tool"),
                    "total_time_ms": response.get(
                        "metrics", {}
                    ).get("total_time_ms", 0),
                    "report_available": (
                        response["status"] == "success"
                    ),
                })

            return entries

    def get_analysis(self, analysis_id: str) -> dict | None:
        """Retrieve a complete stored analysis."""

        with self.lock:

            return self.history.get(analysis_id)

    def report_snapshot(self, analysis_id: str) -> tuple:
        """Retrieve a stored analysis with its dataset metadata."""

        with self.lock:

            return (
                self.history.get(analysis_id),
                self.filename,
                self.profile,
            )


state = ApplicationState()

analysis_lock = threading.Lock()
upload_lock = threading.Lock()


# --------------------------------------------------
# API response helpers
# --------------------------------------------------

def api_success(
    data: dict | list | None = None,
    status_code: int = 200,
):
    """Return a consistent successful API response."""

    return jsonify({
        "success": True,
        "data": data,
    }), status_code


def api_error(
    message: str,
    error_code: str,
    status_code: int = 400,
):
    """Return a controlled API error."""

    return jsonify({
        "success": False,
        "error": {
            "code": error_code,
            "message": message,
        },
    }), status_code


# --------------------------------------------------
# Browser security
# --------------------------------------------------

@app.before_request
def validate_local_request():
    """Restrict browser state-changing requests to this application."""

    if request.method not in {
        "POST",
        "PUT",
        "PATCH",
        "DELETE",
    }:
        return None

    allowed_origins = {
        f"http://127.0.0.1:{FLASK_PORT}",
        f"http://localhost:{FLASK_PORT}",
    }

    origin = request.headers.get("Origin")

    if origin is not None and origin not in allowed_origins:

        return api_error(
            "Cross-origin requests are not allowed.",
            "INVALID_ORIGIN",
            403,
        )

    if request.headers.get("X-DataAI-Request") != "1":

        return api_error(
            "Missing application request header.",
            "INVALID_REQUEST_HEADER",
            403,
        )

    return None


@app.after_request
def apply_security_headers(response):
    """Apply browser security and privacy headers."""

    response.headers["X-Content-Type-Options"] = "nosniff"

    response.headers["X-Frame-Options"] = "DENY"

    response.headers["Referrer-Policy"] = "no-referrer"

    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=()"
    )

    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; "
        "font-src 'self'; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "frame-ancestors 'none'; "
        "base-uri 'none'; "
        "form-action 'self';"
    )

    if request.path.startswith("/api/"):

        response.headers["Cache-Control"] = (
            "no-store, no-cache, must-revalidate"
        )

    return response


# --------------------------------------------------
# Main dashboard
# --------------------------------------------------

@app.get("/")
def dashboard():
    """Render the DataAI dashboard."""

    return render_template(
        "index.html",
        app_name=APP_NAME,
        app_description=APP_DESCRIPTION,
        app_version=APP_VERSION,
        model_name=OLLAMA_MODEL,
        max_file_size=MAX_FILE_SIZE_MB,
        max_question_length=MAX_QUESTION_LENGTH,
    )


# --------------------------------------------------
# Application health
# --------------------------------------------------

@app.get("/api/health")
def health():
    """Return local application and model availability."""

    try:

        ollama = check_ollama()

        model_status = {
            "available": ollama["model_available"],
            "connected": ollama["available"],
            "model": OLLAMA_MODEL,
        }

    except LLMError:

        model_status = {
            "available": False,
            "connected": False,
            "model": OLLAMA_MODEL,
        }

    return api_success({
        "application": APP_NAME,
        "version": APP_VERSION,
        "status": "online",
        "local_inference": True,
        "model": model_status,
        "dataset_loaded": state.dataset_info() is not None,
    })


# --------------------------------------------------
# Dataset upload
# --------------------------------------------------

@app.post("/api/upload")
def upload_dataset():
    """Validate, load and profile an uploaded dataset."""

    uploaded_file = request.files.get("file")

    if uploaded_file is None:

        return api_error(
            "Please select a CSV or Excel file.",
            "MISSING_FILE",
        )

    if not uploaded_file.filename:

        return api_error(
            "The selected file has no filename.",
            "INVALID_FILENAME",
        )

    original_name = Path(
        uploaded_file.filename
    ).name

    filename = secure_filename(original_name)

    if not filename:

        return api_error(
            "The selected filename is invalid.",
            "INVALID_FILENAME",
        )

    if not upload_lock.acquire(blocking=False):

        return api_error(
            "Another dataset is currently being processed.",
            "UPLOAD_BUSY",
            409,
        )

    start_time = time.perf_counter()

    try:

        content = uploaded_file.read(
            MAX_FILE_SIZE_BYTES + 1
        )

        if len(content) > MAX_FILE_SIZE_BYTES:

            return api_error(
                f"File exceeds the {MAX_FILE_SIZE_MB} MB limit.",
                "FILE_TOO_LARGE",
                413,
            )

        dataframe, profile = initialize_dataset(
            filename=filename,
            content=content,
        )

        # Reject profiles that cannot be represented in standard JSON.
        validate_json_result(profile)

        dataset = state.set_dataset(
            filename=filename,
            dataframe=dataframe,
            profile=profile,
            file_size=len(content),
        )

        processing_time = round(
            (time.perf_counter() - start_time) * 1000,
            3,
        )

        logger.info(
            "Dataset loaded: %s rows, %s columns.",
            len(dataframe),
            len(dataframe.columns),
        )

        return api_success({
            "dataset": dataset,
            "processing_time_ms": processing_time,
        })

    except DatasetValidationError as exc:

        return api_error(
            str(exc),
            "INVALID_DATASET",
        )

    except Exception:

        logger.exception(
            "Unexpected dataset processing failure."
        )

        return api_error(
            "The dataset could not be processed. "
            "Please check its format and contents.",
            "DATASET_PROCESSING_ERROR",
            422,
        )

    finally:

        uploaded_file.close()

        upload_lock.release()


# --------------------------------------------------
# Active dataset information
# --------------------------------------------------

@app.get("/api/dataset")
def get_dataset():
    """Return the active dataset profile."""

    return api_success({
        "dataset": state.dataset_info(),
    })


# --------------------------------------------------
# Dataset removal
# --------------------------------------------------

@app.delete("/api/dataset")
def remove_dataset():
    """Remove the active dataset and analysis history."""

    state.clear_dataset()

    logger.info("Active dataset cleared.")

    return api_success({
        "message": "Dataset removed successfully.",
    })


# --------------------------------------------------
# Natural language analytical execution
# --------------------------------------------------

@app.post("/api/analyze")
def analyze():
    """Execute a complete natural language analysis workflow."""

    if not request.is_json:

        return api_error(
            "A JSON request is required.",
            "INVALID_CONTENT_TYPE",
            415,
        )

    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):

        return api_error(
            "Invalid JSON request.",
            "INVALID_JSON",
        )

    if set(payload) - {"question", "dataset_id"}:

        return api_error(
            "Unexpected analysis arguments.",
            "INVALID_ARGUMENTS",
        )

    question = payload.get("question")

    if not isinstance(question, str) or not question.strip():

        return api_error(
            "Please enter an analysis question.",
            "MISSING_QUESTION",
        )

    question = question.strip()

    if len(question) > MAX_QUESTION_LENGTH:

        return api_error(
            f"Questions cannot exceed "
            f"{MAX_QUESTION_LENGTH} characters.",
            "QUESTION_TOO_LONG",
        )

    dataset_id, filename, dataframe, profile = state.snapshot()

    if dataframe is None or profile is None:

        return api_error(
            "Upload a dataset before asking a question.",
            "NO_DATASET",
            409,
        )

    requested_dataset_id = payload.get("dataset_id")

    if (
        requested_dataset_id is not None
        and requested_dataset_id != dataset_id
    ):

        return api_error(
            "The active dataset has changed. Please try again.",
            "DATASET_CHANGED",
            409,
        )

    if not analysis_lock.acquire(blocking=False):

        return api_error(
            "Another analysis is currently running.",
            "ANALYSIS_BUSY",
            409,
        )

    request_start = time.perf_counter()

    try:

        # --------------------------------------------------
        # AI planning and deterministic calculation
        # --------------------------------------------------

        response = analyze_question(
            question=question,
            df=dataframe,
            profile=profile,
        )

        response["dataset_id"] = dataset_id
        response["dataset_name"] = filename

        response["visualization"] = None
        response["insights"] = None
        response["report_available"] = False

        pipeline_time = response["metrics"]["total_time_ms"]

        response["metrics"]["pipeline_time_ms"] = pipeline_time

        # --------------------------------------------------
        # Visualization generation
        # --------------------------------------------------

        if response["status"] == "success":

            analysis = response["analysis"]

            visualization_start = time.perf_counter()

            try:

                visualization = generate_visualization(
                    analysis,
                    dataframe,
                )

                if visualization is not None:

                    validate_json_result(visualization)

                    response["visualization"] = visualization

            except Exception:

                logger.exception(
                    "Visualization generation failed."
                )

                response["warnings"].append(
                    "The chart could not be generated. "
                    "Calculated results remain available."
                )

            response["metrics"]["visualization_time_ms"] = round(
                (time.perf_counter() - visualization_start) * 1000,
                3,
            )

            # --------------------------------------------------
            # Grounded analytical insights
            # --------------------------------------------------

            try:

                insights = generate_insights(
                    question=question,
                    analysis=analysis,
                    use_ai=True,
                )

                validate_json_result(insights)

                response["insights"] = insights

                response["metrics"]["insight_time_ms"] = (
                    insights["metrics"]["generation_time_ms"]
                )

                insight_inference = insights["metrics"].get(
                    "inference"
                )

                if insight_inference:

                    response["metrics"]["insight_tokens"] = (
                        insight_inference.get("total_tokens", 0)
                    )

                else:

                    response["metrics"]["insight_tokens"] = 0

            except Exception:

                logger.exception(
                    "Insight generation failed."
                )

                response["warnings"].append(
                    "Insights could not be generated. "
                    "Calculated results remain available."
                )

            response["report_available"] = True

        # --------------------------------------------------
        # Final request metrics
        # --------------------------------------------------

        response["metrics"]["total_time_ms"] = round(
            (time.perf_counter() - request_start) * 1000,
            3,
        )

        response["metrics"]["combined_tokens"] = (
            response["metrics"].get("total_tokens", 0)
            + response["metrics"].get("insight_tokens", 0)
        )

        validate_json_result(response)

        # Avoid storing results against a replaced dataset.
        saved = state.save_analysis(
            dataset_id,
            response,
        )

        if not saved:

            return api_error(
                "The dataset changed during analysis. "
                "Please submit your question again.",
                "DATASET_CHANGED",
                409,
            )

        logger.info(
            "Analysis completed: tool=%s status=%s duration=%s ms",
            response.get("tool"),
            response["status"],
            response["metrics"]["total_time_ms"],
        )

        return api_success(response)

    except Exception:

        logger.exception(
            "Unexpected analysis pipeline failure."
        )

        return api_error(
            "An unexpected error occurred during analysis.",
            "INTERNAL_ANALYSIS_ERROR",
            500,
        )

    finally:

        analysis_lock.release()


# --------------------------------------------------
# Analysis history
# --------------------------------------------------

@app.get("/api/history")
def analysis_history():
    """Return recent analytical activity."""

    history = state.get_history()

    return api_success({
        "history": history,
        "count": len(history),
        "maximum": MAX_HISTORY_ITEMS,
    })


@app.get("/api/history/<analysis_id>")
def history_detail(analysis_id: str):
    """Retrieve a previous analytical response."""

    response = state.get_analysis(
        analysis_id
    )

    if response is None:

        return api_error(
            "The requested analysis was not found.",
            "ANALYSIS_NOT_FOUND",
            404,
        )

    return api_success(response)


# --------------------------------------------------
# Downloadable reports
# --------------------------------------------------

@app.get("/api/report/<analysis_id>")
def download_report(analysis_id: str):
    """Generate and download a standalone HTML report."""

    response, filename, profile = state.report_snapshot(
        analysis_id
    )

    if response is None:

        return api_error(
            "The requested report was not found.",
            "REPORT_NOT_FOUND",
            404,
        )

    if response["status"] != "success":

        return api_error(
            "Reports require a completed analysis.",
            "REPORT_UNAVAILABLE",
        )

    try:

        report_html = generate_report(
            response=response,
            dataset_name=filename,
            profile=profile,
            insights=response.get("insights"),
        )

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S")

        download_name = (
            f"DataAI_Report_{timestamp}.html"
        )

        report_response = Response(
            report_html,
            content_type="text/html; charset=utf-8",
        )

        report_response.headers["Content-Disposition"] = (
            f'attachment; filename="{download_name}"'
        )

        return report_response

    except Exception:

        logger.exception(
            "Report generation failed."
        )

        return api_error(
            "The report could not be generated.",
            "REPORT_GENERATION_ERROR",
            500,
        )


# --------------------------------------------------
# Global error handlers
# --------------------------------------------------

@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(error):

    return api_error(
        f"The uploaded file exceeds the "
        f"{MAX_FILE_SIZE_MB} MB limit.",
        "FILE_TOO_LARGE",
        413,
    )


@app.errorhandler(HTTPException)
def handle_http_error(error):

    return api_error(
        error.description,
        error.name.upper().replace(" ", "_"),
        error.code,
    )


@app.errorhandler(Exception)
def handle_unexpected_error(error):

    logger.exception(
        "Unhandled application error."
    )

    return api_error(
        "An unexpected application error occurred.",
        "INTERNAL_SERVER_ERROR",
        500,
    )


# --------------------------------------------------
# Application entry point
# --------------------------------------------------

if __name__ == "__main__":

    print()
    print("=" * 58)
    print(f"  {APP_NAME} — {APP_DESCRIPTION}")
    print(f"  Version: {APP_VERSION}")
    print(f"  Model: {OLLAMA_MODEL}")
    print(f"  Dashboard: http://{FLASK_HOST}:{FLASK_PORT}")
    print(f"  Maximum upload: {MAX_FILE_SIZE_MB} MB")
    print("  Local-first inference enabled")
    print("=" * 58)
    print()

    app.run(
        host=FLASK_HOST,
        port=FLASK_PORT,
        debug=FLASK_DEBUG,
        threaded=True,
        use_reloader=False,
    )