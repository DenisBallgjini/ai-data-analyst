"""Central configuration for DataAI."""

import os
from pathlib import Path


# --------------------------------------------------
# Application
# --------------------------------------------------

APP_NAME = "DataAI"
APP_DESCRIPTION = "Intelligent Data Analyst"
APP_VERSION = "0.1.0"

BASE_DIR = Path(__file__).resolve().parent


# --------------------------------------------------
# Dataset limits
# --------------------------------------------------

ALLOWED_EXTENSIONS = {".csv", ".xlsx"}

MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

MAX_ROWS = 100_000
MAX_COLUMNS = 50
MAX_DATAFRAME_MEMORY_MB = 100
MAX_EXCEL_UNCOMPRESSED_MB = 50

PREVIEW_ROWS = 10


# --------------------------------------------------
# Analysis limits
# --------------------------------------------------

DEFAULT_RESULT_LIMIT = 10
MAX_RESULT_ROWS = 100
MAX_CHART_CATEGORIES = 20
MAX_FILTERS = 2
MAX_QUESTION_LENGTH = 500
MAX_HISTORY_ITEMS = 20


# --------------------------------------------------
# Ollama
# --------------------------------------------------

OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = os.getenv("DATAAI_MODEL", "llama3.2:3b")

OLLAMA_TIMEOUT = 120
OLLAMA_TEMPERATURE = 0.0
OLLAMA_CONTEXT_SIZE = 4096
OLLAMA_MAX_TOKENS = 512

MAX_PLANNING_RETRIES = 1


# --------------------------------------------------
# DuckDB
# --------------------------------------------------

DUCKDB_THREADS = 2
DUCKDB_MEMORY_LIMIT = "256MB"


# --------------------------------------------------
# Statistical analysis
# --------------------------------------------------

IQR_MULTIPLIER = 1.5


# --------------------------------------------------
# Flask
# --------------------------------------------------

FLASK_HOST = "127.0.0.1"
FLASK_PORT = int(os.getenv("DATAAI_PORT", "5001"))
FLASK_DEBUG = False