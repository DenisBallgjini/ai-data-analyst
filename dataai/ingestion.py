"""Dataset ingestion and validation for DataAI."""

import csv
import re
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from config import (
    ALLOWED_EXTENSIONS,
    MAX_COLUMNS,
    MAX_DATAFRAME_MEMORY_MB,
    MAX_EXCEL_UNCOMPRESSED_MB,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    MAX_ROWS,
)


class DatasetValidationError(ValueError):
    """Raised when a dataset fails validation."""


def validate_file(filename: str, content: bytes) -> str:
    """Validate the file extension and file size."""

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise DatasetValidationError(
            "Unsupported file format. Please upload a CSV or XLSX file."
        )

    if not content:
        raise DatasetValidationError(
            "The uploaded file is empty."
        )

    if len(content) > MAX_FILE_SIZE_BYTES:
        raise DatasetValidationError(
            f"File exceeds the {MAX_FILE_SIZE_MB} MB limit."
        )

    return extension


def normalize_columns(columns: list) -> list[str]:
    """Normalize column names and reject ambiguous headers."""

    if len(columns) > MAX_COLUMNS:
        raise DatasetValidationError(
            f"Dataset exceeds the maximum of {MAX_COLUMNS} columns."
        )

    normalized = []

    for column in columns:
        if column is None or pd.isna(column):
            raise DatasetValidationError(
                "Column names cannot be empty."
            )

        name = str(column).strip().lower()

        name = re.sub(r"[^\w]+", "_", name)
        name = name.strip("_")

        if not name:
            raise DatasetValidationError(
                "Column names cannot be empty or contain only symbols."
            )

        if name in normalized:
            raise DatasetValidationError(
                f"Duplicate column name after normalization: '{name}'."
            )

        normalized.append(name)

    return normalized


def read_csv(content: bytes) -> pd.DataFrame:
    """Read and validate a UTF-8 encoded CSV dataset."""

    try:
        text = content.decode("utf-8-sig")

        if "\x00" in text:
            raise DatasetValidationError(
                "CSV file contains invalid null characters."
            )

        reader = csv.reader(
            StringIO(text, newline=""),
            strict=True,
        )

        headers = next(reader, None)

        if not headers:
            raise DatasetValidationError(
                "CSV file does not contain a valid header."
            )

        columns = normalize_columns(headers)

        row_count = 0

        for row in reader:
            if not row:
                continue

            row_count += 1

            if row_count > MAX_ROWS:
                raise DatasetValidationError(
                    f"Dataset exceeds the maximum of {MAX_ROWS:,} rows."
                )

            if len(row) != len(columns):
                raise DatasetValidationError(
                    f"Inconsistent number of fields near CSV "
                    f"line {reader.line_num}."
                )

        df = pd.read_csv(
            StringIO(text),
            header=0,
            names=columns,
            dtype={
                name: "str" for name in columns
                if re.search(r"(^id_|(^|_)(id|uuid|code|zip|postcode|sku)$)", name)
            },
            nrows=MAX_ROWS + 1,
            keep_default_na=False,
            na_values=[""],
        )

        return df

    except UnicodeDecodeError as exc:
        raise DatasetValidationError(
            "CSV file must use UTF-8 encoding."
        ) from exc

    except (csv.Error, pd.errors.ParserError) as exc:
        raise DatasetValidationError(
            "The CSV file is malformed or cannot be parsed."
        ) from exc

    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError(
            "The CSV file contains no data."
        ) from exc


def validate_excel_archive(content: bytes) -> None:
    """Check Excel archive structure and declared expansion size."""

    try:
        with ZipFile(BytesIO(content)) as archive:
            members = archive.infolist()

            total_size = sum(
                member.file_size for member in members
            )

            max_size = MAX_EXCEL_UNCOMPRESSED_MB * 1024 * 1024

            if total_size > max_size:
                raise DatasetValidationError(
                    "The expanded Excel file exceeds the "
                    f"{MAX_EXCEL_UNCOMPRESSED_MB} MB limit."
                )

            if "xl/workbook.xml" not in archive.namelist():
                raise DatasetValidationError(
                    "The file is not a valid Excel workbook."
                )

            if any(member.flag_bits & 1 for member in members):
                raise DatasetValidationError(
                    "Encrypted Excel files are not supported."
                )

    except BadZipFile as exc:
        raise DatasetValidationError(
            "The Excel file is corrupted or invalid."
        ) from exc


def read_excel(content: bytes) -> pd.DataFrame:
    """Read the first worksheet of an Excel workbook."""

    validate_excel_archive(content)

    workbook = None

    try:
        workbook = load_workbook(
            BytesIO(content),
            read_only=True,
            data_only=True,
            keep_links=False,
        )

        if not workbook.worksheets:
            raise DatasetValidationError(
                "The Excel workbook contains no worksheets."
            )

        worksheet = workbook.worksheets[0]

        if worksheet.max_column and worksheet.max_column > MAX_COLUMNS:
            raise DatasetValidationError(
                f"Dataset exceeds the maximum of {MAX_COLUMNS} columns."
            )

        if worksheet.max_row and worksheet.max_row > MAX_ROWS + 1:
            raise DatasetValidationError(
                f"Dataset exceeds the maximum of {MAX_ROWS:,} rows."
            )

        rows = worksheet.iter_rows(values_only=True)
        headers = next(rows, None)

        if not headers:
            raise DatasetValidationError(
                "The Excel worksheet is empty."
            )

        columns = normalize_columns(list(headers))
        records = []

        for row_number, row in enumerate(rows, start=1):
            if row_number > MAX_ROWS:
                raise DatasetValidationError(
                    f"Dataset exceeds the maximum of {MAX_ROWS:,} rows."
                )

            if len(row) > len(columns):
                raise DatasetValidationError(
                    "Excel row contains more values than the header."
                )

            if all(value is None for value in row):
                continue

            records.append(row)

        return pd.DataFrame(records, columns=columns)

    except DatasetValidationError:
        raise

    except (
        InvalidFileException,
        BadZipFile,
        KeyError,
        ValueError,
        OSError,
    ) as exc:
        raise DatasetValidationError(
            "The Excel file could not be processed."
        ) from exc

    finally:
        if workbook is not None:
            workbook.close()


def validate_dataframe(df: pd.DataFrame) -> None:
    """Validate dataset dimensions and memory consumption."""

    if df.empty or df.dropna(how="all").empty:
        raise DatasetValidationError(
            "The dataset contains no usable records."
        )

    if len(df) > MAX_ROWS:
        raise DatasetValidationError(
            f"Dataset exceeds the maximum of {MAX_ROWS:,} rows."
        )

    if len(df.columns) > MAX_COLUMNS:
        raise DatasetValidationError(
            f"Dataset exceeds the maximum of {MAX_COLUMNS} columns."
        )

    memory_bytes = df.memory_usage(
        index=True,
        deep=True,
    ).sum()

    memory_mb = memory_bytes / (1024 * 1024)

    if memory_mb > MAX_DATAFRAME_MEMORY_MB:
        raise DatasetValidationError(
            f"Dataset requires {memory_mb:.2f} MB of memory, "
            f"exceeding the {MAX_DATAFRAME_MEMORY_MB} MB limit."
        )


def load_dataset(filename: str, content: bytes) -> pd.DataFrame:
    """Load a validated dataset from file contents."""

    extension = validate_file(filename, content)

    if extension == ".csv":
        df = read_csv(content)
    else:
        df = read_excel(content)

    validate_dataframe(df)

    return df