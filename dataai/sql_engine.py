"""Restricted in-memory DuckDB engine for DataAI."""

import duckdb
import pandas as pd

from config import (
    DEFAULT_RESULT_LIMIT,
    DUCKDB_MEMORY_LIMIT,
    DUCKDB_THREADS,
    MAX_RESULT_ROWS,
)


class SQLEngineError(ValueError):
    """Raised when a controlled SQL operation cannot be performed."""


class DataEngine:
    """Execute predefined SQL operations against one dataset."""

    def __init__(self, df: pd.DataFrame):
        """Create an isolated in-memory DuckDB connection."""

        if not isinstance(df, pd.DataFrame):
            raise SQLEngineError(
                "A Pandas DataFrame is required."
            )

        if df.empty:
            raise SQLEngineError(
                "Cannot initialize the engine with an empty dataset."
            )

        if not all(
            isinstance(column, str) and column.strip()
            for column in df.columns
        ):
            raise SQLEngineError(
                "All columns must have valid string names."
            )

        normalized_names = [
            column.casefold() for column in df.columns
        ]

        if len(set(normalized_names)) != len(normalized_names):
            raise SQLEngineError(
                "Duplicate column names are not allowed."
            )

        self._columns = tuple(df.columns)
        self._closed = False
        self._connection = None

        try:
            self._connection = duckdb.connect(
                database=":memory:",
                config={
                    "threads": str(DUCKDB_THREADS),
                    "memory_limit": DUCKDB_MEMORY_LIMIT,
                    "enable_external_access": "false",
                    "autoinstall_known_extensions": "false",
                    "autoload_known_extensions": "false",
                    "temp_directory": "",
                },
            )

            self._connection.register("dataset", df)

            self._connection.execute(
                "SET lock_configuration = true"
            )

        except duckdb.Error as exc:
            self.close()

            raise SQLEngineError(
                f"Failed to initialize DuckDB: {exc}"
            ) from exc

    @property
    def columns(self) -> tuple[str, ...]:
        """Return the available dataset columns."""

        return self._columns

    @property
    def closed(self) -> bool:
        """Return whether the engine has been closed."""

        return self._closed

    def _ensure_open(self) -> None:
        """Reject operations after the connection is closed."""

        if self._closed or self._connection is None:
            raise SQLEngineError(
                "The database connection is closed."
            )

    def _quote_column(self, column: str) -> str:
        """Validate and safely quote a dataset column."""

        if not isinstance(column, str):
            raise SQLEngineError(
                "Column name must be a string."
            )

        if column not in self._columns:
            raise SQLEngineError(
                f"Column '{column}' does not exist in the dataset."
            )

        escaped = column.replace('"', '""')

        return f'"{escaped}"'

    @staticmethod
    def _validate_limit(limit: int) -> int:
        """Validate the maximum number of returned records."""

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise SQLEngineError(
                "Result limit must be an integer."
            )

        if not 1 <= limit <= MAX_RESULT_ROWS:
            raise SQLEngineError(
                f"Result limit must be between 1 and "
                f"{MAX_RESULT_ROWS}."
            )

        return limit

    def _execute(
        self,
        query: str,
        parameters: list | None = None,
    ) -> pd.DataFrame:
        """Execute an internally constructed query."""

        self._ensure_open()

        try:
            return self._connection.execute(
                query,
                parameters if parameters is not None else [],
            ).fetchdf()

        except duckdb.Error as exc:
            raise SQLEngineError(
                f"Analytical query failed: {exc}"
            ) from exc

    def row_count(self) -> int:
        """Return the total number of dataset records."""

        result = self._execute(
            "SELECT COUNT(*) AS row_count FROM dataset"
        )

        return int(result.iloc[0, 0])

    def preview(
        self,
        limit: int = DEFAULT_RESULT_LIMIT,
    ) -> pd.DataFrame:
        """Return a bounded preview of the dataset."""

        limit = self._validate_limit(limit)

        return self._execute(
            "SELECT * FROM dataset LIMIT ?",
            [limit],
        )

    def select_columns(
        self,
        columns: list[str],
        limit: int = DEFAULT_RESULT_LIMIT,
    ) -> pd.DataFrame:
        """Return selected columns from the dataset."""

        if not isinstance(columns, list) or not columns:
            raise SQLEngineError(
                "Provide a non-empty list of columns."
            )

        quoted_columns = [
            self._quote_column(column)
            for column in columns
        ]

        if len(set(columns)) != len(columns):
            raise SQLEngineError(
                "Duplicate column selections are not allowed."
            )

        limit = self._validate_limit(limit)

        selected = ", ".join(quoted_columns)

        query = (
            f"SELECT {selected} "
            "FROM dataset "
            "LIMIT ?"
        )

        return self._execute(query, [limit])

    def count_matching(
        self,
        column: str,
        value: str | int | float | bool,
    ) -> int:
        """Count records matching a parameterized value."""

        quoted_column = self._quote_column(column)

        if not isinstance(value, (str, int, float, bool)):
            raise SQLEngineError(
                "Unsupported filter value."
            )

        query = (
            "SELECT COUNT(*) AS matching_rows "
            "FROM dataset "
            f"WHERE {quoted_column} = ?"
        )

        result = self._execute(query, [value])

        return int(result.iloc[0, 0])

    def security_settings(self) -> dict:
        """Return relevant database configuration settings."""

        result = self._execute(
            """
            SELECT
                current_setting('enable_external_access')
                    AS external_access,
                current_setting('autoinstall_known_extensions')
                    AS extension_installation,
                current_setting('autoload_known_extensions')
                    AS extension_loading,
                current_setting('lock_configuration')
                    AS configuration_locked,
                current_setting('threads')
                    AS threads,
                current_setting('memory_limit')
                    AS memory_limit
            """
        )

        row = result.iloc[0]

        return {
            "external_access": bool(row["external_access"]),
            "extension_installation": bool(
                row["extension_installation"]
            ),
            "extension_loading": bool(
                row["extension_loading"]
            ),
            "configuration_locked": bool(
                row["configuration_locked"]
            ),
            "threads": int(row["threads"]),
            "memory_limit": str(row["memory_limit"]),
        }

    def aggregate(
        self,
        group_by: str,
        metric: str,
        operation: str = "sum",
        sort: str = "descending",
        limit: int = DEFAULT_RESULT_LIMIT,
    ) -> pd.DataFrame:
        """Group, aggregate and rank dataset records."""

        group_column = self._quote_column(group_by)
        metric_column = self._quote_column(metric)

        if group_by == metric:
            raise SQLEngineError(
                "Grouping and metric columns must be different."
            )

        operations = {
            "sum": "SUM",
            "mean": "AVG",
            "count": "COUNT",
            "min": "MIN",
            "max": "MAX",
            "median": "MEDIAN",
        }

        sort_directions = {
            "ascending": "ASC",
            "descending": "DESC",
        }

        if (
            not isinstance(operation, str)
            or operation not in operations
        ):
            raise SQLEngineError(
                f"Unsupported aggregation operation: '{operation}'."
            )

        if (
            not isinstance(sort, str)
            or sort not in sort_directions
        ):
            raise SQLEngineError(
                "Sort direction must be ascending or descending."
            )

        limit = self._validate_limit(limit)

        sql_operation = operations[operation]
        sql_direction = sort_directions[sort]

        query = f"""
            SELECT
                {group_column} AS group_value,
                {sql_operation}({metric_column}) AS metric_value,
                COUNT(*) AS record_count,
                COUNT({metric_column}) AS valid_count
            FROM dataset
            WHERE {group_column} IS NOT NULL
            GROUP BY {group_column}
            ORDER BY
                metric_value {sql_direction} NULLS LAST,
                group_value ASC
            LIMIT ?
        """

        return self._execute(query, [limit])

    def close(self) -> None:
        """Close the database connection and release resources."""

        if self._connection is not None:
            self._connection.close()
            self._connection = None

        self._closed = True

    def __enter__(self):
        """Support context manager usage."""

        self._ensure_open()

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Close the connection when leaving the context."""

        self.close()

        return False