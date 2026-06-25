"""
File Reader Tool
Reads text content from local files for agent consumption.
"""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".txt", ".md", ".json", ".csv", ".py", ".yaml", ".yml"}
MAX_FILE_SIZE_BYTES = 1_000_000  # 1 MB


class FileReaderTool:
    """Safely reads local text files."""

    def read(self, file_path: str, encoding: str = "utf-8") -> str:
        """
        Read a file and return its content as a string.

        Args:
            file_path: Path to the file
            encoding: File encoding (default utf-8)

        Returns:
            File content string

        Raises:
            FileNotFoundError, ValueError, IOError
        """
        path = Path(file_path).resolve()

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {path.suffix}. "
                f"Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )
        if path.stat().st_size > MAX_FILE_SIZE_BYTES:
            raise ValueError(f"File too large (>{MAX_FILE_SIZE_BYTES // 1024}KB): {path}")

        logger.info(f"[FileReader] Reading: {path}")
        content = path.read_text(encoding=encoding)
        logger.info(f"[FileReader] Read {len(content)} chars from {path.name}")
        return content

    def read_lines(self, file_path: str, max_lines: int = 1000) -> list[str]:
        """Read a file and return its lines, up to max_lines."""
        content = self.read(file_path)
        return content.splitlines()[:max_lines]


file_reader_tool = FileReaderTool()
