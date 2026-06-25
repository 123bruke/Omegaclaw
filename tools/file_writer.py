"""
File Writer Tool
Writes agent output to local files.
"""

import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("./outputs")


class FileWriterTool:
    """Writes text content to local output files."""

    def __init__(self, output_dir: Path = OUTPUT_DIR):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write(self, filename: str, content: str, encoding: str = "utf-8") -> Path:
        """
        Write content to a file in the output directory.

        Args:
            filename: Target filename (will be placed in output_dir)
            content: String content to write
            encoding: File encoding

        Returns:
            Path to the written file
        """
        path = (self.output_dir / filename).resolve()

        # Safety check: keep within output dir
        if not str(path).startswith(str(self.output_dir.resolve())):
            raise ValueError("File path escapes output directory")

        logger.info(f"[FileWriter] Writing {len(content)} chars to {path}")
        path.write_text(content, encoding=encoding)
        logger.info(f"[FileWriter] Done: {path}")
        return path

    def write_timestamped(self, prefix: str, content: str, ext: str = "txt") -> Path:
        """Write content with a timestamped filename."""
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filename = f"{prefix}_{ts}.{ext}"
        return self.write(filename, content)

    def append(self, filename: str, content: str, encoding: str = "utf-8") -> Path:
        """Append content to an existing file (or create if missing)."""
        path = self.output_dir / filename
        logger.info(f"[FileWriter] Appending to {path}")
        with open(path, "a", encoding=encoding) as f:
            f.write(content)
        return path


file_writer_tool = FileWriterTool()
