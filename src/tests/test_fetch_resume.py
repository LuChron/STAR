import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from fetch_disc import fetch_entry


class FetchResumeTests(unittest.TestCase):
    def test_resumes_member_byte_range_after_interruption(self):
        content = bytes(range(256)) * 32
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
            zipped.writestr("test.mat", content)
        with zipfile.ZipFile(archive) as zipped:
            entry = zipped.getinfo("test.mat")
            end = zipped.start_dir
        member = archive.getvalue()[:end]
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "test.mat"
            staged = destination.with_suffix(".zip-member.part")
            staged.write_bytes(member[:125])
            def fetch_range(start, end):
                return io.BytesIO(member[start:end + 1])
            with patch("fetch_disc.open_range", side_effect=fetch_range) as request:
                fetch_entry(entry, end, destination)
            request.assert_called_once_with(125, end - 1)
            self.assertEqual(destination.read_bytes(), content)
            self.assertFalse(staged.exists())
