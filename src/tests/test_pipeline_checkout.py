"""Exercise the full runner's clean-checkout orchestration without data downloads."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class PipelineCheckoutTests(unittest.TestCase):
    def test_fresh_checkout_creates_output_dirs_and_fetches_missing_room_archive(self):
        script = Path(__file__).resolve().parents[1] / "run_full.sh"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / "src"
            src.mkdir()
            (src / script.name).write_bytes(script.read_bytes())
            corpus = root / "data" / "disc-zenodo"
            corpus.mkdir(parents=True)
            (corpus / "archive-inventory.csv").write_text(
                "relative_file\nPERSON1/HANDS_1_1.mat\n"
            )
            fake = root / "python-stub"
            fake.write_text("""#!/usr/bin/env bash
set -e
if [[ "$1" == "-c" ]]; then exit 1; fi
if [[ "$1" == "-u" ]]; then shift; fi
printf '%s\n' "$*" >> invoked.log
case "$1" in
  src/fetch_full_disc.py)
    touch data/disc-zenodo/raw/HANDS_1_1.mat ;;
  src/prepare_corpus.py)
    for attempt in {1..100}; do
      if [[ -f data/disc-zenodo/raw/HANDS_1_1.mat ]]; then break; fi
      /bin/sleep .01
    done
    test -f data/disc-zenodo/raw/HANDS_1_1.mat
    touch data/disc-zenodo/features-64-32/HANDS_1_1.npz ;;
  src/fetch_cross_room.py)
    mkdir -p "$2"
    touch "$2/data_jstsp_2024.zip" ;;
  src/cross_room.py)
    test -f data/cross-room/data_jstsp_2024.zip ;;
esac
""")
            fake.chmod(0o755)
            delay = root / "sleep"
            delay.write_text("#!/bin/sh\nexec /bin/sleep .05\n")
            delay.chmod(0o755)
            env = dict(os.environ, STAR_PYTHON=str(fake), STAR_RESULTS_ROOT="scratch",
                       PATH=f"{root}:{os.environ['PATH']}")
            run = subprocess.run(["bash", "src/run_full.sh"], cwd=root, env=env,
                                 text=True, capture_output=True, timeout=5)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            calls = (root / "invoked.log").read_text()
            self.assertIn("--output scratch/full-zenodo", calls)
            self.assertIn("src/fetch_cross_room.py data/cross-room", calls)
            self.assertIn("--cross-room scratch/cross-room-full", calls)
            self.assertIn("experiments-complete", (root / "logs/full-pipeline.status").read_text())


if __name__ == "__main__":
    unittest.main()
