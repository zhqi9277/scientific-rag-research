"""Wait for the tracked reader batch, then score it with the frozen implementation."""
import os
import subprocess
import time

from common import OUT, ROOT, file_sha, read, write
from reader_run import jobs_for, path_for, protocol


def main():
    expected = [path_for(j["request"]) for j in jobs_for("formal", protocol())]
    started = time.monotonic()
    while True:
        complete = sum(path.exists() for path in expected)
        write(OUT / "postprocess_status.json", {"core_responses_present": complete,
              "expected_unique_core": len(expected), "status": "waiting" if complete < len(expected) else "scoring"})
        if complete == len(expected):
            break
        if time.monotonic() - started > 7200:
            raise TimeoutError("Tracked batch did not finish within the bounded observation window")
        time.sleep(20)
    assert file_sha(OUT / "analyze_readers.py") == read(OUT / "analysis_freeze.json")["scoring_script_sha256"]
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
    for phase in ("core", "diagnostics"):
        log = OUT / f"analysis_{phase}_console.txt"
        with log.open("w") as handle:
            result = subprocess.run(["conda", "run", "--no-capture-output", "-n", "llm-agent", "python",
                                     str(OUT / "analyze_readers.py"), "--phase", phase],
                                    cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            write(OUT / "postprocess_status.json", {"status": "analysis_failed", "phase": phase, "log": str(log)})
            raise RuntimeError(f"Analysis failed; inspect {log.name}")
    write(OUT / "postprocess_status.json", {"status": "complete", "core_unique_responses": len(expected),
          "core_analysis_complete": True, "diagnostic_analysis_complete": True})
    print("Full core and diagnostic analyses completed with the frozen scoring script.", flush=True)


if __name__ == "__main__":
    main()
