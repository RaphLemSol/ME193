"""Test the photographer's hardware from your laptop with one command.

From the ME193 folder:
    python "Can you do it/test_hardware.py"          # quick check (nothing moves), then a >>> prompt
    python "Can you do it/test_hardware.py" all      # every test in a row
    python "Can you do it/test_hardware.py" motor    # one test: led, motor, imu, light_button,
                                                     #           camera, turn, llm, quick, all

It finds the board (USB first, then Wi-Fi), starts the photographer app if it isn't
running, and opens the tests inside it. At the >>> prompt you can run more tests;
call done() before exit() so the main app resumes.
"""
import os
import sys
from pathlib import Path

# App Lab's adb isn't on PATH by default; deploy.py needs it for USB.
ADB_DIR = Path.home() / "AppData/Local/Arduino15/packages/arduino/tools/adb/32.0.0"
if ADB_DIR.exists():
    os.environ["PATH"] += os.pathsep + str(ADB_DIR)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import deploy  # noqa: E402

APP = "photographer"
test = sys.argv[1] if len(sys.argv) > 1 else "quick"

board = deploy.find_board()
r = deploy.remote(board, "docker ps --format '{{.Names}}'", check=False, quiet=True, timeout=15)
if r is None or f"{APP}-main-1" not in r.stdout.decode():
    print(f"Starting the {APP} app (keep the turret still for 2 s)...")
    deploy.remote(board, f"arduino-app-cli app start {deploy.REMOTE_DIR}/{APP}", tty=True, check=False)

deploy.remote(board, f"docker exec -it {APP}-main-1 /app/.cache/.venv/bin/python -i "
                     f"/app/tests/test_parts.py {test}", tty=True, check=False)
