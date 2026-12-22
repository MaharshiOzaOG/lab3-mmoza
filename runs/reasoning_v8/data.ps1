# Build the v8 data, then check it. CPU only.
.venv\Scripts\python.exe scripts\make_v8_questions.py --out output\reasoning_v8
.venv\Scripts\python.exe runs\reasoning_checks\check_v8.py output\reasoning_v8
