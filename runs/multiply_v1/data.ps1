# Build the multiplication data, then check it. CPU only, no training.
.venv\Scripts\python.exe scripts\make_multiply_questions.py --out output\multiply_v1
.venv\Scripts\python.exe runs\reasoning_checks\check_multiply.py output\multiply_v1
