# Drop the stories with broken characters, add the hidden-word test, then check again. CPU only.
.venv\Scripts\python.exe scripts\clean_v8_questions.py
.venv\Scripts\python.exe runs\reasoning_checks\check_v8.py output\reasoning_v8b
