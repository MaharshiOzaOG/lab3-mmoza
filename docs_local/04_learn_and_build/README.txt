04_learn_and_build  (DO THE WORK)
What: study_pack.html - nine upgrade topics, each with a picture, small worked math, links to read, a code skeleton, a hint, a full solution and a check script.
code/ has the same skeletons, solutions and check scripts as separate files, plus apply.py.
When: when you are ready to change your model. Go in the order the page gives (topic 1 first).
Run a check from the repo root (PowerShell):
  $env:PYTHONPATH = "."
  .\.venv\Scripts\python.exe docs_local\04_learn_and_build\code\checks_run_to_verify\check_01_init.py
It prints PASS when your change is right. check_01 currently fails on your repo because _init_weights is still a stub.
