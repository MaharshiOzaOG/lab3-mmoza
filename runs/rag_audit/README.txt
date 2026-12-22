RAG shortcut audit (2026-12-22). Read only: nothing in the old runs, checkpoints or RESULTS.html was changed.

audit_rag.py          the checks (Part A: data and search, no model. Part B: same test questions, passages changed on purpose)
cloud_cpu\            results of the run that the mistakes page quotes (same script, run on a CPU copy of the files)
audit_answering.py    part 2: right passage given alone, questions in other words + 16 hand-written story questions

Re-run on the laptop GPU in your own window (about 2 minutes), results go to runs\rag_audit\gpu\ :
    cd M:\College\Study\lab3-mmoza_backup_completed_optionals
    .venv\Scripts\python.exe -u runs\rag_audit\audit_rag.py --out runs\rag_audit\gpu
    .venv\Scripts\python.exe -u runs\rag_audit\audit_answering.py --out runs\rag_audit\gpu

Verdict: the RAG model copies the asked kind of word from passage 1 and never checks the name.
Right card 2nd or 3rd -> 5-9% right (chance). Page: M:\College\Study\lab3-mmoza\docs_local\07_mistakes\backup_project_mistakes.html
Part 2: with only the right passage it answers 2 of 16 simple story questions; other question words 77%. It learned to copy one sentence pattern, not to answer.
A repeat run never overwrites: results get a date-time name.
