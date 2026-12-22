# Optional private cases

This release uses only public instances. To add a private case, put the solver input in `cases/<id>.json` here and its time-ordered targets in `references/<id>.json`. They follow the public schema. Use a new ID, the same task name and a physically independent parameter set. Rebuild with `build.py --heldout <path>` into a fresh private output directory.

The packager puts private cases exclusively under the corresponding task's `tests/heldout/`. Harbor introduces them in the separate verifier. Development trials can only select public cases. Every private case counts toward the task score. Increase the verifier timeout if needed. Share the public distribution only. The private packet includes reference answers and must stay with the evaluator.
