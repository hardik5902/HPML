# HW4: Efficient LLM Inference

COMS 6998 High Performance Machine Learning, Columbia University, Fall 2026
Instructor: Dr. Kaoutar El Maghraoui
Deadline: December 6, 2026, 11:59 p.m. Eastern Time.

**Open `assignment.ipynb`. It contains the complete assignment and all requirements.**
There is no separate PDF or report. Download the starter zip from CourseWorks and
unzip it before opening the notebook. Keep the `tests/` folder beside it.

## Setup

Use Python 3.11 and run from this folder:

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab assignment.ipynb
```

Select the kernel for the environment where you installed the requirements.
Everything runs on CPU. No GPU, model download, dataset download, or cloud
credits are needed after dependency installation. Part C uses an
untrained model with about 380 MiB of weights for timing and profiling. Those
cells can take longer than the other experiments, depending on your CPU.

## What to complete

Edit only `assignment.ipynb`:

- Setup: replace `NAME` and `UNI`. Leave `ENABLE_PART_D = False` unless attempting the bonus.
- `YOUR CODE`: replace every `...` in A1-A6, B1-B2, C1-C6 (required). D1-D2 are optional bonus. Keep names/signatures.
- `YOUR ANSWER`: fill A7, B3, C7 (required); D3 is optional bonus. Use your own measured numbers and reasoning.
- `GIVEN` and `grader.check` cells are complete. Run them; do not edit them.

Leave `tests/`, `requirements.txt`, and `run_public_tests.py` unchanged. Tests
are checks, not additional exercises. Work in order; experiments depend on the
functions before them. Public checks are a subset of the Gradescope tests.

## How to run the public tests

Run each `grader.check(...)` cell after completing its task. Save the notebook,
then run the required public tests with:

```bash
python run_public_tests.py
```

By default the runner checks only required A-C tests. Use `python run_public_tests.py --bonus` to also check D.

A-C total 100 required points. Optional Part D adds up to 10 bonus points for
computing KV block reservations, scheduling requests under a shared memory
budget, and comparing two block sizes. It runs on CPU. Leave its stubs and
answer placeholder as given if skipping it.

An untouched scaffold is expected to fail. Errors in unfinished experiment cells
are expected until their prerequisite functions are implemented.

## How to submit

Restart the kernel, run all cells, check the three required answers (and D3 if attempted), and save. Upload only
**`assignment.ipynb`**, with outputs, directly to Gradescope. Keep its filename.
Gradescope runs automatic tests and the TAs grade the required answers and any bonus D3 there.
No GitHub Classroom, separate PDF, zip submission, or additional report is required.

Work individually and follow the course AI-use policy. Be prepared to explain
all submitted code and disclose assistance as required by the syllabus.
