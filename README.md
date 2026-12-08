# Week 2: Mathematics & Statistics for Machine Learning — Study-Time Statistics

## Purpose and Limitations
This project explores descriptive statistics, variance conventions, correlation, and gradient descent optimization using NumPy and Matplotlib on an 8-observation daily study-time and quiz-mark teaching sample.

- **Non-causal observational teaching sample:** All numerical inputs in the independent experiment are synthetic teaching values created for numerical reasoning; correlation and regression steps do not establish that study hours cause higher quiz marks or generalize to an entire student population.
- **Learning rate sensitivity:** Step size strongly governs convergence on quadratic loss; too small a rate slows progress, whereas too large a rate (`0.3` over 20 steps from `w = 0.0`) causes oscillation and divergence.

## Data Provenance
- **Walkthrough scripts (`lesson.py`, `statistics_workshop.py`, `learn_one_weight.py`):** Uses the inline synthetic arrays specified in the Week 2 walkthrough material.
- **Independent experiment (`study_time_stats.py`):** Self-created synthetic 8-point paired dataset (`study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]` and paired `quiz_marks = [42.0, 48.0, 55.0, 62.0, 68.0, 74.0, 81.0, 88.0]`), plus a controlled outlier test (`5.0 -> 25.0`) and a constant-vector test (`[5.0] * 8`).

## Environment Setup and Execution Order
1. Create and activate the virtual environment, then install dependencies:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install -r requirements.txt