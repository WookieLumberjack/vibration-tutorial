"""The vibration course's content and reference models, for the egui app (`native/app`): no Qt (#950 A12).

`core/` the models in NumPy/SciPy, `course/` each page's trials, problems and notes and their export, `view_models/`
what a page shows, worked out without drawing it.
"""

# BLAS on one thread: the app's matrices are small, and a pool of threads spinning up for each
# solve costs far more than it saves (the cracked shaft's frames: 91 ms on six threads, 14 ms on one).
# Read when NumPy loads, so set before anything imports it; a value set already is kept.
ONE_THREAD = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
