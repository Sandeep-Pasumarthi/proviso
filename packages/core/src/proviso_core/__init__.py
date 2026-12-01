"""Proviso's shared core: settings, database, vector store and logging.

Importing it limits OpenBLAS, the maths library under numpy, to one thread
before numpy loads (spaCy loads it, for the log redactor). spaCy's small model
gains nothing from more threads, and OpenBLAS's own thread pool hung when the
model ran on a worker thread. The Dockerfiles set the same variable.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
