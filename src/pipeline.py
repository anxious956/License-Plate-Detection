"""Kept so `python src/pipeline.py ...` still works from a clone. The code is in src/plate_reader/;
after `pip install` the same command is `plate-reader ...`."""
from plate_reader.pipeline import *  # noqa: F401,F403
from plate_reader.pipeline import main

if __name__ == "__main__":
    main()
