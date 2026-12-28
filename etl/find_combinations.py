#!/usr/bin/env python3
"""Scan the combination files in data/ and list the combinations that meet
some criteria, as tab-separated text.

Criteria (a combination must meet all that are given):

  --min-books N          the combination's sequences appear in at least N
                         different books between them
  --min-top-fraction F   its most popular sequence alone appears in at least
                         this fraction (0 to 1) of those books

"Most popular" means the sequence found in the most books (ties go to the one
seen more often).  A high fraction marks a combination with one answer that
most people would think of, such as WDYK and "what do you know".

Columns: letters, books, top_fraction, top_books, top_count, phrases, count,
top_phrase.  Rows are sorted by top_fraction, then books, both descending.

--min-books is checked against data/_index.tsv, so files that fail it are
never opened; the rest are read in parallel.

Usage:
  python3 find_combinations.py --min-books 50 --min-top-fraction 0.5
  python3 find_combinations.py -d ../data --min-books 200 --limit 100 > picks.tsv
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COLUMNS = ("letters", "books", "top_fraction", "top_books", "top_count", "phrases", "count", "top_phrase")

_G = {}


def candidates(data_dir, min_books):
    """Yields the letters of every combination that has a file and, where the
    index can tell, enough books."""
    index = os.path.join(data_dir, "_index.tsv")
    if os.path.exists(index):
        with open(index, encoding="utf-8") as f:
            next(f, None)  # header
            for line in f:
                letters, _count, _n_phrases, n_books = line.rstrip("\n").split("\t")
                if int(n_books) >= min_books:
                    yield letters
    else:
        for name in sorted(os.listdir(data_dir)):
            if re.fullmatch(r"[A-Z]{4}\.json", name):
                yield name[:4]


def init_worker(data_dir, min_books, min_top_fraction):
    _G.update(data_dir=data_dir, min_books=min_books, min_top_fraction=min_top_fraction)


def examine(letters):
    """Returns a row for the combination if it meets the criteria, else None.
    A missing or damaged file is reported as (letters, error text)."""
    try:
        with open(os.path.join(_G["data_dir"], letters + ".json"), encoding="utf-8") as f:
            doc = json.load(f)
        books = doc["n_books"]
        if books < _G["min_books"] or not doc["phrases"]:
            return None
        top = max(doc["phrases"], key=lambda p: (p["n_books"], p["count"]))
        fraction = top["n_books"] / books
        if fraction < _G["min_top_fraction"]:
            return None
        return (letters, books, fraction, top["n_books"], top["count"], doc["n_phrases"], doc["count"], top["phrase"])
    except (OSError, ValueError, KeyError, ZeroDivisionError) as e:
        return (letters, "%s: %s" % (type(e).__name__, e))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 epilog="See the top of this file for the criteria and columns.")
    ap.add_argument("-d", "--data-dir", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--min-books", type=int, default=1,
                    help="at least this many different books across all of the combination's sequences")
    ap.add_argument("--min-top-fraction", type=float, default=0.0,
                    help="the most popular sequence appears in at least this fraction of those books (0 to 1)")
    ap.add_argument("--limit", type=int, default=0, help="print only the first N rows (0 = all)")
    ap.add_argument("--no-header", action="store_true", help="leave out the column names")
    ap.add_argument("-j", "--workers", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()
    if not 0.0 <= args.min_top_fraction <= 1.0:
        ap.error("--min-top-fraction is a fraction between 0 and 1")
    if not os.path.isdir(args.data_dir):
        sys.exit("No such directory: " + args.data_dir)

    todo = list(candidates(args.data_dir, args.min_books))
    rows, problems = [], []
    with mp.Pool(args.workers, init_worker, (args.data_dir, args.min_books, args.min_top_fraction)) as pool:
        for i, result in enumerate(pool.imap_unordered(examine, todo, chunksize=200), 1):
            if result is not None:
                (rows if len(result) > 2 else problems).append(result)
            if i % 20000 == 0:
                print("%d of %d files read, %d match" % (i, len(todo), len(rows)), file=sys.stderr, flush=True)

    rows.sort(key=lambda r: (-r[2], -r[1], r[0]))
    out = sys.stdout
    try:
        if not args.no_header:
            out.write("\t".join(COLUMNS) + "\n")
        for row in rows[:args.limit or None]:
            out.write("%s\t%d\t%.3f\t%d\t%d\t%d\t%d\t%s\n" % row)
        out.flush()
    except BrokenPipeError:  # e.g. piped into head
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())

    for letters, problem in problems[:10]:
        print("could not read %s: %s" % (letters, problem), file=sys.stderr)
    print("%d combinations match; %d files read%s"
          % (len(rows), len(todo), ", %d unreadable" % len(problems) if problems else ""), file=sys.stderr)


if __name__ == "__main__":
    main()
