#!/usr/bin/env python3
"""Inject one puzzle into fe/index.html, the way cadgy.php does for Cadgy.

A puzzle is one data/XXXX.json file written by etl/aggregate_fourgrams.py.  It
replaces the "let GAME_DATA = ..." line of the page, base64-encoded.

  python3 fe/wrapper.py > page.html        # today's puzzle, to stdout
  python3 fe/wrapper.py --letters IWTB     # a particular one
  python3 fe/wrapper.py --random           # a different one on every run
  python3 fe/wrapper.py --serve 8765       # local server; ?letters=IWTB, ?random=1

The day's puzzle is a random pick, seeded by the date so that everyone gets the
same letters that day, from the combinations in data/_index.tsv that have at
least --min-phrases different sequences and --min-books books.  The index
lists only combinations small enough to inject: the aggregator writes no file
for one with more than its --max-expansions sequences (see data/_skipped.tsv).
"""

import argparse
import base64
import datetime
import json
import os
import random
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
GAME_DATA_LINE = re.compile(r"^.*let GAME_DATA =.*$", re.M)


def eligible_letters(data_dir, min_phrases, min_books):
    out = []
    with open(os.path.join(data_dir, "_index.tsv"), encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            letters, _count, n_phrases, n_books = line.rstrip("\n").split("\t")[:4]  # more columns follow
            if int(n_phrases) >= min_phrases and int(n_books) >= min_books:
                out.append(letters)
    out.sort()  # so that a seed always means the same pick
    return out


def pick_letters(args, letters=None, fresh=False):
    if letters:
        letters = letters.upper()
        if not re.fullmatch(r"[A-Z]{4}", letters):
            raise ValueError("letters must be four letters A-Z")
        if not os.path.exists(os.path.join(args.data_dir, letters + ".json")):
            raise ValueError("no data for %s: the books have no such sequences, or too many to fit in a page" % letters)
        return letters
    pool = eligible_letters(args.data_dir, args.min_phrases, args.min_books)
    if not pool:
        raise ValueError("no combination has %d sequences in %d books" % (args.min_phrases, args.min_books))
    rng = random.Random() if fresh else random.Random("fwik-" + (args.date or datetime.date.today().isoformat()))
    return rng.choice(pool)


def render(args, letters, extra=None):
    with open(os.path.join(args.data_dir, letters + ".json"), encoding="utf-8") as f:
        game = json.load(f)
    game.update(extra or {})
    encoded = base64.b64encode(json.dumps(game, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).decode("ascii")
    with open(args.html, encoding="utf-8") as f:
        html = f.read()
    line = "      let GAME_DATA = '" + encoded + "';"
    out, n = GAME_DATA_LINE.subn(lambda m: line, html, count=1)
    if n != 1:
        raise ValueError("no 'let GAME_DATA =' line in " + args.html)
    return out


def serve(args):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path not in ("/", "/index.html"):
                self.send_error(404)
                return
            query = parse_qs(url.query)
            try:
                letters = pick_letters(args, (query.get("letters") or [None])[0], fresh="random" in query)
                body = render(args, letters, {"can_shuffle": True}).encode("utf-8")
            except (ValueError, OSError) as e:
                self.send_error(404, str(e))
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *a):
            sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % a))

    server = ThreadingHTTPServer(("127.0.0.1", args.serve), Handler)
    print("Fwik at http://127.0.0.1:%d/  (?letters=IWTB, ?random=1)" % args.serve, file=sys.stderr)
    server.serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--html", default=os.path.join(HERE, "index.html"))
    ap.add_argument("--letters", help="use this combination instead of picking one")
    ap.add_argument("--random", action="store_true", help="pick at random instead of by date")
    ap.add_argument("--date", help="pick the puzzle for this date (YYYY-MM-DD) instead of today")
    ap.add_argument("--min-phrases", type=int, default=30,
                    help="only pick combinations with at least this many sequences")
    ap.add_argument("--min-books", type=int, default=10,
                    help="only pick combinations seen in at least this many books")
    ap.add_argument("--serve", type=int, metavar="PORT", nargs="?", const=8765,
                    help="serve the page locally instead of printing it")
    args = ap.parse_args()

    if args.serve:
        serve(args)
        return
    try:
        sys.stdout.write(render(args, pick_letters(args, args.letters, fresh=args.random)))
    except (ValueError, OSError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
