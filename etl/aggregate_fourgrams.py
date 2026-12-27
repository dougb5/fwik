#!/usr/bin/env python3
"""Aggregate four-word sequences from Gutenberg sentences, keyed by their initials.

Every run of four consecutive words inside a sentence ("it was the best") is
filed under its initials (IWTB).  For each initials combination we write one
file, data/IWTB.json, holding:

  letters, count, n_phrases, n_books
  books:   every book the combination was seen in, popular books first, with
           the number of times the combination occurs in that book
  phrases: every four-word sequence, most frequent first, each with its total
           count and the books it appears in (popular first), a per-book count
           and one example sentence per book

plus data/_index.tsv (letters, count, n_phrases, n_books) so that a wrapper
script can pick a puzzle without listing the directory.

Crosswalk: a sentence's "title" is "<Title>.<gutenberg id>.html"; that id keys
gutenberg-metadata.json and matches /ebooks/<id> in top1000.json.

The job runs in two phases so memory stays bounded on the full corpus:

  map     Workers scan book-aligned slices of the input in parallel and append
          one record per (phrase, book) to shard files chosen by a hash of the
          initials: phrase, book id, count, byte offset of an example sentence.
  reduce  Each shard is aggregated in memory on its own, example sentences are
          read back from the input by offset, and the per-combination files
          are written.

Example sentences are fetched by byte offset, so the input must be a plain
(uncompressed) file.

Usage:
  python3 aggregate_fourgrams.py                       # the 500k sample
  python3 aggregate_fourgrams.py -i all_sentences.out --max-books-per-phrase 25
  python3 aggregate_fourgrams.py --reduce-only --max-books-per-phrase 10
"""

import argparse
import glob
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
import unicodedata
import zlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Tokenizing.  fe/index.html has a JavaScript copy of these rules (used to
# normalize guesses and to highlight a phrase in its example); keep in sync.
# ---------------------------------------------------------------------------

# Apostrophe look-alikes become "'", and other common non-ASCII punctuation
# becomes a space so that most sentences can take the fast ASCII path.
PUNCT_MAP = str.maketrans({
    "\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u2032": "'", "`": "'",
    "\u201c": " ", "\u201d": " ", "\u201e": " ", "\u2014": " ", "\u2013": " ",
    "\u2015": " ", "\u2026": " ", "\u00ab": " ", "\u00bb": " ", "\u00a0": " ",
    "\u2003": " ", "\u2009": " ", "\u00b7": " ", "\u2022": " ",
})
# A word is letters with optional internal apostrophes (don't, o'clock).
# Hyphens separate words.  A run of digits is a token too, so that no phrase
# can span a number: its "initial" is a digit, which the window check rejects.
ASCII_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)*|[0-9]+")
UNI_TOKEN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*|\d+")
FOLDED_OK = re.compile(r"[a-z]+(?:'[a-z]+)*")


def fold(tok):
    """Strip accents from a non-ASCII word; '0' (a breaker) if not Latin."""
    if tok.isascii():
        return tok
    t = unicodedata.normalize("NFKD", tok)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = t.replace("\u00e6", "ae").replace("\u0153", "oe")
    return t if FOLDED_OK.fullmatch(t) else "0"


def tokenize(text):
    s = text.translate(PUNCT_MAP).lower()
    if s.isascii():
        return ASCII_TOKEN.findall(s)
    s = unicodedata.normalize("NFC", s)
    return [fold(t) for t in UNI_TOKEN.findall(s)]


# ---------------------------------------------------------------------------
# Books
# ---------------------------------------------------------------------------

ID_FROM_TITLE = re.compile(r"\.(\d+)\.html$")
ID_FROM_TITLE_ALT = re.compile(r"^(\d+)[_.]")  # e.g. "12233_chap21.html"

# Project Gutenberg boilerplate.  Everything up to a START marker near the top
# of a book and everything after an END marker is dropped, as is any stray
# sentence that names Project Gutenberg.
START_MARK = re.compile(r"\*\*\*\s*START OF", re.I)
END_MARK = re.compile(r"\*\*\*\s*END OF|End of (?:the )?Project Gutenberg", re.I)
HEADER_WINDOW = 60  # sentences at the top of a book searched for a START marker

GOOD_EXAMPLE_CHARS = 400  # prefer an example sentence no longer than this


def gutenberg_id(title):
    m = ID_FROM_TITLE.search(title) or ID_FROM_TITLE_ALT.search(title)
    return int(m.group(1)) if m else None


def flip_name(name):
    """'Catherwood, Mary Hartwell' -> 'Mary Hartwell Catherwood'."""
    name = re.sub(r"\s*\([^)]*\)", "", name).strip()
    parts = [p.strip() for p in name.split(",")]
    if len(parts) == 2 and parts[0] and parts[1]:
        return parts[1] + " " + parts[0]
    return name


def load_books(metadata_path, top_path, lang):
    """Returns (meta, excluded): meta maps id -> [title, author, rank, downloads]
    (rank is 1-based position in the top list, or 0); excluded is the set of
    ids whose metadata says they are not in the wanted language."""
    with open(metadata_path, encoding="utf-8") as f:
        raw = json.load(f)
    ranks = {}
    if top_path and os.path.exists(top_path):
        with open(top_path, encoding="utf-8") as f:
            top = json.load(f)
        entries = []
        for e in top:
            m = re.search(r"/ebooks/(\d+)", e.get("href", ""))
            if not m:
                continue
            d = re.search(r"\((\d+)\)\s*$", e.get("text", ""))
            entries.append((int(m.group(1)), int(d.group(1)) if d else 0))
        # The list is already in download order; sort anyway to be sure.
        entries.sort(key=lambda x: -x[1])
        for i, (gid, downloads) in enumerate(entries):
            ranks.setdefault(gid, (i + 1, downloads))
    meta, excluded = {}, set()
    for key, m in raw.items():
        try:
            gid = int(key)
        except ValueError:
            continue
        langs = m.get("language") or []
        if lang and langs and lang not in langs:
            excluded.add(gid)
            continue
        title = " ".join((m.get("title") or [""])[0].split())
        author = ", ".join(flip_name(a) for a in (m.get("author") or []) if a)
        rank, downloads = ranks.get(gid, (0, 0))
        meta[gid] = [title, author, rank, downloads]
    return meta, excluded


# ---------------------------------------------------------------------------
# Map phase
# ---------------------------------------------------------------------------

_G = {}  # per-process state set by the pool initializers


def shard_path(tmp_dir, shard, part):
    return os.path.join(tmp_dir, "shard-%05d.%s" % (shard, part))


class ShardWriter:
    """Buffers records per shard and appends them to this process's part files."""

    def __init__(self, tmp_dir, nshards, flush_records=1_500_000):
        self.tmp_dir = tmp_dir
        self.nshards = nshards
        self.part = "p%d" % os.getpid()
        self.buffers = defaultdict(list)
        self.buffered = 0
        self.flush_records = flush_records
        self.shard_of = {}

    def add_book(self, gid, counts):
        buffers, shard_of, nshards = self.buffers, self.shard_of, self.nshards
        for phrase, (count, off, length) in counts.items():
            a, b, c, d = phrase.split(" ")
            combo = a[0] + b[0] + c[0] + d[0]
            shard = shard_of.get(combo)
            if shard is None:
                shard = shard_of[combo] = zlib.crc32(combo.encode()) % nshards
            buffers[shard].append("%s\t%d\t%d\t%d\t%d\n" % (phrase, gid, count, off, length))
        self.buffered += len(counts)
        if self.buffered >= self.flush_records:
            self.flush()

    def flush(self):
        for shard, lines in self.buffers.items():
            with open(shard_path(self.tmp_dir, shard, self.part), "a", encoding="utf-8") as f:
                f.write("".join(lines))
        self.buffers.clear()
        self.buffered = 0


def count_sentence(counts, text, off):
    """Adds every four-word window of one sentence to a book's counts."""
    toks = tokenize(text)
    n = len(toks)
    if n < 4:
        return 0
    initials = "".join([t[0] for t in toks])
    length = len(text)
    added = 0
    for i in range(n - 3):
        if not initials[i:i + 4].isalpha():
            continue  # the window includes a number or a non-Latin word
        phrase = " ".join(toks[i:i + 4])
        e = counts.get(phrase)
        if e is None:
            counts[phrase] = [1, off, length]
        else:
            e[0] += 1
            if e[2] > GOOD_EXAMPLE_CHARS and length < e[2]:
                e[1], e[2] = off, length  # a more readable example
        added += 1
    return added


def init_map(tmp_dir, nshards, excluded):
    _G["writer"] = ShardWriter(tmp_dir, nshards)
    _G["excluded"] = excluded


def map_chunk(task):
    """Processes the books that start in [start, end); slices are book-aligned."""
    path, start, end = task
    writer, excluded = _G["writer"], _G["excluded"]
    stats = defaultdict(int)

    cur_key = None
    gid = None
    skip = True
    ended = False
    header = None  # buffered (off, text) while looking for a START marker
    counts = {}

    def finish_book():
        if skip:
            return
        if header:
            for off, text in header:
                stats["ngrams"] += count_sentence(counts, text, off)
        if counts:
            writer.add_book(gid, counts)
            stats["records"] += len(counts)
            stats["books"] += 1

    with open(path, "rb") as f:
        f.seek(start)
        pos = start
        while pos < end:
            line = f.readline()
            if not line:
                break
            off = pos
            pos += len(line)
            try:
                d = json.loads(line)
                key = (d["doc_id"], d["title"])
                text = d["text"]
            except (ValueError, KeyError, TypeError):
                stats["bad_lines"] += 1
                continue
            stats["sentences"] += 1
            if key != cur_key:
                finish_book()
                cur_key = key
                counts = {}
                header = []
                ended = False
                gid = gutenberg_id(key[1])
                if gid is None:
                    skip = True
                    stats["books_without_id"] += 1
                elif gid in excluded:
                    skip = True
                    stats["books_other_language"] += 1
                else:
                    skip = False
            if skip or ended:
                stats["sentences_skipped"] += 1
                continue
            if "utenberg" in text or "UTENBERG" in text:
                stats["sentences_skipped"] += 1
                if END_MARK.search(text):
                    ended = True
                elif header is not None and START_MARK.search(text):
                    stats["sentences_skipped"] += len(header)
                    header = None  # drop the front matter before the marker
                continue
            if header is not None:
                header.append((off, text))
                if len(header) >= HEADER_WINDOW:
                    for o, t in header:
                        stats["ngrams"] += count_sentence(counts, t, o)
                    header = None
                continue
            stats["ngrams"] += count_sentence(counts, text, off)
    finish_book()
    writer.flush()
    return dict(stats)


def book_aligned_slices(path, target_bytes):
    """Cuts the file into slices of about target_bytes that start where a new
    book starts, so each worker sees whole books."""
    size = os.path.getsize(path)
    bounds = [0]
    with open(path, "rb") as f:
        target = target_bytes
        while target < size:
            f.seek(target)
            f.readline()  # finish the line we landed in
            pos = f.tell()
            first = None
            while True:
                line = f.readline()
                if not line:
                    pos = size
                    break
                try:
                    d = json.loads(line)
                    key = (d["doc_id"], d["title"])
                except (ValueError, KeyError, TypeError):
                    key = first
                if first is None:
                    first = key
                elif key != first:
                    break  # this line opens a new book
                pos += len(line)
            if pos >= size:
                break
            if pos > bounds[-1]:
                bounds.append(pos)
            target = max(target, pos) + target_bytes
    bounds.append(size)
    return [(path, bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


# ---------------------------------------------------------------------------
# Reduce phase
# ---------------------------------------------------------------------------

def init_reduce(cfg, meta):
    _G["cfg"] = cfg
    _G["meta"] = meta
    _G["src"] = open(cfg["input"], "rb")


def reduce_shard(shard):
    cfg, meta, src = _G["cfg"], _G["meta"], _G["src"]
    min_count = cfg["min_phrase_count"]
    min_books = cfg["min_phrase_books"]
    max_books = cfg["max_books_per_phrase"]
    max_phrases = cfg["max_phrases"]

    # combo -> phrase -> {book id: [count, offset, sentence length]}
    combos = defaultdict(dict)
    for fn in glob.glob(shard_path(cfg["tmp_dir"], shard, "*")):
        with open(fn, encoding="utf-8") as f:
            for line in f:
                phrase, gid, count, off, length = line.rstrip("\n").split("\t")
                a, b, c, d = phrase.split(" ")
                by_phrase = combos[(a[0] + b[0] + c[0] + d[0]).upper()]
                by_book = by_phrase.get(phrase)
                if by_book is None:
                    by_book = by_phrase[phrase] = {}
                gid, count, off, length = int(gid), int(count), int(off), int(length)
                e = by_book.get(gid)
                if e is None:
                    by_book[gid] = [count, off, length]
                else:  # a book split across slices or files
                    e[0] += count
                    if e[2] > GOOD_EXAMPLE_CHARS and length < e[2]:
                        e[1], e[2] = off, length

    def popularity(gid):
        m = meta.get(gid)
        return m[2] if m and m[2] else 1 << 30

    index_rows = []
    for combo, by_phrase in combos.items():
        phrases = []
        for phrase, by_book in by_phrase.items():
            count = sum(e[0] for e in by_book.values())
            if count < min_count or len(by_book) < min_books:
                continue
            phrases.append((phrase, count, by_book))
        if not phrases:
            continue
        phrases.sort(key=lambda p: (-p[1], -len(p[2]), p[0]))
        if max_phrases:
            phrases = phrases[:max_phrases]

        total = 0
        combo_books = defaultdict(int)
        wanted = {}  # offset -> example text
        out_phrases = []
        for phrase, count, by_book in phrases:
            total += count
            for gid, e in by_book.items():
                combo_books[gid] += e[0]
            ordered = sorted(by_book.items(), key=lambda kv: (popularity(kv[0]), -kv[1][0], kv[0]))
            if max_books:
                ordered = ordered[:max_books]
            for gid, e in ordered:
                wanted[e[1]] = None
            out_phrases.append((phrase, count, len(by_book), ordered))

        for off in sorted(wanted):
            src.seek(off)
            try:
                wanted[off] = " ".join(json.loads(src.readline())["text"].split())
            except (ValueError, KeyError):
                wanted[off] = ""

        books = []
        for gid, n in sorted(combo_books.items(), key=lambda kv: (popularity(kv[0]), -kv[1], kv[0])):
            m = meta.get(gid) or ["Project Gutenberg ebook #%d" % gid, "", 0, 0]
            b = {"id": gid, "title": m[0], "author": m[1], "count": n}
            if m[2]:
                b["rank"] = m[2]
                b["downloads"] = m[3]
            books.append(b)

        doc = {
            "letters": combo,
            "count": total,
            "n_phrases": len(out_phrases),
            "n_books": len(books),
            "books": books,
            "phrases": [
                {
                    "phrase": phrase,
                    "count": count,
                    "n_books": n_books,
                    "books": [{"id": gid, "count": e[0], "example": wanted[e[1]]} for gid, e in ordered],
                }
                for phrase, count, n_books, ordered in out_phrases
            ],
        }
        with open(os.path.join(cfg["out_dir"], combo + ".json"), "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        index_rows.append((combo, total, len(out_phrases), len(books)))
    return index_rows


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-i", "--input", default=os.path.join(HERE, "gutenberg_sentences.out"),
                    help="JSON-lines sentences file (uncompressed)")
    ap.add_argument("-o", "--out-dir", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--metadata", default=os.path.join(HERE, "gutenberg-metadata.json"))
    ap.add_argument("--top", default=os.path.join(HERE, "top1000.json"))
    ap.add_argument("--lang", default="en", help="keep books in this language ('' keeps all)")
    ap.add_argument("--tmp-dir", default=os.path.join(HERE, "tmp_shards"))
    ap.add_argument("-j", "--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--shards", type=int, default=0,
                    help="number of shards (default: one per 8 MB of input, at least 16)")
    ap.add_argument("--min-phrase-count", type=int, default=1,
                    help="drop sequences seen fewer times than this")
    ap.add_argument("--min-phrase-books", type=int, default=1,
                    help="drop sequences seen in fewer books than this")
    ap.add_argument("--max-books-per-phrase", type=int, default=0,
                    help="list (with examples) only the N most popular books per sequence; "
                         "count and n_books still cover all of them (0 = all)")
    ap.add_argument("--max-phrases", type=int, default=0,
                    help="keep only the N most frequent sequences per combination (0 = all)")
    ap.add_argument("--clean", action="store_true", help="delete existing combination files first")
    ap.add_argument("--keep-tmp", action="store_true", help="keep the shard files for --reduce-only")
    ap.add_argument("--reduce-only", action="store_true",
                    help="reuse shard files kept by an earlier run (same input file)")
    args = ap.parse_args()

    args.input = os.path.abspath(args.input)
    args.out_dir = os.path.abspath(args.out_dir)
    args.tmp_dir = os.path.abspath(args.tmp_dir)
    if args.input.endswith(".gz"):
        sys.exit("The input must be uncompressed: examples are read back by byte offset.")
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    log("loading book metadata")
    meta, excluded = load_books(args.metadata, args.top, args.lang)
    log("%d books in metadata, %d excluded by language, %d ranked popular"
        % (len(meta) + len(excluded), len(excluded), sum(1 for m in meta.values() if m[2])))

    state_path = os.path.join(args.tmp_dir, "state.json")
    if args.reduce_only:
        if not os.path.exists(state_path):
            sys.exit("No shard files in %s; run without --reduce-only first." % args.tmp_dir)
        with open(state_path) as f:
            state = json.load(f)
        if state["input"] != args.input or state["size"] != os.path.getsize(args.input):
            sys.exit("The shard files were built from a different input (%s)." % state["input"])
        nshards = state["shards"]
    else:
        size = os.path.getsize(args.input)
        nshards = args.shards or max(16, size // (8 << 20))
        if os.path.exists(args.tmp_dir):
            shutil.rmtree(args.tmp_dir)
        os.makedirs(args.tmp_dir)
        slices = book_aligned_slices(args.input, max(4 << 20, min(64 << 20, size // (args.workers * 4) or 1)))
        log("map: %d slices, %d shards, %d workers" % (len(slices), nshards, args.workers))
        totals = defaultdict(int)
        with mp.Pool(args.workers, init_map, (args.tmp_dir, nshards, excluded)) as pool:
            for i, stats in enumerate(pool.imap_unordered(map_chunk, slices), 1):
                for k, v in stats.items():
                    totals[k] += v
                if i % 10 == 0 or i == len(slices):
                    log("map: %d/%d slices, %d sentences, %d four-word windows"
                        % (i, len(slices), totals["sentences"], totals["ngrams"]))
        for k in sorted(totals):
            log("  %-22s %d" % (k, totals[k]))
        with open(state_path, "w") as f:
            json.dump({"input": args.input, "size": size, "shards": nshards}, f)

    if args.clean:
        removed = 0
        for fn in glob.glob(os.path.join(args.out_dir, "[A-Z][A-Z][A-Z][A-Z].json")):
            os.remove(fn)
            removed += 1
        log("removed %d existing files from %s" % (removed, args.out_dir))

    cfg = {
        "input": args.input, "tmp_dir": args.tmp_dir, "out_dir": args.out_dir,
        "min_phrase_count": args.min_phrase_count, "min_phrase_books": args.min_phrase_books,
        "max_books_per_phrase": args.max_books_per_phrase, "max_phrases": args.max_phrases,
    }
    log("reduce: %d shards" % nshards)
    index = []
    with mp.Pool(args.workers, init_reduce, (cfg, meta)) as pool:
        for i, rows in enumerate(pool.imap_unordered(reduce_shard, range(nshards)), 1):
            index.extend(rows)
            if i % 10 == 0 or i == nshards:
                log("reduce: %d/%d shards, %d combinations written" % (i, nshards, len(index)))

    index.sort(key=lambda r: (-r[1], r[0]))
    with open(os.path.join(args.out_dir, "_index.tsv"), "w", encoding="utf-8") as f:
        f.write("letters\tcount\tn_phrases\tn_books\n")
        for row in index:
            f.write("%s\t%d\t%d\t%d\n" % row)

    if not (args.keep_tmp or args.reduce_only):
        shutil.rmtree(args.tmp_dir)
    log("done: %d combinations (of 456976 possible), %d sequences, %d occurrences in %.0fs -> %s"
        % (len(index), sum(r[2] for r in index), sum(r[1] for r in index), time.time() - t0, args.out_dir))


if __name__ == "__main__":
    main()
