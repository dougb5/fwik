#!/usr/bin/env python3
"""Aggregate four-word sequences from Gutenberg sentences, keyed by their initials.

Every run of four consecutive words inside a sentence ("it was the best") is
filed under its initials (IWTB).  For each initials combination we write one
file, data/IWTB.json, holding:

  letters, count, n_phrases, n_books
  books:   every book the combination was seen in, popular books first, with
           the number of times the combination occurs in that book
  phrases: every four-word sequence, most frequent first, each with its total
           count and number of books, then the books it appears in (popular
           first) with a per-book count and one example sentence each.  By
           default only the most popular book is listed for each sequence;
           --max-books-per-phrase 0 lists them all

plus data/_index.tsv, one line per file, so that a wrapper script can pick a
puzzle without opening any of them:

  letters, count, n_phrases, n_books
  top_fraction, top_books, top_phrase: the most popular sequence (the one
           found in the most books; ties go to the one seen more often), the
           number of books it is in, and that number as a fraction of n_books.
           A high fraction marks a combination with one answer most people
           would think of, such as WDYK and "what do you know".

A file is always complete: it holds every sequence the corpus has for its
initials.  A combination with more than --max-expansions different sequences
(default 100) would be too large to inject into a page, so it gets no file at
all and is listed in data/_skipped.tsv instead (the index's first four columns).

Crosswalk: a sentence's "title" is "<Title>.<gutenberg id>.html"; that id keys
gutenberg-metadata.json and matches /ebooks/<id> in top1000.json.

The input is read once, front to back, so it can be a plain file, a gzip file
or a pipe ("-i -"; gzip is detected by its magic bytes either way).  Nothing
seeks in it.  Memory stays bounded because the work is spread over gzipped
files in --tmp-dir:

  map    The sentences are read in batches of whole books.  Workers append one
         record per (sequence, book) to shard files chosen by a hash of the
         initials (sequence, book id, count, id of an example sentence), and
         save each batch's sentences to a store.
  plan   Shards are aggregated in memory a few at a time; combinations over
         --max-expansions are set aside.  What is left is saved as the finished
         combination documents, except that each example is still only the id
         of its sentence.
  route  The sentence ids still needed are listed against the batch that
         holds them.
  join   Each batch's store is read once and its wanted sentences are handed
         to the shard groups that asked for them.
  write  The planned documents get their sentences and are written out.

Disk space.  The map phase's files (shards and store) come to about six times
the gzipped input, and nothing can shrink them: there is one record for every
(sequence, book) pair in the corpus.  What the later phases need depends
almost entirely on --max-expansions.  So:

  * --estimate reads a sample of the shards and prints, for a range of
    --max-expansions values, how many combinations get a file and how much
    scratch and output space the rest of the run would take.
  * Every phase checks the free space it is about to need and stops at once,
    rather than hours later, if there is not enough (--ignore-space overrides).
  * Everything after the map phase resumes.  If a run stops for any reason,
    rerun with --reduce-only: finished shard groups are not planned or
    written again.  Changing --max-expansions plans again but never rereads
    the input.

Usage:
  python3 aggregate_fourgrams.py                                # the 500k sample
  python3 aggregate_fourgrams.py -i all_sentences.gz
  pigz -dc all_sentences.gz | python3 aggregate_fourgrams.py -i -
  python3 aggregate_fourgrams.py --reduce-only --estimate       # what would it take?
  python3 aggregate_fourgrams.py --reduce-only --max-expansions 500
  python3 aggregate_fourgrams.py --reindex -o ../data           # rewrite _index.tsv only
"""

import argparse
import errno
import glob
import gzip
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import threading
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
# Reading the input
# ---------------------------------------------------------------------------

# A sentence is identified by (batch << SID_BITS) | line index within the batch.
SID_BITS = 24
SID_MASK = (1 << SID_BITS) - 1
BATCH_BYTES = 16 << 20        # a batch is cut at the first new book after this
BATCH_BYTES_EARLY = 4 << 20   # ...but the first batches are small, to spread a small input
BATCH_HARD_LIMIT = 256 << 20  # one enormous book is cut anyway (keeps line indexes in range)


def open_input(path):
    """Opens a plain or gzipped file, or stdin for "-".  Returns a stream of
    byte lines and a function giving the fraction of the file read so far
    (None for stdin, whose length is unknown)."""
    if path == "-":
        raw, size = sys.stdin.buffer, 0
    else:
        raw, size = open(path, "rb"), os.path.getsize(path)
    stream = gzip.GzipFile(fileobj=raw) if raw.peek(2)[:2] == b"\x1f\x8b" else raw

    def fraction():
        try:
            return min(1.0, raw.tell() / size) if size else None
        except (OSError, ValueError):
            return None
    return stream, fraction


def tolerant_lines(stream, problems):
    """Yields the stream's lines.  A gzip stream that is cut short or damaged
    ends the input there, with a note in problems, instead of failing the run."""
    try:
        for line in stream:
            yield line
    except (EOFError, zlib.error, gzip.BadGzipFile) as e:
        problems.append("the gzip input is truncated or damaged (%s); used what came before" % e)


def read_batches(stream, slots, problems, handed_out):
    """Yields (batch number, bytes) where each batch holds whole books.  Takes a
    slot before each one so that reading cannot run far ahead of the workers,
    and keeps handed_out[0] at the number of batches yielded."""
    lines, size, n = [], 0, 0
    prefix = None  # the part of a line before its text: the same for a whole book
    for line in tolerant_lines(stream, problems):
        cut = False
        if prefix is None or not line.startswith(prefix):
            cut = size >= (BATCH_BYTES_EARLY if n < 32 else BATCH_BYTES)
            i = line.find(b'"text":')
            prefix = line[:i] if i > 0 else None
        elif size >= BATCH_HARD_LIMIT:
            cut = True
        if cut:
            slots.acquire()
            handed_out[0] = n + 1
            yield n, b"".join(lines)
            n += 1
            lines, size = [], 0
        lines.append(line)
        size += len(line)
    if lines:
        slots.acquire()
        handed_out[0] = n + 1
        yield n, b"".join(lines)


# ---------------------------------------------------------------------------
# Temporary files
# ---------------------------------------------------------------------------

def read_gz(path):
    return gzip.open(path, "rt", encoding="utf-8", newline="\n")


class Appender:
    """Buffers lines per key and appends them, gzipped, to this process's own
    file for that key (so that processes never write to the same file)."""

    def __init__(self, directory, prefix, sort=False, level=1):
        self.directory = directory
        self.prefix = prefix
        self.sort = sort
        self.level = level
        self.suffix = ".p%d.gz" % os.getpid()
        self.buffers = defaultdict(list)  # key -> lines; callers append directly

    def flush(self):
        for key, lines in self.buffers.items():
            if self.sort:
                lines.sort()  # neighbours share prefixes, so it compresses better
            path = os.path.join(self.directory, "%s-%06d%s" % (self.prefix, key, self.suffix))
            with gzip.open(path, "at", encoding="utf-8", newline="\n", compresslevel=self.level) as f:
                f.write("".join(lines))
        self.buffers.clear()


def files_by_key(directory):
    """Maps the number in each "<prefix>-<number>.<...>" file name to its paths."""
    out = defaultdict(list)
    for fn in sorted(os.listdir(directory)):
        m = re.match(r"[a-z]+-(\d+)\.", fn)
        if m:
            out[int(m.group(1))].append(os.path.join(directory, fn))
    return out


def dir_size(directory):
    try:
        with os.scandir(directory) as entries:
            return sum(e.stat().st_size for e in entries if e.is_file())
    except FileNotFoundError:
        return 0


def empty_dir(directory):
    shutil.rmtree(directory, ignore_errors=True)
    os.makedirs(directory)


def write_atomically(path, text, compress=False):
    """Writes a file so that it either exists complete or not at all: a file
    that is there marks its piece of work as done."""
    part = path + ".part"
    if compress:
        with gzip.open(part, "wt", encoding="utf-8", newline="\n", compresslevel=1) as f:
            f.write(text)
    else:
        with open(part, "w", encoding="utf-8") as f:
            f.write(text)
    os.replace(part, path)


def human(n):
    for unit, size in (("GB", 1e9), ("MB", 1e6)):
        if n >= size:
            return "%.1f %s" % (n / size, unit)
    return "%d KB" % (n / 1e3)


def human_count(n):
    for unit, size in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= size:
            return "%.1f %s" % (n / size, unit)
    return "%d" % n


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

_G = {}  # per-process state


def init_worker(cfg, meta, excluded):
    _G.update(cfg=cfg, meta=meta, excluded=excluded, shard_of={})
    tmp = cfg["tmp_dir"]
    # The shard files are the bulk of the working space, so they get real compression.
    _G["shards"] = Appender(os.path.join(tmp, "shards"), "s", sort=True, level=6)
    _G["want"] = Appender(os.path.join(tmp, "want"), "b")
    _G["examples"] = Appender(os.path.join(tmp, "examples"), "g")


def count_sentence(counts, text, sid):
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
            counts[phrase] = [1, sid, length]
        else:
            e[0] += 1
            if e[2] > GOOD_EXAMPLE_CHARS and length < e[2]:
                e[1], e[2] = sid, length  # a more readable example
        added += 1
    return added


def map_batch(task):
    """Counts the sequences in one batch of whole books."""
    batch, blob = task
    excluded, shard_of, shards = _G["excluded"], _G["shard_of"], _G["shards"]
    nshards = _G["cfg"]["shards"]
    stats = defaultdict(int)
    stored = []  # "line index \t sentence" for every sentence that was counted

    cur_key = None
    gid = None
    skip = True
    ended = False
    header = None  # buffered (idx, text) while looking for a START marker
    counts = {}

    def count(idx, text):
        added = count_sentence(counts, text, (batch << SID_BITS) | idx)
        if added:
            stats["ngrams"] += added
            stored.append("%d\t%s\n" % (idx, " ".join(text.split())))

    def finish_book():
        if skip:
            return
        for idx, text in header or ():
            count(idx, text)
        if not counts:
            return
        buffers = shards.buffers
        for phrase, (n, sid, _length) in counts.items():
            a, b, c, d = phrase.split(" ")
            combo = a[0] + b[0] + c[0] + d[0]
            shard = shard_of.get(combo)
            if shard is None:
                shard = shard_of[combo] = zlib.crc32(combo.encode()) % nshards
            buffers[shard].append("%s\t%d\t%d\t%x\n" % (phrase, gid, n, sid))
        stats["records"] += len(counts)
        stats["books"] += 1

    for idx, line in enumerate(blob.split(b"\n")):
        if not line:
            continue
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
            header.append((idx, text))
            if len(header) >= HEADER_WINDOW:
                for i, t in header:
                    count(i, t)
                header = None
            continue
        count(idx, text)
    finish_book()
    shards.flush()
    path = os.path.join(_G["cfg"]["tmp_dir"], "store", "b-%06d.gz" % batch)
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        f.write("".join(stored))
    return dict(stats)


def aggregate(shard_files):
    """Returns combo -> phrase -> {book id: [count, sentence id]}."""
    combos = defaultdict(dict)
    for fn in shard_files:
        with read_gz(fn) as f:
            for line in f:
                phrase, gid, count, sid = line.rstrip("\n").split("\t")
                a, b, c, d = phrase.split(" ")
                by_phrase = combos[(a[0] + b[0] + c[0] + d[0]).upper()]
                by_book = by_phrase.get(phrase)
                if by_book is None:
                    by_book = by_phrase[phrase] = {}
                gid, count = int(gid), int(count)
                e = by_book.get(gid)
                if e is None:
                    by_book[gid] = [count, int(sid, 16)]
                else:  # a book split across batches: keep its first example
                    e[0] += count
    return combos


def popularity(gid):
    m = _G["meta"].get(gid)
    return m[2] if m and m[2] else 1 << 30


PRUNING = ("max_expansions", "min_phrase_count", "min_phrase_books", "max_books_per_phrase", "max_phrases")
PLAYABLE = 30  # the estimate counts combinations with at least this many sequences


def select(combos, cfg):
    """Applies the pruning options.  Yields, per combination that survives,
    (letters, total count, {book id: count}, sequences) where each sequence is
    (phrase, count, number of books, [(book id, [count, sentence id])])
    with the books in the order they will be listed.  A combination with more
    than --max-expansions sequences yields (letters, total count, number of
    books, None, number of sequences): it is listed as skipped, not written."""
    max_expansions = cfg["max_expansions"]
    min_count, min_books = cfg["min_phrase_count"], cfg["min_phrase_books"]
    max_books, max_phrases = cfg["max_books_per_phrase"], cfg["max_phrases"]
    for combo, by_phrase in combos.items():
        phrases = []
        for phrase, by_book in by_phrase.items():
            count = sum(e[0] for e in by_book.values())
            if count >= min_count and len(by_book) >= min_books:
                phrases.append((phrase, count, by_book))
        if not phrases:
            continue
        if max_expansions and len(phrases) > max_expansions:
            books = set()
            for p in phrases:
                books.update(p[2])
            yield combo, sum(p[1] for p in phrases), len(books), None, len(phrases)
            continue
        phrases.sort(key=lambda p: (-p[1], -len(p[2]), p[0]))
        if max_phrases:
            phrases = phrases[:max_phrases]
        total = 0
        combo_books = defaultdict(int)
        out = []
        for phrase, count, by_book in phrases:
            total += count
            for gid, e in by_book.items():
                combo_books[gid] += e[0]
            ordered = sorted(by_book.items(), key=lambda kv: (popularity(kv[0]), -kv[1][0], kv[0]))
            if max_books:
                ordered = ordered[:max_books]
            out.append((phrase, count, len(by_book), ordered))
        yield combo, total, combo_books, out, len(out)


def planned_docs(combos, cfg):
    """Yields each surviving combination's document exactly as it will be
    written, except that every "example" is still the id of its sentence.  A
    skipped combination yields only its index row, marked "skipped"."""
    meta = _G["meta"]
    for combo, total, combo_books, phrases, n_phrases in select(combos, cfg):
        if phrases is None:
            yield {"letters": combo, "count": total, "n_phrases": n_phrases, "n_books": combo_books, "skipped": True}
            continue
        books = []
        for gid, n in sorted(combo_books.items(), key=lambda kv: (popularity(kv[0]), -kv[1], kv[0])):
            m = meta.get(gid) or ["Project Gutenberg ebook #%d" % gid, "", 0, 0]
            b = {"id": gid, "title": m[0], "author": m[1], "count": n}
            if m[2]:
                b["rank"] = m[2]
                b["downloads"] = m[3]
            books.append(b)
        yield {
            "letters": combo,
            "count": total,
            "n_phrases": len(phrases),
            "n_books": len(books),
            "books": books,
            "phrases": [
                {
                    "phrase": phrase,
                    "count": count,
                    "n_books": n_books,
                    "books": [{"id": gid, "count": e[0], "example": e[1]} for gid, e in ordered],
                }
                for phrase, count, n_books, ordered in phrases
            ],
        }


TALLY_SUMS = ("combos", "playable", "phrases", "entries", "doc_bytes", "wanted", "skipped", "skipped_phrases")


def tally(docs, out=None, skipped=None):
    """Sizes up a stream of planned documents, writing them to out (one JSON
    line each) and the rows of skipped combinations to the list skipped, if
    given.  Returns the figures the space estimates use: combos, playable
    (those with at least PLAYABLE sequences), phrases, entries (examples to
    print), wanted (distinct sentences), doc_bytes (JSON size before the
    sentences go in), skipped and skipped_phrases, and the largest document as
    [doc_bytes, entries, letters]."""
    t = dict.fromkeys(TALLY_SUMS, 0)
    t["largest"] = [0, 0, ""]
    sids = set()
    for doc in docs:
        if doc.get("skipped"):
            t["skipped"] += 1
            t["skipped_phrases"] += doc["n_phrases"]
            if skipped is not None:
                skipped.append("%s\t%d\t%d\t%d\n" % (doc["letters"], doc["count"], doc["n_phrases"], doc["n_books"]))
            continue
        line = json.dumps(doc, separators=(",", ":"))
        entries = 0
        for p in doc["phrases"]:
            entries += len(p["books"])
            for b in p["books"]:
                sids.add(b["example"])
        t["combos"] += 1
        t["playable"] += doc["n_phrases"] >= PLAYABLE
        t["phrases"] += doc["n_phrases"]
        t["entries"] += entries
        t["doc_bytes"] += len(line)
        if len(line) + 150 * entries > t["largest"][0] + 150 * t["largest"][1]:
            t["largest"] = [len(line), entries, doc["letters"]]
        if out is not None:
            out.write(line)
            out.write("\n")
    t["wanted"] = len(sids)
    return t


def add_tally(total, t):
    for k in TALLY_SUMS:
        total[k] = total.get(k, 0) + t[k]
    if t["largest"][0] + 150 * t["largest"][1] > total.get("largest", [0, 0])[0] + 150 * total.get("largest", [0, 0])[1]:
        total["largest"] = t["largest"]
    return total


def plan_path(group, kind):
    """kind: "docs" for a group's planned documents, "skipped" for the rows of
    the combinations it set aside, "done" for its figures; the "done" file is
    written last and marks the group as planned."""
    name = {"docs": "g-%06d.jsonl.gz", "skipped": "g-%06d.skipped.tsv", "done": "g-%06d.done.json"}[kind]
    return os.path.join(_G["cfg"]["tmp_dir"], "plan", name % group)


INDEX_COLUMNS = ("letters", "count", "n_phrases", "n_books", "top_fraction", "top_books", "top_phrase")


def index_row(letters, count, n_phrases, n_books, top_books, top_phrase):
    return "%s\t%d\t%d\t%d\t%.4f\t%d\t%s\n" % (
        letters, count, n_phrases, n_books, top_books / n_books, top_books, top_phrase)


def index_path(group):
    """A group's rows for _index.tsv; written last, it marks the group as written."""
    return os.path.join(_G["cfg"]["tmp_dir"], "index", "g-%06d.tsv" % group)


def plan_group(task):
    """Aggregates one group of shards, prunes, and saves the planned documents."""
    group, shard_files = task
    docs_path = plan_path(group, "docs")
    with gzip.open(docs_path + ".part", "wt", encoding="utf-8", newline="\n", compresslevel=1) as f:
        skipped = []
        t = tally(planned_docs(aggregate(shard_files), _G["cfg"]), f, skipped)
    os.replace(docs_path + ".part", docs_path)
    write_atomically(plan_path(group, "skipped"), "".join(skipped))
    write_atomically(plan_path(group, "done"), json.dumps(t))
    return t


def estimate_group(task):
    """Sizes up one group of shards under several --max-expansions values."""
    group, shard_files, ladder = task
    combos = aggregate(shard_files)
    return {n: tally(planned_docs(combos, dict(_G["cfg"], max_expansions=n))) for n in ladder}


def planned_examples(group):
    """Yields each of a group's planned documents; see planned_docs."""
    with read_gz(plan_path(group, "docs")) as f:
        for line in f:
            yield json.loads(line)


def route_group(group):
    """Lists the sentences a group's documents need against their batches."""
    sids = set()
    for doc in planned_examples(group):
        for p in doc["phrases"]:
            for b in p["books"]:
                sids.add(b["example"])
    want = _G["want"]
    for sid in sids:
        want.buffers[sid >> SID_BITS].append("%d\t%d\n" % (sid & SID_MASK, group))
    want.flush()
    return len(sids)


def join_batch(task):
    """Hands one batch's wanted sentences to the groups that asked for them."""
    batch, want_files = task
    want = defaultdict(list)  # line index -> groups
    for fn in want_files:
        with read_gz(fn) as f:
            for line in f:
                idx, group = line.split("\t")
                want[int(idx)].append(int(group))
    examples = _G["examples"]
    found = 0
    with read_gz(os.path.join(_G["cfg"]["tmp_dir"], "store", "b-%06d.gz" % batch)) as f:
        for line in f:
            idx, text = line.split("\t", 1)
            idx = int(idx)
            groups = want.get(idx)
            if groups:
                out = "%d\t%s" % ((batch << SID_BITS) | idx, text)
                for group in groups:
                    examples.buffers[group].append(out)
                found += len(groups)
    examples.flush()
    for fn in want_files:
        os.remove(fn)  # used up; routing is redone if the run is restarted
    return found


def write_group(task):
    """Writes the combination files for one group of shards."""
    group, example_files = task
    out_dir = _G["cfg"]["out_dir"]
    texts = {}
    for fn in example_files:
        with read_gz(fn) as f:
            for line in f:
                sid, text = line.rstrip("\n").split("\t", 1)
                texts[int(sid)] = text

    rows = []
    for doc in planned_examples(group):
        for p in doc["phrases"]:
            for b in p["books"]:
                b["example"] = texts.get(b["example"], "")
        with open(os.path.join(out_dir, doc["letters"] + ".json"), "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        top = max(doc["phrases"], key=lambda p: (p["n_books"], p["count"]))
        rows.append(index_row(doc["letters"], doc["count"], doc["n_phrases"], doc["n_books"],
                              top["n_books"], top["phrase"]))
    write_atomically(index_path(group), "".join(rows))
    for fn in example_files:
        os.remove(fn)
    return len(rows)


# ---------------------------------------------------------------------------
# Rebuilding the index from the combination files
# ---------------------------------------------------------------------------

# The files are written above with a fixed key order and no spaces, so these
# read them several times faster than a JSON parser would.  A quote inside an
# example sentence is escaped, so it cannot be mistaken for a key.
FILE_HEAD = re.compile(rb'\{"letters":"([A-Z]{4})","count":(\d+),"n_phrases":(\d+),"n_books":(\d+),')
FILE_PHRASE = re.compile(rb'"phrase":"([^"\\]*)","count":(\d+),"n_books":(\d+)')


def reindex_file(path):
    """Returns (bytes read, index row) for one combination file, or
    (bytes read, None, problem) if it is missing or not as expected."""
    size = 0
    try:
        with open(path, "rb") as f:
            data = f.read()
        size = len(data)
        head = FILE_HEAD.match(data)
        if not head:
            raise ValueError("not a combination file")
        top = (0, 0, b"")
        for m in FILE_PHRASE.finditer(data, head.end()):
            cand = (int(m.group(3)), int(m.group(2)))
            if cand > top[:2]:
                top = cand + (m.group(1),)
        if not top[0]:
            raise ValueError("no sequences in it")
        return size, index_row(head.group(1).decode(), int(head.group(2)), int(head.group(3)),
                               int(head.group(4)), top[0], top[2].decode("utf-8"))
    except (OSError, ValueError) as e:
        return size, None, "%s: %s: %s" % (os.path.basename(path), type(e).__name__, e)


def write_index(out_dir, name, columns, lines):
    """Writes an index file from its rows, most frequent combination first."""
    rows = [line.rstrip("\n").split("\t") for line in lines]
    rows.sort(key=lambda r: (-int(r[1]), r[0]))
    write_atomically(os.path.join(out_dir, name),
                     "\t".join(columns) + "\n" + "".join("\t".join(r) + "\n" for r in rows))
    return rows


def reindex(out_dir, workers):
    """Rewrites _index.tsv by reading the combination files it lists (or,
    without one, every combination file in the directory)."""
    index = os.path.join(out_dir, "_index.tsv")
    if os.path.exists(index):
        with open(index, encoding="utf-8") as f:
            next(f, None)
            names = [line.split("\t", 1)[0] + ".json" for line in f if line.strip()]
    else:
        names = sorted(fn for fn in os.listdir(out_dir) if re.fullmatch(r"[A-Z]{4}\.json", fn))
    if not names:
        sys.exit("No combination files in " + out_dir)
    log("reindex: reading %d combination files in %s" % (len(names), out_dir))
    lines, problems = [], []
    read, started = 0, time.time()
    last = started
    with mp.Pool(workers) as pool:
        paths = (os.path.join(out_dir, fn) for fn in names)
        for i, result in enumerate(pool.imap_unordered(reindex_file, paths, chunksize=64), 1):
            read += result[0]
            if result[1] is None:
                problems.append(result[2])
            else:
                lines.append(result[1])
            now = time.time()
            if now - last >= 5 or i == len(names):
                last = now
                left = (now - started) / i * (len(names) - i)
                log("reindex: %d of %d files (%.0f%%), %s read, %s"
                    % (i, len(names), 100.0 * i / len(names), human(read),
                       "done in %.0fs" % (now - started) if i == len(names)
                       else "about %s left" % ("%.0f min" % (left / 60) if left >= 90 else "%.0fs" % left)))
    if problems:
        for problem in problems[:10]:
            log("  " + problem)
        sys.exit("%d files could not be read, so _index.tsv is left as it was." % len(problems))
    write_index(out_dir, "_index.tsv", INDEX_COLUMNS, lines)
    log("reindex: wrote %s with %d combinations" % (index, len(lines)))


# ---------------------------------------------------------------------------
# Space
# ---------------------------------------------------------------------------

def store_sample(store_dir):
    """Returns (bytes in a typical example sentence, its share of a store
    file's gzipped size), measured on one batch from the middle of the corpus.
    A long sentence holds more sequences and so is chosen as an example more
    often: the average is weighted by the number of four-word windows."""
    names = sorted(fn for fn in os.listdir(store_dir) if fn.endswith(".gz"))
    if names:
        path = os.path.join(store_dir, names[len(names) // 2])
        n = chars = windows = weighted = 0
        with read_gz(path) as f:
            for line in f:
                text = line[line.index("\t") + 1:-1]
                size = len(json.dumps(text, ensure_ascii=False).encode("utf-8")) - 2
                w = max(0, min(size, GOOD_EXAMPLE_CHARS) // 6 - 3)  # about six bytes a word
                n += 1
                chars += size
                windows += w
                weighted += w * size
        if n and windows:
            typical = weighted / windows
            return typical, os.path.getsize(path) / n * typical / (chars / n)
    return 200.0, 60.0


def space_needed(t, avg_text, gz_each):
    """Bytes the route, join and write phases will take for a tally t:
    (scratch for the wanted sentences, the combination files).  The scratch
    copies are written in small, lightly compressed pieces, hence the 1.15."""
    scratch = t["wanted"] * (gz_each * 1.15 + 14)
    output = t["doc_bytes"] + t["entries"] * max(0.0, avg_text - 8) + t["combos"] * 2560  # part-used disk blocks
    return scratch, output


PLAN_BYTES_PER_DOC_BYTE = 0.25  # planned documents, gzipped, per byte of their JSON
MAX_PASSES = 64                # each pass reads the whole sentence store once


def same_disk(a, b):
    return os.stat(a).st_dev == os.stat(b).st_dev


def passes_for(scratch, output, free_tmp, free_out, same, largest=0):
    """How many passes over the sentence store keep the staged example
    sentences within the free space, or None if the run cannot fit at all.
    Sentences staged for a pass are deleted as its files are written, so on
    one disk the worst moment is all the output plus one pass's sentences."""
    if output > 0.95 * free_out:
        return None
    budget = 0.8 * (free_tmp - output if same else free_tmp)
    if budget <= 0 or largest > budget:
        return None
    n = max(1, -(-int(scratch) // max(1, int(budget))))
    return n if n <= MAX_PASSES else None


def cut_passes(groups, scratch, output, tmp_dir, out_dir, ignore):
    """Splits the groups still to be written into passes whose staged example
    sentences fit in the free space.  scratch and output map group -> bytes."""
    same = same_disk(tmp_dir, out_dir)
    free_tmp, free_out = shutil.disk_usage(tmp_dir).free, shutil.disk_usage(out_dir).free
    total_scratch, total_output = sum(scratch.values()), sum(output.values())
    log("join: about %s of combination files to write and %s of example sentences to stage for them; %s"
        % (human(total_output), human(total_scratch),
           "%s is free" % human(free_tmp) if same
           else "%s is free for the files, %s for staging" % (human(free_out), human(free_tmp))))
    n = passes_for(total_scratch, total_output, free_tmp, free_out, same, max(scratch.values(), default=0))
    if n is None:
        if ignore:
            log("WARNING: that is not enough space; continuing because of --ignore-space")
            return [groups]
        raise SystemExit(
            "Stopping before the join phase: not enough free space.  The plan is kept.\n"
            "Use a lower --max-expansions (--reduce-only --estimate lists what each value\n"
            "would take), or free some space, then rerun with --reduce-only.")
    budget = 0.8 * (free_tmp - total_output if same else free_tmp)
    passes, cur, acc = [], [], 0
    for g in groups:
        if cur and acc + scratch[g] > budget:
            passes.append(cur)
            cur, acc = [], 0
        cur.append(g)
        acc += scratch[g]
    if cur:
        passes.append(cur)
    if len(passes) > 1:
        log("join: staging the sentences in %d passes so that they fit" % len(passes))
    return passes


def check_space(what, needs, ignore):
    """needs: (directory, bytes, label) items.  Stops the run if a disk they
    are on has less free space than they need together."""
    by_disk = {}
    for path, need, label in needs:
        entry = by_disk.setdefault(os.stat(path).st_dev, [path, 0, []])
        entry[1] += need
        entry[2].append("%s for %s" % (human(need), label))
    short = False
    for path, need, labels in by_disk.values():
        free = shutil.disk_usage(path).free
        log("%s: needs about %s; %s is free on that disk" % (what, " + ".join(labels), human(free)))
        short = short or need > free
    if short:
        if ignore:
            log("WARNING: that is not enough space; continuing because of --ignore-space")
        else:
            raise SystemExit(
                "Stopping before %s: not enough free space.  Nothing finished so far is lost.\n"
                "Use a lower --max-expansions (--reduce-only --estimate lists what each value\n"
                "would take), or free some space, then rerun with --reduce-only." % what)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, file=sys.stderr, flush=True)


def group_shards(shard_files, workers):
    """Groups shards into reduce tasks of bounded size, whatever the input size
    turned out to be.  Returns a list of lists of shard numbers."""
    sizes = {s: sum(os.path.getsize(fn) for fn in files) for s, files in shard_files.items()}
    budget = max(1 << 20, min(16 << 20, sum(sizes.values()) // (workers * 2) or 1))
    groups, cur, acc = [], [], 0
    for shard in sorted(shard_files):
        if cur and acc + sizes[shard] > budget:
            groups.append(cur)
            cur, acc = [], 0
        cur.append(shard)
        acc += sizes[shard]
    if cur:
        groups.append(cur)
    return groups


def run_phase(pool, name, func, tasks, every=10):
    """Runs tasks through the pool, logging progress; yields each result."""
    total = len(tasks)
    for i, result in enumerate(pool.imap_unordered(func, tasks), 1):
        yield result
        if i % every == 0 or i == total:
            log("%s: %d/%d done" % (name, i, total))


def sample_groups(pool, cfg, groups, shard_files, how_many, ladder):
    """Sizes up a spread of shard groups.  Returns {max expansions: tally}
    scaled up to the whole corpus.  Combinations are spread over the shards
    evenly by number, not by size, so a capped run (which keeps only small
    ones) scales with the share of shards read; an uncapped run is dominated
    by the big ones and scales with the share of the shard files' bytes."""
    sizes = [sum(os.path.getsize(fn) for s in group for fn in shard_files[s]) for group in groups]
    how_many = max(1, min(how_many, len(groups)))
    picks = sorted({int(i * len(groups) / how_many) for i in range(how_many)})
    tasks = [(g, [fn for s in groups[g] for fn in shard_files[s]], ladder) for g in picks]
    by_bytes = sum(sizes) / (sum(sizes[g] for g in picks) or 1)
    by_number = sum(len(g) for g in groups) / (sum(len(groups[g]) for g in picks) or 1)
    out = {n: {} for n in ladder}
    for result in run_phase(pool, "estimate", estimate_group, tasks, every=1):
        for n, t in result.items():
            add_tally(out[n], t)
    for n, t in out.items():
        for k in TALLY_SUMS:
            t[k] = t.get(k, 0) * (by_number if n else by_bytes)
        t["skipped"] = t["skipped"] / (by_number if n else by_bytes) * by_number
        t.setdefault("largest", [0, 0, ""])
    return out, len(picks)


def print_estimate(args, estimates, sampled, n_groups, tmp):
    avg_text, gz_each = store_sample(tmp["store"])
    same = same_disk(args.tmp_dir, args.out_dir)
    leftovers = dir_size(tmp["want"]) + dir_size(tmp["examples"])  # the next run deletes these
    free_tmp = shutil.disk_usage(args.tmp_dir).free + leftovers
    free_out = shutil.disk_usage(args.out_dir).free + (leftovers if same else 0)
    print()
    print("Estimated from %d of %d shard groups.  Working files kept from the map phase:"
          % (sampled, n_groups))
    print("shards %s, store %s." % (human(dir_size(tmp["shards"])), human(dir_size(tmp["store"]))))
    where = "working files and output share a disk" if same else "%s for output" % human(free_out)
    if leftovers:
        where += "; counts %s left by a stopped run, which the next run deletes" % human(leftovers)
    print("Free space: %s (%s)." % (human(free_tmp), where))
    print()
    print("%-16s %8s %8s %8s %10s %9s %10s %9s  %-14s %s" % (
        "--max-expansions", "files", "%d+ seq." % PLAYABLE, "skipped", "sequences", "plan", "sentences",
        "output", "fits?", "largest file sampled"))
    for n in sorted(estimates, key=lambda n: n or float("inf")):
        t = estimates[n]
        scratch, output = space_needed(t, avg_text, gz_each)
        plan = t["doc_bytes"] * PLAN_BYTES_PER_DOC_BYTE
        passes = passes_for(scratch, output, free_tmp - plan, free_out - (plan if same else 0), same)
        fits = "NO" if passes is None else "yes" if passes == 1 else "yes, %d passes" % passes
        largest = t["largest"][0] + t["largest"][1] * max(0.0, avg_text - 8)
        print("%-16s %8s %8s %8s %10s %9s %10s %9s  %-14s %s" % (
            n or "0 (no limit)", human_count(t["combos"]), human_count(t["playable"]), human_count(t["skipped"]),
            human_count(t["phrases"]), human(plan), human(scratch), human(output), fits,
            "%s (%s)" % (human(largest), t["largest"][2]) if largest else "-"))
    print()
    print("files      combinations that get a file: every sequence the corpus has for them")
    print("%-10s those of them with at least %d sequences" % ("%d+ seq." % PLAYABLE, PLAYABLE))
    print("skipped    combinations over the limit: no file, listed in _skipped.tsv")
    print("plan, sentences   working files added to --tmp-dir.  Sentences are staged in one")
    print("           pass if there is room and in several (each rereads the store) if not")
    print("largest    only the largest among the sampled groups: the true largest is bigger")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-i", "--input", default=os.path.join(HERE, "gutenberg_sentences.gz"),
                    help="JSON-lines sentences, plain or gzipped; '-' reads stdin")
    ap.add_argument("-o", "--out-dir", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--metadata", default=os.path.join(HERE, "gutenberg-metadata.json"))
    ap.add_argument("--top", default=os.path.join(HERE, "top1000.json"))
    ap.add_argument("--lang", default="en", help="keep books in this language ('' keeps all)")
    ap.add_argument("--tmp-dir", default=os.path.join(HERE, "tmp_shards"),
                    help="working files: about six times the gzipped input for the map phase, "
                         "plus whatever --estimate reports for the rest")
    ap.add_argument("-j", "--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--shards", type=int, default=4096,
                    help="number of shard files per worker; they are regrouped by size afterwards")
    ap.add_argument("--max-expansions", type=int, default=100,
                    help="skip a combination that has more than this many different sequences: it gets no "
                         "file and is listed in _skipped.tsv (default 100, 0 = no limit)")
    ap.add_argument("--min-phrase-count", type=int, default=1,
                    help="drop sequences seen fewer times than this (leaves the files incomplete)")
    ap.add_argument("--min-phrase-books", type=int, default=1,
                    help="drop sequences seen in fewer books than this (leaves the files incomplete)")
    ap.add_argument("--max-books-per-phrase", type=int, default=1,
                    help="list (with examples) only the N most popular books per sequence; "
                         "count and n_books still cover all of them (default 1, 0 = all)")
    ap.add_argument("--max-phrases", type=int, default=0,
                    help="keep only the N most frequent sequences per combination "
                         "(0 = all; leaves the files incomplete)")
    ap.add_argument("--clean", action="store_true", help="delete existing combination files first")
    ap.add_argument("--keep-tmp", action="store_true",
                    help="keep the working files after a successful run (a run that stops early always keeps them)")
    ap.add_argument("--reduce-only", action="store_true",
                    help="skip reading the input and carry on from the working files of an earlier run: "
                         "to resume one that stopped, or to try other pruning options")
    ap.add_argument("--estimate", action="store_true",
                    help="with --reduce-only: print what the rest of the run would take in disk space "
                         "for a range of --max-expansions values, then stop")
    ap.add_argument("--reindex", action="store_true",
                    help="only rewrite _index.tsv, by reading the combination files already in --out-dir; "
                         "needs no working files and reads no input")
    ap.add_argument("--estimate-groups", type=int, default=12,
                    help="how many shard groups --estimate reads (more is slower and more exact)")
    ap.add_argument("--fresh", action="store_true",
                    help="read the input again even though --tmp-dir holds a finished map phase, discarding it")
    ap.add_argument("--ignore-space", action="store_true",
                    help="carry on even when the free-space checks say there is not enough room")
    args = ap.parse_args()

    args.out_dir = os.path.abspath(args.out_dir)
    args.tmp_dir = os.path.abspath(args.tmp_dir)
    if args.reindex:
        if not os.path.isdir(args.out_dir):
            sys.exit("No such directory: " + args.out_dir)
        return reindex(args.out_dir, args.workers)
    os.makedirs(args.out_dir, exist_ok=True)
    tmp = {name: os.path.join(args.tmp_dir, name)
           for name in ("shards", "store", "plan", "want", "examples", "index")}
    state_path = os.path.join(args.tmp_dir, "state.json")
    t0 = time.time()

    if args.estimate and not args.reduce_only:
        sys.exit("--estimate works from the working files of a finished map phase: add --reduce-only.")
    if args.reduce_only:
        if not os.path.exists(state_path):
            sys.exit("No finished map phase in %s, so there is nothing to carry on from." % args.tmp_dir)
        with open(state_path) as f:
            args.shards = json.load(f)["shards"]
        if not args.estimate:
            # Sentences staged by a run that stopped are always staged again, so
            # they go first: on a full disk nothing else could be written.
            for name in ("want", "examples"):
                shutil.rmtree(tmp[name], ignore_errors=True)
            for fn in glob.glob(os.path.join(tmp["plan"], "*.part")):
                os.remove(fn)
            for path in tmp.values():
                os.makedirs(path, exist_ok=True)
    else:
        if args.input != "-" and not os.path.exists(args.input):
            sys.exit("No such input: " + args.input)
        if os.path.exists(state_path) and not args.fresh:
            sys.exit("%s holds the working files of a finished map phase.\n"
                     "  --reduce-only  carries on from them without reading the input again\n"
                     "  --fresh        discards them and starts over" % args.tmp_dir)
        if os.path.exists(args.tmp_dir):
            shutil.rmtree(args.tmp_dir)
        for path in tmp.values():
            os.makedirs(path)

    log("loading book metadata")
    meta, excluded = load_books(args.metadata, args.top, args.lang)
    log("%d books in metadata, %d excluded by language, %d ranked popular"
        % (len(meta) + len(excluded), len(excluded), sum(1 for m in meta.values() if m[2])))

    cfg = {"tmp_dir": args.tmp_dir, "out_dir": args.out_dir, "shards": args.shards}
    cfg.update((k, getattr(args, k)) for k in PRUNING)
    _G["cfg"] = cfg  # for the path helpers, which the driver uses too
    phase = "the map phase"
    # close() + join() rather than the context manager, which would terminate
    # the workers; every task flushes its own files before returning.
    pool = mp.Pool(args.workers, init_worker, (cfg, meta, excluded))
    slots = threading.Semaphore(args.workers * 2)  # batches read but not yet counted
    try:
        if not args.reduce_only:
            log("map: reading %s with %d workers" % ("stdin" if args.input == "-" else args.input, args.workers))
            stream, fraction = open_input(args.input)
            totals = defaultdict(int)
            problems = []
            handed_out = [0]
            done = 0
            for stats in pool.imap_unordered(map_batch, read_batches(stream, slots, problems, handed_out)):
                slots.release()
                done += 1
                for k, v in stats.items():
                    totals[k] += v
                if done % 10:
                    continue
                used = dir_size(tmp["shards"]) + dir_size(tmp["store"])
                note = ", working files %s" % human(used)
                # The reader runs ahead of the workers; count only what is finished.
                through = (fraction() or 0) * done / max(done, handed_out[0])
                if through > 0.02:
                    projected = used / through
                    note += " (%.0f%% of input; about %s by the end)" % (100 * through, human(projected))
                    free = shutil.disk_usage(args.tmp_dir).free
                    if through > 0.05 and projected - used > free and not args.ignore_space:
                        raise SystemExit(
                            "Stopping the map phase early: its working files are heading for about %s and only "
                            "%s is free in %s.\nPoint --tmp-dir at a disk with more room and start again."
                            % (human(projected), human(free), args.tmp_dir))
                log("map: %d batches, %d sentences%s" % (done, totals["sentences"], note))
            log("map: finished, %d sentences, %d four-word windows, working files %s"
                % (totals["sentences"], totals["ngrams"], human(dir_size(tmp["shards"]) + dir_size(tmp["store"]))))
            for k in sorted(totals):
                log("  %-22s %d" % (k, totals[k]))
            for problem in problems:
                log("WARNING: " + problem)
            if not totals["records"]:
                sys.exit("No sequences found: is the input JSON lines with doc_id, title and text?")
            with open(state_path, "w") as f:
                json.dump({"shards": args.shards}, f)

        shard_files = files_by_key(tmp["shards"])
        groups = group_shards(shard_files, args.workers)
        files_of = lambda group: [fn for s in group for fn in shard_files[s]]

        if args.estimate:
            ladder = sorted({50, 100, 200, 500, 1000, 2000, 5000, 0, args.max_expansions})
            estimates, sampled = sample_groups(pool, cfg, groups, shard_files, args.estimate_groups, ladder)
            pool.close()
            pool.join()
            print_estimate(args, estimates, sampled, len(groups), tmp)
            return

        # ---- plan: resumes unless the pruning options (or the shards) changed
        phase = "the plan phase"
        plan_state_path = os.path.join(tmp["plan"], "state.json")
        pruning = {k: cfg[k] for k in PRUNING}
        saved = None
        if os.path.exists(plan_state_path):
            with open(plan_state_path) as f:
                saved = json.load(f)
        if (saved and saved["pruning"] == pruning
                and sorted(s for g in saved["groups"] for s in g) == sorted(shard_files)):
            groups = saved["groups"]  # as they were cut the first time, whatever -j is now
        else:
            if saved:
                log("plan: --max-expansions or a pruning option changed, so planning starts again")
            empty_dir(tmp["plan"])
            empty_dir(tmp["index"])
            write_atomically(plan_state_path, json.dumps({"pruning": pruning, "groups": groups}))
        for fn in glob.glob(os.path.join(tmp["plan"], "*.part")):
            os.remove(fn)
        unplanned = [g for g in range(len(groups)) if not os.path.exists(plan_path(g, "done"))]
        avg_text, gz_each = store_sample(tmp["store"])
        log("plan: %d shard groups, %d already planned" % (len(groups), len(groups) - len(unplanned)))
        if len(unplanned) > 24:
            # Planning a big corpus takes hours: look at a sample first, so that a
            # choice of options that cannot fit is refused now and not at the end.
            estimates, _ = sample_groups(pool, cfg, groups, shard_files, 6, [cfg["max_expansions"]])
            t = estimates[cfg["max_expansions"]]
            scratch, output = space_needed(t, avg_text, gz_each)
            share = len(unplanned) / len(groups)
            check_space("the rest of the run", [
                (args.tmp_dir, t["doc_bytes"] * PLAN_BYTES_PER_DOC_BYTE * share, "the plan"),
                (args.tmp_dir, scratch / MAX_PASSES, "example sentences, staged as tightly as possible"),
                (args.out_dir, output, "about %s combination files" % human_count(t["combos"])),
            ], args.ignore_space)
        for _ in run_phase(pool, "plan", plan_group, [(g, files_of(groups[g])) for g in unplanned]):
            pass
        tallies, planned = {}, {}
        for g in range(len(groups)):
            with open(plan_path(g, "done")) as f:
                tallies[g] = json.load(f)
            add_tally(planned, tallies[g])

        # ---- route, join, write: for whichever groups are not yet written
        phase = "the join phase"
        # Which groups are written is remembered per output directory.
        marker = os.path.join(tmp["index"], "out_dir.txt")
        if not os.path.exists(marker) or open(marker, encoding="utf-8").read() != args.out_dir:
            empty_dir(tmp["index"])
            write_atomically(marker, args.out_dir)
        unwritten = [g for g in range(len(groups)) if not os.path.exists(index_path(g))]
        log("plan: %s combinations get a file (%s sequences); %s are skipped for having more than %s; "
            "%d of %d groups still to write"
            % (human_count(planned.get("combos", 0)), human_count(planned.get("phrases", 0)),
               human_count(planned.get("skipped", 0)), cfg["max_expansions"] or "any number of",
               len(unwritten), len(groups)))
        space = {g: space_needed(tallies[g], avg_text, gz_each) for g in unwritten}
        passes = cut_passes(unwritten, {g: v[0] for g, v in space.items()}, {g: v[1] for g, v in space.items()},
                            args.tmp_dir, args.out_dir, args.ignore_space)
        if args.clean and len(unwritten) < len(groups):
            log("--clean ignored: this run is resuming one that had already written some files")
        elif args.clean:
            removed = 0
            for fn in glob.glob(os.path.join(args.out_dir, "[A-Z][A-Z][A-Z][A-Z].json")):
                os.remove(fn)
                removed += 1
            log("removed %d existing files from %s" % (removed, args.out_dir))
        for n, chunk in enumerate(passes, 1):
            tag = " (pass %d of %d)" % (n, len(passes)) if len(passes) > 1 else ""
            phase = "the join phase"
            empty_dir(tmp["want"])
            empty_dir(tmp["examples"])
            wanted = sum(run_phase(pool, "route" + tag, route_group, chunk))
            want_files = files_by_key(tmp["want"])
            log("join%s: %d example sentences wanted from %d batches" % (tag, wanted, len(want_files)))
            found = sum(run_phase(pool, "join" + tag, join_batch, sorted(want_files.items())))
            if found != wanted:
                log("WARNING: only %d of %d example sentences were found in the store" % (found, wanted))
            phase = "the write phase"
            example_files = files_by_key(tmp["examples"])
            for _ in run_phase(pool, "write" + tag, write_group, [(g, example_files.get(g, [])) for g in chunk]):
                pass
        pool.close()
        pool.join()
    except BaseException as e:
        for _ in range(args.workers * 4):
            slots.release()  # unblock the reader so that the pool can shut down
        pool.terminate()
        if isinstance(e, OSError) and e.errno == errno.ENOSPC:
            sys.exit("Out of disk space during %s.  Nothing finished so far is lost: free some space or use a\n"
                     "lower --max-expansions (--reduce-only --estimate lists the options), then rerun with --reduce-only."
                     % phase)
        raise

    def gather(path_of):
        lines = []
        for g in range(len(groups)):
            with open(path_of(g), encoding="utf-8") as f:
                lines.extend(f)
        return lines

    index_lines = gather(index_path)
    stale = any(line.count("\t") < len(INDEX_COLUMNS) - 1 for line in index_lines)
    if stale:  # groups written by an earlier version of this script
        index_lines = ["\t".join(line.rstrip("\n").split("\t")[:4]) + "\n" for line in index_lines]
    index = [(r[0], int(r[1]), int(r[2]), int(r[3])) for r in
             write_index(args.out_dir, "_index.tsv", INDEX_COLUMNS[:4] if stale else INDEX_COLUMNS, index_lines)]
    skipped = [(r[0], int(r[1]), int(r[2]), int(r[3])) for r in
               write_index(args.out_dir, "_skipped.tsv", INDEX_COLUMNS[:4], gather(lambda g: plan_path(g, "skipped")))]
    if stale:
        log("NOTE: some files were written before the index had its top_fraction columns; "
            "run again with --reindex to add them")
    if skipped:
        log("skipped %d combinations with more than %d sequences (%d sequences in all); see _skipped.tsv"
            % (len(skipped), args.max_expansions, sum(r[2] for r in skipped)))

    log("working files: " + ", ".join("%s %s" % (name, human(dir_size(path))) for name, path in tmp.items()))
    if not (args.keep_tmp or args.reduce_only):
        shutil.rmtree(args.tmp_dir)
    log("done: %d combination files (%d seen, of 456976 possible), %d sequences, %d occurrences in %.0fs -> %s"
        % (len(index), len(index) + len(skipped), sum(r[2] for r in index), sum(r[1] for r in index),
           time.time() - t0, args.out_dir))


if __name__ == "__main__":
    main()
