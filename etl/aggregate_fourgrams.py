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

plus data/_index.tsv (letters, count, n_phrases, n_books) so that a wrapper
script can pick a puzzle without listing the directory.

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
  plan   Shards are aggregated in memory a few at a time, the pruning options
         are applied, and the example sentences still needed are listed
         against the batch that holds them.
  join   Each batch's store is read once and its wanted sentences are handed
         to the shard groups that asked for them.
  write  Shards are aggregated again, now with their example sentences to
         hand, and the per-combination files are written.

Usage:
  python3 aggregate_fourgrams.py                                # the 500k sample
  python3 aggregate_fourgrams.py -i all_sentences.gz --min-phrase-books 2
  pigz -dc all_sentences.gz | python3 aggregate_fourgrams.py -i - --keep-tmp
  python3 aggregate_fourgrams.py --reduce-only --max-books-per-phrase 10
"""

import argparse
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
    byte lines and a function describing how far through the file we are."""
    if path == "-":
        raw, size = sys.stdin.buffer, 0
    else:
        raw, size = open(path, "rb"), os.path.getsize(path)
    stream = gzip.GzipFile(fileobj=raw) if raw.peek(2)[:2] == b"\x1f\x8b" else raw

    def progress():
        try:
            return " (%.0f%% of input)" % (100.0 * raw.tell() / size) if size else ""
        except (OSError, ValueError):
            return ""
    return stream, progress


def tolerant_lines(stream, problems):
    """Yields the stream's lines.  A gzip stream that is cut short or damaged
    ends the input there, with a note in problems, instead of failing the run."""
    try:
        for line in stream:
            yield line
    except (EOFError, zlib.error, gzip.BadGzipFile) as e:
        problems.append("the gzip input is truncated or damaged (%s); used what came before" % e)


def read_batches(stream, slots, problems):
    """Yields (batch number, bytes) where each batch holds whole books.  Takes a
    slot before each one so that reading cannot run far ahead of the workers."""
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
            yield n, b"".join(lines)
            n += 1
            lines, size = [], 0
        lines.append(line)
        size += len(line)
    if lines:
        slots.acquire()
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
    return sum(os.path.getsize(os.path.join(directory, fn)) for fn in os.listdir(directory))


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


def select(combos):
    """Applies the pruning options.  Yields, per combination that survives,
    (letters, total count, {book id: count}, sequences) where each sequence is
    (phrase, count, number of books, [(book id, [count, sentence id])])
    with the books in the order they will be listed."""
    cfg = _G["cfg"]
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
        yield combo, total, combo_books, out


def plan_group(task):
    """Lists, per batch, the example sentences this group of shards will need."""
    group, shard_files = task
    wanted = set()
    for _combo, _total, _books, phrases in select(aggregate(shard_files)):
        for _phrase, _count, _n_books, ordered in phrases:
            for _gid, e in ordered:
                wanted.add(e[1])
    want = _G["want"]
    for sid in wanted:
        want.buffers[sid >> SID_BITS].append("%d\t%d\n" % (sid & SID_MASK, group))
    want.flush()
    return len(wanted)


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
    return found


def write_group(task):
    """Writes the combination files for one group of shards."""
    group, shard_files, example_files = task
    meta, out_dir = _G["meta"], _G["cfg"]["out_dir"]
    texts = {}
    for fn in example_files:
        with read_gz(fn) as f:
            for line in f:
                sid, text = line.rstrip("\n").split("\t", 1)
                texts[int(sid)] = text

    index_rows = []
    for combo, total, combo_books, phrases in select(aggregate(shard_files)):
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
            "n_phrases": len(phrases),
            "n_books": len(books),
            "books": books,
            "phrases": [
                {
                    "phrase": phrase,
                    "count": count,
                    "n_books": n_books,
                    "books": [{"id": gid, "count": e[0], "example": texts.get(e[1], "")} for gid, e in ordered],
                }
                for phrase, count, n_books, ordered in phrases
            ],
        }
        with open(os.path.join(out_dir, combo + ".json"), "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        index_rows.append((combo, total, len(phrases), len(books)))
    return index_rows


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, file=sys.stderr, flush=True)


def group_shards(shard_files, workers):
    """Groups shards into reduce tasks of bounded size, whatever the input size
    turned out to be.  Returns a list of file lists."""
    sizes = {s: sum(os.path.getsize(fn) for fn in files) for s, files in shard_files.items()}
    budget = max(1 << 20, min(16 << 20, sum(sizes.values()) // (workers * 2) or 1))
    groups, cur, acc = [], [], 0
    for shard in sorted(shard_files):
        if cur and acc + sizes[shard] > budget:
            groups.append(cur)
            cur, acc = [], 0
        cur.extend(shard_files[shard])
        acc += sizes[shard]
    if cur:
        groups.append(cur)
    return groups


def run_phase(pool, name, func, tasks, total=None, every=10, extra=None):
    """Runs tasks through the pool, logging progress; yields each result."""
    total = total if total is not None else len(tasks)
    for i, result in enumerate(pool.imap_unordered(func, tasks), 1):
        yield result
        if i % every == 0 or i == total:
            log("%s: %d%s done%s" % (name, i, "/%d" % total if total else "", extra() if extra else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-i", "--input", default=os.path.join(HERE, "gutenberg_sentences.out"),
                    help="JSON-lines sentences, plain or gzipped; '-' reads stdin")
    ap.add_argument("-o", "--out-dir", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--metadata", default=os.path.join(HERE, "gutenberg-metadata.json"))
    ap.add_argument("--top", default=os.path.join(HERE, "top1000.json"))
    ap.add_argument("--lang", default="en", help="keep books in this language ('' keeps all)")
    ap.add_argument("--tmp-dir", default=os.path.join(HERE, "tmp_shards"),
                    help="working files; needs room for several times the gzipped input")
    ap.add_argument("-j", "--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--shards", type=int, default=4096,
                    help="number of shard files per worker; they are regrouped by size afterwards")
    ap.add_argument("--min-phrase-count", type=int, default=1,
                    help="drop sequences seen fewer times than this")
    ap.add_argument("--min-phrase-books", type=int, default=1,
                    help="drop sequences seen in fewer books than this")
    ap.add_argument("--max-books-per-phrase", type=int, default=1,
                    help="list (with examples) only the N most popular books per sequence; "
                         "count and n_books still cover all of them (default 1, 0 = all)")
    ap.add_argument("--max-phrases", type=int, default=0,
                    help="keep only the N most frequent sequences per combination (0 = all)")
    ap.add_argument("--clean", action="store_true", help="delete existing combination files first")
    ap.add_argument("--keep-tmp", action="store_true", help="keep the working files for --reduce-only")
    ap.add_argument("--reduce-only", action="store_true",
                    help="skip reading the input: reuse working files kept by an earlier run, "
                         "for instance to try other pruning options")
    args = ap.parse_args()

    args.out_dir = os.path.abspath(args.out_dir)
    args.tmp_dir = os.path.abspath(args.tmp_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    tmp = {name: os.path.join(args.tmp_dir, name) for name in ("shards", "store", "want", "examples")}
    state_path = os.path.join(args.tmp_dir, "state.json")
    t0 = time.time()

    if args.reduce_only:
        if not os.path.exists(state_path):
            sys.exit("No finished map phase in %s; run without --reduce-only (and with --keep-tmp) first."
                     % args.tmp_dir)
        with open(state_path) as f:
            args.shards = json.load(f)["shards"]
        for name in ("want", "examples"):
            shutil.rmtree(tmp[name], ignore_errors=True)
            os.makedirs(tmp[name])
    else:
        if args.input != "-" and not os.path.exists(args.input):
            sys.exit("No such input: " + args.input)
        if os.path.exists(args.tmp_dir):
            shutil.rmtree(args.tmp_dir)
        for path in tmp.values():
            os.makedirs(path)

    log("loading book metadata")
    meta, excluded = load_books(args.metadata, args.top, args.lang)
    log("%d books in metadata, %d excluded by language, %d ranked popular"
        % (len(meta) + len(excluded), len(excluded), sum(1 for m in meta.values() if m[2])))

    cfg = {
        "tmp_dir": args.tmp_dir, "out_dir": args.out_dir, "shards": args.shards,
        "min_phrase_count": args.min_phrase_count, "min_phrase_books": args.min_phrase_books,
        "max_books_per_phrase": args.max_books_per_phrase, "max_phrases": args.max_phrases,
    }
    # close() + join() rather than the context manager, which would terminate
    # the workers; every task flushes its own files before returning.
    pool = mp.Pool(args.workers, init_worker, (cfg, meta, excluded))
    slots = threading.Semaphore(args.workers * 2)  # batches read but not yet counted
    try:
        if not args.reduce_only:
            log("map: reading %s with %d workers" % ("stdin" if args.input == "-" else args.input, args.workers))
            stream, progress = open_input(args.input)
            totals = defaultdict(int)
            problems = []

            def status():
                return ", %d sentences, %d four-word windows%s" % (totals["sentences"], totals["ngrams"], progress())

            for stats in run_phase(pool, "map", map_batch, read_batches(stream, slots, problems), total=0, extra=status):
                slots.release()
                for k, v in stats.items():
                    totals[k] += v
            log("map: finished%s" % status())
            for k in sorted(totals):
                log("  %-22s %d" % (k, totals[k]))
            for problem in problems:
                log("WARNING: " + problem)
            if not totals["records"]:
                sys.exit("No sequences found: is the input JSON lines with doc_id, title and text?")
            with open(state_path, "w") as f:
                json.dump({"shards": args.shards}, f)

        groups = group_shards(files_by_key(tmp["shards"]), args.workers)
        log("plan: %d shard groups" % len(groups))
        wanted = sum(run_phase(pool, "plan", plan_group, list(enumerate(groups))))

        want_files = files_by_key(tmp["want"])
        log("join: %d example sentences wanted from %d batches" % (wanted, len(want_files)))
        found = sum(run_phase(pool, "join", join_batch, sorted(want_files.items())))
        if found != wanted:
            log("WARNING: only %d of %d example sentences were found in the store" % (found, wanted))

        if args.clean:
            removed = 0
            for fn in glob.glob(os.path.join(args.out_dir, "[A-Z][A-Z][A-Z][A-Z].json")):
                os.remove(fn)
                removed += 1
            log("removed %d existing files from %s" % (removed, args.out_dir))

        example_files = files_by_key(tmp["examples"])
        tasks = [(g, files, example_files.get(g, [])) for g, files in enumerate(groups)]
        index = []
        for rows in run_phase(pool, "write", write_group, tasks):
            index.extend(rows)
        pool.close()
        pool.join()
    except BaseException:
        for _ in range(args.workers * 4):
            slots.release()  # unblock the reader so that the pool can shut down
        pool.terminate()
        raise

    index.sort(key=lambda r: (-r[1], r[0]))
    with open(os.path.join(args.out_dir, "_index.tsv"), "w", encoding="utf-8") as f:
        f.write("letters\tcount\tn_phrases\tn_books\n")
        for row in index:
            f.write("%s\t%d\t%d\t%d\n" % row)

    log("working files: " + ", ".join("%s %.0f MB" % (name, dir_size(path) / 1e6) for name, path in tmp.items()))
    if not (args.keep_tmp or args.reduce_only):
        shutil.rmtree(args.tmp_dir)
    log("done: %d combinations (of 456976 possible), %d sequences, %d occurrences in %.0fs -> %s"
        % (len(index), sum(r[2] for r in index), sum(r[1] for r in index), time.time() - t0, args.out_dir))


if __name__ == "__main__":
    main()
