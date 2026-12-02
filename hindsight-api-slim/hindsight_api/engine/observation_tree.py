"""Observation tree: a bank's observations laid out as a bounded tree of folders and files.

No LLM. Observations are grouped by the entities they are about (rare entities weigh more,
ids and near-ubiquitous entities are ignored), split recursively with spherical k-means until a
group is small enough to be one file, and every folder is named after the entities that set it
apart from its siblings. What fits no topic is the folder's misc, which is split again with a
smaller minimum (a subject of a handful of observations is still worth its own file there) before
the rest is cut by date. Each topic is one markdown file listing every observation in it, with
dates and source counts, so a grep over the tree finds everything. Each folder holds a
``index.md``: what the folder is about, its topics, and its best-supported observations.

The tree is an Open Knowledge Format bundle (https://okf.md/spec/, v0.2): every topic file opens
with YAML frontmatter (``type``, ``title``, ``description``, ``tags``, ``timestamp``,
``generated``), folder overviews use the reserved ``index.md`` (frontmatter only on the root,
declaring ``okf_version``), and links are bundle-relative (``/gemma/vllm.md``).
"""

import json
import math
import posixpath
import re
import threading
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, tzinfo
from typing import Literal

import numpy as np

from .. import __version__
from .stored_dates import finite_utc

# A group at or under this size becomes one leaf.
LEAF_MAX = 120
# Groups smaller than this are not a topic of their own: they go to the folder's other.
LEAF_MIN = 15
# Inside a folder's other (what fits none of its topics) a subject this small is still a topic:
# beside the big topics it would be noise, among the leftovers it is the only thing with a name.
# (With LEAF_MIN everywhere, 57% of a coding bank sat in misc files cut by date, and the one fact
# a task needed — a constant's measured value — was in a weekly file titled after other things.)
SMALL_TOPIC_MIN = 5
BRANCH = 8
MAX_DEPTH = 6
SUMMARY_TOP = 10
RELATED_TOP = 3
# An entity on more than this share of the bank's observations names nothing.
UBIQUITOUS_SHARE = 0.33
# Two seed entities sharing more than this share of their rows (Jaccard) are one subject.
SEED_OVERLAP = 0.5
# A row with no seed entity joins a group only if the group carries this share of its entity weight.
SHARE_TO_JOIN = 0.25
# What fits no topic in a folder; split by month, then ISO week, once it outgrows LEAF_MAX.
MISC_NAME = "misc"
# The one topic file of a bank too small to split.
LONE_NAME = "all"
INDEX = "index.md"
# OKF reserves index.md and log.md: no topic may take those names.
_RESERVED = frozenset({"index", "log"})
OKF_VERSION = "0.2"
OKF_TYPE = "Memory Topic"

# Speaker roles the extractor attaches to almost everything.
_ROLE_ENTITIES = {"user", "agent", "assistant"}
# PR/issue numbers, hashes, uuids, tenant/pod ids, and namespaced labels (knowledge:decision).
_ID_LIKE = re.compile(r"#\d|^(pr|issue|gh)[\s#-]*\d+$|^\d+$|(?=[0-9a-f]*\d)\b[0-9a-f]{7,}\b|:|\d+\.\d+\.\d+\.\d+")


@dataclass
class TreeObservation:
    id: str
    text: str
    proof_count: int
    entities: list[str]
    occurred_start: datetime | None = None
    occurred_end: datetime | None = None
    mentioned_at: datetime | None = None
    updated_at: datetime | None = None
    tags: list[str] = field(default_factory=list)


@dataclass
class TreeFile:
    path: str
    name: str
    # "index" (a folder's overview, OKF's reserved index.md) or "topic" (one topic, every
    # observation in it).
    kind: Literal["index", "topic"]
    title: str
    observation_count: int
    about: list[str]
    # Paths of related topic files elsewhere in the tree.
    related: list[str]
    # The observations the file lists, in the order it lists them.
    observations: list[TreeObservation]
    # The same file as markdown, for grep and for mounting as a filesystem.
    content: str


@dataclass
class TreeFolder:
    path: str
    name: str
    title: str
    observation_count: int
    folders: list["TreeFolder"] = field(default_factory=list)
    files: list[TreeFile] = field(default_factory=list)


@dataclass
class _Node:
    members: np.ndarray  # indices into the observation list
    # Grouped by entity (a topic, or the rest of one), so it links to related topics; a calendar
    # misc file is not. (Each node used to keep its dense centroid, one float per entity in the
    # bank: thousands of nodes over a 200k-entity vocabulary ran a large bank out of memory, #7029.)
    clustered: bool
    children: list["_Node"] = field(default_factory=list)
    top_entities: list[str] = field(default_factory=list)
    slug: str = ""
    path: str = ""
    # The entity the group was seeded from: its path segment, since it moves only if the
    # group itself does (the most distinctive entities can swap order on a small change).
    seed: str = ""
    # The folder's ``other``: rows that fit none of its topics.
    rest: bool = False


def _useful(name: str) -> bool:
    low = name.strip().lower()
    return bool(low) and low not in _ROLE_ENTITIES and not _ID_LIKE.search(low)


def _slug(text: str) -> str:
    """Letters, digits and combining marks of any script, lowercased and joined by dashes
    (北京 and हिन्दी stay whole: an ASCII-only slug turned every non-Latin name into topic,
    topic-2, ..., and treating combining marks as separators split Devanagari apart)."""
    kept = "".join(c if unicodedata.category(c)[0] in "LNM" else "-" for c in text.lower())
    return re.sub(r"-+", "-", kept)[:40].strip("-") or "topic"


@dataclass
class _Features:
    """Sparse TF-IDF over entities, one row per observation, rows L2-normalised."""

    rows: np.ndarray
    cols: np.ndarray
    vals: np.ndarray
    vocab: list[str]
    n: int

    def subset(self, members: np.ndarray) -> "_Features":
        keep = np.isin(self.rows, members)
        remap = np.full(self.n, -1, dtype=np.int64)
        remap[members] = np.arange(len(members))
        return _Features(remap[self.rows[keep]], self.cols[keep], self.vals[keep], self.vocab, len(members))

    def partition(self, labels: np.ndarray) -> dict[int, "_Features"]:
        """``subset(np.flatnonzero(labels == c))`` for every label ``c`` at once, in one pass: a
        subset per child scanned the whole group once per child, and a rest has thousands."""
        sizes = np.bincount(labels)
        by_label = np.argsort(labels, kind="stable")
        # Each row's position among the rows sharing its label.
        local = np.empty(self.n, dtype=np.int64)
        local[by_label] = np.arange(self.n) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        entry_labels = labels[self.rows]
        entries = np.argsort(entry_labels, kind="stable")
        bounds = np.searchsorted(entry_labels[entries], np.arange(len(sizes) + 1))
        parts: dict[int, _Features] = {}
        for c in np.flatnonzero(sizes):
            mine = entries[bounds[c] : bounds[c + 1]]
            parts[int(c)] = _Features(
                local[self.rows[mine]], self.cols[mine], self.vals[mine], self.vocab, int(sizes[c])
            )
        return parts

    def reweighted(self) -> "_Features":
        """Re-weight by rarity *inside this group*, so what the whole group shares (the
        reason it is a group) stops gluing it together and the split follows what differs."""
        df = np.bincount(self.cols, minlength=len(self.vocab))
        vals = self.vals * np.log(self.n / np.maximum(df[self.cols], 1))
        norms = np.sqrt(np.bincount(self.rows, weights=vals**2, minlength=self.n))
        vals = vals / np.where(norms == 0, 1, norms)[self.rows]
        return _Features(self.rows, self.cols, vals, self.vocab, self.n)


@dataclass
class _BankFeatures:
    feats: _Features
    # Vocabulary indices of each observation's entities (the rows of ``feats``, unweighted).
    obs_cols: list[list[int]]


def _build_features(observations: list[TreeObservation]) -> _BankFeatures:
    n = len(observations)
    per_obs = [sorted({e for e in o.entities if _useful(e)}) for o in observations]
    df = Counter(e for ents in per_obs for e in ents)
    vocab = sorted(e for e, c in df.items() if c >= 2 and c <= UBIQUITOUS_SHARE * n)
    index = {e: i for i, e in enumerate(vocab)}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    obs_cols: list[list[int]] = []
    for i, ents in enumerate(per_obs):
        cs = [index[e] for e in ents if e in index]
        obs_cols.append(cs)
        if not cs:
            continue
        weights = np.array([math.log(n / df[vocab[c]]) for c in cs])
        weights /= np.linalg.norm(weights)
        rows.extend([i] * len(cs))
        cols.extend(cs)
        vals.extend(weights.tolist())
    return _BankFeatures(
        _Features(np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64), np.array(vals), vocab, n),
        obs_cols,
    )


def _seed_entities(feats: _Features, k: int, exclude: frozenset[int], min_rows: int) -> list[int]:
    """Up to ``k`` entities to start the groups from: the strongest entities in the group (by
    their summed weight, so an entity on nearly every row counts for little), skipping any that
    mostly co-occurs with one already chosen. Ties go to the name, so the choice depends only on
    counts, which a few observations more or less barely move. (Random k-means++ seeding re-rolled
    every group as soon as one row was added, removed or reordered: ~3% of a real bank's
    observations kept their file across a 1% change. Greedy coverage seeding stopped at one
    seed when one entity sat on most rows, leaving a 497-observation file.)"""
    mass = np.bincount(feats.cols, weights=feats.vals, minlength=len(feats.vocab))
    # Each entity's rows, as one slice of the positive entries sorted by entity: a mask over every
    # entry per candidate made this quadratic in the size of the group.
    positive = feats.vals > 0
    by_col = np.argsort(feats.cols[positive], kind="stable")
    rows_by_col = feats.rows[positive][by_col]
    starts = np.searchsorted(feats.cols[positive][by_col], np.arange(len(feats.vocab) + 1))
    df = np.diff(starts)
    # Which chosen seeds sit on each row, so a candidate is only compared with the seeds it
    # shares a row with (a seed sharing none has Jaccard 0): comparing it with every chosen seed
    # was quadratic in a rest, which takes every small subject at once.
    seeds_on: dict[int, list[int]] = {}
    size_of: dict[int, int] = {}
    chosen: list[int] = []
    candidates = [c for c in np.flatnonzero(df >= min_rows) if int(c) not in exclude]
    for c in sorted(candidates, key=lambda c: (-round(mass[c], 9), feats.vocab[c])):
        rows = set(rows_by_col[starts[c] : starts[c + 1]].tolist())
        shared = Counter(o for r in rows for o in seeds_on.get(r, ()))
        if any(n / (len(rows) + size_of[o] - n) > SEED_OVERLAP for o, n in shared.items()):
            continue
        size_of[int(c)] = len(rows)
        for r in rows:
            seeds_on.setdefault(r, []).append(int(c))
        chosen.append(int(c))
        if len(chosen) == k:
            break
    return chosen


def _best_group(n: int, rows: np.ndarray, score: np.ndarray, group: np.ndarray, min_score: float) -> np.ndarray:
    """Per row, the group with the highest score at or over ``min_score``, ties to the lowest group
    (what argmax over a dense (n, k) score matrix picks); -1 for a row with none. Sparse: the dense
    matrix had a column per group, and a rest's groups number in the thousands."""
    keep = score >= min_score
    rows, score, group = rows[keep], score[keep], group[keep]
    order = np.lexsort((group, -score, rows))
    rows, group = rows[order], group[order]
    first = np.ones(len(rows), dtype=bool)
    first[1:] = rows[1:] != rows[:-1]
    best = np.full(n, -1, dtype=np.int64)
    best[rows[first]] = group[first]
    return best


def _assign(feats: _Features, seeds: list[int]) -> np.ndarray:
    """A label per row: ``c`` for the group grown from ``seeds[c]``, ``len(seeds)`` for the rest.

    A row goes to the seed entity it weighs most. A row carrying no seed joins the group that
    shares the largest part of its entity weight (counting entities at least two of the group's
    rows carry), if that part is at least ``SHARE_TO_JOIN``; otherwise it goes to the rest, the
    folder's ``other``. (Placing it by similarity to the group's mean put it next to the nearest
    group however far: median similarity 0.03, so a fact about deleting a document's request
    history landed in a topic about CLAUDE.md system stories.) No k-means rounds after this:
    each round let a small change in the bank ripple through every group."""
    k = len(seeds)
    vocab_size = len(feats.vocab)
    seed_of = np.full(vocab_size, -1, dtype=np.int64)
    seed_of[seeds] = np.arange(k)
    group = seed_of[feats.cols]
    on_seed = (group >= 0) & (feats.vals > 0)
    best = _best_group(feats.n, feats.rows[on_seed], feats.vals[on_seed], group[on_seed], 0.0)
    labels = np.where(best >= 0, best, k)
    loose = labels == k
    if loose.any() and not loose.all():
        # Entities each seeded group carries on at least two rows, as sorted (group, entity) keys.
        placed = ~loose[feats.rows]
        keys, counts = np.unique(labels[feats.rows[placed]] * vocab_size + feats.cols[placed], return_counts=True)
        carried = keys[counts >= 2]
        carried_col, carried_group = carried % vocab_size, carried // vocab_size
        by_col = np.argsort(carried_col, kind="stable")
        carried_col, carried_group = carried_col[by_col], carried_group[by_col]
        # Each loose row's entries, once per group carrying that entity.
        entry = np.flatnonzero(loose[feats.rows])
        lo = np.searchsorted(carried_col, feats.cols[entry], side="left")
        hi = np.searchsorted(carried_col, feats.cols[entry], side="right")
        fan = hi - lo
        entry = np.repeat(entry, fan)
        groups = carried_group[np.repeat(lo, fan) + np.arange(fan.sum()) - np.repeat(np.cumsum(fan) - fan, fan)]
        # The weight each loose row shares with each group, summed in entry order like the
        # dense bincount was, so the shares come out bit for bit the same.
        pair, inverse = np.unique(feats.rows[entry] * k + groups, return_inverse=True)
        shared = np.bincount(inverse, weights=feats.vals[entry], minlength=len(pair))
        total = np.bincount(feats.rows, weights=feats.vals, minlength=feats.n)
        pair_rows = pair // k
        part = shared / np.where(total[pair_rows] == 0, 1, total[pair_rows])
        joined = _best_group(feats.n, pair_rows, part, pair % k, SHARE_TO_JOIN)
        labels[loose] = np.where(joined[loose] >= 0, joined[loose], k)
    return labels


class BuildStopped(Exception):
    """The caller set the build's stop flag: nobody is waiting for this tree any more."""


def _check_stop(stop: threading.Event | None) -> None:
    # A build runs in a thread, which task cancellation cannot interrupt: an abandoned request
    # would otherwise keep a core and its memory busy until the tree is done (#7029).
    if stop is not None and stop.is_set():
        raise BuildStopped


def _split(
    sub: _Features,
    members: np.ndarray,
    depth: int,
    ancestors: frozenset[int] = frozenset(),
    leftovers: bool = False,
    stop: threading.Event | None = None,
) -> _Node:
    """Split ``members`` (observation indices), whose features are ``sub`` (one row per member, in
    order). Each child gets its slice of ``sub``: slicing the whole bank's features at every node
    cost a scan of the bank per node."""
    _check_stop(stop)
    node = _Node(members=members, clustered=True)
    # ``leftovers``: this is a folder's rest. It is split even when it fits one file, and around a
    # single subject: misc is for what has no name, so a subject in it is worth a file of its own.
    min_rows = SMALL_TOPIC_MIN if leftovers else LEAF_MIN
    if (len(members) <= LEAF_MAX and not leftovers) or depth >= MAX_DEPTH:
        return node
    # Ask for BRANCH groups and let the data decide how many survive: seeding stops when
    # every row already sits on a centre, and groups under the minimum go to the rest.
    # (Sizing k as ceil(n / LEAF_MAX) asked a 160-observation bank with four unrelated
    # subjects for 2 groups, so files mixed subjects that share no entity.)
    # Not for a rest: its rows share nothing that made them a group, so an entity on all of them
    # is a subject, not the group's reason (re-weighting zeroed a rest made of one subject).
    local = sub if leftovers else sub.reweighted()
    # An ancestor's seed is what this whole group is about: seeding on it again only peels
    # the group into memlake/memlake/... folders.
    # A rest takes every small subject at once: capped at BRANCH, the subjects past the cap went to
    # the rest's own rest and were re-seeded there, so one row more or less re-dealt them all.
    seeds = _seed_entities(local, len(local.vocab) if leftovers else BRANCH, ancestors, min_rows)
    if len(seeds) < (1 if leftovers else 2):
        return node
    labels = _assign(local, seeds)
    rest = len(seeds)
    # Rows that only carry what the whole group shares are about the folder, not one topic.
    blank = np.bincount(local.rows, weights=local.vals, minlength=sub.n) == 0
    labels[blank] = rest
    # A group too small to stand alone goes to the rest too, rather than into whichever group
    # is nearest (the rest itself is never folded away: it is the folder's ``other``).
    sizes = np.bincount(labels, minlength=rest + 1)
    labels[np.isin(labels, [c for c in range(rest) if sizes[c] < min_rows])] = rest
    kept = np.unique(labels)
    # A rest that is one subject entirely becomes that subject's topic.
    if len(kept) < 2 and not (leftovers and kept[0] != rest):
        return node
    node.children = []
    parts = sub.partition(labels)
    for c in kept:
        own = frozenset([seeds[c]]) if c < rest else frozenset()
        # The rest is re-split with the small-topic minimum; a topic, even one found among
        # leftovers, is split like any other.
        child = _split(parts[c], members[labels == c], depth + 1, ancestors | own, leftovers=c == rest, stop=stop)
        child.seed = local.vocab[seeds[c]] if c < rest else ""
        child.rest = c == rest
        if child.rest and child.children:
            # The rest split into real topics: they sit beside the folder's other topics, and
            # only what still fits none stays in the folder's single other.md (a split rest
            # used to become an other/ folder holding its own other.md, other/other/other.md).
            node.children.extend(child.children)
        else:
            node.children.append(child)
    return node


@dataclass
class _EntityCounts:
    """How many of a folder's observations carry each entity, counted once for all its children
    (recounting the parent per child was quadratic in a folder's number of topics)."""

    df: Counter[int]
    n: int

    @classmethod
    def of(cls, members: np.ndarray | list[int], obs_cols: list[list[int]]) -> "_EntityCounts":
        return cls(Counter(c for i in members for c in obs_cols[i]), len(members))


def _distinctive(
    members: np.ndarray | list[int],
    parent: _EntityCounts,
    obs_cols: list[list[int]],
    vocab: list[str],
    taken: frozenset[str] = frozenset(),
) -> list[str]:
    """Up to five entities common in ``members`` but rarer in ``parent``, most distinctive first."""
    parent_df = parent.df
    df = Counter(c for i in members for c in obs_cols[i])
    n, parent_n = len(members), parent.n
    scored = sorted(
        ((df[c] / n) * math.log((df[c] / n) / (parent_df[c] / parent_n)), vocab[c])
        for c in df
        if df[c] >= 2 and vocab[c] not in taken
    )
    return [name for score, name in reversed(scored) if score > 0][:5]


def _name_children(
    node: _Node, obs_cols: list[list[int]], vocab: list[str], taken: frozenset[str] = frozenset()
) -> None:
    """Name each child after the entities that are common in it but rarer in its parent.

    ``taken`` are the names its ancestors already use, so a child never repeats its parent."""
    used: set[str] = set()
    parent = _EntityCounts.of(node.members, obs_cols)
    for child in node.children:
        child.top_entities = _distinctive(child.members, parent, obs_cols, vocab, taken)
        if not child.top_entities and not child.rest:
            # Nothing sets it apart from its parent (a bank small enough for one topic file):
            # title it after its most common entities (its path stays LONE_NAME).
            df = Counter(c for i in child.members for c in obs_cols[i])
            common = sorted(((-df[c], vocab[c]) for c in df if df[c] >= 2 and vocab[c] not in taken))
            child.top_entities = [name for _, name in common[:5]]
        if child.rest:
            slug = MISC_NAME
        elif child.seed:
            slug = _slug(child.seed)
        else:
            # Only a bank small enough for one topic file has an unseeded topic. A fixed name
            # keeps its path when a subject is added (naming it after its first entities
            # renamed the file, and moved every observation, each time one tied in).
            slug = LONE_NAME
        if not child.rest and (slug in _RESERVED or slug == MISC_NAME or slug.startswith(f"{MISC_NAME}-")):
            # A topic named index would overwrite the folder's index.md; misc-* would read as leftovers.
            slug = f"{slug}-topic"
        base, i = slug, 2
        while slug in used:
            slug, i = f"{base}-{i}", i + 1
        used.add(slug)
        child.slug = slug
        child.path = posixpath.join(node.path, slug)
        _name_children(child, obs_cols, vocab, taken | set(child.top_entities[:2]))


def _in_zone(o: TreeObservation, tz: tzinfo) -> TreeObservation:
    """``o`` with every date in ``tz``; a naive one is read as UTC, a placeholder as unknown."""

    def conv(d: datetime | None) -> datetime | None:
        d = finite_utc(d)
        return d.astimezone(tz) if d else None

    return replace(
        o,
        occurred_start=conv(o.occurred_start),
        occurred_end=conv(o.occurred_end),
        mentioned_at=conv(o.mentioned_at),
        updated_at=conv(o.updated_at),
    )


def _leaves(node: _Node) -> list[_Node]:
    return [node] if not node.children else [leaf for c in node.children for leaf in _leaves(c)]


def _stamp(d: datetime | None) -> str:
    """Date and time in the bank's zone (``build_observation_tree`` converts every date up front),
    the way observation notes write them (#6441). (A day alone was off by one: a fact "on the
    18th" in UTC+2 is stored as 22:00 on the 17th, so the line said the 17th while the note in
    the same text said 2026-09-18 07:46.)"""
    return d.strftime("%Y-%m-%d %H:%M") if d else ""


def _shown(o: TreeObservation) -> datetime | None:
    return o.occurred_start or o.occurred_end or o.mentioned_at


def _when(o: TreeObservation) -> str:
    """When it happened if known, else when it was mentioned."""
    start, end = _stamp(o.occurred_start), _stamp(o.occurred_end)
    if start and end and start != end:
        return f"{start}..{end}"
    return start or end or _stamp(o.mentioned_at)


def _line(o: TreeObservation) -> str:
    text = " ".join(o.text.split())
    meta = [m for m in (_when(o), f"{o.proof_count} source{'' if o.proof_count == 1 else 's'}") if m]
    return f"- {text} ({' · '.join(meta)})"


def _file_path(node: _Node) -> str:
    # The root is always a folder, even with no topics (an empty bank), so its overview is index.md.
    return node.path + ".md" if node.path and not node.children else posixpath.join(node.path, INDEX)


def _title(node: _Node) -> str:
    return " · ".join(node.top_entities[:2]) or node.slug


def _ranked(node: _Node, observations: list[TreeObservation]) -> list[TreeObservation]:
    return [
        observations[i]
        for i in sorted(node.members, key=lambda i: (-observations[i].proof_count, observations[i].text))
    ]


def _link(source: _Node, target: _Node) -> str:
    """A link relative to the file it sits in (./x.md, ../y/z.md), so the bundle works wherever it is
    mounted or unpacked: an absolute /x.md resolves against the host's root, not the bundle's."""
    # Anchored at "/" so relpath does not ask the OS for the working directory on every link.
    rel = posixpath.relpath("/" + _file_path(target), "/" + posixpath.dirname(_file_path(source)))
    return rel if rel.startswith("../") else "./" + rel


def _latest(node: _Node, observations: list[TreeObservation]) -> datetime | None:
    stamps = [d for i in node.members if (d := observations[i].updated_at or observations[i].mentioned_at)]
    return max(stamps) if stamps else None


def _frontmatter(node: _Node, observations: list[TreeObservation], title: str) -> list[str]:
    """OKF frontmatter. Strings are JSON-quoted, which YAML reads as-is. The timestamps are the
    newest observation's, not the request's, so the same bank gives the same bundle."""
    about = node.top_entities
    description = f"{len(node.members)} observations" + (f" about {', '.join(about[:3])}." if about else ".")
    lines = [
        "---",
        f"type: {OKF_TYPE}",
        f"title: {json.dumps(title, ensure_ascii=False)}",
        f"description: {json.dumps(description, ensure_ascii=False)}",
        f"tags: {json.dumps(about, ensure_ascii=False)}",
    ]
    latest = _latest(node, observations)
    if latest:
        at = latest.astimezone(UTC).isoformat()
        lines += [f"timestamp: {at}", "generated:", f"  by: hindsight/{__version__}", f"  at: {at}"]
    return [*lines, "---", ""]


def _render_topic(node: _Node, observations: list[TreeObservation], related: list[_Node], zone: str) -> TreeFile:
    title = _title(node)
    ranked = _ranked(node, observations)
    lines = [
        *_frontmatter(node, observations, title),
        f"# {title}",
        "",
        f"{len(ranked)} observations. Times are {zone}.",
    ]
    if node.top_entities:
        lines += ["", "**About:** " + ", ".join(node.top_entities)]
    if related:
        lines += ["", "**Related:** " + ", ".join(f"[{r.path}]({_link(node, r)})" for r in related)]
    lines += ["", "## Observations", ""] + [_line(o) for o in ranked]
    return TreeFile(
        path=_file_path(node),
        name=posixpath.basename(_file_path(node)),
        kind="topic",
        title=title,
        observation_count=len(ranked),
        about=node.top_entities,
        related=[_file_path(r) for r in related],
        observations=ranked,
        content="\n".join(lines) + "\n",
    )


def _render(
    node: _Node,
    observations: list[TreeObservation],
    related: dict[str, list[_Node]],
    title: str,
    zone: str,
) -> TreeFolder:
    ranked = _ranked(node, observations)
    folder = TreeFolder(path=node.path, name=node.slug, title=title, observation_count=len(ranked))
    children = sorted(node.children, key=lambda c: -len(c.members))
    # OKF's index.md carries no frontmatter, except the root's okf_version.
    lines = ["---", f'okf_version: "{OKF_VERSION}"', "---", ""] if not node.path else []
    lines += [f"# {title}", "", f"{len(ranked)} observations in {len(children)} topics."]
    if node.top_entities:
        lines += ["", "**About:** " + ", ".join(node.top_entities)]
    lines += ["", "## Topics", ""]
    for c in children:
        about = f"; about {', '.join(c.top_entities[:3])}" if c.top_entities else ""
        lines.append(f"* [{_title(c)}]({_link(node, c)}) - {len(c.members)} observations{about}")
    lines += ["", "## Best supported", ""] + [_line(o) for o in ranked[:SUMMARY_TOP]]
    folder.files.append(
        TreeFile(
            path=_file_path(node),
            name=INDEX,
            kind="index",
            title=title,
            observation_count=len(ranked),
            about=node.top_entities,
            related=[],
            observations=ranked[:SUMMARY_TOP],
            content="\n".join(lines) + "\n",
        )
    )
    for c in children:
        if c.children:
            folder.folders.append(_render(c, observations, related, _title(c), zone))
        else:
            folder.files.append(_render_topic(c, observations, related.get(c.path, []), zone))
    return folder


def _calendar_buckets(ids: list[int], observations: list[TreeObservation]) -> dict[str, list[int]]:
    """One bucket per month, and a month over LEAF_MAX per ISO week; no further. (Year first, to
    spare quiet months a file of one or two rows, was tried and dropped: a year flipped from one
    file to twelve whenever it crossed LEAF_MAX, and 100 of 519 rows moved on a 1% change.)"""
    by_month: dict[str, list[int]] = {}
    for i in ids:
        d = _shown(observations[i])
        by_month.setdefault(d.strftime("%Y-%m") if d else "undated", []).append(i)
    buckets: dict[str, list[int]] = {}
    for month, group in by_month.items():
        if len(group) <= LEAF_MAX or month == "undated":
            buckets[month] = group
            continue
        for i in group:
            d = _shown(observations[i])
            buckets.setdefault(d.strftime("%G-w%V") if d else "undated", []).append(i)
    return buckets


def _split_misc(node: _Node, observations: list[TreeObservation], obs_cols: list[list[int]], vocab: list[str]) -> None:
    """Split every misc file over LEAF_MAX by calendar (see ``_calendar_buckets``). Calendar
    buckets, not misc-1/misc-2: an observation's date never changes, so it never moves file.
    Each bucket is titled after what sets it apart from the folder: they all used to carry the
    folder's misc title, so an index listed twenty files under one name."""
    children: list[_Node] = []
    parent: _EntityCounts | None = None
    for child in node.children:
        if child.rest and not child.children and len(child.members) > LEAF_MAX:
            parent = parent or _EntityCounts.of(node.members, obs_cols)
            buckets = _calendar_buckets([int(i) for i in child.members], observations)
            for key in sorted(buckets):
                ids = buckets[key]
                about = _distinctive(ids, parent, obs_cols, vocab)
                slug = f"{MISC_NAME}-{key}"
                children.append(
                    _Node(
                        members=np.array(ids),
                        clustered=False,
                        top_entities=about,
                        slug=slug,
                        path=posixpath.join(node.path, slug),
                        rest=True,
                    )
                )
        else:
            _split_misc(child, observations, obs_cols, vocab)
            children.append(child)
    node.children = children


def build_observation_tree(
    observations: list[TreeObservation],
    bank_title: str = "Memories",
    tz: tzinfo = UTC,
    stop: threading.Event | None = None,
) -> TreeFolder:
    """Lay ``observations`` out as a tree. Deterministic: the same input gives the same tree.

    Dates are shown, and calendar files named, in ``tz``, the bank's zone: an observation's
    text writes local time, so its line and its month file do too (#6441).

    Rebuilt on every call (a stored tree would need one per tag scope), so stability comes from
    the build itself: no randomness, groups seeded from entity counts, paths named after the
    seed entity. A small change to the bank leaves most observations in their file.

    Raises ``BuildStopped`` once ``stop`` is set.
    """
    # One canonical order, so the tree depends on which observations there are, not on the
    # order the store returned them in.
    observations = sorted((_in_zone(o, tz) for o in observations), key=lambda o: o.id)
    bank = _build_features(observations)
    feats, obs_cols = bank.feats, bank.obs_cols
    with_features = np.array([i for i, cs in enumerate(obs_cols) if cs], dtype=np.int64)
    without = [i for i, cs in enumerate(obs_cols) if not cs]
    root = _Node(members=np.arange(len(observations)), clustered=False)
    if len(with_features):
        clustered = _split(feats.subset(with_features), with_features, 0, stop=stop)
        root.children = clustered.children or [clustered]
    _name_children(root, obs_cols, feats.vocab)
    if without:
        rest = next((c for c in root.children if c.rest and not c.children), None)
        if rest:  # one other.md at the root, not two
            rest.members = np.concatenate([rest.members, np.array(without)])
        else:
            root.children.append(
                _Node(members=np.array(without), clustered=False, slug=MISC_NAME, path=MISC_NAME, rest=True)
            )

    _split_misc(root, observations, obs_cols, feats.vocab)
    leaves = [leaf for leaf in _leaves(root) if leaf.clustered and leaf is not root]
    return _render(root, observations, _related(feats, leaves, stop), bank_title, str(tz))


def _related(feats: _Features, leaves: list[_Node], stop: threading.Event | None = None) -> dict[str, list[_Node]]:
    """Each topic's most similar topics in other folders, by the cosine of their centroids.

    Sparse: each topic is compared only with the topics sharing one of its entities. (The dense
    leaves x vocabulary matrix and its product were gigabytes on a large bank, #7029.)"""
    related: dict[str, list[_Node]] = {}
    if len(leaves) < 2:
        return related
    # Every leaf's centroid at once, as (leaf, entity, weight) entries: the normalised sum of its
    # observations' rows.
    leaf_label = np.full(feats.n, -1, dtype=np.int64)
    for i, leaf in enumerate(leaves):
        leaf_label[leaf.members] = i
    on_leaf = leaf_label[feats.rows] >= 0
    vocab_size = len(feats.vocab)
    keys, inverse = np.unique(leaf_label[feats.rows[on_leaf]] * vocab_size + feats.cols[on_leaf], return_inverse=True)
    weight = np.bincount(inverse, weights=feats.vals[on_leaf], minlength=len(keys))
    leaf_of, col = keys // vocab_size, keys % vocab_size
    norms = np.sqrt(np.bincount(leaf_of, weights=weight**2, minlength=len(leaves)))
    weight = weight / np.where(norms == 0, 1, norms)[leaf_of]
    # The same entries sorted by entity, to find every leaf sharing one of a leaf's entities.
    own = np.searchsorted(leaf_of, np.arange(len(leaves) + 1))
    by_col = np.argsort(col, kind="stable")
    col_leaf, col_sorted, col_weight = leaf_of[by_col], col[by_col], weight[by_col]
    # Siblings are already listed in the parent's summary; link across branches instead.
    folders = [posixpath.dirname(leaf.path) for leaf in leaves]
    folder_of = np.unique(folders, return_inverse=True)[1]
    for i, leaf in enumerate(leaves):
        _check_stop(stop)
        cols, vals = col[own[i] : own[i + 1]], weight[own[i] : own[i + 1]]
        lo = np.searchsorted(col_sorted, cols, side="left")
        fan = np.searchsorted(col_sorted, cols, side="right") - lo
        entry = np.repeat(lo, fan) + np.arange(fan.sum()) - np.repeat(np.cumsum(fan) - fan, fan)
        sims = np.bincount(col_leaf[entry], weights=col_weight[entry] * np.repeat(vals, fan), minlength=len(leaves))
        candidates = np.flatnonzero((sims > 0) & (folder_of != folder_of[i]))
        if len(candidates) > RELATED_TOP:
            # The top few only: sorting every leaf sharing a common entity, per leaf, was quadratic.
            # Everything tied with the last one kept stays in, so ties go to the lower leaf below
            # rather than to whichever argpartition happened to keep: the tree is deterministic.
            cut = np.partition(sims[candidates], len(candidates) - RELATED_TOP)[len(candidates) - RELATED_TOP]
            candidates = candidates[sims[candidates] >= cut]
        ranked = candidates[np.lexsort((candidates, -sims[candidates]))][:RELATED_TOP]
        related[leaf.path] = [leaves[j] for j in ranked]
    return related


def iter_files(folder: TreeFolder) -> Iterator[TreeFile]:
    yield from folder.files
    for sub in folder.folders:
        yield from iter_files(sub)
