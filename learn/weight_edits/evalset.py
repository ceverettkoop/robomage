"""The hold2 evaluation set: recorded decisions every later task scores the network on, kept as references
(episode file, step) with their labels, never as network states.

Subsets:

- ``cast``: priority decisions with a cast row: every one offering a class card's or a shift card's cast
  row, every one where the opponent controls a stack object, and for every other card up to ``QUOTA``
  decisions offering it (the files are taken in a seeded order, so which decisions fill a quota is fixed);
- ``shift``: per shift card, decisions where the card is on any token (``tok_card``), at most ``SHIFT_CAP``
  per card, sampled with a fixed seed; ``shift_card`` names the card a row was sampled for;
- ``general``: ``GENERAL_N`` decisions sampled uniformly from every decision with a menu of two or more rows
  outside sideboarding.

Splits are by match (the episode's engine seed and decision log; the game when those are missing): a
match whose key hashes to 0 mod 5 is held out (``test``), the rest ``fit``.

Stored under ``lab.OUT``: ``evalset.pt`` (the decision table, its labels, the subsets, the scan's
tallies) and ``evalset_inputs.pt`` (the set's decisions' token arrays packed from their episode files: a
cache the loader rebuilds from the references when it is missing or belongs to another set).

    import evalset
    for b in evalset.batches("cast", split="test", batch_size=64):
        out = net(*b.inputs)                    # E.INPUTS order, torch tensors
        b.rows["target"], b.rows["kind"], b.ctx["moment"], b.split, b.index

Build: ``learn/.venv/bin/python learn/weight_edits/evalset.py`` (scan, label, pack, self-check)."""
import collections
import hashlib
import multiprocessing as mp
import os
import sys
import time
import zlib

import numpy as np
import torch

import lab
import rules
from lab import E

SET_PATH = os.path.join(lab.OUT, "evalset.pt")
INPUTS_PATH = os.path.join(lab.OUT, "evalset_inputs.pt")
SCAN_FILES = 8000            # the newest self-play episodes scanned
SCAN_SEED = 7                # their order (which decisions fill a card's quota)
SAMPLE_SEED = 11             # the shift and general samples
QUOTA = 400
SHIFT_CAP = 3000
GENERAL_N = 20000
HELD_OUT_MOD = 5
CHUNK = 128
WORKERS = 12
SPLITS = ("fit", "test")
SUBSETS = ("cast", "shift", "general")
CTX_FIELDS = ("step", "active", "priority", "mandatory", "stack", "priority_decision", "moment", "opp_stack", "draw",
              "activated",
              "enters_uncast", "ambush", "draw_unread")
CONDITIONS = ("opp_stack", "draw", "activated", "enters_uncast", "ambush", "draw_unread")
ROW_FIELDS = ("category", "card", "cast", "target", "kind")
# A packed featurization's arrays and the offsets each is sliced by.
PACK_ARRAYS = (("tok_type", "tok_off"), ("num_index", "num_off"), ("num_value", "num_off"), ("cat", "cat_off"),
               ("card", "card_off"), ("ability", "ab_off"), ("rel", "rel_off"))
SHIFT_IDS = np.array([lab.CARD_ID[n] for n in lab.EDIT["embedding_shift"]], np.int64)


def main():
    t0 = time.time()
    build()
    selfcheck()
    print("EVALSET DONE %.0fs" % (time.time() - t0), flush=True)


# ── splits and eligibility ───────────────────────────────────────────────────────────────────

def match_key(attrs):
    """The match's identity: its engine seed and decision log, else the game's."""
    if attrs.get("engine_seed") is not None and attrs.get("rmlog"):
        return "%s:%s" % (attrs["engine_seed"], os.path.basename(str(attrs["rmlog"])))
    return "%s:%s:%s" % (attrs.get("game_engine_seed"), attrs.get("game"), attrs.get("game_seed"))


def split_of(attrs):
    """0 fit, 1 test (held out)."""
    return int(zlib.crc32(match_key(attrs).encode()) % HELD_OUT_MOD == 0)


def eligible_steps(ep):
    """Every decision outside sideboarding with a menu of two or more rows."""
    return np.array([d for d in range(ep.steps) if not ep.sideboarding[d] and ep.menu_size(d) >= 2], np.int64)


def labelled_chunks(ep, steps):
    """(steps, x, ctx, rows) per chunk of `steps`, labelled by ``rules.label_batch``."""
    for i in range(0, len(steps), CHUNK):
        part = steps[i:i + CHUNK]
        x = E.expand([(ep, int(d)) for d in part])
        ctx, rows = rules.label_batch(x, ep.sideboarding[part])
        yield part, x, ctx, rows


def read_matching(path):
    """The episode at `path`, or None when it was written with another spec."""
    ep = E.read_episode(path)
    return ep if ep.spec_hash == lab.tables.spec.hash else None


# ── pass 1: scan ─────────────────────────────────────────────────────────────────────────────

def scan_file(path):
    """What the selection needs of one episode: its split, eligible steps, each cast decision's cast cards
    and whether it is always kept, the steps on which each shift card is on a token, and tallies of the
    moments and exemption conditions over its priority decisions."""
    ep = read_matching(path)
    if ep is None:
        return None
    steps = eligible_steps(ep)
    out = {"split": split_of(ep.attrs), "steps": steps, "cast_steps": [], "cast_cards": [], "always": [],
           "shift": [[] for _ in SHIFT_IDS], "moments": np.zeros(len(rules.MOMENTS), np.int64),
           "conditions": np.zeros(len(CONDITIONS), np.int64), "priority": 0}
    for part, x, ctx, rows in labelled_chunks(ep, steps):
        pri = ctx["priority_decision"]
        out["priority"] += int(pri.sum())
        out["moments"] += np.bincount(ctx["moment"][pri], minlength=len(rules.MOMENTS))
        for k, name in enumerate(CONDITIONS):
            out["conditions"][k] += int((ctx[name] & pri).sum())
        cast = rows["cast"] & pri[:, None]
        special = cast & (rules.CLASS | rules.SHIFT)[rules.card_index(rows["card"])]
        for j in np.nonzero(cast.any(1))[0]:
            out["cast_steps"].append(int(part[j]))
            out["cast_cards"].append(np.unique(rows["card"][j][cast[j]]))
            out["always"].append(bool(special[j].any() or ctx["opp_stack"][j]))
        on_token = x["tok_card"][:, :, :, None] == SHIFT_IDS            # [B, N, K, S]
        on_token = (on_token & x["tok_mask"][:, :, None, None]).any((1, 2))
        for s in range(len(SHIFT_IDS)):
            out["shift"][s] += part[on_token[:, s]].tolist()
    return out


def select(files, scans, rng):
    """The subsets as {name: sorted [(file index, step)]} plus ``shift_card`` ({(file, step): [card ids]}),
    and the cast offers per card among all scanned decisions and among the cast subset."""
    count = collections.Counter()
    scanned_offers = collections.Counter()
    cast = []
    for fi, s in enumerate(scans):
        if s is None:
            continue
        for step, cards, always in zip(s["cast_steps"], s["cast_cards"], s["always"]):
            scanned_offers.update(cards.tolist())
            if always or any(count[c] < QUOTA for c in cards.tolist()):
                cast.append((fi, step))
                count.update(cards.tolist())
    shift_card = collections.defaultdict(list)
    for si, cid in enumerate(SHIFT_IDS.tolist()):
        refs = [(fi, d) for fi, s in enumerate(scans) if s is not None for d in s["shift"][si]]
        if len(refs) > SHIFT_CAP:
            refs = [refs[i] for i in sorted(rng.choice(len(refs), SHIFT_CAP, replace=False))]
        for r in refs:
            shift_card[r].append(cid)
    general = uniform_sample(scans, GENERAL_N, rng)
    subsets = {"cast": sorted(cast), "shift": sorted(shift_card), "general": sorted(general)}
    return subsets, dict(shift_card), count, scanned_offers


def uniform_sample(scans, n, rng):
    """`n` (file index, step) drawn uniformly without replacement from every scanned eligible decision."""
    sizes = np.array([0 if s is None else len(s["steps"]) for s in scans], np.int64)
    starts = np.concatenate([[0], np.cumsum(sizes)])
    picks = np.sort(rng.choice(int(starts[-1]), min(n, int(starts[-1])), replace=False))
    fis = np.searchsorted(starts, picks, side="right") - 1
    return [(int(fi), int(scans[fi]["steps"][p - starts[fi]])) for fi, p in zip(fis, picks)]


def tallies(scans):
    """Per split: priority decisions, their moments, and how often each exemption condition holds."""
    out = {}
    for sp, name in enumerate(SPLITS):
        mine = [s for s in scans if s is not None and s["split"] == sp]
        out[name] = {"files": len(mine), "decisions": int(sum(len(s["steps"]) for s in mine)),
                     "priority": int(sum(s["priority"] for s in mine)),
                     "moments": dict(zip(rules.MOMENTS, np.sum([s["moments"] for s in mine], 0).tolist())),
                     "conditions": dict(zip(CONDITIONS, np.sum([s["conditions"] for s in mine], 0).tolist()))}
    return out


# ── pass 2: label and pack ───────────────────────────────────────────────────────────────────

def label_file(job):
    """The labels of one episode's chosen steps and their packed featurization (``pack_pieces``)."""
    path, steps = job
    ep = read_matching(path)
    steps = np.asarray(steps, np.int64)
    ctx_out = {k: [] for k in CTX_FIELDS}
    rows_out = {k: [] for k in ROW_FIELDS}
    menu = []
    for part, x, ctx, rows in labelled_chunks(ep, steps):
        for k in CTX_FIELDS:
            ctx_out[k].append(ctx[k])
        a = rows["mask"].sum(1)
        menu.append(a)
        keep = rows["mask"]
        for k in ROW_FIELDS:
            rows_out[k].append(rows[k][keep])
    return ({k: np.concatenate(v) for k, v in ctx_out.items()}, {k: np.concatenate(v) for k, v in rows_out.items()},
            np.concatenate(menu), ep.seat[steps].astype(np.int8), pack_pieces(ep.seat_feat, steps))


def pack_pieces(feat, steps):
    """The token arrays of `steps` of a featurization, concatenated, with each step's length per offset."""
    arrays = {}
    lengths = {}
    for name, off_name in PACK_ARRAYS:
        off = getattr(feat, off_name)
        arrays[name] = np.concatenate([getattr(feat, name)[off[d]:off[d + 1]] for d in steps])
        lengths[off_name] = (off[steps + 1] - off[steps]).astype(np.int64)
    return arrays, lengths


class Pack:
    """The set's decisions' token arrays in one featurization that ``E.expand`` reads like an episode's:
    decision ``i`` of the set is step ``i`` here."""

    def __init__(self, arrays, offsets, dims, widths, menu_type):
        self.seat_feat = collections.namedtuple("PackedFeaturization", list(arrays) + list(offsets))(
            **arrays, **offsets)
        self.dims, self.widths, self.menu_type = tuple(dims), np.asarray(widths), int(menu_type)
        self.name = "evalset"

    @staticmethod
    def join(pieces, dims, widths, menu_type):
        arrays = {name: np.concatenate([p[0][name] for p in pieces]) for name, _ in PACK_ARRAYS}
        offsets = {}
        for _, off_name in PACK_ARRAYS:
            n = np.concatenate([p[1][off_name] for p in pieces])
            offsets[off_name] = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
        return Pack(arrays, offsets, dims, widths, menu_type)

    def state(self):
        f = self.seat_feat
        return {"arrays": {n: getattr(f, n) for n, _ in PACK_ARRAYS},
                "offsets": {o: getattr(f, o) for o in dict.fromkeys(o for _, o in PACK_ARRAYS)},
                "dims": self.dims, "widths": self.widths, "menu_type": self.menu_type}


def build(scan_files=SCAN_FILES):
    """Scan, select, label and pack; writes ``SET_PATH`` and ``INPUTS_PATH``."""
    os.makedirs(lab.OUT, exist_ok=True)
    t0 = time.time()
    files = lab.recent_files(scan_files, seed=SCAN_SEED, last=scan_files)
    print("scanning %d episodes with %d workers" % (len(files), WORKERS), flush=True)
    ctx_mp = mp.get_context("fork")
    with ctx_mp.Pool(WORKERS) as pool:
        scans = []
        for i, s in enumerate(pool.imap(scan_file, files, chunksize=4)):
            scans.append(s)
            if i % 1000 == 0:
                print("  scanned %d  %.0fs" % (i, time.time() - t0), flush=True)
        t_scan = time.time() - t0
        rng = np.random.RandomState(SAMPLE_SEED)
        subsets, shift_card, cast_count, scanned_offers = select(files, scans, rng)
        refs = sorted(set().union(*subsets.values()))
        by_file = collections.defaultdict(list)
        for fi, d in refs:
            by_file[fi].append(d)
        jobs = [(files[fi], by_file[fi]) for fi in sorted(by_file)]
        print("selected %d decisions (%s) from %d files; labelling  %.0fs" % (
            len(refs), ", ".join("%s %d" % (k, len(v)) for k, v in subsets.items()), len(jobs), time.time() - t0),
            flush=True)
        labelled = pool.map(label_file, jobs, chunksize=4)
    t_label = time.time() - t0 - t_scan
    index = {r: i for i, r in enumerate(refs)}
    table = {"file": np.array([r[0] for r in refs], np.int32), "episode_step": np.array([r[1] for r in refs], np.int32)}
    split_by_file = np.array([-1 if s is None else s["split"] for s in scans], np.int8)
    table["split"] = split_by_file[table["file"]]
    table["seat"] = np.concatenate([res[3] for res in labelled])
    for k in CTX_FIELDS:
        table[k] = np.concatenate([res[0][k] for res in labelled])
    menu = np.concatenate([res[2] for res in labelled]).astype(np.int64)
    table["row_off"] = np.concatenate([[0], np.cumsum(menu)]).astype(np.int64)
    for k in ROW_FIELDS:
        table["row_" + k] = np.concatenate([res[1][k] for res in labelled])
    ep0 = read_matching(files[refs[0][0]])
    pack = Pack.join([res[4] for res in labelled], ep0.dims, ep0.widths, ep0.menu_type)
    shift_idx = {lab.VOCAB[c]: np.array(sorted(index[r] for r, cs in shift_card.items() if c in cs), np.int64)
                 for c in SHIFT_IDS.tolist()}
    data = {"files": files, "table": table, "split_names": SPLITS, "moments": rules.MOMENTS, "kinds": rules.KINDS,
            "subsets": {k: np.array([index[r] for r in v], np.int64) for k, v in subsets.items()},
            "shift_by_card": shift_idx, "tallies": tallies(scans),
            "cast_offers": dict(cast_count), "scanned_offers": dict(scanned_offers),
            "params": {"scan_files": scan_files, "scan_seed": SCAN_SEED, "sample_seed": SAMPLE_SEED, "quota": QUOTA,
                       "shift_cap": SHIFT_CAP, "general_n": GENERAL_N, "held_out_mod": HELD_OUT_MOD},
            "timing": {"scan_s": t_scan, "label_s": t_label}}
    data["digest"] = set_digest(data)
    torch.save(data, SET_PATH)
    torch.save({"digest": data["digest"], "pack": pack.state()}, INPUTS_PATH)
    print("wrote %s and %s  (scan %.0fs, label and pack %.0fs)" % (SET_PATH, INPUTS_PATH, t_scan, t_label), flush=True)
    report_build(data)
    return data


def set_digest(data):
    h = hashlib.sha256()
    h.update("\n".join(data["files"]).encode())
    h.update(data["table"]["file"].tobytes())
    h.update(data["table"]["episode_step"].tobytes())
    return h.hexdigest()[:16]


def report_build(data):
    t = data["table"]
    print("subset sizes (fit / test):", flush=True)
    for name, idx in data["subsets"].items():
        sp = t["split"][idx]
        print("  %-8s %6d  (%d / %d)" % (name, len(idx), int((sp == 0).sum()), int((sp == 1).sum())))
    for name, idx in data["shift_by_card"].items():
        print("  shift %-28s %5d" % (name, len(idx)))
    c = coverage(data)
    print("trained cards %d: cast offers in the cast subset >= 30: %d, 1-29: %d, none: %d (of the none, lands %d)"
          % (c["trained"], c["ge30"], c["lt30"], c["none"], c["none_lands"]), flush=True)


def coverage(data):
    """How many of the network's trained cards have cast offers in the cast subset."""
    net_seen = trained_cards()
    offers = data["cast_offers"]
    n = np.array([offers.get(c, 0) for c in net_seen])
    land = lab.card_type("Land")
    none = [c for c, k in zip(net_seen, n) if k == 0]
    return {"trained": len(net_seen), "ge30": int((n >= 30).sum()), "lt30": int(((n > 0) & (n < 30)).sum()),
            "none": int((n == 0).sum()), "none_lands": int(sum(bool(land[c]) for c in none)),
            "none_cards": [lab.VOCAB.get(c, str(c)) for c in none],
            "lt30_cards": [lab.VOCAB.get(c, str(c)) for c, k in zip(net_seen, n) if 0 < k < 30]}


def trained_cards():
    """The card ids the network trained an identity row for."""
    net, _ = lab.load_model()
    return torch.nonzero(net.cards.card_seen).squeeze(1).tolist()


# ── loader ───────────────────────────────────────────────────────────────────────────────────

class Batch:
    """One padded batch: ``inputs`` (torch tensors in ``E.INPUTS`` order) and ``t`` (the same by name);
    ``index`` [B] (decisions of the set), ``file`` [B] (paths), ``step`` (the episode step), ``seat``,
    ``split`` [B] (0 fit, 1 test); ``ctx`` {field: [B]} (``CTX_FIELDS``: ``lab.decode``'s ``step``, ``active``,
    ``priority`` (the priority holder, player-rel), ``mandatory``, ``stack``, and ``rules.label_batch``'s;
    ``moment`` indexes ``rules.MOMENTS``); ``rows``
    {``category``, ``card`` (-1 none / pad), ``cast``, ``target`` (float), ``kind`` (``rules.KINDS``),
    ``mask``}: [B, A] aligned with ``act_tok``; ``shift_card`` [B] (the card the decision was sampled for in
    the shift subset of one card, else -1)."""

    def __init__(self, x, data, idx, shift_card):
        self.t = {k: torch.from_numpy(np.ascontiguousarray(x[k])) for k in E.INPUTS}
        self.inputs = [self.t[k] for k in E.INPUTS]
        tab = data["table"]
        self.index = torch.from_numpy(idx)
        self.file = [data["files"][f] for f in tab["file"][idx]]
        self.step = torch.from_numpy(tab["episode_step"][idx].astype(np.int64))
        self.seat = torch.from_numpy(tab["seat"][idx].astype(np.int64))
        self.split = torch.from_numpy(tab["split"][idx].astype(np.int64))
        self.ctx = {k: torch.from_numpy(np.asarray(tab[k][idx])) for k in CTX_FIELDS}
        a = x["act_mask"].shape[1]
        b = len(idx)
        self.rows = {"mask": torch.from_numpy(x["act_mask"].copy())}
        fill = {"category": -1, "card": -1, "cast": False, "target": 0.0, "kind": rules.NONE}
        off = tab["row_off"]
        for k, v in fill.items():
            src = tab["row_" + k]
            out = np.full((b, a), v, src.dtype)
            for j, i in enumerate(idx):
                out[j, :off[i + 1] - off[i]] = src[off[i]:off[i + 1]]
            self.rows[k] = torch.from_numpy(out)
        self.shift_card = torch.full((b,), -1, dtype=torch.long) if shift_card is None else torch.from_numpy(shift_card)

    def __len__(self):
        return len(self.index)


class EvalSet:
    """The stored set and its packed inputs (loaded, or rebuilt from the references when missing)."""

    def __init__(self, path=SET_PATH, inputs_path=INPUTS_PATH):
        self.data = torch.load(path, map_location="cpu", weights_only=False)
        self.table = self.data["table"]
        self.files = self.data["files"]
        self.inputs_path = inputs_path
        self._pack = None

    @property
    def pack(self):
        if self._pack is None:
            self._pack = self._load_pack()
        return self._pack

    def _load_pack(self):
        if os.path.exists(self.inputs_path):
            blob = torch.load(self.inputs_path, map_location="cpu", weights_only=False)
            if blob["digest"] == self.data["digest"]:
                s = blob["pack"]
                return Pack(s["arrays"], s["offsets"], s["dims"], s["widths"], s["menu_type"])
        print("evalset: packing the inputs from the episode files", flush=True)
        by_file = collections.defaultdict(list)
        for i, (f, d) in enumerate(zip(self.table["file"], self.table["episode_step"])):
            by_file[int(f)].append(int(d))
        jobs = [(self.files[f], by_file[f]) for f in sorted(by_file)]
        with mp.get_context("fork").Pool(WORKERS) as pool:
            pieces = pool.map(pack_file, jobs, chunksize=4)
        ep0 = read_matching(self.files[int(self.table["file"][0])])
        pack = Pack.join(pieces, ep0.dims, ep0.widths, ep0.menu_type)
        torch.save({"digest": self.data["digest"], "pack": pack.state()}, self.inputs_path)
        return pack

    def indices(self, subset, split=None, card=None):
        """Decisions of a subset (sorted by file and step); `split` None / "all", "fit" or "test"; `card` (a
        shift card's name) narrows ``shift`` to that card's sample."""
        if subset == "shift" and card is not None:
            idx = self.data["shift_by_card"][card]
        else:
            idx = self.data["subsets"][subset]
        if split not in (None, "all"):
            idx = idx[self.table["split"][idx] == SPLITS.index(split)]
        return idx

    def batches(self, subset, split=None, batch_size=64, card=None, shuffle_seed=None, limit=None, indices=None):
        """Padded batches of a subset (or of the set's decisions `indices`): in file and step order, or a
        seeded shuffle; at most `limit` decisions."""
        idx = self.indices(subset, split, card) if indices is None else np.asarray(indices, np.int64)
        if shuffle_seed is not None:
            idx = idx[np.random.RandomState(shuffle_seed).permutation(len(idx))]
        if limit is not None:
            idx = idx[:limit]
        sc = None
        if subset == "shift" and card is not None:
            sc = np.full(len(idx), lab.CARD_ID[card], np.int64)
        pack = self.pack
        for i in range(0, len(idx), batch_size):
            part = idx[i:i + batch_size]
            x = E.expand([(pack, int(j)) for j in part])
            yield Batch(x, self.data, part, None if sc is None else sc[i:i + batch_size])

    def __len__(self):
        return len(self.table["file"])


def pack_file(job):
    path, steps = job
    return pack_pieces(read_matching(path).seat_feat, np.asarray(steps, np.int64))


_LOADED = {}


def load(path=SET_PATH):
    """The stored set (cached per process)."""
    if path not in _LOADED:
        _LOADED[path] = EvalSet(path)
    return _LOADED[path]


def batches(subset, split=None, batch_size=64, **kw):
    """``load().batches(...)``."""
    return load().batches(subset, split, batch_size, **kw)


# ── self-check ───────────────────────────────────────────────────────────────────────────────

def selfcheck(n=300, seed=5):
    """The loader against direct featurization: on `n` decisions drawn from every subset, (1) the labels
    ``rules.label_batch`` gives the loader's batch equal the stored ones, (2) the network's logits on the
    loader's batch equal those on each (file, step) featurized alone from its episode; then 20 random rows
    with a nonzero target, printed."""
    torch.set_num_threads(12)
    s = EvalSet()
    rng = np.random.RandomState(seed)
    pool_idx = np.unique(np.concatenate([s.data["subsets"][k] for k in SUBSETS]))
    idx = np.sort(rng.choice(pool_idx, min(n, len(pool_idx)), replace=False))
    net, _ = lab.load_model()
    worst, label_bad, done = 0.0, 0, 0
    for b in s.batches("cast", indices=idx, batch_size=50):
        x = {k: v.numpy() for k, v in b.t.items()}
        ctx, rows = rules.label_batch(x)
        m = rows["mask"]
        for k in ("category", "card", "cast", "target", "kind"):
            label_bad += int((rows[k][m] != b.rows[k].numpy()[m]).sum())
        for k in ("moment", "draw", "activated", "enters_uncast", "ambush", "priority_decision"):
            label_bad += int((ctx[k] != b.ctx[k].numpy()).sum())
        with torch.no_grad():
            lg = net(*b.inputs, aux=False)["logits"]
        for j in range(len(b)):
            ep = E.read_episode(b.file[j])
            xd = E.expand([(ep, int(b.step[j]))])
            with torch.no_grad():
                one = net(*[torch.from_numpy(xd[k]) for k in E.INPUTS], aux=False)["logits"][0]
            a = int(xd["act_mask"].sum())
            assert bool(b.rows["mask"][j, :a].all()) and int(b.rows["mask"][j].sum()) == a
            worst = max(worst, float((lg[j, :a] - one[:a]).abs().max()))
            done += 1
    print("SELFCHECK loader vs direct: %d decisions, max |logit diff| %.2e, label mismatches %d -> %s"
          % (done, worst, label_bad, "OK" if worst < 1e-3 and label_bad == 0 else "FAIL"), flush=True)
    t = s.table
    nz = np.nonzero(t["row_target"] != 0)[0]
    print("20 random rows with a nonzero target:")
    print_rows(t, nz[np.sort(rng.choice(len(nz), min(20, len(nz)), replace=False))])
    for k in range(len(rules.KINDS)):
        if k in (rules.NONE, rules.HOLD):
            continue
        of_kind = np.nonzero(t["row_kind"] == k)[0]
        if len(of_kind):
            print("up to 3 rows of kind %s:" % rules.KINDS[k])
            print_rows(t, of_kind[np.sort(rng.choice(len(of_kind), min(3, len(of_kind)), replace=False))])
    kinds = np.bincount(t["row_kind"], minlength=len(rules.KINDS))
    print("rows by rule kind (whole set):", dict(zip(rules.KINDS, kinds.tolist())), flush=True)
    return worst < 1e-3 and label_bad == 0


def print_rows(t, row_ids):
    """One line per stored row: its card, its decision's moment, step and stack, the target and the rule kind."""
    dec = np.searchsorted(t["row_off"], row_ids, side="right") - 1
    for i, row in zip(dec, row_ids):
        print("  %-30s %-22s step %-17s stack %d  target %+.0f  %s" % (
            lab.VOCAB[int(t["row_card"][row])], rules.MOMENTS[t["moment"][i]], lab.ENUMS["step"][t["step"][i]],
            t["stack"][i], t["row_target"][row], rules.KINDS[t["row_kind"][row]]))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selfcheck":
        selfcheck()
    else:
        main()
