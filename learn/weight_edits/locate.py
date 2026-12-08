"""Which weights are associated with a card, a card category or a scenario: the starting point of a direct
weight edit (``docs/weight_map.md`` §9, "The toolset"; the library is ``wedit``).

    learn/.venv/bin/python learn/weight_edits/locate.py --card "Lightning Bolt" --menu CAST_SPELL
    learn/.venv/bin/python learn/weight_edits/locate.py --category "type:Creature+keyword:Flash" --menu CAST_SPELL
    learn/.venv/bin/python learn/weight_edits/locate.py --scenario "turn=opp,step=END_STEP,stack=empty"
        [--run runs/pointer-links-12h-2] [--net <checkpoint>] [--decisions 8000] [--seed 0]
        [--out runs/weight-edits/<run>] [--name <dir>] [--workers 16] [--threads 2] [--no-attention] [--reuse]

``--card`` (repeatable, several names each) and ``--category`` (repeatable; ``+`` joins terms that all hold,
``!`` negates one; ``select.category`` lists the terms) together give the card set (either side: or);
``--scenario`` the predicates every selected decision meets (``select.scenario``); ``--menu`` the row
categories (``CAST_SPELL|ACTIVATE_ABILITY``). A card set with a scenario selects the cards' rows at those
moments.

The run's recorded decisions are sampled (``--decisions``, enriched for the selection, split by match) and
the network (``--net``, default the run's final checkpoint) traced over them; the report
(``wedit.locate``: reads, embedding rows, pointer-head units, feed-forward units, attention heads, idle units)
is printed and written as ``locate.json`` and ``locate.md`` under ``<out>/locate/<name>``, beside the collected
states (``states.pt``, which ``--reuse`` reads back when the arguments match)."""
import argparse
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wedit


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--card", nargs="+", action="append", default=[], help="card names (repeatable)")
    ap.add_argument("--category", action="append", default=[], help="a category spec (repeatable)")
    ap.add_argument("--scenario", help="comma-separated scenario predicates")
    ap.add_argument("--menu", help="row categories, |-separated (CAST_SPELL, ACTIVATE_ABILITY, ...)")
    ap.add_argument("--run", default="runs/pointer-links-12h-2")
    ap.add_argument("--net", help="the network (default <run>/ckpt/rnad-final.pt)")
    ap.add_argument("--decisions", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pos-cap", type=int, default=20, help="selected decisions kept per episode file")
    ap.add_argument("--neg-cap", type=int, default=8, help="other decisions kept per episode file")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--no-attention", action="store_true", help="skip the attention measurement")
    ap.add_argument("--out", help="output directory (default runs/weight-edits/<run name>)")
    ap.add_argument("--name", help="report directory under <out>/locate (default from the selection)")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse the report directory's states.pt when it was collected with the same arguments")
    args = ap.parse_args()
    if not (args.card or args.category or args.scenario or args.menu):
        ap.error("give --card, --category, --scenario or --menu")
    out = args.out or os.path.join("runs/weight-edits", os.path.basename(os.path.normpath(args.run)))
    wedit.use_run(args.run, out=out, edit="")
    import torch
    import lab
    from wedit import collect, locate
    from wedit import select as S
    names = [n for group in args.card for n in group]
    sel = S.from_specs(names, args.category, args.scenario, args.menu)
    net_path = args.net or os.path.join(args.run, "ckpt", "rnad-final.pt")
    name = args.name or re.sub(r"[^a-z0-9]+", "-", sel.describe().lower()).strip("-")[:80]
    t0 = time.time()
    print("selection: %s\nnetwork: %s; sampling %d decisions" % (sel.describe(), net_path, args.decisions), flush=True)
    outdir = os.path.join(out, "locate", name)
    key = {"run": args.run, "net": net_path, "selection": sel.describe(), "decisions": args.decisions, "seed": args.seed,
           "pos_cap": args.pos_cap, "neg_cap": args.neg_cap, "workers": args.workers, "attention": not args.no_attention}
    cache = os.path.join(outdir, "states.pt")
    st = None
    if args.reuse and os.path.exists(cache):
        blob = torch.load(cache, weights_only=False)
        st = blob["states"] if blob.get("key") == key else None
        print("reusing %s" % cache if st is not None else "%s was collected with other arguments" % cache, flush=True)
    if st is None:
        st = collect.collect(net_path, sel, decisions=args.decisions, seed=args.seed, workers=args.workers,
                             threads=args.threads, pos_cap=args.pos_cap, neg_cap=args.neg_cap,
                             attention=not args.no_attention, log=lambda s: print(s, flush=True))
        os.makedirs(outdir, exist_ok=True)
        torch.save({"key": key, "states": st}, cache)
    torch.set_num_threads(max(1, args.workers * args.threads))
    net, _ = lab.load_model(net_path)
    rep = locate.locate(net, st, sel, net_path)
    rep["elapsed_s"] = round(time.time() - t0, 1)
    path = locate.write(rep, outdir)
    print(locate.markdown(rep))
    print("\nwrote %s (and locate.json)  %.0fs" % (path, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
