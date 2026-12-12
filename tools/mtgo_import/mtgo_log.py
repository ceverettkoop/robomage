#!/usr/bin/env python3
"""MTGO client logs into per-game files (README.md beside this file).

  mtgo_log.py list  LOG                        one line per game
  mtgo_log.py split LOG --out DIR [--game ID]  one anonymized game file per game
  mtgo_log.py show  GAMEFILE [--messages] [--no-events]
  mtgo_log.py leaks LOG GAMEFILE...            no account name or login id of LOG in the files
  mtgo_log.py dat   LOG DATFILE...             a Match_GameLog .dat's lines vs LOG's 0x1103 lines

`list` and `split` name cards from the log's own lines, then from Scryfall (cached under
.cache/mtgo/; `--offline` uses the cache only).
"""

import argparse
import difflib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import anonymize  # noqa: E402
import cards  # noqa: E402
import gamefile  # noqa: E402
import logfile as lf  # noqa: E402


def _session(args):
    scry = cards.ScryfallNames(online=not args.offline, log=lambda m: print(m, file=sys.stderr))
    return gamefile.Session(args.log, scryfall=scry), scry


def _built(session, games):
    for g in games:
        yield g, gamefile.build_game(session, g)


def cmd_list(args):
    session, scry = _session(args)
    for g, (header, records) in _built(session, session.games):
        print(gamefile.summary(header, records))
    scry.save()
    return 0


def game_file_name(header):
    return "mtgo_%d_m%d_g%d.jsonl" % (header["game_id"], header["match_id"], header["game_number"])


def cmd_split(args):
    session, scry = _session(args)
    games = session.games
    if args.game:
        games = [g for g in games if g.game_id in set(args.game)]
        if not games:
            print("no game %s in %s" % (args.game, args.log), file=sys.stderr)
            return 1
    status = 0
    labels = session.leak_labels()
    for g, (header, records) in _built(session, games):
        path = os.path.join(args.out, args.name if args.name and len(games) == 1 else game_file_name(header))
        gamefile.write_game(path, header, records)
        hits = _leaks(path, labels)
        print("%s  %s%s" % (path, gamefile.summary(header, records),
                            "  LEAKS: %d" % len(hits) if hits else ""))
        if hits:
            status = 1
            for what, where in hits[:20]:
                print("  leak: %s at %s" % (what, where), file=sys.stderr)
    scry.save()
    return status


def cmd_show(args):
    header, records = gamefile.read_game(args.gamefile)
    for line in gamefile.show_lines(header, records, messages=args.messages, events=not args.no_events):
        print(line)
    return 0


def _leaks(path, labels):
    header, records = gamefile.read_game(path)
    strings, blobs = gamefile.game_strings_and_blobs(header, records)
    return anonymize.find_leaks(strings, blobs, labels[0], labels[1])


def cmd_leaks(args):
    session = gamefile.Session(args.log)
    labels = session.leak_labels()
    status = 0
    for path in args.gamefile:
        hits = _leaks(path, labels)
        print("%s: %s (%d account names, %d login ids checked)" % (
            path, "clean" if not hits else "%d LEAKS" % len(hits), len(labels[0]), len(labels[1])))
        for what, where in hits:
            print("  %s at %s" % (what, where))
        status |= bool(hits)
    return status


def cmd_dat(args):
    session = gamefile.Session(args.log)
    status = 0
    for path in args.datfile:
        dat = lf.read_dat(path)
        token = dat["match_token"]
        log_lines = []
        for rec in session.records:
            for msg in lf.record_messages(rec):
                if msg.match_token == token and msg.opcode == lf.OP_LOG_LINE:
                    log_lines.append((msg.game_id, lf.log_line_text(msg.data)))
        dat_lines = [t for _, _, t in dat["entries"]]
        games = []
        for gid, _ in log_lines:
            if gid not in games:
                games.append(gid)
        print("%s: .dat version %d kind %d, %d entries (%d trailing bytes); log: %d lines over %d games of the match" % (
            os.path.basename(path), dat["version"], dat["kind"], len(dat_lines), dat["trailing_bytes"],
            len(log_lines), len(games)))
        log_texts = [t for _, t in log_lines]
        if log_texts == dat_lines:
            print("  identical: every .dat line equals the log's 0x1103 line at the same position")
            continue
        status = 1
        # The differing lines, anonymized.
        sm = difflib.SequenceMatcher(a=dat_lines, b=log_texts, autojunk=False)
        same = 0
        for op, a0, a1, b0, b1 in sm.get_opcodes():
            if op == "equal":
                same += a1 - a0
                continue
            for i in range(a0, a1):
                print("  only in .dat  [%d]: %s" % (i, session.anon.text(dat_lines[i])))
            for i in range(b0, b1):
                print("  only in log   [%d] game %d: %s" % (i, log_lines[i][0], session.anon.text(log_texts[i])))
        print("  %d lines equal and in the same order" % same)
    return status


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list", help="one line per game")
    p.add_argument("log")
    p.add_argument("--offline", action="store_true", help="no Scryfall requests (the cache and the log only)")
    p.set_defaults(fn=cmd_list)
    p = sub.add_parser("split", help="one anonymized game file per game")
    p.add_argument("log")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--game", type=int, action="append", help="only this game id (repeatable)")
    p.add_argument("--name", help="the file name, when one game is written")
    p.add_argument("--offline", action="store_true", help="no Scryfall requests (the cache and the log only)")
    p.set_defaults(fn=cmd_split)
    p = sub.add_parser("show", help="a game file as text")
    p.add_argument("gamefile")
    p.add_argument("--messages", action="store_true", help="list the raw messages too")
    p.add_argument("--no-events", action="store_true", help="leave out the client's events and sends")
    p.set_defaults(fn=cmd_show)
    p = sub.add_parser("leaks", help="check game files hold no account name or login id of the log")
    p.add_argument("log")
    p.add_argument("gamefile", nargs="+")
    p.set_defaults(fn=cmd_leaks)
    p = sub.add_parser("dat", help="compare a Match_GameLog .dat with the log's text lines")
    p.add_argument("log")
    p.add_argument("datfile", nargs="+")
    p.set_defaults(fn=cmd_dat)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
