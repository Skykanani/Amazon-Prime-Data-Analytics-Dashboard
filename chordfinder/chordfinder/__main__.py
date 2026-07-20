"""CLI: analyze a folder, run the practice server, build/eval the test set.

  python -m chordfinder analyze <folder> [--separate demucs] [--out DIR]
  python -m chordfinder serve <folder> [--port 8765]
  python -m chordfinder synth <out_dir>          # render ground-truth test set
  python -m chordfinder eval <songs_dir>         # score pipeline vs ground truth
"""

from __future__ import annotations

import argparse
import os
import sys


def main(argv=None):
    p = argparse.ArgumentParser(prog="chordfinder")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze")
    a.add_argument("folder")
    a.add_argument("--separate", choices=["hpss", "demucs"], default="hpss")
    a.add_argument("--out", default=None)

    s = sub.add_parser("serve")
    s.add_argument("folder")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--out", default=None)

    sy = sub.add_parser("synth")
    sy.add_argument("out_dir")

    e = sub.add_parser("eval")
    e.add_argument("songs_dir")
    e.add_argument("--report", default=None)

    args = p.parse_args(argv)

    if args.cmd == "analyze":
        from .analyze import analyze_folder
        out = args.out or os.path.join(args.folder, ".chordfinder")
        analyze_folder(args.folder, out, separate=args.separate)
    elif args.cmd == "serve":
        import uvicorn

        from .server import make_app
        out = args.out or os.path.join(args.folder, ".chordfinder")
        app = make_app(args.folder, out)
        print(f"Practice UI: http://127.0.0.1:{args.port}")
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    elif args.cmd == "synth":
        from .synthgt import build_all
        build_all(args.out_dir)
    elif args.cmd == "eval":
        from .evaluate import run_eval
        report = args.report or os.path.join(args.songs_dir, "eval_report.json")
        analysis_dir = os.path.join(args.songs_dir, ".chordfinder")
        run_eval(args.songs_dir, analysis_dir, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
