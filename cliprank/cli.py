"""Command line: cliprank run | render | eval-prepare | eval | serve."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _progress_printer():
    last = {"stage": None, "pct": -10}

    def show(stage: str, frac: float | None) -> None:
        pct = -1 if frac is None else int(frac * 100)
        if stage != last["stage"]:
            print(f"[{stage}]", flush=True)
            last.update(stage=stage, pct=-10)
        if pct >= last["pct"] + 10:
            print(f"  {pct}%", flush=True)
            last["pct"] = pct

    return show


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cliprank", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    from cliprank.candidates import MAX_CLIP_S, MIN_CLIP_S
    from cliprank.pipeline import SCORERS
    from cliprank.render import LAYOUTS

    p = sub.add_parser("run", help="find and cut the best clips from a YouTube link or a video file")
    p.add_argument("source", help="YouTube link or id, or a path to a local video file")
    p.add_argument("--top", type=int, default=5, help="how many clips (default 5)")
    p.add_argument("--layout", choices=LAYOUTS, default="blur")
    p.add_argument("--scorer", choices=SCORERS, default="auto",
                   help="auto = replay heatmap when the video has one, else the rule scorer")
    p.add_argument("--min", dest="min_s", type=float, default=MIN_CLIP_S, help="shortest clip, seconds")
    p.add_argument("--max", dest="max_s", type=float, default=MAX_CLIP_S, help="longest clip, seconds")
    p.add_argument("--keep-intro", action="store_true", help="allow clips from the first 10%% / 60 s")
    p.add_argument("--model", help="Whisper model (default: small for English, large-v3-turbo otherwise)")
    p.add_argument("--language", help="skip language detection, e.g. en or hi")
    p.add_argument("--max-height", type=int, default=1080, help="download quality cap")
    p.add_argument("--out", type=Path, default=Path("runs"), help="runs folder (default ./runs)")

    r = sub.add_parser("render", help="re-render clips after editing titles or times in clips.json")
    r.add_argument("clips_json", type=Path)
    r.add_argument("--layout", choices=LAYOUTS)

    ep = sub.add_parser("eval-prepare", help="download and transcribe the evaluation videos")
    ep.add_argument("--file", type=Path, default=Path("data/eval/videos.txt"))

    ev = sub.add_parser("eval", help="compare scorers against the replay heatmaps")
    ev.add_argument("--root", type=Path, default=Path("data/eval"))
    ev.add_argument("--seed", type=int, default=0)

    sv = sub.add_parser("serve", help="local web page: paste a link, download clips")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--out", type=Path, default=Path("runs"))

    args = parser.parse_args(argv)

    if args.cmd == "run":
        from cliprank.pipeline import Settings, run, summary
        settings = Settings(top=args.top, layout=args.layout, scorer=args.scorer, min_s=args.min_s,
                            max_s=args.max_s, skip_intro=not args.keep_intro, model=args.model,
                            language=args.language, max_height=args.max_height)
        try:
            result = run(args.source, args.out, settings, _progress_printer())
        except (ValueError, RuntimeError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(summary(result))
        print(f"clips in {args.out / result['source']['id'] / 'clips'}")
    elif args.cmd == "render":
        from cliprank.pipeline import rerender, summary
        print(summary(rerender(args.clips_json, args.layout, _progress_printer())))
    elif args.cmd == "eval-prepare":
        from cliprank.evaluate import prepare, read_video_list
        prepare(read_video_list(args.file))
    elif args.cmd == "eval":
        from cliprank.evaluate import main as eval_main
        return eval_main(args.root, args.seed)
    elif args.cmd == "serve":
        from cliprank.web import serve
        serve(args.out, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
