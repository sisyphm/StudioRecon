"""Pi3 reconstruction entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path

def run_pi3_reconstruction(
    composite_path: Path,
    num_views: int = 4,
    device: str = "cuda",
    pi3_root: Path | None = None,
    save_gen3c: bool = True,
    gen3c_target_size: tuple[int, int] = (704, 1280),
    gen3c_trajectory: bool = True,
    gen3c_num_per_pair: int = 119,
    gen3c_circular_path: bool = False,
    eval_views: list[int] | None = None,
) -> object:
    from studiorecon.preprocessing.pi3.pipeline import run_pi3_reconstruction as _run_pi3_reconstruction

    return _run_pi3_reconstruction(
        composite_path=composite_path,
        num_views=num_views,
        device=device,
        pi3_root=pi3_root,
        save_gen3c=save_gen3c,
        gen3c_target_size=gen3c_target_size,
        gen3c_trajectory=gen3c_trajectory,
        gen3c_num_per_pair=gen3c_num_per_pair,
        gen3c_circular_path=gen3c_circular_path,
        eval_views=eval_views,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--composite-path", "--composite_path", type=Path, required=True)
    parser.add_argument("--num-views", "--num_views", dest="num_views", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pi3-root", "--pi3_root", dest="pi3_root", type=Path, default=None)
    parser.add_argument("--save-gen3c", "--save_gen3c", dest="save_gen3c", action="store_true", default=True)
    parser.add_argument("--no-gen3c", "--no_gen3c", dest="save_gen3c", action="store_false")
    parser.add_argument(
        "--gen3c-target-size",
        "--gen3c_target_size",
        dest="gen3c_target_size",
        type=int,
        nargs=2,
        default=[704, 1280],
    )
    parser.add_argument("--gen3c-trajectory", "--gen3c_trajectory", dest="gen3c_trajectory", action="store_true", default=True)
    parser.add_argument("--no-trajectory", "--no_trajectory", dest="gen3c_trajectory", action="store_false")
    parser.add_argument("--gen3c-num-per-pair", "--gen3c_num_per_pair", dest="gen3c_num_per_pair", type=int, default=119)
    parser.add_argument("--gen3c-circular-path", "--gen3c_circular_path", dest="gen3c_circular_path", action="store_true")
    parser.add_argument("--eval-views", "--eval_views", dest="eval_views", type=int, nargs="*", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_pi3_reconstruction(
        composite_path=args.composite_path,
        num_views=args.num_views,
        device=args.device,
        pi3_root=args.pi3_root,
        save_gen3c=args.save_gen3c,
        gen3c_target_size=tuple(args.gen3c_target_size),
        gen3c_trajectory=args.gen3c_trajectory,
        gen3c_num_per_pair=args.gen3c_num_per_pair,
        gen3c_circular_path=args.gen3c_circular_path,
        eval_views=args.eval_views,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
