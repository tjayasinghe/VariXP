"""Command line: ``varixp report 203551385701760``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="varixp", description="Time-resolved spectroscopy with Gaia DR4 epoch XP spectra."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    report = commands.add_parser("report", help="fit a star and write figures and a report")
    report.add_argument("source_id")
    report.add_argument("--period", type=float, help="days (default: from the DR4 catalogue)")
    report.add_argument(
        "--epoch", type=float, help="time of phase zero, days (default: deepest minimum)"
    )
    report.add_argument(
        "--from", dest="origin", default="auto", help="auto, archive, bulk or a local file"
    )
    report.add_argument("--out", type=Path, default=Path("."), help="output folder")
    report.add_argument("--no-animation", action="store_true")
    report.add_argument(
        "--smooth",
        nargs="?",
        const="auto",
        metavar="DAYS",
        help="for stars without a period: smooth change, on a timescale chosen from the data",
    )
    report.add_argument(
        "--ignore-dpac-masks", action="store_true", help="keep samples that DPAC masked"
    )

    period = commands.add_parser("period", help="search for periods in brightness and colour")
    period.add_argument("source_id")
    period.add_argument("--from", dest="origin", default="auto")
    period.add_argument("--out", type=Path, default=Path("."))

    parameters = commands.add_parser(
        "parameters", help="temperature, extinction, radius and luminosity"
    )
    parameters.add_argument("source_id")
    parameters.add_argument("--from", dest="origin", default="auto")
    parameters.add_argument("--out", type=Path, default=Path("."))
    parameters.add_argument(
        "--cycle", action="store_true", help="also follow them through the catalogue period"
    )
    parameters.add_argument(
        "--extinction",
        nargs=2,
        type=float,
        metavar=("A0", "ERROR"),
        help="known extinction in magnitudes (default: from the 3D dust map)",
    )

    parameters.add_argument("--no-dust-map", action="store_true", help="let the spectrum decide")

    binary = commands.add_parser("binary", help="both stars of an eclipsing binary")
    binary.add_argument("source_id")
    binary.add_argument("--from", dest="origin", default="auto")
    binary.add_argument("--out", type=Path, default=Path("."))
    binary.add_argument(
        "--double-period", action="store_true", help="use twice the period in the DR4 catalogue"
    )
    binary.add_argument(
        "--extinction",
        nargs=2,
        type=float,
        metavar=("A0", "ERROR"),
        help="known extinction in magnitudes (default: from the 3D dust map)",
    )

    binary.add_argument("--no-dust-map", action="store_true", help="let the spectrum decide")

    dust = commands.add_parser("dust-map", help="show or download the 3D dust map")
    dust.add_argument(
        "--download",
        nargs="?",
        const="",
        metavar="FILE",
        help="get it now (421 MB from GitHub), or read a copy of data_v3.fits.gz that you have",
    )

    calibration = commands.add_parser("calibration", help="show, set or download the ESA file")
    calibration.add_argument("--set", dest="path", type=Path)
    calibration.add_argument("--download", action="store_true", help="1.9 GB from ESA")
    return parser


def run(args: argparse.Namespace) -> None:
    import varixp as vx

    if args.command == "calibration":
        if args.path:
            vx.set_calibration(args.path)
        elif args.download:
            vx.download_calibration()
        print(vx.find_calibration())
        return
    if args.command == "dust-map":
        if args.download is not None:
            vx.download_dust_map(*filter(None, [args.download]))
        path = vx.sed.dustmap.dust_map_path()
        if not path.is_file():
            raise FileNotFoundError(
                "no dust map yet. The first fit that needs it downloads it (421 MB), or run "
                "`varixp dust-map --download` now"
            )
        print(path)
        return
    star = vx.load(
        args.source_id,
        source=args.origin,
        dpac_masks=not getattr(args, "ignore_dpac_masks", False),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"gaia_dr4_{star.source_id}"
    if args.command == "period":
        result = star.periodogram()
        vx.plot.save(vx.plot.plot_periodogram(result), f"{stem}_periodogram.png")
        print(f"Best period: {1 / result.best_frequency:.6f} d")
        for frequency, why in result.aliases:
            print(f"  check {1 / frequency:.6f} d: {why}")
        return
    if args.command == "parameters":
        found = star.parameters(extinction=_extinction(args))
        print(found)
        figure = vx.plot.plot_parameters(found, star.esa_parameters)
        print(vx.plot.save(figure, f"{stem}_parameters.png"))
        if args.cycle:
            cycle = star.fit().parameters(found)
            print(cycle)
            print(vx.plot.save(vx.plot.plot_cycle(cycle), f"{stem}_cycle.png"))
        return
    if args.command == "binary":
        basis = star.timebasis()
        if not isinstance(basis, vx.Eclipses):
            raise ValueError(f"DR4 does not list Gaia DR4 {star.source_id} as an eclipsing binary")
        pair = star.fit(basis.doubled() if args.double_period else basis).binary_parameters(
            extinction=_extinction(args)
        )
        print(pair)
        print(vx.plot.save(vx.plot.plot_binary(pair), f"{stem}_binary.png"))
        return
    basis = star.periodic(args.period, args.epoch) if args.period else None
    if args.smooth:
        basis = vx.Smooth(args.smooth if args.smooth == "auto" else float(args.smooth))
    result = star.fit(basis)
    print(result.verdict)
    result.dashboard(f"{stem}.png")
    print(result.report(f"{stem}.html", animation=not args.no_animation))


def _extinction(args: argparse.Namespace) -> tuple[float, float] | str | None:
    if args.extinction:
        return tuple(args.extinction)
    return None if args.no_dust_map else "map"


def main(argv: list[str] | None = None) -> int:
    import matplotlib

    args = build_parser().parse_args(argv)
    matplotlib.use("Agg")  # figures go to files, so no window system is needed
    try:
        run(args)
    except (LookupError, ValueError, OSError) as error:
        print(f"varixp: {error}", file=sys.stderr)
        return 1
    return 0
