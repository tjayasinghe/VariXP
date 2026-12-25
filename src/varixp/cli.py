"""Command line: ``varixp report "IQ Per"``."""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

from . import __version__

EXAMPLES = """examples:
  varixp demo                                try it on a star that comes with VariXP
  varixp info "IQ Per"                       what Gaia knows about a star
  varixp report "IQ Per"                     figure and report of its change of colour
  varixp report 4285195248971297920 --smooth a star without a period
  varixp binary "IQ Per"                     both stars of an eclipsing binary
  varixp sensitivity 288832256435328         how large a change would have been found
  varixp explain 2020938380858128896         what may cause the change
  varixp batch stars.txt --parameters        many stars, one table
  varixp screen "IQ Per"                     which stars around it change colour

A star is a name, a Gaia DR4 number, "Gaia DR3 <number>" or a position in quotes,
such as "03:59:44.7 +48:09:04"."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="varixp",
        description="Time-resolved spectroscopy with Gaia DR4 epoch XP spectra.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"VariXP {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    # What several commands have in common.
    out = argparse.ArgumentParser(add_help=False)
    out.add_argument("--out", type=Path, default=Path("."), help="output folder (default: here)")
    out.add_argument(
        "--format", choices=("png", "pdf", "svg"), default="png", help="of figures (default: png)"
    )
    star = argparse.ArgumentParser(add_help=False)
    star.add_argument("star", nargs="+", help="name, Gaia number or position")
    star.add_argument(
        "--from",
        dest="origin",
        default="auto",
        metavar="SOURCE",
        help="auto (default), archive, bulk or a local file",
    )
    star.add_argument(
        "--ignore-dpac-masks", action="store_true", help="keep samples that ESA masked as outliers"
    )
    period, period_or_smooth = _pattern(smooth=False), _pattern(smooth=True)
    dust = argparse.ArgumentParser(add_help=False)
    dust.add_argument(
        "--extinction",
        nargs=2,
        type=float,
        metavar=("A0", "ERROR"),
        help="known extinction in magnitudes (default: from the 3D dust map)",
    )
    dust.add_argument("--no-dust-map", action="store_true", help="let the spectrum decide")

    def command(name: str, text: str, *parents):
        return commands.add_parser(name, help=text, description=text, parents=parents)

    command("demo", "analyse a star that comes with VariXP, without any download", out)
    command("info", "what Gaia knows about a star", star)

    report = command(
        "report", "fit a star and write a figure and a report", star, period_or_smooth, out
    )
    report.add_argument(
        "--parameters", action="store_true", help="also temperatures, radii and luminosities"
    )
    report.add_argument("--no-animation", action="store_true", help="leave out the film")
    report.add_argument(
        "--tables", action="store_true", help="also write the numbers, as ECSV tables"
    )

    command("period", "search for periods in brightness and colour", star, out)

    line = command("line", "strength of a spectral line through time", star, period, out)
    line.add_argument(
        "--line",
        dest="centre",
        default="H alpha",
        metavar="LINE",
        help='wavelength in nm, or a name such as "Ca II triplet" (default: H alpha)',
    )

    sensitivity = command(
        "sensitivity",
        "how large a change of colour would have been found",
        star,
        _pattern(smooth=True, default="any period"),
        out,
    )
    sensitivity.add_argument(
        "--periods",
        nargs=2,
        type=_positive,
        metavar=("SHORTEST", "LONGEST"),
        help="range in days, if you give no pattern (default: 2 hours to the length of the data)",
    )
    sensitivity.add_argument(
        "--level",
        type=float,
        default=95,
        metavar="PERCENT",
        help="share of the changes that must be found (default: 95)",
    )

    command(
        "explain",
        "possible causes of a change: temperature, size, dust, spots, hot light, a line",
        star,
        _pattern(smooth=True),
        dust,
        out,
    )

    parameters = command(
        "parameters", "temperature, extinction, radius and luminosity", star, period, dust, out
    )
    parameters.add_argument("--cycle", action="store_true", help="also follow them with phase")

    binary = command("binary", "both stars of an eclipsing binary", star, period, dust, out)
    binary.add_argument(
        "--duration",
        type=_positive,
        metavar="CYCLES",
        help="full width of an eclipse, with --period (default: found from the data)",
    )
    binary.add_argument(
        "--double-period", action="store_true", help="use twice the period in the DR4 catalogue"
    )

    batch = command("batch", "analyse many stars and write one table")
    batch.add_argument(
        "stars",
        nargs="+",
        help="a text file with one star per line, a table (CSV or ECSV) with a column source_id or "
        "name, or the stars themselves",
    )
    batch.add_argument("--out", type=Path, default=Path("results"), help="default: results")
    batch.add_argument(
        "--workers",
        type=int,
        default=4,
        help="processes, at most 12, or 6 with --parameters or --binary (default: 4)",
    )
    batch.add_argument("--parameters", action="store_true", help="also temperatures and radii")
    batch.add_argument("--binary", action="store_true", help="also both stars of each binary")
    batch.add_argument("--figures", action="store_true", help="also figures and reports")
    batch.add_argument(
        "--smooth", action="store_true", help="fit a smooth change where no period is known"
    )
    batch.add_argument("--refresh", action="store_true", help="do finished stars again")
    batch.add_argument("--from", dest="origin", default="auto", metavar="SOURCE")
    batch.add_argument("--ignore-dpac-masks", action="store_true")

    screen = command(
        "screen", "find stars that change colour, without a period: a patch of sky, a file, a list"
    )
    screen.add_argument(
        "where",
        nargs="+",
        help="a name, Gaia number or position: the stars around it, 130 MB to download. Or a file "
        "of epoch spectra with many stars, or a text file or table that lists stars",
    )
    screen.add_argument(
        "--radius", type=_positive, metavar="DEG", help="all stars within this distance instead"
    )
    screen.add_argument(
        "--limit",
        type=_positive,
        default=3.0,
        metavar="SCORE",
        help="score of a candidate, 3 for 1 in 1000 constant stars (default: 3)",
    )
    screen.add_argument("--no-check", action="store_true", help="do not ask the Gaia Archive")
    screen.add_argument("--workers", type=int, default=4, help="processes (default: 4)")
    screen.add_argument(
        "--most", type=_positive, default=1.0, metavar="GB", help="largest download (default: 1)"
    )
    screen.add_argument("--refresh", action="store_true", help="do finished blocks again")
    screen.add_argument("--from", dest="origin", default="auto", metavar="SOURCE")
    screen.add_argument("--out", type=Path, default=Path("."), help="output folder (default: here)")
    screen.add_argument("--format", choices=("png", "pdf", "svg"), default="png", help="of figures")

    calibration = command("calibration", "show, set or download ESA's calibration file")
    calibration.add_argument("--set", dest="path", type=Path, help="use this copy from now on")
    calibration.add_argument("--download", action="store_true", help="get it from ESA (1.9 GB)")

    dust_map = command("dust-map", "show or download the 3D dust map")
    dust_map.add_argument(
        "--download",
        nargs="?",
        const="",
        metavar="FILE",
        help="get it now (421 MB from GitHub), or read a copy of data_v3.fits.gz that you have",
    )
    return parser


def _pattern(smooth: bool, default="from the DR4 catalogue") -> argparse.ArgumentParser:
    """The options that say how the star changes."""
    parser = argparse.ArgumentParser(add_help=False)
    how = parser.add_mutually_exclusive_group()
    how.add_argument("--period", type=_positive, metavar="DAYS", help=f"default: {default}")
    if smooth:
        how.add_argument(
            "--smooth",
            nargs="?",
            const="auto",
            type=_timescale,
            metavar="DAYS",
            help="for stars without a period: smooth change, on a timescale chosen from the data",
        )
    parser.add_argument(
        "--epoch",
        type=float,
        metavar="DAYS",
        help="time of phase zero, for a binary the middle of an eclipse, BJD(TCB) - 2455197.5 "
        "(default: the deepest minimum)",
    )
    return parser


def _timescale(text: str) -> float | str:
    if text == "auto":
        return text
    try:
        float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a number of days. Put the star first"
        ) from None
    return _positive(text)


def _positive(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not value > 0:
        raise argparse.ArgumentTypeError(f"{text} is not above zero")
    if value > 1e6:  # a Gaia number is not a period
        raise argparse.ArgumentTypeError(f"{text} is too large. Put the star first")
    return value


# ------------------------------------------------------------------------------- the commands


def _calibration(args) -> None:
    import varixp as vx

    if args.path:
        vx.set_calibration(args.path)
    elif args.download:
        vx.download_calibration()
    print(vx.find_calibration())


def _dust_map(args) -> None:
    import varixp as vx

    if args.download is not None:
        vx.download_dust_map(*filter(None, [args.download]))
    path = vx.sed.dustmap.dust_map_path()
    if not path.is_file():
        raise FileNotFoundError(
            "no dust map yet. The first fit that needs it downloads it (421 MB), or run "
            "`varixp dust-map --download` now"
        )
    print(path)


def _demo(args) -> None:
    import varixp as vx

    star = vx.sample()
    print(f"{star.label}, an eclipsing binary, seen {star.n_transits} times by Gaia.\n")
    _write_report(star.fit(), args, tables=True)
    print('\nNow try your own star: varixp report "IQ Per"')


def _info(args) -> None:
    star = _load(args)
    known, lines = star.summary, [("Star", star.label)]
    if "ra" in known:
        lines.append(("Position", f"{known['ra']:.6f} {known['dec']:+.6f} deg (ICRS, 2017.5)"))
    if known.get("phot_g_mean_mag") is not None:
        colour = known.get("bp_rp")
        lines.append(
            ("Brightness", f"G = {known['phot_g_mean_mag']:.2f}")
            if colour is None
            else ("Brightness", f"G = {known['phot_g_mean_mag']:.2f}, BP - RP = {colour:.2f}")
        )
    if star.parallax:
        lines.append(("Parallax", "{:.3f} +/- {:.3f} mas".format(*star.parallax)))
    for row in star.variability:
        text = row["kind"] + (f" ({row['class']})" if row.get("class") else "")
        lines.append(("DR4 lists", text + (f", {row['period']:.7g} d" if row["period"] else "")))
    if not star.variability:
        lines.append(("DR4 lists", "nothing in the variability tables"))
    names = {"teff": "{:.0f} K", "radius": "{:.2f} Rsun", "luminosity": "{:.3g} Lsun"}
    esa = [
        form.format(star.esa_parameters[k]) for k, form in names.items() if k in star.esa_parameters
    ]
    if esa:
        lines.append(("ESA's values", ", ".join(esa)))
    lines.append(("Epoch spectra", f"{star.n_transits} transits"))
    print("\n".join(f"{name:<15}{text}" for name, text in lines))


def _report(args) -> None:
    star = _load(args)
    basis = _given_pattern(star, args)
    options = {"animation": not args.no_animation, "parameters": args.parameters}
    _write_report(star.fit(basis), args, args.tables, **options)


def _given_period(star, args):
    """The pattern of ``--period`` and ``--epoch``, or None for that of the catalogue."""
    return star.timebasis(args.period, args.epoch) if args.period else None


def _given_pattern(star, args):
    """The pattern of ``--smooth`` or ``--period``, or None if neither is given."""
    import varixp as vx

    return vx.Smooth(args.smooth) if args.smooth else _given_period(star, args)


def _write_report(result, args, tables: bool, **options) -> None:
    stem = _stem(args, result.source)
    print(result.verdict)
    print(f"\nFigure:  {_save(result.dashboard(), args, stem)}")
    print(f"Report:  {result.report(f'{stem}.html', **options)}")
    if tables:
        print(f"Tables:  {result.export(stem)[0].parent}")


def _period(args) -> None:
    star = _load(args)
    result = star.periodogram()
    if result.false_alarm > CONVINCING:
        print("No convincing period. The best of them:")
    period, name = 1 / result.best_frequency, " ".join(args.star)
    print(f"Best period: {period:.7g} d (false-alarm probability {result.false_alarm:.1g})")
    for frequency, why in result.aliases:
        print(f"  check {1 / frequency:.7g} d: {why}")
        if "probably the true one" in why:
            period = 1 / frequency
    if result.trend:
        print("Gaia saw less than two such cycles, so this may be a trend or an outburst instead.")
    listed = _listed_period(star)
    if listed:
        print(f"Gaia DR4 lists {listed:.7g} d, which VariXP uses if you give no other period.")
    print(f"\nFigure:  {_save(result, args, f'{_stem(args, star)}_periodogram')}")
    if result.false_alarm > CONVINCING:
        return
    candidates = [result.best_frequency, *(frequency for frequency, _ in result.aliases)]
    if result.trend:
        options = " --smooth"
    elif listed and any(abs(listed * f - 1) < SAME_PERIOD for f in candidates):
        options = ""
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            options = f" --period {star.refine_period(period)[0]:.9g}"
    print(f'Next:    varixp report "{name}"{options}')


def _listed_period(star) -> float | None:
    """The period in Gaia's own tables, if they can be reached and hold one."""
    try:
        return getattr(star.timebasis(), "period", None)
    except (LookupError, OSError):
        return None


def _line(args) -> None:
    star = _load(args)
    curve = star.line(args.centre, timebasis=_given_period(star, args))
    stem = f"{_stem(args, star)}_{curve.name.replace(' ', '_')}"
    print(f"{curve}\n\nFigure:  {_save(curve, args, stem)}\nTable:   {curve.save(f'{stem}.ecsv')}")


def _sensitivity(args) -> None:
    star = _load(args)
    result = star.sensitivity(
        _given_pattern(star, args), level=args.level / 100, periods=args.periods
    )
    stem = f"{_stem(args, star)}_sensitivity"
    print(f"{result}\n\nFigure:  {_save(result, args, stem)}")
    print(f"Table:   {result.save(f'{stem}.ecsv')}")


def _explain(args) -> None:
    from .sed.causes import check_pattern

    star = _load(args)
    result = star.fit(_given_pattern(star, args))
    check_pattern(result.fit)  # before the models are downloaded
    print(f"{result.verdict}\n")
    found = result.explain(star.parameters(extinction=_extinction(args)))
    stem = f"{_stem(args, star)}_causes"
    print(f"{found}\n\nFigure:  {_save(found, args, stem)}")
    print(f"Table:   {found.save(f'{stem}.ecsv')}")


def _parameters(args) -> None:
    star = _load(args)
    found = star.parameters(extinction=_extinction(args))
    print(found)
    figure = found.plot(esa=star.esa_parameters)
    print(f"\nFigure:  {_save(figure, args, f'{_stem(args, star)}_parameters')}")
    if args.cycle or args.period:
        cycle = star.fit(_given_period(star, args)).parameters(found)
        print(f"\n{cycle}\n\nFigure:  {_save(cycle, args, f'{_stem(args, star)}_cycle')}")


def _binary(args) -> None:
    import varixp as vx

    star = _load(args)
    if args.period:
        basis = star.eclipses(args.period, args.epoch, args.duration)
    else:
        try:
            basis = star.timebasis()
        except LookupError:
            basis = None
        if not isinstance(basis, vx.Eclipses):
            raise ValueError(
                f"DR4 does not list {star.label} as an eclipsing binary. If it is one, give its "
                "period with --period."
            )
        basis = basis.doubled() if args.double_period else basis
    pair = star.fit(basis).binary_parameters(extinction=_extinction(args))
    print(f"{pair}\n\nFigure:  {_save(pair, args, f'{_stem(args, star)}_binary')}")


def _batch(args) -> None:
    import varixp as vx

    first = Path(args.stars[0])
    one_file = len(args.stars) == 1 and (first.is_file() or first.suffix.lower() in LISTS)
    table = vx.batch(
        args.stars[0] if one_file else args.stars,
        args.out,
        parameters=args.parameters,
        binary=args.binary,
        figures=args.figures,
        without_period="smooth" if args.smooth else None,
        workers=args.workers,
        refresh=args.refresh,
        source=args.origin,
        dpac_masks=not args.ignore_dpac_masks,
    )
    print(f"{(table['problem'] == '').sum()} of {len(table)} stars without a problem")
    print(f"Table:   {args.out / 'summary.csv'}")


def _screen(args) -> None:
    import varixp as vx

    where = " ".join(args.where)
    found = vx.screen(
        where,
        radius=args.radius,
        limit=args.limit,
        check=not args.no_check,
        workers=args.workers,
        source=args.origin,
        most=args.most,
        refresh=args.refresh,
    )
    best = found.candidates.head(SHOWN)
    print(f"{found}\n")
    if len(best):
        shown = ["source_id", "g_mag", "score", "signs", "class"]
        print(f"{best[shown].to_string(index=False)}\n")
    file = Path(where)
    name = file.stem if file.is_file() else re.sub(r"[^\w.+-]+", "_", where).strip("_")
    stem = args.out / f"screen_{name}"
    print(f"Table:   {found.save(f'{stem}.csv')}\nFigure:  {_save(found, args, stem)}")


def _load(args):
    import varixp as vx

    star = " ".join(args.star)
    return vx.load(star, source=args.origin, dpac_masks=not args.ignore_dpac_masks)


def _save(result, args, stem) -> Path:
    import varixp as vx

    return vx.save(result, f"{stem}.{args.format}")


def _stem(args, star) -> Path:
    return args.out / f"gaia_dr4_{star.source_id}"


def _extinction(args) -> tuple[float, float] | str | None:
    if args.extinction:
        return tuple(args.extinction)
    return None if args.no_dust_map else "map"


def _check(parser, args) -> None:
    """What argparse cannot say: options that need another one."""
    given = vars(args)
    if given.get("period") is None:
        for name in ("epoch", "duration"):
            if given.get(name) is not None:
                parser.error(f"argument --{name}: only together with --period")
    elif given.get("double_period"):
        parser.error("argument --double-period: not allowed with argument --period")
    if given.get("periods"):
        for name in ("period", "smooth"):
            if given[name]:
                parser.error(f"argument --periods: not allowed with argument --{name}")
        if args.periods[0] >= args.periods[1]:
            parser.error("argument --periods: the shortest period comes first")
    if not 0 < given.get("level", 95) < 100:
        parser.error("argument --level: must lie between 0 and 100")


LISTS = (".txt", ".csv", ".ecsv", ".tsv", ".dat", ".lst")  # suffixes of files, not of stars
SAME_PERIOD = 2e-3  # relative difference
SHOWN = 20  # best stars of a screen that are printed
CONVINCING = 0.01  # largest false-alarm probability of a period worth following up
COMMANDS = {
    "batch": _batch,
    "binary": _binary,
    "calibration": _calibration,
    "demo": _demo,
    "dust-map": _dust_map,
    "explain": _explain,
    "info": _info,
    "line": _line,
    "parameters": _parameters,
    "period": _period,
    "report": _report,
    "screen": _screen,
    "sensitivity": _sensitivity,
}


def main(argv: list[str] | None = None) -> int:
    import matplotlib

    parser = build_parser()
    args = parser.parse_args(argv)
    _check(parser, args)
    matplotlib.use("Agg")  # figures go to files, so no window system is needed
    if hasattr(sys.stdout, "reconfigure"):  # output sent to a file may not know every letter
        sys.stdout.reconfigure(errors="backslashreplace")
    from .plot import passing_figures

    try:
        with passing_figures():
            COMMANDS[args.command](args)
    except (LookupError, ValueError, OSError, ImportError, RuntimeError) as error:
        text = error.args[0] if isinstance(error, KeyError) and error.args else error
        print(f"varixp: {text}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("varixp: stopped", file=sys.stderr)
        return 130
    return 0
