# Contributing to VariXP

Bug reports, questions and pull requests are welcome. For anything larger than a small fix, please open an
[issue](https://github.com/tjayasinghe/VariXP/issues) first, so that we can agree on the approach.

## Report a problem

Please include:

- the Gaia DR4 number of the star, or the name you typed;
- the command or the few lines of Python that you ran, and the full error;
- the output of `varixp --version` and `python --version`.

A result that looks wrong is as useful a report as a crash. If you have a published value to compare with, add
the reference.

## Set up

VariXP uses [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/tjayasinghe/VariXP
cd VariXP
uv sync --extra dev
uv run varixp demo
```

## Before you open a pull request

```
uv run pytest -m "not network"
uv run ruff check .
uv run ruff format .
```

The tests take a few minutes, need no internet and use two real stars that come with the package. Tests marked
`network` ask the Gaia Archive. They are slow and fail when the Archive is busy, so CI leaves them out.

## What a change needs

- **A test that fails without it.** For a bug, that is the smallest input that showed it.
- **Evidence, if it changes a number.** Say what you compared with, on how many stars, and what came out. Add
  injected signals with a known answer, or stars with published values. The scripts in
  [`scripts/`](scripts) show how some of the existing checks were made.
- **Honest uncertainties.** A new product comes with an interval, and somebody has checked how often that
  interval holds the truth. If the data do not support a result, the code says so.
- **Plain words.** Error messages say what happened and what to do next.

## Build the documentation

```
uv sync --extra docs
uv run sphinx-build -W docs docs/_build/html
```

By contributing you agree that your work is published under the [BSD 3-clause licence](LICENSE).
