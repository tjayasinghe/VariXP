# Describe how it changes

`star.fit()` needs a pattern in time. Without one it takes the period or the eclipses that Gaia lists for the star.

| Your star | Pattern |
|---|---|
| is an eclipsing binary | the eclipses in the catalogue, `star.timebasis()`, or your own, `star.eclipses(period)` |
| pulsates, rotates, or is a close binary | `vx.Periodic(period)` or `star.periodic(period)` |
| has an outburst or a slow change | `vx.Smooth()` |
| repeats a light curve that you know | `vx.Template(time, amplitude)` |
| was in different states: a dip, quiescence, a flare | `vx.States({time: "name", ...})` |

```python
import varixp as vx

star = vx.sample()
result = star.fit()  # from the DR4 catalogue
result = star.fit(star.periodic(0.240458))  # your own period; phase zero is the deepest minimum
result = star.fit(star.eclipses(0.240458))  # finds both eclipses and how long they last
```

## Read the verdict

```python
verdict = result.verdict
print(verdict)
verdict.supported, verdict.p_value
```

A change of colour is *supported* if the fit predicts visits it has not seen better than all of 99 repeats with shuffled times,
and does not depend on one detector. [More on the test](../method.md#is-the-change-of-colour-real).

If it is not supported, the figures still show the best fit, with a red label. Do not quote those colours. The brightness may
well change: the test is about colour only. To say how large a change Gaia would have seen, use
[`star.sensitivity()`](sensitivity.md).

If it is supported, [`result.explain()`](causes.md) says what may cause it.

## When Gaia lists half the period

An eclipsing binary whose two eclipses look alike is easily listed at half its period. VariXP warns when it sees only one deep
eclipse. Try twice the period:

```python
doubled = star.fit(star.timebasis().doubled())
```

## A deep dip

ESA masks samples that look like outliers. In a deep dip or a strong outburst this can remove the event itself, and VariXP warns
when it may have. Load the star again with those samples, and describe short dips with states:

<!-- needs download -->
```python
star = vx.load(420785642573832576, dpac_masks=False)
dips = {
    "4 Oct": (3563, 3564),
    "20 Oct": (3579, 3581),
    "11 Dec": (3631, 3632),
    "7 Jan": (3658, 3659),
}


def state(time):
    return next((name for name, (start, end) in dips.items() if start < time < end), "quiet")


result = star.fit(vx.States({s.time: state(s.time) for s in star.spectra}, reference="quiet"))
```

Times are days in Gaia's own count, BJD(TCB) − 2455197.5. Give every dip a name of its own: VariXP warns if it finds one among the
quiet times. Gaia saw each of these dips in one visit only, so the test cannot support their change of colour.
