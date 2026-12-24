"""First steps with VariXP, on a star that comes with it. Run: python examples/quickstart.py"""

import numpy as np

import varixp as vx

star = vx.sample()  # your own star: vx.load("IQ Per")
print(star.label, "was seen by Gaia", len(star.epochs), "times")

result = star.fit()  # with the eclipses in Gaia's catalogue
print(result.verdict)

primary = result.depth_spectrum()[0]
blue, red = np.interp([450, 900], primary.wavelength, primary.value)
print(f"The eclipse takes {100 * blue:.0f}% of the blue light and {100 * red:.0f}% of the red")

vx.save(result.dashboard(), "varixp_quickstart.png")
result.animate("varixp_quickstart.gif")
result.report("varixp_quickstart.html")
print("See varixp_quickstart.png, .gif and .html")
