"""q=2 core flux coordinates. x is the squared material radius."""
from m3_ideal import b2, p0, g, E0
from scipy.interpolate import CubicSpline
import numpy as np

s = 0.0625
l = 0.25
X = np.linspace(0.0, s, 8193)
B = np.sqrt(b2(X))
b = CubicSpline(X, B)
F = b.antiderivative()
finv = CubicSpline(F(X), X)
sig = lambda x: p0(x) / b(x) ** g
