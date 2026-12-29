"""Check Cauchy push-forward by differentiating the forward physical map.
Coordinates are (r^2, theta, z), whose volume density is constant.
"""
from annulus import Cylinder, LO, HI, forward, shape
import csv
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parent


def check(eq, alpha, step=1.e-5):
    norm, inv, H = eq.coordinate(alpha)
    x0 = np.linspace(LO + .001, HI - .001, 60)[:, None]
    th0 = np.linspace(0., np.pi, 61)[None, :]
    x, th = np.broadcast_arrays(x0, th0)
    z = .7 + np.zeros_like(th)
    phi = 2*th-z/2

    def mapping(a, b, c):
        w, v = forward(norm(a), 2*b-c/2)
        return np.stack([inv(w), v/2+c/4, c], axis=-1)

    point = np.stack([x, th, z])
    def derivative(axis):
        delta = step*np.eye(3)[axis, :, None, None]
        return (mapping(*(point-2*delta))-8*mapping(*(point-delta))
                +8*mapping(*(point+delta))-mapping(*(point+2*delta)))/(12*step)

    grad = np.stack([derivative(i) for i in range(3)], axis=-1)
    jac = np.linalg.det(grad)
    w, v = forward(norm(x), phi)
    y = inv(w)
    J = (eq.b(x)/eq.b(y))**alpha
    f, fp, fpp = shape(w)
    D = 1 + fp*np.cos(phi)
    mismatch = 2*eq.om(x)-.5
    dy = H/eq.b(y)**alpha*f*np.sin(phi)/D
    dv = D + fpp*f*np.sin(phi)**2/D
    B0 = np.stack([np.zeros_like(x), eq.om(x)*eq.b(x), eq.b(x)], -1)
    B = np.stack([mismatch*dy, (.5 + mismatch*dv)/2, np.ones_like(x)], -1)
    B *= (eq.b(x)/J)[..., None]
    # The pull-back of the magnetic two-form has components J*(Dchi)^-1 B.
    pull = jac[..., None] * np.einsum('...ij,...j->...i', np.linalg.inv(grad), B)
    jerr = np.max(abs(jac-J))
    berr = np.max(abs(pull-B0))
    assert jerr < 2e-8 and berr < 2e-8 and jac.min() > 0
    return [eq.k, alpha, step, jerr, berr]


if __name__ == '__main__':
    raw = np.genfromtxt(root/'energy.csv', names=True, delimiter=',')
    with (root/'check.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['k','alpha','h','max_J_error','max_flux_form_error'])
        for rec in raw[raw['N']==192]:
            for step in (3e-5, 1e-5):
                writer.writerow(check(Cylinder(rec['k']), rec['alpha'], step))
