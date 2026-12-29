"""Axial resolution diagnostic, not an implementation of M3D-C1.

Variational displacement Galerkin model. Exactly integrate the ideal quadratic
form over cubic C1 Hermite axial elements. Interpolate the entire symbol, not
just the first derivative. Treat a second discretization (project first, then
square) as a control to demonstrate model dependence of the discrete tension.
"""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import eigh
from scipy.linalg.lapack import dpbtrf
from scipy.special import roots_legendre
from m3_linear_visc import Viscous

out = Path(__file__).resolve().parent / "results/m3"


def symbols(N, n):
    # Degrees of freedom at a vertex: value and (cell length / i) times slope.
    x, g = roots_legendre(6)
    h = 4 * np.pi / N
    t = (x + 1) / 2
    z = np.exp(-2j * np.pi * n / N)
    U = np.column_stack(
        (
            1 + (z - 1) * t * t * (3 - 2 * t),
            1j * (t - 2 * t * t + t**3 + z * (t**3 - t * t)),
        )
    )
    dU = (
        -1j
        / h
        * np.column_stack(
            (
                (z - 1) * 6 * t * (1 - t),
                1j * (1 - 4 * t + 3 * t * t + z * (3 * t * t - 2 * t)),
            )
        )
    )

    def gram(A, B):
        M = A.conj().T @ (g[:, None] * B / 2)
        assert abs(M.imag).max() < 1.0e-12 and abs(M - M.T).max() < 1.0e-12
        return M.real

    M = gram(U, U)
    P = gram(U, dU)
    S = gram(dU, dU)
    # Mass-orthonormalize so the first-order projected symbol is diagonal.
    k, V = eigh(P, M)
    R = V.T @ S @ V
    assert np.min(np.linalg.eigvalsh(R - np.diag(k**2))) > -1.0e-11
    return np.eye(2), np.diag(k), R


def tensor(A, M):
    # M is 2x2. Each scalar dof receives two axial dofs.
    w, l = A.shape
    B = np.zeros((2 * w, 2 * l), order="F")
    for i in range(2):
        for j in range(2):
            start = int(i < j)
            B[2 * start + i - j :: 2, j::2][: w - start] = A[start:] * M[i, j]
    return B


def polynomial(model, m):
    # Exact interpolation of Q(k)=Q0+kQ1+k^2Q2 at k=0,1,-1.
    Q0, G0, K = model.matrices(m, 0)
    Qp = model.matrices(m, -2)[0]
    Qm = model.matrices(m, 2)[0]
    return Q0, (Qp - Qm) / 2, (Qp + Qm) / 2 - Q0, G0, K


def solve(coeff, N, n, nus=(0.0, 5.0e-6), project_first=False):
    Q0, Q1, Q2, G0, K = coeff
    M, P, S = symbols(N, n)
    if project_first:
        # Control: projection of first derivatives in the ideal part alone.
        R = P @ P
    else:
        R = S
    Q = tensor(Q0, M) + tensor(Q1, P) + tensor(Q2, R)
    G = tensor(G0, M) + tensor(K, S)
    I = tensor(K, M)

    def growth(nu):
        def pd(v):
            return dpbtrf(Q + v * (nu * G + v * I), lower=1, overwrite_ab=1)[1] == 0

        lo = 1.0e-6
        hi = 0.125
        if pd(lo):
            return 0.0
        assert pd(hi)
        for _ in range(34):
            mid = (lo + hi) / 2
            if pd(mid):
                hi = mid
            else:
                lo = mid
        return (hi + lo) / 2

    return [growth(nu) for nu in nus]


def run():
    # Check banded Kronecker assembly against a small dense matrix.
    x = np.random.default_rng(931).normal(size=(10, 10))
    x = np.tril(x) - np.tril(x, -4)
    x = x + np.tril(x, -1).T
    b = np.zeros((4, 10))
    for j in range(4):
        b[j, : 10 - j] = np.diag(x, -j)
    for matrix in symbols(8, 3):
        full = np.kron(x, matrix)
        band = tensor(b, matrix)
        for j in range(8):
            assert np.allclose(band[j, : 20 - j], np.diag(full, -j))
    errors = []
    for N in (8, 12, 16, 24, 32, 48, 64):
        eps = []
        for n in range(1, 7):
            M, P, S = symbols(N, n)
            eps.append(
                np.sqrt(max(0, np.linalg.eigvalsh(S + n * P + 0.25 * n * n * M)[0]))
            )
        errors.append(dict(N=N, n=list(range(1, 7)), mismatch=eps))
    results = []
    for nr, d in [(48, 3), (96, 4)]:
        model = Viscous(nr, d)
        coeff = [polynomial(model, 2 * n) for n in range(1, 13)]
        rows = []
        for N in [8, 12, 16, 24, 32, 48, 64, 96, 128]:
            # n is the target continuum number. Some nodal phase classes
            # coincide when n >= N/2. m=2n remains distinct in every row.
            arr = np.array([solve(c, N, i + 1) for i, c in enumerate(coeff)])
            rows.append(dict(N=N, ideal=arr[:, 0].tolist(), visc=arr[:, 1].tolist()))
            print(nr, N, np.argmax(arr, axis=0) + 1, np.round(arr[:6].T, 6), flush=True)
        control = []
        for N in (8, 16, 32, 64, 128):
            arr = np.array(
                [solve(c, N, i + 1, project_first=True) for i, c in enumerate(coeff)]
            )
            control.append(dict(N=N, ideal=arr[:, 0].tolist(), visc=arr[:, 1].tolist()))
            print(
                "control",
                nr,
                N,
                np.argmax(arr, axis=0) + 1,
                np.round(arr[:6].T, 6),
                flush=True,
            )
        if nr == 96:
            # Conditional maximum for the eight-plane grid. Scan all distinct
            # axial phase classes including zero (instead of a Nyquist cutoff).
            other = []
            for m in range(41):
                cm = polynomial(model, m)
                for j in range(8):
                    pair = solve(cm, 8, j)
                    if max(pair) > 1.0e-5:
                        other.append(dict(m=m, j=j, ideal=pair[0], visc=pair[1]))
            print("N=8", other)
        results.append(dict(nr=nr, degree=d, rows=rows, control=control))
    reference = json.loads((out / "linear_visc.json").read_text())
    assert np.max(abs(np.array(rows[-1]["visc"][:5]) - reference["rates"][:5])) < 5.0e-6
    (out / "linear_axial.json").write_text(
        json.dumps(
            dict(
                n=list(range(1, 13)),
                nu=5e-6,
                convergence=results,
                scan_N8=other,
                phase_error=errors,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
