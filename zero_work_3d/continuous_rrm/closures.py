"""Full vector force from the magnetic tension and total pressure."""
from iterate import np, au, ua, g, avg, maxabs


def smooth(v):
    z = np.clip(v, 0.0, 1.0)
    return z**3 * (10 + z * (-15 + 6 * z))


def force(c, S, M):
    Y, U, R, br, bt, bz, p, rho, Pi = c.vals(S, M)
    x, b, w = c.x, c.b, c.w
    H = b * c.h
    # Stable pressure derivative: differentiate the smooth residual after removing radial tension
    qX = S * (bt * bt - br * br) / (2 * Y)
    qU = br * H / R
    pi_x = -qX + ua(qU)
    de = Pi - c.pi_axis - c.integral(pi_x)
    err = c.dx(de)
    pu = au(Pi) - (pi_x + err) * U / S
    f = np.array(
        [
            -2 * R / S * err,
            2 * H / S * (au(bt) + bt * U / (2 * Y)) - 2 / R * pu,
            2 * H / S * au(bz) + 0.5 * pu,
        ]
    )
    ff = np.sum(f * f, axis=0)
    px = c.dx(p)
    pt = au(p) - px * U / S
    gg = (2 * R * px / S) ** 2 + (4 / Y + 0.25) * pt**2
    c.last = dict(
        Y=Y,
        U=U,
        R=R,
        br=br,
        bt=bt,
        bz=bz,
        p=p,
        rho=rho,
        Pi=Pi,
        force=np.sqrt(ff),
        grad=np.sqrt(gg),
        de=de,
        err=err,
        f=f,
    )
    rms = lambda v: float(np.sqrt((w * S * v).sum()))
    i, j = np.unravel_index(ff.argmax(), ff.shape)
    l, es = c.energy(S, M)
    ret = dict(
        release=l,
        components=es.tolist(),
        force=rms(ff),
        peak=float(np.sqrt(ff.max())),
        gradp=rms(gg),
        relative=rms(ff) / rms(gg),
        peak_x=float(x[i, 0]),
        peak_r=float(R[i, j]),
        peak_u=float(c.u[j]),
        gradpeak=float(np.sqrt(gg.max())),
        Jmin=1 / rho.max(),
        Jmax=1 / rho.min(),
        Smin=S.min(),
        Mmin=M.min(),
        flux=max(maxabs(avg(S * bz) - b), maxabs(avg(S * bt / R) - b * c.o)),
        wall=maxabs(Y[-1] - 1),
        vol=np.sum(w * S) + c.ax,
        bdotp=rms((2 * H / S * au(p)) ** 2),
        mass=np.sum(w * S * rho) + c.ax - 1,
        entropy=maxabs(p / rho**g - c.K),
        core_force=rms(ff * c.core[:, None]),
        angle=maxabs(avg(M) - 1),
        radial=rms(f[0] ** 2),
        tangential=rms(f[1] ** 2 + f[2] ** 2),
    )
    return ret
