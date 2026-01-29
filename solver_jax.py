from __future__ import annotations
import numpy as np
# import time

import time
import jax

def timed(label, fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    jax.block_until_ready(out)
    t1 = time.perf_counter()
    print(f"[TIME] {label}: {t1 - t0:.6f} s", flush=True)
    return out

def solve_lbfgs_jax(uv, tri, neigh, settings, preferred, fixed_flags, out_dir):
    """
    Full minimization using JAX autodiff + SciPy L-BFGS-B.
    Variables are 3D vertex positions X (N,3). UV coordinates are fixed.

    C++-style printouts:
      - "% Done: The current energy is ..."
      - " stretch = ... bend = 0 conn = ..."

    Notes:
      - Bending is NOT implemented yet (bend=0).
      - Fixed vertices (fixed_flags != 0) are frozen at initial X0.
    """
    print("DEBUG: entered solve_lbfgs_jax", flush=True)
    import time

    import os
    import jax
    from jax import config
    config.update("jax_enable_x64", True)


    import jax.numpy as jnp
    from scipy.optimize import minimize
    from .geometry import face_Ainv, face_uv_centers, precompute_metric_ls, metric_derivatives_fast
    from .expressions import make_jax_expr

    os.makedirs(out_dir, exist_ok=True)

    uv = np.asarray(uv)
    tri = np.asarray(tri, dtype=np.int32)
    neigh = np.asarray(neigh, dtype=np.int32)

    N = uv.shape[0]
    F = tri.shape[0]

    # --------------------- Precompute mesh-in-uv helpers ---------------------
    centers = face_uv_centers(uv, tri, settings.periodic_v, settings.v_period)
    Ainv = face_Ainv(uv, tri, settings.periodic_v, settings.v_period)

    centers = jnp.asarray(centers, dtype=jnp.float64)
    Ainv    = jnp.asarray(Ainv,    dtype=jnp.float64)


    centers_j = jnp.asarray(centers)
    Ainv_j = jnp.asarray(Ainv)
    neigh_j = jnp.asarray(neigh)  # (F,3), -1 on boundary
    from .geometry import precompute_metric_ls
    idx_ls, X_ls, Minv_ls, mask_ls = precompute_metric_ls(
        np.asarray(centers), np.asarray(neigh),
        settings.periodic_v, settings.v_period
    )



    # --------------------- Preferred data (per face) -------------------------
    abar = jnp.asarray(preferred['abar'], dtype=jnp.float64).T.reshape((F,2,2))
    bbar = jnp.asarray(preferred['bbar'], dtype=jnp.float64).T.reshape((F,2,2))
    gamma_bar = jnp.asarray(preferred['gamma'], dtype=jnp.float64).T.reshape((F,2,2,2))


    # --------------------- Material / constants ------------------------------
    E = float(settings.E)
    nu = float(settings.nu)
    thickness = float(settings.thickness)

    lam = E * nu / (1.0 - nu * nu + 1e-30)
    mu = E / (2.0 * (1.0 + nu) + 1e-30)

    eta = float(settings.eta)
    lamG = float(settings.lambdaG)
    muG = float(settings.muG)

    adjust1 = float(settings.thickness_adjust)
    adjust2 = float(settings.metric_adjust)
    adjust3 = float(settings.connection_adjust)
    invAdjust2_6 = 1.0 / (adjust2 ** 6 + 1e-30)

    # --------------------- Reference area per face ---------------------------
    uv_tri = uv[tri].copy()  # (F,3,2)
    if settings.periodic_v:
        v = uv_tri[:, :, 1]
        v0 = v[:, 0:1]
        dv = v - v0
        dv = (dv + 0.5 * settings.v_period) % settings.v_period - 0.5 * settings.v_period
        uv_tri[:, :, 1] = v0 + dv

    e12 = uv_tri[:, 1, :] - uv_tri[:, 0, :]
    e31 = uv_tri[:, 0, :] - uv_tri[:, 2, :]
    cross_uv = np.abs(e12[:, 0] * e31[:, 1] - e12[:, 1] * e31[:, 0])

    det_abar = np.linalg.det(np.asarray(abar))
    area_ref = 0.5 * np.sqrt(np.maximum(det_abar, 0.0)) * cross_uv
    area_ref = jnp.asarray(area_ref)

    # --------------------- Initial embedding X0 from expressions -------------
    fx = make_jax_expr(settings.embed[0])
    fy = make_jax_expr(settings.embed[1])
    fz = make_jax_expr(settings.embed[2])

    u = jnp.asarray(uv[:, 0])
    v = jnp.asarray(uv[:, 1])

    x0v = jnp.asarray(fx(u, v))
    y0v = jnp.asarray(fy(u, v))
    z0v = jnp.asarray(fz(u, v))

    # Broadcast scalar expressions like "0" to length N
    if x0v.shape == ():
        x0v = jnp.full_like(u, x0v)
    if y0v.shape == ():
        y0v = jnp.full_like(u, y0v)
    if z0v.shape == ():
        z0v = jnp.full_like(u, z0v)

    X0 = jnp.stack([x0v, y0v, z0v], axis=1)  # (N,3)

    fixed = jnp.asarray(np.asarray(fixed_flags).astype(bool))

    def apply_bc(X):
        return jnp.where(fixed[:, None], X0, X)

    I2 = jnp.eye(2)

    # --------------------- Geometry: metric and derivatives ------------------
    def metric_all(X):
        Xtri = X[tri]  # (F,3,3)
        r1 = Xtri[:, 0, :]
        r2 = Xtri[:, 1, :]
        r3 = Xtri[:, 2, :]
        l23 = jnp.sum((r3 - r2) ** 2, axis=1)
        l31 = jnp.sum((r1 - r3) ** 2, axis=1)
        l12 = jnp.sum((r2 - r1) ** 2, axis=1)
        l2 = jnp.stack([l23, l31, l12], axis=1)  # (F,3)

        ef = jnp.einsum("fij,fj->fi", Ainv_j, l2)  # (F,3)
        a = jnp.stack(
            [
                jnp.stack([ef[:, 0], ef[:, 1]], axis=1),
                jnp.stack([ef[:, 1], ef[:, 2]], axis=1),
            ],
            axis=1,
        )  # (F,2,2)
        return a

    def metric_derivatives(a):
        nbr = neigh_j  # (F,3)
        idx_self = jnp.arange(F)[:, None]
        nbr_clamped = jnp.where(nbr < 0, idx_self, nbr)

        c_n = centers_j[nbr_clamped]  # (F,3,2)
        c0 = centers_j[:, None, :]    # (F,1,2)
        duv = c_n - c0                # (F,3,2)
        if settings.periodic_v:
            dv = duv[:, :, 1]
            dv = (dv + 0.5 * settings.v_period) % settings.v_period - 0.5 * settings.v_period
            duv = duv.at[:, :, 1].set(dv)

        a_n = a[nbr_clamped]              # (F,3,2,2)
        dA = a_n - a[:, None, :, :]       # (F,3,2,2)

        du = duv[:, :, 0]
        dv = duv[:, :, 1]
        valid = (nbr >= 0) & ((du * du + dv * dv) > 1e-12)
        w = valid.astype(jnp.float32)

        A00 = jnp.sum(w * du * du, axis=1)
        A01 = jnp.sum(w * du * dv, axis=1)
        A11 = jnp.sum(w * dv * dv, axis=1)

        B0 = jnp.einsum("fs,fs,fsij->fij", w, du, dA)
        B1 = jnp.einsum("fs,fs,fsij->fij", w, dv, dA)

        scale = A00 + A11
        reg = 1e-10 * jnp.where(scale > 1e-30, scale, 1.0)
        A00r = A00 + reg
        A11r = A11 + reg
        det = A00r * A11r - A01 * A01

        inv00 = A11r / det
        inv01 = -A01 / det
        inv11 = A00r / det

        da_du = inv00[:, None, None] * B0 + inv01[:, None, None] * B1
        da_dv = inv01[:, None, None] * B0 + inv11[:, None, None] * B1

        good = det > 1e-24
        da_du = jnp.where(good[:, None, None], da_du, 0.0)
        da_dv = jnp.where(good[:, None, None], da_dv, 0.0)
        return da_du, da_dv

    # def christoffel(a):
    #     a_inv = jnp.linalg.inv(a)
    #     da_du, da_dv = metric_derivatives(a)
    #     da = jnp.stack([da_du, da_dv], axis=1)

    #     T = jnp.zeros((F, 2, 2, 2))
    #     for l in range(2):
    #         for i_ in range(2):
    #             for j_ in range(2):
    #                 T = T.at[:, l, i_, j_].set(da[:, i_, j_, l] + da[:, j_, i_, l] - da[:, l, i_, j_])

    #     Gamma = 0.5 * jnp.einsum("fkl,flij->fkij", a_inv, T)
    #     return Gamma
    def inv2x2(A):
        a00 = A[:,0,0]; a01 = A[:,0,1]
        a10 = A[:,1,0]; a11 = A[:,1,1]
        det = a00*a11 - a01*a10
        inv = jnp.stack([
                jnp.stack([ a11, -a01], axis=1),
                jnp.stack([-a10,  a00], axis=1),
            ], axis=1) / det[:,None,None]
        return inv, det

    def christoffel(a):
        a_inv, det = inv2x2(a)
        # da_du, da_dv = metric_derivatives(a)
        da_du, da_dv = metric_derivatives_fast(a, idx_ls, X_ls, Minv_ls, mask_ls)


        da = jnp.stack([da_du, da_dv], axis=1)   # da[f, l, i, j]  (l=0:u, 1:v)

        # Build T[f,l,i,j] = da[f,i,j,l] + da[f,j,i,l] - da[f,l,i,j]
        da_ijl = jnp.transpose(da, (0, 2, 3, 1))          # (f,i,j,l)
        term1 = jnp.transpose(da_ijl, (0, 3, 1, 2))       # (f,l,i,j) = da[i,j,l]
        term2 = jnp.transpose(jnp.transpose(da, (0, 3, 2, 1)), (0, 3, 1, 2))  # da[j,i,l] -> (f,l,i,j)
        T = term1 + term2 - da                            # (f,l,i,j)

        Gamma = 0.5 * jnp.einsum("fkl,flij->fkij", a_inv, T)
        return Gamma


    # --------------------- Energies ------------------------------------------
    def stretch_energy(a):
        abarAdj = adjust2 * abar + (1.0 - adjust2) * I2
        invabarAdj = jnp.linalg.inv(abarAdj)

        tmp = jnp.einsum("fij,fjk->fik", invabarAdj, (a - abarAdj))
        tr = tmp[:, 0, 0] + tmp[:, 1, 1]
        tr2 = jnp.einsum("fij,fji->f", tmp, tmp)

        rho = lam * tr * tr + mu * tr2
        factor = invAdjust2_6 * area_ref * thickness * adjust1
        return jnp.sum(rho * factor)

    def conn_energy(Gamma):
        if (eta == 0.0) or (not settings.include_connection):
            return 0.0

        abarAdj = adjust2 * abar + (1.0 - adjust2) * I2
        invabarAdj = jnp.linalg.inv(abarAdj)   # <-- THIS LINE WAS MISSING / OUTSIDE
        dG = Gamma - gamma_bar

        term1  = lamG * jnp.einsum("fmn,fab,flmn,frab,flr->f",
                                   invabarAdj, invabarAdj, dG, dG, invabarAdj)
        term2a = muG  * jnp.einsum("fma,fnb,flmn,frab,flr->f",
                                   invabarAdj, invabarAdj, dG, dG, invabarAdj)
        term2b = muG  * jnp.einsum("fmb,fna,flmn,frab,flr->f",
                                   invabarAdj, invabarAdj, dG, dG, invabarAdj)

        result = term1 + term2a + term2b

        eta_eff = eta * adjust3
        factor = (eta_eff * eta_eff) * thickness * adjust1 * invAdjust2_6 * area_ref
        return jnp.sum(result * factor)

    def total_energy_flat(x_flat):
        X = x_flat.reshape((N, 3))
        X = apply_bc(X)
        a = metric_all(X)
        E_tot = stretch_energy(a)
        if settings.include_connection and eta != 0.0:
            Gamma = christoffel(a)
            E_tot = E_tot + conn_energy(Gamma)
        return E_tot

    def energy_terms_flat(x_flat):
        X = x_flat.reshape((N, 3))
        X = apply_bc(X)
        a = metric_all(X)
        Es = stretch_energy(a)
        Ec = 0.0
        if settings.include_connection and eta != 0.0:
            Gamma = christoffel(a)
            Ec = conn_energy(Gamma)
        return Es, Ec, (Es + Ec)

    E_and_g = jax.value_and_grad(total_energy_flat)
    energy_terms_flat_jit = jax.jit(energy_terms_flat)
    E_and_g = jax.jit(jax.value_and_grad(total_energy_flat))
    metric_all_jit   = jax.jit(metric_all)
    christoffel_jit  = jax.jit(christoffel)
    conn_energy_jit  = jax.jit(conn_energy)
    stretch_energy_jit = jax.jit(stretch_energy)

    x0 = np.array(X0, dtype=np.float64).reshape(-1)

    # warm-up compile
    _ = E_and_g(jnp.asarray(x0))
    _ = energy_terms_flat_jit(jnp.asarray(x0))



    def fun(x):
        t0 = time.perf_counter()
        val, g = E_and_g(jnp.asarray(x))
        # IMPORTANT: force computation to finish before stopping the timer
        val = jax.block_until_ready(val)
        g = jax.block_until_ready(g)
        t1 = time.perf_counter()

        if not hasattr(fun, "_t"):
            fun._t = 0.0; fun._n = 0
        fun._t += (t1 - t0); fun._n += 1
        if fun._n % 10 == 0:
            print(f"[TIME] avg fun+grad = {fun._t/fun._n:.4f} s over {fun._n} calls", flush=True)

        return float(val), np.array(g, dtype=float)


    # --------------------- Print initial energy like C++ ----------------------
    print("[DBG] fixed vertices:", int(np.sum(np.asarray(fixed_flags)!=0)), "/", N, flush=True)
    val0, g0 = E_and_g(jnp.asarray(x0))
    g0 = np.array(g0, dtype=float)
    print("[DBG] |g0| =", float(np.linalg.norm(g0)), " max|g0| =", float(np.max(np.abs(g0))), flush=True)
        # --------- Line-search sanity scan along -grad ----------
    p = -g0
    pn = np.linalg.norm(p)
    if pn > 0:
        p = p / pn

    alphas = [1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    E0_np = float(total_energy_flat(jnp.asarray(x0)))
    print("[LS] E(x0) =", E0_np, flush=True)
    for a in alphas:
        Ea = float(total_energy_flat(jnp.asarray(x0 + a * p)))
        print(f"[LS] a={a:.0e}  E={Ea}", flush=True)

    i_test = min(100, N-1)
    eps = 1e-6

    def E_np(x_flat_np):
        return float(total_energy_flat(jnp.asarray(x_flat_np)))

    x_base = np.array(x0, dtype=float)
    Ebase = E_np(x_base)
    print(f"[PERT] base E = {Ebase}", flush=True)

    for comp, name in enumerate(["x","y","z"]):
        xp = x_base.copy()
        xm = x_base.copy()
        xp[3*i_test + comp] += eps
        xm[3*i_test + comp] -= eps
        Ep = E_np(xp)
        Em = E_np(xm)
        fd = 0.5*(Ep - Em)/eps
        print(f"[PERT] v={i_test} {name}: E+={Ep} E-={Em} fd_grad={fd}", flush=True)



    Es0, Ec0, E0 = energy_terms_flat_jit(jnp.asarray(x0))
    print(f"0% Done: The current energy is {float(E0)}", flush=True)
    print(f" stretch = {float(Es0)} bend = 0 conn = {float(Ec0)}", flush=True)

    it = {"k": 0}
    maxiter = max(1, int(settings.loops))
    save_every = max(1, int(settings.save_every))
    print_every = save_every

    def cb(xk):
        it["k"] += 1
        k = it["k"]

        if (k % save_every) == 0:
            np.save(os.path.join(out_dir, f"X_iter_{k:06d}.npy"), np.asarray(xk).reshape((N, 3)))

        if (k % print_every) == 0 or k == 1:
            # pct = int(round(100.0 * k / maxiter))
            Es, Ec, Et = energy_terms_flat_jit(jnp.asarray(xk))
            print(f"[iter {k}/{maxiter}] E={float(Et):.12g}  stretch={float(Es):.3e}  conn={float(Ec):.12g}", flush=True)

            # print(f"{pct}% Done: The current energy is {float(Et)}", flush=True)
            # print(f" stretch = {float(Es)} bend = 0 conn = {float(Ec)}", flush=True)
    print("=== one-shot timing breakdown ===", flush=True)

    X_test = jnp.asarray(x0).reshape((N, 3))

    a_test = timed("metric_all", metric_all_jit, X_test)
    Gamma_test = timed("christoffel", christoffel_jit, a_test)
    Ec_test = timed("conn_energy", conn_energy_jit, Gamma_test)
    Es_test = timed("stretch_energy", stretch_energy_jit, a_test)

    print("=== end timing ===", flush=True)

    res = minimize(
        fun,
        x0,
        # method="L-BFGS-B",
        method="BFGS",
        jac=True,
        # options={"maxiter": int(settings.loops), "ftol": 1e-12, "gtol": 1e-8},
        # options={
        #     "maxiter": int(settings.loops),
        #     "ftol": 0.0,        # disable function-reduction stopping
        #     "gtol": 1e-10,      # stop when gradient is small
        #     "maxls": 50,        # give line search more chances
        # },
        options={"maxiter": int(settings.loops), "gtol": 1e-10},

        callback=cb,
    )
    print("[DBG] nit =", res.nit, " nfev =", res.nfev, " njev =", res.njev, flush=True)
    dx = np.linalg.norm(res.x - x0)
    print("[DBG] ||x_final - x0|| =", dx, flush=True)

    print(f"Exit minimizer with status (SciPy): {res.status} ({res.message})", flush=True)
    Esf, Ecf, Ef = energy_terms_flat_jit(jnp.asarray(res.x))
    print(f"The final energy is {float(Ef)}", flush=True)
    print(f" stretch = {float(Esf)} bend = 0 conn = {float(Ecf)}", flush=True)

    Xopt = np.asarray(res.x).reshape((N, 3))
    np.save(os.path.join(out_dir, "X_final.npy"), Xopt)
    with open(os.path.join(out_dir, "result.txt"), "w") as f:
        f.write(str(res))

    return res
