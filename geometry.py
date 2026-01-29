import numpy as np
import numpy as np
import jax.numpy as jnp

def precompute_metric_ls(centers, neigh, periodic_v=False, v_period=2*np.pi):
    """
    Precompute fixed LS operators for metric derivatives.
    Returns fixed-size arrays (F,K,...) so JAX can use them inside jit.
    neigh is expected shape (F,K) with -1 for missing neighbors (usually K=3).
    """
    centers = np.asarray(centers, dtype=np.float64)
    neigh = np.asarray(neigh, dtype=np.int32)
    F, K = neigh.shape

    mask = (neigh >= 0).astype(np.float64)         # (F,K)
    idx = neigh.copy()
    idx[idx < 0] = 0                                # safe gather index

    du = centers[idx, 0] - centers[:, None, 0]      # (F,K)
    dv = centers[idx, 1] - centers[:, None, 1]      # (F,K)

    if periodic_v:
        dv = (dv + 0.5*v_period) % v_period - 0.5*v_period

    du *= mask
    dv *= mask

    X = np.stack([du, dv], axis=2)                  # (F,K,2)

    # M[f] = X^T X  (2x2 per face)
    M = np.einsum("fki,fkj->fij", X, X)             # (F,2,2)

    # Robust inverse (pinv) because some faces may have degenerate neighbor geometry
    Minv = np.zeros_like(M)
    for f in range(F):
        Minv[f] = np.linalg.pinv(M[f])

    return idx, X, Minv, mask


def metric_derivatives_fast(a, idx, X, Minv, mask):
    """
    JAX-safe metric derivatives using precomputed LS operators.
    a: (F,2,2) JAX array
    idx: (F,K) int
    X: (F,K,2) float
    Minv: (F,2,2) float
    mask: (F,K) float
    """
    idx = jnp.asarray(idx)
    X = jnp.asarray(X, dtype=a.dtype)
    Minv = jnp.asarray(Minv, dtype=a.dtype)
    mask = jnp.asarray(mask, dtype=a.dtype)

    a_nei = a[idx]                                   # (F,K,2,2)
    dA = (a_nei - a[:, None, :, :]) * mask[:, :, None, None]

    # B[f,i,:,:] = sum_k X[f,k,i] * dA[f,k,:,:]
    B = jnp.einsum("fki,fkab->fiab", X, dA)          # (F,2,2,2)

    grads = jnp.einsum("fij,fjab->fiab", Minv, B)    # (F,2,2,2)
    da_du = grads[:, 0, :, :]
    da_dv = grads[:, 1, :, :]
    return da_du, da_dv



def face_uv_centers(uv, tri, periodic_v: bool, v_period: float):
    # Compute centers in uv; if periodic_v, unwrap v around each face to avoid jumps.
    uv_tri = uv[tri]  # (F,3,2)
    if not periodic_v:
        return uv_tri.mean(axis=1)

    # unwrap v relative to first vertex in each face
    v = uv_tri[:,:,1]
    v0 = v[:,0:1]
    dv = v - v0
    dv = (dv + 0.5*v_period) % v_period - 0.5*v_period
    v_unwrap = v0 + dv
    centers = np.empty((tri.shape[0],2), float)
    centers[:,0] = uv_tri[:,:,0].mean(axis=1)
    centers[:,1] = v_unwrap.mean(axis=1)
    # wrap back to [0, v_period)
    centers[:,1] = centers[:,1] % v_period
    return centers

def face_Ainv(uv, tri, periodic_v: bool, v_period: float):
    # Build per-face 3x3 matrix A such that [E,F,G]^T = A^{-1} * [l23^2, l31^2, l12^2]^T
    # Ported from C++: m_Amatrix is based only on uv coords.
    uv_tri = uv[tri].copy()
    if periodic_v:
        v = uv_tri[:,:,1]
        v0 = v[:,0:1]
        dv = v - v0
        dv = (dv + 0.5*v_period) % v_period - 0.5*v_period
        uv_tri[:,:,1] = v0 + dv

    u1,v1 = uv_tri[:,0,0], uv_tri[:,0,1]
    u2,v2 = uv_tri[:,1,0], uv_tri[:,1,1]
    u3,v3 = uv_tri[:,2,0], uv_tri[:,2,1]

    # differences in parameter space
    du23, dv23 = (u3-u2), (v3-v2)
    du31, dv31 = (u1-u3), (v1-v3)
    du12, dv12 = (u2-u1), (v2-v1)

    # Each row corresponds to edge squared length in uv:
    # l^2 = E du^2 + 2F du dv + G dv^2
    # so row = [du^2, 2 du dv, dv^2]
    A = np.stack([
        np.stack([du23*du23, 2*du23*dv23, dv23*dv23], axis=1),
        np.stack([du31*du31, 2*du31*dv31, dv31*dv31], axis=1),
        np.stack([du12*du12, 2*du12*dv12, dv12*dv12], axis=1),
    ], axis=1)  # (F,3,3)

    # Invert each 3x3
    Ainv = np.linalg.inv(A)
    return Ainv
