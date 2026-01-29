import numpy as np

# Safe expression evaluation for strings in variables u,v.
# Supports +,-,*,/,**, parentheses, and common functions.

def _safe_env_numpy(u, v):
    import numpy as _np
    return {
        "u": u, "v": v,
        "pi": _np.pi,
        "sin": _np.sin, "cos": _np.cos, "tan": _np.tan,
        "exp": _np.exp, "sqrt": _np.sqrt, "log": _np.log,
        "abs": _np.abs, "arctan2": _np.arctan2,
        "sinh": _np.sinh, "cosh": _np.cosh, "tanh": _np.tanh,
    }

def eval_exprs(exprs, uvals, vvals):
    u = np.asarray(uvals)
    v = np.asarray(vvals)
    out = np.zeros((len(exprs), u.shape[0]), dtype=float)
    for k, e in enumerate(exprs):
        e2 = str(e).replace("^", "**")
        out[k] = eval(e2, {"__builtins__": {}}, _safe_env_numpy(u, v))
    return out

def eval_expr(expr, uvals, vvals):
    u = np.asarray(uvals)
    v = np.asarray(vvals)
    e2 = str(expr).replace("^", "**")
    return eval(e2, {"__builtins__": {}}, _safe_env_numpy(u, v))

# JAX versions (used inside autodiff)
def _safe_env_jax(u, v):
    import jax.numpy as jnp
    return {
        "u": u, "v": v,
        "pi": jnp.pi,
        "sin": jnp.sin, "cos": jnp.cos, "tan": jnp.tan,
        "exp": jnp.exp, "sqrt": jnp.sqrt, "log": jnp.log,
        "abs": jnp.abs, "arctan2": jnp.arctan2,
        "sinh": jnp.sinh, "cosh": jnp.cosh, "tanh": jnp.tanh,
    }

def make_jax_expr(expr: str):
    expr2 = str(expr).replace("^", "**")
    def f(u, v):
        import jax.numpy as jnp  # local import for speed of import time
        return eval(expr2, {"__builtins__": {}}, _safe_env_jax(u, v))
    return f
