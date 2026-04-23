import numpy as np


def ConvertToPolar(df,prefix):
    # convert the px, py, pz columns with given prefix to polar coordinates (pt, eta, phi)
    px = df[f'{prefix}x']
    py = df[f'{prefix}y']
    pz = df[f'{prefix}z']

    pt = np.sqrt(px**2 + py**2)
    p = np.sqrt(px**2 + py**2 + pz**2)
    # to avoid division by zero
    theta = np.arccos(np.clip(pz / p, -1.0, 1.0))
    eta = -np.log(np.tan(theta / 2))
    phi = np.arctan2(py, px)

    df[f'{prefix}_pt'] = pt
    df[f'{prefix}_eta'] = eta
    df[f'{prefix}_phi'] = phi

    # drop the original x, y, z columns
    df = df.drop(columns=[f'{prefix}x', f'{prefix}y', f'{prefix}z'])

    return df


def ConvertToCartesian(df,prefix):
    # convert the pt, eta, phi columns with given prefix to cartesian coordinates (px, py, pz)
    pt = df[f'{prefix}_pt']
    eta = df[f'{prefix}_eta']
    phi = df[f'{prefix}_phi']

    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)

    df[f'{prefix}x'] = px
    df[f'{prefix}y'] = py
    df[f'{prefix}z'] = pz

    # drop the original pt, eta, phi columns
    df = df.drop(columns=[f'{prefix}_pt', f'{prefix}_eta', f'{prefix}_phi'])

    return df


def _get_vec(df, pref: str) -> np.ndarray:
    """Return (N,3) array from columns {pref}px, {pref}py, {pref}pz."""
    return np.stack(
        [df[f"{pref}px"].to_numpy(),
         df[f"{pref}py"].to_numpy(),
         df[f"{pref}pz"].to_numpy()],
        axis=1
    ).astype(float)


def _build_nrk_basis_from_visible_tau(df, pi_prefix: str, pi0_prefix: str, eps: float = 1e-12):
    """
    Build event-by-event orthonormal basis (n_hat, r_hat, k_hat) using:
      p_hat = (0,0,-1)
      k_hat = unit(pi + pi0)
      n_hat = unit(p_hat x k_hat)
      r_hat = unit(p_hat - k_hat (p_hat·k_hat))
    Returns:
      n, r, k as (N,3) arrays
    """
    v_vis = _get_vec(df, pi_prefix) + _get_vec(df, pi0_prefix)

    k_norm = np.linalg.norm(v_vis, axis=1, keepdims=True)
    k = np.where(k_norm > eps, v_vis / k_norm, 0.0)

    N = len(df)
    p = np.zeros((N, 3), dtype=float)
    p[:, 2] = -1.0

    n = np.cross(p, k)
    n_norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(n_norm > eps, n / n_norm, 0.0)

    cosTheta = np.sum(p * k, axis=1, keepdims=True)
    r = p - k * cosTheta
    r_norm = np.linalg.norm(r, axis=1, keepdims=True)
    r = np.where(r_norm > eps, r / r_norm, 0.0)

    return n, r, k


def ConvertToOrthonormalNRK(
    df,
    prefix_to_convert: str,
    pi_prefix: str,
    pi0_prefix: str,
    out_prefix = None,
    drop_xyz: bool = True,
    eps: float = 1e-12,
    keep_basis: bool = False,
):
    if out_prefix is None:
        out_prefix = prefix_to_convert

    n, r, k = _build_nrk_basis_from_visible_tau(df, pi_prefix, pi0_prefix, eps=eps)
    v = _get_vec(df, prefix_to_convert)

    df[f"{out_prefix}n"] = np.sum(v * n, axis=1)
    df[f"{out_prefix}r"] = np.sum(v * r, axis=1)
    df[f"{out_prefix}k"] = np.sum(v * k, axis=1)

    if keep_basis:
        for i, comp in enumerate(["x", "y", "z"]):
            df[f"{out_prefix}n{comp}"] = n[:, i]
            df[f"{out_prefix}r{comp}"] = r[:, i]
            df[f"{out_prefix}k{comp}"] = k[:, i]

    if drop_xyz:
        df = df.drop(columns=[f"{prefix_to_convert}px", f"{prefix_to_convert}py", f"{prefix_to_convert}pz"])

    return df
