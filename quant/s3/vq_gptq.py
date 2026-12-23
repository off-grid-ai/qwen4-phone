"""GPTQ for multi-codebook VQ tiers (dXkY, G64, 4-bit scales, 16 books), used by mix_build.py --gptq-cap.

Books, the per-group book choice and the group scales come from vq.vq_multi on the imatrix-weighted weights (GPTVQ
style: fixed codebooks); then the d-tuples are re-chosen left to right with GPTQ error feedback through the upper
Cholesky factor of H^-1, so later columns absorb the error of earlier ones.
Hessians: H_e = sum over routed tokens of g^2 x x^T. An expert routed fewer than 4*C times gets blended toward the
all-token Hessian (every captured token, unweighted; LookAtMyQuant's dense-expert H), which keeps the column
correlations that the imatrix diagonal throws away.
"""
import torch
import vq

DEV = 'cuda'


def load_caps(caps, L, max_tokens=0):
    import numpy as np
    xs, ids, ws = [], [], []
    for d in caps.split(','):
        xs.append(np.fromfile(f'{d}/L{L:02d}.x16', np.float16)); ids.append(np.fromfile(f'{d}/L{L:02d}.ids', np.int32))
        ws.append(np.fromfile(f'{d}/L{L:02d}.w', np.float32))
    x = torch.from_numpy(np.concatenate(xs)).view(-1, 2048); i = torch.from_numpy(np.concatenate(ids)).view(-1, 8)
    w = torch.from_numpy(np.concatenate(ws)).view(-1, 8)
    if max_tokens: x, i, w = x[:max_tokens], i[:max_tokens], w[:max_tokens]
    return x.to(DEV), i.to(DEV).long(), w.to(DEV)


PRIOR = 0      # >0: always add PRIOR*C tokens' worth of the all-token Hessian (shrinkage toward the dense-expert H)


def expert_hessian(Xr, g, Xall, C, damp=0.01):
    """Xr (n,C) routed inputs, g (n,) gate weights, Xall (T,C) all-token inputs for this expert's input space."""
    n = Xr.shape[0]
    Xg = Xr * g.unsqueeze(1)
    H = Xg.T @ Xg
    if PRIOR:
        g2 = float((g ** 2).mean()) if n else 1.0
        H = H + PRIOR * C * g2 * (Xall.T @ Xall) / Xall.shape[0]
    elif n < 4 * C:
        lam = 1.0 - n / (4 * C)
        g2 = float((g ** 2).mean()) if n else 1.0
        Ha = (Xall.T @ Xall) / Xall.shape[0]
        H = H + lam * (4 * C) * g2 * Ha
    H += damp * torch.diagonal(H).mean() * torch.eye(C, device=DEV) + 1e-8 * torch.eye(C, device=DEV)
    return H


def choose_codes(W, H, CB, sel, scl, d, G=64):
    """W (E,R,C); H (E,C,C) damped Hessians, or None for plain weighted nearest (weights = imp, passed as H of shape (E,C));
    CB (16,K,d) int8-valued books; sel (E,R,ng) book ids; scl (E,R,ng) = D*s. Returns codes (E,R,C/d) long."""
    E, R, C = W.shape
    ng = C // G
    gptq = H is not None and H.dim() == 3
    W = W.clone(); codes = torch.empty(E, R, C // d, dtype=torch.long, device=DEV)
    if gptq:
        Lc = torch.linalg.cholesky(H)
        U = torch.linalg.cholesky(torch.cholesky_inverse(Lc), upper=True)
        dH = torch.diagonal(H, dim1=-2, dim2=-1).unsqueeze(1)                  # (E,1,C)
    else:
        dH = H.unsqueeze(1)                                                    # imatrix weights (E,1,C)
    for g in range(ng):
        c0, c1 = g * G, (g + 1) * G
        cand = CB[sel[:, :, g]] * scl[:, :, g, None, None]                     # (E,R,K,d)
        Err = torch.zeros(E, R, G, device=DEV) if gptq else None
        for p in range(G // d):
            j = c0 + p * d
            dist = ((W[:, :, j:j + d].unsqueeze(2) - cand) ** 2 * dH[:, :, j:j + d].unsqueeze(2)).sum(-1)   # (E,R,K)
            ci = dist.argmin(-1); codes[:, :, j // d] = ci
            if not gptq: continue
            q = torch.gather(cand, 2, ci.view(E, R, 1, 1).expand(E, R, 1, d)).squeeze(2)
            for t in range(d):
                col = j + t
                e = (W[:, :, col] - q[:, :, t]) / U[:, col, col].unsqueeze(1)
                Err[:, :, col - c0] = e
                if col + 1 < c1:
                    W[:, :, col + 1:c1] -= e.unsqueeze(-1) * U[:, col, col + 1:c1].unsqueeze(1)
        if gptq and c1 < C:
            W[:, :, c1:] -= torch.bmm(Err, U[:, c0:c1, c1:])
    return codes


def encode_tier(W, imp, d, k, Xin=None, eb=8):
    """Encode experts W (n,R,C) as dXkY. Xin(j) -> (Xr, g, Xall) for GPTQ codes; None = plain imatrix-weighted codes.
    Returns (blobs uint8 (n, bytes) on device, exact decoded weights (n,R,C))."""
    import nvq3_fmt
    cbs, sel, s_opt = vq.vq_multi(W, imp, vq.Cfg(d=d, k1=k, G=64, sbits=4, nc=16, iters=12, rounds=2), ret_state=True)
    books, D, s, _ = nvq3_fmt.quantize_state(cbs, sel, s_opt, d, k)
    CB = books.permute(0, 1, 2).float()                                        # (16,K,d)
    scl = D.float().unsqueeze(-1) * s
    codes = torch.empty(W.shape[0], W.shape[1], W.shape[2] // d, dtype=torch.long, device=DEV)
    for e0 in range(0, W.shape[0], eb):
        e1 = min(W.shape[0], e0 + eb)
        H = torch.stack([expert_hessian(*Xin(j), W.shape[-1]) for j in range(e0, e1)]) if Xin else imp[e0:e1]
        codes[e0:e1] = choose_codes(W[e0:e1], H, CB, sel[e0:e1], scl[e0:e1], d)
        del H
    blobs = nvq3_fmt.pack(books, D, s, sel, codes, d, k)
    M, Kd = W.shape[1], W.shape[2]
    return blobs, nvq3_fmt.decode(blobs, nvq3_fmt.fmt_code(f'd{d}k{k}'), M, Kd)
