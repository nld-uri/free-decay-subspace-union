"""Order-independent approximate union of validated per-resonance shape spans.

The returned basis minimizes the Frobenius reconstruction residual of the concatenated
orthonormal block bases for its dimension. A numerical tolerance is not an identification
error estimate and does not imply a forced-response error bound.
"""
import numpy as np

def stable_union(blocks, relative_tolerance=1e-8, absolute_tolerance=0.0):
    if not blocks:
        raise ValueError('At least one nonempty resonance block is required')
    cleaned=[]
    n=blocks[0].shape[0]
    for B in blocks:
        B=np.asarray(B,float)
        if B.ndim!=2 or B.shape[0]!=n or not B.shape[1] or not np.isfinite(B).all():
            raise ValueError('Each block must be a finite nonempty matrix with the same row count')
        # Each input is already a retained per-resonance orthonormal span; preserve that contract.
        if np.linalg.norm(B.T@B-np.eye(B.shape[1]),2)>1e-8:
            raise ValueError('Inputs must be orthonormal per-resonance block bases')
        cleaned.append(B)
    X=np.column_stack(cleaned)
    U,s,_=np.linalg.svd(X,full_matrices=False)
    cutoff=max(float(absolute_tolerance),float(relative_tolerance)*s[0])
    keep=s>cutoff
    Q=U[:,keep]
    return Q,{'singular_values':s,'cutoff':cutoff,'rank':int(keep.sum()),
              'discarded_spectral_norm':float(s[~keep][0]) if (~keep).any() else 0.0,
              'discarded_frobenius_norm':float(np.linalg.norm(s[~keep]))}

def complete_with_modes(Q, ordered_modes, target_dimension, tolerance=1e-8):
    """Append residual linear-modal directions without changing the extracted span.

    target_dimension is a separately chosen comparison/model-order parameter; it is not
    inferred by the union algorithm. Inputs must use the same mass-normalized coordinates.
    """
    Q=np.asarray(Q,float).copy();V=np.asarray(ordered_modes,float)
    if target_dimension<Q.shape[1] or target_dimension>Q.shape[0]:
        raise ValueError('Target dimension must lie between the extracted rank and ambient dimension')
    for v in V.T:
        if Q.shape[1]>=target_dimension:break
        u=v.copy()
        for _ in range(2):u-=Q@(Q.T@u)
        if np.linalg.norm(u)>tolerance*np.linalg.norm(v):Q=np.column_stack([Q,u/np.linalg.norm(u)])
    if Q.shape[1]!=target_dimension:raise ValueError('Linear modes did not supply enough independent completion directions')
    return Q
