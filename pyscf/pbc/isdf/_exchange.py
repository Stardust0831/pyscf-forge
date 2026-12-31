# Copyright 2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exchange convolution and spatially blocked ISDF contractions."""

import numpy as np
from scipy import fft as spfft
from scipy.spatial import cKDTree

from pyscf import __config__, lib
from ._pivots import _voronoi

BLOCK_SIZE = getattr(__config__, 'pbc_isdf_block_size', 128)
MIN_BLOCKS = getattr(__config__, 'pbc_isdf_min_blocks', 3)
AO_TOL = getattr(__config__, 'pbc_isdf_ao_tol', 1e-12)
KERNEL_TOL = getattr(__config__, 'pbc_isdf_kernel_tol', 1e-12)


def _kfft(a, mesh, inverse=False):
    transform = spfft.ifftn if inverse else spfft.fftn
    return transform(a.reshape(*mesh, *a.shape[1:]), axes=(0, 1, 2), overwrite_x=True).reshape(a.shape)


def _block_size(max_memory, elements):
    available = (max_memory - lib.current_memory()[0]) * 2**20
    return max(1, int(available // (np.dtype(complex).itemsize * elements)))


def _convolve(pair, v, kmesh, index):
    """Convolve over the leading k axis, broadcasting over density sets."""
    if len(pair) == 1 and np.isrealobj(v):
        pair *= v
        return pair
    if kmesh:
        pair = _kfft(pair, kmesh)
        pair *= v
        return _kfft(pair, kmesh, inverse=True)
    return np.asarray([np.einsum('k...pq,k...pq->...pq', pair, v[row]) for row in index])


def exchange(x, xd, kernel, kmesh, index, max_memory):
    """Contract independent blocks of interpolation rows, retaining complex D."""
    nk, p, _ = x.shape
    xh = x.conj().transpose(0, 2, 1)
    out = np.zeros_like(xd, dtype=complex)
    for i, j in lib.prange(0, p, _block_size(max_memory, 3 * nk * p)):
        pair = _convolve(xd[:, i:j] @ xh, kernel[:, i:j], kmesh, index)
        out[:, i:j] = pair @ x
    return xh @ out


class _Block:
    def __init__(self, points, x, tol):
        self.points = points
        active = abs(x).max(axis=(0, 1)) > tol
        self.aos = slice(None) if active.all() else np.flatnonzero(active)
        self.x = np.ascontiguousarray(x[:, :, self.aos])
        # Bound both transformations between AO and interpolation space.
        ax = abs(self.x)
        self.bound = ax.sum(axis=1).max(initial=0) * ax.sum(axis=2).max()


def spatial_blocks(cell, coords, x, tol):
    """Group nearby Voronoi cells, splitting large groups into balanced tiles."""
    nblocks = (len(coords) + BLOCK_SIZE - 1) // BLOCK_SIZE
    if nblocks < MIN_BLOCKS:
        return None
    centers = (cell.get_scaled_atom_coords() % 1) @ cell.lattice_vectors()
    order = cKDTree(centers, leafsize=1).indices.argsort()
    points = order[_voronoi(cell, coords)].argsort(kind='stable')
    return [_Block(p, x[:, p], min(AO_TOL, tol)) for p in np.array_split(points, nblocks)]


def block_kernel(blocks, v, nk, kmesh, omega, tol):
    """Store only kept blocks. Measure max |V_q| before k convolution."""
    rows = []
    for a in blocks:
        row = []
        va = v[:, a.points]
        for b in blocks:
            ab = np.ascontiguousarray(va[:, :, b.points])
            norm = abs(ab).max()
            if omega < 0 and norm < min(KERNEL_TOL, tol):
                continue
            if kmesh and nk > 1:
                # V(-q) = V(q)* makes its discrete transform real.
                ab = _kfft(ab, kmesh).real.copy()
            ab /= nk
            row.append((b, norm, ab))
        rows.append(row)
    return rows


def _charge(blocks, dm, kernel, kmesh, p, kernel_nk):
    nk, nset = dm.shape[:2]
    rho = np.empty((nset, p), dtype=dm.dtype)
    for a in blocks:
        local = dm[:, :, a.aos, :][:, :, :, a.aos]
        xd = a.x[:, None] @ local
        rho[:, a.points] = np.einsum('kspi,kpi->sp', xd, a.x.conj()) / nk
    potential = np.zeros_like(rho)
    for a, row in zip(blocks, kernel):
        va = np.zeros((nset, len(a.points)), dtype=dm.dtype)
        for b, _, v in row:
            # Even a single q=0 block can represent several equivalent k points.
            if kernel_nk == 1:
                v0 = v[0]
            elif kmesh:
                v0 = v.sum(axis=0)
            else:
                v0 = v[0].real * kernel_nk
            va += rho[:, b.points] @ v0.T
        potential[:, a.points] = va
    return potential


def contract(df, dms, with_j, with_k):
    """Apply all directed block pairs to a memory-limited batch at once.

    Let r_A and c_A be the largest absolute row and column sums of X_A
    over k. An element of X_A D_AB X_B^H is bounded by r_A r_B max|D_AB|.
    The normalized k sum contributes at most max|V_AB| and projection back
    to the AOs multiplies this bound by c_A c_B.
    """
    blocks = df._blocks
    omega = df.cell.omega
    kmesh = df.kmesh if df.use_fft else None
    nk, nao = dms.shape[1:3]
    size = max(len(a.points) for a in blocks)
    # Space for reordered D, the two AO panels and the convolution buffers.
    batch = _block_size(df.max_memory, nk * (nao**2 + 2 * size * nao + 3 * size**2))
    dtype = np.result_type(dms, blocks[0].x)
    vj = np.zeros_like(dms, dtype=dtype) if with_j else None
    vk = np.zeros_like(dms, dtype=dtype) if with_k else None
    kernel_nk = nk if omega in df._k else 1
    for i, j in lib.prange(0, len(dms), batch):
        dm = np.asarray(dms[i:j, df._order], dtype=dtype).swapaxes(0, 1)
        if with_j:
            potential = _charge(blocks, dm, df._j[omega], kmesh, len(df.pivots), kernel_nk)
        for ia, a in enumerate(blocks):
            xh = a.x.conj().transpose(0, 2, 1)[:, None]
            if with_j:
                weighted = potential[None, :, a.points, None] * a.x[:, None]
                local = (xh @ weighted)[df._inverse].swapaxes(0, 1)
                if isinstance(a.aos, slice):
                    vj[i:j] += local
                else:
                    vj[i:j, :, a.aos[:, None], a.aos] += local
            if not with_k:
                continue
            da = dm[:, :, a.aos, :]
            xd = a.x[:, None] @ da
            out = np.zeros_like(xd)
            if omega >= 0:
                # The maximum is over all k and all densities in this batch.
                # Keep D[I_A, I_B] and D[I_B, I_A] independent for hermi=0.
                bound = abs(da).max(axis=(0, 1, 2), initial=0) * a.bound
            for b, norm, v in df._k[omega][ia]:
                if omega >= 0 and bound[b.aos].max(initial=0) * b.bound * norm < df.screen_tol:
                    continue
                pair = xd[:, :, :, b.aos] @ b.x.conj().transpose(0, 2, 1)[:, None]
                pair = _convolve(pair, v[:, None], kmesh, df._index)
                out[:, :, :, b.aos] += pair @ b.x[:, None]
            vk[i:j, :, a.aos, :] += (xh @ out)[df._inverse].swapaxes(0, 1)
    return vj, vk
