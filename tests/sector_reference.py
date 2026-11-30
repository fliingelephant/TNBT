"""Dense MPS/MPO contractions in the four local ket/bra occupation states."""
import numpy as np


def dense_root(blocks, charges, edges):
    """Embed charge storage in the direct sum of the virtual spaces."""
    _, bond, arm, _ = blocks.shape
    size = len(charges) * bond
    root = np.zeros((4, size, arm, size), dtype=blocks.dtype)
    for block, (p, q) in zip(blocks, edges, strict=True):
        i, j = charges.index(p)*bond, charges.index(q)*bond
        occupation = 2*(q[0]-p[0]) + q[1]-p[1]
        root[occupation, i:i+bond, :, j:j+bond] = block
    return root


def dense_mpo(site, width, leg):
    identity = np.eye(2)
    number = np.diag([0., 1.])
    raise_ = np.array([[0., 0.], [1., 0.]])
    mpo = np.zeros((4, width, 4, width, 4, 4), complex)
    for (l, r), value in site.items():
        op = (number if (l, r) == (0, 3) else identity if l == r else
              raise_ if (l, r) in ((0, 2), (1, 3)) else raise_.T)
        physical = np.kron(identity, op) if leg else np.kron(op, identity)
        value = np.asarray(value).conj() if leg else np.asarray(value)
        mpo[l, :value.shape[0], r, :value.shape[1]] = value[:, :, None, None]*physical
    return mpo.reshape(4*width, 4*width, 4, 4)


def dense_environments(roots, operators, reverse=False):
    """Return the directed MPO contractions, including the implicit identity channel."""
    width = operators[0].shape[0] // 4
    size = roots[0].shape[1]
    boundary = 3*width if reverse else 0
    env = np.zeros((4*width, size, size), complex)
    env[boundary] = np.eye(size)
    results = [env]
    for root, op in zip(roots, operators, strict=True):
        if reverse:
            env = np.einsum('vzw,oxaz,uvop,pyaw->uxy', env, root.conj(), op, root, optimize=True)
        else:
            env = np.einsum('uxy,oxaz,uvop,pyaw->vzw', env, root.conj(), op, root, optimize=True)
        env[boundary] = np.eye(size)
        results.append(env)
    return results


def charge_environment(env, charges, leg, reverse=False):
    """Extract each charge-conserving block and omit the implicit identity."""
    width, bond = env.shape[0]//4, env.shape[1]//len(charges)
    out = np.zeros((4, len(charges), bond, width, bond), env.dtype)
    for channel, change in enumerate((0, -1, 1, 0)):
        if channel == (3 if reverse else 0):
            continue
        for i, q in enumerate(charges):
            source = list(q)
            source[leg] -= change
            if tuple(source) in charges:
                j = charges.index(tuple(source))
                block = env[channel*width:(channel+1)*width, i*bond:(i+1)*bond, j*bond:(j+1)*bond]
                out[channel, i] = block.transpose(1, 0, 2)
    return out
