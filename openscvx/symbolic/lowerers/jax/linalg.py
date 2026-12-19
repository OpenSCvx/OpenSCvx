"""JAX visitors for linear algebra expressions.

Visitors: Transpose, Diag, Sum, Inv, Norm

Lowers the linear-algebra AST nodes to JAX functions over ``jnp`` and
``jnp.linalg``. ``Sum`` reduces over all elements; ``Norm`` translates the
node's symbolic ``ord`` (including the string forms ``"inf"``/``"-inf"``/``"fro"``)
to the value ``jnp.linalg.norm`` expects. ``Inv`` lowers to a full matrix inverse
here — a node the CVXPy backend rejects as non-convex.
"""

import jax
import jax.numpy as jnp

# Expression types to handle — uncomment as you paste visitors:
from openscvx.symbolic.expr.linalg import Diag, Inv, Norm, Sum, Transpose
from openscvx.symbolic.lowerers.jax._registry import visitor  # noqa: F401


@jax.custom_jvp
def _vector_norm2(v):
    """Euclidean norm whose JVP is defined at the origin.

    ``jnp.linalg.norm`` uses ``v / ||v||``, which is ``0/0`` at ``v = 0``.
    Those NaNs leak through inactive CTCS penalties (``0 * NaN``) into
    structurally zero entries of ``A_d``, and CVXPY then rejects the
    sparsity pattern. The zero vector is a valid subgradient at the origin.
    """
    return jnp.linalg.norm(v)


@_vector_norm2.defjvp
def _vector_norm2_jvp(primals, tangents):
    (v,) = primals
    (dv,) = tangents
    n = jnp.linalg.norm(v)
    # Keep 1/n out of a where-false branch: reverse-mode transposes the
    # JVP, and ``(v · dv) / n`` is 0/0 at the origin.
    inv_n = jnp.where(n > 0, 1.0 / n, 0.0)
    return n, jnp.vdot(v, dv) * inv_n


@visitor(Transpose)
def _visit_transpose(lowerer, node: Transpose):
    """Lower matrix transpose to JAX function."""
    f = lowerer.lower(node.operand)
    return lambda x, u, node, params: jnp.transpose(f(x, u, node, params))


@visitor(Diag)
def _visit_diag(lowerer, node: Diag):
    """Lower diagonal matrix construction to JAX function."""
    f = lowerer.lower(node.operand)
    return lambda x, u, node, params: jnp.diag(f(x, u, node, params))


@visitor(Sum)
def _visit_sum(lowerer, node: Sum):
    """Lower sum reduction to JAX function (sums all elements)."""
    f = lowerer.lower(node.operand)
    return lambda x, u, node, params: jnp.sum(f(x, u, node, params))


@visitor(Inv)
def _visit_inv(lowerer, node: Inv):
    """Lower matrix inverse to JAX function.

    Computes the inverse of a square matrix using jnp.linalg.inv.
    Supports batched inputs with shape (..., M, M).

    Args:
        node: Inv expression node

    Returns:
        Function (x, u, node, params) -> inverse of operand matrix
    """
    f = lowerer.lower(node.operand)
    return lambda x, u, node, params: jnp.linalg.inv(f(x, u, node, params))


@visitor(Norm)
def _visit_norm(lowerer, node: Norm):
    """Lower norm operation to JAX function.

    Converts symbolic norm to jnp.linalg.norm with appropriate ord parameter.
    Handles string ord values like "inf", "-inf", "fro".

    Args:
        node: Norm expression node with ord attribute

    Returns:
        Function (x, u, node, params) -> norm of operand
    """
    f = lowerer.lower(node.operand)
    ord_val = node.ord

    if ord_val == "inf":
        jax_ord = jnp.inf
    elif ord_val == "-inf":
        jax_ord = -jnp.inf
    else:
        jax_ord = ord_val

    # Vector Euclidean / Frobenius: finite JVP at 0. Matrix ``ord=2`` is the
    # spectral norm — its JVP is not ``⟨M, dM⟩ / ‖M‖_F``, so leave that to JAX.
    if jax_ord in (None, 2, "fro"):

        def _norm(x, u, node, params):
            v = f(x, u, node, params)
            if jax_ord == "fro":
                return _vector_norm2(jnp.ravel(v))
            if getattr(v, "ndim", 1) <= 1:
                return _vector_norm2(v)
            return jnp.linalg.norm(v, ord=2 if jax_ord == 2 else None)

        return _norm

    return lambda x, u, node, params: jnp.linalg.norm(f(x, u, node, params), ord=jax_ord)
