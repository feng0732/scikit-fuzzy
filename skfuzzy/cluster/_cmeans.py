"""
cmeans.py : Fuzzy C-means clustering algorithm.
"""
import numpy as np
from scipy.spatial.distance import cdist

from .normalize_columns import normalize_columns, normalize_power_columns


def _cmeans0(data, u_old, c, m, metric):
    """
    Single step in generic fuzzy c-means clustering algorithm.

    Modified from Ross, Fuzzy Logic w/Engineering Applications (2010),
    pages 352-353, equations 10.28 - 10.35.

    Parameters inherited from cmeans()
    """
    # Normalizing, then eliminating any potential zero values.
    u_old = normalize_columns(u_old)
    # normalize_columns returns a fresh array, so clamp it in place.
    np.fmax(u_old, np.finfo(np.float64).eps, out=u_old)

    um = u_old ** m

    # Calculate cluster centers
    data = data.T
    cntr = um.dot(data) / np.atleast_2d(um.sum(axis=1)).T

    d = _distance(data, cntr, metric)
    # d comes from cdist and is freshly allocated; clamp in place.
    np.fmax(d, np.finfo(np.float64).eps, out=d)

    jm = (um * d ** 2).sum()

    u = normalize_power_columns(d, - 2. / (m - 1))

    return cntr, u, jm, d


def _distance(data, centers, metric='euclidean'):
    """
    Euclidean distance from each point to each cluster center.

    Parameters
    ----------
    data : 2d array (N x Q)
        Data to be analyzed. There are N data points.
    centers : 2d array (C x Q)
        Cluster centers. There are C clusters, with Q features.
    metric: string
        By default is set to euclidean. Passes any option accepted by
        ``scipy.spatial.distance.cdist``.
    Returns
    -------
    dist : 2d array (C x N)
        Euclidean distance from each point, to each cluster center.

    See Also
    --------
    scipy.spatial.distance.cdist
    """
    return cdist(data, centers, metric=metric).T


_CONVERGENCE_ALIASES = {
    # Historical Frobenius norm of the membership update.
    'norm': False,
    'l2': False,
    'frobenius': False,
    'legacy': False,
    'original': False,
    'total': False,
    # Duplicate-insensitive root-mean-square change.
    'rms': True,
    'mean': True,
    'average': True,
    'per_observation': True,
    'per_sample': True,
    'normalized': True,
    'normalised': True,
    'normalize': True,
    'normalise': True,
    'relative': True,
    'duplicate_invariant': True,
    'duplication_invariant': True,
    'sample_invariant': True,
}

# Alternative keyword spellings accepted for the convergence convention.
_KWARG_CONVERGENCE_ALIASES = {
    'normalized_error': 'normalize_error',
    'normalized_convergence': 'normalize_error',
    'normalize_convergence': 'normalize_error',
    'error_normalization': 'normalize_error',
    'error_norm': 'normalize_error',
    'conv_norm': 'normalize_error',
    'duplicate_invariant': 'normalize_error',
    'duplication_invariant': 'normalize_error',
    'duplicate_invariance': 'normalize_error',
    'sample_invariant': 'normalize_error',
    'convergence_mode': 'convergence',
    'convergence_norm': 'convergence',
    'error_mode': 'convergence',
    'error_convention': 'convergence',
    'norm': 'convergence',
}


def _resolve_convergence(normalize_error, convergence, kwargs):
    """
    Normalize the convergence-convention keyword arguments.

    ``normalize_error`` (bool) is the primary switch; ``convergence``
    accepts the string values ``'norm'`` (historical) and ``'rms'``
    (duplicate-insensitive).  A handful of alternative keyword spellings
    are accepted for convenience.  Unknown keywords raise ``TypeError`` and
    contradictory settings raise ``ValueError``.
    """
    if normalize_error is None:
        normalize_error = False
    else:
        normalize_error = _convergence_value(normalize_error)

    for key in list(kwargs):
        target = _KWARG_CONVERGENCE_ALIASES.get(key)
        if target is None:
            raise TypeError("unexpected keyword argument %r" % (key,))

        value = kwargs.pop(key)
        if target == 'normalize_error':
            requested = _convergence_value(value)
            if normalize_error and not requested:
                raise ValueError("conflicting convergence options: %r=%r "
                                 "with normalize_error=%r"
                                 % (key, value, normalize_error))
            normalize_error = normalize_error or requested
        else:
            if convergence is not None and (
                    _convergence_value(convergence)
                    != _convergence_value(value)):
                raise ValueError("conflicting convergence options: %r=%r "
                                 "with convergence=%r"
                                 % (key, value, convergence))
            convergence = value

    if convergence is None:
        return normalize_error

    requested = _convergence_value(convergence)

    if normalize_error and not requested:
        raise ValueError("conflicting convergence options: "
                         "normalize_error=True with convergence=%r"
                         % (convergence,))

    return requested or normalize_error


def _convergence_value(value):
    """Map a convergence-convention spelling to a boolean."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        try:
            return _CONVERGENCE_ALIASES[value.lower()]
        except KeyError:
            pass
    raise ValueError("convergence must be 'norm' or 'rms', got %r"
                     % (value,))


def _cmeans0_normalized(data, u_old, c, m, metric):
    """
    Single fuzzy c-means step with the duplicate-insensitive convergence.

    Mathematically identical to ``_cmeans0``, but structured to keep the
    working memory bounded: the normalized membership, the powered
    membership and the distance matrix are the only full-sized arrays that
    live at the same time, and the membership-update magnitude is computed
    in the powered-membership buffer once it is no longer needed.

    Returns the same ``(cntr, u, jm, d)`` tuple as ``_cmeans0`` plus the
    root-mean-square change of the partition matrix.
    """
    eps = np.finfo(np.float64).eps

    # normalize_columns returns a fresh array, so in-place work below is
    # safe and the caller's membership is never modified.
    um = normalize_columns(u_old)
    np.fmax(um, eps, out=um)
    np.power(um, m, out=um)

    data = data.T
    cntr = um.dot(data) / np.atleast_2d(um.sum(axis=1)).T

    d = _distance(data, cntr, metric)
    np.fmax(d, eps, out=d)

    # No full-sized product temporaries: the three-operand reduction is the
    # same objective sum(um * d**2).
    jm = np.einsum('ij,ij,ij->', um, d, d)

    u = normalize_power_columns(d, - 2. / (m - 1))

    # ``um`` is no longer needed; reuse it as scratch for the update.
    np.subtract(u, u_old, out=um)
    rms_error = np.sqrt(np.einsum('ij,ij->', um, um) / um.size)

    return cntr, u, jm, d, rms_error


def _cmeans_predict0_normalized(test_data, cntr, u_old, c, m, metric):
    """
    Prediction step with the duplicate-insensitive convergence.

    Same relationship to ``_cmeans_predict0`` as ``_cmeans0_normalized`` has
    to ``_cmeans0``: identical arithmetic, bounded temporaries, and the
    root-mean-square membership change appended to the usual return tuple.
    """
    eps = np.finfo(np.float64).eps

    um = normalize_columns(u_old)
    np.fmax(um, eps, out=um)
    np.power(um, m, out=um)

    test_data = test_data.T
    d = _distance(test_data, cntr, metric)
    np.fmax(d, eps, out=d)

    jm = np.einsum('ij,ij,ij->', um, d, d)

    u = normalize_power_columns(d, - 2. / (m - 1))
    np.subtract(u, u_old, out=um)
    rms_error = np.sqrt(np.einsum('ij,ij->', um, um) / um.size)

    return u, jm, d, rms_error


def _fp_coeff(u):
    """
    Fuzzy partition coefficient `fpc` relative to fuzzy c-partitioned
    matrix `u`. Measures 'fuzziness' in partitioned clustering.

    Parameters
    ----------
    u : 2d array (C, N)
        Fuzzy c-partitioned matrix; N = number of data points and C = number
        of clusters.

    Returns
    -------
    fpc : float
        Fuzzy partition coefficient.

    """
    n = u.shape[1]

    return np.trace(u.dot(u.T)) / float(n)


def cmeans(data, c, m, error, maxiter,
           metric='euclidean',
           init=None, seed=None,
           normalize_error=False, convergence=None, **kwargs):
    """
    Fuzzy c-means clustering algorithm [1].

    Parameters
    ----------
    data : 2d array, size (S, N)
        Data to be clustered.  N is the number of data sets; S is the number
        of features within each sample vector.
    c : int
        Desired number of clusters or classes.
    m : float
        Array exponentiation applied to the membership function u_old at each
        iteration, where U_new = u_old ** m.
    error : float
        Stopping criterion; stop early if the norm of (u[p] - u[p-1]) < error.
    maxiter : int
        Maximum number of iterations allowed.
    metric: string
        By default is set to euclidean. Passes any option accepted by
        ``scipy.spatial.distance.cdist``.
    init : 2d array, size (c, N)
        Initial fuzzy c-partitioned matrix. If none provided, algorithm is
        randomly initialized.
    seed : int
        If provided, sets random seed of init. No effect if init is
        provided. Mainly for debug/testing purposes.
    normalize_error : bool, optional
        Convergence convention.  If False (default) the stopping rule uses
        the historical Frobenius norm ``||u[p] - u[p-1]|| < error``.  If
        True, the norm is replaced by the root-mean-square change of the
        partition matrix, ``sqrt(mean((u[p] - u[p-1]) ** 2)) < error``.
        The threshold is compared against a different quantity, so the same
        numerical ``error`` is not directly comparable between conventions.
        With the RMS convention, complete duplication of the observations
        does not change the iteration at which the stopping rule fires, and
        the resulting centers and memberships agree to floating point
        accuracy.  All returned statistics keep their usual meaning for the
        sample actually supplied.
    convergence : {None, 'norm', 'rms'}, optional
        Alternative spelling of ``normalize_error``.  ``'norm'`` selects the
        historical stopping rule and ``'rms'`` the duplicate-insensitive
        rule.  ``None`` (default) leaves the choice to ``normalize_error``.
        When both are supplied they must agree.

    Returns
    -------
    cntr : 2d array, size (c, S)
        Cluster centers.  Data for each center along each feature provided
        for every cluster (of the `c` requested clusters).
    u : 2d array, (c, N)
        Final fuzzy c-partitioned matrix.
    u0 : 2d array, (c, N)
        Initial guess at fuzzy c-partitioned matrix (either provided init or
        random guess used if init was not provided).
    d : 2d array, (c, N)
        Final Euclidian distance matrix.
    jm : 1d array, length P
        Objective function history.
    p : int
        Number of iterations run.
    fpc : float
        Final fuzzy partition coefficient.


    Notes
    -----
    The algorithm implemented is from Ross et al. [1]_.

    By default the stopping rule uses the Frobenius norm of the change in
    the partition matrix.  Because that norm grows with the number of
    observations, replicating the data makes the same ``error`` threshold
    correspond to a smaller per-observation change, so clustering stops
    later and the final centers shift slightly.  With
    ``normalize_error=True`` (or ``convergence='rms'``) the iteration
    compares the root-mean-square change instead; this quantity does not
    grow with the sample count, so a completely replicated data set stops
    after the same number of iterations and yields the same centers and
    memberships.  The objective history ``jm`` and the partition
    coefficient ``fpc`` keep their usual definitions in terms of the sample
    supplied, so ``jm`` scales with the number of observations and ``fpc``
    does not.

    Fuzzy C-Means has a known problem with high dimensionality datasets, where
    the majority of cluster centers are pulled into the overall center of
    gravity. If you are clustering data with very high dimensionality and
    encounter this issue, another clustering method may be required. For more
    information and the theory behind this, see Winkler et al. [2]_.

    References
    ----------
    .. [1] Ross, Timothy J. Fuzzy Logic With Engineering Applications, 3rd ed.
           Wiley. 2010. ISBN 978-0-470-74376-8 pp 352-353, eq 10.28 - 10.35.

    .. [2] Winkler, R., Klawonn, F., & Kruse, R. Fuzzy c-means in high
           dimensional spaces. 2012. Contemporary Theory and Pragmatic
           Approaches in Fuzzy Computing Utilization, 1.
    """
    # Setup u0
    normalize_error = _resolve_convergence(normalize_error, convergence,
                                          kwargs)

    if init is None:
        if seed is not None:
            np.random.seed(seed=seed)
        n = data.shape[1]
        u0 = np.random.rand(c, n)
        u0 = normalize_columns(u0)
        init = u0.copy()
    u0 = init
    u = np.fmax(u0, np.finfo(np.float64).eps)

    # Initialize loop parameters
    jm = []
    p = 0

    # Main cmeans loop
    while p < maxiter:
        # Release the previous distance matrix before computing the next
        # one; it would otherwise stay alive while the new matrix is
        # allocated, raising the peak by one full-sized array.  Only the
        # final ``d`` is returned, so nothing observable is lost.
        d = None
        if normalize_error:
            cntr, u, Jjm, d, update = _cmeans0_normalized(
                data, u, c, m, metric)
        else:
            u2 = u.copy()
            [cntr, u, Jjm, d] = _cmeans0(data, u2, c, m, metric)
        jm.append(Jjm)
        p += 1

        # Stopping rule
        if normalize_error:
            if update < error:
                break
        elif np.linalg.norm(u - u2) < error:
            break

    jm = np.asarray(jm)

    # Final calculations
    if normalize_error:
        error = update
    else:
        error = np.linalg.norm(u - u2)
    fpc = _fp_coeff(u)

    return cntr, u, u0, d, jm, p, fpc


def cmeans_predict(test_data, cntr_trained, m, error, maxiter,
                   metric='euclidean',
                   init=None,
                   seed=None,
                   normalize_error=False, convergence=None, **kwargs):
    """
    Prediction of new data in given a trained fuzzy c-means framework [1].

    Parameters
    ----------
    test_data : 2d array, size (S, N)
        New, independent data set to be predicted based on trained c-means
        from ``cmeans``. N is the number of data sets; S is the number of
        features within each sample vector.
    cntr_trained : 2d array, size (c, S)
        Location of trained centers from prior training c-means.
    m : float
        Array exponentiation applied to the membership function u_old at each
        iteration, where U_new = u_old ** m.
    error : float
        Stopping criterion; stop early if the norm of (u[p] - u[p-1]) < error.
    maxiter : int
        Maximum number of iterations allowed.
    metric: string
        By default is set to euclidean. Passes any option accepted by
        ``scipy.spatial.distance.cdist``.
    init : 2d array, size (c, N)
        Initial fuzzy c-partitioned matrix. If none provided, algorithm is
        randomly initialized.
    seed : int
        If provided, sets random seed of init. No effect if init is
        provided. Mainly for debug/testing purposes.
    normalize_error : bool, optional
        Convergence convention, interpreted exactly as in ``cmeans``.  If
        False (default) the historical Frobenius norm stopping rule is used;
        if True the root-mean-square change of the partition matrix is used,
        which is unchanged when the test observations are completely
        duplicated.  The trained centers remain fixed, so duplicate-
        insensitive convergence here simply means the membership update is
        normalized the same way as during fitting.
    convergence : {None, 'norm', 'rms'}, optional
        Alternative spelling of ``normalize_error``; see ``cmeans``.

    Returns
    -------
    u : 2d array, (c, N)
        Final fuzzy c-partitioned matrix.
    u0 : 2d array, (c, N)
        Initial guess at fuzzy c-partitioned matrix (either provided init or
        random guess used if init was not provided).
    d : 2d array, (c, N)
        Final Euclidian distance matrix.
    jm : 1d array, length P
        Objective function history.
    p : int
        Number of iterations run.
    fpc : float
        Final fuzzy partition coefficient.

    Notes
    -----
    Ross et al. [1]_ did not include a prediction algorithm to go along with
    fuzzy c-means. This prediction algorithm works by repeating the clustering
    with fixed centers, then efficiently finds the fuzzy membership at all
    points.

    References
    ----------
    .. [1] Ross, Timothy J. Fuzzy Logic With Engineering Applications, 3rd ed.
           Wiley. 2010. ISBN 978-0-470-74376-8 pp 352-353, eq 10.28 - 10.35.
    """
    c = cntr_trained.shape[0]

    # Validate the convergence options before consuming random numbers.
    normalize_error = _resolve_convergence(normalize_error, convergence,
                                          kwargs)

    # Setup u0
    if init is None:
        if seed is not None:
            np.random.seed(seed=seed)
        n = test_data.shape[1]
        u0 = np.random.rand(c, n)
        u0 = normalize_columns(u0)
        init = u0.copy()
    u0 = init
    u = np.fmax(u0, np.finfo(np.float64).eps)

    # Initialize loop parameters
    jm = []
    p = 0

    # Main cmeans loop
    while p < maxiter:
        # Release the previous distance matrix before computing the next one
        # (see cmeans); only the final ``d`` is returned.
        d = None
        if normalize_error:
            u, Jjm, d, update = _cmeans_predict0_normalized(
                test_data, cntr_trained, u, c, m, metric)
        else:
            u2 = u.copy()
            [u, Jjm, d] = _cmeans_predict0(test_data, cntr_trained, u2, c, m,
                                           metric)
        jm.append(Jjm)
        p += 1

        # Stopping rule
        if normalize_error:
            if update < error:
                break
        elif np.linalg.norm(u - u2) < error:
            break

    jm = np.asarray(jm)

    # Final calculations
    if normalize_error:
        error = update
    else:
        error = np.linalg.norm(u - u2)
    fpc = _fp_coeff(u)

    return u, u0, d, jm, p, fpc


def _cmeans_predict0(test_data, cntr, u_old, c, m, metric):
    """
    Single step in fuzzy c-means prediction algorithm. Clustering algorithm
    modified from Ross, Fuzzy Logic w/Engineering Applications (2010)
    p.352-353, equations 10.28 - 10.35, but this method to generate fuzzy
    predictions was independently derived by Josh Warner.

    Parameters inherited from cmeans()

    Very similar to initial clustering, except `cntr` is not updated, thus
    the new test data are forced into known (trained) clusters.
    """
    # Normalizing, then eliminating any potential zero values.
    u_old = normalize_columns(u_old)
    u_old = np.fmax(u_old, np.finfo(np.float64).eps)

    um = u_old ** m
    test_data = test_data.T

    # For prediction, we do not recalculate cluster centers. The test_data is
    # forced to conform to the prior clustering.

    d = _distance(test_data, cntr, metric)
    d = np.fmax(d, np.finfo(np.float64).eps)

    jm = (um * d ** 2).sum()

    u = normalize_power_columns(d, - 2. / (m - 1))

    return u, jm, d
