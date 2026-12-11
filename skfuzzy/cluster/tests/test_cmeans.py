import pytest
import numpy as np
import skfuzzy as fuzz


@pytest.fixture
def setup():
    global features, x_corr, y_corr

    # Set random seed
    np.random.seed(42)

    # Generate pseudo-random reasonably well distinguished clusters
    xpts = np.zeros(0)
    ypts = np.zeros(0)

    x_corr = [7, 1, 4]
    y_corr = [3, 2, 1]

    for x, y, in zip(x_corr, y_corr):
        xpts = np.concatenate((xpts, np.r_[np.random.normal(x, 0.5, 200)]))
        ypts = np.concatenate((ypts, np.r_[np.random.normal(y, 0.5, 200)]))

    # Combine into a feature array
    features = np.c_[xpts, ypts].T


def test_fuzzy_cmeans_centers(setup):
    """
    Test fuzzy c-means ability to find cluster centers.

    """
    global features, x_corr, y_corr

    # Cluster using correct number of clusters (3)
    cntr, U, U0, d, Jm, p, fpc = fuzz.cluster.cmeans(
        features, 3, 2., error=0.005, maxiter=1000, init=None)

    # Expected result appears in this order given this random seed
    expected = np.c_[x_corr, y_corr][(1, 0, 2), :]

    np.testing.assert_allclose(expected, cntr, rtol=0.1)

    # Cluster twice, setting the seed for random initialization
    cntr1, _, _, _, _, _, _ = fuzz.cluster.cmeans(
        features, 3, 2., error=0.005, maxiter=1000, init=None, seed=123)

    cntr2, _, _, _, _, _, _ = fuzz.cluster.cmeans(
        features, 3, 2., error=0.005, maxiter=1000, init=None, seed=123)

    # Should be exactly identical
    np.testing.assert_array_equal(cntr1, cntr2)


def test_fuzzy_cmeans_fpc(setup):
    """
    Test utility of fuzzy partition coefficient.

    Note: The correct cluster number is NOT guaranteed to be the maximum
          fuzzy partition coefficient! It is only a (good) approx guideline.

    """
    global features
    fuzzy_partition_coefficients = []

    # Do repeated clustering on this data for n=range(2, 11) clusters
    for n in range(2, 11):
        _, _, _, _, _, _, fpc = fuzz.cluster.cmeans(
            features, n, 2., error=0.005, maxiter=1000, init=None)

        fuzzy_partition_coefficients.append(fpc)

    # Expected maximum is at index 1, corresponding to n=3 clusters
    expected = 1

    test = np.r_[fuzzy_partition_coefficients].argmax()

    assert test == expected


def test_fuzzy_cmeans_predict(setup):
    """
    Test ability to classify new data.

    """
    global features
    global x_corr
    global y_corr

    # Generate slightly smaller new dataset, clustered tighter around seeds
    xtest = np.zeros(0)
    ytest = np.zeros(0)
    cluster = np.zeros(0)

    # Given this initialization, the clustering will be [1, 2, 0]
    for x, y, label in zip(x_corr, y_corr, [1, 2, 0]):
        xtest = np.concatenate((xtest, np.r_[np.random.normal(x, 0.05, 100)]))
        ytest = np.concatenate((ytest, np.r_[np.random.normal(y, 0.05, 100)]))
        cluster = np.concatenate((cluster, np.r_[[label] * 100]))

    test_data = np.c_[xtest, ytest].T

    # Cluster the data to obtain centers
    cntr, _, _, _, _, _, _ = fuzz.cluster.cmeans(
        features, 3, 2., error=0.005, maxiter=1000, init=None)

    # Predict fuzzy memberships, U, for all points in test_data, twice with
    # set seed
    U, _, _, _, _, fpc = fuzz.cluster.cmeans_predict(
        test_data, cntr, 2., error=0.005, maxiter=1000, seed=1234)

    U2, _, _, _, _, fpc2 = fuzz.cluster.cmeans_predict(
        test_data, cntr, 2., error=0.005, maxiter=1000, seed=1234)

    # Verify results are identical
    assert fpc == fpc2
    np.testing.assert_array_equal(U, U2)

    # For this perfect dataset, fpc should be very high
    assert fpc > 0.99

    # Assert data points are correctly labeled (must harden U for comparison)
    np.testing.assert_array_equal(cluster, U.argmax(axis=0))


def test_fuzzy_cmeans_predict_numerically(setup):
    """
    Test ability to classify new data in a numerically safe manner.

    """
    global features
    global x_corr
    global y_corr

    m = 1.0001

    # Generate slightly smaller new dataset, clustered tighter around seeds
    xtest = np.zeros(0)
    ytest = np.zeros(0)
    cluster = np.zeros(0)

    # Given this initialization, the clustering will be [1, 2, 0]
    for x, y, label in zip(x_corr, y_corr, [1, 2, 0]):
        xtest = np.concatenate((xtest, np.r_[np.random.normal(x, 0.05, 100)]))
        ytest = np.concatenate((ytest, np.r_[np.random.normal(y, 0.05, 100)]))
        cluster = np.concatenate((cluster, np.r_[[label] * 100]))

    test_data = np.c_[xtest, ytest].T

    # Cluster the data to obtain centers
    cntr, _, _, _, _, _, _ = fuzz.cluster.cmeans(
        features, 3, m, error=0.005, maxiter=1000, init=None)

    # Predict fuzzy memberships, U, for all points in test_data, twice with
    # set seed
    U, _, _, _, _, fpc = fuzz.cluster.cmeans_predict(
        test_data, cntr, m, error=0.005, maxiter=1000, seed=1234)

    U2, _, _, _, _, fpc2 = fuzz.cluster.cmeans_predict(
        test_data, cntr, m, error=0.005, maxiter=1000, seed=1234)

    # Verify results are identical
    assert fpc == fpc2
    np.testing.assert_array_equal(U, U2)

    # For this perfect dataset, fpc should be very high
    assert fpc > 0.99

    # Assert data points are correctly labeled (must harden U for comparison)
    np.testing.assert_array_equal(cluster, U.argmax(axis=0))


def _duplicate_invariance_data(seed=7, c=4, n=240):
    """Well separated 2-D observations plus a matched initial partition."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-8, 8, size=(c, 2))
    data = np.concatenate(
        [rng.normal(centers[i], 0.5, size=(n // c, 2)) for i in range(c)],
        axis=0).T
    init = rng.random((c, n))
    init = init / init.sum(axis=0, keepdims=True)
    return data, init


def test_fuzzy_cmeans_duplicate_invariance():
    """
    The RMS convergence convention must ignore complete replication.

    """
    data, init = _duplicate_invariance_data()

    ref = fuzz.cluster.cmeans(data, 4, 2.0, error=1e-5, maxiter=1000,
                              init=init, normalize_error=True)

    for repeat in (1, 2, 3, 5):
        data_rep = np.tile(data, (1, repeat))
        init_rep = np.tile(init, (1, repeat))
        got = fuzz.cluster.cmeans(data_rep, 4, 2.0, error=1e-5, maxiter=1000,
                                  init=init_rep, normalize_error=True)

        # Same stopping iteration.
        assert got[5] == ref[5]

        # Same final centers and per-observation memberships.
        np.testing.assert_allclose(got[0], ref[0], rtol=0, atol=1e-12)
        n = data.shape[1]
        memberships = got[1].reshape(4, repeat, n)
        expected = np.broadcast_to(ref[1][:, None, :], memberships.shape)
        np.testing.assert_allclose(memberships, expected,
                                   rtol=0, atol=1e-12)

        # Returned statistics describe the sample actually supplied.
        assert got[6] == pytest.approx(ref[6], abs=1e-12)
        np.testing.assert_allclose(got[4].sum(), repeat * ref[4].sum(),
                                   rtol=1e-12)


def test_fuzzy_cmeans_duplicate_invariance_spellings():
    """
    The convergence convention can be requested via either keyword.

    """
    data, init = _duplicate_invariance_data(seed=13)
    reference = fuzz.cluster.cmeans(data, 4, 2.0, error=1e-4, maxiter=1000,
                                    init=init, normalize_error=True)

    for kwargs in ({'convergence': 'rms'},
                   {'normalize_error': 'rms'},
                   {'convergence_mode': 'rms'},
                   {'normalized_error': True},
                   {'normalize_error': True, 'convergence': 'rms'}):
        got = fuzz.cluster.cmeans(data, 4, 2.0, error=1e-4, maxiter=1000,
                                  init=init, **kwargs)
        assert got[5] == reference[5]
        np.testing.assert_array_equal(got[1], reference[1])

    with pytest.raises(ValueError):
        fuzz.cluster.cmeans(data, 4, 2.0, error=1e-4, maxiter=1000, init=init,
                            normalize_error=True, convergence='norm')

    with pytest.raises(TypeError):
        fuzz.cluster.cmeans(data, 4, 2.0, error=1e-4, maxiter=1000, init=init,
                            not_a_real_option=True)


def test_fuzzy_cmeans_default_convergence_unchanged(setup):
    """
    Without the new option the historical stopping rule is used verbatim.

    """
    global features

    rng = np.random.default_rng(4)
    init = rng.random((3, features.shape[1]))
    init = init / init.sum(axis=0, keepdims=True)

    legacy = fuzz.cluster.cmeans(features, 3, 2., error=1e-4, maxiter=1000,
                                 init=init)
    explicit = fuzz.cluster.cmeans(features, 3, 2., error=1e-4, maxiter=1000,
                                   init=init, convergence='norm')
    for a, b in zip(legacy, explicit):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # The historical norm grows with the number of observations, so
    # replication changes how many iterations the default rule runs, while
    # the opt-in convention does not.  This demonstrates that the default was
    # left untouched and that only the new convention is replication
    # invariant.
    repeated_features = np.tile(features, (1, 3))
    repeated_init = np.tile(init, (1, 3))
    repeated_legacy = fuzz.cluster.cmeans(repeated_features, 3, 2., error=1e-4,
                                          maxiter=1000, init=repeated_init)
    repeated_rms = fuzz.cluster.cmeans(repeated_features, 3, 2., error=1e-4,
                                       maxiter=1000, init=repeated_init,
                                       normalize_error=True)
    base_rms = fuzz.cluster.cmeans(features, 3, 2., error=1e-4, maxiter=1000,
                                   init=init, normalize_error=True)
    assert repeated_legacy[5] > legacy[5]
    assert repeated_rms[5] == base_rms[5]


def test_fuzzy_cmeans_duplicate_invariance_predict():
    """
    Prediction with fixed centers must also ignore complete replication.

    """
    data, init = _duplicate_invariance_data(seed=21, c=3, n=180)
    train = fuzz.cluster.cmeans(data, 3, 2.0, error=1e-5, maxiter=1000,
                                init=init, normalize_error=True)

    rng = np.random.default_rng(22)
    test = data + rng.normal(scale=0.02, size=data.shape)
    test_init = rng.random((3, test.shape[1]))
    test_init = test_init / test_init.sum(axis=0, keepdims=True)

    ref = fuzz.cluster.cmeans_predict(test, train[0], 2.0, error=1e-6,
                                      maxiter=1000, init=test_init,
                                      normalize_error=True)
    for repeat in (1, 2, 3):
        got = fuzz.cluster.cmeans_predict(
            np.tile(test, (1, repeat)), train[0], 2.0, error=1e-6,
            maxiter=1000, init=np.tile(test_init, (1, repeat)),
            normalize_error=True)
        assert got[4] == ref[4]
        n = test.shape[1]
        memberships = got[0].reshape(3, repeat, n)
        np.testing.assert_allclose(
            memberships, np.broadcast_to(ref[0][:, None, :],
                                         memberships.shape),
            rtol=0, atol=1e-12)

    # Legacy prediction keeps the historical stopping rule.
    legacy = fuzz.cluster.cmeans_predict(test, train[0], 2.0, error=1e-6,
                                         maxiter=1000, init=test_init)
    explicit = fuzz.cluster.cmeans_predict(test, train[0], 2.0, error=1e-6,
                                           maxiter=1000, init=test_init,
                                           convergence='norm')
    for a, b in zip(legacy, explicit):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


if __name__ == '__main__':
    np.testing.run_module_suite()
