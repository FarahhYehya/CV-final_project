"""
pca_recognizer.py  -  Member 2: face recognition with PCA / Eigenfaces.

Written from scratch in NumPy (Turk & Pentland, 1991). No sklearn / OpenCV.

    import numpy as np
    from pca_recognizer import EigenfaceRecognizer, train_test_split_per_class

    d = np.load("output/faces_dataset.npz")
    tr, te = train_test_split_per_class(d["labels"], n_train=10, seed=0)
    rec = EigenfaceRecognizer(n_components=50).fit(d["faces"][tr], d["labels"][tr])
    pred, dist = rec.predict(d["faces"][te])      # nearest-neighbour label + distance

Method
------
X  : N training faces, one flattened 100x100 face per row  (N x D, D = 10000)
mu : mean face                                             (D,)
A  = X - mu                                                (N x D)

The covariance A^T A is D x D (10000 x 10000), too big. Turk & Pentland trick:
solve the small N x N matrix L = A A^T instead. If L v = lambda v then
(A^T A)(A^T v) = lambda (A^T v), so u = A^T v is an eigenvector of the big
matrix with the same eigenvalue. Normalise u to length 1 -> eigenface.

Because A is centred its rank is at most N - 1, so one eigenvalue of L is ~0
and is dropped: N training images give (at most) N - 1 eigenfaces
(fewer if some training images are exact copies of others).

Conventions
-----------
* Distances are Euclidean, in eigenface-weight space.
* A face is ACCEPTED when distance <= threshold (evaluation.py and the API
  apply the threshold themselves).
"""

import os
import warnings

import numpy as np

REL_EIG_TOL = 1e-10          # eigenvalues below REL_EIG_TOL * largest count as 0
EIGENFACES_SAVE_DTYPE = np.float32   # halves the model file; error ~1e-7
NO_N_COMPONENTS = -1         # how n_components=None is stored in the .npz


def flatten(X, D=None):
    """Faces -> (N, D) float64 matrix, one flattened face per row.

    Args:
        X: (N, H, W) batch, (N, D) batch, one face (D,) or one image (H, W).
        D: number of pixels per face. A 2-D input with exactly D pixels whose
           second axis is not D is taken as ONE (H, W) image.
    Returns:
        (N, D) float64 array.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1 or (X.ndim == 2 and D is not None and X.size == D
                       and X.shape[1] != D):
        return X.reshape(1, -1)
    if X.ndim == 2:
        return X
    return X.reshape(X.shape[0], -1)


def train_test_split_per_class(labels, n_train=10, seed=0):
    """Random split done separately for every person.

    n_train photos of each person go to training, the rest to testing. A
    person with <= n_train photos goes entirely to training (no test photo),
    and a UserWarning is issued.

    Args:
        labels: (N,) label of every sample.
        n_train: training photos per person.
        seed: seed for np.random.default_rng.
    Returns:
        (train_idx, test_idx): sorted int index arrays into labels.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    tr, te = [], []
    small = []
    for c in np.unique(labels):
        idx = rng.permutation(np.where(labels == c)[0])
        if len(idx) <= n_train:
            small.append(c)
        tr.append(idx[:n_train])
        te.append(idx[n_train:])
    if small:
        warnings.warn("%d class(es) have <= n_train=%d samples and get no test "
                      "sample: %s" % (len(small), n_train, small[:10]), UserWarning,
                      stacklevel=2)
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(te))


def k_for_variance(explained_variance_ratio, level):
    """Smallest k whose first k components explain >= `level` of the variance."""
    return int(np.searchsorted(np.cumsum(explained_variance_ratio), level) + 1)


def pairwise_euclidean(P, Q):
    """Euclidean distance between every row of P and every row of Q.

    Uses |p - q|^2 = |p|^2 + |q|^2 - 2 p.q (one matrix product, no loops);
    rounding can make d^2 slightly negative, so it is clipped at 0.

    Args:
        P: (n, k) array.  Q: (m, k) array.
    Returns:
        (n, m) distance matrix.
    """
    d2 = (P ** 2).sum(1)[:, None] + (Q ** 2).sum(1)[None, :] - 2.0 * P @ Q.T
    return np.sqrt(np.maximum(d2, 0.0))


class EigenfaceRecognizer:
    """PCA / Eigenfaces + nearest-neighbour (Euclidean) face recognizer.

    Parameters
    ----------
    n_components : int or None
        Number k of eigenfaces to keep. None -> chosen by `variance`.
    variance : float
        If n_components is None, keep the smallest k whose eigenvalues explain
        at least this fraction of the total variance (default 0.95). Only the
        components actually used (after `skip`) are counted.
    skip : int
        Drop the first `skip` eigenfaces (they mostly code lighting; Belhumeur
        et al. 1997). Default 0 = classic eigenfaces. Must be smaller than the
        number of eigenfaces found by fit, otherwise ValueError.

    Attributes after fit (r = number of non-zero eigenvalues, r <= N - 1)
    --------------------
    mean_            (D,)        mean face mu
    eigenvalues_     (r,)        all non-zero eigenvalues of A A^T, descending
                                 (= squared singular values of A; the variance
                                 along each eigenface is lambda / (N - 1))
    eigenfaces_      (D, r)      all eigenfaces as unit-length columns (U)
    explained_variance_ratio_ (r,)
    k_               number of eigenfaces in use (columns skip .. skip + k_)
    train_weights_   (N, r)      projections of the training faces
    train_labels_    (N,)
    """

    def __init__(self, n_components=None, variance=0.95, skip=0):
        self.n_components = n_components
        self.variance = variance
        self.skip = skip

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        """Compute the mean face and the eigenfaces of the training faces.

        Args:
            X: (N, H, W) or (N, D) training faces, N >= 2.
            y: (N,) labels.
        Returns:
            self (so calls can be chained).
        Raises:
            ValueError: fewer than 2 faces, all faces identical (no variance),
                or skip >= number of eigenfaces.
        """
        X = flatten(X)
        y = np.asarray(y)
        N, _ = X.shape
        if N < 2:
            raise ValueError("need at least 2 training faces")
        if np.ptp(X, axis=0).max() == 0:
            raise ValueError("all training faces are identical: there is no "
                             "variance, so no eigenface can be computed")

        # 1. mean face and centred data (PCA directions are directions of
        #    variance around the mean, so the mean must be removed first)
        self.mean_ = X.mean(axis=0)
        A = X - self.mean_                                   # N x D

        # 2. small matrix L = A A^T (N x N) instead of A^T A (D x D):
        #    both have the same non-zero eigenvalues (see module docstring)
        L = A @ A.T

        # 3. eigen-decomposition (L is symmetric -> eigh, ascending order)
        lam, V = np.linalg.eigh(L)

        # 4. sort descending and drop the ~0 eigenvalue(s): centring makes the
        #    rows of A sum to 0, so rank(A) <= N - 1 and at least one eigenvalue
        #    is 0 up to rounding; its eigenvector would map to a 0 eigenface.
        order = np.argsort(lam)[::-1]
        lam, V = lam[order], V[:, order]
        keep = lam > lam[0] * REL_EIG_TOL
        keep[N - 1:] = False                                 # never more than N - 1
        lam, V = lam[keep], V[:, keep]

        # 5. back to image space: U = A^T V. |A^T v|^2 = v^T L v = lambda, so the
        #    columns have length sqrt(lambda), not 1 -> normalise to unit length
        U = A.T @ V                                          # D x r
        U /= np.linalg.norm(U, axis=0, keepdims=True)

        self.eigenvalues_ = lam
        self.eigenfaces_ = U
        self.explained_variance_ratio_ = lam / lam.sum()
        self.train_labels_ = y
        self.classes_ = np.unique(y)
        self.train_weights_ = A @ U                          # N x r, all components
        self.set_k(self.n_components)
        return self

    def clamp_k(self, k):
        """k limited to [1, r - skip]  (r = number of eigenfaces)."""
        return int(min(max(int(k), 1), len(self.eigenvalues_) - self.skip))

    def set_k(self, k=None):
        """Change how many eigenfaces are used, without re-fitting.

        Args:
            k: number of eigenfaces; clipped to [1, r - skip]. None -> the
               smallest k such that components skip .. skip+k-1 explain
               >= self.variance of the TOTAL variance (if that is not reachable
               after skipping, all r - skip components are used).
        Returns:
            self.
        Raises:
            ValueError: skip is negative or >= number of eigenfaces.
        """
        r = len(self.eigenvalues_)
        if not 0 <= self.skip < r:
            raise ValueError("skip=%r is invalid: it must satisfy 0 <= skip < %d "
                             "(the number of eigenfaces of this fit)" % (self.skip, r))
        if k is None:
            k = k_for_variance(self.explained_variance_ratio_[self.skip:], self.variance)
        self.k_ = self.clamp_k(k)
        return self

    # Every method below takes an optional k: None -> self.k_. A k given here
    # is used as is (call clamp_k first); the model itself is not changed.
    def basis(self, k=None):
        """The eigenfaces in use: columns skip .. skip + k  (D x k)."""
        k = self.k_ if k is None else k
        return self.eigenfaces_[:, self.skip:self.skip + k]

    @property
    def components_(self):
        """The eigenfaces in use with the model k  (D x k_)."""
        return self.basis()

    def train_weights(self, k=None):
        """Training-face weights on the eigenfaces in use  (N x k)."""
        k = self.k_ if k is None else k
        return self.train_weights_[:, self.skip:self.skip + k]

    # ----------------------------------------------------------- projection
    def transform(self, X, k=None):
        """Face(s) -> weights in eigenface space:  w = (x - mu) U_k.

        Args:
            X: (n, H, W), (n, D), one (H, W) image or one (D,) vector.
            k: number of eigenfaces (None -> self.k_).
        Returns:
            (n, k) weights. U_k has orthonormal columns, so this is the
            orthogonal projection onto the eigenface subspace.
        """
        return (flatten(X, self.mean_.size) - self.mean_) @ self.basis(k)

    def reconstruct_weights(self, W, k=None):
        """Weights (n, k) from transform -> faces mu + w U_k^T, shape (n, D)."""
        return self.mean_ + W @ self.basis(k).T

    def reconstruct(self, X, k=None):
        """Face(s) -> approximation mu + w U_k^T, shape (n, D)."""
        return self.reconstruct_weights(self.transform(X, k), k)

    # --------------------------------------------------------- recognition
    def weight_distances(self, W, k=None):
        """Distance from weights (n, k) to every training face -> (n, n_train)."""
        return pairwise_euclidean(W, self.train_weights(k))

    def distances(self, X, k=None):
        """Euclidean distance from every face in X to every training face in
        eigenface space -> (n_test, n_train). Raw scores for the ROC (Member 3)."""
        return self.weight_distances(self.transform(X, k), k)

    def class_distances(self, X=None, Dm=None):
        """Distance from every face in X to the closest training face of every
        person -> (n_test, n_classes), columns ordered as self.classes_.
        Pass Dm = self.distances(X) instead of X if it is already computed."""
        if Dm is None:
            Dm = self.distances(X)
        out = np.empty((Dm.shape[0], len(self.classes_)))
        for j, c in enumerate(self.classes_):
            out[:, j] = Dm[:, self.train_labels_ == c].min(axis=1)
        return out

    def predict_from_distances(self, Dm):
        """(n, n_train) distance matrix -> (pred, dist, nn), all (n,)."""
        nn = Dm.argmin(axis=1)
        return self.train_labels_[nn], Dm[np.arange(len(nn)), nn], nn

    def predict(self, X):
        """Nearest-neighbour label for every face in X, and its distance.

        Args:
            X: face(s), any shape accepted by transform.
        Returns:
            (pred, dist), both (n,); pred has the dtype of the training labels.
        """
        return self.predict_from_distances(self.distances(X))[:2]

    def score(self, X, y):
        """Rank-1 recognition accuracy on (X, y), a float in [0, 1]."""
        return float(np.mean(self.predict(X)[0] == np.asarray(y)))

    # ----------------------------------------------------------- save/load
    def save(self, path):
        """Save the fitted model to a compressed .npz (".npz" is appended to
        path by NumPy if missing). Eigenfaces are stored as float32."""
        n_comp = NO_N_COMPONENTS if self.n_components is None else int(self.n_components)
        np.savez_compressed(path, mean=self.mean_, eigenvalues=self.eigenvalues_,
                            eigenfaces=self.eigenfaces_.astype(EIGENFACES_SAVE_DTYPE),
                            train_weights=self.train_weights_,
                            train_labels=self.train_labels_,
                            k=self.k_, skip=self.skip, variance=self.variance,
                            n_components=n_comp)

    @classmethod
    def load(cls, path):
        """Load a model written by save(). Accepts the same path that was given
        to save(), with or without the ".npz" extension. The n_components /
        variance / skip settings are restored, as is the k in use."""
        path = os.fspath(path)
        if not os.path.exists(path) and os.path.exists(path + ".npz"):
            path += ".npz"
        with np.load(path) as d:
            k = int(d["k"])
            if "n_components" in d.files:
                n = int(d["n_components"])
                n_comp = None if n == NO_N_COMPONENTS else n
            else:                                    # files from older versions
                n_comp = k
            rec = cls(n_components=n_comp, variance=float(d["variance"]),
                      skip=int(d["skip"]))
            rec.mean_ = d["mean"]
            rec.eigenvalues_ = d["eigenvalues"]
            rec.eigenfaces_ = d["eigenfaces"].astype(np.float64)
            rec.train_weights_ = d["train_weights"]
            rec.train_labels_ = d["train_labels"]
        rec.classes_ = np.unique(rec.train_labels_)
        rec.explained_variance_ratio_ = rec.eigenvalues_ / rec.eigenvalues_.sum()
        rec.k_ = k
        return rec
