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
"""

import numpy as np


def flatten(X, D=None):
    """Faces -> (N, D) float64 matrix, one flattened face per row.
    Accepts (N, H, W), (N, D), one face (D,) or one image (H, W); a 2-D input
    is taken as a single image when D is given and it has exactly D pixels."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1 or (X.ndim == 2 and D is not None and X.size == D
                       and X.shape[1] != D):
        return X.reshape(1, -1)
    if X.ndim == 2:
        return X
    return X.reshape(X.shape[0], -1)


def train_test_split_per_class(labels, n_train=10, seed=0):
    """Random split done separately for every person: n_train photos of each
    person go to training, the rest to testing. Returns two index arrays."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.where(labels == c)[0])
        tr.append(idx[:n_train])
        te.append(idx[n_train:])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(te))


def pairwise_euclidean(P, Q):
    """Euclidean distance between every row of P (n x k) and of Q (m x k) -> (n x m).
    Uses |p - q|^2 = |p|^2 + |q|^2 - 2 p.q (no Python loops)."""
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
        at least this fraction of the total variance (default 0.95).
    skip : int
        Drop the first `skip` eigenfaces (they mostly code lighting; Belhumeur
        et al. 1997). Default 0 = classic eigenfaces.

    Attributes after fit
    --------------------
    mean_            (D,)        mean face mu
    eigenvalues_     (N-1,)      all non-zero eigenvalues, descending
                                 (variance along each eigenface = lambda / (N-1))
    eigenfaces_      (D, N-1)    all eigenfaces as unit-length columns (U)
    explained_variance_ratio_ (N-1,)
    k_               number of eigenfaces in use
    train_weights_   (N, N-1)    projections of the training faces
    train_labels_    (N,)
    """

    def __init__(self, n_components=None, variance=0.95, skip=0):
        self.n_components = n_components
        self.variance = variance
        self.skip = skip

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        X = flatten(X)
        y = np.asarray(y)
        N, D = X.shape
        if N < 2:
            raise ValueError("need at least 2 training faces")

        # 1. mean face and centred data
        self.mean_ = X.mean(axis=0)
        A = X - self.mean_                                   # N x D

        # 2. small matrix L = A A^T (N x N) instead of A^T A (D x D)
        L = A @ A.T

        # 3. eigen-decomposition (L is symmetric -> eigh, ascending order)
        lam, V = np.linalg.eigh(L)

        # 4. sort descending, drop the ~0 eigenvalue(s) (rank of A <= N - 1)
        order = np.argsort(lam)[::-1]
        lam, V = lam[order], V[:, order]
        keep = lam > lam[0] * 1e-10
        keep[N - 1:] = False                                 # never more than N - 1
        lam, V = lam[keep], V[:, keep]

        # 5. back to image space: U = A^T V, then unit-length columns
        U = A.T @ V                                          # D x r
        U /= np.linalg.norm(U, axis=0, keepdims=True)

        self.eigenvalues_ = lam
        self.eigenfaces_ = U
        self.explained_variance_ratio_ = lam / lam.sum()
        self.train_labels_ = y
        self.train_weights_ = A @ U                          # N x r, all components
        self.set_k(self.n_components)
        return self

    def set_k(self, k=None, variance=None):
        """Change how many eigenfaces are used, without re-fitting."""
        r = len(self.eigenvalues_)
        if k is None:
            v = self.variance if variance is None else variance
            k = int(np.searchsorted(np.cumsum(self.explained_variance_ratio_), v) + 1)
        k = int(min(max(k, 1), r - self.skip))
        self.k_ = k
        return self

    @property
    def components_(self):
        """The eigenfaces in use: columns skip .. skip + k  (D x k)."""
        return self.eigenfaces_[:, self.skip:self.skip + self.k_]

    def _train_w(self):
        return self.train_weights_[:, self.skip:self.skip + self.k_]

    # ----------------------------------------------------------- projection
    def transform(self, X):
        """Face(s) -> weights in eigenface space:  w = (x - mu) U_k."""
        return (flatten(X, self.mean_.size) - self.mean_) @ self.components_

    def reconstruct(self, X):
        """Face(s) -> approximation mu + w U_k^T  (same flattened shape)."""
        return self.mean_ + self.transform(X) @ self.components_.T

    # --------------------------------------------------------- recognition
    def distances(self, X):
        """Euclidean distance from every face in X to every training face in
        eigenface space -> (n_test x n_train). Raw scores for the ROC (Member 3)."""
        return pairwise_euclidean(self.transform(X), self._train_w())

    def class_distances(self, X):
        """Distance from every face in X to the closest training face of every
        person -> (n_test x n_classes), columns ordered as self.classes_."""
        Dm = self.distances(X)
        out = np.empty((Dm.shape[0], len(self.classes_)))
        for j, c in enumerate(self.classes_):
            out[:, j] = Dm[:, self.train_labels_ == c].min(axis=1)
        return out

    @property
    def classes_(self):
        return np.unique(self.train_labels_)

    def predict(self, X, threshold=None):
        """Nearest-neighbour label for every face in X, and its distance.
        If threshold is given, faces farther than it from every training face
        get label -1 ("unknown person")."""
        Dm = self.distances(X)
        nn = Dm.argmin(axis=1)
        dist = Dm[np.arange(len(nn)), nn]
        pred = self.train_labels_[nn].copy()
        if threshold is not None:
            pred[dist > threshold] = -1
        return pred, dist

    def score(self, X, y):
        """Recognition accuracy (rank-1) on (X, y)."""
        return float(np.mean(self.predict(X)[0] == np.asarray(y)))

    # ----------------------------------------------------------- save/load
    def save(self, path):
        np.savez_compressed(path, mean=self.mean_, eigenvalues=self.eigenvalues_,
                            eigenfaces=self.eigenfaces_.astype(np.float32),
                            train_weights=self.train_weights_,
                            train_labels=self.train_labels_,
                            k=self.k_, skip=self.skip, variance=self.variance)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        rec = cls(n_components=int(d["k"]), variance=float(d["variance"]),
                  skip=int(d["skip"]))
        rec.mean_ = d["mean"]
        rec.eigenvalues_ = d["eigenvalues"]
        rec.eigenfaces_ = d["eigenfaces"].astype(np.float64)
        rec.explained_variance_ratio_ = rec.eigenvalues_ / rec.eigenvalues_.sum()
        rec.train_weights_ = d["train_weights"]
        rec.train_labels_ = d["train_labels"]
        rec.k_ = int(d["k"])
        return rec
