"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

C: semantic student = data-driven lexicon expansion.

A ridge regression learns the proxy target from inputs that the proxy does NOT use:
  * glove_mean_00..49   (English-translation meaning vector, covers words outside NRC)
  * TF-IDF of clean_text (original language: word 1-2 grams, hashed, no vocabulary to store)
so it can only reproduce the proxy through words/meaning that co-occur with emotion.

Validation uses GroupKFold on identical texts (21.5% of train rows are exact duplicates);
out-of-fold scores measure fidelity to the PROXY, not accuracy on the hidden target.
"""
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

GLOVE_COLS = [f"glove_mean_{i:02d}" for i in range(50)]


class SemanticStudent:
    def __init__(self, alpha: float = 3.0, glove_scale: float = 0.2, n_features: int = 2 ** 20):
        self.alpha, self.glove_scale = alpha, glove_scale
        self.hasher = HashingVectorizer(n_features=n_features, ngram_range=(1, 2), alternate_sign=False,
                                        norm=None, lowercase=True, dtype=np.float32)

    # ------------------------------------------------------------------ features
    def _fit_transform_x(self, texts, glove):
        counts = self.hasher.transform(texts)
        self.tfidf = TfidfTransformer(sublinear_tf=True).fit(counts)
        self.scaler = StandardScaler().fit(glove)
        return self._stack(self.tfidf.transform(counts), glove)

    def _transform_x(self, texts, glove):
        return self._stack(self.tfidf.transform(self.hasher.transform(texts)), glove)

    def _stack(self, tfidf, glove):
        g = (self.scaler.transform(glove) * self.glove_scale).astype(np.float32)
        return sparse.hstack([tfidf, sparse.csr_matrix(g)]).tocsr()

    # ------------------------------------------------------------------ training
    def fit_oof(self, texts, glove, y, weights, groups, n_splits: int = 5, verbose: bool = True):
        """Returns out-of-fold predictions (grouped by identical text) and refits on all rows."""
        X = self._fit_transform_x(texts, glove)
        oof = np.zeros_like(y, dtype=float)
        for k, (tr, va) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups)):
            m = Ridge(alpha=self.alpha, solver="lsqr").fit(X[tr], y[tr], sample_weight=weights[tr])
            oof[va] = m.predict(X[va])
            if verbose:
                r = [np.corrcoef(oof[va, j], y[va, j])[0, 1] for j in range(y.shape[1])]
                print(f"    fold {k + 1}/{n_splits}: corr with proxy = " + ", ".join(f"{v:.3f}" for v in r))
        self.model = Ridge(alpha=self.alpha, solver="lsqr").fit(X, y, sample_weight=weights)
        return oof

    def predict(self, texts, glove, batch: int = 50_000):
        out = []
        for i in range(0, len(texts), batch):
            out.append(self.model.predict(self._transform_x(texts[i:i + batch], glove[i:i + batch])))
        return np.vstack(out)


def tune_alpha(texts, glove, y, weights, groups, alphas=(1.0, 3.0, 10.0), glove_scale=0.2):
    """Pick ridge alpha on ONE grouped hold-out fold (fidelity to the proxy; regularization only)."""
    st = SemanticStudent(glove_scale=glove_scale)
    X = st._fit_transform_x(texts, glove)
    tr, va = next(GroupKFold(n_splits=5).split(X, y, groups))
    res = {}
    for a in alphas:
        p = Ridge(alpha=a, solver="lsqr").fit(X[tr], y[tr], sample_weight=weights[tr]).predict(X[va])
        res[a] = float(np.mean([np.corrcoef(p[:, j], y[va, j])[0, 1] for j in range(y.shape[1])]))
    return max(res, key=res.get), res
