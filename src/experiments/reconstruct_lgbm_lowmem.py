"""
The present code is developed during a contest called « HI!CKATHON » organized
at the request of HEC Paris and Institut Polytechnique de Paris, in the context
of the Hi ! PARIS Center.

Low-memory reconstruction of the historical LightGBM pipelines on an 8 GB laptop.

    v2 = team_sub02_lgbm      (commit 8142a88, shuffled KFold)
    v3 = team_sub03_lgbm      (commit dd89c32, shuffled KFold)
    v4 = team_sub04_combined  (commit 58842a1, GroupKFold on clean_text)

Phase 1, tabular features, folds, the LightGBM loop and the calibration are executed from the
historical train.py of each commit (extracted from Git, not re-typed). Only two memory-bound
steps of `fit_tfidf_ridge_oof` are re-implemented, so that they give the same numbers as the
original scikit-learn calls without the copies that do not fit in 8 GB:

1. TfidfVectorizer.fit_transform (word 1-2 grams, 50k; char_wb 3-5 grams, 25k).
   The original builds the *unpruned* count matrix of every n-gram (≈394M char entries held in a
   Python list) before keeping the top features. Here: pass 1 counts each chunk with the same
   `_count_vocab`, spills (term, tf, df, first-seen position) to Parquet and aggregates; the
   min_df / max_features selection repeats `_sort_features` + `_limit_features` on the same
   float32 term-frequency array; pass 2 counts with the fixed vocabulary, restores the original
   within-row entry order (first-seen order) and applies the same tf-idf transform row by row.
2. Ridge(alpha=3, solver="lsqr").fit(X[tr], y[tr], sample_weight) per fold.
   The original holds X, X[tr], a validation copy and a sqrt(w)-rescaled copy at once. Here the
   same sklearn internals (_preprocess_data, _rescale_data, _get_rescaled_operator, lsqr) are
   called, but the rescaled training rows are a zero-copy, row-masked, block-wise view of one
   rescaled matrix on disk.
`python -m src.experiments.reconstruct_lgbm_lowmem equivalence` checks both against the native
calls on a subsample, then runs the unmodified historical `train_pipeline` and this
reconstruction on the same small training file and compares the fitted models' predictions.

Stages (each cached on disk, all outputs in new directories, nothing historical is overwritten):
    python -m src.experiments.reconstruct_lgbm_lowmem prep    --version v4
    python -m src.experiments.reconstruct_lgbm_lowmem tfidf   --version v4
    python -m src.experiments.reconstruct_lgbm_lowmem ridge   --version v4
    python -m src.experiments.reconstruct_lgbm_lowmem lgbm    --version v4
    python -m src.experiments.reconstruct_lgbm_lowmem predict --version v4
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.sparse import _sparsetools
from scipy.sparse.linalg import lsqr
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.linear_model._base import _preprocess_data, _rescale_data
from sklearn.linear_model._ridge import _get_rescaled_operator
from sklearn.utils.validation import _check_sample_weight

from src.config import DATA_DIR, MODELS_DIR, ROOT_DIR, TARGET_COLS, TEXT_COL

VERSIONS = {
    "v2": ("team_sub02_lgbm", "8142a8807013a0d761a9ee133484a53c8dbd33e9"),
    "v3": ("team_sub03_lgbm", "dd89c323a7f3217bb8ca703adb67556e6f0d7c7c"),
    "v4": ("team_sub04_combined", "58842a1ca51329607c68399c773fe95b96828088"),
}
LOWMEM = MODELS_DIR / "reconstructed" / "lowmem"
TRAIN = DATA_DIR / "parquet" / "x_train_final.parquet"
TEST = DATA_DIR / "parquet" / "x_test_final.parquet"
CHUNK_DOCS = 25_000
BLOCK_NNZ = 8_000_000
N_BUCKETS = 8


def log(msg: str) -> None:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    print(f"[{time.strftime('%H:%M:%S')} | peak {rss:.2f} GiB] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def historical_module(version: str, work: Path):
    """Import train.py exactly as it exists in the version's commit."""
    commit = VERSIONS[version][1]
    path = work / "source" / f"train_{version}.py"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(subprocess.check_output(["git", "show", f"{commit}:src/modeling/train.py"], cwd=ROOT_DIR))
    spec = importlib.util.spec_from_file_location(f"historical_train_{version}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def historical_vectorizers():
    """Same constructor arguments as fit_tfidf_ridge_oof (identical in v2, v3, v4)."""
    word = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), sublinear_tf=True, min_df=3, dtype=np.float32)
    char = TfidfVectorizer(analyzer="char_wb", max_features=25_000, ngram_range=(3, 5), sublinear_tf=True,
                           min_df=5, dtype=np.float32)
    return word, char


# =========================================================================== streaming TF-IDF
def _pass1(vec, texts, out: Path, chunk: int) -> None:
    """Per-chunk counts with sklearn's own _count_vocab, spilled to Parquet."""
    out.mkdir(parents=True, exist_ok=True)
    for k, start in enumerate(range(0, len(texts), chunk)):
        path = out / f"{k:04d}.parquet"
        if path.exists():
            continue
        voc, X = vec._count_vocab(texts[start:start + chunk], fixed_vocab=False)
        terms = np.empty(len(voc), dtype=object)
        terms[np.fromiter(voc.values(), dtype=np.int64, count=len(voc))] = list(voc.keys())
        tf = np.bincount(X.indices, weights=X.data, minlength=len(voc)).astype(np.int64)   # exact integer sums
        df = np.bincount(X.indices, minlength=len(voc)).astype(np.int64)
        bucket = (pd.util.hash_array(terms, categorize=False) % N_BUCKETS).astype(np.int8)
        pq.write_table(pa.table({"term": pa.array(terms.tolist(), pa.string()), "tf": tf, "df": df,
                                 "chunk": np.full(len(voc), k, np.int32),
                                 "idx": np.arange(len(voc), dtype=np.int32), "bucket": bucket}), path)


def _select_vocabulary(vec, files, n_docs: int) -> dict:
    """Aggregate pass-1 counts, then repeat CountVectorizer._sort_features + _limit_features."""
    valid = []
    for b in range(N_BUCKETS):
        part = pa.concat_tables([pq.read_table(f, filters=[("bucket", "=", b)]) for f in files]).to_pandas()
        part = part.sort_values(["term", "chunk"], kind="stable")
        g = part.groupby("term", sort=False)
        agg = pd.DataFrame({"tf": g["tf"].sum(), "df": g["df"].sum(), "chunk": g["chunk"].first(),
                            "idx": g["idx"].first()})
        min_doc = vec.min_df if isinstance(vec.min_df, int) else vec.min_df * n_docs
        max_doc = vec.max_df if isinstance(vec.max_df, int) else vec.max_df * n_docs
        valid.append(agg[(agg["df"] >= min_doc) & (agg["df"] <= max_doc)])
        del part, g, agg
    valid = pd.concat(valid)
    terms = valid.index.to_numpy(dtype=object)
    order = np.argsort(terms)                         # Python str order == sorted(vocabulary.items())
    terms, tf, df = terms[order], valid["tf"].to_numpy()[order], valid["df"].to_numpy()[order]
    chunk, idx = valid["chunk"].to_numpy()[order], valid["idx"].to_numpy()[order]
    if tf.max() >= 2**24:
        raise RuntimeError("term frequency exceeds exact float32 range; selection could differ")
    tfs = tf.astype(np.float32)                      # X.sum(axis=0) of the float32 count matrix
    keep = np.ones(len(terms), bool)
    if vec.max_features is not None and keep.sum() > vec.max_features:
        mask_inds = (-tfs).argsort()[:vec.max_features]
        keep = np.zeros(len(terms), bool)
        keep[mask_inds] = True
    new_index = np.cumsum(keep) - 1
    vocabulary = {t: new_index[i] for i, t in enumerate(terms) if keep[i]}
    first_seen = np.lexsort((idx[keep], chunk[keep]))         # global insertion order of the kept terms
    rank = np.empty(len(first_seen), np.int64)
    rank[first_seen] = np.arange(len(first_seen))
    return {"vocabulary": vocabulary, "df": df[keep], "rank": rank, "n_valid": int(len(terms))}


def _fit_idf(vec, df: np.ndarray, n_docs: int) -> TfidfTransformer:
    """TfidfTransformer.fit body (sklearn 1.9) from document frequencies."""
    tr = TfidfTransformer(norm=vec.norm, use_idf=vec.use_idf, smooth_idf=vec.smooth_idf, sublinear_tf=vec.sublinear_tf)
    dtype = np.float32
    d = df.astype(dtype, copy=True)
    d += float(tr.smooth_idf)
    n_samples = n_docs + int(tr.smooth_idf)
    idf = np.full_like(d, fill_value=n_samples, dtype=dtype)
    idf /= d
    np.log(idf, out=idf)
    idf += 1.0
    tr.idf_ = idf
    tr.n_features_in_ = len(df)
    return tr


def _tfidf_chunk(vec, rank, docs):
    """Fixed-vocabulary counts, original (first-seen) entry order, row-wise tf-idf transform."""
    _, X = vec._count_vocab(docs, fixed_vocab=True)
    rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
    order = np.lexsort((rank[X.indices], rows))
    X = sp.csr_matrix((X.data[order], X.indices[order], X.indptr), shape=X.shape)
    return vec._tfidf.transform(X, copy=False)


def build_tfidf(texts, work: Path, chunk: int = CHUNK_DOCS):
    """Returns fitted (word_vec, char_vec) and the hstacked training matrix as a disk-backed CSR."""
    work.mkdir(parents=True, exist_ok=True)
    vecs_path = work / "vectorizers.joblib"
    n = len(texts)
    if not vecs_path.exists():
        vecs = historical_vectorizers()
        meta = {}
        for name, vec in zip(("word", "char"), vecs):
            log(f"tfidf pass 1 ({name}) ...")
            _pass1(vec, texts, work / f"pass1_{name}", chunk)
            sel = _select_vocabulary(vec, sorted((work / f"pass1_{name}").glob("*.parquet")), n)
            vec.vocabulary_ = sel["vocabulary"]
            vec.fixed_vocabulary_ = False
            vec._tfidf = _fit_idf(vec, sel["df"], n)
            vec._rank = sel["rank"]
            meta[name] = {"n_features": len(sel["vocabulary"]), "n_valid_terms": sel["n_valid"],
                          "nnz": int(sel["df"].sum())}
            log(f"tfidf {name}: {meta[name]}")
        joblib.dump(vecs, vecs_path)
        (work / "tfidf_meta.json").write_text(json.dumps(meta, indent=2))
    vecs = joblib.load(vecs_path)
    meta = json.loads((work / "tfidf_meta.json").read_text())

    X_files = [work / f"X_{p}.npy" for p in ("data", "indices", "indptr")]
    if not all(f.exists() for f in X_files):
        nnz = meta["word"]["nnz"] + meta["char"]["nnz"]
        n_w = meta["word"]["n_features"]
        data = np.lib.format.open_memmap(work / "X_data.tmp.npy", "w+", np.float32, (nnz,))
        indices = np.lib.format.open_memmap(work / "X_indices.tmp.npy", "w+", np.int32, (nnz,))
        indptr = np.zeros(n + 1, np.int32)
        pos = 0
        for start in range(0, n, chunk):
            docs = texts[start:start + chunk]
            block = sp.hstack([_tfidf_chunk(v, v._rank, docs) for v in vecs]).tocsr()
            assert block.shape[1] == n_w + meta["char"]["n_features"]
            data[pos:pos + block.nnz] = block.data
            indices[pos:pos + block.nnz] = block.indices
            indptr[start + 1:start + 1 + block.shape[0]] = pos + block.indptr[1:]
            pos += block.nnz
            if (start // chunk) % 4 == 0:
                log(f"tfidf pass 2: {start + len(docs):,}/{n:,} docs, nnz {pos:,}")
        assert pos == nnz, (pos, nnz)
        data.flush(); indices.flush(); del data, indices
        np.save(work / "X_indptr.npy", indptr)
        for p in ("data", "indices"):
            (work / f"X_{p}.tmp.npy").rename(work / f"X_{p}.npy")
    shape = (n, meta["word"]["n_features"] + meta["char"]["n_features"])
    return vecs, load_csr(work, "X", shape)


def load_csr(work: Path, prefix: str, shape) -> sp.csr_matrix:
    parts = [np.load(work / f"{prefix}_{p}.npy", mmap_mode="r") for p in ("data", "indices", "indptr")]
    X = sp.csr_matrix(tuple(parts), shape=shape, copy=False)
    # file + byte offset of data/indices, so RowSubset can read row blocks sequentially
    X._lowmem_src = {p: (str(work / f"{prefix}_{p}.npy"), parts[i].offset, parts[i].dtype)
                     for i, p in enumerate(("data", "indices"))}
    return X


def export_vectorizers(vecs):
    """Plain fitted TfidfVectorizer objects (attribute set of a natively fitted one)."""
    out = copy.deepcopy(list(vecs))
    for v in out:
        v.__dict__.pop("_rank", None)
    return out


# =========================================================================== exact low-memory Ridge
class RowSubset:
    """Rows `rows` of a CSR matrix as a linear map; products are computed block-wise on the full
    matrix with sklearn/scipy's own kernels, in the same order, so results equal those of A[rows]."""

    def __init__(self, A, rows=None, block_nnz: int = BLOCK_NNZ):
        self.A, self.rows = A, rows
        self.shape = (A.shape[0] if rows is None else len(rows), A.shape[1])
        self.dtype = A.dtype
        ip = np.asarray(A.indptr)
        bounds = [0]
        while bounds[-1] < A.shape[0]:
            nxt = int(np.searchsorted(ip, ip[bounds[-1]] + block_nnz, side="right")) - 1
            bounds.append(min(max(nxt, bounds[-1] + 1), A.shape[0]))
        self.blocks = list(zip(bounds[:-1], bounds[1:]))
        self.T = _Transpose(self)

    def _arrays(self, s, e):
        """data[s:e], indices[s:e]: one sequential read per array instead of memory-map page faults."""
        src = getattr(self.A, "_lowmem_src", None)
        if src is None:
            return self.A.data[s:e], self.A.indices[s:e]
        out = []
        for name in ("data", "indices"):
            path, offset, dtype = src[name]
            out.append(np.fromfile(path, dtype=dtype, count=int(e - s), offset=offset + int(s) * dtype.itemsize))
        return out

    def _block(self, r0, r1):
        ip = self.A.indptr
        s, e = ip[r0], ip[r1]
        data, indices = self._arrays(s, e)
        return sp.csr_matrix((data, indices, ip[r0:r1 + 1] - s), shape=(r1 - r0, self.A.shape[1]), copy=False)

    def dot(self, b):
        b = np.asarray(b)
        out = np.empty(self.A.shape[0], dtype=np.result_type(self.A.dtype, b.dtype))
        for r0, r1 in self.blocks:
            out[r0:r1] = self._block(r0, r1).dot(b)
        return out if self.rows is None else out[self.rows]

    def tdot(self, b):
        b = np.asarray(b)
        dt = np.result_type(self.A.dtype, b.dtype)
        if self.rows is None:
            z = b
        else:
            z = np.zeros(self.A.shape[0], dtype=b.dtype)
            z[self.rows] = b
        y = np.zeros(self.A.shape[1], dtype=dt)
        ip = self.A.indptr
        for r0, r1 in self.blocks:           # csc_matvec accumulates in place, rows in original order
            s, e = ip[r0], ip[r1]
            data, indices = self._arrays(s, e)
            _sparsetools.csc_matvec(self.A.shape[1], r1 - r0, np.asarray(ip[r0:r1 + 1] - s),
                                    np.asarray(indices), np.asarray(data, dtype=dt),
                                    np.asarray(z[r0:r1], dtype=dt), y)
        return y


class _Transpose:
    def __init__(self, parent):
        self.parent = parent

    def dot(self, b):
        return self.parent.tdot(b)


def rescaled_matrix(X, sample_weight, work: Path, prefix: str = "Xs"):
    """sqrt(w)-rescaled copy of X built row-block-wise with _rescale_data's own operation."""
    files = [work / f"{prefix}_{p}.npy" for p in ("data", "indices", "indptr")]
    stamp = work / f"{prefix}_weights.sha256"
    w_hash = hashlib.sha256(np.ascontiguousarray(sample_weight, dtype=np.float32).tobytes()).hexdigest()
    if all(f.exists() for f in files):
        if stamp.read_text() != w_hash:
            raise RuntimeError(f"{prefix} was built with different sample weights")
    else:
        sw = _check_sample_weight(sample_weight, X, dtype=X.dtype)
        sqrt_sw = np.sqrt(sw)
        data = np.lib.format.open_memmap(work / f"{prefix}_data.tmp.npy", "w+", np.float32, (X.nnz,))
        indices = np.lib.format.open_memmap(work / f"{prefix}_indices.tmp.npy", "w+", np.int32, (X.nnz,))
        indptr = np.zeros(X.shape[0] + 1, np.int32)
        pos = 0
        for r0, r1 in RowSubset(X).blocks:
            blk = X[r0:r1]
            out = (sp.dia_array((sqrt_sw[r0:r1], 0), shape=(r1 - r0, r1 - r0)) @ blk).tocsr()
            if not isinstance(out, sp.csr_matrix):
                out = sp.csr_matrix(out)
            data[pos:pos + out.nnz] = out.data
            indices[pos:pos + out.nnz] = out.indices
            indptr[r0 + 1:r1 + 1] = pos + out.indptr[1:]
            pos += out.nnz
        assert pos == X.nnz, "rescaling dropped entries"
        data.flush(); indices.flush(); del data, indices
        np.save(work / f"{prefix}_indptr.npy", indptr)
        for p in ("data", "indices"):
            (work / f"{prefix}_{p}.tmp.npy").rename(work / f"{prefix}_{p}.npy")
        stamp.write_text(w_hash)
    return load_csr(work, prefix, X.shape)


def fit_ridge_exact(X, Xs, y_mat, sample_weight, rows, alpha: float, random_state: int) -> Ridge:
    """Ridge(alpha, solver='lsqr').fit(X[rows], y[rows], sample_weight[rows]) without materializing
    the rescaled training matrix; same sklearn 1.9 call sequence (see module docstring)."""
    ridge = Ridge(alpha=alpha, solver="lsqr", random_state=random_state)
    full = rows is None
    X_tr = X if full else X[rows]
    y_tr = y_mat if full else y_mat[rows]
    sw = _check_sample_weight(sample_weight if full else sample_weight[rows], X_tr, dtype=X_tr.dtype)
    _, y_c, X_offset, y_offset, X_scale, _ = _preprocess_data(
        X_tr, y_tr, fit_intercept=True, copy=False, sample_weight=sw, rescale_with_sw=False)
    n_tr, n_features = X_tr.shape
    del X_tr
    # _ridge_regression: sample-weight rescaling of y (X is replaced by the masked rescaled view)
    sw = _check_sample_weight(sw, y_c, dtype=np.float32)
    _, y_r, sqrt_sw = _rescale_data(sp.csr_matrix((n_tr, 1), dtype=np.float32), y_c, sw)
    alpha_arr = np.asarray(alpha, dtype=np.float32).ravel()
    alpha_arr = np.full((y_r.shape[1],), float(alpha_arr[0]), dtype=alpha_arr.dtype)
    # _solve_lsqr
    Xs_tr = RowSubset(Xs, rows)
    X1 = _get_rescaled_operator(Xs_tr, X_offset / X_scale, sqrt_sw)
    coefs = np.empty((y_r.shape[1], n_features), dtype=Xs.dtype)
    n_iter = np.empty(y_r.shape[1], dtype=np.int32)
    sqrt_alpha = np.sqrt(alpha_arr)
    for i in range(y_r.shape[1]):
        info = lsqr(X1, y_r[:, i], damp=sqrt_alpha[i], atol=ridge.tol, btol=ridge.tol, iter_lim=ridge.max_iter)
        coefs[i] = info[0]
        n_iter[i] = info[2]
    ridge.coef_, ridge.n_iter_, ridge.solver_ = np.asarray(coefs), n_iter, "lsqr"
    ridge._set_intercept(X_offset, y_offset, X_scale)
    ridge.n_features_in_ = n_features
    return ridge


def predict_rows(model, X, rows) -> np.ndarray:
    return model.predict(X[rows])


# =========================================================================== stages
def paths(version: str, root: Path):
    name = VERSIONS[version][0]
    return {"model": root / name, "work": root / "work" / version, "shared": root / "work" / "shared"}


def stage_prep(version: str, train_path: Path, root: Path) -> None:
    p = paths(version, root)
    p["model"].mkdir(parents=True, exist_ok=True); p["work"].mkdir(parents=True, exist_ok=True)
    H = historical_module(version, p["work"])
    log(f"[{version}] loading {train_path}")
    df = H.load_dataframe(train_path, max_rows=None)
    # --- verbatim from train_pipeline (unsupervised_to_supervised branch)
    if "nrc_word_coverage" in df.columns and "log_n_words" in df.columns:
        mask = (df["nrc_word_coverage"] >= 0.50) & (df["log_n_words"] >= 2.0)
        if mask.sum() >= 5_000:
            df = df.loc[mask].reset_index(drop=True)
    y_mat, sample_weight, va_bundle = H.fit_unsupervised_va_constructor(df)
    joblib.dump(va_bundle, p["model"] / "unsupervised_va.joblib", compress=3)
    exclude_prefixes = ("nrc_", "ctx_")
    X_tab, base_cols = H.build_tabular_features(df)
    base_cols = [c for c in base_cols if not c.startswith(exclude_prefixes)]
    drop_cols = [c for c in X_tab.columns if c.startswith(exclude_prefixes) or "nrc" in c.lower()]
    X_tab = X_tab.drop(columns=drop_cols)
    if version == "v4":
        groups = pd.util.hash_pandas_object(df[TEXT_COL].fillna("").astype(str), index=False).values
        folds = list(H.GroupKFold(n_splits=5).split(X_tab, groups=groups))
    else:
        folds = list(H.KFold(n_splits=5, shuffle=True, random_state=42).split(X_tab))
    # --- end verbatim
    X_tab.to_parquet(p["work"] / "X_tab.parquet")
    np.save(p["work"] / "y_mat.npy", y_mat)
    np.save(p["work"] / "sample_weight.npy", sample_weight)
    np.save(p["work"] / "ids.npy", df["id"].to_numpy())
    np.savez(p["work"] / "folds.npz", **{f"tr{k}": tr for k, (tr, _) in enumerate(folds)},
             **{f"va{k}": va for k, (_, va) in enumerate(folds)})
    (p["work"] / "base_cols.json").write_text(json.dumps(base_cols))
    log(f"[{version}] prep done: {len(df):,} rows, {X_tab.shape[1]} tabular columns")


def load_folds(work: Path):
    z = np.load(work / "folds.npz")
    return [(z[f"tr{k}"], z[f"va{k}"]) for k in range(5)]


def stage_tfidf(version: str, train_path: Path, root: Path) -> None:
    p = paths(version, root)
    df = pd.read_parquet(train_path, columns=["id", TEXT_COL, "nrc_word_coverage", "log_n_words"])
    mask = (df["nrc_word_coverage"] >= 0.50) & (df["log_n_words"] >= 2.0)
    if mask.sum() >= 5_000:
        df = df.loc[mask].reset_index(drop=True)
    if not np.array_equal(df["id"].to_numpy(), np.load(p["work"] / "ids.npy", allow_pickle=True)):
        raise RuntimeError("TF-IDF rows differ from the prepared training rows")
    texts = df[TEXT_COL].fillna("").astype(str).tolist()
    del df
    vecs, X = build_tfidf(texts, p["shared"])
    log(f"tfidf matrix {X.shape}, nnz {X.nnz:,}")
    Xs = rescaled_matrix(X, np.load(p["work"] / "sample_weight.npy"), p["shared"])
    log(f"rescaled matrix ready (nnz {Xs.nnz:,})")


def stage_ridge(version: str, root: Path) -> None:
    p = paths(version, root)
    vecs = export_vectorizers(joblib.load(p["shared"] / "vectorizers.joblib"))
    meta = json.loads((p["shared"] / "tfidf_meta.json").read_text())
    y_mat = np.load(p["work"] / "y_mat.npy")
    sw = np.load(p["work"] / "sample_weight.npy")
    shape = (len(y_mat), meta["word"]["n_features"] + meta["char"]["n_features"])
    X = load_csr(p["shared"], "X", shape)
    Xs = rescaled_matrix(X, sw, p["shared"])
    folds = load_folds(p["work"])
    oof_ridge = np.zeros_like(y_mat, dtype=np.float32)
    n_iter = {}
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        t0 = time.time()
        ridge = fit_ridge_exact(X, Xs, y_mat, sw, tr_idx, alpha=3.0, random_state=42 + fold_idx)
        oof_ridge[va_idx] = predict_rows(ridge, X, va_idx).astype(np.float32)
        n_iter[f"fold{fold_idx}"] = ridge.n_iter_.tolist()
        log(f"[{version}] ridge fold {fold_idx + 1}/5 n_iter={ridge.n_iter_.tolist()} ({time.time() - t0:.0f}s)")
    full_ridge = fit_ridge_exact(X, Xs, y_mat, sw, None, alpha=3.0, random_state=42)
    n_iter["full"] = full_ridge.n_iter_.tolist()
    log(f"[{version}] ridge full n_iter={full_ridge.n_iter_.tolist()}")
    H = historical_module(version, p["work"])
    for j, tcol in enumerate(TARGET_COLS):
        ccc = H.lins_ccc(y_mat[:, j], oof_ridge[:, j])
        rmse = H.root_mean_squared_error(y_mat[:, j], oof_ridge[:, j])
        print(f"  [Ridge OOF] {tcol}: Lin's CCC={ccc:.4f} | RMSE={rmse:.5f}")
    np.save(p["work"] / "oof_ridge.npy", oof_ridge)
    (p["work"] / "ridge_n_iter.json").write_text(json.dumps(n_iter))
    joblib.dump({"word_vec": vecs[0], "char_vec": vecs[1], "ridge": full_ridge},
                p["model"] / "tfidf_ridge.joblib", compress=3)


def stage_lgbm(version: str, root: Path, t_start: float | None = None) -> dict:
    p = paths(version, root)
    H = historical_module(version, p["work"])
    lgb = H.lgb
    t0 = t_start or time.time()
    X_tab = pd.read_parquet(p["work"] / "X_tab.parquet")
    y_mat = np.load(p["work"] / "y_mat.npy")
    sample_weight = np.load(p["work"] / "sample_weight.npy")
    oof_ridge = np.load(p["work"] / "oof_ridge.npy")
    folds = load_folds(p["work"])
    base_cols = json.loads((p["work"] / "base_cols.json").read_text())
    n_splits, mode, use_tfidf = 5, "unsupervised_to_supervised", True
    models_dir = p["model"]
    # ------------------------------------------------------------- verbatim from train_pipeline
    X_tab = pd.concat(
        [X_tab, pd.DataFrame({"oof_ridge_valence": oof_ridge[:, 0], "oof_ridge_arousal": oof_ridge[:, 1]}, index=X_tab.index)],
        axis=1,
    )
    backend = "lightgbm" if H.HAS_LGB else "hist_gbm"
    lgb_params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_estimators": 1500,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    metrics = {}
    calibrators = {}
    oof_preds = np.zeros_like(y_mat, dtype=np.float32)
    for j, tcol in enumerate(TARGET_COLS):
        print(f"\n[stage 2] Training {n_splits}-fold {backend} for {tcol} ...")
        fold_models = []
        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            sw_tr = sample_weight[tr_idx] if sample_weight is not None else None
            model = lgb.LGBMRegressor(**{**lgb_params, "random_state": 42 + fold_idx})
            model.fit(
                X_tab.iloc[tr_idx],
                y_mat[tr_idx, j],
                sample_weight=sw_tr,
                eval_set=[(X_tab.iloc[va_idx], y_mat[va_idx, j])],
                callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
            )
            n_iter = model.best_iteration_
            oof_preds[va_idx, j] = model.predict(X_tab.iloc[va_idx]).astype(np.float32)
            fold_models.append(model)
            f_ccc = H.lins_ccc(y_mat[va_idx, j], oof_preds[va_idx, j])
            print(f"  Fold {fold_idx + 1}/{n_splits} | n_iter={n_iter} | Lin's CCC={f_ccc:.4f}", flush=True)
        raw_ccc = H.lins_ccc(y_mat[:, j], oof_preds[:, j])
        cal = H.fit_ccc_calibrator(y_mat[:, j], oof_preds[:, j])
        cal_preds = H.apply_ccc_calibrator(oof_preds[:, j], cal)
        cal_ccc = H.lins_ccc(y_mat[:, j], cal_preds)
        rmse = float(H.root_mean_squared_error(y_mat[:, j], cal_preds))
        mae = float(H.mean_absolute_error(y_mat[:, j], cal_preds))
        calibrators[tcol] = cal
        metrics[tcol] = {
            "raw_ccc": round(raw_ccc, 5),
            "calibrated_ccc": round(cal_ccc, 5),
            "rmse": round(rmse, 5),
            "mae": round(mae, 5),
        }
        print(
            f"==> [GBDT OOF] {tcol}: raw CCC={raw_ccc:.4f} -> calibrated CCC={cal_ccc:.4f} "
            f"(scale={cal['scale']:.3f}) | RMSE={rmse:.5f}"
        )
        joblib.dump(fold_models, models_dir / f"lgbm_{tcol}.joblib", compress=3)
    mean_ccc = float(np.mean([metrics[t]["calibrated_ccc"] for t in TARGET_COLS]))
    print(f"\n[SUMMARY] Mode={mode} | Mean OOF Lin's CCC = {mean_ccc:.4f}")
    meta = {
        "mode": mode,
        "backend": backend,
        "base_cols": base_cols,
        "feature_cols": list(X_tab.columns),
        "use_tfidf": use_tfidf,
        "n_splits": n_splits,
        "calibrators": calibrators,
        "metrics": metrics,
        "mean_oof_ccc": round(mean_ccc, 5),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (models_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    # ------------------------------------------------------------- end verbatim
    log(f"[{version}] lgbm done; artifacts in {models_dir}")
    return meta


def stage_predict(version: str, root: Path, test_path: Path, out_csv: Path, chunk_rows: int = 50_000) -> Path:
    """Historical src/modeling/predict.run_inference (unchanged since v2), applied to row chunks.
    predict.py imports the Phase-1 transform and calibrator from src.modeling.train, which differ by
    commit, so they are bound to the version's own historical train.py, as at that commit."""
    import src.modeling.predict as predict_module
    p = paths(version, root)
    H = historical_module(version, p["work"])
    predict_module.transform_unsupervised_va = H.transform_unsupervised_va
    predict_module.apply_ccc_calibrator = H.apply_ccc_calibrator
    run_inference = predict_module.run_inference
    tmp = p["work"] / "predict_chunks"
    tmp.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(test_path)
    outs = []
    for k, batch in enumerate(pf.iter_batches(batch_size=chunk_rows)):
        part_in, part_out = tmp / f"in_{k:03d}.parquet", tmp / f"out_{k:03d}.csv"
        if not part_out.exists():
            pq.write_table(pa.Table.from_batches([batch]), part_in)
            run_inference(part_in, part_out, p["model"])
            part_in.unlink()
        outs.append(pd.read_csv(part_out))
    pred = pd.concat(outs, ignore_index=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        raise FileExistsError(out_csv)
    pred.to_csv(out_csv, index=False)
    log(f"[{version}] predictions -> {out_csv}")
    return out_csv


def compare(reconstructed: Path, historical: Path) -> dict:
    a = pd.read_csv(reconstructed)
    b = pd.read_csv(historical)
    m = b.merge(a, on="id", suffixes=("_hist", "_rec"), how="left", validate="one_to_one")
    out = {"rows": len(b), "missing_ids": int(m[f"{TARGET_COLS[0]}_rec"].isna().sum())}
    for c in TARGET_COLS:
        h, r = m[f"{c}_hist"].to_numpy(float), m[f"{c}_rec"].to_numpy(float)
        d = r - h
        out[c] = {"mae": float(np.mean(np.abs(d))), "rmse": float(np.sqrt(np.mean(d ** 2))),
                  "max_abs": float(np.max(np.abs(d))), "pearson": float(np.corrcoef(h, r)[0, 1]),
                  "exact_rows": int(np.sum(d == 0)), "within_1e-6": int(np.sum(np.abs(d) <= 1e-6)),
                  "mean_hist": float(h.mean()), "mean_rec": float(r.mean()),
                  "sd_hist": float(h.std()), "sd_rec": float(r.std())}
    return out


# =========================================================================== equivalence
def equivalence(scratch: Path, n_docs: int = 30_000, e2e_rows: int = 40_000) -> dict:
    scratch.mkdir(parents=True, exist_ok=True)
    report = {}
    df = pd.read_parquet(TRAIN, columns=["id", TEXT_COL, "nrc_word_coverage", "log_n_words"])
    df = df.loc[(df["nrc_word_coverage"] >= 0.50) & (df["log_n_words"] >= 2.0)].reset_index(drop=True)
    texts = df[TEXT_COL].fillna("").astype(str).iloc[:n_docs].tolist()
    del df

    # E1: TF-IDF
    log("E1 native TF-IDF ...")
    w_nat, c_nat = historical_vectorizers()
    X_nat = sp.hstack([w_nat.fit_transform(texts), c_nat.fit_transform(texts)]).tocsr()
    log("E1 streaming TF-IDF ...")
    vecs, X_low = build_tfidf(texts, scratch / "e1", chunk=4_000)
    X_low_mem = sp.csr_matrix((np.asarray(X_low.data), np.asarray(X_low.indices), np.asarray(X_low.indptr)),
                              shape=X_low.shape)
    exported = export_vectorizers(vecs)
    e1 = {"type_native": type(X_nat).__name__, "shape_equal": X_nat.shape == X_low.shape,
          "indptr_equal": bool(np.array_equal(X_nat.indptr, X_low_mem.indptr)),
          "indices_equal": bool(np.array_equal(X_nat.indices, X_low_mem.indices)),
          "data_bitwise_equal": bool(np.array_equal(X_nat.data.view(np.uint32), X_low_mem.data.view(np.uint32)))}
    for name, nat, low in (("word", w_nat, exported[0]), ("char", c_nat, exported[1])):
        e1[name] = {"vocabulary_equal": nat.vocabulary_ == low.vocabulary_,
                    "idf_bitwise_equal": bool(np.array_equal(nat.idf_.view(np.uint32), low.idf_.view(np.uint32))),
                    "attributes_equal": sorted(vars(nat)) == sorted(vars(low)),
                    "transform_equal": bool((nat.transform(texts[:3000]) != low.transform(texts[:3000])).nnz == 0)}
    report["E1_tfidf"] = e1
    log(f"E1 {e1}")

    # E2: Ridge on the same matrix, GroupKFold-like split, real-looking weights
    rng = np.random.default_rng(0)
    y = rng.normal(0.5, 0.1, (n_docs, 2)).astype(np.float32) + X_nat[:, :2].toarray().astype(np.float32)
    sw = rng.uniform(0.1, 1.0, n_docs).astype(np.float32)
    tr = np.sort(rng.choice(n_docs, int(0.8 * n_docs), replace=False))
    va = np.setdiff1d(np.arange(n_docs), tr)
    nat = Ridge(alpha=3.0, solver="lsqr", random_state=42).fit(X_nat[tr], y[tr], sample_weight=sw[tr])
    Xs = rescaled_matrix(X_low, sw, scratch / "e1", prefix="Xs_e2")
    low = fit_ridge_exact(X_low, Xs, y, sw, tr, alpha=3.0, random_state=42)
    nat_full = Ridge(alpha=3.0, solver="lsqr", random_state=42).fit(X_nat, y, sample_weight=sw)
    low_full = fit_ridge_exact(X_low, Xs, y, sw, None, alpha=3.0, random_state=42)
    e2 = {}
    for label, a, b in (("fold", nat, low), ("full", nat_full, low_full)):
        e2[label] = {"coef_bitwise_equal": bool(np.array_equal(a.coef_, b.coef_)),
                     "intercept_equal": bool(np.array_equal(a.intercept_, b.intercept_)),
                     "n_iter": [a.n_iter_.tolist(), b.n_iter_.tolist()],
                     "max_abs_coef_diff": float(np.max(np.abs(a.coef_ - b.coef_))),
                     "pred_va_equal": bool(np.array_equal(a.predict(X_nat[va]), predict_rows(b, X_low, va))),
                     "attributes_equal": sorted(vars(a)) == sorted(vars(b))}
    report["E2_ridge"] = e2
    log(f"E2 {e2}")

    # E3: end to end on a small training file: historical train_pipeline vs this reconstruction
    small = scratch / "e3_train.parquet"
    if not small.exists():
        idx = np.sort(np.random.default_rng(1).choice(869_896, e2e_rows, replace=False))
        pq.write_table(pq.read_table(TRAIN).take(pa.array(idx)), small)
    test_small = scratch / "e3_test.parquet"
    if not test_small.exists():
        pq.write_table(pq.read_table(TEST).slice(0, 20_000), test_small)
    e3 = {}
    for version in ("v4", "v2"):
        H = historical_module(version, scratch / "e3_src")
        nat_dir = scratch / f"e3_native_{version}"
        if not (nat_dir / "metadata.json").exists():
            log(f"E3 native train_pipeline {version} ...")
            H.train_pipeline(small, nat_dir, n_splits=5)
        low_root = scratch / "e3_lowmem"
        name = VERSIONS[version][0]
        if not (low_root / name / "metadata.json").exists():
            log(f"E3 low-memory pipeline {version} ...")
            stage_prep(version, small, low_root)
            stage_tfidf(version, small, low_root)
            stage_ridge(version, low_root)
            stage_lgbm(version, low_root)
        from src.modeling.predict import run_inference
        a = run_inference(test_small, scratch / f"e3_pred_native_{version}.csv", nat_dir)
        b = run_inference(test_small, scratch / f"e3_pred_lowmem_{version}.csv", low_root / name)
        mn = json.loads((nat_dir / "metadata.json").read_text())
        ml = json.loads((low_root / name / "metadata.json").read_text())
        e3[version] = {
            "predictions_equal": {c: bool(np.array_equal(a[c].to_numpy(), b[c].to_numpy())) for c in TARGET_COLS},
            "max_abs_diff": {c: float(np.max(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) for c in TARGET_COLS},
            "calibrators_equal": mn["calibrators"] == ml["calibrators"],
            "metrics_equal": mn["metrics"] == ml["metrics"],
            "feature_cols_equal": mn["feature_cols"] == ml["feature_cols"],
        }
        log(f"E3 {version}: {e3[version]}")
    report["E3_end_to_end"] = e3
    (scratch / "equivalence_report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["equivalence", "prep", "tfidf", "ridge", "lgbm", "predict", "compare"])
    ap.add_argument("--version", choices=list(VERSIONS), default="v4")
    ap.add_argument("--scratch", type=Path, default=LOWMEM / "equivalence")
    args = ap.parse_args()
    v = args.version
    if args.stage == "equivalence":
        print(json.dumps(equivalence(args.scratch), indent=2))
    elif args.stage == "prep":
        stage_prep(v, TRAIN, LOWMEM)
    elif args.stage == "tfidf":
        stage_tfidf(v, TRAIN, LOWMEM)
    elif args.stage == "ridge":
        stage_ridge(v, LOWMEM)
    elif args.stage == "lgbm":
        stage_lgbm(v, LOWMEM)
    elif args.stage == "predict":
        name = VERSIONS[v][0]
        stage_predict(v, LOWMEM, TEST, ROOT_DIR / "submissions" / "reconstructed" / f"{name}_lowmem.csv")
    elif args.stage == "compare":
        name = VERSIONS[v][0]
        res = compare(ROOT_DIR / "submissions" / "reconstructed" / f"{name}_lowmem.csv",
                      ROOT_DIR / "submissions" / "reference" / f"{name}.csv")
        (LOWMEM / name / "comparison.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
