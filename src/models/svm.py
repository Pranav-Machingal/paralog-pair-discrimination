import os
import glob
import ctypes
import site
import warnings
import numpy as np
from sklearn.svm import LinearSVC as SklearnLinearSVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from joblib import Parallel, delayed

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Preload NVIDIA shared libraries if installed via pip wheels to enable cuML import
try:
  for p in site.getsitepackages():
    nv_dir = os.path.join(p, 'nvidia')
    if os.path.isdir(nv_dir):
      for so in sorted(glob.glob(f'{nv_dir}/*/lib/*.so*')):
        try:
          ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
        except Exception:
          pass
except Exception:
  pass

# Check cuML availability
HAS_CUML = False
try:
  import cuml
  from cuml.svm import LinearSVC as CumlLinearSVC
  HAS_CUML = True
except ImportError:
  pass

class CumlLinearSVCWrapper(BaseEstimator, ClassifierMixin):
  """
  GPU-accelerated cuML LinearSVC wrapper.
  Converts alpha loss weight to sample_weight on-the-fly to avoid cuML class_weight dictionary segfault.
  """
  def __init__(self, C=1.0, alpha=0.5, use_intercept=True, max_iter=50000):
    self.C = C
    self.alpha = float(alpha)
    self.use_intercept = use_intercept
    self.max_iter = max_iter
    self.model = CumlLinearSVC(
      C=self.C,
      loss='hinge',
      fit_intercept=self.use_intercept,
      max_iter=self.max_iter
    )

  def fit(self, X, y):
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32)
    self.classes_ = np.unique(y_arr)
    self.is_fitted_ = True
    sample_weight = np.where(y_arr == 0, self.alpha, 1.0 - self.alpha).astype(np.float32)
    self.model.fit(X_arr, y_arr, sample_weight=sample_weight)
    return self

  def predict(self, X):
    X_arr = np.asarray(X, dtype=np.float32)
    preds = self.model.predict(X_arr)
    if hasattr(preds, 'to_numpy'):
      return preds.to_numpy()
    return np.asarray(preds)

  @property
  def coef_(self):
    if hasattr(self.model, 'coef_'):
      c = self.model.coef_
      return c.to_numpy() if hasattr(c, 'to_numpy') else np.asarray(c)
    return None

  @property
  def intercept_(self):
    if hasattr(self.model, 'intercept_'):
      b = self.model.intercept_
      return b.to_numpy() if hasattr(b, 'to_numpy') else np.asarray(b)
    return None

def is_cuml_available():
  return HAS_CUML

def resolve_device_for_feature(device_mode='auto', feat_dim=20, n_samples=100, gpu_min_n=2500):
  """
  Determines whether to execute on GPU (cuML) or CPU (LIBLINEAR) based on device mode,
  feature dimension D, and sample size N.
  Rule:
  - 'cpu': False
  - 'gpu': True (if cuML available)
  - 'auto': True iff (cuML available AND feat_dim >= 4000 AND n_samples >= gpu_min_n)
  """
  if device_mode == 'cpu':
    return False
  if device_mode == 'gpu':
    return bool(HAS_CUML)
  # 'auto'
  return bool(HAS_CUML and feat_dim >= 4000 and n_samples >= gpu_min_n)

def create_linear_svc(C=1.0, alpha=0.5, use_intercept=True, use_gpu=False, scale=True, max_iter=2000, tol=1e-4, random_state=42):
  """
  Creates a LinearSVC instance (or Pipeline with StandardScaler) using either cuML (GPU) or scikit-learn (CPU).
  Loss is hinge, with class-wise loss weights: class 0 -> alpha, class 1 -> (1 - alpha).
  """
  class_weight = {0: float(alpha), 1: float(1.0 - alpha)}
  
  if use_gpu and HAS_CUML:
    try:
      svc = CumlLinearSVCWrapper(
        C=C,
        alpha=alpha,
        use_intercept=use_intercept,
        max_iter=max_iter
      )
    except Exception:
      svc = SklearnLinearSVC(
        C=C,
        loss='hinge',
        tol=tol,
        class_weight=class_weight,
        fit_intercept=use_intercept,
        max_iter=max_iter,
        random_state=random_state
      )
  else:
    svc = SklearnLinearSVC(
      C=C,
      loss='hinge',
      tol=tol,
      class_weight=class_weight,
      fit_intercept=use_intercept,
      max_iter=max_iter,
      random_state=random_state
    )

  if scale:
    return make_pipeline(StandardScaler(), svc)
  return svc

def prepare_cv_splits(X, y, scale=True, n_splits=5, random_state=42, out_dtype=np.float64):
  """
  Pre-splits and pre-standardizes inner CV folds once to eliminate redundant StandardScaler passes.
  Ensures zero test leakage: StandardScaler is fit solely on X_tr and applied to X_va.
  Dynamically bounds n_splits by minority class count to support small sample regimes.
  """
  min_samples = int(np.min(np.bincount(np.asarray(y, dtype=int))))
  effective_splits = max(2, min(n_splits, min_samples))
  skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)
  cv_splits = []
  for train_idx, val_idx in skf.split(X, y):
    X_tr = np.array(X[train_idx], dtype=np.float64, copy=True)
    y_tr = y[train_idx]
    X_va = np.array(X[val_idx], dtype=np.float64, copy=True)
    y_val = y[val_idx]
    if scale:
      scaler = StandardScaler()
      X_tr = scaler.fit_transform(X_tr)
      X_va = scaler.transform(X_va)
    if out_dtype != np.float64:
      X_tr = np.asarray(X_tr, dtype=out_dtype)
      X_va = np.asarray(X_va, dtype=out_dtype)
    cv_splits.append((X_tr, y_tr, X_va, y_val))
  return cv_splits

def _eval_candidate(c, a, cv_splits, use_intercept, use_gpu, random_state):
  """
  Evaluates balanced accuracy across pre-standardized inner CV splits for a given (c, a).
  """
  scores = []
  for X_tr, y_tr, X_va, y_val in cv_splits:
    clf = create_linear_svc(C=c, alpha=a, use_intercept=use_intercept, use_gpu=use_gpu, scale=False, random_state=random_state)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_va)
    scores.append(balanced_accuracy_score(y_val, y_pred))
  return float(np.mean(scores)), float(c), float(a)

def evaluate_cv_score(X, y, C, alpha, use_intercept, use_gpu=False, scale=True, n_splits=5, random_state=42):
  """
  Evaluates balanced accuracy across stratified CV splits for a given (C, alpha).
  Kept for backward compatibility.
  """
  splits = prepare_cv_splits(X, y, scale=scale, n_splits=n_splits, random_state=random_state)
  score, _, _ = _eval_candidate(C, alpha, splits, use_intercept, use_gpu, random_state)
  return score

def evaluate_cv_all_metrics(X_or_splits, y=None, C=1.0, alpha=0.5, use_intercept=True, use_gpu=False, scale=True, n_splits=5, random_state=42):
  """
  Evaluates accuracy, balanced accuracy, and macro F1 across stratified CV splits.
  Accepts either precomputed cv_splits or raw (X, y).
  """
  if isinstance(X_or_splits, list):
    cv_splits = X_or_splits
  else:
    cv_splits = prepare_cv_splits(X_or_splits, y, scale=scale, n_splits=n_splits, random_state=random_state)

  acc_scores = []
  bal_scores = []
  f1_scores = []
  
  for X_tr, y_tr, X_va, y_val in cv_splits:
    clf = create_linear_svc(C=C, alpha=alpha, use_intercept=use_intercept, use_gpu=use_gpu, scale=False, random_state=random_state)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_va)
    acc_scores.append(accuracy_score(y_val, y_pred))
    bal_scores.append(balanced_accuracy_score(y_val, y_pred))
    f1_scores.append(f1_score(y_val, y_pred, average='macro'))
    
  return float(np.mean(acc_scores)), float(np.mean(bal_scores)), float(np.mean(f1_scores))

def train_linear_svm_grid_search(X_train, y_train, use_gpu=False, scale=True, verbose=False, random_state=42, n_jobs=-1):
  """
  2-Stage coarse-to-fine grid search over (C, alpha) parameter space with StandardScaler pipeline.
  Evaluates candidate parameters in parallel across available CPU cores using joblib.Parallel.
  Pre-standardizes inner CV folds once to ensure zero redundant data scaling and zero test leakage.
  Returns: (best_model, best_C, best_alpha, val_acc, val_bal_acc, val_f1)
  """
  # When scale is True, centering makes fit_intercept=True always valid
  use_intercept = True if scale else not np.allclose(np.sum(X_train, axis=1), np.sum(X_train, axis=1)[0], atol=1e-5)
  effective_n_jobs = 1 if use_gpu else (min(4, os.cpu_count() or 4) if n_jobs == -1 else n_jobs)

  # Pre-split and pre-standardize inner folds once (float32 for cuML avoids 2x RAM & redundant casts)
  out_dtype = np.float32 if use_gpu else np.float64
  cv_splits = prepare_cv_splits(X_train, y_train, scale=scale, n_splits=5, random_state=random_state, out_dtype=out_dtype)

  # Stage 1: Coarse Grid
  coarse_C = np.logspace(-4, 3, 8) if scale else np.logspace(-3, 3, 7)
  coarse_alpha = [0.1, 0.3, 0.5, 0.7, 0.9]
  coarse_candidates = [(c, a) for c in coarse_C for a in coarse_alpha]

  stage1_results = Parallel(n_jobs=effective_n_jobs, prefer='threads')(
    delayed(_eval_candidate)(c, a, cv_splits, use_intercept, use_gpu, random_state)
    for c, a in coarse_candidates
  )
  best_score, best_C, best_alpha = max(stage1_results, key=lambda res: res[0])

  # Stage 2: Fine Grid centered around best (C, alpha)
  fine_C = np.logspace(np.log10(best_C) - 0.5, np.log10(best_C) + 0.5, 5)
  fine_alpha = np.clip(np.linspace(best_alpha - 0.1, best_alpha + 0.1, 5), 0.05, 0.95)
  fine_candidates = [(c, a) for c in fine_C for a in fine_alpha]

  stage2_results = Parallel(n_jobs=effective_n_jobs, prefer='threads')(
    delayed(_eval_candidate)(c, a, cv_splits, use_intercept, use_gpu, random_state)
    for c, a in fine_candidates
  )
  best_fine_score, best_fine_C, best_fine_alpha = max(stage2_results, key=lambda res: res[0])
  if best_fine_score > best_score:
    best_score = best_fine_score
    best_C = best_fine_C
    best_alpha = best_fine_alpha

  val_acc, val_bal, val_f1 = evaluate_cv_all_metrics(
    cv_splits, C=best_C, alpha=best_alpha, use_intercept=use_intercept, use_gpu=use_gpu, random_state=random_state
  )

  if verbose:
    print(f"    Best params: C={best_C:.4g}, alpha={best_alpha:.2f} (Val AM: {val_bal:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f})")
    
  # Train final model on complete X_train and release inner-CV split buffers
  del cv_splits
  import gc
  gc.collect()
  final_clf = create_linear_svc(C=best_C, alpha=best_alpha, use_intercept=use_intercept, use_gpu=use_gpu, scale=scale, random_state=random_state)
  final_clf.fit(X_train, y_train)
  
  return final_clf, best_C, best_alpha, val_acc, val_bal, val_f1
