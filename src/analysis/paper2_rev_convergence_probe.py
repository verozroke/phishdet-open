import numpy as np, time
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from src.experiments import paper2
from src.models.baselines import TFIDF_PARAMS
from src.analysis import rev_common as rc
cfg = paper2.load_config(Path('configs/paper2.yaml')); df = paper2.load_corpus(Path(cfg['corpus']))
urls = df['url_canonical'].to_numpy(); y = df['label'].to_numpy(); months = df['month'].to_numpy().astype(str)
tr = np.flatnonzero(months <= '2026-05'); te = np.load('results/paper2/temporal_fixed/probs/fix_2026-05/test_idx.npy')
vec = TfidfVectorizer(**TFIDF_PARAMS); Xtr = vec.fit_transform(urls[tr]); Xte = vec.transform(urls[te])
ref = np.load('results/paper2/temporal_fixed/probs/fix_2026-05/TFIDF_LR.npy')
print('laptop cache', {k: round(v, 4) for k, v in rc.rates(*rc.confusion(y[te], ref >= 0.5)).items()}, flush=True)
for tol in (1e-4, 1e-6, 1e-8):
    t = time.time()
    lr = LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42, tol=tol).fit(Xtr, y[tr])
    p = lr.predict_proba(Xte)[:, 1]
    print('tol', tol, 'n_iter', int(lr.n_iter_[0]), 'sec', round(time.time() - t), {k: round(v, 4) for k, v in rc.rates(*rc.confusion(y[te], p >= 0.5)).items()},
          'flips vs laptop', int(((p >= .5) != (ref >= .5)).sum()), 'max diff', round(float(np.abs(p - ref).max()), 3), flush=True)
