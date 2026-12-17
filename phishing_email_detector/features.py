"""Feature extraction: URL features + keyword features + text (TF-IDF)."""
import re
from urllib.parse import urlparse

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

URL_RE = re.compile(r"(https?://[^\s<>\"']+|www\.[^\s<>\"']+)", re.I)
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "cutt.ly", "rb.gy"}
BAD_TLDS = {"xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "work", "support", "biz", "icu"}
KEYWORDS = ["urgent", "verify", "suspend", "suspended", "password", "confirm", "click",
            "login", "limited", "winner", "prize", "immediately", "expire", "expires",
            "security alert", "unusual activity", "bank", "account", "update", "locked",
            "refund", "gift card", "act now", "dear customer", "ssn", "invoice"]

FEATURE_NAMES = [
    "num_urls", "num_http_only_urls", "has_ip_url", "has_url_shortener",
    "has_at_in_url", "max_url_length", "max_domain_dots", "has_hyphen_in_domain",
    "has_suspicious_tld", "has_digit_in_domain_word", "num_keywords",
    "num_exclamations", "uppercase_ratio", "log_length",
]


def find_urls(text):
    return [u.rstrip(".,;)") for u in URL_RE.findall(text or "")]


def _domain(url):
    if not url.lower().startswith("http"):
        url = "http://" + url
    return (urlparse(url).hostname or "").lower()


def extract_features(text):
    text = text or ""
    low = text.lower()
    urls = find_urls(text)
    domains = [_domain(u) for u in urls]
    return [
        len(urls),
        sum(u.lower().startswith("http://") for u in urls),
        int(any(IP_RE.match(d) for d in domains)),
        int(any(d in SHORTENERS for d in domains)),
        int(any("@" in u for u in urls)),
        max((len(u) for u in urls), default=0),
        max((d.count(".") for d in domains), default=0),
        int(any("-" in d for d in domains)),
        int(any(d.rsplit(".", 1)[-1] in BAD_TLDS for d in domains if "." in d)),
        int(any(re.search(r"[a-z]\d|\d[a-z]", d.split(".")[0]) for d in domains if d)),
        sum(low.count(k) for k in KEYWORDS),
        text.count("!"),
        sum(c.isupper() for c in text) / max(len(text), 1),
        np.log1p(len(text)),
    ]


class EmailFeatures(BaseEstimator, TransformerMixin):
    """Turns raw email text into a table of numbers."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([extract_features(t) for t in X], dtype=float)


def build_model(classifier):
    """TF-IDF words + hand-made URL/keyword features -> classifier."""
    features = FeatureUnion([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                  min_df=2, max_features=5000)),
        ("handmade", Pipeline([("extract", EmailFeatures()),
                               ("scale", StandardScaler())])),
    ])
    return Pipeline([("features", features), ("clf", classifier)])
