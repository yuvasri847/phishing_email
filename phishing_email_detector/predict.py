"""Check a new email.

Usage:
    python predict.py --text "Your account is suspended. Verify: http://bit.ly/abc"
    python predict.py --file email.txt
    python predict.py                      # type or paste an email, end with an empty line
"""
import argparse
import sys

import joblib

from features import FEATURE_NAMES, extract_features, find_urls

REASONS = {
    "has_ip_url": "a link uses an IP address instead of a domain name",
    "has_url_shortener": "a link uses a URL shortener (hides the real site)",
    "has_at_in_url": "a link contains '@' (can hide the real site)",
    "has_hyphen_in_domain": "a link domain has hyphens (like brand-secure-login)",
    "has_suspicious_tld": "a link ends with a suspicious domain type (.xyz, .top, ...)",
    "has_digit_in_domain_word": "a link domain mixes letters and numbers (like paypa1)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text")
    ap.add_argument("--file")
    ap.add_argument("--model", default="outputs/phishing_model.joblib")
    args = ap.parse_args()

    if args.text:
        text = args.text
    elif args.file:
        text = open(args.file, encoding="utf-8", errors="ignore").read()
    else:
        print("Paste the email, then press Enter on an empty line:")
        text = "\n".join(iter(sys.stdin.readline, "\n"))

    try:
        model = joblib.load(args.model)
    except FileNotFoundError:
        sys.exit("Model not found. Run: python train.py")

    prob = model.predict_proba([text])[0][1]
    label = "PHISHING" if prob >= 0.5 else "SAFE"
    print(f"\nResult: {label}   (phishing probability: {prob * 100:.1f}%)")

    feats = dict(zip(FEATURE_NAMES, extract_features(text)))
    urls = find_urls(text)
    if urls:
        print("Links found:", ", ".join(urls))
    flags = [msg for key, msg in REASONS.items() if feats[key]]
    if feats["num_http_only_urls"]:
        flags.append("a link does not use HTTPS")
    if feats["num_keywords"] >= 3:
        flags.append(f"many suspicious words ({int(feats['num_keywords'])} found, like 'verify', 'urgent')")
    if flags:
        print("Warning signs:")
        for f in flags:
            print("  -", f)


if __name__ == "__main__":
    main()
