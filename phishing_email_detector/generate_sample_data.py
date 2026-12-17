"""Makes a SAMPLE dataset (data/emails.csv) so the project runs without downloads.

It is fake (synthetic) data for demo only. For real results, use a real dataset
(see README) and run:  python train.py --data your_file.csv
"""
import random
import pandas as pd

random.seed(42)
BRANDS = ["PayPal", "Amazon", "Netflix", "Microsoft", "Apple", "HDFC Bank", "SBI", "Google", "Facebook", "DHL"]
TLDS = ["xyz", "top", "tk", "click", "work", "icu", "com", "info", "net"]
GOOD = ["github.com", "google.com", "microsoft.com", "amazon.com", "linkedin.com",
        "university.edu", "company.com", "docs.python.org", "zoom.us", "slack.com"]
NAMES = ["Priya", "Arun", "Meena", "Rahul", "Divya", "Karthik", "Anita", "Sam", "Lakshmi", "John"]


def bad_url(brand):
    b = brand.lower().replace(" ", "")
    r = random.random()
    if r < 0.2:
        return f"http://{random.randint(11,223)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}/{b}/login.php"
    if r < 0.35:
        return f"http://bit.ly/{random.choice(['3xYz','4aBc','2kLm'])}{random.randint(10,99)}"
    if r < 0.6:
        return f"http://{b}-secure-login.{random.choice(TLDS[:6])}/verify?id={random.randint(1000,99999)}"
    if r < 0.8:
        return f"http://{b.replace('a','4',1).replace('o','0',1)}.{random.choice(TLDS)}/account/update"
    return f"https://{b}.com.account-check.{random.choice(TLDS[:6])}/signin"


PHISH = [
    "Dear customer, your {b} account has been suspended due to unusual activity. Verify your password immediately: {u}",
    "URGENT: Security alert! We detected a login to your {b} account. Click here to confirm your identity or it will be locked: {u}",
    "Congratulations! You are the winner of a {b} gift card prize. Claim now before it expires: {u}",
    "Your {b} payment failed. Update your billing details within 24 hours to avoid account closure. {u}",
    "Final notice: your {b} account will expire today. Login and confirm your details: {u}",
    "You have a refund of $%d waiting from {b}. Enter your bank details to receive it: {u}" % random.randint(50, 900),
    "Hello, IT support here. Your mailbox is full. Re-validate your password to keep receiving emails: {u}",
    "Invoice #%d attached. Open the document to view the payment details: {u}" % random.randint(1000, 9999),
]
# harder phishing: polite, few keywords
PHISH_SOFT = [
    "Hi {n}, I shared a document with you. Please review it here when you can: {u}",
    "Hello {n}, we noticed a small issue with your {b} profile. Please check it at {u}",
    "Hi {n}, your parcel is on hold. Please schedule delivery here: {u}",
]
LEGIT = [
    "Hi {n}, the meeting is moved to 3 PM tomorrow. Agenda is in the shared folder. Thanks, {m}",
    "Hello {n}, please find the project report attached. Let me know your feedback by Friday. Regards, {m}",
    "Hi team, reminder: submit your timesheets by end of week. Details at https://{g}/timesheets. Thanks, {m}",
    "Your order has shipped and will arrive on Monday. Track it at https://{g}/orders/%d. Thank you for shopping." % random.randint(10000, 99999),
    "Hi {n}, are we still on for lunch on Thursday? Let me know. {m}",
    "Newsletter: this week's top articles on machine learning and data science. Read more at https://{g}/blog",
    "Hello {n}, your pull request was merged into main. View it at https://{g}/repo/pull/%d" % random.randint(1, 500),
    "Dear students, the exam schedule is published on the portal https://{g}/exams. Good luck. Regards, {m}",
    "Hi {n}, thanks for your help yesterday. I have sent the notes. Call me if anything is unclear. {m}",
]
# harder legit: look a bit scary but are real
LEGIT_HARD = [
    "Security alert: a new sign-in to your account from Chrome on Windows. If this was you, no action is needed. Review activity at https://{g}/security",
    "Please verify your email address to finish creating your account: https://{g}/verify?token=%d. This link expires in 24 hours." % random.randint(100000, 999999),
    "Your password was changed successfully. If you did not do this, contact support at https://{g}/help",
    "Invoice for your subscription is ready. Amount due: $%d. Download it from https://{g}/billing. Thank you!" % random.randint(10, 99),
    "Hi {n}, urgent: the server is down, please check the logs and update the ticket today. {m}",
]


def make(label, n):
    rows = []
    for _ in range(n):
        n_, m_, b = random.choice(NAMES), random.choice(NAMES), random.choice(BRANDS)
        g = random.choice(GOOD)
        if label == 1:
            t = random.choice(PHISH_SOFT if random.random() < 0.2 else PHISH)
            text = t.format(b=b, n=n_, u=bad_url(b))
        else:
            t = random.choice(LEGIT_HARD if random.random() < 0.2 else LEGIT)
            text = t.format(n=n_, m=m_, g=g)
        if random.random() < 0.3:
            text = "Subject: " + random.choice(["Important", "Hello", "Notice", "Update", "Re: details"]) + "\n" + text
        if random.random() < 0.05:           # a little label noise, like real data
            label_out = 1 - label
        else:
            label_out = label
        rows.append((text, "Phishing Email" if label_out else "Safe Email"))
    return rows


rows = make(1, 800) + make(0, 800)
random.shuffle(rows)
pd.DataFrame(rows, columns=["Email Text", "Email Type"]).to_csv("data/emails.csv", index=False)
print("Saved data/emails.csv with", len(rows), "emails")
