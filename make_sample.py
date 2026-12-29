"""Writes sample_sales.csv: made-up daily sales for demo purposes."""
import csv
import random
from datetime import date, timedelta

random.seed(7)
END = date(2026, 12, 28)
FESTIVALS = [(date(2026, 1, 23), 2), (date(2026, 3, 3), 2), (date(2026, 4, 15), 1),
             (date(2026, 10, 17), 5), (date(2026, 11, 8), 2), (date(2026, 12, 24), 3)]
# name: (base units, usual price, price sensitivity, festival lift)
PRODUCTS = {"Rice 1kg": (40, 60, -0.9, 1.3), "Mustard Oil 1L": (18, 180, -1.3, 1.5),
            "Sugar 1kg": (25, 48, -0.8, 1.9), "Biscuit Pack": (55, 20, -1.8, 1.4),
            "Soap": (20, 35, -1.2, 1.0)}


def is_festival(day):
    return any(start <= day < start + timedelta(n) for start, n in FESTIVALS)


with open("sample_sales.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["date", "product", "units", "price", "festival"])
    for name, (base, price, slope, lift) in PRODUCTS.items():
        current = price
        for i in range(365):
            day = END - timedelta(364 - i)
            if i % 14 == 0:
                current = round(price * random.choice([0.92, 0.96, 1, 1.04, 1.08]))
            units = base * (current / price) ** slope
            units *= 1.25 if day.weekday() in (5, 6) else 1
            units *= lift if is_festival(day) else 1
            units *= random.gauss(1, 0.12)
            out.writerow([day, name, max(0, round(units)), current, int(is_festival(day))])
