"""Demand forecasting, price effect and order advice. Pure Python.

Model: ridge regression on log(units) with trend, weekday, festival and log(price).
"""
import csv
import io
import math
from datetime import date, timedelta

MIN_DAYS = 60
TEST_DAYS = 28


def parse(text):
    """CSV with columns date,product,units,price,festival -> {product: rows sorted by date}."""
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    need = {"date", "product", "units", "price"}
    if not reader.fieldnames or not need <= set(reader.fieldnames):
        raise ValueError("CSV needs the columns: date, product, units, price (festival is optional).")
    data = {}
    for line, row in enumerate(reader, 2):
        try:
            day = date.fromisoformat(row["date"].strip())
            units, price = float(row["units"]), float(row["price"])
            festival = int(row.get("festival") or 0)
            if not (0 <= units < 1e7 and 0 < price < 1e7 and festival in (0, 1)):
                raise ValueError
        except (ValueError, TypeError, AttributeError):
            raise ValueError(f"Bad value on CSV line {line}.")
        name = (row["product"] or "").strip()
        if not name:
            raise ValueError(f"Missing product on CSV line {line}.")
        days = data.setdefault(name, {})
        if day in days:
            raise ValueError(f"Two rows for {name} on {day}. Use one row per day.")
        days[day] = (day, units, price, festival)
    if not data:
        raise ValueError("The CSV has no sales rows.")
    return {name: sorted(days.values()) for name, days in data.items()}


def features(day, price, festival, start):
    weekday = [1.0 if day.weekday() == i else 0.0 for i in range(6)]
    return [1.0, (day - start).days / 365, *weekday, float(festival), math.log(price)]


def solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    w = [0.0] * n
    for r in range(n - 1, -1, -1):
        w[r] = (m[r][n] - sum(m[r][k] * w[k] for k in range(r + 1, n))) / m[r][r]
    return w


class Model:
    def __init__(self, rows):
        self.start = rows[0][0]
        x = [features(d, p, f, self.start) for d, _, p, f in rows]
        y = [math.log1p(u) for _, u, _, _ in rows]
        n = len(x[0])
        a = [[sum(r[i] * r[j] for r in x) + (0.01 if i == j and i else 1e-9 if i == j else 0)
              for j in range(n)] for i in range(n)]
        self.w = solve(a, [sum(r[i] * t for r, t in zip(x, y)) for i in range(n)])
        # A positive price effect is not believable demand behaviour, so drop it.
        self.price_known = len({r[2] for r in rows}) >= 3 and self.w[-1] < 0
        self.mean_log_price = sum(math.log(r[2]) for r in rows) / len(rows)
        if not self.price_known:
            self.w[0] += self.w[-1] * self.mean_log_price
            self.w[-1] = 0.0
        errors = [u - self.predict(d, p, f) for d, u, p, f in rows]
        self.sigma = math.sqrt(sum(e * e for e in errors) / len(errors))

    def predict(self, day, price, festival):
        x = features(day, price, festival, self.start)
        return max(0.0, math.expm1(sum(a * b for a, b in zip(self.w, x))))


def backtest(rows):
    """Hide the last 28 days, then compare the model with 'order like last week'."""
    train, test = rows[:-TEST_DAYS], rows[-TEST_DAYS:]
    model = Model(train)
    history = [r[1] for r in train]
    result = {"model": {"error": 0, "lost": 0, "left": 0}, "guess": {"error": 0, "lost": 0, "left": 0}}
    stock = {"model": 0.0, "guess": 0.0}
    for week in range(0, TEST_DAYS, 7):
        days = test[week:week + 7]
        guess = sum(history[-7:]) / 7
        forecast = {"model": [model.predict(d, p, f) for d, _, p, f in days], "guess": [guess] * len(days)}
        for key in result:
            safety = 1.65 * model.sigma * math.sqrt(7) if key == "model" else 0
            if key == "guess":
                safety = 0.15 * guess * 7  # a shopkeeper's usual 15% extra
            stock[key] = max(stock[key], sum(forecast[key]) + safety)
            for predicted, (_, units, _, _) in zip(forecast[key], days):
                result[key]["error"] += abs(predicted - units)
                result[key]["lost"] += max(0, units - stock[key])
                stock[key] = max(0, stock[key] - units)
            result[key]["left"] += stock[key]
        history += [r[1] for r in days]
    for r in result.values():
        r["error"] = round(r["error"] / len(test), 1)
        r["lost"] = round(r["lost"])
        r["left"] = round(r["left"] / 4)
    return result


def analyse(rows, stock=0, cost=None, price=None, days=7, festival=False):
    if len(rows) < MIN_DAYS:
        raise ValueError(f"Need at least {MIN_DAYS} days of sales per product.")
    if not (0 <= stock < 1e7 and 1 <= days <= 30):
        raise ValueError("Stock must be 0 or more, and days between 1 and 30.")
    model = Model(rows)
    low, high = min(r[2] for r in rows), max(r[2] for r in rows)
    last_day, current = rows[-1][0], rows[-1][2]
    price = current if price is None else min(high, max(low, price))
    cost = round(current * 0.8, 2) if cost is None else cost
    if not 0 <= cost < 1e7:
        raise ValueError("Cost must be 0 or more.")
    future = [last_day + timedelta(i) for i in range(1, days + 1)]

    def total(p):
        return sum(model.predict(d, p, festival) for d in future)

    daily = [model.predict(d, price, festival) for d in future]
    demand = sum(daily)
    safety = 1.65 * model.sigma * math.sqrt(days)
    left, runs_out = stock, None
    for i, value in enumerate(daily, 1):
        left -= value
        if left < 0:
            runs_out = i
            break
    # Only prices the shop has actually charged: no guessing outside the data.
    best, options = price, []
    if model.price_known:
        for i in range(9):
            p = round(low + (high - low) * i / 8, 2)
            options.append({"price": p, "units": round(total(p)), "profit": round((p - cost) * total(p))})
        best = max(options, key=lambda o: o["profit"])["price"]
    return {
        "history": [[str(d), u] for d, u, _, _ in rows[-30:]],
        "forecast": [[str(d), round(v, 1)] for d, v in zip(future, daily)],
        "demand": round(demand), "order": max(0, math.ceil(demand + safety - stock)),
        "runs_out": runs_out, "price": price, "current": current, "cost": cost,
        "low": low, "high": high, "profit": round((price - cost) * demand),
        "price_known": model.price_known, "best_price": best, "options": options,
        "backtest": backtest(rows) if len(rows) >= MIN_DAYS + TEST_DAYS else None,
    }
