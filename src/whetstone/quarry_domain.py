"""Domain training data on Quarry's e-commerce schema: templates -> validated question/SQL pairs.

Usage (demo DB seeded with ``python -m whetstone.quarry_db``):
``uv run python -m whetstone.quarry_domain --config configs/base.yaml [--db-url URL]``

Steps, in order (each one's count goes into stats.json):
1. slot values (countries, channels, carriers, years, ...) come from Quarry's own files only:
   constants of the copied ``generate.py`` and the CHECK lists of ``schema.sql``;
2. every template is expanded over every combination of its slot values;
3. candidates whose question matches a Quarry eval question (exact or fuzzy) or whose SQL equals
   an eval SQL are dropped;
4. every remaining SQL is executed on the demo DB: an execution error is a template bug and stops
   the run; empty results are dropped;
5. the same number of items is sampled per difficulty, round-robin over templates;
6. optionally, a local Ollama model adds one paraphrase per item (same SQL); a paraphrase must
   keep every slot value and passes the same contamination check;
7. prompt/completion records are length-filtered and written to ``quarry_domain.jsonl``.
"""

import argparse
import itertools
import json
import random
import re
import string
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Literal

from whetstone.config import QuarryDataConfig, RunConfig, load_config
from whetstone.contamination import ContaminationIndex, Match, normalize_question
from whetstone.data_prep import TokenCounter, length_stats, make_token_counter, normalize_sql
from whetstone.metadata import collect_metadata, write_result
from whetstone.prompt import build_completion, build_prompt

Difficulty = Literal["easy", "medium", "hard"]
DIFFICULTIES: tuple[Difficulty, ...] = ("easy", "medium", "hard")
DB_ID = "quarry_ecommerce"

Binding = dict[str, str]
Executor = Callable[[str], int]  # SQL -> number of result rows; raises on an execution error
Paraphraser = Callable[[str], str]  # prompt -> model reply

# Revenue as Quarry defines it (schema comment): orders that are neither cancelled nor refunded.
_REV = "status NOT IN ('cancelled', 'refunded')"
_O_REV = "o.status NOT IN ('cancelled', 'refunded')"
_O_JOIN_C = "orders AS o JOIN customers AS c ON c.customer_id = o.customer_id"
_P_DEPT = (
    "products AS p JOIN categories AS cat ON cat.category_id = p.category_id "
    "JOIN categories AS dept ON dept.category_id = cat.parent_id"
)
_LINES = (
    "order_items AS oi JOIN orders AS o ON o.order_id = oi.order_id "
    "JOIN products AS p ON p.product_id = oi.product_id "
    "JOIN categories AS cat ON cat.category_id = p.category_id"
)
_O_YEAR = "o.order_date >= '{year_start}' AND o.order_date < '{year_end}'"
_YEAR = "order_date >= '{year_start}' AND order_date < '{year_end}'"
_MONTH = "order_date >= '{month_start}' AND order_date < '{month_end}'"


@dataclass(frozen=True)
class Template:
    id: str
    difficulty: Difficulty
    category: str  # Quarry's eval categories, so per-category results line up
    question: str
    sql: str
    slots: tuple[str, ...] = ()
    order_matters: bool = False


@dataclass(frozen=True)
class Item:
    template_id: str
    difficulty: Difficulty
    category: str
    order_matters: bool
    question: str
    sql: str
    literals: tuple[str, ...]  # slot values shown in the question; paraphrases must keep them
    source: Literal["template", "paraphrase"] = "template"


T = Template
TEMPLATES: tuple[Template, ...] = (
    # --- easy: one table, simple filter or aggregate ---
    T("e_city_customers", "easy", "filtering",
      "How many of our customers are located in {city}?",
      "SELECT COUNT(*) AS customers FROM customers WHERE city = {city_sql}", ("city",)),
    T("e_segment_country", "easy", "filtering",
      "How many {segment} customers are based in {country}?",
      "SELECT COUNT(*) AS customers FROM customers "
      "WHERE segment = {segment_sql} AND country = {country_sql}", ("segment", "country")),
    T("e_channel_year", "easy", "filtering",
      "How many orders were placed through the {channel} channel in {year}?",
      f"SELECT COUNT(*) AS orders FROM orders WHERE channel = {{channel_sql}} AND {_YEAR}",
      ("channel", "year")),
    T("e_status_year", "easy", "filtering",
      "How many orders from {year} have the status '{order_status}'?",
      f"SELECT COUNT(*) AS orders FROM orders WHERE status = {{order_status_sql}} AND {_YEAR}",
      ("order_status", "year")),
    T("e_month_shipping", "easy", "aggregation",
      "What is the total shipping fee charged on orders placed in {month_name} {year}?",
      f"SELECT SUM(shipping_fee) AS total_shipping_fee FROM orders WHERE {_MONTH}", ("month",)),
    T("e_method_status", "easy", "filtering",
      "How many {method} payments have the status '{pay_status}'?",
      "SELECT COUNT(*) AS payments FROM payments "
      "WHERE method = {method_sql} AND status = {pay_status_sql}", ("method", "pay_status")),
    T("e_carrier_status", "easy", "filtering",
      "How many {carrier} shipments are marked as '{shipment_status}'?",
      "SELECT COUNT(*) AS shipments FROM shipments "
      "WHERE carrier = {carrier_sql} AND status = {shipment_status_sql}",
      ("carrier", "shipment_status")),
    T("e_price_range", "easy", "filtering",
      "How many products have a list price between {lo} and {hi} USD?",
      "SELECT COUNT(*) AS products FROM products WHERE unit_price BETWEEN {lo} AND {hi}",
      ("price_range",)),
    T("e_country_cities", "easy", "filtering",
      "Which cities in {country} do our customers live in? List them alphabetically.",
      "SELECT DISTINCT city FROM customers WHERE country = {country_sql} ORDER BY city",
      ("country",), order_matters=True),
    T("e_channel_min", "easy", "aggregation",
      "What is the smallest order total ever recorded on the {channel} channel?",
      "SELECT MIN(total_amount) AS min_total FROM orders WHERE channel = {channel_sql}",
      ("channel",)),
    T("e_month_signups", "easy", "filtering",
      "How many people created a customer account in {month_name} {year}?",
      "SELECT COUNT(*) AS customers FROM customers "
      "WHERE signup_date >= '{month_start}' AND signup_date < '{month_end}'", ("month",)),
    T("e_discount_over", "easy", "filtering",
      "How many orders received a discount larger than {discount} USD?",
      "SELECT COUNT(*) AS orders FROM orders WHERE discount_amount > {discount}", ("discount",)),
    T("e_recent_orders", "easy", "ranking",
      "Show the {n} most recent orders with their order date and total amount.",
      "SELECT order_id, order_date, total_amount FROM orders "
      "ORDER BY order_date DESC, order_id DESC LIMIT {n}", ("n",), order_matters=True),
    T("e_carrier_undelivered", "easy", "null_handling",
      "How many {carrier} shipments do not have a delivery date yet?",
      "SELECT COUNT(*) AS shipments FROM shipments "
      "WHERE carrier = {carrier_sql} AND delivered_at IS NULL", ("carrier",)),
    # --- medium: joins, grouping, time buckets, simple subqueries ---
    T("m_country_year_orders", "medium", "join",
      "How many orders did customers from {country} place in {year}?",
      f"SELECT COUNT(*) AS orders FROM {_O_JOIN_C} WHERE c.country = {{country_sql}} "
      f"AND {_O_YEAR}", ("country", "year")),
    T("m_month_channel_revenue", "medium", "grouping",
      "Break down revenue by sales channel for {month_name} {year}.",
      f"SELECT channel, SUM(total_amount) AS revenue FROM orders WHERE {_REV} AND {_MONTH} "
      "GROUP BY channel", ("month",)),
    T("m_channel_monthly_orders", "medium", "time_series",
      "How many {channel} orders were placed in each month of {year}?",
      "SELECT date_trunc('month', order_date) AS month, COUNT(*) AS orders FROM orders "
      f"WHERE channel = {{channel_sql}} AND {_YEAR} GROUP BY 1 ORDER BY 1",
      ("channel", "year"), order_matters=True),
    T("m_category_units", "medium", "join",
      "How many units of {category} products were sold in {year}, not counting cancelled or "
      "refunded orders?",
      f"SELECT SUM(oi.quantity) AS units FROM {_LINES} WHERE cat.name = {{category_sql}} "
      f"AND {_O_REV} AND {_O_YEAR}", ("category", "year")),
    T("m_department_top_price", "medium", "ranking",
      "List the {n} highest-priced products in the {department} department with their prices.",
      f"SELECT p.name, p.unit_price FROM {_P_DEPT} WHERE dept.name = {{department_sql}} "
      "ORDER BY p.unit_price DESC, p.product_id LIMIT {n}", ("department", "n"),
      order_matters=True),
    T("m_segment_country_aov", "medium", "aggregation",
      "What is the average order value for {segment} customers in {country}, excluding "
      "cancelled and refunded orders?",
      f"SELECT ROUND(AVG(o.total_amount), 2) AS avg_order_value FROM {_O_JOIN_C} "
      f"WHERE c.segment = {{segment_sql}} AND c.country = {{country_sql}} AND {_O_REV}",
      ("segment", "country")),
    T("m_carrier_status_breakdown", "medium", "grouping",
      "Give the number of {carrier} shipments per shipment status.",
      "SELECT status, COUNT(*) AS shipments FROM shipments WHERE carrier = {carrier_sql} "
      "GROUP BY status", ("carrier",)),
    T("m_city_revenue", "medium", "join",
      "How much revenue have customers in {city} generated?",
      f"SELECT SUM(o.total_amount) AS revenue FROM {_O_JOIN_C} WHERE c.city = {{city_sql}} "
      f"AND {_O_REV}", ("city",)),
    T("m_country_top_customers", "medium", "ranking",
      "Which {n} customers from {country} have placed the most orders? Show their names and "
      "order counts.",
      f"SELECT c.first_name, c.last_name, COUNT(*) AS orders FROM {_O_JOIN_C} "
      "WHERE c.country = {country_sql} GROUP BY c.customer_id, c.first_name, c.last_name "
      "ORDER BY orders DESC, c.customer_id LIMIT {n}", ("country", "n"), order_matters=True),
    T("m_department_never_ordered", "medium", "subquery",
      "How many products in the {department} department have never appeared in any order?",
      f"SELECT COUNT(*) AS products FROM {_P_DEPT} WHERE dept.name = {{department_sql}} "
      "AND NOT EXISTS (SELECT 1 FROM order_items AS oi WHERE oi.product_id = p.product_id)",
      ("department",)),
    T("m_year_paid_by_method", "medium", "grouping",
      "What was the total amount of successful payments for each payment method in {year}?",
      "SELECT method, SUM(amount) AS total_paid FROM payments WHERE status = 'succeeded' "
      "AND paid_at >= '{year_start}' AND paid_at < '{year_end}' GROUP BY method", ("year",)),
    T("m_carrier_quarterly", "medium", "time_series",
      "How many shipments did {carrier} send out in each quarter of {year}?",
      "SELECT date_trunc('quarter', shipped_at) AS quarter, COUNT(*) AS shipments "
      "FROM shipments WHERE carrier = {carrier_sql} AND shipped_at >= '{year_start}' "
      "AND shipped_at < '{year_end}' GROUP BY 1 ORDER BY 1", ("carrier", "year"),
      order_matters=True),
    T("m_carrier_refund_rate", "medium", "ratio",
      "What percentage of the orders that {carrier} shipped in {year} ended up refunded?",
      "SELECT ROUND(100.0 * COUNT(*) FILTER (WHERE o.status = 'refunded') / "
      "NULLIF(COUNT(*), 0), 2) AS refunded_pct FROM shipments AS s "
      "JOIN orders AS o ON o.order_id = s.order_id WHERE s.carrier = {carrier_sql} "
      "AND s.shipped_at >= '{year_start}' AND s.shipped_at < '{year_end}'",
      ("carrier", "year")),
    T("m_month_top_days", "medium", "ranking",
      "What were the {n} days with the highest revenue in {month_name} {year}?",
      "SELECT CAST(order_date AS date) AS day, SUM(total_amount) AS revenue FROM orders "
      f"WHERE {_REV} AND {_MONTH} GROUP BY 1 ORDER BY revenue DESC, day LIMIT {{n}}",
      ("month", "n"), order_matters=True),
    # --- hard: CTEs, window functions, set operations, multi-step metrics ---
    T("h_channel_cumulative", "hard", "window",
      "Show the running total of {channel} orders by month during {year}.",
      "SELECT month, orders, SUM(orders) OVER (ORDER BY month) AS cumulative_orders FROM "
      "(SELECT date_trunc('month', order_date) AS month, COUNT(*) AS orders FROM orders "
      f"WHERE channel = {{channel_sql}} AND {_YEAR} GROUP BY 1) AS m ORDER BY month",
      ("channel", "year"), order_matters=True),
    T("h_country_revenue_share", "hard", "business_metric",
      "What share of {year} revenue came from customers in {country}, as a percentage?",
      "SELECT ROUND(100.0 * SUM(o.total_amount) FILTER (WHERE c.country = {country_sql}) / "
      f"SUM(o.total_amount), 2) AS revenue_share_pct FROM {_O_JOIN_C} "
      f"WHERE {_O_REV} AND {_O_YEAR}", ("country", "year")),
    T("h_country_both_years", "hard", "set_operation",
      "How many customers from {country} placed orders both in {year_a} and in {year_b}?",
      f"SELECT COUNT(*) AS customers FROM (SELECT o.customer_id FROM {_O_JOIN_C} "
      "WHERE c.country = {country_sql} AND o.order_date >= '{year_a_start}' "
      "AND o.order_date < '{year_a_end}' INTERSECT "
      f"SELECT o.customer_id FROM {_O_JOIN_C} WHERE c.country = {{country_sql}} "
      "AND o.order_date >= '{year_b_start}' AND o.order_date < '{year_b_end}') AS t",
      ("country", "year_pair")),
    T("h_category_lapsed", "hard", "set_operation",
      "List the id and name of {category} products that were ordered in {year_a} but not "
      "in {year_b}.",
      f"SELECT p.product_id, p.name FROM {_LINES} WHERE cat.name = {{category_sql}} "
      "AND o.order_date >= '{year_a_start}' AND o.order_date < '{year_a_end}' EXCEPT "
      f"SELECT p.product_id, p.name FROM {_LINES} WHERE cat.name = {{category_sql}} "
      "AND o.order_date >= '{year_b_start}' AND o.order_date < '{year_b_end}'",
      ("category", "year_perm")),
    T("h_channel_mom", "hard", "window",
      "For each month of {year}, show the {channel} channel's revenue and the change versus "
      "the previous month.",
      "SELECT month, revenue, revenue - LAG(revenue) OVER (ORDER BY month) AS change FROM "
      "(SELECT date_trunc('month', order_date) AS month, SUM(total_amount) AS revenue "
      f"FROM orders WHERE channel = {{channel_sql}} AND {_REV} AND {_YEAR} GROUP BY 1) AS m "
      "ORDER BY month", ("channel", "year"), order_matters=True),
    T("h_country_big_spenders", "hard", "subquery",
      "How many customers in {country} have more than {spend} USD of lifetime revenue?",
      "WITH totals AS (SELECT o.customer_id, SUM(o.total_amount) AS revenue "
      f"FROM {_O_JOIN_C} WHERE c.country = {{country_sql}} AND {_O_REV} "
      "GROUP BY o.customer_id) SELECT COUNT(*) AS customers FROM totals "
      "WHERE revenue > {spend}", ("country", "spend")),
    T("h_department_category_leader", "hard", "window",
      "Which product sold the most units in each category of the {department} department "
      "during {year}, excluding cancelled and refunded orders?",
      "WITH units AS (SELECT cat.name AS category, p.product_id, p.name AS product, "
      f"SUM(oi.quantity) AS units FROM {_LINES} "
      "JOIN categories AS dept ON dept.category_id = cat.parent_id "
      f"WHERE dept.name = {{department_sql}} AND {_O_REV} AND {_O_YEAR} "
      "GROUP BY cat.name, p.product_id, p.name), ranked AS (SELECT category, product, units, "
      "ROW_NUMBER() OVER (PARTITION BY category ORDER BY units DESC, product_id) AS rn "
      "FROM units) SELECT category, product, units FROM ranked WHERE rn = 1",
      ("department", "year")),
    T("h_country_above_avg", "hard", "subquery",
      "How many {year} orders from customers in {country} had a total above the average order "
      "total of that year?",
      f"WITH avg_total AS (SELECT AVG(total_amount) AS value FROM orders WHERE {_YEAR}) "
      f"SELECT COUNT(*) AS orders FROM {_O_JOIN_C} WHERE c.country = {{country_sql}} "
      f"AND {_O_YEAR} AND o.total_amount > (SELECT value FROM avg_total)",
      ("country", "year")),
    T("h_department_share", "hard", "business_metric",
      "Rank the departments by line sales in {year}, with each department's share of the "
      "total in percent, excluding cancelled and refunded orders.",
      "SELECT dept.name AS department, SUM(oi.quantity * oi.unit_price) AS sales, "
      "ROUND(100.0 * SUM(oi.quantity * oi.unit_price) / "
      "SUM(SUM(oi.quantity * oi.unit_price)) OVER (), 2) AS share_pct "
      f"FROM {_LINES} JOIN categories AS dept ON dept.category_id = cat.parent_id "
      f"WHERE {_O_REV} AND {_O_YEAR} GROUP BY dept.name ORDER BY sales DESC, department",
      ("year",), order_matters=True),
    T("h_segment_repeat_rate", "hard", "business_metric",
      "Among {segment} customers who ordered in {year}, what percentage placed two or more "
      "orders that year?",
      f"WITH counts AS (SELECT o.customer_id, COUNT(*) AS n FROM {_O_JOIN_C} "
      f"WHERE c.segment = {{segment_sql}} AND {_O_YEAR} GROUP BY o.customer_id) "
      "SELECT ROUND(100.0 * COUNT(*) FILTER (WHERE n >= 2) / NULLIF(COUNT(*), 0), 2) "
      "AS repeat_pct FROM counts", ("segment", "year")),
    T("h_country_days_to_first", "hard", "business_metric",
      "For customers in {country}, what is the average number of days from signup to their "
      "first order?",
      "WITH first_orders AS (SELECT customer_id, MIN(order_date) AS first_order FROM orders "
      "GROUP BY customer_id) SELECT ROUND(AVG(CAST(f.first_order AS date) - c.signup_date), 2) "
      "AS avg_days FROM first_orders AS f JOIN customers AS c "
      "ON c.customer_id = f.customer_id WHERE c.country = {country_sql}", ("country",)),
    T("h_country_city_rank", "hard", "window",
      "Rank the cities in {country} by revenue, showing each city's rank.",
      "SELECT c.city, SUM(o.total_amount) AS revenue, "
      "RANK() OVER (ORDER BY SUM(o.total_amount) DESC) AS revenue_rank "
      f"FROM {_O_JOIN_C} WHERE c.country = {{country_sql}} AND {_O_REV} GROUP BY c.city "
      "ORDER BY revenue_rank, c.city", ("country",), order_matters=True),
)  # fmt: skip
del T

# Numeric slot values are generation parameters (thresholds, N), not data.
_N = ("3", "5", "10")
_PRICE_RANGES = ((10, 50), (50, 200), (200, 500), (500, 1500))
_DISCOUNTS = ("10", "25", "50", "100")
_SPEND = ("1000", "2500", "5000")
_MONTHS = (
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
)  # fmt: skip


def sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def check_values(schema_sql: str) -> dict[tuple[str, str], list[str]]:
    """``(table, column) -> allowed values`` from the ``CHECK (col IN (...))`` lists."""
    out: dict[tuple[str, str], list[str]] = {}
    for block in re.split(r"(?=CREATE TABLE )", schema_sql):
        table = re.match(r"CREATE TABLE ([\w.]+)", block)
        if table is None:
            continue
        for column, values in re.findall(r"CHECK \((\w+) IN \(([^)]*)\)\)", block):
            out[(table.group(1), column)] = re.findall(r"'([^']*)'", values)
    return out


def _next_month(d: date) -> date:
    return date(d.year + (d.month == 12), d.month % 12 + 1, 1)


def slot_values(generator: Any, schema_sql: str) -> dict[str, list[Binding]]:
    """Slot pools from Quarry's files: generate.py constants and schema.sql CHECK lists."""
    checks = check_values(schema_sql)

    def text_pool(name: str, values: Iterable[str]) -> list[Binding]:
        return [{name: v, f"{name}_sql": sql_literal(v)} for v in values]

    years = list(range(generator.START.year, generator.AS_OF.year + 1))
    year_pool = [{"year": str(y), "year_start": f"{y}-01-01", "year_end": f"{y + 1}-01-01"}
                 for y in years]  # fmt: skip

    def pair(a: int, b: int) -> Binding:
        return {
            "year_a": str(a), "year_a_start": f"{a}-01-01", "year_a_end": f"{a + 1}-01-01",
            "year_b": str(b), "year_b_start": f"{b}-01-01", "year_b_end": f"{b + 1}-01-01",
        }  # fmt: skip

    months = []
    d = date(generator.START.year, generator.START.month, 1)
    while d <= generator.AS_OF.date():
        nxt = _next_month(d)
        months.append({"month_name": _MONTHS[d.month - 1], "year": str(d.year),
                       "month_start": d.isoformat(), "month_end": nxt.isoformat()})  # fmt: skip
        d = nxt
    leaf_categories = [c for _, (_, leaves) in generator.CATALOG.items() for c in leaves]
    cities = [c for _, (_, cs) in generator.GEOGRAPHY.items() for c in cs]
    return {
        "country": text_pool("country", generator.GEOGRAPHY),
        "city": text_pool("city", cities),
        "department": text_pool("department", generator.CATALOG),
        "category": text_pool("category", leaf_categories),
        "carrier": text_pool("carrier", generator.CARRIERS),
        "segment": text_pool("segment", checks[("customers", "segment")]),
        "channel": text_pool("channel", checks[("orders", "channel")]),
        "order_status": text_pool("order_status", checks[("orders", "status")]),
        "method": text_pool("method", checks[("payments", "method")]),
        "pay_status": text_pool("pay_status", checks[("payments", "status")]),
        "shipment_status": text_pool("shipment_status", checks[("shipments", "status")]),
        "year": year_pool,
        "year_pair": [pair(a, b) for a, b in itertools.combinations(years, 2)],
        "year_perm": [pair(a, b) for a, b in itertools.permutations(years, 2)],
        "month": months,
        "n": [{"n": n} for n in _N],
        "price_range": [{"lo": str(lo), "hi": str(hi)} for lo, hi in _PRICE_RANGES],
        "discount": [{"discount": v} for v in _DISCOUNTS],
        "spend": [{"spend": v} for v in _SPEND],
    }


def _fields(text: str) -> list[str]:
    return [f for _, f, _, _ in string.Formatter().parse(text) if f]


def expand(templates: Iterable[Template], pools: dict[str, list[Binding]]) -> list[Item]:
    """Every template rendered over every combination of its slots' values."""
    items = []
    for t in templates:
        for combo in itertools.product(*(pools[s] for s in t.slots)):
            binding: Binding = {}
            for part in combo:
                binding.update(part)
            items.append(
                Item(
                    template_id=t.id,
                    difficulty=t.difficulty,
                    category=t.category,
                    order_matters=t.order_matters,
                    question=t.question.format(**binding),
                    sql=t.sql.format(**binding),
                    literals=tuple(dict.fromkeys(binding[f] for f in _fields(t.question))),
                )
            )
    return items


@dataclass(frozen=True)
class EvalItem:
    question: str
    sql: str
    # Optional fields of Quarry's eval format, used by the evaluation harness (T05).
    id: str = ""
    difficulty: str | None = None
    category: str | None = None
    order_matters: bool = False


def load_eval_items(paths: Iterable[str | Path]) -> list[EvalItem]:
    """Quarry eval files: JSON lists of objects with ``question`` and ``sql`` (plus the optional
    ``id``, ``difficulty``, ``category`` and ``order_matters``)."""
    out = []
    for path in paths:
        records = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError(f"{path}: expected a list of objects")
        for r in records:
            if not isinstance(r.get("question"), str) or not isinstance(r.get("sql"), str):
                raise ValueError(f"{path}: every item needs string 'question' and 'sql'")
            out.append(
                EvalItem(
                    r["question"],
                    r["sql"],
                    id=str(r.get("id", "")),
                    difficulty=r.get("difficulty"),
                    category=r.get("category"),
                    order_matters=bool(r.get("order_matters", False)),
                )
            )
    return out


def _sql_key(sql: str) -> str:
    return normalize_sql(sql).lower()


class EvalGuard:
    """Question match (exact/fuzzy, via ContaminationIndex) or exact SQL match against eval."""

    def __init__(self, items: list[EvalItem], fuzzy_threshold: float) -> None:
        self.questions = ContaminationIndex((e.question for e in items), fuzzy_threshold)
        self.sqls = {_sql_key(e.sql) for e in items}

    def match(self, question: str, sql: str) -> Match | Literal["sql"] | None:
        return self.questions.match(question) or ("sql" if _sql_key(sql) in self.sqls else None)


def balance(items: list[Item], per_difficulty: int, seed: int) -> list[Item]:
    """``per_difficulty`` items per difficulty, taken round-robin over templates."""
    rng = random.Random(seed)
    out: list[Item] = []
    for difficulty in DIFFICULTIES:
        by_template: dict[str, list[Item]] = {}
        for it in items:
            if it.difficulty == difficulty:
                by_template.setdefault(it.template_id, []).append(it)
        queues = []
        for tid in sorted(by_template):
            pool = by_template[tid][:]
            rng.shuffle(pool)
            queues.append(pool)
        picked: list[Item] = []
        while len(picked) < per_difficulty and any(queues):
            for q in queues:
                if q and len(picked) < per_difficulty:
                    picked.append(q.pop())
        out.extend(picked)
    return out


PARAPHRASE_PROMPT = (
    "Rewrite this question about an online store's sales database in different words. Keep the "
    "exact meaning. Keep these values exactly as written: {literals}. Reply with the rewritten "
    "question only, on one line.\n\nQuestion: {question}"
)


def clean_paraphrase(reply: str) -> str:
    lines = [ln.strip() for ln in reply.strip().splitlines() if ln.strip()]
    return lines[0].strip("\"'` ") if lines else ""


def paraphrase_items(
    items: list[Item], paraphrase: Paraphraser, guard: EvalGuard
) -> tuple[list[Item], Counter[str]]:
    """One paraphrase per item where the reply keeps every literal and is not contaminated."""
    seen = {normalize_question(it.question) for it in items}
    out: list[Item] = []
    rejected: Counter[str] = Counter()
    for it in items:
        literals = ", ".join(f'"{v}"' for v in it.literals) or "(none)"
        text = clean_paraphrase(
            paraphrase(PARAPHRASE_PROMPT.format(literals=literals, question=it.question))
        )
        norm = normalize_question(text)
        if not norm or norm in seen:
            rejected["empty_or_duplicate"] += 1
        elif not all(v.lower() in text.lower() for v in it.literals):
            rejected["missing_literal"] += 1
        elif guard.match(text, it.sql) is not None:
            rejected["contaminated"] += 1
        else:
            seen.add(norm)
            out.append(replace(it, question=text, source="paraphrase"))
    return out, rejected


def ollama_paraphraser(url: str, model: str, seed: int) -> Paraphraser:
    """Call a local Ollama server (``/api/generate``, non-streaming) with a fixed seed."""

    def call(prompt: str) -> str:
        body = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.7, "seed": seed},
        }
        request = urllib.request.Request(
            f"{url.rstrip('/')}/api/generate",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            return str(json.loads(response.read())["response"])

    return call


def _distribution(items: Iterable[Item]) -> dict[str, Any]:
    items = list(items)
    return {
        "difficulty": dict(Counter(it.difficulty for it in items)),
        "category": dict(sorted(Counter(it.category for it in items).items())),
        "source": dict(Counter(it.source for it in items)),
    }


def run_pipeline(
    config: RunConfig,
    execute: Executor,
    schema: str,
    count_tokens: TokenCounter,
    paraphrase: Paraphraser | None = None,
    pools: dict[str, list[Binding]] | None = None,
) -> dict[str, Any]:
    """Run every step and write the outputs to ``config.quarry.output_dir``; return the stats."""
    q = config.quarry
    if pools is None:
        from whetstone.quarry_db import load_generator

        schema_sql = (q.external_dir / "schema.sql").read_text(encoding="utf-8")
        pools = slot_values(load_generator(q.external_dir), schema_sql)
    candidates = expand(TEMPLATES, pools)
    counts: dict[str, int] = {"candidates": len(candidates)}

    guard = EvalGuard(load_eval_items(q.eval_files), q.fuzzy_threshold)
    contaminated: list[dict[str, str]] = []
    clean: list[Item] = []
    for it in candidates:
        match = guard.match(it.question, it.sql)
        if match is None:
            clean.append(it)
        else:
            contaminated.append({"template_id": it.template_id, "question": it.question,
                                 "match": match})  # fmt: skip
    for kind in ("exact", "fuzzy", "sql"):
        counts[f"removed_contaminated_{kind}"] = sum(c["match"] == kind for c in contaminated)

    executed: list[Item] = []
    for it in clean:
        try:
            n_rows = execute(it.sql)
        except Exception as exc:
            raise RuntimeError(f"template {it.template_id} failed on the DB: {it.sql}") from exc
        if n_rows > 0:
            executed.append(it)
    counts["executed_ok"] = len(clean)
    counts["removed_empty_result"] = len(clean) - len(executed)

    available = Counter(it.difficulty for it in executed)
    per_difficulty = min(q.per_difficulty, *(available[d] for d in DIFFICULTIES))
    items = balance(executed, per_difficulty, config.seed)
    counts["balanced"] = len(items)

    rejected: Counter[str] = Counter()
    if paraphrase is not None:
        extra, rejected = paraphrase_items(items, paraphrase, guard)
        items = items + extra
    counts["paraphrases_kept"] = sum(it.source == "paraphrase" for it in items)

    records: list[dict[str, Any]] = []
    kept_items: list[Item] = []
    too_long = 0
    for it in items:
        prompt = build_prompt(schema, it.question)
        completion = build_completion(it.sql)
        n_tokens = count_tokens(prompt + completion)
        if n_tokens > config.model.max_seq_length:
            too_long += 1
            continue
        kept_items.append(it)
        records.append({
            "db_id": DB_ID, "question": it.question, "query": it.sql, "prompt": prompt,
            "completion": completion, "n_tokens": n_tokens, "template_id": it.template_id,
            "difficulty": it.difficulty, "category": it.category,
            "order_matters": it.order_matters, "source": it.source,
        })  # fmt: skip
    counts["removed_too_long"] = too_long
    counts["kept"] = len(records)

    q.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("quarry_domain", records), ("contaminated", contaminated)):
        with (q.output_dir / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats: dict[str, Any] = {
        "templates": len(TEMPLATES),
        "templates_per_difficulty": dict(Counter(t.difficulty for t in TEMPLATES)),
        "eval_files": [str(p) for p in q.eval_files],
        "fuzzy_threshold": q.fuzzy_threshold,
        "per_difficulty_requested": q.per_difficulty,
        "per_difficulty_effective": per_difficulty,
        "available_per_difficulty": {d: available[d] for d in DIFFICULTIES},
        "paraphrase_model": q.paraphrase_model if paraphrase is not None else None,
        "paraphrases_rejected": dict(rejected),
        "counts": counts,
        "distribution": _distribution(kept_items),
        "tokens": length_stats([r["n_tokens"] for r in records]),
    }
    write_result(q.output_dir / "stats.json", stats, collect_metadata(config, config.seed))
    return stats


def postgres_executor(db_url: str) -> tuple[Executor, Callable[[], str], Callable[[], None]]:
    """(execute, schema text, close) over one read-only UTC session on the demo DB."""
    import psycopg

    from whetstone.quarry_db import introspect_schema
    from whetstone.schema import serialize_schema

    conn = psycopg.connect(db_url, autocommit=True)
    # UTC like Quarry's read-only role; read-only so a template can never write.
    for stmt in ("SET TIME ZONE 'UTC'", "SET default_transaction_read_only = on",
                 "SET statement_timeout = '15s'"):  # fmt: skip
        conn.execute(stmt)

    def execute(sql: str) -> int:
        return len(conn.execute(sql.encode()).fetchall())

    return execute, lambda: serialize_schema(introspect_schema(conn)), conn.close


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--db-url", help="PostgreSQL URL (default: the config's quarry.db_url)")
    parser.add_argument(
        "--tokenizer", help="tokenizer id or local dir (default: the config's model.name)"
    )
    args = parser.parse_args(argv)
    config = load_config(args.config, RunConfig)
    q: QuarryDataConfig = config.quarry

    from transformers import AutoTokenizer  # heavy import, only needed by the CLI

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or config.model.name)
    paraphrase = (
        ollama_paraphraser(q.ollama_url, q.paraphrase_model, config.seed)
        if q.paraphrase_model
        else None
    )
    execute, schema, close = postgres_executor(args.db_url or q.db_url)
    try:
        stats = run_pipeline(config, execute, schema(), make_token_counter(tokenizer), paraphrase)
    finally:
        close()
    print(json.dumps({k: stats[k] for k in ("counts", "distribution", "tokens")}, indent=2))
    print(f"wrote {q.output_dir}")


if __name__ == "__main__":
    main()
