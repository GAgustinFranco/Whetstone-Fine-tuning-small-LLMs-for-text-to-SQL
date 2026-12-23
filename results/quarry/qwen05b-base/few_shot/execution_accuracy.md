# Execution accuracy

- Model: `ollama` / `qwen05b-base-quarry`
- Datasets: text_to_sql_gold.json, text_to_sql_adapted.json (113 items)
- Max repairs: 3 · generated 2026-12-23T17:06:47+00:00

| Difficulty | Items | Exec. accuracy | Valid SQL | Repair success | Blocked | Latency p50 / p95 (ms) | Tokens / item | Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | 38 | 68.4% | 81.6% | 0.0% (5) | 0.0% | 599 / 1378 | 1668 | 0.0000 |
| medium | 44 | 0.0% | 47.7% | 0.0% (18) | 0.0% | 1278 / 3044 | 2387 | 0.0000 |
| hard | 31 | 0.0% | 29.0% | 0.0% (19) | 6.5% | 1785 / 3959 | 2792 | 0.0000 |
| **all** | 113 | 23.0% | 54.0% | 0.0% (42) | 1.8% | 1154 / 3115 | 2257 | 0.0000 |

Outcomes: answered: 61, blocked: 2, error: 1, failed: 40, needs_clarification: 9.

## Misses (87)

| Item | Difficulty | Category | Status | Reason |
|---|---|---|---|---|
| q004 | easy | filtering | needs_clarification | To find out how many products have been discontinued, you would need to look at the 'discontinued' column in the 'products' table. This column will show the number of products that have been discontin |
| q012 | easy | ranking | answered | same rows, different order |
| q016 | easy | business_metric | answered | values differ |
| q017 | easy | filtering | needs_clarification | To find the number of payment attempts that failed, you need to check the 'payment_attempts' table in your PostgreSQL database. This table contains information about each payment attempt, including th |
| q018 | easy | grouping | failed | Database error (undefined_column): column "payment_method" does not exist. Check column names and table aliases. |
| q023 | easy | null_handling | answered | row count 27 != gold 6 |
| q024 | easy | time_series | answered | values differ |
| q026 | easy | aggregation | failed | Database error (undefined_column): column p.discount_amount does not exist. Check column names and table aliases. |
| q027 | easy | aggregation | failed | Database error (undefined_column): column "order_total" does not exist. Check column names and table aliases. |
| q034 | easy | filtering | failed | Database error (data): Data error: date/time field value out of range: "2025-13-01". Guard with casts, NULLIF or filters. |
| q035 | easy | filtering | failed | Database error (undefined_column): column oi.status does not exist. Check column names and table aliases. |
| q037 | medium | business_metric | failed | Database error (undefined_table): missing FROM-clause entry for table "s". Use only tables from the given schema. |
| q038 | medium | time_series | answered | column count 1 != gold 2 |
| q039 | medium | time_series | failed | Database error (undefined_column): column "month" does not exist. Check column names and table aliases. |
| q040 | medium | join | failed | Database error (invalid_query): Invalid query: column "c.customer_id" must appear in the GROUP BY clause or be used in an aggregate function. |
| q041 | medium | join | failed | Database error (undefined_column): column c.name does not exist. Check column names and table aliases. |
| q042 | medium | join | failed | Database error (undefined_column): column i.category_id does not exist. Check column names and table aliases. |
| q043 | medium | join | failed | Database error (undefined_column): column c.product_id does not exist. Check column names and table aliases. |
| q044 | medium | ranking | answered | column count 3 != gold 4 |
| q045 | medium | ranking | answered | values differ |
| q046 | medium | ranking | answered | values differ |
| q047 | medium | business_metric | failed | Database error (undefined_column): column s.channel does not exist. Check column names and table aliases. |
| q048 | medium | ratio | answered | row count 1 != gold 4 |
| q049 | medium | aggregation | failed | Database error (undefined_column): column t2.delivered_at does not exist. Check column names and table aliases. |
| q050 | medium | subquery | needs_clarification | To determine how many customers have never placed an order, we need to check the 'orders' table for any orders that have not been placed yet. This can be achieved by selecting the 'customer_id' from t |
| q051 | medium | ratio | answered | values differ |
| q052 | medium | time_series | failed | Database error (undefined_column): column "day" does not exist. Check column names and table aliases. |
| q053 | medium | grouping | answered | column count 4 != gold 2 |
| q054 | medium | time_series | needs_clarification | To calculate the revenue difference, you need to compare the revenue for Q4 2024 and Q4 2025. You can do this by selecting the revenue column from the relevant table and then subtracting the revenue f |
| q055 | medium | subquery | answered | values differ |
| q056 | medium | ratio | failed | Database error (undefined_column): column t2.discount_amount does not exist. Check column names and table aliases. |
| q057 | medium | join | failed | Database error (undefined_column): column c.carrier does not exist. Check column names and table aliases. |
| q058 | medium | time_series | answered | row count 2 != gold 12 |
| q059 | medium | grouping | answered | values differ |
| q060 | medium | ranking | answered | column count 1 != gold 3 |
| q061 | medium | subquery | needs_clarification | One short clarifying question when not answerable. |
| q062 | medium | join | failed | Database error (undefined_column): column t1.order_date does not exist. Check column names and table aliases. |
| q063 | medium | ratio | answered | values differ |
| q064 | medium | join | failed | Database error (undefined_column): column c.department does not exist. Check column names and table aliases. |
| q065 | medium | time_series | answered | values differ |
| q066 | medium | join | answered | agent result was truncated |
| q067 | medium | time_series | answered | agent result was truncated |
| q068 | medium | ratio | answered | column count 1 != gold 2 |
| q069 | medium | aggregation | failed | Database error (undefined_table): missing FROM-clause entry for table "d". Use only tables from the given schema. |
| q070 | medium | business_metric | failed | Database error (undefined_column): column t2.revenue does not exist. Check column names and table aliases. |
| q071 | medium | join | answered | values differ |
| q072 | medium | join | answered | values differ |
| q073 | medium | null_handling | needs_clarification | No delivery date is provided, so we cannot determine if any shipments have not been delivered yet. |
| q074 | medium | ranking | answered | column count 0 != gold 2 |
| q075 | hard | window | failed | Database error (undefined_column): column t2.order_date does not exist. Check column names and table aliases. |
| q076 | hard | window | failed | Database error (undefined_column): column o.category_id does not exist. Check column names and table aliases. |
| q077 | hard | window | answered | row count 3 != gold 6 |
| q078 | hard | window | answered | row count 3 != gold 27 |
| q079 | hard | ratio | failed | Database error (invalid_query): Invalid query: aggregate function calls cannot be nested. |
| q080 | hard | subquery | failed | Database error (undefined_column): column "order_date" does not exist. Check column names and table aliases. |
| q081 | hard | window | answered | values differ |
| q082 | hard | window | failed | Database error (undefined_column): column c.channel does not exist. Check column names and table aliases. |
| q083 | hard | subquery | failed | Database error (undefined_column): column c.department does not exist. Check column names and table aliases. |
| q084 | hard | set_operation | failed | Database error (undefined_column): column "order_date" does not exist. Check column names and table aliases. |
| q085 | hard | set_operation | failed | Database error (undefined_column): column "method" does not exist. Check column names and table aliases. |
| q086 | hard | join | failed | Database error (undefined_column): column "signup_year" does not exist. Check column names and table aliases. |
| q087 | hard | ranking | failed | Database error (invalid_query): Invalid query: table name "c" specified more than once. |
| q088 | hard | business_metric | failed | Database error (undefined_column): column p.department does not exist. Check column names and table aliases. |
| q089 | hard | aggregation | failed | Database error (undefined_column): column order_items.order_value does not exist. Check column names and table aliases. |
| q090 | hard | subquery | answered | agent result was truncated |
| q091 | hard | join | failed | Database error (undefined_column): column t2.country does not exist. Check column names and table aliases. |
| q092 | hard | window | failed | Database error (undefined_column): column t1.category_id does not exist. Check column names and table aliases. |
| q093 | hard | ratio | failed | Database error (undefined_table): missing FROM-clause entry for table "c". Use only tables from the given schema. |
| q094 | hard | window | blocked | Rejected by the safety validator: Table departments AS d is not allowed. Allowed tables: categories, customers, order_items, orders, payments, products, shipments. |
| q095 | hard | window | answered | column count 1 != gold 2 |
| q096 | hard | null_handling | answered | column count 0 != gold 3 |
| q097 | hard | subquery | answered | values differ |
| q098 | hard | subquery | failed | Database error (undefined_column): column "order_date" does not exist. Check column names and table aliases. |
| q099 | hard | time_series | blocked | Rejected by the safety validator: Function curdate() is not on the allow-list; use standard SQL functions. |
| q100 | hard | ratio | failed | Database error (undefined_column): column c.channel does not exist. Check column names and table aliases. |
| s02 | easy | ranking | answered | values differ |
| s03 | medium | subquery | needs_clarification | One short clarifying question when not answerable. |
| s04 | hard | set_operation | error | invalid Understanding after 2 attempt(s) |
| s05 | medium | ranking | failed | Database error (undefined_table): missing FROM-clause entry for table "c". Use only tables from the given schema. |
| s06 | medium | grouping | failed | Database error (undefined_column): column "num_customers" does not exist. Check column names and table aliases. |
| s07 | hard | set_operation | needs_clarification | One short clarifying question when not answerable. |
| b01 | medium | business_metric | failed | Database error (undefined_column): column o.category_id does not exist. Check column names and table aliases. |
| b02 | medium | ratio | answered | column count 1 != gold 2 |
| b03 | hard | business_metric | answered | values differ |
| b04 | medium | ratio | answered | values differ |
| b05 | hard | time_series | needs_clarification | To determine the number of dormant customers in the last 180 days, we need to identify customers who placed orders but none in the last 180 days. This can be achieved by filtering orders placed on or  |
| b06 | hard | business_metric | answered | values differ |
