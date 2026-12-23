# Execution accuracy

- Model: `ollama` / `qwen05b-base-quarry`
- Datasets: text_to_sql_gold.json, text_to_sql_adapted.json (113 items)
- Max repairs: 3 · generated 2026-12-23T16:57:00+00:00

| Difficulty | Items | Exec. accuracy | Valid SQL | Repair success | Blocked | Latency p50 / p95 (ms) | Tokens / item | Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | 38 | 57.9% | 78.9% | 0.0% (5) | 0.0% | 577 / 1966 | 1375 | 0.0000 |
| medium | 44 | 2.3% | 38.6% | 0.0% (20) | 2.3% | 1520 / 4088 | 2117 | 0.0000 |
| hard | 31 | 0.0% | 12.9% | 0.0% (21) | 9.7% | 2188 / 9010 | 2595 | 0.0000 |
| **all** | 113 | 20.4% | 45.1% | 0.0% (46) | 3.5% | 1442 / 8546 | 1998 | 0.0000 |

Outcomes: answered: 51, blocked: 4, error: 7, failed: 42, needs_clarification: 9.

## Misses (90)

| Item | Difficulty | Category | Status | Reason |
|---|---|---|---|---|
| q004 | easy | filtering | needs_clarification | To find out how many products have been discontinued, you need to look at the 'discontinued' column in the 'products' table. This column contains the number of products that have been discontinued. |
| q012 | easy | ranking | answered | values differ |
| q016 | easy | business_metric | answered | values differ |
| q017 | easy | filtering | needs_clarification | To find the number of payment attempts that failed, you need to check the 'payment_attempts' table in your PostgreSQL database. This table contains information about each payment attempt, including th |
| q018 | easy | grouping | answered | agent result was truncated |
| q019 | easy | filtering | error | invalid SqlDraft after 2 attempt(s) |
| q023 | easy | null_handling | answered | row count 27 != gold 6 |
| q024 | easy | time_series | answered | values differ |
| q025 | easy | time_series | failed | Database error (undefined_function): operator does not exist: date ~~ unknown. Check the function name and argument types; add explicit casts. |
| q026 | easy | aggregation | failed | Database error (undefined_column): column t2.discount_amount does not exist. Check column names and table aliases. |
| q027 | easy | aggregation | failed | Database error (undefined_column): column order_items.total_amount does not exist. Check column names and table aliases. |
| q028 | easy | filtering | answered | values differ |
| q030 | easy | aggregation | answered | values differ |
| q032 | easy | aggregation | answered | values differ |
| q034 | easy | filtering | failed | Database error (undefined_function): operator does not exist: timestamp with time zone ~~ unknown. Check the function name and argument types; add explicit casts. |
| q037 | medium | business_metric | failed | Database error (undefined_column): column oi.customer_id does not exist. Check column names and table aliases. |
| q038 | medium | time_series | failed | Database error (undefined_table): missing FROM-clause entry for table "order_items". Use only tables from the given schema. |
| q039 | medium | time_series | failed | Database error (undefined_column): column "month" does not exist. Check column names and table aliases. |
| q040 | medium | join | answered | row count 1 != gold 9 |
| q041 | medium | join | error | invalid SqlDraft after 2 attempt(s) |
| q042 | medium | join | failed | Database error (undefined_column): column oi.category_id does not exist. Check column names and table aliases. |
| q043 | medium | join | failed | Database error (undefined_column): column oi.category_id does not exist. Check column names and table aliases. |
| q044 | medium | ranking | answered | column count 3 != gold 4 |
| q045 | medium | ranking | failed | Database error (undefined_column): column o.quantity does not exist. Check column names and table aliases. |
| q046 | medium | ranking | failed | Database error (undefined_column): column p.quantity does not exist. Check column names and table aliases. |
| q047 | medium | business_metric | answered | column count 1 != gold 2 |
| q048 | medium | ratio | answered | column count 4 != gold 2 |
| q049 | medium | aggregation | failed | Database error (undefined_column): column t2.delivered_at does not exist. Check column names and table aliases. |
| q050 | medium | subquery | needs_clarification | To determine how many customers have never placed an order, we need to check the 'orders' table for any orders that have not been placed yet. This can be achieved by selecting the 'customer_id' from t |
| q051 | medium | ratio | answered | values differ |
| q052 | medium | time_series | failed | Database error (undefined_column): column t1.order_date does not exist. Check column names and table aliases. |
| q053 | medium | grouping | failed | Database error (undefined_column): column s.order_date does not exist. Check column names and table aliases. |
| q054 | medium | time_series | needs_clarification | To calculate the revenue difference, you need to compare the revenue for Q4 2024 and Q4 2025. You can do this by selecting the revenue column from the relevant table and then subtracting the revenue f |
| q055 | medium | subquery | answered | values differ |
| q056 | medium | ratio | failed | Database error (undefined_column): column t2.discount_amount does not exist. Check column names and table aliases. |
| q057 | medium | join | failed | Database error (undefined_column): column "order_date" does not exist. Check column names and table aliases. |
| q058 | medium | time_series | blocked | Rejected by the safety validator: Function strftime() is not on the allow-list; use standard SQL functions. |
| q059 | medium | grouping | answered | same rows, different order |
| q060 | medium | ranking | answered | column count 1 != gold 3 |
| q061 | medium | subquery | needs_clarification | One short clarifying question when not answerable. |
| q062 | medium | join | failed | Database error (undefined_column): column t1.shipped_at does not exist. Check column names and table aliases. |
| q063 | medium | ratio | answered | agent result was truncated |
| q064 | medium | join | failed | Database error (undefined_column): column oi.category_id does not exist. Check column names and table aliases. |
| q065 | medium | time_series | answered | values differ |
| q066 | medium | join | failed | Database error (undefined_column): column order_items.subtotal_amount does not exist. Check column names and table aliases. |
| q067 | medium | time_series | answered | agent result was truncated |
| q068 | medium | ratio | answered | column count 1 != gold 2 |
| q070 | medium | business_metric | failed | Database error (undefined_column): column t1.revenue does not exist. Check column names and table aliases. |
| q071 | medium | join | failed | Database error (undefined_column): column "segment" does not exist. Check column names and table aliases. |
| q072 | medium | join | failed | Database error (undefined_column): column "payment_method" does not exist. Check column names and table aliases. |
| q073 | medium | null_handling | needs_clarification | No delivery date is provided, so we cannot determine if any shipments have not been delivered yet. |
| q074 | medium | ranking | answered | column count 0 != gold 2 |
| q075 | hard | window | failed | Database error (invalid_query): Invalid query: cannot cast type interval to real. |
| q076 | hard | window | blocked | Rejected by the safety validator: Function strftime() is not on the allow-list; use standard SQL functions. |
| q077 | hard | window | failed | Database error (undefined_column): column o.quantity does not exist. Check column names and table aliases. |
| q078 | hard | window | error | invalid SqlDraft after 2 attempt(s) |
| q079 | hard | ratio | failed | Database error (invalid_query): Invalid query: aggregate function calls cannot be nested. |
| q080 | hard | subquery | answered | values differ |
| q081 | hard | window | failed | Database error (undefined_column): column t2.order_date does not exist. Check column names and table aliases. |
| q082 | hard | window | failed | Database error (undefined_column): column c.channel does not exist. Check column names and table aliases. |
| q083 | hard | subquery | failed | Database error (undefined_column): column t2.category_id does not exist. Check column names and table aliases. |
| q084 | hard | set_operation | error | invalid SqlDraft after 2 attempt(s) |
| q085 | hard | set_operation | failed | Database error (undefined_column): column "payment_id" does not exist. Check column names and table aliases. |
| q086 | hard | join | blocked | Rejected by the safety validator: Function curdate() is not on the allow-list; use standard SQL functions. |
| q087 | hard | ranking | answered | values differ |
| q088 | hard | business_metric | failed | Database error (undefined_column): column t1.department does not exist. Check column names and table aliases. |
| q089 | hard | aggregation | failed | Database error (undefined_column): column "order_status" does not exist. Check column names and table aliases. |
| q090 | hard | subquery | error | invalid SqlDraft after 2 attempt(s) |
| q091 | hard | join | failed | Database error (undefined_column): column t2.country does not exist. Check column names and table aliases. |
| q092 | hard | window | failed | Database error (undefined_column): column t1.category_id does not exist. Check column names and table aliases. |
| q093 | hard | ratio | failed | Database error (undefined_table): missing FROM-clause entry for table "c". Use only tables from the given schema. |
| q094 | hard | window | failed | Database error (undefined_column): column "department" does not exist. Check column names and table aliases. |
| q095 | hard | window | answered | column count 1 != gold 2 |
| q096 | hard | null_handling | failed | Database error (undefined_column): column o.quantity does not exist. Check column names and table aliases. |
| q097 | hard | subquery | failed | Database error (undefined_column): column t2.unit_price does not exist. Check column names and table aliases. |
| q098 | hard | subquery | failed | Database error (undefined_column): column "paid_at" does not exist. Check column names and table aliases. |
| q099 | hard | time_series | blocked | Rejected by the safety validator: Function curdate() is not on the allow-list; use standard SQL functions. |
| q100 | hard | ratio | failed | Database error (undefined_column): column "weekday" does not exist. Check column names and table aliases. |
| s01 | easy | aggregation | failed | Database error (undefined_column): column "order_total" does not exist. Check column names and table aliases. |
| s03 | medium | subquery | needs_clarification | One short clarifying question when not answerable. |
| s04 | hard | set_operation | error | invalid Understanding after 2 attempt(s) |
| s05 | medium | ranking | answered | values differ |
| s06 | medium | grouping | answered | same rows, different order |
| s07 | hard | set_operation | needs_clarification | One short clarifying question when not answerable. |
| b01 | medium | business_metric | error | invalid SqlDraft after 2 attempt(s) |
| b02 | medium | ratio | answered | column count 1 != gold 2 |
| b03 | hard | business_metric | failed | Database error (undefined_column): column "lifetime_revenue" does not exist. Check column names and table aliases. |
| b04 | medium | ratio | failed | Database error (undefined_column): column "payment_date" does not exist. Check column names and table aliases. |
| b05 | hard | time_series | needs_clarification | To determine the number of dormant customers in the last 180 days, we need to identify customers who placed orders but none in the last 180 days. This can be achieved by filtering orders placed on or  |
| b06 | hard | business_metric | answered | column count 1 != gold 2 |
