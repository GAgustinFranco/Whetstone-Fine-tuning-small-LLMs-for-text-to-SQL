# Execution accuracy

- Model: `ollama` / `qwen05b-base-quarry`
- Datasets: text_to_sql_gold.json, text_to_sql_adapted.json (113 items)
- Max repairs: 3 · generated 2026-12-23T17:04:02+00:00

| Difficulty | Items | Exec. accuracy | Valid SQL | Repair success | Blocked | Latency p50 / p95 (ms) | Tokens / item | Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | 38 | 50.0% | 71.1% | 0.0% (8) | 2.6% | 582 / 2486 | 1990 | 0.0000 |
| medium | 44 | 0.0% | 13.6% | 0.0% (27) | 6.8% | 2163 / 9366 | 3089 | 0.0000 |
| hard | 31 | 0.0% | 9.7% | 0.0% (22) | 9.7% | 2813 / 9028 | 3546 | 0.0000 |
| **all** | 113 | 16.8% | 31.9% | 0.0% (57) | 6.2% | 1696 / 8912 | 2845 | 0.0000 |

Outcomes: answered: 36, blocked: 7, error: 11, failed: 50, needs_clarification: 9.

## Misses (94)

| Item | Difficulty | Category | Status | Reason |
|---|---|---|---|---|
| q002 | easy | aggregation | answered | values differ |
| q004 | easy | filtering | needs_clarification | To find out how many products have been discontinued, you would need to look at the 'discontinued' column in the 'products' table. This column will show the number of products that have been discontin |
| q008 | easy | filtering | blocked | Rejected by the safety validator: Table marketing_opt_in is not allowed. Allowed tables: categories, customers, order_items, orders, payments, products, shipments. |
| q011 | easy | aggregation | failed | Database error (undefined_column): column t2.category_id does not exist. Check column names and table aliases. |
| q012 | easy | ranking | answered | values differ |
| q013 | easy | grouping | failed | Database error (undefined_column): column "sales_channel" does not exist. Check column names and table aliases. |
| q014 | easy | grouping | error | invalid SqlDraft after 2 attempt(s) |
| q016 | easy | business_metric | answered | values differ |
| q017 | easy | filtering | needs_clarification | To find the number of payment attempts that failed, you need to check the 'payment_attempts' table in your PostgreSQL database. This table contains information about each payment attempt, including th |
| q018 | easy | grouping | answered | agent result was truncated |
| q023 | easy | null_handling | answered | row count 27 != gold 6 |
| q024 | easy | time_series | answered | values differ |
| q025 | easy | time_series | failed | Database error (undefined_function): operator does not exist: date ~~ unknown. Check the function name and argument types; add explicit casts. |
| q026 | easy | aggregation | failed | Database error (undefined_column): column t2.category_id does not exist. Check column names and table aliases. |
| q029 | easy | time_series | failed | Database error (undefined_column): column t2.category_id does not exist. Check column names and table aliases. |
| q032 | easy | aggregation | answered | values differ |
| q034 | easy | filtering | answered | values differ |
| q037 | medium | business_metric | failed | Database error (undefined_column): column t2.subtotal_amount does not exist. Check column names and table aliases. |
| q038 | medium | time_series | error | invalid SqlDraft after 2 attempt(s) |
| q039 | medium | time_series | blocked | Rejected by the safety validator: Function strftime() is not on the allow-list; use standard SQL functions. |
| q040 | medium | join | failed | Database error (undefined_column): column oi.customer_id does not exist. Check column names and table aliases. |
| q041 | medium | join | failed | Database error (undefined_column): column t2.customer_id does not exist. Check column names and table aliases. |
| q042 | medium | join | failed | Database error (undefined_column): column oi.category_id does not exist. Check column names and table aliases. |
| q043 | medium | join | failed | Database error (undefined_column): column oi.category_id does not exist. Check column names and table aliases. |
| q044 | medium | ranking | failed | Database error (undefined_column): column oi.customer_id does not exist. Check column names and table aliases. |
| q045 | medium | ranking | failed | Database error (undefined_column): column oi.category_id does not exist. Check column names and table aliases. |
| q046 | medium | ranking | failed | Database error (undefined_column): column oi.category_id does not exist. Check column names and table aliases. |
| q047 | medium | business_metric | answered | column count 1 != gold 2 |
| q048 | medium | ratio | error | invalid SqlDraft after 2 attempt(s) |
| q049 | medium | aggregation | failed | Database error (undefined_column): column t1.category_id does not exist. Check column names and table aliases. |
| q050 | medium | subquery | needs_clarification | To determine how many customers have never placed an order, we need to check the 'orders' table for any orders that have not been placed yet. This can be achieved by selecting the 'customer_id' from t |
| q051 | medium | ratio | failed | Database error (undefined_column): column o.category_id does not exist. Check column names and table aliases. |
| q052 | medium | time_series | failed | Database error (undefined_column): column t3.product_id does not exist. Check column names and table aliases. |
| q053 | medium | grouping | failed | Database error (undefined_column): column o.customer_id does not exist. Check column names and table aliases. |
| q054 | medium | time_series | needs_clarification | To calculate the revenue difference, you need to compare the revenue for Q4 2024 and Q4 2025. You can do this by selecting the revenue column from the relevant table and then subtracting the revenue f |
| q055 | medium | subquery | answered | values differ |
| q056 | medium | ratio | failed | Database error (undefined_column): column t1.category_id does not exist. Check column names and table aliases. |
| q057 | medium | join | error | invalid SqlDraft after 2 attempt(s) |
| q058 | medium | time_series | blocked | Rejected by the safety validator: Function strftime() is not on the allow-list; use standard SQL functions. |
| q059 | medium | grouping | failed | Database error (invalid_query): Invalid query: table name "c" specified more than once. |
| q060 | medium | ranking | answered | column count 1 != gold 3 |
| q061 | medium | subquery | needs_clarification | One short clarifying question when not answerable. |
| q062 | medium | join | failed | Database error (undefined_column): column t1.shipped_at does not exist. Check column names and table aliases. |
| q063 | medium | ratio | failed | Database error (undefined_column): column "payment_method" does not exist. Check column names and table aliases. |
| q064 | medium | join | failed | Database error (undefined_column): column oi.category_id does not exist. Check column names and table aliases. |
| q065 | medium | time_series | blocked | Rejected by the safety validator: Function strftime() is not on the allow-list; use standard SQL functions. |
| q066 | medium | join | failed | Database error (undefined_column): column order_items.status does not exist. Check column names and table aliases. |
| q067 | medium | time_series | answered | column count 1 != gold 2 |
| q068 | medium | ratio | answered | column count 1 != gold 2 |
| q069 | medium | aggregation | failed | Database error (undefined_column): column t1.category_id does not exist. Check column names and table aliases. |
| q070 | medium | business_metric | error | invalid SqlDraft after 2 attempt(s) |
| q071 | medium | join | failed | Database error (undefined_column): column "segment" does not exist. Check column names and table aliases. |
| q072 | medium | join | failed | Database error (undefined_column): column "payment_method" does not exist. Check column names and table aliases. |
| q073 | medium | null_handling | needs_clarification | No delivery date is provided, so we cannot determine if any shipments have not been delivered yet. |
| q074 | medium | ranking | error | invalid SqlDraft after 2 attempt(s) |
| q075 | hard | window | failed | Database error (undefined_column): column t1.category_id does not exist. Check column names and table aliases. |
| q076 | hard | window | blocked | Rejected by the safety validator: Function strftime() is not on the allow-list; use standard SQL functions. |
| q077 | hard | window | failed | Database error (undefined_column): column oi.category_id does not exist. Check column names and table aliases. |
| q078 | hard | window | failed | Database error (undefined_column): column oi.customer_id does not exist. Check column names and table aliases. |
| q079 | hard | ratio | failed | Database error (undefined_column): column t3.category_id does not exist. Check column names and table aliases. |
| q080 | hard | subquery | answered | values differ |
| q081 | hard | window | answered | agent result was truncated |
| q082 | hard | window | failed | Database error (undefined_column): column o.category_id does not exist. Check column names and table aliases. |
| q083 | hard | subquery | failed | Database error (undefined_column): column t2.category_id does not exist. Check column names and table aliases. |
| q084 | hard | set_operation | failed | Database error (undefined_column): column "order_date" does not exist. Check column names and table aliases. |
| q085 | hard | set_operation | failed | Database error (undefined_column): column t1.customer_id does not exist. Check column names and table aliases. |
| q086 | hard | join | failed | Database error (undefined_column): column "signup_year" does not exist. Check column names and table aliases. |
| q087 | hard | ranking | blocked | Rejected by the safety validator: Function strftime() is not on the allow-list; use standard SQL functions. |
| q088 | hard | business_metric | failed | Database error (undefined_column): column t2.category_id does not exist. Check column names and table aliases. |
| q089 | hard | aggregation | failed | Database error (undefined_column): column order_items.status does not exist. Check column names and table aliases. |
| q090 | hard | subquery | blocked | Rejected by the safety validator: Table CURRENT_DATE is not allowed. Allowed tables: categories, customers, order_items, orders, payments, products, shipments. |
| q091 | hard | join | failed | Database error (undefined_column): column t2.category_id does not exist. Check column names and table aliases. |
| q092 | hard | window | failed | Database error (undefined_column): column t3.category_id does not exist. Check column names and table aliases. |
| q093 | hard | ratio | failed | Database error (undefined_column): column t1.category_id does not exist. Check column names and table aliases. |
| q094 | hard | window | failed | Database error (undefined_column): column t2.category_id does not exist. Check column names and table aliases. |
| q095 | hard | window | answered | column count 1 != gold 2 |
| q096 | hard | null_handling | failed | Database error (undefined_column): column o.category_id does not exist. Check column names and table aliases. |
| q097 | hard | subquery | failed | Database error (undefined_column): column t2.category_id does not exist. Check column names and table aliases. |
| q098 | hard | subquery | error | invalid SqlDraft after 2 attempt(s) |
| q099 | hard | time_series | error | invalid SqlDraft after 2 attempt(s) |
| q100 | hard | ratio | error | invalid SqlDraft after 2 attempt(s) |
| s01 | easy | aggregation | failed | Database error (undefined_column): column order_items.category_id does not exist. Check column names and table aliases. |
| s02 | easy | ranking | failed | Database error (undefined_column): column t2.category_id does not exist. Check column names and table aliases. |
| s03 | medium | subquery | needs_clarification | One short clarifying question when not answerable. |
| s04 | hard | set_operation | error | invalid Understanding after 2 attempt(s) |
| s05 | medium | ranking | failed | Database error (undefined_column): column oi.category_id does not exist. Check column names and table aliases. |
| s06 | medium | grouping | answered | same rows, different order |
| s07 | hard | set_operation | needs_clarification | One short clarifying question when not answerable. |
| b01 | medium | business_metric | error | invalid SqlDraft after 2 attempt(s) |
| b02 | medium | ratio | failed | Database error (undefined_column): column t2.status does not exist. Check column names and table aliases. |
| b03 | hard | business_metric | failed | Database error (undefined_column): column "lifetime_revenue" does not exist. Check column names and table aliases. |
| b04 | medium | ratio | failed | Database error (undefined_column): column "payment_method" does not exist. Check column names and table aliases. |
| b05 | hard | time_series | needs_clarification | To determine the number of dormant customers in the last 180 days, we need to identify customers who placed orders but none in the last 180 days. This can be achieved by filtering orders placed on or  |
| b06 | hard | business_metric | failed | Database error (undefined_column): column od.category_id does not exist. Check column names and table aliases. |
