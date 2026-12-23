# Execution accuracy

- Model: `ollama` / `whetstone-sql-quarry`
- Datasets: text_to_sql_gold.json, text_to_sql_adapted.json (113 items)
- Max repairs: 0 · generated 2026-12-23T16:47:12+00:00

| Difficulty | Items | Exec. accuracy | Valid SQL | Repair success | Blocked | Latency p50 / p95 (ms) | Tokens / item | Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | 38 | 0.0% | 0.0% | — | 0.0% | 346 / 513 | 393 | 0.0000 |
| medium | 44 | 0.0% | 0.0% | — | 0.0% | 326 / 558 | 403 | 0.0000 |
| hard | 31 | 0.0% | 0.0% | — | 0.0% | 408 / 575 | 414 | 0.0000 |
| **all** | 113 | 0.0% | 0.0% | — | 0.0% | 354 / 549 | 403 | 0.0000 |

Outcomes: needs_clarification: 113.

## Misses (113)

| Item | Difficulty | Category | Status | Reason |
|---|---|---|---|---|
| q001 | easy | aggregation | needs_clarification | The question asks for the number of customers, which is a simple count query. |
| q002 | easy | aggregation | needs_clarification | Could you rephrase the question? |
| q003 | easy | filtering | needs_clarification | Could you rephrase the question? |
| q004 | easy | filtering | needs_clarification | How many products are still available? |
| q005 | easy | aggregation | needs_clarification | The question asks for the total number of orders placed, which is not possible with a single SELECT query. It also asks about orders, which is not relevant to the total count. |
| q006 | easy | filtering | needs_clarification | The question asks for the count of orders that have been cancelled, which is not possible with a SELECT query. The clarifying question is 'How many orders were cancelled?'. |
| q007 | easy | filtering | needs_clarification | The question asks for a count of customers, which is not possible with the given schema. The answer would be a list of all customers. |
| q008 | easy | filtering | needs_clarification | How many customers opted in to marketing emails? |
| q009 | easy | filtering | needs_clarification | The question asks for a list of distinct countries. It is not clear what constitutes a country, so we cannot answer with a SELECT query. |
| q010 | easy | ranking | needs_clarification | What is the most expensive product? |
| q011 | easy | aggregation | needs_clarification | Could you rephrase the question? |
| q012 | easy | ranking | needs_clarification | The question asks for the cheapest products, which is not possible to answer with a single SELECT query. The clarifying question is 'What are the cheapest products?'. |
| q013 | easy | grouping | needs_clarification | What are the most common orders by sales channel? |
| q014 | easy | grouping | needs_clarification | No clarifying question |
| q015 | easy | grouping | needs_clarification | How many customers are there in each country? What is the top 10 countries by number of customers? |
| q016 | easy | business_metric | needs_clarification | The total revenue is the sum of all revenue figures. |
| q017 | easy | filtering | needs_clarification | How many failed payment attempts? |
| q018 | easy | grouping | needs_clarification | No clarifying question |
| q019 | easy | filtering | needs_clarification | What are the shipping carriers we use? |
| q020 | easy | filtering | needs_clarification | How many shipments are currently in transit? |
| q021 | easy | filtering | needs_clarification | The question asks for a count of shipments that were returned, which is not possible with the given data. |
| q022 | easy | null_handling | needs_clarification | The question asks for the number of departments, which is not possible with a simple SELECT query. The answer would be 'SELECT count(*) FROM departments' |
| q023 | easy | null_handling | needs_clarification | Could you rephrase the question? |
| q024 | easy | time_series | needs_clarification | No metric, entity or period can be inferred |
| q025 | easy | time_series | needs_clarification | The question asks for the number of customers who signed up in a specific period, which is not possible with a single SELECT query. The clarifying question is 'How many customers signed up?' |
| q026 | easy | aggregation | needs_clarification | Could you rephrase the question? |
| q027 | easy | aggregation | needs_clarification | The question asks for the largest single order total, which is a measure of the maximum value of a single order. This can be calculated by grouping orders by customer and then finding the maximum valu |
| q028 | easy | filtering | needs_clarification | How many orders have free shipping?  |
| q029 | easy | time_series | needs_clarification | What is the total number of products that were launched in 2025? |
| q030 | easy | aggregation | needs_clarification | No metric, entity or period can be inferred |
| q031 | easy | filtering | needs_clarification | Could you rephrase the question? |
| q032 | easy | aggregation | needs_clarification | Could you rephrase the question? |
| q033 | easy | filtering | needs_clarification | How many customers are there in total? |
| q034 | easy | filtering | needs_clarification | How many orders were placed on the marketplace channel in December 2025? |
| q035 | easy | filtering | needs_clarification | Could you rephrase the question? |
| q036 | easy | filtering | needs_clarification | What is the total amount of money in all orders? |
| q037 | medium | business_metric | needs_clarification | The question asks for a single metric and grouping. The revenue by sales channel is not a metric that can be inferred from the data provided. It is a grouping of sales channels, so it cannot be answer |
| q038 | medium | time_series | needs_clarification | Revenue generated by each month in 2025 |
| q039 | medium | time_series | needs_clarification | The question asks for a count of orders, which is not possible with a simple SELECT query. The answer would be a table with a column for each month and a row for each order. |
| q040 | medium | join | needs_clarification | The question asks for a metric that can be calculated from data. It does not specify any metric or entity, so it cannot be answered with a single SELECT query. |
| q041 | medium | join | needs_clarification | What is the revenue generated by each customer segment? |
| q042 | medium | join | needs_clarification | Could you rephrase the question? |
| q043 | medium | join | needs_clarification | Sort by count descending, then by name. |
| q044 | medium | ranking | needs_clarification | How many customers are there? |
| q045 | medium | ranking | needs_clarification | Could you rephrase the question? |
| q046 | medium | ranking | needs_clarification | Could you rephrase the question? |
| q047 | medium | business_metric | needs_clarification | Could you rephrase the question? |
| q048 | medium | ratio | needs_clarification | Could you rephrase the question? |
| q049 | medium | aggregation | needs_clarification | The question asks for the average delivery time in days per carrier for all shipments, which is not possible with the given data. The question is asking for a single metric, grouping and filtering unl |
| q050 | medium | subquery | needs_clarification | Could you rephrase the question? |
| q051 | medium | ratio | needs_clarification | Could you rephrase the question? |
| q052 | medium | time_series | needs_clarification | The question asks for a count, so it cannot be answered with a single SELECT query. |
| q053 | medium | grouping | needs_clarification | Show the number of orders placed by each customer. |
| q054 | medium | time_series | needs_clarification | How much more revenue did Q4 2025 have than Q4 2024? |
| q055 | medium | subquery | needs_clarification | Could you rephrase the question? |
| q056 | medium | ratio | needs_clarification | Could you rephrase the question? |
| q057 | medium | join | needs_clarification | The question asks for a count of orders, which is not possible with a SELECT query. The clarifying question is 'How many orders did each carrier ship?'. |
| q058 | medium | time_series | needs_clarification | How many new customers signed up each month in 2025? |
| q059 | medium | grouping | needs_clarification | How many customers are there in each country and segment? What is the top 10 countries by customer count, sorted by customer count in descending order? |
| q060 | medium | ranking | needs_clarification | How many customers do you expect to see in a given city? |
| q061 | medium | subquery | needs_clarification | How many orders have more than one payment attempt? |
| q062 | medium | join | needs_clarification | How long does it take to ship an order?  |
| q063 | medium | ratio | needs_clarification | Could you rephrase the question? |
| q064 | medium | join | needs_clarification | Could you rephrase the question? |
| q065 | medium | time_series | needs_clarification | Could you rephrase the question? |
| q066 | medium | join | needs_clarification | Could you rephrase the question? |
| q067 | medium | time_series | needs_clarification | The question asks for a count of distinct customers, which is not possible with a SELECT query. The answer would be a list of distinct customers, each on a new line. |
| q068 | medium | ratio | needs_clarification | Could you rephrase the question? |
| q069 | medium | aggregation | needs_clarification | The question asks for a single answer, so it cannot be answered with a SELECT query. It also asks for a specific metric (average), which is not possible with a SELECT query. |
| q070 | medium | business_metric | needs_clarification | The question asks for the average lifetime revenue per customer, but it does not specify any criteria for customers with at least one revenue order. Therefore, it cannot be answered with a single SELE |
| q071 | medium | join | needs_clarification | The question asks for a breakdown of the segments that have increased orders by customers in December 2025. It does not specify any metric or period, so it cannot be answered with one SELECT query. |
| q072 | medium | join | needs_clarification | How many orders were successful and how much did they cost? |
| q073 | medium | null_handling | needs_clarification | No delivery date |
| q074 | medium | ranking | needs_clarification | How much did the most expensive customer spend? |
| q075 | hard | window | needs_clarification | The revenue growth is calculated as the percentage change from 2025 to 2026. |
| q076 | hard | window | needs_clarification | The cumulative revenue by month for 2025 is the sum of all revenue generated in that month and all previous months. |
| q077 | hard | window | needs_clarification | Could you rephrase the question? |
| q078 | hard | window | needs_clarification | What is the revenue per customer in each country? |
| q079 | hard | ratio | needs_clarification | How many customers ordered more than one order? |
| q080 | hard | subquery | needs_clarification | The question asks for the number of customers who placed their first order in a specific year, which is not possible with a single SELECT query. The clarifying question is 'How many customers?'. |
| q081 | hard | window | needs_clarification | The question asks for the average number of days between consecutive orders, which is not possible with a simple SELECT query. The answer would be calculated by grouping the orders by customer and fin |
| q082 | hard | window | needs_clarification | Could you rephrase the question? |
| q083 | hard | subquery | needs_clarification | Could you rephrase the question? |
| q084 | hard | set_operation | needs_clarification | How many customers ordered in 2024? |
| q085 | hard | set_operation | needs_clarification | How many customers have paid with either card or PayPal? |
| q086 | hard | join | needs_clarification | The question asks for a count of customers and revenue, which is not possible with the given schema. The question also asks for a count of customers and revenue, which is not possible with the given s |
| q087 | hard | ranking | needs_clarification | The question asks for the 3 highest-revenue months, which is not possible with a single SELECT query. The answer would be a list of the 3 highest-revenue months. |
| q088 | hard | business_metric | needs_clarification | Could you rephrase the question? |
| q089 | hard | aggregation | needs_clarification | Could you rephrase the question? |
| q090 | hard | subquery | needs_clarification | How many orders were placed in each month of 2025? |
| q091 | hard | join | needs_clarification | The question asks for a percentage growth of revenue by customer country over a specific period (2024 to 2025). The answer should be calculated as the difference between the current year's revenue and |
| q092 | hard | window | needs_clarification | How much revenue do the top 10% of customers make? |
| q093 | hard | ratio | needs_clarification | Could you rephrase the question? |
| q094 | hard | window | needs_clarification | The question asks for a department with the highest line sales excluding cancelled and refunded orders. This is a straightforward question that can be answered with a SELECT query. |
| q095 | hard | window | needs_clarification | Could you rephrase the question? |
| q096 | hard | null_handling | needs_clarification | List the products launched in 2025 and their units sold for each, with the units sold being zero if not sold. |
| q097 | hard | subquery | needs_clarification | What is the average price of the products in the category? |
| q098 | hard | subquery | needs_clarification | How many orders have failed payments but are still paid? |
| q099 | hard | time_series | needs_clarification | The revenue per quarter, with the change versus the same quarter one year earlier.  |
| q100 | hard | ratio | needs_clarification | How many orders are placed on weekends? |
| s01 | easy | aggregation | needs_clarification | The question asks for the average, minimum and maximum order total for customers from France. It does not provide any metric or entity to infer. Therefore, it cannot be answered with a single SELECT q |
| s02 | easy | ranking | needs_clarification | Could you rephrase the question? |
| s03 | medium | subquery | needs_clarification | Could you rephrase the question? |
| s04 | hard | set_operation | needs_clarification | What countries have both a business customer who signed up in 2024 and a business customer who signed up in 2025? |
| s05 | medium | ranking | needs_clarification | The question asks for the average order total for all orders shipped by each carrier. This clarifies the question to ask about a single metric (average) and not a group of metrics (order totals). |
| s06 | medium | grouping | needs_clarification | Show the city and the number of customers. |
| s07 | hard | set_operation | needs_clarification | How many customers ordered through the mobile channel? |
| b01 | medium | business_metric | needs_clarification | Could you rephrase the question? |
| b02 | medium | ratio | needs_clarification | What share of 2025 deliveries were late?  |
| b03 | hard | business_metric | needs_clarification | The average revenue of VIP customers is the sum of all revenue minus the sum of all cancelled and refunded orders. |
| b04 | medium | ratio | needs_clarification | Could you rephrase the question? |
| b05 | hard | time_series | needs_clarification | How many customers are there that have not placed an order since 2025-07-04? |
| b06 | hard | business_metric | needs_clarification | The question asks for a customer country, which is not present in the data. The answer cannot be answered. |
