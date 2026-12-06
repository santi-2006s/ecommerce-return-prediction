WITH base_orders AS (
    SELECT
        oi.id AS order_item_id,
        oi.order_id,
        oi.user_id,
        oi.product_id,
        oi.sale_price,
        oi.created_at,
        CASE WHEN oi.status = 'Returned' THEN 1 ELSE 0 END AS is_returned,
        o.num_of_item AS order_total_items,
        u.age AS user_age,
        u.gender AS user_gender,
        u.country AS user_country,
        u.traffic_source AS user_traffic_source,
        p.category AS product_category,
        p.brand AS product_brand,
        p.department AS product_department,
        p.retail_price AS product_retail_price
    FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
    INNER JOIN `bigquery-public-data.thelook_ecommerce.orders` o
        ON oi.order_id = o.order_id
    INNER JOIN `bigquery-public-data.thelook_ecommerce.users` u
        ON oi.user_id = u.id
    INNER JOIN `bigquery-public-data.thelook_ecommerce.products` p
        ON oi.product_id = p.id
    WHERE oi.status IN ('Complete', 'Returned')
)
SELECT
    *,
    ROUND((product_retail_price - sale_price) / NULLIF(product_retail_price, 0), 4) AS discount_rate,
    EXTRACT(HOUR FROM created_at) AS order_hour,
    EXTRACT(DAYOFWEEK FROM created_at) AS order_dayofweek,
    COUNT(order_item_id) OVER (
        PARTITION BY user_id
        ORDER BY created_at
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS user_past_orders_count
FROM base_orders
ORDER BY created_at ASC