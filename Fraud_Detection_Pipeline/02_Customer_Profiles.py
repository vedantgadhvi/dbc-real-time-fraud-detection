# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Customer Profile Enrichment
# MAGIC
# MAGIC This notebook enriches customer profiles with behavioral patterns

# COMMAND ----------

from pyspark.sql.functions import *
from pyspark.sql.window import Window

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Calculate Customer Behavior Patterns

# COMMAND ----------

# Get transaction history
transactions = spark.table("transactions_source")
customers = spark.table("customer_profiles")
merchants = spark.table("merchants")

# Join to get merchant categories
trans_with_merchant = transactions.join(
    merchants.select("merchant_id", "category", "country"),
    "merchant_id"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Calculate Frequent Merchants & Categories

# COMMAND ----------

# Most frequent merchant categories per customer
frequent_categories = trans_with_merchant.groupBy("customer_id", "category") \
    .agg(count("*").alias("transaction_count")) \
    .withColumn("rank", row_number().over(
        Window.partitionBy("customer_id").orderBy(desc("transaction_count"))
    )) \
    .filter("rank <= 3") \
    .groupBy("customer_id") \
    .agg(collect_list("category").alias("frequent_categories"))

display(frequent_categories.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Calculate Frequent Countries

# COMMAND ----------

# DBTITLE 1,Untitled
# Most frequent countries per customer
from pyspark.sql.functions import col, count, collect_list, desc
from pyspark.sql.window import Window

frequent_countries = trans_with_merchant.groupBy(
    "customer_id", col("merchants.country").alias("merchant_country")
).agg(
    count("*").alias("transaction_count")
).withColumn(
    "rank",
    row_number().over(
        Window.partitionBy("customer_id").orderBy(desc("transaction_count"))
    )
).filter(
    col("rank") <= 3
).groupBy("customer_id").agg(
    collect_list("merchant_country").alias("frequent_countries")
)

display(frequent_countries.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Calculate Transaction Statistics

# COMMAND ----------

# Calculate actual statistics from transactions
customer_stats = transactions.groupBy("customer_id").agg(
    avg("amount").alias("actual_avg_amount"),
    stddev("amount").alias("amount_stddev"),
    max("amount").alias("actual_max_amount"),
    count("*").alias("actual_transaction_count"),
    max("timestamp").alias("last_transaction_date")
)

display(customer_stats.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Create Enriched Customer Profile

# COMMAND ----------

# Combine all enrichments
enriched_customers = customers \
    .join(frequent_categories, "customer_id", "left") \
    .join(frequent_countries, "customer_id", "left") \
    .join(customer_stats, "customer_id", "left") \
    .withColumn("frequent_categories", coalesce("frequent_categories", array())) \
    .withColumn("frequent_countries", coalesce("frequent_countries", array()))

# Save enriched profile
enriched_customers.write.format("delta").mode("overwrite") \
    .saveAsTable("customer_profiles_enriched")

print("✅ Enriched customer profiles created")
display(enriched_customers.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Summary Stats

# COMMAND ----------

print("=" * 60)
print("📊 CUSTOMER PROFILE ENRICHMENT COMPLETE")
print("=" * 60)

# Show sample enriched profile
print("\n🔍 Sample Enriched Customer Profile:")
display(
    enriched_customers
    .select("customer_id", "customer_name", "home_country", 
            "actual_avg_amount", "frequent_categories", "frequent_countries")
    .limit(5)
)
