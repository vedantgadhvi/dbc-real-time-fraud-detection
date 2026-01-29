# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Real-Time Fraud Detection Engine
# MAGIC
# MAGIC This is the CORE of the system - processes transactions in real-time

# COMMAND ----------

from pyspark.sql.functions import *
from pyspark.sql.types import *

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Read Transactions as Stream

# COMMAND ----------

# Read from source table as a stream (simulating real-time)
transactions_stream = spark.readStream \
    .format("delta") \
    .option("maxFilesPerTrigger", 100) \
    .option("skipChangeCommits", "true") \
    .table("transactions_source")

print("✅ Transaction stream initialized")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Enrich with Merchant Data

# COMMAND ----------

merchants = spark.table("merchants") \
    .select(
        "merchant_id",
        "merchant_name",
        "category",
        "risk_level",
        "risk_score",
        col("country").alias("merchant_country")
    )

enriched_stream = transactions_stream.join(
    broadcast(merchants),
    "merchant_id",
    "left"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Enrich with Customer Profile

# COMMAND ----------

# Load customer profiles
customers = spark.table("customer_profiles_enriched")

# Join with customer data
enriched_stream = enriched_stream.join(
    broadcast(customers),
    "customer_id"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Check Customer Intent

# COMMAND ----------

intents = spark.table("customer_intent") \
    .filter(col("valid_until") >= current_timestamp()) \
    .select(
        col("customer_id").alias("intent_customer_id"),
        col("intent_type"),
        col("merchant_category").alias("intent_merchant_category"),
        col("country").alias("intent_country"),
        col("valid_from"),
        col("valid_until"),
        col("created_at")
    )

# Join with intents (left join - not all customers have intents)
enriched_stream = enriched_stream.join(
    broadcast(intents),
    (enriched_stream.customer_id == intents.intent_customer_id) &
    ((enriched_stream.category == intents.intent_merchant_category) | intents.intent_merchant_category.isNull()) &
    ((enriched_stream.country == intents.intent_country) | intents.intent_country.isNull()),
    "left"
)


# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Calculate Risk Score
# MAGIC
# MAGIC **THIS IS THE MAGIC - Explainable Risk Calculation**

# COMMAND ----------

def calculate_risk_score():
    """
    Calculate risk score with explainable factors
    """
    return (
        enriched_stream
        
        # Base risk from merchant
        .withColumn("risk_base", col("risk_score"))
        
        # Factor 1: Amount vs Customer Average
        .withColumn("risk_high_amount", 
            when(col("amount") > col("actual_avg_amount") * 3, 25)
            .when(col("amount") > col("actual_avg_amount") * 2, 15)
            .otherwise(0)
        )
        
        # Factor 2: New Country
        .withColumn("risk_new_country",
            when(~array_contains(col("frequent_countries"), col("country")), 20)
            .otherwise(0)
        )
        
        # Factor 3: New Merchant Category
        .withColumn("risk_new_category",
            when(~array_contains(col("frequent_categories"), col("category")), 10)
            .otherwise(0)
        )
        
        # Factor 4: Customer Intent (REDUCES RISK!)
        .withColumn("risk_intent_adjustment",
            when(col("intent_type").isNotNull(), -40)  # Intent = -40 points
            .otherwise(0)
        )
        
        # Factor 5: Fraud History
        .withColumn("risk_fraud_history",
            when(col("fraud_history") == 1, 15)
            .otherwise(0)
        )
        
        # Calculate total risk score
        .withColumn("risk_score_total",
            col("risk_base") +
            col("risk_high_amount") +
            col("risk_new_country") +
            col("risk_new_category") +
            col("risk_intent_adjustment") +
            col("risk_fraud_history")
        )
        
        # Create risk factors explanation
        .withColumn("risk_factors", 
            concat_ws(", ",
                when(col("risk_high_amount") > 0, 
                     concat(lit("High amount (+"), col("risk_high_amount"), lit(")"))).otherwise(lit("")),
                when(col("risk_new_country") > 0, 
                     lit("New country (+20)")).otherwise(lit("")),
                when(col("risk_new_category") > 0, 
                     lit("New category (+10)")).otherwise(lit("")),
                when(col("risk_intent_adjustment") < 0, 
                     lit("Customer intent (-40) ✅")).otherwise(lit("")),
                when(col("risk_fraud_history") > 0, 
                     lit("Fraud history (+15)")).otherwise(lit(""))
            )
        )
    )

scored_stream = calculate_risk_score()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Decision Engine
# MAGIC
# MAGIC **This is where we MINIMIZE false positives**

# COMMAND ----------

def make_decision():
    """
    Decision engine with graduated actions
    """
    return (
        scored_stream
        
        # Decision logic
        .withColumn("decision",
            when(col("risk_score_total") < 30, "ALLOW")
            .when(col("risk_score_total") < 50, "SOFT_ALERT")
            .when(col("risk_score_total") < 70, "STEP_UP")
            .otherwise("BLOCK")
        )
        
        # Decision reason
        .withColumn("decision_reason",
            when(col("decision") == "ALLOW", "Low risk transaction")
            .when(col("decision") == "SOFT_ALERT", "Medium risk - monitoring")
            .when(col("decision") == "STEP_UP", "High risk - verification required")
            .otherwise("Very high risk - blocked")
        )
        
        # Add timestamp
        .withColumn("decision_timestamp", current_timestamp())
        
        # Select final columns
        .select(
            "transaction_id",
            "customer_id",
            "merchant_id",
            "merchant_name",
            "category",
            "amount",
            "country",
            "merchant_country",
            "timestamp",
            "risk_score_total",
            "risk_factors",
            "decision",
            "decision_reason",
            "decision_timestamp",
            "intent_type",
            "is_fraud_actual"  # Ground truth for evaluation
        )
    )

final_stream = make_decision()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Write Results to Delta Table

# COMMAND ----------

import time
run_id = str(int(time.time()))

checkpoint_path = f"/Workspace/Users/vedantgadhvi21@gmail.com/Fraud_Intent_Pipeline/checkpoints/fraud_detection_{run_id}"


# Write stream to results table
query = (
    final_stream.writeStream
    .format("delta")
    .outputMode("append")
    .option("checkpointLocation", checkpoint_path)
    .trigger(availableNow=True)
    .table("fraud_detection_results")
)

print("✅ Fraud detection engine started (AvailableNow mode)!")

print("✅ Fraud detection engine started!")
print("🔄 Processing transactions...")
dbutils.notebook.exit("Streaming started")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Monitor Stream Progress

# COMMAND ----------

# Wait a bit for processing
import time
print("⏳ Processing transactions... (waiting 30 seconds)")
time.sleep(30)

# Check results
results_count = spark.table("fraud_detection_results").count()
print(f"\n✅ Processed {results_count} transactions")

# Show sample results
print("\n📊 Sample Results:")
display(
    spark.table("fraud_detection_results")
    .orderBy(desc("risk_score_total"))
    .limit(20)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Stop Stream (when done)

# COMMAND ----------

# Uncomment to stop the stream
# query.stop()
# print("🛑 Stream stopped")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Decision Distribution

# COMMAND ----------

print("=" * 60)
print("📊 FRAUD DETECTION RESULTS")
print("=" * 60)

decision_dist = spark.table("fraud_detection_results") \
    .groupBy("decision") \
    .agg(
        count("*").alias("count"),
        round(avg("risk_score_total"), 2).alias("avg_risk_score")
    ) \
    .orderBy("decision")

display(decision_dist)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Impact of Customer Intent

# COMMAND ----------

print("\n🎯 IMPACT OF CUSTOMER INTENT:")

intent_impact = spark.table("fraud_detection_results") \
    .groupBy(
        when(col("intent_type").isNotNull(), "With Intent").otherwise("Without Intent").alias("intent_status")
    ) \
    .agg(
        count("*").alias("transactions"),
        round(avg("risk_score_total"), 2).alias("avg_risk_score"),
        sum(when(col("decision") == "BLOCK", 1).otherwise(0)).alias("blocked"),
        sum(when(col("decision") == "ALLOW", 1).otherwise(0)).alias("allowed")
    )

display(intent_impact)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Key Insights
# MAGIC
# MAGIC - Transactions WITH customer intent have significantly lower risk scores
# MAGIC - Fewer blocks for customers who declared their intent
# MAGIC - System respects customer freedom while maintaining security
