# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Customer Intent Management
# MAGIC
# MAGIC This notebook shows how customers can declare their intent to make high-risk purchases

# COMMAND ----------

from pyspark.sql.functions import *
from datetime import datetime, timedelta

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Add Sample Customer Intents
# MAGIC
# MAGIC Simulating customers who tell the bank:
# MAGIC - "I'm traveling to UK next week"
# MAGIC - "I'm buying crypto"
# MAGIC - "I'm making a large purchase"

# COMMAND ----------

# Sample intents
sample_intents = [
    # Travel intent
    {
        "customer_id": "C000001",
        "intent_type": "TRAVEL",
        "merchant_category": "Travel",
        "country": "UK",
        "valid_from": datetime.now(),
        "valid_until": datetime.now() + timedelta(days=14),
        "created_at": datetime.now()
    },
    {
        "customer_id": "C000001",
        "intent_type": "TRAVEL",
        "merchant_category": "Hotel",
        "country": "UK",
        "valid_from": datetime.now(),
        "valid_until": datetime.now() + timedelta(days=14),
        "created_at": datetime.now()
    },
    
    # Crypto purchase intent
    {
        "customer_id": "C000050",
        "intent_type": "CRYPTO_PURCHASE",
        "merchant_category": "Crypto Exchange",
        "country": None,
        "valid_from": datetime.now(),
        "valid_until": datetime.now() + timedelta(days=1),
        "created_at": datetime.now()
    },
    
    # Large purchase intent
    {
        "customer_id": "C000100",
        "intent_type": "LARGE_PURCHASE",
        "merchant_category": "Electronics",
        "country": None,
        "valid_from": datetime.now(),
        "valid_until": datetime.now() + timedelta(days=3),
        "created_at": datetime.now()
    },
    {
        "customer_id": "C000150",
        "intent_type": "LARGE_PURCHASE",
        "merchant_category": "Jewelry",
        "country": None,
        "valid_from": datetime.now(),
        "valid_until": datetime.now() + timedelta(days=2),
        "created_at": datetime.now()
    },
    
    # Offshore purchase
    {
        "customer_id": "C000200",
        "intent_type": "INTERNATIONAL_PURCHASE",
        "merchant_category": None,
        "country": "CN",
        "valid_from": datetime.now(),
        "valid_until": datetime.now() + timedelta(days=7),
        "created_at": datetime.now()
    },
]

# Create DataFrame
intents_df = spark.createDataFrame(sample_intents)

# Append to existing intent table
intents_df.write.format("delta").mode("append").saveAsTable("customer_intent")

print(f"✅ Added {len(sample_intents)} customer intents")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. View Active Intents

# COMMAND ----------

# Show all active intents
active_intents = spark.table("customer_intent") \
    .filter(col("valid_until") >= current_timestamp())

print(f"📋 Active Intents: {active_intents.count()}")
display(active_intents)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Intent Summary by Type

# COMMAND ----------

intent_summary = spark.table("customer_intent") \
    .groupBy("intent_type") \
    .agg(
        count("*").alias("total_intents"),
        countDistinct("customer_id").alias("unique_customers")
    )

display(intent_summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Helper Function: Add New Intent

# COMMAND ----------

def add_customer_intent(customer_id, intent_type, category=None, country=None, days_valid=7):
    """
    Add a new customer intent
    
    Parameters:
    - customer_id: Customer ID
    - intent_type: Type of intent (TRAVEL, CRYPTO_PURCHASE, LARGE_PURCHASE, etc.)
    - category: Merchant category (optional)
    - country: Country (optional)
    - days_valid: Number of days the intent is valid
    """
    new_intent = spark.createDataFrame([{
        "customer_id": customer_id,
        "intent_type": intent_type,
        "merchant_category": category,
        "country": country,
        "valid_from": datetime.now(),
        "valid_until": datetime.now() + timedelta(days=days_valid),
        "created_at": datetime.now()
    }])
    
    new_intent.write.format("delta").mode("append").saveAsTable("customer_intent")
    print(f"✅ Intent added for customer {customer_id}")

# Example usage:
# add_customer_intent("C000999", "TRAVEL", country="UK", days_valid=14)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Intent Matching Logic (Preview)

# COMMAND ----------

# Show how intent matching will work
print("🎯 Intent Matching Examples:")
print("\nScenario 1: Customer C000001 makes a transaction in UK at a Hotel")
print("  ✅ Intent exists for TRAVEL + Hotel + UK → MATCH → Risk Reduced")

print("\nScenario 2: Customer C000050 buys crypto")
print("  ✅ Intent exists for CRYPTO_PURCHASE + Crypto Exchange → MATCH → Risk Reduced")

print("\nScenario 3: Customer C999999 (no intent) buys crypto")
print("  ❌ No intent → High Risk → Likely BLOCK")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

print("=" * 60)
print("📊 CUSTOMER INTENT SUMMARY")
print("=" * 60)
print(f"✅ Total Intents: {spark.table('customer_intent').count()}")
print(f"✅ Active Intents: {active_intents.count()}")
print(f"✅ Unique Customers with Intent: {spark.table('customer_intent').select('customer_id').distinct().count()}")
print("=" * 60)
