"""Local test harness: runs the Databricks notebook sources with local Spark.
Skips %md/%run magic cells and any cell whose first line contains 'DATABRICKS-ONLY'."""
import os, sys, re
os.environ.setdefault("FI_CATALOG", "spark_catalog")
from pyspark.sql import SparkSession
spark = (SparkSession.builder.master("local[4]").config("spark.ui.enabled", "false")
         .config("spark.sql.warehouse.dir", "/home/claude/fi/_warehouse")
         .config("spark.sql.shuffle.partitions", "4").config("spark.sql.catalogImplementation","hive").config("javax.jdo.option.ConnectionURL","jdbc:derby:;databaseName=/home/claude/fi/_metastore;create=true").config("spark.driver.memory", "4g").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
def display(df, n=20):
    try: df.show(n, truncate=False)
    except AttributeError: print(df)
G = {"spark": spark, "display": display, "__name__": "__main__"}
def run(path):
    src = open(path).read()
    cells = src.split("# COMMAND ----------")
    for c in cells:
        body = "\n".join(l for l in c.splitlines() if not l.startswith("# Databricks notebook source"))
        if body.strip().startswith("# MAGIC") or not body.strip():
            continue
        if "DATABRICKS-ONLY" in body.strip().splitlines()[0]:
            print(f"   [skipped Databricks-only cell]"); continue
        exec(compile(body, path, "exec"), G)
nb = "/home/claude/fi/notebooks/"
run(nb + "00_config.py")
for name in sys.argv[1:]:
    print(f"\n===== {name} =====")
    run(nb + name)
