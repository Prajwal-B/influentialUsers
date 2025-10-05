"""PySpark utilities for large graph processing.

Currently provides a degree centrality computation using Spark for
scalability.

Example
-------
>>> from src.spark_utils import spark_degree_from_edgelist
>>> spark = SparkSession.builder.master("local[*]").appName("Test").getOrCreate()
>>> df = spark_degree_from_edgelist("data/sample_edges.txt", spark)
>>> df.show()
"""
import logging
from typing import Optional

try:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
except ImportError:
    SparkSession = None  # type: ignore
    F = None  # type: ignore

logger = logging.getLogger(__name__)


def spark_degree_from_edgelist(path: str, spark_session: Optional["SparkSession"] = None):
    """Compute node degree using PySpark from an edge list file.

    Parameters
    ----------
    path : str
        Path to whitespace-delimited edge list file (src tgt).
    spark_session : SparkSession or None
        If None, a local SparkSession will be created.

    Returns
    -------
    pyspark.sql.DataFrame
        DataFrame with schema [node: string, degree: long].

    Notes
    -----
    Requires pyspark to be installed. For small graphs, prefer the
    NetworkX-based compute_degree in centralities.py.
    """
    if SparkSession is None:
        raise ImportError("pyspark is required for spark_utils")

    spark = spark_session or SparkSession.builder.appName("DegreeCentrality").getOrCreate()

    logger.info("Reading edge list from %s", path)
    edges = spark.read.csv(path, sep="\\s+", inferSchema=True).toDF("src", "dst")

    deg_src = edges.groupBy("src").count().withColumnRenamed("count", "deg_src")
    deg_dst = edges.groupBy("dst").count().withColumnRenamed("count", "deg_dst")

    degrees = deg_src.join(deg_dst, deg_src.src == deg_dst.dst, "outer")

    # Combine degrees for src and dst roles
    result = degrees.selectExpr(
        "coalesce(src, dst) as node",
        "coalesce(deg_src, 0) + coalesce(deg_dst, 0) as degree",
    )

    return result
