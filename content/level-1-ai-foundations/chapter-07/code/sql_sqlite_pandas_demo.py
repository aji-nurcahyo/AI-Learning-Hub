"""Chapter 07 / 08: Relational Databases, SQLite Queries & Pandas Integration.

Demonstrates:
1. Creating an in-memory SQLite database (zero server setup).
2. Relational schema: sensors, telemetry_readings, maintenance_logs.
3. SQL SELECT, WHERE, ORDER BY, GROUP BY, Aggregate Functions (AVG, COUNT, MAX).
4. INNER JOIN vs LEFT JOIN (identifying missing maintenance records).
5. Loading SQL query results directly into Pandas DataFrame (`pd.read_sql_query`).
6. Verifying numerical parity between SQL GROUP BY and Pandas groupby.
"""

import sqlite3
import pandas as pd


def main():
    print("=== CHAPTER 07–08: SQL (SQLite) & PANDAS DATA INTEGRATION ===")
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE sensors (
            sensor_id INTEGER PRIMARY KEY,
            location TEXT NOT NULL,
            sensor_type TEXT NOT NULL
        );

        CREATE TABLE telemetry_readings (
            reading_id INTEGER PRIMARY KEY,
            sensor_id INTEGER NOT NULL,
            temperature_c REAL,
            humidity_pct REAL,
            FOREIGN KEY (sensor_id) REFERENCES sensors(sensor_id)
        );

        CREATE TABLE maintenance_logs (
            log_id INTEGER PRIMARY KEY,
            sensor_id INTEGER NOT NULL,
            status TEXT NOT NULL
        );

        INSERT INTO sensors VALUES
            (1, 'Lab-A', 'Thermal'),
            (2, 'Lab-B', 'Thermal'),
            (3, 'Outdoor-1', 'Weather');

        INSERT INTO telemetry_readings VALUES
            (101, 1, 24.5, 55.0),
            (102, 1, 25.5, 54.0),
            (103, 2, 29.0, 62.0),
            (104, 2, NULL, 60.0),
            (105, 3, 33.0, 70.0);

        INSERT INTO maintenance_logs VALUES
            (1, 1, 'Calibrated'),
            (2, 3, 'Needs-Check');
        """
    )

    # 1. SQL GROUP BY & Aggregate Query
    agg_query = """
        SELECT s.sensor_id, s.location,
               COUNT(t.reading_id) AS total_rows,
               COUNT(t.temperature_c) AS valid_temp_count,
               ROUND(AVG(t.temperature_c), 2) AS avg_temp
        FROM sensors s
        INNER JOIN telemetry_readings t ON s.sensor_id = t.sensor_id
        GROUP BY s.sensor_id, s.location
        ORDER BY avg_temp DESC;
    """
    df_sql_agg = pd.read_sql_query(agg_query, conn)
    print("\n[1] SQL INNER JOIN + GROUP BY Result:")
    print(df_sql_agg.to_string(index=False))

    # 2. LEFT JOIN to detect missing maintenance logs (NULL handling)
    left_join_query = """
        SELECT s.sensor_id, s.location, m.status AS maintenance_status
        FROM sensors s
        LEFT JOIN maintenance_logs m ON s.sensor_id = m.sensor_id
        ORDER BY s.sensor_id;
    """
    df_left = pd.read_sql_query(left_join_query, conn)
    print("\n[2] SQL LEFT JOIN (Detecting Missing Maintenance Records):")
    print(df_left.to_string(index=False))

    # 3. Verify SQL vs Pandas Aggregation Parity
    df_raw = pd.read_sql_query(
        "SELECT sensor_id, temperature_c FROM telemetry_readings WHERE temperature_c IS NOT NULL;",
        conn,
    )
    pd_means = df_raw.groupby("sensor_id")["temperature_c"].mean().round(2).to_dict()
    sql_means = dict(zip(df_sql_agg["sensor_id"], df_sql_agg["avg_temp"]))
    assert pd_means == sql_means, f"Mismatch: Pandas={pd_means} vs SQL={sql_means}"
    print(f"\n[Parity Check PASS] SQL AVG == Pandas groupby.mean(): {sql_means}")

    conn.close()


if __name__ == "__main__":
    main()
