"""Build the local modeling cohort from credentialed MIMIC-IV files.

This script writes patient-level derived data only to the ignored ``data``
directory. It does not modify the source MIMIC files.
"""

from pathlib import Path

import duckdb


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
DERIVED_DIR = PROJECT_DIR / "data" / "derived"
DB_PATH = DERIVED_DIR / "cohort_build.duckdb"


# Use standard blood chemistry/hematology measurements. Some tests received a
# second itemid in later source systems, so compatible IDs are grouped here.
LAB_ITEMS = {
    "bicarbonate": [50882],
    "calcium": [50893],
    "chloride": [50902, 52535],
    "creatinine": [50912, 52546],
    "glucose": [50931, 52569],
    "hemoglobin": [51222],
    "platelets": [51265, 53189],
    "potassium": [50971, 52610],
    "sodium": [50983, 52623],
    "bun": [51006, 52647],
    "wbc": [51301, 51755, 51756],
}


def sql_string(path: Path) -> str:
    """Return a safely quoted path for embedding in DuckDB SQL."""
    return str(path).replace("'", "''")


def build_lab_case() -> str:
    clauses = []
    for feature, itemids in LAB_ITEMS.items():
        ids = ", ".join(str(itemid) for itemid in itemids)
        clauses.append(f"WHEN itemid IN ({ids}) THEN '{feature}'")
    return "CASE\n" + "\n".join(clauses) + "\nEND"


def build_pivot_columns() -> str:
    columns = []
    for feature in LAB_ITEMS:
        columns.extend(
            [
                f"MAX(first_value) FILTER (WHERE lab_name = '{feature}') AS {feature}_first",
                f"MAX(min_value) FILTER (WHERE lab_name = '{feature}') AS {feature}_min",
                f"MAX(max_value) FILTER (WHERE lab_name = '{feature}') AS {feature}_max",
                f"MAX(measurement_count) FILTER (WHERE lab_name = '{feature}') AS {feature}_count",
            ]
        )
    return ",\n        ".join(columns)


def main() -> None:
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA memory_limit='8GB'")

    admissions = sql_string(RAW_DIR / "admissions.csv.gz")
    patients = sql_string(RAW_DIR / "patients.csv.gz")
    labevents = sql_string(RAW_DIR / "labevents.csv.gz")
    cohort_parquet = sql_string(DERIVED_DIR / "cohort.parquet")
    lab_parquet = sql_string(DERIVED_DIR / "lab_features.parquet")
    modeling_parquet = sql_string(DERIVED_DIR / "modeling_cohort.parquet")

    # The outcome is deliberately narrow: routine home discharge versus
    # discharge to one of three post-acute institutional settings.
    con.execute(
        f"""
        CREATE OR REPLACE TABLE cohort AS
        SELECT
            CAST(a.subject_id AS BIGINT) AS subject_id,
            CAST(a.hadm_id AS BIGINT) AS hadm_id,
            CAST(a.admittime AS TIMESTAMP) AS admittime,
            LEAST(
                90,
                CAST(p.anchor_age AS INTEGER)
                    + YEAR(CAST(a.admittime AS TIMESTAMP))
                    - CAST(p.anchor_year AS INTEGER)
            ) AS age,
            p.gender,
            a.race,
            a.admission_type,
            a.admission_location,
            a.insurance,
            a.marital_status,
            CASE
                WHEN a.discharge_location IN ('HOME', 'HOME HEALTH CARE') THEN 0
                WHEN a.discharge_location IN (
                    'SKILLED NURSING FACILITY',
                    'REHAB',
                    'CHRONIC/LONG TERM ACUTE CARE'
                ) THEN 1
            END AS nonhome_discharge
        FROM read_csv_auto('{admissions}', header=true) AS a
        INNER JOIN read_csv_auto('{patients}', header=true) AS p
            ON a.subject_id = p.subject_id
        WHERE
            CAST(a.dischtime AS TIMESTAMP) >= CAST(a.admittime AS TIMESTAMP) + INTERVAL 24 HOURS
            AND CAST(p.anchor_age AS INTEGER)
                + YEAR(CAST(a.admittime AS TIMESTAMP))
                - CAST(p.anchor_year AS INTEGER) >= 18
            AND a.discharge_location IN (
                'HOME',
                'HOME HEALTH CARE',
                'SKILLED NURSING FACILITY',
                'REHAB',
                'CHRONIC/LONG TERM ACUTE CARE'
            )
        """
    )
    con.execute(f"COPY cohort TO '{cohort_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD)")

    all_itemids = ", ".join(
        str(itemid) for itemids in LAB_ITEMS.values() for itemid in itemids
    )
    lab_case = build_lab_case()

    # Read the large laboratory table once. The join and timestamp predicates
    # retain only measurements available during the defined prediction window.
    con.execute(
        f"""
        CREATE OR REPLACE TABLE selected_labs AS
        SELECT
            CAST(l.hadm_id AS BIGINT) AS hadm_id,
            {lab_case} AS lab_name,
            CAST(l.charttime AS TIMESTAMP) AS charttime,
            CAST(l.valuenum AS DOUBLE) AS valuenum
        FROM read_csv_auto('{labevents}', header=true) AS l
        INNER JOIN cohort AS c
            ON CAST(l.hadm_id AS BIGINT) = c.hadm_id
        WHERE
            l.itemid IN ({all_itemids})
            AND l.valuenum IS NOT NULL
            AND CAST(l.charttime AS TIMESTAMP) >= c.admittime
            AND CAST(l.charttime AS TIMESTAMP) <= c.admittime + INTERVAL 24 HOURS
        """
    )

    con.execute(
        """
        CREATE OR REPLACE TABLE lab_summary AS
        SELECT
            hadm_id,
            lab_name,
            ARG_MIN(valuenum, charttime) AS first_value,
            MIN(valuenum) AS min_value,
            MAX(valuenum) AS max_value,
            COUNT(*) AS measurement_count
        FROM selected_labs
        GROUP BY hadm_id, lab_name
        """
    )

    pivot_columns = build_pivot_columns()
    con.execute(
        f"""
        CREATE OR REPLACE TABLE lab_features AS
        SELECT
            hadm_id,
            {pivot_columns}
        FROM lab_summary
        GROUP BY hadm_id
        """
    )
    con.execute(f"COPY lab_features TO '{lab_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD)")

    con.execute(
        """
        CREATE OR REPLACE TABLE modeling_cohort AS
        SELECT c.*, l.* EXCLUDE (hadm_id)
        FROM cohort AS c
        LEFT JOIN lab_features AS l USING (hadm_id)
        """
    )
    con.execute(
        f"COPY modeling_cohort TO '{modeling_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    print(con.execute("SELECT COUNT(*) FROM cohort").fetchone()[0], "cohort rows")
    print(con.execute("SELECT COUNT(*) FROM selected_labs").fetchone()[0], "selected lab rows")
    print(con.execute("SELECT COUNT(*) FROM modeling_cohort").fetchone()[0], "modeling rows")
    con.close()


if __name__ == "__main__":
    main()
