PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS engines (
    engine_id       INTEGER NOT NULL,
    dataset_split   TEXT    NOT NULL CHECK (dataset_split IN ('train', 'test')),
    PRIMARY KEY (engine_id, dataset_split)
);

CREATE TABLE IF NOT EXISTS sensor_readings (
    engine_id       INTEGER NOT NULL,
    dataset_split   TEXT    NOT NULL,
    cycle           INTEGER NOT NULL,
    op_setting_1    REAL,
    op_setting_2    REAL,
    op_setting_3    REAL,
    s1              REAL,
    s2              REAL,
    s3              REAL,
    s4              REAL,
    s5              REAL,
    s6              REAL,
    s7              REAL,
    s8              REAL,
    s9              REAL,
    s10             REAL,
    s11             REAL,
    s12             REAL,
    s13             REAL,
    s14             REAL,
    s15             REAL,
    s16             REAL,
    s17             REAL,
    s18             REAL,
    s19             REAL,
    s20             REAL,
    s21             REAL,
    PRIMARY KEY (engine_id, dataset_split, cycle),
    FOREIGN KEY (engine_id, dataset_split) REFERENCES engines (engine_id, dataset_split)
);

CREATE TABLE IF NOT EXISTS truth_data (
    engine_id       INTEGER NOT NULL,
    dataset_split   TEXT    NOT NULL DEFAULT 'test',
    true_rul        INTEGER NOT NULL,
    PRIMARY KEY (engine_id, dataset_split),
    FOREIGN KEY (engine_id, dataset_split) REFERENCES engines (engine_id, dataset_split)
);

CREATE INDEX IF NOT EXISTS idx_sr_engine_cycle
    ON sensor_readings (engine_id, dataset_split, cycle);
