DROP VIEW IF EXISTS v_max_cycles;
CREATE VIEW v_max_cycles AS
SELECT
    engine_id,
    dataset_split,
    MAX(cycle) AS max_cycle
FROM sensor_readings
GROUP BY engine_id, dataset_split;


DROP VIEW IF EXISTS v_lag_features;
CREATE VIEW v_lag_features AS
SELECT
    engine_id,
    dataset_split,
    cycle,
    LAG(s2,  1) OVER w AS s2_lag1,
    LAG(s3,  1) OVER w AS s3_lag1,
    LAG(s4,  1) OVER w AS s4_lag1,
    LAG(s7,  1) OVER w AS s7_lag1,
    LAG(s8,  1) OVER w AS s8_lag1,
    LAG(s11, 1) OVER w AS s11_lag1,
    LAG(s12, 1) OVER w AS s12_lag1,
    LAG(s13, 1) OVER w AS s13_lag1,
    LAG(s15, 1) OVER w AS s15_lag1,
    LAG(s17, 1) OVER w AS s17_lag1,
    s2, s3, s4, s7, s8, s11, s12, s13, s15, s17
FROM sensor_readings
WINDOW w AS (
    PARTITION BY engine_id, dataset_split
    ORDER BY cycle
);


DROP VIEW IF EXISTS v_rolling_stats;
CREATE VIEW v_rolling_stats AS
SELECT
    sr.engine_id,
    sr.dataset_split,
    sr.cycle,
    AVG(sr.s2)  OVER w5 AS s2_roll5,
    AVG(sr.s3)  OVER w5 AS s3_roll5,
    AVG(sr.s4)  OVER w5 AS s4_roll5,
    AVG(sr.s7)  OVER w5 AS s7_roll5,
    AVG(sr.s8)  OVER w5 AS s8_roll5,
    AVG(sr.s11) OVER w5 AS s11_roll5,
    AVG(sr.s12) OVER w5 AS s12_roll5,
    AVG(sr.s13) OVER w5 AS s13_roll5,
    AVG(sr.s15) OVER w5 AS s15_roll5,
    AVG(sr.s17) OVER w5 AS s17_roll5,
    AVG(sr.s2)  OVER w10 AS s2_roll10,
    AVG(sr.s3)  OVER w10 AS s3_roll10,
    AVG(sr.s4)  OVER w10 AS s4_roll10,
    AVG(sr.s7)  OVER w10 AS s7_roll10,
    AVG(sr.s8)  OVER w10 AS s8_roll10,
    AVG(sr.s11) OVER w10 AS s11_roll10,
    AVG(sr.s12) OVER w10 AS s12_roll10,
    AVG(sr.s13) OVER w10 AS s13_roll10,
    AVG(sr.s15) OVER w10 AS s15_roll10,
    AVG(sr.s17) OVER w10 AS s17_roll10,
    sr.s2  - lf.s2_lag1  AS s2_delta,
    sr.s3  - lf.s3_lag1  AS s3_delta,
    sr.s4  - lf.s4_lag1  AS s4_delta,
    sr.s7  - lf.s7_lag1  AS s7_delta,
    sr.s8  - lf.s8_lag1  AS s8_delta,
    sr.s11 - lf.s11_lag1 AS s11_delta,
    sr.s12 - lf.s12_lag1 AS s12_delta,
    sr.s13 - lf.s13_lag1 AS s13_delta,
    sr.s15 - lf.s15_lag1 AS s15_delta,
    sr.s17 - lf.s17_lag1 AS s17_delta
FROM sensor_readings sr
JOIN v_lag_features lf
    ON  sr.engine_id     = lf.engine_id
    AND sr.dataset_split = lf.dataset_split
    AND sr.cycle         = lf.cycle
WINDOW
    w5  AS (PARTITION BY sr.engine_id, sr.dataset_split ORDER BY sr.cycle
            ROWS BETWEEN 4 PRECEDING AND CURRENT ROW),
    w10 AS (PARTITION BY sr.engine_id, sr.dataset_split ORDER BY sr.cycle
            ROWS BETWEEN 9 PRECEDING AND CURRENT ROW);


DROP VIEW IF EXISTS v_features;
CREATE VIEW v_features AS
WITH rul_base AS (
    SELECT
        sr.engine_id,
        sr.dataset_split,
        sr.cycle,
        sr.op_setting_1,
        sr.op_setting_2,
        sr.op_setting_3,
        sr.s2,  sr.s3,  sr.s4,  sr.s7,  sr.s8,
        sr.s11, sr.s12, sr.s13, sr.s15, sr.s17,
        mc.max_cycle,
        td.true_rul,
        CASE sr.dataset_split
            WHEN 'train' THEN (mc.max_cycle - sr.cycle)
            WHEN 'test'  THEN (td.true_rul + mc.max_cycle - sr.cycle)
        END AS rul,
        CASE sr.dataset_split
            WHEN 'train' THEN MIN(mc.max_cycle - sr.cycle, 125)
            WHEN 'test'  THEN (td.true_rul + mc.max_cycle - sr.cycle)
        END AS rul_capped
    FROM sensor_readings sr
    JOIN v_max_cycles mc
        ON  sr.engine_id     = mc.engine_id
        AND sr.dataset_split = mc.dataset_split
    LEFT JOIN truth_data td
        ON  sr.engine_id     = td.engine_id
        AND sr.dataset_split = 'test'
)
SELECT
    rb.engine_id,
    rb.dataset_split,
    rb.cycle,
    rb.op_setting_1,
    rb.op_setting_2,
    rb.op_setting_3,
    rb.s2,  rb.s3,  rb.s4,  rb.s7,  rb.s8,
    rb.s11, rb.s12, rb.s13, rb.s15, rb.s17,
    rs.s2_roll5,  rs.s3_roll5,  rs.s4_roll5,  rs.s7_roll5,  rs.s8_roll5,
    rs.s11_roll5, rs.s12_roll5, rs.s13_roll5, rs.s15_roll5, rs.s17_roll5,
    rs.s2_roll10,  rs.s3_roll10,  rs.s4_roll10,  rs.s7_roll10,  rs.s8_roll10,
    rs.s11_roll10, rs.s12_roll10, rs.s13_roll10, rs.s15_roll10, rs.s17_roll10,
    rs.s2_delta,  rs.s3_delta,  rs.s4_delta,  rs.s7_delta,  rs.s8_delta,
    rs.s11_delta, rs.s12_delta, rs.s13_delta, rs.s15_delta, rs.s17_delta,
    rb.rul,
    rb.rul_capped,
    CAST(rb.rul_capped <= 30 AS INTEGER) AS fail_30
FROM rul_base rb
JOIN v_rolling_stats rs
    ON  rb.engine_id     = rs.engine_id
    AND rb.dataset_split = rs.dataset_split
    AND rb.cycle         = rs.cycle
WHERE rb.rul IS NOT NULL;
