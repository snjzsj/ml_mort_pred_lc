with blood_gas as (
    select
        bp.stay_id,
        bg.charttime,
        bg.so2,
        bg.fio2_c
    from
        bdmcc.bdmcc_population bp
    left join (select subject_id, hadm_id, charttime, so2, fio2_chartevents as fio2_c from mimiciv_derived.bg where hadm_id is not null) bg
        using (hadm_id)
    where
        charttime between (bp.intime - interval '1 day') and (bp.intime + interval '1 day')

        union

    select
        bp.stay_id,
        bg.charttime,
        bg.so2,
        bg.fio2_c
    from
        bdmcc.bdmcc_population bp
    left join (select subject_id, hadm_id, charttime, so2, fio2_chartevents as fio2_c from mimiciv_derived.bg where hadm_id is null) bg
        using (subject_id)
    where
        charttime between (bp.intime - interval '1 day') and (bp.intime + interval '1 day')
)

, vent_set as (
    select
        vs.stay_id,
        vs.fio2,
        vs.charttime
    from
        mimiciv_derived.ventilator_setting vs
    natural left join bdmcc.bdmcc_population bp
    where
        charttime between (bp.intime - interval '1 day') and (bp.intime + interval '1 day')
)



select
    bp.*,
    first_careunit,
    so2_max,
    so2_min,
    coalesce(greatest(fio2_max, fio2_c_max), 21) as fio2_max,
    coalesce(greatest(fio2_min, fio2_c_min), 21) as fio2_min
from
    bdmcc.bdmcc_population bp
natural full join (select stay_id, first_careunit from icustays) i
natural full join (select stay_id, max(so2) as so2_max, min(so2) as so2_min, max(fio2_c) as fio2_c_max, min(fio2_c) as fio2_c_min from blood_gas group by stay_id)
natural full join (select stay_id, max(fio2) as fio2_max, min(fio2) as fio2_min from vent_set group by stay_id);
