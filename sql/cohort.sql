-- 生成研究队列筛选所需要的全部标签
with fc as (
    select
        *
    from
        flowchart
)

select
    *
from
    fc
where
    -- 目标患者
    icd_lc = 1

    -- 入ICU时长大于等于24h
    and icu_los >= 24

    -- 年龄大于等于18
    and age >= 18

    -- 剔除没有诊断编码信息的患者
    and icd_avail_tag = 1

    -- 院外死亡数据显著错误(比入ICU时间还早，导致生存时长surv_h出现负值)
    and (surv_h > 0 or surv_h is null)

order by
    stay_id;
