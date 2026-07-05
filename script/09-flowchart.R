rm(list = ls())

p_load(tidyverse)

if (T) {
  # 加载数据
  load('./load/flowchart.Rdata')

  # 流程图
  ## 目标人群数量
  fc = flowchart %>%
    filter(icd_lc == 1) %>%
    nrow

  ## 出ICU时间可用
  fc = flowchart %>%
    filter(icd_lc == 1) %>%
    filter(is.na(outtime)) %>%
    nrow %>%
    append(fc)

  ## ICU LOS大于等于24
  fc = flowchart %>%
    filter(icd_lc == 1) %>%
    filter(!is.na(outtime)) %>%
    filter(icu_los <= 24) %>%
    nrow %>%
    append(fc)

  ## 成年患者
  fc = flowchart %>%
    filter(icd_lc == 1) %>%
    filter(!is.na(outtime)) %>%
    filter(icu_los > 24) %>%
    filter(age < 18) %>%
    nrow %>%
    append(fc)

  ## 没有ICD信息的患者
  fc = flowchart %>%
    filter(icd_lc == 1) %>%
    filter(!is.na(outtime)) %>%
    filter(icu_los > 24) %>%
    filter(age >= 18) %>%
    filter(icd_avail_tag != 1) %>%
    nrow %>%
    append(fc)

  ## 院外死亡数据显著错误(比入ICU时间还早，导致生存时长surv_h出现负值)
  fc = flowchart %>%
    filter(icd_lc == 1) %>%
    filter(!is.na(outtime)) %>%
    filter(icu_los > 24) %>%
    filter(age >= 18) %>%
    filter(icd_avail_tag == 1) %>%
    filter(surv_h <= 0) %>%
    nrow %>%
    append(fc)

  ## 最终队列
  fc = nrow(df) %>%
    append(fc)

  fc_df = data.frame(step=(length(fc):1),num=fc)  %>%
    arrange(step)

  ## 保存结果
  write.csv(fc_df, file = './docx/flowchart.csv')
}



