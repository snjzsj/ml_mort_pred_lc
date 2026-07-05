rm(list = ls())

p_load(strong, tidyverse)

load('./load/df.Rdata')

# 参数自动配置
col_name_gp = 'Group'
gp_name = c('Alive', 'Death')
cohort_attrib = 'MIMIC-IV'
## 制表table1所需信息
### 添加的header_line名称
header_name = c("Severity of illness",
                "Interventions",
                "Comorbidities",
                "Vital signs (1st 24 h)",
                "Laboratory tests (1st 24 h)"
)
### 添加的header_line位置
header_loc = c(13,20,25,34,41)

# 数据预处理
df = df %>%
  dplyr::mutate(
    ## 根据死亡情况分组
    gp = case_when(
      hos_outcome == 0 ~ gp_name[1],
      T ~ gp_name[2]),
    ## ICU类型分组
    first_careunit = case_when(
      grepl("Cardiac|Coronary", first_careunit, ignore.case = T) ~ 'CCU',
      grepl("MICU", first_careunit, ignore.case = T) ~ 'MICU',
      grepl("Neuro", first_careunit, ignore.case = T) ~ 'NICU',
      grepl("SICU", first_careunit, ignore.case = T) ~ 'SICU'
    )
  ) %>%
  dplyr::select(
    stay_id, intime, outtime, dischtime,
    ### 结局指标
    icu_los, icu_outcome, hos_los, hos_outcome,
    day28_los, day28_outcome,
    day30_los, day30_outcome,
    day60_los, day60_outcome,
    day90_los, day90_outcome,
    day180_los, day180_outcome,
    year1_los, year1_outcome,
    ### 基本信息
    age, gender, race, first_careunit,
    ### 危重评分
    apsiii, sapsii, oasis, sofa, charlson, gcs,
    ### 干预措施
    itvtn_24h_vent_tag,
    itvtn_24h_rrt_tag,
    drug_24h_albumin_tag,
    drug_24h_sedative_tag,
    ### 合并症
    icd_hf, icd_hypertension, icd_diabetes, icd_afib, icd_renal, icd_copd, icd_cad, icd_stroke,
    ### 生命体征
    vs_24h_sbp_first, vs_24h_dbp_first, vs_24h_map_first,
    vs_24h_heart_rate_first, vs_24h_resp_rate_first, vs_24h_temp_first,
    ### 实验室检查
    lab_24h_wbc_first, lab_24h_hemoglobin_first, lab_24h_platelet_first,
    lab_24h_na_first, lab_24h_k_first, lab_24h_cl_first, lab_24h_hco3_first,
    lab_24h_bg_first, lab_24h_bun_first, lab_24h_creatinine_first,
    lab_24h_ph_first, lab_24h_po2_first, lab_24h_pco2_first, lab_24h_lactate_first,
    # 分组
    gp,
    # 概率
    apsiii_prob,
    sapsii_prob,
    oasis_prob,
    ### 建模用极值
    vs_24h_sbp_min, vs_24h_sbp_max,
    vs_24h_dbp_min, vs_24h_dbp_max,
    vs_24h_map_min, vs_24h_map_max,
    vs_24h_heart_rate_min, vs_24h_heart_rate_max,
    vs_24h_resp_rate_min, vs_24h_resp_rate_max,
    vs_24h_temp_min, vs_24h_temp_max,
    lab_24h_wbc_min, lab_24h_wbc_max,
    lab_24h_hemoglobin_min, lab_24h_hemoglobin_max,
    lab_24h_hct_min, lab_24h_hct_max,
    lab_24h_platelet_min, lab_24h_platelet_max,
    lab_24h_na_min, lab_24h_na_max,
    lab_24h_k_min, lab_24h_k_max,
    lab_24h_cl_min, lab_24h_cl_max,
    lab_24h_hco3_min, lab_24h_hco3_max,
    lab_24h_bg_min, lab_24h_bg_max,
    lab_24h_bun_min, lab_24h_bun_max,
    lab_24h_creatinine_min, lab_24h_creatinine_max,
    lab_24h_ph_min, lab_24h_ph_max,
    lab_24h_po2_min, lab_24h_po2_max,
    lab_24h_pco2_min, lab_24h_pco2_max,
    lab_24h_lactate_min, lab_24h_lactate_max,
    fio2_min, fio2_max
  )  %>%
  ## 住ICU时间及住院时间转换为天数
  mutate(mutate(across(ends_with("_los"), ~ .x / 24))) %>%
  ## 增加_mortality结局指标(做表或Lasso回归用)
  mutate(hos_mortality = hos_outcome) %>%
  ## 更改因子
  within(., {
    ### 协变量
    gp                    = factor(gp, levels = gp_name)
    gender                = factor(gender, levels=c('F', 'M'), labels=c("Female", "Male"))
    race                  = factor(race, levels=c('Asian', 'Black', 'White', 'Other'))
    first_careunit        = factor(first_careunit, levels=c('CCU', 'MICU', 'NICU', 'SICU'))
    ### 治疗
    itvtn_24h_vent_tag    = factor(itvtn_24h_vent_tag, levels=c(1, 0), labels=c("YES", "NO"))
    itvtn_24h_rrt_tag     = factor(itvtn_24h_rrt_tag, levels=c(1, 0), labels=c("YES", "NO"))
    drug_24h_albumin_tag      = factor(drug_24h_albumin_tag, levels=c(1, 0), labels=c("YES", "NO"))
    drug_24h_sedative_tag = factor(drug_24h_sedative_tag, levels=c(1, 0), labels=c("YES", "NO"))
    ### 并发症
    icd_hf                = factor(icd_hf, levels=c(1, 0), labels=c("YES", "NO"))
    icd_hypertension      = factor(icd_hypertension, levels=c(1, 0), labels=c("YES", "NO"))
    icd_diabetes          = factor(icd_diabetes, levels=c(1, 0), labels=c("YES", "NO"))
    icd_afib              = factor(icd_afib, levels=c(1, 0), labels=c("YES", "NO"))
    icd_renal             = factor(icd_renal, levels=c(1, 0), labels=c("YES", "NO"))
    icd_copd              = factor(icd_copd, levels=c(1, 0), labels=c("YES", "NO"))
    icd_cad               = factor(icd_cad, levels=c(1, 0), labels=c("YES", "NO"))
    icd_stroke            = factor(icd_stroke, levels=c(1, 0), labels=c("YES", "NO"))
    ## 结局指标
    # icu_mortality       = factor(icu_mortality, levels=c(1, 0), labels=c("Death", "Alive"))
    hos_mortality       = factor(hos_mortality, levels=c(1, 0), labels=c("Death", "Alive"))
    # day28_mortality       = factor(day28_mortality, levels=c(1, 0), labels=c("Death", "Alive"))
  }) %>%
  ## 更改标签
  rename(.,
         Group = gp,
         ### 基本信息
         Age = age,
         Gender = gender,
         Race = race,
         Service_unit = first_careunit,
         ### 评分
         APS_III = apsiii,
         SAPS_II = sapsii,
         OASIS = oasis,
         SOFA_score = sofa,
         Charlson_score = charlson,
         GCS = gcs,
         ### 治疗
         `MV_use` = itvtn_24h_vent_tag,
         `Renal_replacement_therapy` = itvtn_24h_rrt_tag,
         `ALB_use` = drug_24h_albumin_tag,
         `Sedative_use` = drug_24h_sedative_tag,
         ### 并发症
         HF = icd_hf,
         Hypertension = icd_hypertension,
         T2DM = icd_diabetes,
         AFIB = icd_afib,
         Renal = icd_renal,
         COPD = icd_copd,
         CAD = icd_cad,
         Stroke = icd_stroke,
         ### 生命体征
         SBP = vs_24h_sbp_first,
         DBP = vs_24h_dbp_first,
         MAP = vs_24h_map_first,
         Heart_rate = vs_24h_heart_rate_first,
         Respiratory_rate = vs_24h_resp_rate_first,
         Temperature = vs_24h_temp_first,
         ### 实验室检查
         WBC = lab_24h_wbc_first,
         Hemoglobin = lab_24h_hemoglobin_first,
         Platelet = lab_24h_platelet_first,
         Sodium = lab_24h_na_first,
         Potassium = lab_24h_k_first,
         Chloride = lab_24h_cl_first,
         Bicarbonate = lab_24h_hco3_first,
         BG = lab_24h_bg_first,
         BUN = lab_24h_bun_first,
         Creatinine = lab_24h_creatinine_first,
         pH = lab_24h_ph_first,
         PO2 = lab_24h_po2_first,
         PCO2 = lab_24h_pco2_first,
         Lactate = lab_24h_lactate_first,
         ### 以下机器学习建模指标
         SBP_min = vs_24h_sbp_min,
         SBP_max = vs_24h_sbp_max,
         SDP_min = vs_24h_dbp_min,
         SDP_max = vs_24h_dbp_max,
         MAP_min = vs_24h_map_min,
         MAP_max = vs_24h_map_max,
         Heart_rate_min = vs_24h_heart_rate_min,
         Heart_rate_max = vs_24h_heart_rate_max,
         Respiratory_rate_min = vs_24h_resp_rate_min,
         Respiratory_rate_max = vs_24h_resp_rate_max,
         Temperature_min = vs_24h_temp_min,
         Temperature_max = vs_24h_temp_max,
         WBC_min = lab_24h_wbc_min,
         WBC_max = lab_24h_wbc_max,
         Hemoglobin_min = lab_24h_hemoglobin_min,
         Hemoglobin_max = lab_24h_hemoglobin_max,
         HCT_min = lab_24h_hct_min,
         HCT_max = lab_24h_hct_max,
         Platelet_min = lab_24h_platelet_min,
         Platelet_max = lab_24h_platelet_max,
         Sodium_min = lab_24h_na_min,
         Sodium_max = lab_24h_na_max,
         Potassium_min = lab_24h_k_min,
         Potassium_max = lab_24h_k_max,
         Chloride_min = lab_24h_cl_min,
         Chloride_max = lab_24h_cl_max,
         Bicarbonate_min = lab_24h_hco3_min,
         Bicarbonate_max = lab_24h_hco3_max,
         BG_min = lab_24h_bg_min,
         BG_max = lab_24h_bg_max,
         BUN_min = lab_24h_bun_min,
         BUN_max = lab_24h_bun_max,
         Creatinine_min = lab_24h_creatinine_min,
         Creatinine_max = lab_24h_creatinine_max,
         pH_min = lab_24h_ph_min,
         pH_max = lab_24h_ph_max,
         PO2_min = lab_24h_po2_min,
         PO2_max = lab_24h_po2_max,
         PCO2_min = lab_24h_pco2_min,
         PCO2_max = lab_24h_pco2_max,
         Lactate_min = lab_24h_lactate_min,
         Lactate_max = lab_24h_lactate_max,
         FiO2_min = fio2_min,
         FiO2_max = fio2_max
  )

# 协变量
covars = df %>%
  names %>%
  purrr::keep(1:length(.) %in% c(21, 30:31, 33:34,
                                 # 35:43,
                                 67:102, 107:108))

covars



# 连续性变量与分类变量，后续时依函数建模会用到
str(df)
covars[c(3:5)] %>% assign('cat_covar', ., .GlobalEnv)
covars[-c(3:5)] %>% assign('num_covar', ., .GlobalEnv)

# ck_na(df, cat_covar)
# ck_na(df, num_covar)
# cat_covar[sapply(df[, cat_covar], function(x) any(is.na(x)))]##查看分类变量是否存在NA
# num_covar[sapply(df[, num_covar], function(x) any(is.na(x)))]##查看数值变量是否存在NA

# 核对数值变量、因子变量与协变量是否对应
ck_num_aligned(df, covars, num_covar)
ck_factor_aligned(df, covars, cat_covar)

# 变量名(包含协变量和结局变量)
vars = df %>%
  names %>%
  purrr::keep(1:length(.) %in% c(21:62)) # table1展示的协变量
vars



save(df,
     vars, covars,
     cat_covar, num_covar,
     col_name_gp, gp_name,
     header_name, header_loc, cohort_attrib,
     file = "./load/label_df.Rdata")


