rm(list = ls())

p_load(strong, tidyverse)

load('./load/flowchart.Rdata')
load('./load/label_df.Rdata')

df = flowchart %>%
  select(stay_id, oasis_prob, sapsii_prob) %>%
  right_join(df)

# 基本使用
split_ls <- df_split(df,
                     strata_cols = c("hos_outcome"),
                     train_prop = 0.7)

# 创建训练集和测试集
train_df <- split_ls$train_df
test_df <- split_ls$test_df




train_df = ok_mi(train_df, covars)
test_df = ok_mi(test_df, covars)

ck_na(train_df,covars)
ck_na(test_df,covars)


arrow::write_feather(train_df, './load/train_df.feather')
arrow::write_feather(test_df, './load/test_df.feather')


