rm(list = ls())

load('./load/label_df.Rdata')
train_df = arrow::read_feather('./load/train_df.feather')
test_df = arrow::read_feather('./load/test_df.feather')

plot_num = 0

# LASSO特征选择
select_covar_lasso_ls <- select_covar_lasso(
  df = train_df,
  covars = covars,
  cat_covar = cat_covar,
  outcome = "hos_outcome",
  n_folds = 10,
  n_breaks = 5,
  cv_ribbon_color = "#66B8FF",
  cv_rp_color = "viridis"
  # , best_lambda_option = "lambda.min"
)

# 保存LASSO结果和数据集划分
select_covar_lasso <- select_covar_lasso_ls$select_covars

p <- select_covar_lasso_ls$rp_plot
p

# 添加图对象
add_plot_obj(plot_num)

p %>% assign(plot_name, ., envir = .GlobalEnv)

paste0("Plot of each variable's coefficient profile against log (lambda)") %>%
  assign(plot_cap_name, ., envir = .GlobalEnv)

save_plot_obj(plot_name, plot_cap_name)




p <- select_covar_lasso_ls$cv_plot_bar
p

# 添加图对象
add_plot_obj(plot_num)

p %>% assign(plot_name, ., envir = .GlobalEnv)

paste0('Feature selection using the LASSO regression analysis in ', cohort_attrib, ' cohort') %>%
  assign(plot_cap_name, ., envir = .GlobalEnv)

save_plot_obj(plot_name, plot_cap_name)



# 保存数据
save(select_covar_lasso_ls, file = "./load/lasso.Rdata")

save(select_covar_lasso, file = "./load/select_covar_lasso.Rdata")






