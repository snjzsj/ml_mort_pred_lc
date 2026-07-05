if (T) {
  # 一键清空
  rm(list = ls())
  options(stringsAsFactors = F, scipen = 999)

  p_load(strong, tidyverse)

  # 设置新的模式
  db = "mimic4_v31"
  new_schema = "study_ml_mort_pred_lc"

  # 使用DBI连接mimic数据库
  con <- DBI::dbConnect(odbc::odbc(),

                        # Linux使用driver参数
                        driver = "PostgreSQL Driver",

                        # macOS和Windows使用dsn参数
                        # dsn = db,

                        # 其余参数一致
                        database = db,
                        uid      = "postgres",
                        pwd      = "0",
                        server   = "localhost",
                        port     = 5432)

  # 查看所有的表
  list_table(con)
  # 查看所有schema
  list_schema(con)
  # delete_schema(new_schema, con, pro = T)

  # 新建数据库schema
  create_schema(new_schema, con, pro = T)

  # 设置查询的数据库schema
  set_schema(new_schema, con)
}

# create_table('population', connection=con)
# create_table('flowchart', connection=con)
# create_table('cohort', connection=con)


# 批量生成表单
c('population',               # 全部人群信息
  'flowchart',                # 流程图数据
  'cohort'                    # 目标cohort
) %>%
  batch_tables(connection = con)

# 生成变量
c(
  'flowchart',                # 流程图数据
  'cohort'                    # 目标cohort
) %>%
  batch_vars(connection = con, re_query = F)

# 数据类型
unlist(sapply(cohort, function(x){class(x)}))
str(cohort)

# 数据因子标签
factor_vars <- cohort %>%
  names %>%
  grep("tag|icd", ., value = TRUE) %>%
  c("gender", "race")
factor_vars

df = cohort %>%
  mutate_at(., factor_vars, factor)

str(df %>% dplyr::select(dplyr::all_of(factor_vars)))

save(flowchart,
     df,
     file = './load/flowchart.Rdata')

save(df,
     file = './load/df.Rdata')

# 关闭数据库连接
DBI::dbDisconnect(con)





