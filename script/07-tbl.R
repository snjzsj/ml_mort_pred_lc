rm(list = ls())

p_load(strong, flextable, officer, tidyverse, tools)

# 加载tbl对象
load_rdata_obj('./load/tbl/')

# 加载tbl标题
rdata_name = rdata_name %>%
  str_subset("^tbl_\\d+$") %>%
  str_sort(., numeric = T)

tbl_cap = ls() %>%
  str_subset("^tbl_cap_\\d+$") %>%
  str_sort(., numeric = T)

# 表格清单
tbl_ls = data.frame(
  tbl = rdata_name,
  cap = sapply(tbl_cap, function(x)get(x))
) %>%
  flextable() %>%
  width(j = c(1,2), width = c(1,12)) %>%
  set_header_labels(tbl = 'Table',
                    cap = 'Caption')

tbl_ls

save_as_html(tbl_ls, path = './docx/tbl_ls.html', title = 'Supplementary Table List')



# 整合主表
tbl_1
tbl_cap_1 = 'Table 1. Primary and secondary outcome analyses with different models for MIMIC-IV cohort.'

tbl_2
tbl_cap_2 = 'Table 2. Model performance of multiple machine learning models for in-hospital mortality compare with classic severity scores.'


main_tbl_name = paste0('tbl_', 1:2)
main_tbl_cap = paste0('tbl_cap_', 1:2)

# 一键写入主要表格
write_tbl_to_docx(write_path = './docx/main_tbl.docx',
                  tbl_name = main_tbl_name,
                  cap_name = main_tbl_cap)







