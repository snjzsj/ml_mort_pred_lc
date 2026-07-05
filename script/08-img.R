# 一键清空
rm(list = ls())
options(stringsAsFactors = F)

# options(device = cairo_pdf)

p_load(strong, ggplot2, survival, survminer, tidyverse, gtsummary, flextable, tools, ggpubr)

# 获取图像数据路径
load_rdata_obj('./load/plot')



# 加载plot标题
plot_cap = ls() %>%
  str_subset("^plot_cap_\\d+$") %>%
  str_sort(., numeric = T)

# 表格清单
plot_ls = data.frame(
  tbl = rdata_name,
  cap = sapply(plot_cap, function(x)get(x))
) %>%
  flextable() %>%
  width(j = c(1,2), width = c(1,12)) %>%
  set_header_labels(tbl = 'Plot',
                    cap = 'Caption')

plot_ls

save_as_html(plot_ls, path = './docx/plot_ls.html', title = 'Plot List')










# 主图
main_plot2 = ggarrange(plot_1,
                       plot_2,
                       ncol = 2, nrow = 1)
main_plot2
ggsave(main_plot2, filename = './docx/main_img_2.pdf', height = 8, width = 16)



main_plot3 = ggarrange(plot_3,
                       plot_4,
                       ncol = 2, nrow = 1)
main_plot3
ggsave(main_plot3, filename = './docx/main_img_3.pdf', height = 8, width = 16)


