import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, GridSearchCV
from joblib import parallel_backend
import asyncio
from typing import Dict, Any, Callable, Optional
import os
import numpy as np# 评分器字典
from sklearn.metrics import make_scorer, accuracy_score, recall_score, precision_score, f1_score

import matplotlib.pyplot as plt
import shap
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_curve
from matplotlib.colors import LinearSegmentedColormap

from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                            AdaBoostClassifier, ExtraTreesClassifier)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

import base64
import pickle
import sys
from io import BytesIO
from pathlib import Path
from sklearn.metrics import (roc_auc_score, confusion_matrix, matthews_corrcoef)
import contextlib
import pyreadr
import logging
"""创建必要的目录"""
import shutil

def get_application_path():
    """获取应用程序路径，适用于 PyInstaller 打包的应用"""
    if getattr(sys, 'frozen', False):
        application_path = os.path.dirname(sys.executable)
    else:
        application_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return application_path

def return_rust_result(result):
    """返回结果给Rust"""
    print(f'PYTHON_RESULT::{result}::PYTHON_RESULT')

def plt_to_base64(plt_figure=None, dpi=100, format='png'):
    """将matplotlib图表转换为Base64编码的字符串"""
    buffer = BytesIO()
    plt_figure.savefig(buffer, format=format, dpi=dpi, bbox_inches='tight')
    buffer.seek(0)
    image_data = base64.b64encode(buffer.getvalue()).decode('utf-8')
    buffer.close()
    return f"data:image/{format};base64,{image_data}"

def calculate_metrics(y_true, y_pred_proba, threshold=0.5):
    """计算comprehensive模型性能指标"""
    y_pred = (y_pred_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # 基础指标计算
    recall = tp / (tp + fn) if (tp + fn) != 0 else 0
    tnr = tn / (tn + fp) if (tn + fp) != 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) != 0 else 0
    npv = tn / (tn + fn) if (tn + fn) != 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) != 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) != 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    
    # 平衡准确率
    bacc = (recall + tnr) / 2
    
    # F beta score (beta=1 为标准F1)
    beta = 1
    fbeta = ((1 + beta**2) * ppv * recall) / ((beta**2 * ppv) + recall) if (ppv + recall) != 0 else 0
    
    # 诊断比值比(Diagnostic Odds Ratio)
    dor = (tp * tn) / (fp * fn) if (fp * fn) != 0 else 0
    
    # Matthews相关系数
    mcc = matthews_corrcoef(y_true, y_pred)
    
    # 交叉熵
    epsilon = 1e-15
    ce = -np.mean(y_true * np.log(y_pred_proba + epsilon) + 
                  (1 - y_true) * np.log(1 - y_pred_proba + epsilon))
    
    return {
        'AUC': roc_auc_score(y_true, y_pred_proba),
        'Accuracy': accuracy,
        'Recall': recall,
        'TNR': tnr,
        'PPV': ppv,
        'F-beta score': fbeta,
        'NPV': npv,
        'FNR': fnr,
        'FPR': fpr,
        'BACC': bacc,
        'CE': ce,
        'DOR': dor,
        'MCC': mcc
    }

def save_model(name, pipeline, best_params=None, cv_results=None):
    """保存训练好的模型和相关信息"""
    model_data = {
        'pipeline': pipeline,
        'best_params': best_params,
        'cv_results': cv_results
    }
    
    with open(f'saved_models/{name}_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"模型 '{name}' 已保存到 saved_models/{name}_model.pkl")
    return f'saved_models/{name}_model.pkl'

def load_model(name, dir=''):
    """加载保存的模型"""
    try:
        file_name = os.path.join(dir, f'saved_models/{name}_model.pkl')
        with open(file_name, 'rb') as f:
            model_data = pickle.load(f)
        print(f"模型 '{name}' 已从 {file_name} 加载")
        return file_name, model_data
    except FileNotFoundError:
        print(f"找不到模型文件 {file_name}")
        return file_name, None
    except Exception as e:
        print(f"加载模型 '{name}' 时出错: {str(e)}")
        return file_name, None

def predict_with_model(name, X, dir=''):
    """使用保存的模型进行预测"""
    file_name, model_data = load_model(name, dir)
    if model_data is None:
        return None
    
    pipeline = model_data['pipeline']
    try:
        y_pred_proba = pipeline.predict_proba(X)[:, 1]
        return file_name, y_pred_proba
    except Exception as e:
        print(f"使用模型 '{name}' 预测时出错: {str(e)}")
        return file_name, None

def evaluate_loaded_model(name, X, y_true, dir=''):
    """评估加载的模型性能"""
    file_name, y_pred_proba = predict_with_model(name, X, dir)
    if y_pred_proba is None:
        return file_name, None, None
    
    metrics = calculate_metrics(y_true, y_pred_proba)
    
    print(f"\n模型 '{name}' 评估结果:")
    print(f"AUC: {metrics['AUC']:.4f}")
    print(f"精确率: {metrics['PPV']:.4f}")
    print(f"召回率: {metrics['Recall']:.4f}")
    print(f"F1分数: {metrics['F-beta score']:.4f}")
    
    return file_name, y_pred_proba, metrics

def create_directories(dirs):
    
    for di in dirs:
        if not os.path.exists(di):
            os.makedirs(di)

@contextlib.contextmanager
def protect_working_directory():
    """保护工作目录的上下文管理器"""
    old_cwd = os.getcwd()
    try:
        yield
    finally:
        os.chdir(old_cwd)

def train_models(parameters: Dict[str, Any], task_dir: str, logger, 
                      progress_callback: Optional[Callable] = None) -> Dict[str, Any]:
    """训练机器学习模型的主函数"""
    
    data = parameters.get('data')
    target = parameters.get('target')
    selected_features = parameters.get('selected_features')
    params = parameters.get('params', {})
    K=parameters.get('K', 5)

    create_directories(TRAIN_DIRS)

    return_results = {'base_dir': task_dir}
    
    # 更新参数网格
    mods = list(params.keys())
    for item in params:
        if item in PARAM_GRIDS:
            if params[item]:
                PARAM_GRIDS[item] = params[item]
    
    if progress_callback:
        progress_callback(5, "开始加载数据")
    
    # 加载数据
    train_data = pd.read_feather(data)
    
    # 识别分类变量和数值变量
    categorical_features = []
    numeric_features = []
    
    for feature in selected_features:
        if train_data[feature].dtype == 'object' or train_data[feature].dtype == 'category':
            categorical_features.append(feature)
        else:
            numeric_features.append(feature)
    
    np.save('tmp/selected_features.npy', selected_features)
    
    # 准备特征和目标变量
    X_train = train_data[selected_features]
    y_train = train_data[target]
    y_train.to_pickle('tmp/y_train.pkl')
    
    if progress_callback:
        progress_callback(10, "数据预处理完成")
    
    # 创建预处理器
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
        ])
    
    # 创建交叉验证对象
    kf = KFold(n_splits=K, shuffle=True, random_state=RANDOM_STATE)
    
    # 训练模型
    results = {}
    total_models = len(mods)
    
    for i, name in enumerate(mods):
        model = MODELS[name]
        
        if progress_callback:
            progress = 10 + (i / total_models) * 80
            progress_callback(int(progress), f"正在训练 {name}")
        
        logger.info(f"开始训练模型: {name}")
        
        # 训练模型
        model_name, best_pipeline, best_params, cv_results =  _train_single_model(
            name, model, X_train, y_train, preprocessor, kf, task_dir
        )
        
        return_results[name] = model_name
        
        if best_params is not None:
            results[name] = {
                'best_params': best_params,
                'cv_results': cv_results
            }
        
        logger.info(f"模型 {name} 训练完成")
    
    if progress_callback:
        progress_callback(90, f"保存结果")
    
    # 收集所有模型的最佳参数
    best_params_data = []
    for name, result in results.items():
        if 'best_params' in result:
            for param_name, param_value in result['best_params'].items():
                best_params_data.append({
                    'Model': name,
                    'Parameter': param_name,
                    'Value': str(param_value)
                })

    # 保存最佳参数
    if best_params_data:
        best_params_df = pd.DataFrame(best_params_data)
        best_params_df.to_feather('save/best_params.feather')
        return_results['best_params_df'] = 'save/best_params.feather'
    
    if progress_callback:
        progress_callback(100, "训练完成")
    
    return return_results

def _train_single_model(name: str, model, X_train, y_train, preprocessor, kf, task_dir):
    """训练单个模型"""
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])
    
    if name in PARAM_GRIDS:
        with parallel_backend('threading', n_jobs=N_THREADS):
            grid_search = GridSearchCV(
                pipeline,
                PARAM_GRIDS[name],
                cv=kf,
                scoring=SCORERS,
                refit='AUC',
                n_jobs=N_THREADS,
                verbose=1
            )
            grid_search.fit(X_train, y_train)
        
            # 保存模型
            model_name = save_model(name, grid_search.best_estimator_, 
                                grid_search.best_params_, grid_search.cv_results_)
            return model_name, grid_search.best_estimator_, grid_search.best_params_, grid_search.cv_results_
    else:
        # 直接训练
        loop = asyncio.get_event_loop()
        fitted_pipeline =  loop.run_in_executor(None, pipeline.fit, X_train, y_train)
        
        # 保存模型
        model_name = save_model(name, fitted_pipeline)
        return model_name, fitted_pipeline, None, None

def check_target(parameters: Dict[str, Any]) -> Dict[str, Any]:
    """检查目标变量是否符合要求"""
    data = parameters.get('data')
    target = parameters.get('target')
    draw = parameters.get('isDraw', False)
    
    return_results = {}
    
    # 加载 feather 文件
    result = pd.read_feather(data)
    
    if draw:
        depend_dir = parameters.get('dependDir')
        if not os.path.exists(os.path.join(depend_dir, 'tmp/selected_features.npy')):
            return_results = {'status': 500, 'message': 'train data is not ready'}
            return return_results
        
        # 检查 selected_features 是否是 test.columns 的子集
        selected_features = np.load(os.path.join(depend_dir, 'tmp/selected_features.npy'), allow_pickle=True).tolist()
        if not set(selected_features).issubset(result.columns):
            missing_columns = set(selected_features) - set(result.columns)
            return_results = {'status': 500, 'message': f'{missing_columns} is not in {data} columns'}
            return return_results
    
    # 检查是否有 target 列
    if target not in result.columns:
        return_results = {'status': 500, 'message': f'{target} is not in {data} columns'}
    else:
        # 获取 target 列的唯一值
        unique_values = result[target].unique()
        
        # 检查是否只包含 0 和 1
        is_binary = set(unique_values) <= {0, 1}
        
        if is_binary:
            return_results = {'status': 0, 'message': 'ok'}
        else:
            return_results = {'status': 500, 'message': f'{target} is not all 0 or 1'}
    
    return return_results

def draw_preview(parameters: Dict[str, Any]) -> Dict[str, Any]:
    """绘制预览图"""
    params = parameters.get('params', {})
    feature_num = int(params.get('feature_num', 25))
    cmap_choice = params.get('cmap_choice', 'coolwarm')
    bar_color = params.get('bar_color', '#3B5998')
    alpha_value = float(params.get('alpha_value', 0.6))
    legend_direction = params.get('legend_direction', 'vertical')
    dpi = int(params.get('dpi', 300))
    
    return_results = {}
    exe_dir = get_application_path()
    
    # 加载样本数据
    shap_values = np.load(os.path.join(exe_dir, 'sample/sample_shap_values.npy'))
    sample_features = np.load(os.path.join(exe_dir, 'sample/sample_features.npy'))
    
    # 绘制SHAP摘要图
    _custom_shap_summary_plot(
        shap_values,
        sample_features,
        max_display=feature_num,
        plot_size=(14, 10),
        cmap=cmap_choice,
        alpha=alpha_value,
        legend_direction=legend_direction,
        title='SHAP Summary Plot - sample',
        show=False
    )
    
    png_base64 = plt_to_base64(plt, dpi=dpi)
    return_results['sample_shap_summary_plot'] = {'base64': png_base64}
    plt.close()
    
    # 绘制特征重要性条形图
    plt.figure(figsize=(14, 10))
    shap.summary_plot(
        shap_values,
        sample_features,
        max_display=feature_num,
        plot_type="bar",
        show=False,
        color=bar_color
    )
    plt.title('SHAP Feature Importance - sample')
    plt.xlabel('mean(|SHAP value|)\n(Average Impact on Model Output)')
    plt.tight_layout()
    
    png_base64 = plt_to_base64(plt, dpi=dpi)
    return_results['sample_shap_feature_importance_bar'] = {'base64': png_base64}
    plt.close()
    
    return return_results

def draw_plots(parameters: Dict[str, Any], task_dir: str, logger, progress_callback: Optional = None) -> Dict[str, Any]:
    """绘制各种评估图表"""
    data = parameters.get('data')
    target = parameters.get('target')
    params = parameters.get('params', {})
    mods = params.get('mods')
    classes = params.get('classes')
    depend_dir = parameters.get('dependDir', '')
    create_directories(DRAW_DIRS)
    # 临床评分相关参数
    clinical_scores = None
    clinical_labels = None
    if 'Roc Curves Comparison' in classes:
        clinical = parameters.get('clinical')
        if clinical:
            clinical_scores = clinical["scores"]
            clinical_labels = {}
            for i, score in enumerate(clinical["scores"]):
                clinical_labels[score] = clinical["labels"][i]
    # 绘图参数
    feature_num = int(params.get('feature_num', 25))
    cmap_choice = params.get('cmap_choice', 'coolwarm')
    bar_color = params.get('bar_color', '#3B5998')
    alpha_value = float(params.get('alpha_value', 0.6))
    legend_direction = params.get('legend_direction', 'vertical')
    suffix = params.get('suffix', 'png')
    dpi = int(params.get('dpi', 300))
    
    return_results = {'base_dir': task_dir}
    
    if progress_callback:
        progress_callback(5, "开始加载测试数据")
    
    # 加载数据
    test_data = pd.read_feather(data)
    y_train = pd.read_pickle(os.path.join(depend_dir, 'tmp/y_train.pkl'))
    selected_features = np.load(os.path.join(depend_dir, 'tmp/selected_features.npy'), allow_pickle=True).tolist()
    
    X_test = test_data[selected_features]
    y_test = test_data[target]
    
    categorical_features = []
    numeric_features = []

    for feature in selected_features:
        if test_data[feature].dtype == 'object' or test_data[feature].dtype == 'category':
            categorical_features.append(feature)
        else:
            numeric_features.append(feature)

    # 对目标变量进行编码
    le = LabelEncoder()
    y_train = le.fit_transform(y_train)
    y_test = le.transform(y_test)
    
    if progress_callback:
        progress_callback(10, "开始模型评估")
    
    # 评估所有模型
    results = {}
    pred_proba = {}
    total_models = len(mods)
    
    for i, name in enumerate(mods):
        if progress_callback:
            progress = 10 + (i / total_models) * 30
            progress_callback(int(progress), f"评估模型 {name}")
        
        logger.info(f"\nTesting {name}...")
        file_name, y_pred_proba, metrics = evaluate_loaded_model(name, X_test, y_test, depend_dir)
        results[name] = {
            'model': file_name,
            'metrics': metrics
        }
        pred_proba[name] = y_pred_proba
        np.save(f'load/{name}_pred_proba.npy', y_pred_proba)
    
    if progress_callback:
        progress_callback(40, "开始绘制图表")
    
    # 绘制ROC曲线比较图
    if 'Roc Curves Comparison' in classes:
        _draw_roc_curves(logger, results, pred_proba, y_test, test_data, clinical_scores, 
                              clinical_labels, return_results, suffix, dpi)
    
    if progress_callback:
        progress_callback(60, "开始SHAP分析")
    
    # SHAP分析
    _perform_shap_analysis(depend_dir, logger, mods, results, X_test, classes, categorical_features, numeric_features, feature_num,
                                cmap_choice, bar_color, alpha_value, legend_direction,
                                return_results, suffix, dpi, progress_callback)
    
    if progress_callback:
        progress_callback(100, "绘图完成")
    
    return return_results

# 辅助函数
def _custom_shap_summary_plot(shap_values, features, feature_names=None, max_display=None, 
                             plot_type="dot", plot_size=None, cmap=None, alpha=1.0, 
                             legend_direction="vertical", title=None, show=True):
    """自定义SHAP摘要图函数，支持自定义图例方向"""
    # 先使用原始shap.summary_plot但不显示
    plt.figure(figsize=plot_size)
    shap.summary_plot(
        shap_values,
        features,
        feature_names=feature_names,
        max_display=max_display,
        plot_type=plot_type,
        show=False,
        cmap=cmap,
        alpha=alpha
    )
    
    # 现在修改图例方向
    if legend_direction == "horizontal":
        # 获取当前图形和所有子图
        fig = plt.gcf()
        axes = fig.get_axes()
        
        # 找到主图和颜色条轴
        main_ax = axes[0]
        cbar_ax = None
        
        for ax in axes:
            if len(axes) > 1 and ax != main_ax:
                cbar_ax = ax
                break
        
        if cbar_ax is not None:
            # 移除原始颜色条
            cbar_ax.remove()

            # 调整主图的位置，为底部的水平颜色条留出空间
            main_pos = main_ax.get_position()
            main_ax.set_position([main_pos.x0, main_pos.y0 + 0.1, main_pos.width, main_pos.height - 0.1])
            
            # 创建一个新的水平颜色条
            from matplotlib.colorbar import ColorbarBase
            from matplotlib.colors import Normalize
            
            # 创建一个规范化器，范围从-1到1（SHAP值的典型范围）
            norm = Normalize(vmin=-1, vmax=1)
            
            # 创建新的水平颜色条轴
            new_cbar_ax = fig.add_axes([0.25, 0.05, 0.5, 0.03])
            cb = ColorbarBase(new_cbar_ax, cmap=cmap, norm=norm, orientation='horizontal')
            
            # 添加标签
            fig.text(0.25, 0.01, 'Low', ha='center')
            fig.text(0.5, 0.01, 'Feature value', ha='center')
            fig.text(0.75, 0.01, 'High', ha='center')

    # 调整布局
    if legend_direction != "horizontal":
        # 添加标题
        if title:
            plt.title(title)
        plt.tight_layout()
    
    # 显示或返回图形
    if show:
        plt.show()
    
    return plt.gcf()

def _draw_roc_curves(logger, results, pred_proba, y_test, test_data, clinical_scores, 
                          clinical_labels, return_results, suffix, dpi):
    """绘制ROC曲线比较图"""
    # 评估临床评分
    clinical_results = {}
    if clinical_scores:
        for score in clinical_scores:
            clinical_results[score] = {
                'metrics': calculate_metrics(y_test, test_data[score]),
                'pred_proba': test_data[score]
            }
            logger.info(f"\n{clinical_labels[score]} - AUC: {clinical_results[score]['metrics']['AUC']:.3f}")
    
    # 创建性能对比表格
    metrics_columns = ['Model', 'AUC', 'Accuracy', 'Recall', 'TNR', 
                    'PPV', 'F-beta score', 'NPV', 'FNR', 'FPR',
                    'BACC', 'CE', 'DOR', 'MCC']

    performance_records = []

    # 添加机器学习模型结果
    for name, result in results.items():
        record = {'Model': name}
        record.update(result['metrics'])
        performance_records.append(record)

    # 添加临床评分结果 - 使用更友好的标签
    for score, result in clinical_results.items():
        record = {'Model': clinical_labels[score]}
        record.update(result['metrics'])
        performance_records.append(record)

    # 创建DataFrame
    performance_df = pd.DataFrame(performance_records)
    performance_df = performance_df[metrics_columns]
    
    # 将性能结果保存为feather文件，供R语言读取
    performance_df.to_feather('load/model_performance.feather')
    return_results['performance_df'] = 'load/model_performance.feather'

    #创建存储ROC曲线数据的DataFrame
    roc_data = []

    # 收集机器学习模型的ROC数据
    for name, result in results.items():
        fpr, tpr, thresholds = roc_curve(y_test, pred_proba[name])
        for i in range(len(fpr)):
            roc_data.append({
                'Model': name,
                'FPR': fpr[i],
                'TPR': tpr[i],
                'Threshold': thresholds[i] if i < len(thresholds) else np.nan,
                'Type': 'ML Model',
                'AUC': result['metrics']['AUC']
            })

    # 收集临床评分的ROC数据
    for score, result in clinical_results.items():
        fpr, tpr, thresholds = roc_curve(y_test, result['pred_proba'])
        for i in range(len(fpr)):
            roc_data.append({
                'Model': clinical_labels[score],
                'FPR': fpr[i],
                'TPR': tpr[i],
                'Threshold': thresholds[i] if i < len(thresholds) else np.nan,
                'Type': 'Clinical Score',
                'AUC': result['metrics']['AUC']
            })

    # 创建DataFrame并保存为feather格式
    roc_df = pd.DataFrame(roc_data)
    roc_df.to_feather('load/roc_curves_data.feather')
    return_results['roc_df'] = 'load/roc_curves_data.feather'

    # 将预测概率和真实标签也导出为feather格式，方便在R中重新计算ROC曲线或其他指标
    predictions_data = []

    # 添加机器学习模型的预测
    for name, result in results.items():
        for i in range(len(y_test)):
            predictions_data.append({
                'Model': name,
                'True_Label': y_test[i],
                'Predicted_Prob': pred_proba[name][i],
                'Type': 'ML Model'
            })

    # 添加临床评分的预测
    for score, result in clinical_results.items():
        for i in range(len(y_test)):
            predictions_data.append({
                'Model': clinical_labels[score],
                'True_Label': y_test[i],
                'Predicted_Prob': result['pred_proba'][i],
                'Type': 'Clinical Score'
            })

    # 创建DataFrame并保存为feather格式
    predictions_df = pd.DataFrame(predictions_data)
    predictions_df.to_feather('load/predictions_data.feather')
    return_results['predictions_df'] = 'load/predictions_data.feather'

    return_results['results'] = results
    
    # 绘制ROC曲线
    plt.figure(figsize=(12, 8))
    
    # 绘制机器学习模型的ROC曲线
    for name, result in results.items():
        fpr, tpr, _ = roc_curve(y_test, pred_proba[name])
        plt.plot(fpr, tpr, label=f'{name} (AUC = {result["metrics"]["AUC"]:.3f})')
    
    # 绘制临床评分的ROC曲线
    for score, result in clinical_results.items():
        fpr, tpr, _ = roc_curve(y_test, result['pred_proba'])
        plt.plot(fpr, tpr, '--', label=f'{clinical_labels[score]} (AUC = {result["metrics"]["AUC"]:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - Machine Learning Models vs Clinical Scores')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    
    png_base64 = plt_to_base64(plt, dpi=dpi)
    plt.savefig(f'docx/roc_curves_comparison.{suffix}', dpi=dpi, bbox_inches='tight')
    return_results['roc_curves_comparison'] = {'base64': png_base64, 'dir': f'docx/roc_curves_comparison.{suffix}'}
    plt.close()

def _perform_shap_analysis(depend_dir, logger, mods, results, X_test, classes, categorical_features, numeric_features, 
                                feature_num, cmap_choice, bar_color, alpha, legend_direction,
                                return_results, suffix, dpi, progress_callback=None):
    """执行SHAP分析"""
    # 设置SHAP颜色映射
    if isinstance(cmap_choice, list) and len(cmap_choice) >= 2:
        shap_cmap = LinearSegmentedColormap.from_list("CustomColorMap", cmap_choice)
    else:
        shap_cmap = cmap_choice
    
    top_feature_n = feature_num
    # 只对树模型进行SHAP分析
    tree_models = ['Random Forest', 'XGBoost', 'LightGBM', 'CatBoost', 'Gradient Boosting', 'AdaBoost']
    eligible_models = [m for m in mods if m in tree_models]
    
    for i, name in enumerate(eligible_models):
        if progress_callback:
            progress = 60 + (i / len(eligible_models)) * 35
            progress_callback(int(progress), f"SHAP分析 {name}")
        
        logger.info(f"\nCalculating SHAP values for {name}...")
        
        try:
            # 加载模型
            file_name, model_data = load_model(name, dir=depend_dir)
            if model_data is None:
                continue
            
            pipeline = model_data['pipeline']
            
            # 抽样数据以加快SHAP计算
            sample_size = min(500, len(X_test))
            sample_indices = np.random.choice(len(X_test), sample_size, replace=False)
            X_test_sample = X_test.iloc[sample_indices]
            
            # 获取预处理后的测试数据
            X_test_processed = pipeline.named_steps['preprocessor'].transform(X_test_sample)
            
            # 准备特征名称
            feature_names = numeric_features.copy()
            for feat in categorical_features:
                cats = pipeline.named_steps['preprocessor'].named_transformers_['cat'].categories_[
                    categorical_features.index(feat)
                ][1:]
                feature_names.extend([f"{feat}_{cat}" for cat in cats])
            
            # 创建DataFrame用于SHAP分析
            X_test_processed_df = pd.DataFrame(X_test_processed, columns=feature_names)
            
            # 创建SHAP解释器
            model = pipeline.named_steps['classifier']
            explainer = shap.TreeExplainer(model)
            
            # 计算SHAP值
            shap_values = explainer.shap_values(X_test_processed_df)
            
            # 处理多类别情况
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # 使用正类的SHAP值
            elif name == 'Random Forest':
                shap_values = shap_values[:, :, 1]
            if 'Summary Plot' in classes:
                # 1. 保存SHAP摘要点图（使用自定义函数支持图例方向选择）
                _custom_shap_summary_plot(
                    shap_values,
                    X_test_processed_df,
                    max_display=top_feature_n,
                    plot_size=(14, 10),
                    cmap=shap_cmap,
                    alpha=alpha,
                    legend_direction=legend_direction,
                    title=f'SHAP Summary Plot - {name}',
                    show=False
                )
                png_base64 = plt_to_base64(plt, dpi=dpi)
                plt.savefig(f'docx/{name}_shap_summary_plot.{suffix}', dpi=dpi, bbox_inches='tight')
                return_results[f'{name}_shap_summary_plot'] = {'base64': png_base64, 'dir': f'docx/{name}_shap_summary_plot.{suffix}'}
                plt.close()
            
            
            if 'Feature Importance Bar' in classes:
                # 2. 保存SHAP摘要条形图
                plt.figure(figsize=(14, 10))
                shap.summary_plot(
                    shap_values,
                    X_test_processed_df,
                    max_display=top_feature_n,
                    plot_type="bar",
                    show=False,
                    color=bar_color  # 使用选择的条形图颜色
                )
                plt.title(f'SHAP Feature Importance - {name}')
                plt.xlabel('mean(|SHAP value|)\n(Average Impact on Model Output)')
                plt.tight_layout()
                png_base64 = plt_to_base64(plt, dpi=dpi)
                plt.savefig(f'docx/{name}_shap_feature_importance_bar.{suffix}', dpi=dpi, bbox_inches='tight')
                return_results[f'{name}_shap_feature_importance_bar'] = {'base64': png_base64, 'dir': f'docx/{name}_shap_feature_importance_bar.{suffix}'}
                plt.close()
            
            # 3. 保存SHAP值的特征重要性为CSV
            mean_shap = np.abs(shap_values).mean(axis=0)
            shap_importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': mean_shap
            })
            shap_importance_df = shap_importance_df.sort_values('Importance', ascending=False)
            shap_importance_df.to_csv(f'csv/{name}_shap_importance.csv', index=False)
            return_results[f'{name}_shap_importance'] = f'csv/{name}_shap_importance.csv'
            
            if 'Force Plot' in classes:
                # 4. 使用 force_plot 方法可视化所有样本的解释
                try:
                    force_plot_path = f'docx/{name}_shap_force_plot.html'
                    # 对于多类别模型，需要使用合适的expected_value
                    if isinstance(explainer.expected_value, np.ndarray):
                        expected_value = explainer.expected_value[1]  # 获取正类的expected_value
                    else:
                        expected_value = explainer.expected_value
                        
                    # 限制样本数量以避免生成过大的HTML文件
                    max_samples = X_test_processed_df.shape[0] #min(100, X_test_processed_df.shape[0])
                    if X_test_processed_df.shape[0] > max_samples:
                        idx = np.random.choice(X_test_processed_df.shape[0], max_samples, replace=False)
                        sample_df = X_test_processed_df.iloc[idx]
                        sample_shap = shap_values[idx]
                    else:
                        sample_df = X_test_processed_df
                        sample_shap = shap_values
                    # 保存force plot HTML
                    force_plot = shap.force_plot(expected_value, sample_shap, sample_df)
                    shap.save_html(force_plot_path, force_plot)
                    
                    return_results[f'{name}_shap_force_plot'] = force_plot_path
                    
                except Exception as e:
                    logger.info(f"保存SHAP force plot时出错: {str(e)}")

                logger.info(f"Top {top_feature_n} features for {name}:")
            logger.info(shap_importance_df.head(top_feature_n).to_string(index=False))
            
        except Exception as e:
            logger.info(f"Error in SHAP analysis for {name}: {str(e)}")

def process_callback(percent, info):
    print(f'进度为：{percent}%， {info}')

# 设置随机种子
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# 设置线程数
N_THREADS = 30

# 设置全局线程数
os.environ['OMP_NUM_THREADS'] = str(N_THREADS)
os.environ['OPENBLAS_NUM_THREADS'] = str(N_THREADS)
os.environ['MKL_NUM_THREADS'] = str(N_THREADS)
os.environ['VECLIB_MAXIMUM_THREADS'] = str(N_THREADS)
os.environ['NUMEXPR_NUM_THREADS'] = str(N_THREADS)

# 定义模型字典
MODELS = {
    'Random Forest': RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=N_THREADS
    ),
    'XGBoost': XGBClassifier(
        random_state=RANDOM_STATE,
        n_jobs=N_THREADS,
        tree_method='hist'
    ),
    'LightGBM': LGBMClassifier(
        random_state=RANDOM_STATE,
        n_jobs=N_THREADS,
        verbose=-1,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        min_split_gain=0.01,
        min_child_weight=5,
        max_bin=255
    ),
    'CatBoost': CatBoostClassifier(
        random_state=RANDOM_STATE,
        thread_count=N_THREADS,
        verbose=False
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        random_state=RANDOM_STATE
    ),
    'AdaBoost': AdaBoostClassifier(
        random_state=RANDOM_STATE
    ),
    'Extra Trees': ExtraTreesClassifier(
        random_state=RANDOM_STATE,
        n_jobs=N_THREADS
    ),
    'Logistic Regression': LogisticRegression(
        random_state=RANDOM_STATE,
        n_jobs=N_THREADS
    ),
    'SVM': SVC(
        probability=True,
        random_state=RANDOM_STATE
    ),
    'KNN': KNeighborsClassifier(
        n_neighbors=5,
        n_jobs=1
    ),
    'Neural Network': MLPClassifier(
        hidden_layer_sizes=(100, 50),
        random_state=RANDOM_STATE
    ),
    'Naive Bayes': GaussianNB(),
    'SGD Classifier': SGDClassifier(
        loss='modified_huber',
        random_state=RANDOM_STATE,
        n_jobs=N_THREADS
    )
}

# 定义超参数网格
PARAM_GRIDS = {
    'Random Forest': {
        'classifier__n_estimators': [200, 500],
        'classifier__max_depth': [None, 10, 20],
        'classifier__min_samples_split': [2, 5],
        'classifier__min_samples_leaf': [1, 2]
    },
    'XGBoost': {
        'classifier__n_estimators': [200, 500],
        'classifier__max_depth': [3, 6],
        'classifier__learning_rate': [0.01, 0.1],
        'classifier__subsample': [0.8, 1.0]
    },
    'LightGBM': {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [4, 6],
        'classifier__learning_rate': [0.01, 0.1],
        'classifier__num_leaves': [16, 31]
    },
    'CatBoost': {
        'classifier__n_estimators': [200, 500],
        'classifier__depth': [6, 10],
        'classifier__learning_rate': [0.01, 0.1]
    },
    'Gradient Boosting': {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [3, 5],
        'classifier__learning_rate': [0.01, 0.1],
        'classifier__subsample': [0.8, 1.0]
    },
    'AdaBoost': {
        'classifier__n_estimators': [50, 100],
        'classifier__learning_rate': [0.1, 1.0]
    },
    'Extra Trees': {
        'classifier__n_estimators': [200, 500],
        'classifier__max_depth': [None, 10, 20],
        'classifier__min_samples_split': [2, 5],
        'classifier__min_samples_leaf': [1, 2]
    },
    'Logistic Regression': {
        'classifier__C': [0.1, 1.0, 10.0],
        'classifier__penalty': ['l2', 'l1', 'elasticnet'],
        'classifier__solver': ['saga'],
        'classifier__l1_ratio': [0.5]
    },
    'SVM': {
        'classifier__C': [0.1, 1.0, 10.0],
        'classifier__kernel': ['rbf', 'linear'],
        'classifier__gamma': ['scale', 'auto']
    },
    'KNN': {
        'classifier__n_neighbors': [3, 5, 7],
        'classifier__weights': ['uniform', 'distance'],
        'classifier__p': [1, 2]
    },
    'Neural Network': {
        'classifier__hidden_layer_sizes': [(50,), (100,), (50, 25)],
        'classifier__alpha': [0.0001, 0.001],
        'classifier__learning_rate_init': [0.001, 0.01],
        'classifier__max_iter': [200]
    },
    'Naive Bayes': {
        'classifier__var_smoothing': [1e-9, 1e-8, 1e-7]
    },
    'SGD Classifier': {
        'classifier__alpha': [0.0001, 0.001, 0.01],
        'classifier__penalty': ['l2', 'l1', 'elasticnet'],
        'classifier__l1_ratio': [0.15, 0.5]
    }
}

SCORERS = {
    'AUC': 'roc_auc',
    'accuracy': make_scorer(accuracy_score),
    'sensitivity': make_scorer(recall_score),
    'precision': make_scorer(precision_score),
    'f1': make_scorer(f1_score)
}

# 目录配置
TRAIN_DIRS = ['save', 'tmp', 'saved_models']
DRAW_DIRS = ['docx', 'csv', 'load']

# 设置日志 - 减少日志级别以提高性能
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    select_covar_lasso='../load/select_covar_lasso.Rdata'
    target='hos_outcome'
    
    data_train='../load/train_df.feather'
    data_test='../load/test_df.feather'
    
    train_mods=['Random Forest','XGBoost','LightGBM','CatBoost','Gradient Boosting','AdaBoost','Extra Trees','Logistic Regression','SVM','Neural Network','Naive Bayes','SGD Classifier']
    # train_mods=['XGBoost']
    
    op='test'
    model_dir='../ml_res'
    result_dir='../ml_res'
    K=5
    
    draw_params={
        'feature_num': 10,
        'cmap_choice': 'coolwarm',
        'bar_color': '#3B5998',
        'alpha_value': 0.6,
        'legend_direction': 'vertical',
        'suffix': 'png',
        'dpi': 300
    }
    draw_mods=['Random Forest','XGBoost','LightGBM','CatBoost','Gradient Boosting','AdaBoost','Extra Trees','Logistic Regression','SVM','Neural Network','Naive Bayes','SGD Classifier']
    classes=['Roc Curves Comparison', 'Summary Plot', 'Feature Importance Bar', 'Force Plot']
    clinical={"scores":["sapsii_prob"], "labels":["SAPS II"]}

    try:

        if op == 'train':
            
            data_train = Path(data_train).resolve()
            select_covar_lasso = Path(select_covar_lasso).resolve()

            if not os.path.exists(model_dir):
                os.makedirs(model_dir)
            os.chdir(model_dir)
            
            selected_features = pyreadr.read_r(select_covar_lasso)
            selected_features_list = list(selected_features['select_covar_lasso'].iloc[:, 0])
            
            argvs={
                'data': data_train,
                'target': target,
                'selected_features': selected_features_list,
                'params': {key: None for key in train_mods},
                'K': K
            }
            result = train_models(argvs, model_dir, logger, process_callback)
            print(result)
        else:
            
            print(data_test)
            data_test = Path(data_test).resolve()
            model_dir = Path(model_dir).resolve()
            print(data_test)

            if not os.path.exists(result_dir):
                os.makedirs(result_dir)
            os.chdir(result_dir)

            draw_params.update({
                'mods': draw_mods,
                'classes': classes
                }
            )
            argvs={
                'data': data_test,
                'target': target,
                'params': draw_params,
                'clinical': clinical,
                'dependDir': model_dir
            }
            result = draw_plots(argvs, result_dir, logger, process_callback)
            # print(result)
            
    except Exception as e:
        print(f"程序执行失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
