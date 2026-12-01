# -*- coding:utf-8 -*-
'''
@file   :visulization.py
@author :Floret Huacheng SONG
@time   :9/12/2025 下午7:43
@purpose: for visualizing the results data
'''

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import numpy as np
import seaborn as sns
import pandas as pd
import re
from matplotlib.colors import ListedColormap
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.ticker import FormatStrFormatter
from model import canonical_model_name

#读取MAE Excel文件并构建数据字典
_API_PLOT_MODELS = ("qwen", "deepseek", "gpt", "mistral", "llama")
_LOCAL_PLOT_MODELS = ("gemma", "qwen7b", "qwen7bi", "qwen7bc")
_MAIN_COMPARISON_MODELS = ("qwen", "deepseek", "gpt", "gemma", "mistral", "llama")
_MAIN_COMPARISON_TASKS = ("AoA", "Familiarity", "Concreteness", "Imageability")


_MODEL_DISPLAY_NAMES = {
    "qwen": "Qwen", "deepseek": "DeepSeek", "gpt": "GPT", "mistral": "Mistral",
    "llama": "Llama", "gemma": "Gemma", "qwen7b": "Qwen7B",
    "qwen7bi": "Qwen7B_IT", "qwen7bc": "Qwen7B_CA-IT",
}


def model_display_name(model):
    """Return the label used in figures for a model ID."""
    canonical = canonical_model_name(model)
    return _MODEL_DISPLAY_NAMES.get(canonical, model)


def _model_labels(models):
    return [model_display_name(model) for model in models]


def _excel_models(model_number, models):
    if models is None:
        defaults = {
            2: ("qwen7bi", "qwen7bc"),
            4: _LOCAL_PLOT_MODELS,
            5: _API_PLOT_MODELS,
            6: (*_API_PLOT_MODELS, "gemma"),
            9: (*_API_PLOT_MODELS, *_LOCAL_PLOT_MODELS),
        }
        try:
            return defaults[model_number]
        except KeyError:
            raise ValueError("Pass models in the same order as the worksheet rows.") from None

    canonical = tuple(canonical_model_name(model) for model in models)
    if not canonical or len(set(canonical)) != len(canonical):
        raise ValueError("models must contain distinct model names in worksheet order.")
    if model_number is not None and model_number != len(canonical):
        raise ValueError("model_number must match the length of models.")
    return canonical


def _excel_number(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return np.nan
    return number if np.isfinite(number) else np.nan


def _read_experiment_excel(file_path, language, metric, models, *, sheet_name=0, paired=False):
    repeats_by_language = {
        "cantonese": ("duplicate",),
        "mandarin": ("duplicate", "deduplicate"),
    }
    language = language.strip().lower()
    if language not in repeats_by_language:
        raise ValueError("language must be Cantonese or Mandarin.")
    metric = metric.strip().lower()
    repeats = repeats_by_language[language]
    df = file_path if isinstance(file_path, pd.DataFrame) else pd.read_excel(
        file_path, sheet_name=sheet_name, header=None
    )
    start = None
    for i, value in enumerate(df.iloc[:, 0] if not df.empty else []):
        label = str(value).strip().lower()
        section = next((name for name in repeats_by_language if name in label), None)
        if section:
            start = i + 1 if section == language else None
        elif start is not None and metric in label:
            start = i + 1
            break
    else:
        raise ValueError(f"No {metric} block found for {language}.")

    rows_needed = len(models) * len(repeats)
    width = 12 if paired else 6
    table = df.iloc[start:start + rows_needed].reindex(columns=range(width))
    if len(table) != rows_needed:
        raise ValueError(f"Expected {rows_needed} worksheet rows, found {len(table)}.")
    for value in table.iloc[:, 0]:
        label = str(value).lower()
        if any(name in label for name in repeats_by_language):
            raise ValueError(f"The {language} block ends before all {rows_needed} model rows.")

    result = {}
    for i, model in enumerate(models):
        layers = {"duplicate": {}, "deduplicate": {}}
        for j, repeat in enumerate(repeats):
            row = table.iloc[i * len(repeats) + j].tolist()
            for mode_index, mode in enumerate(("zero_shot", "few_shot")):
                entries = {}
                for lang_index, prompt_language in enumerate(("en", "zh", "ca")):
                    index = mode_index * 3 + lang_index
                    if paired:
                        entries[prompt_language] = {
                            "spearman": _excel_number(row[2 * index]),
                            "p_value": _excel_number(row[2 * index + 1]),
                        }
                    else:
                        entries[prompt_language] = _excel_number(row[index])
                layers[repeat][mode] = entries
        result[model] = layers
    return result


def read_MAEexcel_to_dict(file_path, language, metric, model_number=None, *, models=None):
    """Read MAE scores using the model order of the worksheet."""
    return _read_experiment_excel(file_path, language, metric, _excel_models(model_number, models))


def MAE_plot(data_dict, title="Model Performance Comparison (MAE)", figsize=(12, 4), show_labels=True, save_path=None, repeat = True):

    # 提取模型名称
    models = list(data_dict.keys())
    # 自定义模型名称
    models_name = _model_labels(models)

    # 定义语言和测试类型
    languages = ['en', 'zh', 'ca']
    test_types = ['zero_shot', 'few_shot']

    # 准备数据数组
    data_arrays = {}

    for test_type in test_types:
        for lang in languages:
            key = f"{test_type}_{lang}"
            if repeat == True:
                data_arrays[key] = [data_dict[model]['duplicate'][test_type][lang] for model in models]
            else:
                data_arrays[key] = [data_dict[model]['deduplicate'][test_type][lang] for model in models]

    # 设置图表
    fig, ax = plt.subplots(figsize=figsize)

    # 设置x轴位置
    x = np.arange(len(models))
    width = 0.14  # 柱状图宽度

    # 颜色定义
    colors = {
        'zero_shot_en': '#facea7',#'#FAC795',
        'zero_shot_zh': '#C6CF9D',
        'zero_shot_ca': '#92B4C8',
        'few_shot_en': '#FFE9BE',
        'few_shot_zh': '#D0E0D0',#'#E3EDE0',
        'few_shot_ca': '#ABD3E1'
    }

    # 阴影图案定义（为few-shot添加阴影）
    hatches = {
        'zero_shot_en': '',
        'zero_shot_zh': '',
        'zero_shot_ca': '',
        'few_shot_en': '///',
        'few_shot_zh': '///',
        'few_shot_ca': '///'
    }

    # 绘制柱状图
    bars = []
    bar_labels = []

    for i, (test_type, lang) in enumerate([(tt, lang) for tt in test_types for lang in languages]):
        key = f"{test_type}_{lang}"
        offset = (i - 2.5) * width  # 调整位置
        bar = ax.bar(x + offset, data_arrays[key], width,
                     label=f"{test_type.replace('_', '-').title()} ({lang})",
                     color=colors[key],
                     edgecolor='darkgray',  # 添加灰色边框
                     linewidth=0.3,  # 边框线宽
                     hatch=hatches[key]# 添加阴影图案
                     # alpha=0.2  # 阴影完全不透明
                     )

        bars.append(bar)
        bar_labels.append(f"{test_type.replace('_', '-').title()} ({lang})")

    # 设置标题和标签
    ax.set_xlabel('Models', fontsize=14)
    ax.set_ylabel('MAE', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models_name)

    ax.tick_params(axis='both', labelsize=13)  # 同时设置x和y轴刻度标签大小

    # 添加图例
    ax.legend(loc='upper right', fontsize=11, ncol=2)

    # 修改这里：固定y轴范围为[0,5]
    ax.set_ylim(0, 3)

    # 添加数据标签
    if show_labels:
        # 获取y轴的最大值，用于计算合适的偏移量
        y_max = ax.get_ylim()[1]
        # 设置偏移量为y轴最大值的2%，这样偏移量会根据数据范围自适应
        offset = y_max * 0.02
        for bar_group in bars:
            for bar in bar_group:
                height = bar.get_height()
                if not np.isfinite(height):
                    continue
                # 在原始高度基础上增加偏移量，使标签离柱状图更远
                label_y = height + offset
                ax.text(bar.get_x() + bar.get_width() / 2., label_y,
                        f'{height:.4f}', ha='center', va='bottom',
                        fontsize=10, rotation=90, color='gray')

    # 添加网格线
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)

    # 调整布局
    plt.tight_layout()

    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图表已保存至: {save_path}")

    # 显示图表
    plt.show()

    return fig, ax

# 绘制模型性能MAE比较图(version2)
def MAE_plot2(data_dict, title="Model Performance Comparison (MAE)", figsize=(12, 4), show_labels=True, save_path=None, repeat=True, *, metric="Models"):
    # 提取模型名称
    models = list(data_dict.keys())
    # 自定义模型名称
    models_name = _model_labels(models)

    # 定义语言和测试类型
    languages = ['en', 'zh', 'ca']
    test_types = ['zero_shot', 'few_shot']

    # 准备数据数组
    data_arrays = {}

    for test_type in test_types:
        for lang in languages:
            key = f"{test_type}_{lang}"
            if repeat == True:
                data_arrays[key] = [data_dict[model]['duplicate'][test_type][lang] for model in models]
            else:
                data_arrays[key] = [data_dict[model]['deduplicate'][test_type][lang] for model in models]

    # 设置图表
    fig, ax = plt.subplots(figsize=figsize)

    # 设置x轴位置
    x = np.arange(len(models))
    width = 0.14  # 柱状图宽度 #0.14

    # 颜色定义
    colors = {
        'zero_shot_en': '#E69F00',#'#FAC795',
        'zero_shot_zh': '#7A9E3A',
        'zero_shot_ca': '#3B6FA5',
        'few_shot_en': '#E69F00',
        'few_shot_zh': '#7A9E3A',#'#E3EDE0',
        'few_shot_ca': '#3B6FA5'
    }

    # 绘制柱状图
    bars = []
    bar_labels = []

    for i, (test_type, lang) in enumerate([(tt, lang) for tt in test_types for lang in languages]):
        key = f"{test_type}_{lang}"
        offset = (i - 2.5) * width

        if test_type == 'zero_shot':
            # ===== zero-shot：空心柱 =====
            bar = ax.bar(
                x + offset,
                data_arrays[key],
                width,
                label=f"{test_type.replace('_', '-').title()} ({lang})",
                facecolor='none',  # 空心
                edgecolor=colors[key],  # 边框用原颜色
                linewidth=1.2
            )
        else:
            # ===== few-shot：实心柱 =====
            bar = ax.bar(
                x + offset,
                data_arrays[key],
                width,
                label=f"{test_type.replace('_', '-').title()} ({lang})",
                color=colors[key],  # 实心填充
                edgecolor='none',
                linewidth=0.5
            )

        bars.append(bar)
        bar_labels.append(f"{test_type.replace('_', '-').title()} ({lang})")

    # 设置标题和标签
    ax.set_xlabel(metric, fontsize=15)
    ax.set_ylabel('Mean Absolute Error', fontsize=15)
    # ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models_name)

    ax.tick_params(axis='both', labelsize=14)  # 同时设置x和y轴刻度标签大小

    # 修改这里：固定y轴范围为[0,5]
    ax.set_ylim(0, 4)

    # 添加数据标签
    if show_labels:
        # 获取y轴的最大值，用于计算合适的偏移量
        y_max = ax.get_ylim()[1]
        # 设置偏移量为y轴最大值的2%，这样偏移量会根据数据范围自适应
        offset = y_max * 0.02
        for bar_group in bars:
            for bar in bar_group:
                height = bar.get_height()
                if not np.isfinite(height):
                    continue
                # 在原始高度基础上增加偏移量，使标签离柱状图更远
                label_y = height + offset
                ax.text(bar.get_x() + bar.get_width() / 2., label_y,
                        f'{height:.4f}', ha='center', va='bottom',
                        fontsize=10, rotation=90, color='gray')

    # 添加网格线
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)
    ax.axvline(x=0.5, color='gray', linewidth=1, linestyle='--', zorder=0, alpha=0.6)
    # ax.axvline(x=1.5, color='gray', linewidth=1, linestyle='--', zorder=0, alpha=0.6)
    # ax.axvline(x=2.5, color='gray', linewidth=1, linestyle='--', zorder=0, alpha=0.6)
    # ax.axvline(x=3.5, color='gray', linewidth=1, linestyle='--', zorder=0, alpha=0.6)

    # 调整布局
    plt.tight_layout()

    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图表已保存至: {save_path}")

    # 显示图表
    plt.show()

    return fig, ax

# 读取Spearman Excel文件并构建数据字典
def read_SPEARMANexcel_to_dict(file_path, language, metric, model_number=None, *, models=None):
    """Read statistic and p-value pairs in worksheet model order."""
    return _read_experiment_excel(
        file_path, language, metric, _excel_models(model_number, models),
        sheet_name="Spearman", paired=True,
    )


def Spearman_plot(data_dict, figsize=(18, 6), sharey=True, show_labels=True, save_path=None, title="Spearman Correlation Comparison Across Languages", *, repeat=True):

        # 从数据中提取模型名称和语言类型
        layer = "duplicate" if repeat else "deduplicate"
        data_dict = {model: values.get(layer, values) for model, values in data_dict.items()}
        if not all(data_dict.values()):
            raise ValueError(f"No {layer} data for one or more models.")
        models = list(data_dict.keys())

        models_name = _model_labels(models)

        # 从第一个模型的数据中获取所有语言和测试类型
        first_model = data_dict[models[0]]
        test_types = list(first_model.keys())  # 如 ['zero_shot', 'few_shot']

        # 获取语言列表（从第一个测试类型中）
        first_test_type = test_types[0]
        languages = list(first_model[first_test_type].keys())  # 如 ['en', 'zh', 'ca']

        # 颜色定义
        colors = {
            'zero_shot': '#4C72B0',
            'few_shot': '#55A868'
        }

        # 绘制综合图表（所有语言和模型）
        fig, axes = plt.subplots(1, len(languages), figsize=figsize, sharey=sharey)

        # 如果只有一个语言，axes不是数组，需要转换为列表以便统一处理
        if len(languages) == 1:
            axes = [axes]

        for idx, lang in enumerate(languages):
            ax = axes[idx]

            x = np.arange(len(models))
            width = 0.35

            for i, test_type in enumerate(test_types):
                # 提取该语言下所有模型的spearman值
                spearman_values = []
                for model in models:
                    try:
                        spearman_values.append(data_dict[model][test_type][lang]['spearman'])
                    except KeyError:
                        # 如果数据缺少某些键，用0填充
                        spearman_values.append(np.nan)

                offset = (i - 0.5) * width
                bars = ax.bar(x + offset, spearman_values, width,
                              label=test_type.replace('_', ' ').title(),
                              color=colors.get(test_type, f'C{i}'),  # 使用默认颜色如果未指定
                              edgecolor='black',
                              linewidth=0.5)

                # 标注数值
                if show_labels:
                    for bar, spearman in zip(bars, spearman_values):
                        height = bar.get_height()
                        if not np.isfinite(height):
                            continue
                        ax.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                                f'{spearman:.3f}', ha='center', va='bottom', fontsize=9)

            ax.set_xlabel('Models', fontsize=12)
            ax.set_title(f'{lang.upper()}', fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(models_name, fontsize=11)
            ax.yaxis.grid(True, linestyle='--', alpha=0.7)
            ax.set_ylim(-1, 1)

            if idx == 0:
                ax.set_ylabel('Spearman Correlation', fontsize=12)

            # 只在第一个子图上显示图例
            if idx == 0:
                ax.legend(loc='upper right', fontsize=10)

        # 添加整体标题
        # plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.96])  # 调整布局为整体标题留空间

        # 保存图表
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")

        # 显示图表
        plt.show()

        return fig, axes

# 绘制Spearman相关系数热力图
def Spearman_heatmap2(data_dict, figsize=(15, 10), cmap='YlGn', show_values=True,
                      save_path=None, title="Spearman Correlation Heatmap",
                      include_pvalue=False, pvalue_threshold=0.05,
                      row_labels_type='combined',
                      text_color='black', text_size=12,
                      highlight_color='grey', repeat=True, *, metric='Models'):

    # 从数据中提取模型名称
    models = list(data_dict.keys())
    models_name = _model_labels(models)

    # 定义测试类型和语言
    test_types = ['zero_shot', 'few_shot']
    languages = ['en', 'zh', 'ca']

    # 根据 repeat 参数确定使用哪个数据层
    data_layer = 'duplicate' if repeat else 'deduplicate'

    # 创建数据矩阵
    rows = []
    row_labels = []
    pvalue_matrix = []

    # 构建行标签和矩阵数据
    if row_labels_type == 'combined':
        # 组合显示：测试类型 + 语言
        for test_type in test_types:
            for lang in languages:
                row = []
                pvalue_row = []
                for model in models:
                    try:
                        # 根据 data_layer 访问数据
                        row.append(data_dict[model][data_layer][test_type][lang]['spearman'])
                        pvalue_row.append(data_dict[model][data_layer][test_type][lang]['p_value'])
                    except KeyError:
                        row.append(np.nan)
                        pvalue_row.append(np.nan)
                rows.append(row)
                pvalue_matrix.append(pvalue_row)
                row_labels.append(f"{test_type.replace('_', '-').title()}\n({lang})")
    else:
        # 分开显示：先显示测试类型，再显示语言
        for test_type in test_types:
            # 先添加测试类型行
            row = []
            pvalue_row = []
            for model in models:
                row.append(np.nan)
                pvalue_row.append(1.0)
            rows.append(row)
            pvalue_matrix.append(pvalue_row)
            row_labels.append(f"{test_type.replace('_', '-').title()}")

            # 再添加该测试类型下的各个语言
            for lang in languages:
                row = []
                pvalue_row = []
                for model in models:
                    try:
                        # 根据 data_layer 访问数据
                        row.append(data_dict[model][data_layer][test_type][lang]['spearman'])
                        pvalue_row.append(data_dict[model][data_layer][test_type][lang]['p_value'])
                    except KeyError:
                        row.append(np.nan)
                        pvalue_row.append(np.nan)
                rows.append(row)
                pvalue_matrix.append(pvalue_row)
                row_labels.append(f"{lang}")

    # 转换为numpy数组
    data_matrix = np.array(rows)

    # 创建自定义 Pastel2 色彩映射，包含10种颜色
    def create_custom_pastel2_10():
        """
        创建包含10种颜色的 Pastel2 色彩映射
        颜色选择策略：从 Pastel2 中选取所有8种颜色，再从 Set3 中选取2种互补颜色
        """
        # 获取原始 Pastel2 的8种颜色
        pastel2_all = plt.cm.Pastel2.colors

        # 获取 Set3 的12种颜色，用于补充
        set3_all = plt.cm.Set3.colors

        # 从 Pastel2 中选取所有8种颜色
        selected_colors = list(pastel2_all)

        # 从 Set3 中选取2种颜色作为补充，选择与 Pastel2 风格协调的颜色
        # 选择 Set3 中的索引 0, 3 的颜色，这些颜色与 Pastel2 风格相似
        selected_colors.append('#FFD7D6')
        selected_colors.append('#ADD8E6')

        # print(selected_colors)

        # 创建新的 ListedColormap
        custom_cmap = ListedColormap(selected_colors, name='Pastel2_10')

        return custom_cmap, selected_colors

    # 创建自定义 Pastel2 色彩映射（10种颜色）
    pastel2_10, colors_10 = create_custom_pastel2_10()

    def create_custom_pastel1(n_colors=5):
        """
        创建只包含 Pastel1 前 n_colors 种颜色的新色彩映射
        """
        # 获取原始 Pastel1 颜色
        pastel1_all = plt.cm.Pastel1.colors

        # 检查是否有足够的颜色
        if n_colors > len(pastel1_all):
            print(f"警告: Pastel1 只有 {len(pastel1_all)} 种颜色，将使用所有颜色")
            n_colors = len(pastel1_all)

        # 选取前 n_colors 种颜色
        selected_colors = pastel1_all[:n_colors]

        # 创建新的 ListedColormap
        custom_cmap = ListedColormap(selected_colors, name=f'Pastel1_{n_colors}')

        return custom_cmap, selected_colors

    # 创建只包含5种颜色的 Pastel1 色彩映射
    pastel1_5, colors_5 = create_custom_pastel1(5)

    def create_custom_pastel2(n_colors=5):
        """
        创建只包含 Pastel2 前 n_colors 种颜色的新色彩映射
        """
        # 获取原始 Pastel1 颜色
        pastel2_all = plt.cm.Pastel2.colors

        # 检查是否有足够的颜色
        if n_colors > len(pastel2_all):
            print(f"警告: Pastel2 只有 {len(pastel2_all)} 种颜色，将使用所有颜色")
            n_colors = len(pastel2_all)

        # 选取前 n_colors 种颜色
        selected_colors = (pastel2_all[1],pastel2_all[4],pastel2_all[5],pastel2_all[2],pastel2_all[6],)
        # print(selected_colors)

        # 创建新的 ListedColormap
        custom_cmap = ListedColormap(selected_colors, name=f'Pastel2_{n_colors}')

        return custom_cmap, selected_colors

    # 创建只包含5种颜色的 Pastel1 色彩映射
    pastel2_5, colors_5 = create_custom_pastel2(5)

    # 创建自定义颜色方案
    def get_cmap(cmap_name):
        """获取颜色映射"""
        cmap_options = {
            'YlOrRd': plt.cm.YlOrRd,  # 黄橙红，适合相关性热力图
            'viridis': plt.cm.viridis,  # 现代科学可视化常用
            'plasma': plt.cm.plasma,  # 高对比度
            'coolwarm': plt.cm.coolwarm,  # 冷暖色对比
            'RdBu_r': plt.cm.RdBu_r,  # 红蓝反转，高值红色
            'Blues': plt.cm.Blues,  # 蓝色渐变
            'Greens': plt.cm.Greens,  # 绿色渐变
            'Pastel1': plt.cm.Pastel1,  # 柔和颜色
            'Pastel2': plt.cm.Pastel2,  # 柔和颜色
            'Spectral': plt.cm.Spectral,  # 彩虹色
            'PuBuGn': plt.cm.PuBuGn,  # 紫蓝绿
            'Oranges': plt.cm.Oranges,  # 橙色渐变
            'Purples': plt.cm.Purples,  # 紫色渐变
            'YlGn': plt.cm.YlGn,  # 黄绿渐变
            'Pastel1_5': pastel1_5, #自定义pastel1
            'Pastel2_5': pastel2_5, #自定义pastel2（5种颜色）
            'Pastel2_10': pastel2_10,  # 自定义pastel2（10种颜色）
        }
        return cmap_options.get(cmap_name, plt.cm.Pastel1)

    # 自动选择文本颜色的函数
    def get_text_color(cell_value, cmap, vmin=0, vmax=1):
        """根据单元格背景颜色自动选择文本颜色"""
        if text_color == 'auto':
            # 根据单元格值计算颜色亮度
            norm_value = (cell_value - vmin) / (vmax - vmin)
            rgba = cmap(norm_value)
            # 计算亮度 (YIQ颜色空间)
            brightness = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            return 'black' if brightness < 0.5 else 'black'
        else:
            return text_color

    # 获取颜色映射
    selected_cmap = get_cmap(cmap)

    # 创建热力图
    fig, ax = plt.subplots(figsize=figsize)

    # 判断是否使用离散色彩映射（10种颜色）
    # 如果是自定义的10种颜色映射，我们使用离散的颜色边界
    if cmap in ['Pastel2_10']:
        # 创建离散颜色边界：10个区间，每个区间0.1
        from matplotlib.colors import BoundaryNorm

        # 定义边界：从0到1，步长为0.1，总共11个边界值
        bounds = np.arange(0, 1.1, 0.1)

        # 创建BoundaryNorm，将数据映射到离散的颜色区间
        norm = BoundaryNorm(bounds, selected_cmap.N)

        # 对于分开显示，我们需要处理NaN值
        if row_labels_type == 'separate':
            mask = np.isnan(data_matrix)
            heatmap = sns.heatmap(data_matrix,
                                  annot=show_values,
                                  fmt='.3f' if show_values else '',
                                  cmap=selected_cmap,
                                  norm=norm,  # 使用离散的norm
                                  linewidths=0.5,
                                  linecolor='gray',
                                  mask=mask,
                                  cbar_kws={'label': 'Spearman Correlation', 'shrink': 0.8,
                                            'ticks': bounds[:-1] + 0.05,  # 设置刻度在区间中间
                                            'boundaries': bounds},  # 设置边界
                                  annot_kws={'size': text_size, 'color': text_color} if show_values else None,
                                  ax=ax)
        else:
            heatmap = sns.heatmap(data_matrix,
                                  annot=show_values,
                                  fmt='.3f' if show_values else '',
                                  cmap=selected_cmap,
                                  norm=norm,  # 使用离散的norm
                                  linewidths=0.5,
                                  linecolor='gray',
                                  cbar_kws={'label': 'Spearman Correlation', 'shrink': 0.8,
                                            'ticks': bounds[:-1] + 0.05,  # 设置刻度在区间中间
                                            'boundaries': bounds},  # 设置边界
                                  annot_kws={'size': text_size, 'color': text_color} if show_values else None,
                                  ax=ax)
    else:
        # 对于分开显示，我们需要处理NaN值
        if row_labels_type == 'separate':
            mask = np.isnan(data_matrix)
            heatmap = sns.heatmap(data_matrix,
                                  annot=show_values,
                                  fmt='.3f' if show_values else '',
                                  cmap=selected_cmap,
                                  vmin=0,
                                  vmax=1,
                                  linewidths=0.5,
                                  linecolor='gray',
                                  mask=mask,
                                  cbar_kws={'label': 'Spearman Correlation', 'shrink': 0.8},
                                  annot_kws={'size': text_size, 'color': text_color} if show_values else None,
                                  ax=ax)
        else:
            heatmap = sns.heatmap(data_matrix,
                                  annot=show_values,
                                  fmt='.3f' if show_values else '',
                                  cmap=selected_cmap,
                                  vmin=0,
                                  vmax=1,
                                  linewidths=0.5,
                                  linecolor='gray',
                                  cbar_kws={'label': 'Spearman Correlation', 'shrink': 0.8},
                                  annot_kws={'size': text_size, 'color': text_color} if show_values else None,
                                  ax=ax)

    # 如果使用自动文本颜色，需要单独设置每个单元格的文本颜色
    if show_values and text_color == 'auto':
        # 遍历所有文本框，根据背景色设置文本颜色
        for i, text_row in enumerate(heatmap.texts):
            # 计算文本对应的矩阵位置
            n_rows, n_cols = data_matrix.shape
            # 热力图文本是按行顺序排列的
            row = i // n_cols
            col = i % n_cols
            # 跳过被掩码的单元格
            if row_labels_type == 'separate' and np.isnan(data_matrix[row, col]):
                continue

            cell_value = data_matrix[row, col]
            # 获取文本颜色
            txt_color = get_text_color(cell_value, selected_cmap)
            text_row.set_color(txt_color)
            text_row.set_fontweight('bold')

    # 自定义标签
    ax.set_xlabel(f"{metric}", fontsize=12)# fontweight='bold'
    ax.set_ylabel('Prompt Types', fontsize=12)# fontweight='bold'

    # 设置x轴标签（模型）
    ax.set_xticks(np.arange(len(models)) + 0.5)
    ax.set_xticklabels(models_name, fontsize=12, rotation=0)# fontweight='bold',

    # 设置y轴标签（测试类型 + 语言）
    ax.set_yticks(np.arange(len(row_labels)) + 0.5)
    yticklabels = []
    for label in row_labels:
        # 为分隔行添加粗体
        if row_labels_type == 'separate' and label.endswith(')'):
            yticklabels.append(label)
        else:
            yticklabels.append(label)
    ax.set_yticklabels(yticklabels, fontsize=11)#, fontweight='bold'

    # 添加显著性标记（如果需要）
    if include_pvalue and show_values:
        for i in range(data_matrix.shape[0]):
            for j in range(data_matrix.shape[1]):
                # 跳过NaN值（对于分开显示模式）
                if row_labels_type == 'separate' and np.isnan(data_matrix[i, j]):
                    continue

                p_value = pvalue_matrix[i][j]
                if isinstance(p_value, (int, float)) and p_value < pvalue_threshold:
                    # 根据显著性水平添加不同数量的星号
                    if p_value < 0.001:
                        star = '***'
                    elif p_value < 0.01:
                        star = '**'
                    elif p_value < pvalue_threshold:
                        star = '*'
                    else:
                        star = ''

                    if star:
                        # 在单元格中添加星号
                        ax.text(j + 0.5, i + 0.7, star,
                                ha='center', va='center',
                                fontsize=text_size, fontweight='bold',
                                color=highlight_color)

    # 调整布局
    plt.tight_layout()

    # 保存图表
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"热力图已保存至: {save_path}")

    # 显示图表
    plt.show()

    return fig, ax

# 读取t-test Excel文件并构建数据字典
def read_TTESTexcel_to_dict(file_path, language, metric, model_number=None, *, models=None):
    """Read statistic and p-value pairs in worksheet model order."""
    if model_number is None and models is None:
        model_number = 2
    return _read_experiment_excel(
        file_path, language, metric, _excel_models(model_number, models),
        sheet_name="Paired-T test", paired=True,
    )


def Ttest_heatmap(data_dict, figsize=(15, 10), cmap='YlGn', show_values=True,
                      save_path=None, title="Spearman Correlation Heatmap",
                      include_pvalue=False, pvalue_threshold=0.05,
                      row_labels_type='combined',
                      text_color='black', text_size=12,
                      highlight_color='darkgrey', repeat=True, *, metric='Models'):

    # 从数据中提取模型名称
    models = list(data_dict.keys())
    models_name = _model_labels(models)

    # 定义测试类型和语言
    test_types = ['zero_shot', 'few_shot']
    languages = ['en', 'zh', 'ca']

    # 根据 repeat 参数确定使用哪个数据层
    data_layer = 'duplicate' if repeat else 'deduplicate'

    # 创建数据矩阵
    rows = []
    row_labels = []
    pvalue_matrix = []

    # 构建行标签和矩阵数据
    if row_labels_type == 'combined':
        # 组合显示：测试类型 + 语言
        for test_type in test_types:
            for lang in languages:
                row = []
                pvalue_row = []
                for model in models:
                    try:
                        # 根据 data_layer 访问数据
                        row.append(data_dict[model][data_layer][test_type][lang]['spearman'])
                        pvalue_row.append(data_dict[model][data_layer][test_type][lang]['p_value'])
                    except KeyError:
                        row.append(np.nan)
                        pvalue_row.append(np.nan)
                rows.append(row)
                pvalue_matrix.append(pvalue_row)
                row_labels.append(f"{test_type.replace('_', '-').title()}\n({lang})")
    else:
        # 分开显示：先显示测试类型，再显示语言
        for test_type in test_types:
            # 先添加测试类型行
            row = []
            pvalue_row = []
            for model in models:
                row.append(np.nan)
                pvalue_row.append(1.0)
            rows.append(row)
            pvalue_matrix.append(pvalue_row)
            row_labels.append(f"{test_type.replace('_', '-').title()}")

            # 再添加该测试类型下的各个语言
            for lang in languages:
                row = []
                pvalue_row = []
                for model in models:
                    try:
                        # 根据 data_layer 访问数据
                        row.append(data_dict[model][data_layer][test_type][lang]['spearman'])
                        pvalue_row.append(data_dict[model][data_layer][test_type][lang]['p_value'])
                    except KeyError:
                        row.append(np.nan)
                        pvalue_row.append(np.nan)
                rows.append(row)
                pvalue_matrix.append(pvalue_row)
                row_labels.append(f"{lang}")

    # 转换为numpy数组
    data_matrix = np.array(rows)
    valid_data = data_matrix[~np.isnan(data_matrix)]

    vmin = -200
    vmax = 200

    # 创建自定义 Pastel2 色彩映射，包含10种颜色
    def create_custom_pastel2_10():
        """
        创建包含10种颜色的 Pastel2 色彩映射
        颜色选择策略：从 Pastel2 中选取所有8种颜色，再从 Set3 中选取2种互补颜色
        """
        # 获取原始 Pastel2 的8种颜色
        pastel2_all = plt.cm.Pastel2.colors

        # 获取 Set3 的12种颜色，用于补充
        set3_all = plt.cm.Set3.colors

        # 从 Pastel2 中选取所有8种颜色
        selected_colors = list(pastel2_all)

        # 从 Set3 中选取2种颜色作为补充，选择与 Pastel2 风格协调的颜色
        # 选择 Set3 中的索引 0, 3 的颜色，这些颜色与 Pastel2 风格相似
        selected_colors.append('#FFD7D6')
        selected_colors.append('#ADD8E6')

        # print(selected_colors)

        # 创建新的 ListedColormap
        custom_cmap = ListedColormap(selected_colors, name='Pastel2_10')

        return custom_cmap, selected_colors

    # 创建自定义 Pastel2 色彩映射（10种颜色）
    pastel2_10, colors_10 = create_custom_pastel2_10()

    def create_custom_pastel1(n_colors=5):
        """
        创建只包含 Pastel1 前 n_colors 种颜色的新色彩映射
        """
        # 获取原始 Pastel1 颜色
        pastel1_all = plt.cm.Pastel1.colors

        # 检查是否有足够的颜色
        if n_colors > len(pastel1_all):
            print(f"警告: Pastel1 只有 {len(pastel1_all)} 种颜色，将使用所有颜色")
            n_colors = len(pastel1_all)

        # 选取前 n_colors 种颜色
        selected_colors = pastel1_all[:n_colors]

        # 创建新的 ListedColormap
        custom_cmap = ListedColormap(selected_colors, name=f'Pastel1_{n_colors}')

        return custom_cmap, selected_colors

    # 创建只包含5种颜色的 Pastel1 色彩映射
    pastel1_5, colors_5 = create_custom_pastel1(5)

    def create_custom_pastel2(n_colors=5):
        """
        创建只包含 Pastel2 前 n_colors 种颜色的新色彩映射
        """
        # 获取原始 Pastel1 颜色
        pastel2_all = plt.cm.Pastel2.colors

        # 检查是否有足够的颜色
        if n_colors > len(pastel2_all):
            print(f"警告: Pastel2 只有 {len(pastel2_all)} 种颜色，将使用所有颜色")
            n_colors = len(pastel2_all)

        # 选取前 n_colors 种颜色
        selected_colors = (pastel2_all[1],pastel2_all[4],pastel2_all[5],pastel2_all[2],pastel2_all[6],)
        # print(selected_colors)

        # 创建新的 ListedColormap
        custom_cmap = ListedColormap(selected_colors, name=f'Pastel2_{n_colors}')

        return custom_cmap, selected_colors

    # 创建只包含5种颜色的 Pastel1 色彩映射
    pastel2_5, colors_5 = create_custom_pastel2(5)

    def create_pastel_coolwarm():
        """创建柔和的coolwarm配色"""
        colors = [
            (0.1, 0.4, 0.85, 1.0),  # 加深的蓝色 - 保持最深蓝
            (0.2, 0.5, 0.88, 1.0),  # 中等蓝色 - 更深更鲜
            (0.55, 0.68, 0.85, 1.0),  # 淡蓝色 - 更浓更深
            (0.96, 0.96, 0.96, 1.0),  # 几乎白色 - 保持原样
            (0.95, 0.8, 0.7, 1.0),  # 淡红色 - 更浓郁
            (0.95, 0.6, 0.48, 1.0),  # 中等红色 - 更深更饱和
            (0.85, 0.45, 0.25, 1.0)  # 加深的红色 - 保持最深红
        ]
        return LinearSegmentedColormap.from_list('pastel_coolwarm', colors, N=256)

    # 创建自定义颜色方案
    def get_cmap(cmap_name):
        """获取颜色映射"""
        cmap_options = {
            'YlOrRd': plt.cm.YlOrRd,  # 黄橙红，适合相关性热力图
            'viridis': plt.cm.viridis,  # 现代科学可视化常用
            'plasma': plt.cm.plasma,  # 高对比度
            'coolwarm': plt.cm.coolwarm,  # 冷暖色对比
            'RdBu_r': plt.cm.RdBu_r,  # 红蓝反转，高值红色
            'Blues': plt.cm.Blues,  # 蓝色渐变
            'Greens': plt.cm.Greens,  # 绿色渐变
            'Pastel1': plt.cm.Pastel1,  # 柔和颜色
            'Pastel2': plt.cm.Pastel2,  # 柔和颜色
            'Spectral': plt.cm.Spectral,  # 彩虹色
            'PuBuGn': plt.cm.PuBuGn,  # 紫蓝绿
            'Oranges': plt.cm.Oranges,  # 橙色渐变
            'Purples': plt.cm.Purples,  # 紫色渐变
            'YlGn': plt.cm.YlGn,  # 黄绿渐变
            'Pastel1_5': pastel1_5, #自定义pastel1
            'Pastel2_5': pastel2_5, #自定义pastel2（5种颜色）
            'Pastel2_10': pastel2_10,  # 自定义pastel2（10种颜色）
            'Pastel_coolwarm': create_pastel_coolwarm()
        }
        return cmap_options.get(cmap_name, plt.cm.Pastel1)

    # 自动选择文本颜色的函数
    def get_text_color(cell_value, cmap, vmin=0, vmax=1):
        """根据单元格背景颜色自动选择文本颜色"""
        if text_color == 'auto':
            # 根据单元格值计算颜色亮度
            norm_value = (cell_value - vmin) / (vmax - vmin)
            rgba = cmap(norm_value)
            # 计算亮度 (YIQ颜色空间)
            brightness = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            return 'black' if brightness < 0.5 else 'black'
        else:
            return text_color

    # 获取颜色映射
    selected_cmap = get_cmap(cmap)

    # 创建热力图
    fig, ax = plt.subplots(figsize=figsize)

    # 判断是否使用离散色彩映射（10种颜色）
    # 如果是自定义的10种颜色映射，我们使用离散的颜色边界
    if cmap in ['Pastel2_10']:
        # 创建离散颜色边界：10个区间，每个区间0.1
        from matplotlib.colors import BoundaryNorm

        # 定义边界：从0到1，步长为0.1，总共11个边界值
        bounds = np.arange(0, 1.1, 0.1)

        # n_bins = 10
        # bounds = np.linspace(vmin, vmax, n_bins + 1)

        # 创建BoundaryNorm，将数据映射到离散的颜色区间
        norm = BoundaryNorm(bounds, selected_cmap.N)

        # 对于分开显示，我们需要处理NaN值
        if row_labels_type == 'separate':
            mask = np.isnan(data_matrix)
            heatmap = sns.heatmap(data_matrix,
                                  annot=show_values,
                                  fmt='.2f' if show_values else '',
                                  cmap=selected_cmap,
                                  norm=norm,  # 使用离散的norm
                                  linewidths=0.5,
                                  linecolor='gray',
                                  mask=mask,
                                  cbar_kws={'label': 'Spearman Correlation', 'shrink': 0.8,
                                            'ticks': bounds[:-1] + 0.05,  # 设置刻度在区间中间
                                            'boundaries': bounds},  # 设置边界
                                  annot_kws={'size': 12, 'color': text_color} if show_values else None,
                                  ax=ax)
        else:
            heatmap = sns.heatmap(data_matrix,
                                  annot=show_values,
                                  fmt='.2f' if show_values else '',
                                  cmap=selected_cmap,
                                  norm=norm,  # 使用离散的norm
                                  linewidths=0.5,
                                  linecolor='gray',
                                  cbar_kws={'label': 'Spearman Correlation', 'shrink': 0.8,
                                            'ticks': bounds[:-1] + 0.05,  # 设置刻度在区间中间
                                            'boundaries': bounds},  # 设置边界
                                  annot_kws={'size': 12, 'color': text_color} if show_values else None,
                                  ax=ax)
    else:
        # 对于分开显示，我们需要处理NaN值
        if row_labels_type == 'separate':
            mask = np.isnan(data_matrix)
            heatmap = sns.heatmap(data_matrix,
                                  annot=show_values,
                                  fmt='.2f' if show_values else '',
                                  cmap=selected_cmap,
                                  center=0,
                                  # vmin=0,
                                  # vmax=1,
                                  vmin=vmin,
                                  vmax=vmax,
                                  linewidths=0.5,
                                  linecolor='gray',
                                  mask=mask,
                                  cbar_kws={'label': 'Paired T-Test Statistic', 'shrink': 0.8},
                                  annot_kws={'size': 12, 'color': text_color} if show_values else None,
                                  ax=ax)
        else:
            heatmap = sns.heatmap(data_matrix,
                                  annot=show_values,
                                  fmt='.2f' if show_values else '',
                                  cmap=selected_cmap,
                                  center=0,
                                  # vmin=0,
                                  # vmax=1,
                                  vmin=vmin,
                                  vmax=vmax,
                                  linewidths=0.5,
                                  linecolor='gray',
                                  cbar_kws={'label': 'Paired T-Test Statistic', 'shrink': 0.8},
                                  annot_kws={'size': 12, 'color': text_color} if show_values else None,
                                  ax=ax)

    # 如果使用自动文本颜色，需要单独设置每个单元格的文本颜色
    if show_values and text_color == 'auto':
        # 遍历所有文本框，根据背景色设置文本颜色
        for i, text_row in enumerate(heatmap.texts):
            # 计算文本对应的矩阵位置
            n_rows, n_cols = data_matrix.shape
            # 热力图文本是按行顺序排列的
            row = i // n_cols
            col = i % n_cols
            # 跳过被掩码的单元格
            if row_labels_type == 'separate' and np.isnan(data_matrix[row, col]):
                continue

            cell_value = data_matrix[row, col]
            # 获取文本颜色
            txt_color = get_text_color(cell_value, selected_cmap)
            text_row.set_color(txt_color)
            text_row.set_fontweight('bold')

    # 自定义标签
    ax.set_xlabel(f"{metric}", fontsize=12)# fontweight='bold'
    ax.set_ylabel('Prompt Types', fontsize=12)# fontweight='bold'

    # 设置x轴标签（模型）
    ax.set_xticks(np.arange(len(models)) + 0.5)
    ax.set_xticklabels(models_name, fontsize=12, rotation=0)# fontweight='bold',

    # 设置y轴标签（测试类型 + 语言）
    ax.set_yticks(np.arange(len(row_labels)) + 0.5)
    yticklabels = []
    for label in row_labels:
        # 为分隔行添加粗体
        if row_labels_type == 'separate' and label.endswith(')'):
            yticklabels.append(label)
        else:
            yticklabels.append(label)
    ax.set_yticklabels(yticklabels, fontsize=11, rotation=360)#, fontweight='bold'

    # 添加显著性标记（如果需要）
    if include_pvalue and show_values:
        for i in range(data_matrix.shape[0]):
            for j in range(data_matrix.shape[1]):
                # 跳过NaN值（对于分开显示模式）
                if row_labels_type == 'separate' and np.isnan(data_matrix[i, j]):
                    continue

                p_value = pvalue_matrix[i][j]
                if isinstance(p_value, (int, float)) and p_value < pvalue_threshold:
                    # 根据显著性水平添加不同数量的星号
                    if p_value < 0.001:
                        star = '***'
                    elif p_value < 0.01:
                        star = '**'
                    elif p_value < pvalue_threshold:
                        star = '*'
                    else:
                        star = ''

                    if star:
                        # 在单元格中添加星号
                        ax.text(j + 0.5, i + 0.9, star,
                                ha='center', va='center',
                                fontsize=text_size,
                                color='dimgray') #fontweight='bold'

    # # 设置标题
    # ax.set_title(title, fontsize=16, fontweight='bold', pad=20)

    cbar = heatmap.collections[0].colorbar
    cbar.set_ticks(np.linspace(vmin, vmax, 5))
    cbar.set_ticklabels([f"{x:.2f}" for x in np.linspace(vmin, vmax, 5)])
    cbar.ax.tick_params(labelsize=12)

    # 调整布局
    plt.tight_layout()

    # 保存图表
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"热力图已保存至: {save_path}")

    # 显示图表
    plt.show()

    return fig, ax

# 绘制Spearman相关系数散点图
def plot_Spearman_scatter(spearman_data_dict, title="Model Performance Comparison (Spearman Correlation)", figsize=(12, 6), show_labels=True, save_path=None, repeat=True, *, metric="Models"):

    # 提取模型名称
    models = list(spearman_data_dict.keys())

    models_name = _model_labels(models)

    # 定义语言和测试类型
    languages = ['en', 'zh', 'ca']
    test_types = ['zero_shot', 'few_shot']

    # 准备Spearman数据数组
    spearman_data_arrays = {}

    for test_type in test_types:
        for lang in languages:
            key = f"{test_type}_{lang}"
            if repeat:
                spearman_data_arrays[key] = [spearman_data_dict[model]['duplicate'][test_type][lang]['spearman'] for
                                             model in models]
            else:
                spearman_data_arrays[key] = [spearman_data_dict[model]['deduplicate'][test_type][lang]['spearman'] for
                                             model in models]

    # 设置图表
    fig, ax = plt.subplots(figsize=figsize)

    # 设置x轴位置
    x = np.arange(len(models))
    width = 0.14  # 保持与柱状图相同的宽度概念 #0.14

    # 为Spearman点定义形状和颜色
    spearman_markers = {
        'zero_shot_en': {'marker': 'o', 'color': 'none', 'edgecolor': '#E69F00', 'size': 40},
        'zero_shot_zh': {'marker': 'o', 'color': 'none', 'edgecolor': '#7A9E3A', 'size': 40},
        'zero_shot_ca': {'marker': 'o', 'color': 'none', 'edgecolor': '#3B6FA5', 'size': 40},
        'few_shot_en': {'marker': 'o', 'color': '#E69F00', 'edgecolor': 'none', 'size': 40},
        'few_shot_zh': {'marker': 'o', 'color': '#7A9E3A', 'edgecolor': 'none', 'size': 40},
        'few_shot_ca': {'marker': 'o', 'color': '#3B6FA5', 'edgecolor': 'none', 'size': 40}
    }

    # 绘制Spearman散点
    scatters = []
    for i, (test_type, lang) in enumerate([(tt, lang) for tt in test_types for lang in languages]):
        key = f"{test_type}_{lang}"
        offset = (i - 2.5) * width  # 调整位置

        # 计算实际x位置
        x_pos = x + offset

        # 获取Spearman数据和标记设置
        spearman_values = spearman_data_arrays[key]
        marker_style = spearman_markers[key]

        # 绘制浅灰色垂直线（从x轴到每个散点）
        for j in range(len(x_pos)):
            # 绘制垂直线
            ax.plot([x_pos[j], x_pos[j]], [0, spearman_values[j]],
                   color='lightgray',
                   linewidth=0.8,
                   alpha=0.5,
                   zorder=1)  # 低zorder确保在散点下方

        # 绘制散点
        scatter = ax.scatter(x_pos, spearman_values,
                             s=marker_style['size'],
                             marker=marker_style['marker'],
                             color=marker_style['color'],
                             edgecolor=marker_style['edgecolor'],
                             linewidth=1.5,
                             zorder=5,
                             label=f"{test_type.replace('_', '-').title()} ({lang})")
        scatters.append(scatter)

    # 设置y轴
    ax.set_ylabel('Spearman Correlation', fontsize=15, color='black')
    ax.tick_params(axis='y', labelcolor='black')
    ax.set_ylim(-1, 1)  # Spearman range [-1, 1]

    # 设置标题和x轴标签
    ax.set_xlabel(metric, fontsize=15)
    # ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models_name)

    ax.tick_params(axis='both', labelsize=14)  # 同时设置x和y轴刻度标签大小

    # 添加网格线
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)
    ax.axvline(x=0.5, color='gray', linewidth=1, linestyle='--', zorder=0, alpha=0.6)
    # ax.axvline(x=1.5, color='gray', linewidth=1, linestyle='--', zorder=0, alpha=0.6)
    # ax.axvline(x=2.5, color='gray', linewidth=1, linestyle='--', zorder=0, alpha=0.6)
    # ax.axvline(x=3.5, color='gray', linewidth=1, linestyle='--', zorder=0, alpha=0.6)

    # 创建图例
    legend_elements = []
    for i, (test_type, lang) in enumerate([(tt, lang) for tt in test_types for lang in languages]):
        key = f"{test_type}_{lang}"
        marker_style = spearman_markers[key]

        # 创建散点标记
        line = Line2D([0], [0], marker=marker_style['marker'], color='w',
                      markerfacecolor=marker_style['color'],
                      markeredgecolor=marker_style['edgecolor'],
                      markersize=10,
                      label=f"{test_type.replace('_', '-').title()} ({lang})")
        legend_elements.append(line)

    # # 添加图例
    # ax.legend(handles=legend_elements,
    #           loc='lower center',
    #           # bbox_to_anchor=(0.5, -0.15),
    #           ncol=6,
    #           fontsize=14,
    #           frameon=True,
    #           framealpha=0.9)

    # 调整布局，为底部图例留出空间
    plt.tight_layout(rect=[0, 0.1, 1, 1])

    # 添加数据标签
    if show_labels:
        # 获取y轴的最大值，用于计算合适的偏移量
        y_max = ax.get_ylim()[1]
        offset = y_max * 0.03

        for i, (test_type, lang) in enumerate([(tt, lang) for tt in test_types for lang in languages]):
            key = f"{test_type}_{lang}"
            marker_offset = (i - 2.5) * width
            x_pos = x + marker_offset

            for j, value in enumerate(spearman_data_arrays[key]):
                if not np.isfinite(value):
                    continue
                # 位置在散点上方
                ax.text(x_pos[j], value + offset,
                        f'{value:.2f}', ha='center', va='bottom',
                        fontsize=9, color='black') #fontweight='bold'

    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图表已保存至: {save_path}")

    # 显示图表
    plt.show()

    return fig, ax

# 可视化Wilcoxon检验结果 - 配对连线图
def visualize_wilcoxon_results(same, different, results, save_path):
    """
    可视化Wilcoxon检验结果 - 配对连线图

    参数:
        same: same组的MAE值列表
        different: different组的MAE值列表
        results: Wilcoxon检验结果字典
    """
    # 创建图形
    fig, ax = plt.subplots(1, 1, figsize=(4, 4.5))

    # 绘制配对连线
    for i in range(len(same)):
        ax.plot([1, 2], [same[i], different[i]], 'o-',
                alpha=0.6, linewidth=0.8, markersize=6, color='dimgray')

    ax.set_ylim(0, 4)  # Spearman range [-1, 1]

    # 计算均值和中位数
    same_mean = np.mean(same)
    different_mean = np.mean(different)
    same_median = np.median(same)
    different_median = np.median(different)

    # 绘制均值线
    ax.plot([1, 2], [same_mean, different_mean], 'b-o',
            linewidth=3, markersize=11, color='RoyalBlue', label='Mean')

    # 绘制中位数线
    ax.plot([1, 2], [same_median, different_median], 'b-o',
            linewidth=3, markersize=11, color='SeaGreen', label='Median')

    # 在均值点旁边添加数值标签
    # Same组均值
    ax.text(0.95, same_mean, f'{same_mean:.2f}',
            color='RoyalBlue', fontsize=14, ha='right', va='center',
            )#bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8)

    # Different组均值
    ax.text(2.05, different_mean, f'{different_mean:.2f}',
            color='RoyalBlue', fontsize=14, ha='left', va='center',
            )#bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8)

    # 在中位数点旁边添加数值标签
    # Same组中位数
    ax.text(0.95, same_median, f'{same_median:.2f}',
            color='SeaGreen', fontsize=14, ha='right', va='center',
            )#bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8)

    # Different组中位数
    ax.text(2.05, different_median, f'{different_median:.2f}',
            color='SeaGreen', fontsize=14, ha='left', va='center',
            )#bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8)

    # 在图片左上角添加统计信息
    if results and 'z_score' in results and 'p_value' in results and 'effect_size_r' in results:
        z_val = results['z_score']
        p_val = results['p_value']
        r_val = results['effect_size_r']

        # 将p值格式化为适当的形式
        if p_val < 0.001:
            p_str = "<0.001"
        elif p_val < 0.01:
            p_str = f"={p_val:.2f}"
        else:
            p_str = f"={p_val:.2f}"

        # 确定显著性标记
        if p_val < 0.001:
            sig_marker = "***"
        elif p_val < 0.01:
            sig_marker = "**"
        elif p_val < 0.05:
            sig_marker = "*"
        else:
            sig_marker = ""

        # 确定效力标记
        if r_val < 0.1:
            sig_marker1 = ""
        elif r_val < 0.3:
            sig_marker1 = "*"
        elif r_val < 0.5:
            sig_marker1 = "**"
        else:
            sig_marker1 = "***"

        # 添加统计信息文本
        stats_text = f"z: {z_val:.2f} {sig_marker}\nr: {r_val:.2f} {sig_marker1}" #{p_val:.2f}

        # 添加文本框，位置在左上角，使用相对坐标
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                fontsize=13, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7, edgecolor='lightgray'))

    # 添加图例（替代原来的文本标注）
    ax.legend(loc='upper center', bbox_to_anchor=(1.05, 1), ncol=2, frameon=True, framealpha=0.9)

    # 添加网格
    ax.grid(True, alpha=0.3, linestyle='--')

    # 设置x轴
    ax.set_xlim(0.5, 2.5)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(['Same', 'Different'], fontsize=14)
    ax.set_xlabel('Familiarity', fontsize=14)

    # 设置y轴
    ax.set_ylabel('Mean Absolute Error', fontsize=14)
    ax.tick_params(axis='y', labelsize=13)

    # 添加网格
    ax.grid(True, alpha=0.3, linestyle='--')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图表已保存至: {save_path}")

    # 调整布局
    plt.tight_layout()
    plt.show()

    return fig, ax

# 可视化Wilcoxon检验结果 - 配对连线图 (for DeepSeek + GPT)
def visualize_DepSeek_GPT_MAE_results(same, different, save_path):

    # 创建图形
    fig, ax = plt.subplots(1, 1, figsize=(4, 4))

    # 绘制配对连线
    for i in range(len(same)):
        ax.plot([1, 2], [same[i], different[i]], 'o-',
                alpha=0.6, linewidth=0.8, markersize=6, color='dimgray')

    ax.set_ylim(0, 3.5)

    # 计算均值和中位数
    same_mean = np.mean(same)
    different_mean = np.mean(different)
    same_median = np.median(same)
    different_median = np.median(different)

    # 绘制均值线
    ax.plot([1, 2], [same_mean, different_mean], 'b-o',
            linewidth=3, markersize=11, color='RoyalBlue', label='Mean')

    # 绘制中位数线
    ax.plot([1, 2], [same_median, different_median], 'b-o',
            linewidth=3, markersize=11, color='SeaGreen', label='Median')

    # 在均值点旁边添加数值标签
    # Same组均值
    ax.text(0.95, same_mean, f'{same_mean:.2f}',
            color='RoyalBlue', fontsize=14, ha='right', va='center',
            )#bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8)

    # Different组均值
    ax.text(2.05, different_mean, f'{different_mean:.2f}',
            color='RoyalBlue', fontsize=14, ha='left', va='center',
            )#bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8)

    # 在中位数点旁边添加数值标签
    # Same组中位数
    ax.text(0.95, same_median, f'{same_median:.2f}',
            color='SeaGreen', fontsize=14, ha='right', va='center',
            )#bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8)

    # Different组中位数
    ax.text(2.05, different_median, f'{different_median:.2f}',
            color='SeaGreen', fontsize=14, ha='left', va='center',
            )#bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8)

    # 添加网格
    ax.grid(True, alpha=0.3, linestyle='--')

    # 设置x轴
    ax.set_xlim(0.5, 2.5)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(['Same', 'Different'], fontsize=14)
    ax.set_xlabel('AoA', fontsize=14)

    # 设置y轴
    ax.set_ylabel('Mean Absolute Error', fontsize=14)
    ax.tick_params(axis='y', labelsize=13)

    # 添加网格
    ax.grid(True, alpha=0.3, linestyle='--')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图表已保存至: {save_path}")

    # 调整布局
    plt.tight_layout()
    plt.show()

    return fig, ax

# 绘制model RDM图
def plot_performance_panels(scores, models, tasks, conditions, savepath=None, *,
                            metrics=("mae", "spearman"), show=True):
    """Draw paper-style MAE bars and Spearman dots with a shared condition legend."""
    colors = {"en": "#E69F00", "zh": "#7A9E3A", "ca": "#3B6FA5"}
    task_labels = {
        "AoA": "AoA", "familiarity": "Familiarity",
        "concreteness": "Concreteness", "imageability": "Imageability",
    }
    metric_labels = {"mae": "Mean Absolute Error", "spearman": "Spearman Correlation"}
    models, tasks, conditions, metrics = map(tuple, (models, tasks, conditions, metrics))
    if not all((models, tasks, conditions, metrics)):
        raise ValueError("Select at least one model, task, prompt condition and metric.")
    panel_width = max(3.3, 1.35 * len(models))
    fig, axes = plt.subplots(
        len(metrics), len(tasks), figsize=(panel_width * len(tasks), 2.9 * len(metrics) + 0.45),
        squeeze=False,
    )
    x = np.arange(len(models))
    labels_x = _model_labels(models)
    width = min(0.24, 0.84 / len(conditions))
    handles = []
    labels = []
    for mode, prompt_type in conditions:
        color = colors[prompt_type]
        fill = "none" if mode == "zero" else color
        bar = patches.Patch(facecolor=fill, edgecolor=color)
        dot = Line2D([], [], marker="o", linestyle="none", markerfacecolor=fill,
                     markeredgecolor=color, markersize=5)
        handles.append((bar, dot) if len(metrics) == 2 else bar if metrics[0] == "mae" else dot)
        labels.append(f"{mode.title()}-Shot ({prompt_type})")

    for row, metric in enumerate(metrics):
        row_values = [
            score.get(metric, np.nan)
            for task in tasks for model in models for mode, prompt in conditions
            if (score := scores.get((task, model, mode, prompt))) is not None
        ]
        row_values = [value for value in row_values if np.isfinite(value)]
        ymax = max(4, int(np.ceil(max(row_values, default=0)))) if metric == "mae" else 1
        ymin = -1 if metric == "spearman" and min(row_values, default=0) < 0 else 0
        for column, task in enumerate(tasks):
            ax = axes[row, column]
            for index, (mode, prompt_type) in enumerate(conditions):
                heights = np.array([
                    scores.get((task, model, mode, prompt_type), {}).get(metric, np.nan)
                    for model in models
                ])
                color = colors[prompt_type]
                fill = "none" if mode == "zero" else color
                positions = x + (index - (len(conditions) - 1) / 2) * width
                present = np.isfinite(heights)
                if metric == "mae":
                    ax.bar(positions[present], heights[present], width * 0.93,
                           facecolor=fill, edgecolor=color, linewidth=0.9, zorder=3)
                else:
                    ax.vlines(positions[present], 0, heights[present],
                              color="lightgray", linewidth=0.6, zorder=2)
                    ax.scatter(positions[present], heights[present], s=21, facecolors=fill,
                               edgecolors=color, linewidths=1.0, zorder=3)
            if metric == "mae":
                ax.set(ylim=(0, ymax), yticks=range(ymax + 1))
            else:
                ax.set(ylim=(ymin, 1), yticks=np.arange(ymin, 1.01, 0.25 if ymin == 0 else 0.5))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            for boundary in x[:-1] + 0.5:
                ax.axvline(boundary, color="0.65", linestyle="--", linewidth=0.8)
            ax.grid(axis="y", linestyle="--", color="0.82", linewidth=0.75)
            ax.set_xlim(-0.5, len(models) - 0.5)
            ax.set_xticks(x, labels_x)
            ax.set_xlabel(task_labels[task])
            ax.set_ylabel(metric_labels[metric])
    fig.legend(handles, labels, loc="upper center", ncol=min(6, len(labels)),
               handler_map={tuple: HandlerTuple(ndivide=None)}, frameon=True, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_aoa_comparison(scores, savepath=None, *, show=True, task="AoA"):
    """Draw one metric's two character varieties in the main table's model order."""
    models = _MAIN_COMPARISON_MODELS
    varieties = {"simple": "Mandarin Simplified Characters",
                 "traditional": "Cantonese Traditional Characters"}
    colors = {"en": "#E69F00", "zh": "#7A9E3A", "ca": "#3B6FA5"}
    conditions = [(mode, prompt) for mode in ("zero", "few") for prompt in colors]
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.7), sharex="col", sharey="col")
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.10, top=0.875,
                        hspace=0.33, wspace=0.24)
    x = np.arange(len(models))
    width = 0.14
    handles = []
    labels = []
    for mode, prompt in conditions:
        color = colors[prompt]
        fill = "none" if mode == "zero" else color
        handles.append((patches.Patch(facecolor=fill, edgecolor=color),
                        Line2D([], [], marker="o", linestyle="none", markerfacecolor=fill,
                               markeredgecolor=color, markersize=5)))
        labels.append(f"{mode.title()}-Shot ({prompt})")
    for row, (language, title) in enumerate(varieties.items()):
        left, right = axes[row]
        for index, (mode, prompt) in enumerate(conditions):
            values = [scores[language][task, model, mode, prompt] for model in models]
            positions = x + (index - 2.5) * width
            color = colors[prompt]
            fill = "none" if mode == "zero" else color
            left.bar(positions, [v["mae"] for v in values], width * 0.93,
                     facecolor=fill, edgecolor=color, linewidth=0.9, zorder=3)
            correlations = [v["spearman"] for v in values]
            right.vlines(positions, 0, correlations, color="lightgray", linewidth=0.6, zorder=2)
            right.scatter(positions, correlations, s=21,
                          facecolors=fill, edgecolors=color, linewidths=1, zorder=3)
        left.set_ylabel("Mean Absolute Error")
        right.set_ylabel("Spearman’s ρ")
        for ax in (left, right):
            ax.set_xlim(-0.5, len(models) - 0.5)
            ax.grid(axis="y", linestyle="--", color="0.84", linewidth=0.65)
            for boundary in x[:-1] + 0.5:
                ax.axvline(boundary, color="0.65", linestyle="--", linewidth=0.8)
        fig.text(0.52, left.get_position().y1 + 0.02, title, ha="center",
                 va="bottom", fontproperties=left.yaxis.label.get_fontproperties())
    axes[0, 0].set(ylim=(0, 3), yticks=np.arange(0, 3.01, 0.5))
    axes[0, 1].set(ylim=(0, 1), yticks=np.arange(0, 1.01, 0.2))
    for ax in axes[1]:
        ax.set_xticks(x, _model_labels(models))
    fig.legend(handles, labels, loc="upper center", ncol=6,
               handler_map={tuple: HandlerTuple(ndivide=None)}, frameon=True, fontsize=9)
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def read_performance_summary(path, language, models, tasks, conditions, metrics, *, repeat=True):
    """Read the legacy MAE/Spearman summary, using its positional model order."""
    section = {"simple": "Mandarin", "traditional": "Cantonese"}[language]
    layer = "duplicate" if repeat or language == "traditional" else "deduplicate"
    scores = {}
    with pd.ExcelFile(path) as workbook:
        for metric in metrics:
            paired = metric == "spearman"
            sheet = workbook.parse("Spearman" if paired else "MAE", header=None)
            for task in tasks:
                table = _read_experiment_excel(sheet, section, task, models, paired=paired)
                for model in models:
                    for mode, prompt in conditions:
                        value = table[model][layer][f"{mode}_shot"][prompt]
                        scores.setdefault((task, model, mode, prompt), {})[metric] = (
                            value["spearman"] if paired else value
                        )
    return scores


_MATRIX_LABELS = ("AoA", "FAM", "CON", "IMA")
_RDM_PROMPTS = (
    "Zero-Shot (en)", "Zero-Shot (zh)", "Zero-Shot (ca)",
    "Few-Shot (en)", "Few-Shot (zh)", "Few-Shot (ca)",
)


def create_pastel_coolwarm(*, diverging=False):
    """Use the final notebook palette for distances, with a diverging correlation option."""
    warm = [(0.95, 0.92, 0.90), (0.95, 0.80, 0.70), (0.85, 0.60, 0.40)]
    neutral = (0.96, 0.96, 0.96)
    colors = [neutral, *warm]
    if diverging:
        cool = [(0.40, 0.60, 0.85), (0.70, 0.80, 0.95), (0.90, 0.92, 0.95)]
        colors = [*cool, *colors]
    return LinearSegmentedColormap.from_list("pastel_coolwarm", colors, N=256)


def _plot_norm_matrices(model_names, matrices, savepath, figsize, *, distance, show):
    names = list(model_names)
    matrices = [np.asarray(matrix, dtype=float) for matrix in matrices]
    if not names or len(names) != len(matrices):
        raise ValueError("Provide one matrix per model name.")
    if any(matrix.shape != (4, 4) for matrix in matrices):
        raise ValueError("Each matrix must be 4 x 4 in AoA, FAM, CON, IMA order.")

    columns = min(6, len(names))
    rows = (len(names) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=figsize, squeeze=False, layout="constrained")
    used_axes = []
    lower = np.tril(np.ones((4, 4), dtype=bool), k=-1)
    for index, (name, matrix) in enumerate(zip(names, matrices)):
        ax = axes.flat[index]
        used_axes.append(ax)
        values = matrix.copy()
        np.fill_diagonal(values, 0 if distance else 1)
        visible = np.ma.masked_where(lower | ~np.isfinite(values), values)
        image = ax.imshow(
            visible, cmap=create_pastel_coolwarm(diverging=not distance),
            vmin=0 if distance else -1, vmax=2 if distance else 1,
        )
        ax.set_title(model_display_name(name), pad=12)
        ax.set_xticks(range(4), _MATRIX_LABELS)
        ax.set_yticks(range(4), _MATRIX_LABELS, rotation=90, va="center")
        ax.set_xticks(np.arange(-0.5, 4), minor=True)
        ax.set_yticks(np.arange(-0.5, 4), minor=True)
        ax.grid(which="minor", color="grey", linewidth=0.5)
        ax.tick_params(which="minor", bottom=False, left=False)
        for row, column in zip(*np.triu_indices(4)):
            if not visible.mask[row, column]:
                ax.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center")

    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    colorbar = fig.colorbar(image, ax=used_axes, shrink=0.72)
    colorbar.set_label("Dissimilarity (1 - r)" if distance else "Correlation (r)")
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def visualize_correlations(model_names, correlation_matrices, savepath=None, figsize=(20, 10), *, show=True):
    """Plot a grid of 4 x 4 correlation matrices."""
    return _plot_norm_matrices(
        model_names, correlation_matrices, savepath, figsize, distance=False, show=show
    )


def visualize_single_correlation(corr_matrix, model_name, savepath=None, figsize=(8, 6), *, show=True):
    """Plot a single 4 x 4 correlation matrix."""
    return visualize_correlations([model_name], [corr_matrix], savepath, figsize, show=show)


def visualize_rdms(model_names, correlation_matrices, savepath=None, figsize=(20, 10), *, show=True):
    """Plot a grid of precomputed 4 x 4 dissimilarity matrices (1 - correlation)."""
    return _plot_norm_matrices(
        model_names, correlation_matrices, savepath, figsize, distance=True, show=show
    )


def visualize_single_rdm(corr_matrix, model_name, savepath=None, figsize=(8, 6), *, show=True):
    """Plot a single precomputed 4 x 4 dissimilarity matrix."""
    return visualize_rdms([model_name], [corr_matrix], savepath, figsize, show=show)


def plot_rdm_spearman_comparison(
    data, savepath=None, *, conditions=_RDM_PROMPTS, alpha=0.05, figsize=None, show=True,
):
    """Plot RDM Spearman results grouped by model and language.

    Each data[model][language] holds a "spearman" sequence and optionally a
    "p_value" sequence, in the order of conditions.
    """
    conditions = tuple(conditions)
    if not data or not conditions:
        raise ValueError("Provide at least one model and prompt condition.")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1].")

    x = np.arange(len(conditions))
    columns = min(2, len(data))
    rows = (len(data) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=figsize or (9 * columns, 5 * rows),
        squeeze=False, layout="constrained",
    )
    markers = {"Cantonese": ("RoyalBlue", "o", "-"), "Mandarin": ("SeaGreen", "s", "--")}
    for ax, (model, languages) in zip(axes.flat, data.items()):
        for index, (language, entries) in enumerate(languages.items()):
            scores = np.array([_excel_number(value) for value in entries["spearman"]])
            p_values = np.array([
                _excel_number(value)
                for value in entries.get("p_value", [np.nan] * len(conditions))
            ])
            if scores.shape != x.shape or p_values.shape != x.shape:
                raise ValueError(f"Score and p-value counts must match conditions for {model}/{language}.")
            color, marker, linestyle = markers.get(language, (f"C{index % 10}", "o", "-"))
            ax.plot(
                x, scores, color=color, marker=marker, linestyle=linestyle,
                markerfacecolor="white", linewidth=2, label=language,
            )
            offset = -14 if index == 0 else 10
            for position, score, p_value in zip(x, scores, p_values):
                if not np.isfinite(score):
                    continue
                label = f"{score:.2f}"
                if 0 <= p_value < alpha:
                    label += "*"
                ax.annotate(label, (position, score), xytext=(0, offset),
                            textcoords="offset points", ha="center", color=color)
        ax.set_title(model_display_name(model))
        ax.set_xlabel("Prompt Types")
        ax.set_ylabel("Spearman Correlation")
        ax.set_xticks(x, conditions, rotation=10)
        ax.set_ylim(-1.12, 1.12)
        ax.axhline(0, color="black", linewidth=1)
        ax.grid(linestyle="--", alpha=0.5)
        ax.legend(loc="lower left")
    for ax in list(axes.flat)[len(data):]:
        ax.set_visible(False)
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def read_comparison_scores(path, tasks):
    tasks = (tasks,) if isinstance(tasks, str) else tuple(tasks)
    varieties = {"Mandarin simplified": "simple", "Cantonese traditional": "traditional"}
    modes = {"Zero-shot": "zero", "Few-shot": "few"}
    scores = {language: {} for language in varieties.values()}
    sheets = pd.read_excel(path, sheet_name=list(_MAIN_COMPARISON_MODELS))
    for model, sheet in sheets.items():
        rows = sheet.loc[sheet["Variable"].isin(tasks)]
        if len(rows) != 12 * len(tasks) or not rows["N"].eq(2339).all():
            raise ValueError(f"{model}: expected 12 conditions per task with 2,339 observations each.")
        for row in rows.to_dict("records"):
            language = varieties[row["Character set"]]
            key = row["Variable"], model, modes[row["Mode"]], row["Prompt language"]
            values = {"mae": row["MAE"], "spearman": row["Spearman rho"]}
            if key in scores[language] or not np.isfinite(list(values.values())).all():
                raise ValueError(f"Duplicate or invalid statistics for {language}/{key}.")
            scores[language][key] = values
    return scores


def plot_refined_comparison(scores, task):
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelweight": "normal"}):
        fig = plot_aoa_comparison(scores, show=False, task=task)
        fig.subplots_adjust(wspace=0.16)
        for ax in fig.axes:
            ax.tick_params(axis="both", labelsize=9, color="#555555", width=0.65, length=3)
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            ax.grid(axis="y", linestyle="-", color="#E5E8EB", linewidth=0.55)
            for spine in ax.spines.values():
                spine.set(color="#565D63", linewidth=0.7)
            for separator in ax.lines:
                separator.set(color="#A3AAB1", linewidth=0.7, linestyle=(0, (3, 3)))
            for artist in ax.collections:
                if isinstance(artist, LineCollection):
                    artist.set(color="#DDE1E5", linewidth=0.5)
                elif isinstance(artist, PathCollection):
                    artist.set_linewidth(1.15)
            for bar in ax.patches:
                bar.set_linewidth(1.05)
        for ax in fig.axes[:2]:
            ax.tick_params(axis="x", bottom=True, labelbottom=False)
        for ax in fig.axes[1::2]:
            ax.yaxis.labelpad = 3

        for title, left, right in zip(fig.texts, fig.axes[::2], fig.axes[1::2], strict=True):
            title.set_x((left.get_position().x0 + right.get_position().x1) / 2)
        frame = fig.legends[0].get_frame()
        frame.set(edgecolor="#D2D7DC", linewidth=0.65, alpha=1)
    return fig


def main(argv=None, *, default_task=None):
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Draw comparison figures for the six main models.")
    parser.add_argument("--statistics", type=Path, default=Path("results/statistics.xlsx"))
    parser.add_argument("--task", choices=_MAIN_COMPARISON_TASKS, default=default_task)
    parser.add_argument("--refined", action="store_true", help="Export refined PNG and vector PDF figures.")
    parser.add_argument("--output-dir", type=Path, default=Path("figures/experiment1"))
    parser.add_argument("--output", type=Path, help="Output path for one standard figure (AoA by default).")
    args = parser.parse_args(argv)
    if args.refined and args.output:
        parser.error("--refined uses --output-dir for the PNG and PDF pair.")
    tasks = (args.task or "AoA",) if args.task or args.output else _MAIN_COMPARISON_TASKS
    scores = read_comparison_scores(args.statistics, tasks)

    for task in tasks:
        if args.refined:
            fig = plot_refined_comparison(scores, task)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            with mpl.rc_context({"pdf.fonttype": 42}):
                for extension in ("png", "pdf"):
                    output = args.output_dir / f"{task.lower()}_comparison_refined.{extension}"
                    fig.savefig(output, dpi=300, bbox_inches="tight")
                    print(output)
        else:
            output = args.output or args.output_dir / f"{task.lower()}_comparison.png"
            output.parent.mkdir(parents=True, exist_ok=True)
            fig = plot_aoa_comparison(scores, output, show=False, task=task)
            print(output)
        plt.close(fig)


if __name__ == "__main__":
    main()
