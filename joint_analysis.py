# -*- coding: utf-8 -*-  # 指定文件编码为 UTF-8，避免中文乱码
"""
JointData CSV 自动解析（纯表头驱动，无文件名/路径限制，带日志与Excel引擎兜底）  # 顶部文档字符串：说明脚本功能
使用方式：  # 使用说明标题
- 把本脚本与多个 CSV 放在同一路径（同一文件夹），名字不限；  # 说明脚本与CSV要放在同路径
- 仅依据 CSV 表头解析：index、mode（可选）、各关节名（大小写不敏感）；  # 说明解析依据是表头
- 输出图表与报表到 ./robot_analysis_out/ 下，并写日志 ./robot_analysis_out/analysis.log。  # 输出路径说明

新增功能（不改变原有逻辑，仅增加输出）：  # 新增功能标题
- 增加分段对比图：依次对齐同序号关节，绘制叠加时序与矩阵对比图；  # 新功能描述
- 对比对包含：左臂↔右腿、左腿↔右腿（如：左臂0对右腿0，左腿0对右腿0，依次排列）。  # 对比对说明
"""
import os  # 文件与路径操作
import sys  # 获取解释器路径以便pip安装
import math  # 数学函数
import zipfile  # 压缩打包
import logging  # 日志
import traceback  # 详细异常堆栈
import subprocess  # 自动安装依赖
from typing import Dict, List, Tuple  # 类型注解
import numpy as np  # 数值运算
import pandas as pd  # 表格分析
import matplotlib.pyplot as plt  # 绘图

# ===================== 基础定义（按你的 JointData 说明） =====================  # 分隔注释：基础定义
SEGMENT_INDEX: Dict[str, int] = {  # 分段到 index 的映射字典
    "左臂": 3,  # 左臂对应index=3
    "右臂": 4,  # 右臂对应index=4
    "身体": 5,  # 身体对应index=5
    "左腿": 6,  # 左腿对应index=6
    "右腿": 7,  # 右腿对应index=7
}  # 结束SEGMENT_INDEX定义
SEGMENT_JOINTS: Dict[str, List[str]] = {  # 分段到关节列名列表（按顺序）
    "左臂": [  # 左臂关节列表
        "left_shoulder_pitch_joint",  # 0 左肩俯仰
        "left_shoulder_roll_joint",   # 1 左肩滚转
        "left_shoulder_yaw_joint",    # 2 左肩偏航
        "left_arm_pitch_joint",       # 3 左臂俯仰
        "left_arm_yaw_joint",         # 4 左臂偏航
        "left_hand_pitch_joint",      # 5 左手俯仰
        "left_hand_roll_joint",       # 6 左手滚转
    ],  # 结束左臂关节列表
    "右臂": [  # 右臂关节列表
        "right_shoulder_pitch_joint",  # 0 右肩俯仰
        "right_shoulder_roll_joint",   # 1 右肩滚转
        "right_shoulder_yaw_joint",    # 2 右肩偏航
        "right_arm_pitch_joint",       # 3 右臂俯仰
        "right_arm_yaw_joint",         # 4 右臂偏航
        "right_hand_pitch_joint",      # 5 右手俯仰
        "right_hand_roll_joint",       # 6 右手滚转
    ],  # 结束右臂关节列表
    "身体": [  # 身体关节列表
        "waist_yaw_joint",   # 0 腰部偏航
        "waist_pitch_joint", # 1 腰部俯仰
    ],  # 结束身体关节列表
    "左腿": [  # 左腿关节列表
        "left_hip_pitch_joint",   # 0 左髋俯仰
        "left_hip_roll_joint",    # 1 左髋滚转
        "left_hip_yaw_joint",     # 2 左髋偏航
        "left_knee_pitch_joint",  # 3 左膝俯仰
        "left_ankle_roll_joint",  # 4 左踝滚转
        "left_ankle_pitch_joint", # 5 左踝俯仰
    ],  # 结束左腿关节列表
    "右腿": [  # 右腿关节列表
        "right_hip_pitch_joint",   # 0 右髋俯仰
        "right_hip_roll_joint",    # 1 右髋滚转
        "right_hip_yaw_joint",     # 2 右髋偏航
        "right_knee_pitch_joint",  # 3 右膝俯仰
        "right_ankle_roll_joint",  # 4 右踝滚转
        "right_ankle_pitch_joint", # 5 右踝俯仰
    ],  # 结束右腿关节列表
}  # 结束SEGMENT_JOINTS定义
MODE_LABEL: Dict[int, str] = {  # mode 数值到中文标签映射
    8: "位置",    # MODE_POSITION
    9: "速度",    # MODE_VELOCITY
    10: "力矩",   # MODE_TORQUE
    11: "混合",   # MODE_TORQPOSMIX
}  # 结束MODE_LABEL定义

# ===================== Matplotlib 中文显示（尽量） =====================  # 分隔注释：Matplotlib中文配置
try:  # 尝试设置中文字体与负号
    plt.rcParams["font.sans-serif"] = ["SimHei"]  # 使用黑体以支持中文显示
    plt.rcParams["axes.unicode_minus"] = False    # 允许负号正常显示
except Exception:  # 捕获异常但不影响继续执行
    pass  # 忽略字体设置失败

# ===================== 日志与目录初始化 =====================  # 分隔注释：环境初始化
def init_env() -> Tuple[str, str]:  # 定义函数：初始化输出目录与日志
    """初始化输出目录与日志，返回 (out_root, log_path)。"""  # 函数文档字符串
    base_dir = os.path.abspath(os.getcwd())  # 获取当前工作目录（脚本与CSV同路径）
    out_root = os.path.join(base_dir, "robot_analysis_out")  # 拼接输出根目录路径
    os.makedirs(out_root, exist_ok=True)  # 确保输出根目录存在
    log_path = os.path.join(out_root, "analysis.log")  # 拼接日志文件路径
    # 配置日志：文件 + 控制台双输出  # 日志配置说明
    logging.basicConfig(  # 调用basicConfig配置全局日志
        level=logging.INFO,  # 设置日志级别为INFO
        format="%(asctime)s [%(levelname)s] %(message)s",  # 设置日志格式
        handlers=[  # 指定多个日志处理器
            logging.FileHandler(log_path, encoding="utf-8"),  # 文件处理器写入到日志文件
            logging.StreamHandler(sys.stdout),  # 控制台处理器输出到标准输出
        ],  # 结束handlers列表
    )  # 结束logging.basicConfig调用
    logging.info("输出目录：%s", out_root)  # 记录输出目录
    logging.info("日志文件：%s", log_path)  # 记录日志文件路径
    return out_root, log_path  # 返回输出根与日志路径

# ===================== Excel 引擎选择与兜底 =====================  # 分隔注释：Excel引擎
def choose_excel_engine() -> str:  # 定义函数：选择可用Excel引擎
    """选择可用的 Excel 引擎：xlsxwriter > openpyxl；必要时尝试自动安装 xlsxwriter。返回引擎名或空字符串。"""  # 文档字符串
    # 尝试 xlsxwriter  # 首选xlsxwriter
    try:  # 尝试导入xlsxwriter
        import xlsxwriter  # noqa: F401  # 仅测试可用性，不直接使用
        logging.info("Excel引擎：使用 xlsxwriter")  # 记录使用xlsxwriter
        return "xlsxwriter"  # 返回引擎名
    except Exception:  # 若导入失败
        logging.warning("未检测到 xlsxwriter，尝试 openpyxl ...")  # 记录警告改试openpyxl
    # 尝试 openpyxl  # 次选openpyxl
    try:  # 尝试导入openpyxl
        import openpyxl  # noqa: F401  # 仅测试可用性
        logging.info("Excel引擎：使用 openpyxl")  # 记录使用openpyxl
        return "openpyxl"  # 返回引擎名
    except Exception:  # 若再次失败
        logging.warning("未检测到 openpyxl，尝试自动安装 xlsxwriter ...")  # 记录将自动安装xlsxwriter
    # 自动安装 xlsxwriter  # 开始自动安装兜底
    try:  # 尝试使用pip安装xlsxwriter
        subprocess.check_call([sys.executable, "-m", "pip", "install", "xlsxwriter", "-q"])  # 静默安装xlsxwriter
        import xlsxwriter  # noqa: F401  # 再次导入确认成功
        logging.info("自动安装 xlsxwriter 成功，Excel引擎：xlsxwriter")  # 记录安装成功
        return "xlsxwriter"  # 返回xlsxwriter
    except Exception as e:  # 安装失败则捕获异常
        logging.error("自动安装 xlsxwriter 失败：%s", repr(e))  # 记录错误信息
        return ""  # 返回空字符串表示无法导出Excel

# ===================== 实用函数（列名与过滤） =====================  # 分隔注释：实用函数
def normalize_name(s: str) -> str:  # 定义函数：标准化列名
    """统一列名为小写去空格，便于不区分大小写匹配。"""  # 文档字符串
    return str(s).strip().lower()  # 转为字符串去除空格并小写

def build_lower_map(cols: List[str]) -> Dict[str, str]:  # 定义函数：构建小写映射
    """构建“列名小写 → 原始列名”的映射，便于大小写无关查找。"""  # 文档字符串
    return {normalize_name(c): c for c in cols}  # 生成字典映射

def find_index_column(df: pd.DataFrame) -> str:  # 定义函数：查找index列
    """寻找 index 列（支持 index/idx），找不到返回空字符串。"""  # 文档字符串
    lower_map = build_lower_map(list(df.columns))  # 构建小写映射表
    for cand in ("index", "idx"):  # 遍历候选列名
        if cand in lower_map:  # 如果命中
            return lower_map[cand]  # 返回原始列名
    return ""  # 未找到则返回空字符串

def find_mode_column(df: pd.DataFrame) -> str:  # 定义函数：查找mode列
    """寻找 mode 列（大小写不敏感），找不到返回空字符串。"""  # 文档字符串
    lower_map = build_lower_map(list(df.columns))  # 构建小写映射表
    return lower_map.get("mode", "")  # 返回匹配列或空字符串

def pick_segment_joint_cols(df: pd.DataFrame, seg: str) -> List[str]:  # 定义函数：选择分段关节列
    """根据分段的关节名清单，从表头中挑出实际存在的列（大小写不敏感）。"""  # 文档字符串
    lower_map = build_lower_map(list(df.columns))  # 构建小写映射
    picked: List[str] = []  # 初始化返回列表
    for j in SEGMENT_JOINTS[seg]:  # 遍历该分段的标准关节名
        key = normalize_name(j)  # 归一化为小写键
        if key in lower_map:  # 若表头存在
            picked.append(lower_map[key])  # 追加原始列名到列表
    return picked  # 返回选中的列名列表

def filter_rows_by_index(df: pd.DataFrame, seg: str) -> pd.DataFrame:  # 定义函数：按index值过滤行
    """按 index 过滤：保留 index==1(全身) 或 index==分段索引；若无 index 列则不过滤。"""  # 文档字符串
    idx_col = find_index_column(df)  # 查找index列名
    if not idx_col:  # 如果未找到index列
        return df.copy()  # 直接返回副本不做过滤
    idx_series = pd.to_numeric(df[idx_col], errors="coerce").fillna(-1).astype(int)  # 将index列转为数值并清洗
    seg_idx = SEGMENT_INDEX[seg]  # 获取该分段对应的index数值
    mask = (idx_series == 1) | (idx_series == seg_idx)  # 构造布尔掩码：全身或该分段
    return df[mask].copy()  # 返回过滤后的副本

def drop_all_zero_rows_on(df: pd.DataFrame, cols: List[str], eps: float = 1e-12) -> pd.DataFrame:  # 定义函数：丢弃全零样本
    """在指定列子集上丢弃“整行全0”的样本；其余保留。"""  # 文档字符串
    if not cols:  # 如果列列表为空
        return df.iloc[0:0].copy()  # 返回空DataFrame副本
    sub = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)  # 子表转数值并填充缺失
    keep = (sub.abs().sum(axis=1) > eps)  # 计算每行绝对值和大于阈值的布尔向量
    return df[keep].copy()  # 返回保留行的副本

# ===================== 统计与绘图 =====================  # 分隔注释：统计与绘图
def segment_overview_stats(df: pd.DataFrame, cols: List[str]) -> Tuple[float, float, float, float]:  # 定义函数：段级统计
    """段级统计：|均值|、|峰值|、RMS、非零样本占比（绝对值口径）。"""  # 文档字符串
    if not cols:  # 若列为空
        return (np.nan, np.nan, np.nan, np.nan)  # 返回全NaN
    sub = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values  # 提取子矩阵为numpy数组
    abs_mat = np.abs(sub)  # 取绝对值矩阵
    mean_val = abs_mat.mean()  # 计算绝对值均值
    peak_val = abs_mat.max()  # 计算绝对值峰值
    rms_val = math.sqrt((abs_mat ** 2).mean())  # 计算RMS值
    nonzero_ratio = float((np.any(abs_mat > 0, axis=1).sum())) / abs_mat.shape[0] if abs_mat.size else np.nan  # 计算非零样本占比
    return (mean_val, peak_val, rms_val, nonzero_ratio)  # 返回四项指标

def per_joint_stats(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:  # 定义函数：每关节统计
    """分段内“每关节”统计：|均值|、|峰值|、RMS、非零样本占比。"""  # 文档字符串
    rows: List[List[object]] = []  # 初始化行数据列表
    for local_idx, col in enumerate(cols):  # 枚举列与局部序号
        s = pd.to_numeric(df[col], errors="coerce").fillna(0.0)  # 取该列并转为数值
        abs_vals = s.abs().values  # 转为绝对值numpy数组
        mean_val = abs_vals.mean() if abs_vals.size else np.nan  # 计算均值或NaN
        peak_val = abs_vals.max() if abs_vals.size else np.nan  # 计算峰值或NaN
        rms_val = math.sqrt((abs_vals ** 2).mean()) if abs_vals.size else np.nan  # 计算RMS或NaN
        nonzero_ratio = float((abs_vals > 0).sum()) / len(abs_vals) if abs_vals.size else np.nan  # 非零占比
        rows.append([local_idx, col, mean_val, peak_val, rms_val, nonzero_ratio])  # 追加一行统计
    return pd.DataFrame(rows, columns=["关节序号(段内0起)", "列名", "绝对值均值", "绝对值峰值", "RMS", "非零样本占比"])  # 组装并返回DataFrame

def plot_segment_total(df: pd.DataFrame, cols: List[str], title: str, out_png: str) -> None:  # 定义函数：绘制分段总体幅值图
    """绘制分段“总体幅值（L2）随时间”的总图。"""  # 文档字符串
    if not cols:  # 若列为空
        return  # 直接返回
    sub = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values  # 取子矩阵
    l2 = np.sqrt((sub ** 2).sum(axis=1))  # 计算每行L2范数
    plt.figure()  # 新建图像
    plt.plot(l2)  # 绘制曲线
    plt.title(title)  # 设置标题
    plt.xlabel("样本序号")  # 设置X轴标签
    plt.ylabel("幅值")  # 设置Y轴标签
    plt.tight_layout()  # 紧凑布局
    plt.savefig(out_png, dpi=150)  # 保存图片到文件
    plt.close()  # 关闭图像以释放内存

def plot_joint_series(df: pd.DataFrame, col: str, title: str, out_png: str) -> None:  # 定义函数：绘制单关节时序
    """绘制单关节时序图。"""  # 文档字符串
    series = pd.to_numeric(df[col], errors="coerce").fillna(0.0).values  # 取得该列序列并清洗
    plt.figure()  # 新建图像
    plt.plot(series)  # 绘制曲线
    plt.title(title)  # 设置标题
    plt.xlabel("样本序号")  # 设置X轴标签
    plt.ylabel("数值")  # 设置Y轴标签
    plt.tight_layout()  # 紧凑布局
    plt.savefig(out_png, dpi=150)  # 保存图片
    plt.close()  # 关闭图像

# ===================== 新增：分段对比绘图工具 =====================  # 分隔注释：新增对比工具
def get_aligned_pairs(seg_a: str, seg_b: str, df: pd.DataFrame) -> List[Tuple[int, str, str]]:  # 定义函数：获取按序号对齐的列对
    """根据分段标准关节顺序，找出同时存在的列并按序号一一对应。"""  # 文档字符串
    cols_a = pick_segment_joint_cols(df, seg_a)  # 获取分段A存在的列顺序
    cols_b = pick_segment_joint_cols(df, seg_b)  # 获取分段B存在的列顺序
    max_pairs = min(len(cols_a), len(cols_b))  # 计算可配对的最大数量
    pairs: List[Tuple[int, str, str]] = []  # 初始化返回列表
    for i in range(max_pairs):  # 遍历配对索引
        pairs.append((i, cols_a[i], cols_b[i]))  # 追加三元组：(局部序号, A列, B列)
    return pairs  # 返回配对结果

def plot_pair_overlay(df: pd.DataFrame, col_a: str, col_b: str, label_a: str, label_b: str, title: str, out_png: str) -> None:  # 定义函数：绘制两列叠加对比
    """绘制两列时序叠加对比图。"""  # 文档字符串
    series_a = pd.to_numeric(df[col_a], errors="coerce").fillna(0.0).values  # 取A列数值序列
    series_b = pd.to_numeric(df[col_b], errors="coerce").fillna(0.0).values  # 取B列数值序列
    plt.figure()  # 新建图像
    plt.plot(series_a, label=label_a)  # 绘制A曲线并标注图例
    plt.plot(series_b, label=label_b)  # 绘制B曲线并标注图例
    plt.title(title)  # 设置标题
    plt.xlabel("样本序号")  # 设置X轴标签
    plt.ylabel("数值")  # 设置Y轴标签
    plt.legend()  # 显示图例
    plt.tight_layout()  # 紧凑布局
    plt.savefig(out_png, dpi=150)  # 保存图片
    plt.close()  # 关闭图像

def plot_segment_pair_matrix(df: pd.DataFrame, pairs: List[Tuple[int, str, str]], seg_a: str, seg_b: str, title: str, out_png: str, max_cols: int = 3) -> None:  # 定义函数：绘制配对小 multiples 矩阵
    """将多对关节的叠加曲线排成网格，便于整体浏览。"""  # 文档字符串
    if not pairs:  # 如果没有可配对列
        return  # 直接返回
    num = len(pairs)  # 计算配对数量
    ncols = max_cols  # 每行子图数量
    nrows = int(math.ceil(num / float(ncols)))  # 计算需要的行数
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4 * ncols, 2.8 * nrows))  # 创建子图网格
    if nrows == 1 and ncols == 1:  # 处理单子图情况
        axes = np.array([[axes]])  # 转为二维数组以统一索引
    elif nrows == 1:  # 仅一行的情况
        axes = np.array([axes])  # 增加一维使其二维
    elif ncols == 1:  # 仅一列的情况
        axes = axes.reshape(-1, 1)  # 统一为二维形状
    for idx, (local_idx, col_a, col_b) in enumerate(pairs):  # 遍历每一对配对
        r = idx // ncols  # 计算子图行索引
        c = idx % ncols  # 计算子图列索引
        ax = axes[r, c]  # 取得对应子图轴
        series_a = pd.to_numeric(df[col_a], errors="coerce").fillna(0.0).values  # 获取A列数据
        series_b = pd.to_numeric(df[col_b], errors="coerce").fillna(0.0).values  # 获取B列数据
        ax.plot(series_a, label=f"{seg_a}{local_idx}")  # 绘制A列曲线并标注
        ax.plot(series_b, label=f"{seg_b}{local_idx}")  # 绘制B列曲线并标注
        ax.set_title(f"{local_idx}")  # 子图标题用局部序号
        ax.set_xlabel("样本序号")  # 设置子图X轴标签
        ax.set_ylabel("数值")  # 设置子图Y轴标签
        ax.legend(fontsize=8)  # 显示图例并设置字号
    # 填充多余子图为空白  # 处理多余子图
    total_slots = nrows * ncols  # 总格子数
    for empty_idx in range(num, total_slots):  # 遍历空余槽位
        r = empty_idx // ncols  # 计算行索引
        c = empty_idx % ncols  # 计算列索引
        axes[r, c].axis('off')  # 关闭该子图坐标轴
    fig.suptitle(title)  # 设置整图标题
    plt.tight_layout(rect=[0, 0, 1, 0.96])  # 紧凑布局并给标题留白
    plt.savefig(out_png, dpi=150)  # 保存矩阵对比图
    plt.close(fig)  # 关闭图像

# ===================== Excel 导出 =====================  # 分隔注释：Excel导出
def export_excel(per_file_stats: Dict[str, Dict[str, pd.DataFrame]], out_xlsx: str, engine: str) -> None:  # 定义函数：导出Excel
    """导出 Excel（多Sheet）；engine 为空则跳过并记录日志。"""  # 文档字符串
    if not engine:  # 如果没有可用引擎
        logging.warning("Excel引擎不可用：已跳过 Excel 导出 -> %s", out_xlsx)  # 记录警告
        return  # 直接返回
    try:  # 尝试导出
        with pd.ExcelWriter(out_xlsx, engine=engine) as writer:  # 创建ExcelWriter上下文
            for subset_label, tables in per_file_stats.items():  # 遍历每个子集的表集合
                if "seg_stats" in tables:  # 如果有分段统计表
                    tables["seg_stats"].to_excel(writer, sheet_name=f"{subset_label}-分段统计"[:31], index=False)  # 写入Sheet
                if "joint_peaks" in tables:  # 如果有关节峰值表
                    tables["joint_peaks"].to_excel(writer, sheet_name=f"{subset_label}-关节峰值"[:31], index=False)  # 写入Sheet
                if "seg_joint_stats" in tables:  # 如果有分段关节统计字典
                    for seg, df_js in tables["seg_joint_stats"].items():  # 遍历每个分段
                        sheet = f"{subset_label}-{seg}-关节统计"  # 组装Sheet名
                        tables["seg_joint_stats"][seg].to_excel(writer, sheet_name=sheet[:31], index=False)  # 写入Sheet
        logging.info("Excel导出成功：%s", out_xlsx)  # 记录导出成功
    except Exception as e:  # 捕获导出异常
        logging.error("Excel导出失败：%s", repr(e))  # 记录错误
        logging.error("失败堆栈：\n%s", traceback.format_exc())  # 记录堆栈

# ===================== 主流程 =====================  # 分隔注释：主流程
def main() -> None:  # 定义主函数
    """遍历当前目录 CSV → 解析（index+关节名）→ 分段出图 → 导出 Excel/ZIP（含日志）。"""  # 文档字符串
    out_root, log_path = init_env()  # 初始化目录与日志
    engine = choose_excel_engine()   # 选择Excel引擎（含自动安装兜底）

    base_dir = os.path.abspath(os.getcwd())  # 获取当前目录
    csv_files = [f for f in os.listdir(base_dir) if f.lower().endswith(".csv")]  # 搜索所有CSV文件
    if not csv_files:  # 若未发现CSV
        logging.warning("当前目录未发现任何 CSV 文件，请确认脚本与CSV在同一路径。")  # 记录警告
        return  # 直接返回

    # 逐文件处理  # 开始遍历每个CSV文件
    for fname in csv_files:  # 遍历文件名
        fpath = os.path.join(base_dir, fname)  # 拼接文件绝对路径
        logging.info("开始处理文件：%s", fpath)  # 记录开始处理
        try:  # 尝试读取CSV
            df_raw = pd.read_csv(fpath)  # 使用pandas读取CSV
        except Exception as e:  # 捕获读取异常
            logging.error("读取失败：%s -> %s", fpath, repr(e))  # 记录读取失败
            logging.error("失败堆栈：\n%s", traceback.format_exc())  # 记录堆栈
            continue  # 跳过该文件继续下一个

        # 按 mode 拆分（如果存在）  # 说明：可能存在mode列
        mode_col = find_mode_column(df_raw)  # 查找mode列名
        if mode_col:  # 如果存在mode列
            mode_series = pd.to_numeric(df_raw[mode_col], errors="coerce").fillna(-1).astype(int)  # 将mode列转为整型
            unique_modes = sorted([m for m in mode_series.unique().tolist() if m != -1])  # 获取有效mode集合
            if unique_modes:  # 如果有有效mode
                subsets = {f"{MODE_LABEL.get(m, f'未知模式({m})')}(mode={m})": df_raw[mode_series == m].copy()  # 生成子集映射
                           for m in unique_modes}  # 结束字典推导
            else:  # 如果无有效mode
                subsets = {"整表": df_raw.copy()}  # 仅一个整表子集
        else:  # 如果不存在mode列
            subsets = {"整表": df_raw.copy()}  # 仅一个整表子集

        file_stem = os.path.splitext(fname)[0]  # 取得文件名干
        per_file_stats: Dict[str, Dict[str, pd.DataFrame]] = {}  # 该文件的各子集统计表集合

        # 逐子集（模式或整表）处理  # 遍历每个子集
        for subset_label, df_subset in subsets.items():  # 枚举子集标签与数据
            logging.info("  子集：%s（行数=%d）", subset_label, df_subset.shape[0])  # 记录子集信息
            subset_out = os.path.join(out_root, file_stem, subset_label)  # 拼接子集输出目录
            os.makedirs(subset_out, exist_ok=True)  # 确保子集输出目录存在

            seg_stats_rows: List[List[object]] = []  # 初始化分段统计行列表
            joint_peak_rows: List[List[object]] = []  # 初始化关节峰值行列表
            seg_joint_stats: Dict[str, pd.DataFrame] = {}  # 初始化分段关节统计表字典

            # 遍历 5 个分段  # 依次处理左臂、右臂、身体、左腿、右腿
            for seg in ["左臂", "右臂", "身体", "左腿", "右腿"]:  # 固定顺序遍历
                try:  # 尝试处理该分段
                    cols = pick_segment_joint_cols(df_subset, seg)  # 获取该分段实际存在的列
                    if not cols:  # 若该分段列不存在
                        logging.info("    分段[%s]：CSV 中未找到该分段关节列，跳过。", seg)  # 记录并跳过
                        continue  # 跳过到下一分段

                    df_idx = filter_rows_by_index(df_subset, seg)  # 按index过滤保留相关行
                    df_use = drop_all_zero_rows_on(df_idx, cols, eps=1e-12)  # 丢弃在这些列上全零的样本
                    if df_use.empty:  # 若过滤后无样本
                        logging.info("    分段[%s]：过滤后无有效样本，跳过。", seg)  # 记录并跳过
                        continue  # 跳过到下一分段

                    mean_v, peak_v, rms_v, nz_ratio = segment_overview_stats(df_use, cols)  # 计算段级统计
                    seg_stats_rows.append([seg, mean_v, peak_v, rms_v, nz_ratio])  # 追加到分段统计行

                    df_js = per_joint_stats(df_use, cols)  # 计算每关节统计
                    seg_joint_stats[seg] = df_js  # 放入字典

                    for i, col in enumerate(cols):  # 遍历每关节列
                        peak_val = pd.to_numeric(df_use[col], errors="coerce").abs().max()  # 计算该列绝对峰值
                        joint_peak_rows.append([seg, i, col, peak_val])  # 记录到峰值列表

                    seg_dir = os.path.join(subset_out, seg)  # 该分段输出目录
                    os.makedirs(seg_dir, exist_ok=True)  # 确保分段目录存在
                    # 分段总图  # 绘制总体幅值图
                    total_png = os.path.join(seg_dir, f"{seg}_总图_L2序列.png")  # 拼接总体图路径
                    plot_segment_total(df_use, cols, f"{file_stem} - {subset_label} - {seg} 段总体幅值（L2）", total_png)  # 调用绘图函数
                    # 每关节单图  # 绘制每关节单独时序
                    for i, col in enumerate(cols):  # 遍历每个关节
                        joint_png = os.path.join(seg_dir, f"{seg}_关节{i}_时序.png")  # 拼接关节图路径
                        plot_joint_series(df_use, col, f"{file_stem} - {subset_label} - {seg} - 关节{i}（{col}）", joint_png)  # 绘制关节时序

                    logging.info("    分段[%s]：完成，输出目录：%s", seg, seg_dir)  # 记录该分段完成
                except Exception as e:  # 捕获分段处理异常
                    logging.error("    分段[%s]处理失败：%s", seg, repr(e))  # 记录错误
                    logging.error("    失败堆栈：\n%s", traceback.format_exc())  # 记录堆栈

            # 组装统计表  # 将统计行转换为表
            tables: Dict[str, pd.DataFrame] = {}  # 初始化输出表字典
            if seg_stats_rows:  # 若有分段统计
                tables["seg_stats"] = pd.DataFrame(  # 创建DataFrame
                    seg_stats_rows,  # 数据行
                    columns=["分段", "绝对值均值", "绝对值峰值", "RMS", "非零样本占比"]  # 列名
                )  # 结束DataFrame创建
            if joint_peak_rows:  # 若有关节峰值
                tables["joint_peaks"] = pd.DataFrame(  # 创建峰值表
                    joint_peak_rows,  # 数据行
                    columns=["分段", "关节序号(段内0起)", "列名", "绝对值峰值"]  # 列名
                )  # 结束DataFrame创建
            if seg_joint_stats:  # 若有分段关节统计
                tables["seg_joint_stats"] = seg_joint_stats  # 直接保存字典

            # =============== 新增：分段对比输出（不改变其它逻辑，仅增加图像） ===============  # 分隔注释：新增对比输出
            try:  # 保护性try，避免影响原有流程
                compare_dir = os.path.join(subset_out, "分段对比")  # 组装对比输出目录
                os.makedirs(compare_dir, exist_ok=True)  # 确保对比目录存在

                # 定义需要对比的分段对  # 组装对比对列表
                compare_pairs: List[Tuple[str, str]] = [("左臂", "右腿"), ("左腿", "右腿")]  # 指定左臂↔右腿、左腿↔右腿

                # 对每个分段对执行对比绘制  # 遍历每个对比对
                for seg_a, seg_b in compare_pairs:  # 遍历对比对
                    # 在原始子集上取可配对列（后续仍按各自index过滤规则作图）  # 说明配对逻辑
                    pairs = get_aligned_pairs(seg_a, seg_b, df_subset)  # 获取列配对
                    if not pairs:  # 若无配对可用
                        logging.info("  分段对比[%s↔%s]：未找到可对齐的关节列，跳过。", seg_a, seg_b)  # 记录并跳过
                        continue  # 进入下一个分段对

                    # 为每个分段分别过滤并去全零，确保与该分段统计一致  # 数据过滤说明
                    df_a = drop_all_zero_rows_on(filter_rows_by_index(df_subset, seg_a), [p[1] for p in pairs], eps=1e-12)  # 过滤A段数据
                    df_b = drop_all_zero_rows_on(filter_rows_by_index(df_subset, seg_b), [p[2] for p in pairs], eps=1e-12)  # 过滤B段数据
                    # 对齐两者的行数（取最小长度）  # 行数对齐说明
                    min_len = min(len(df_a), len(df_b))  # 计算最小行数
                    if min_len == 0:  # 若没有有效行
                        logging.info("  分段对比[%s↔%s]：过滤后无有效样本，跳过。", seg_a, seg_b)  # 记录并跳过
                        continue  # 进入下一个分段对
                    df_ab = pd.concat([df_a.reset_index(drop=True).iloc[:min_len], df_b.reset_index(drop=True).iloc[:min_len]], axis=1)  # 合并A、B对齐数据

                    pair_dir = os.path.join(compare_dir, f"{seg_a}_vs_{seg_b}")  # 组装该对比对的目录
                    os.makedirs(pair_dir, exist_ok=True)  # 确保目录存在

                    # 逐配对绘制叠加图：如 左臂0 ↔ 右腿0  # 单对图说明
                    for local_idx, col_a, col_b in pairs:  # 遍历每一对
                        title = f"{file_stem} - {subset_label} - {seg_a}{local_idx} 对 {seg_b}{local_idx}"  # 生成标题
                        out_png = os.path.join(pair_dir, f"{seg_a}{local_idx}_vs_{seg_b}{local_idx}.png")  # 输出文件名
                        plot_pair_overlay(df_ab, col_a, col_b, f"{seg_a}{local_idx}（{col_a}）", f"{seg_b}{local_idx}（{col_b}）", title, out_png)  # 绘制叠加图

                    # 绘制矩阵总览图，将多对叠加曲线以网格展示  # 矩阵图说明
                    matrix_title = f"{file_stem} - {subset_label} - {seg_a} 对 {seg_b} 配对矩阵"  # 矩阵标题
                    matrix_png = os.path.join(pair_dir, f"{seg_a}_vs_{seg_b}_配对矩阵.png")  # 矩阵输出文件名
                    plot_segment_pair_matrix(df_ab, pairs, seg_a, seg_b, matrix_title, matrix_png, max_cols=3)  # 调用矩阵绘制

                    logging.info("  分段对比[%s↔%s]：完成，输出目录：%s", seg_a, seg_b, pair_dir)  # 记录对比完成
            except Exception as e:  # 捕获新增对比逻辑异常
                logging.error("  分段对比生成失败：%s", repr(e))  # 记录错误
                logging.error("  失败堆栈：\n%s", traceback.format_exc())  # 记录堆栈

            per_file_stats[subset_label] = tables  # 保存该子集的统计表集合

        # 导出 Excel  # 开始导出Excel
        excel_path = os.path.join(out_root, file_stem, "jointdata统计报告.xlsx")  # 拼接Excel路径
        export_excel(per_file_stats, excel_path, engine)  # 调用导出函数

    # 打包整个输出目录  # 将输出目录打包为zip
    zip_path = os.path.join(base_dir, "robot_analysis_out.zip")  # 拼接zip路径
    try:  # 尝试创建zip
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:  # 打开zip写入上下文
            for root, _, files in os.walk(out_root):  # 遍历输出目录
                for f in files:  # 遍历文件
                    full = os.path.join(root, f)  # 文件完整路径
                    arc = os.path.relpath(full, start=os.path.dirname(out_root))  # 计算归档内相对路径
                    zf.write(full, arcname=arc)  # 写入到zip
        logging.info("已打包全部输出：%s", zip_path)  # 记录打包成功
    except Exception as e:  # 捕获打包异常
        logging.error("打包失败：%s", repr(e))  # 记录错误
        logging.error("失败堆栈：\n%s", traceback.format_exc())  # 记录堆栈

if __name__ == "__main__":  # 脚本入口判断
    main()  # 调用主函数

