#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Citibike数据文件分析工具
功能：分析2014年1月Citibike骑行数据，提供统计分析和可视化
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from datetime import datetime
import numpy as np

# 设置中文字体显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


def load_citibike_data(file_path):
    """
    加载Citibike数据文件
    
    参数:
        file_path: CSV文件路径
    
    返回:
        pd.DataFrame: 加载的数据框
    """
    # 检查文件是否存在
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"错误: 找不到文件 '{file_path}'")
    
    try:
        print(f"正在读取文件: {file_path}...")
        # 定义列名和数据类型
        columns = [
            'tripduration', 'starttime', 'stoptime', 'start_station_id', 'start_station_name',
            'start_station_latitude', 'start_station_longitude', 'end_station_id', 'end_station_name',
            'end_station_latitude', 'end_station_longitude', 'bikeid', 'usertype', 'birth_year', 'gender'
        ]
        
        # 读取CSV文件
        df = pd.read_csv(
            file_path,
            encoding='utf-8',
            header=0,  # 第一行为表头
            names=columns,  # 指定列名
            dtype={
                'tripduration': int,
                'start_station_id': str,
                'end_station_id': str,
                'bikeid': int,
                'birth_year': str,
                'gender': int
            },
            na_values=['\\N', ''],  # 设置缺失值
            parse_dates=['starttime', 'stoptime']  # 解析日期时间列
        )
        
        # 处理出生年份列
        df['birth_year'] = pd.to_numeric(df['birth_year'], errors='coerce')
        
        print(f"文件读取完成！共 {len(df)} 条记录")
        return df
    except Exception as e:
        raise Exception(f"读取数据文件时出错: {str(e)}")


def preprocess_data(df):
    """
    数据预处理
    
    参数:
        df: 原始数据框
    
    返回:
        pd.DataFrame: 预处理后的数据框
    """
    print("\n开始数据预处理...")
    
    # 复制数据以避免修改原始数据
    processed_df = df.copy()
    
    # 转换骑行时长为分钟
    processed_df['tripduration_minutes'] = processed_df['tripduration'] / 60
    
    # 提取开始时间的小时、日期、星期几
    processed_df['start_hour'] = processed_df['starttime'].dt.hour
    processed_df['start_date'] = processed_df['starttime'].dt.date
    processed_df['start_weekday'] = processed_df['starttime'].dt.day_name()
    
    # 定义性别映射
    gender_map = {0: '未知', 1: '男性', 2: '女性'}
    processed_df['gender_text'] = processed_df['gender'].map(gender_map)
    
    # 计算年龄（基于2014年）
    processed_df['age'] = 2014 - processed_df['birth_year']
    
    print("数据预处理完成！")
    return processed_df


def basic_statistics(df):
    """
    基本统计分析
    
    参数:
        df: 数据框
    """
    print("\n" + "=" * 50)
    print("基本统计信息")
    print("=" * 50)
    
    # 总体信息
    print(f"总骑行次数: {len(df)}")
    print(f"平均骑行时长: {df['tripduration_minutes'].mean():.2f} 分钟")
    print(f"最长骑行时长: {df['tripduration_minutes'].max():.2f} 分钟")
    print(f"最短骑行时长: {df['tripduration_minutes'].min():.2f} 分钟")
    
    # 用户类型分布
    print("\n用户类型分布:")
    usertype_counts = df['usertype'].value_counts()
    for usertype, count in usertype_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {usertype}: {count} ({percentage:.1f}%)")
    
    # 性别分布
    print("\n性别分布:")
    gender_counts = df['gender_text'].value_counts()
    for gender, count in gender_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {gender}: {count} ({percentage:.1f}%)")
    
    # 年龄统计（排除异常值）
    print("\n年龄统计（有效年龄范围16-100岁）:")
    valid_age_df = df[df['age'].between(16, 100)]
    if not valid_age_df.empty:
        print(f"  平均年龄: {valid_age_df['age'].mean():.1f} 岁")
        print(f"  年龄中位数: {valid_age_df['age'].median()} 岁")
        print(f"  年龄分布: {valid_age_df['age'].min()}-{valid_age_df['age'].max()} 岁")
    else:
        print("  没有有效的年龄数据")
    
    # 热门起始站点
    print("\n前5个热门起始站点:")
    top_start_stations = df['start_station_name'].value_counts().head(5)
    for station, count in top_start_stations.items():
        print(f"  {station}: {count} 次")
    
    # 热门结束站点
    print("\n前5个热门结束站点:")
    top_end_stations = df['end_station_name'].value_counts().head(5)
    for station, count in top_end_stations.items():
        print(f"  {station}: {count} 次")


def visualize_data(df, output_dir):
    """
    数据可视化
    
    参数:
        df: 数据框
        output_dir: 图表输出目录
    """
    print("\n" + "=" * 50)
    print("数据可视化")
    print("=" * 50)
    
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 1. 骑行时长分布
    plt.figure(figsize=(10, 6))
    # 只显示95%的数据分布，排除异常值
    sns.histplot(df[df['tripduration_minutes'] < df['tripduration_minutes'].quantile(0.95)]['tripduration_minutes'], 
                bins=50, kde=True)
    plt.title('骑行时长分布（分钟）')
    plt.xlabel('骑行时长（分钟）')
    plt.ylabel('频次')
    plt.savefig(os.path.join(output_dir, 'tripduration_distribution.png'))
    print("已保存: tripduration_distribution.png")
    plt.close()
    
    # 2. 一天中骑行次数分布
    plt.figure(figsize=(10, 6))
    hourly_counts = df.groupby('start_hour').size()
    sns.barplot(x=hourly_counts.index, y=hourly_counts.values)
    plt.title('一天中骑行次数分布')
    plt.xlabel('小时')
    plt.ylabel('骑行次数')
    plt.savefig(os.path.join(output_dir, 'hourly_distribution.png'))
    print("已保存: hourly_distribution.png")
    plt.close()
    
    # 3. 用户类型分布
    plt.figure(figsize=(8, 6))
    usertype_counts = df['usertype'].value_counts()
    plt.pie(usertype_counts.values, labels=usertype_counts.index, autopct='%1.1f%%', startangle=90)
    plt.title('用户类型分布')
    plt.axis('equal')
    plt.savefig(os.path.join(output_dir, 'usertype_distribution.png'))
    print("已保存: usertype_distribution.png")
    plt.close()
    
    # 4. 性别分布
    plt.figure(figsize=(8, 6))
    gender_counts = df['gender_text'].value_counts()
    sns.barplot(x=gender_counts.index, y=gender_counts.values)
    plt.title('性别分布')
    plt.xlabel('性别')
    plt.ylabel('人数')
    plt.savefig(os.path.join(output_dir, 'gender_distribution.png'))
    print("已保存: gender_distribution.png")
    plt.close()
    
    # 5. 年龄分布
    plt.figure(figsize=(10, 6))
    valid_age_df = df[df['age'].between(16, 100)]
    if not valid_age_df.empty:
        sns.histplot(valid_age_df['age'], bins=20, kde=True)
        plt.title('年龄分布')
        plt.xlabel('年龄')
        plt.ylabel('频次')
        plt.savefig(os.path.join(output_dir, 'age_distribution.png'))
        print("已保存: age_distribution.png")
    plt.close()

def visualize_sankey(df, output_dir):
    """
    绘制桑基图展示站点间的骑行流向
    
    参数:
        df: 数据框
        output_dir: 图表输出目录
    """
    print("\n正在绘制桑基图...")
    
    # 导入必要的库
    try:
        from pyecharts import options as opts
        from pyecharts.charts import Sankey
        from pyecharts.commons.utils import JsCode
    except ImportError:
        print("警告: 无法导入pyecharts库，无法绘制桑基图")
        return
    
    # 获取热门站点（前20个）
    top_stations = pd.concat([
        df['start_station_name'].value_counts().head(20),
        df['end_station_name'].value_counts().head(20)
    ]).index.unique()
    
    # 筛选数据只包含热门站点
    filtered_df = df[
        (df['start_station_name'].isin(top_stations)) & 
        (df['end_station_name'].isin(top_stations))
    ]
    
    # 计算站点间的骑行流量
    flow_data = filtered_df.groupby(['start_station_name', 'end_station_name']).size().reset_index(name='count')
    
    # 过滤掉流量较小的连接，只保留流量较大的连接
    flow_data = flow_data[flow_data['count'] > flow_data['count'].quantile(0.75)]
    
    # 准备桑基图数据
    # 注意：不同版本的pyecharts数据格式可能有所不同
    # 这里使用较旧版本兼容的格式
    nodes = []
    links = []
    
    # 创建节点列表（较旧版本的pyecharts可能使用name属性）
    for station in top_stations:
        nodes.append({
            "name": station
        })
    
    # 创建链接列表（较旧版本的pyecharts可能使用source, target, value属性）
    for _, row in flow_data.iterrows():
        links.append({
            "source": row['start_station_name'],
            "target": row['end_station_name'],
            "value": row['count']
        })
    
    try:
        # 尝试使用新版本的pyecharts API
        sankey = (
            Sankey(
                init_opts=opts.InitOpts(width="1200px", height="800px", theme="white")
            )
            .add(
                "",
                nodes,
                links,
                # 移除可能不兼容的参数
                line_color="gradient",
                item_color=JsCode(
                    "function(params){return ['#313695', '#4575b4', '#74add1', '#abd9e9', '#e0f3f8', '#fee090', '#fdae61', '#f46d43', '#d73027', '#a50026'][params.dataIndex % 10];}"
                ),
                label_opts=opts.LabelOpts(font_size=10, color="#333")
            )
            .set_global_opts(
                title_opts=opts.TitleOpts(title="Citibike站点间骑行流向桑基图", subtitle="基于前20个热门站点的高频连接"),
                tooltip_opts=opts.TooltipOpts(formatter="{b}: {c}")
            )
        )
    except TypeError:
        # 如果上面的API失败，尝试使用更简单的旧版本API
        print("使用兼容模式绘制桑基图...")
        sankey = Sankey("桑基图示例", width=1200, height=800)
        sankey.add("", nodes, links, line_color="gradient")
    
    # 保存桑基图为HTML文件
    output_file = os.path.join(output_dir, "station_flow_sankey.html")
    sankey.render(output_file)
    print(f"已保存: station_flow_sankey.html")

def advanced_analysis(df):
    """
    高级分析
    
    参数:
        df: 数据框
    """
    print("\n" + "=" * 50)
    print("高级分析")
    print("=" * 50)
    
    # 1. 用户类型与骑行时长关系
    print("\n不同用户类型的平均骑行时长:")
    usertype_duration = df.groupby('usertype')['tripduration_minutes'].mean()
    for usertype, duration in usertype_duration.items():
        print(f"  {usertype}: {duration:.2f} 分钟")
    
    # 2. 性别与骑行时长关系
    print("\n不同性别的平均骑行时长:")
    gender_duration = df.groupby('gender_text')['tripduration_minutes'].mean()
    for gender, duration in gender_duration.items():
        print(f"  {gender}: {duration:.2f} 分钟")
    
    # 3. 最常用的自行车
    print("\n前5辆最常用的自行车:")
    top_bikes = df['bikeid'].value_counts().head(5)
    for bike_id, count in top_bikes.items():
        print(f"  自行车ID {bike_id}: {count} 次")
    
    # 4. 数据缺失情况分析
    print("\n数据缺失情况:")
    missing_data = df.isnull().sum()
    missing_percentage = (missing_data / len(df)) * 100
    for column, count in missing_data.items():
        if count > 0:
            print(f"  {column}: {count} 个缺失值 ({missing_percentage[column]:.1f}%)")


def main():
    """
    主函数
    """
    # 文件路径 - 根据实际情况修改
    FILE_PATH = r"c:\Users\o13ito\Desktop\2014-citibike-tripdata\2014-citibike-tripdata\1_January\201401-citibike-tripdata_1.csv"
    
    # 图表输出目录
    OUTPUT_DIR = "citibike_analysis_charts"
    
    try:
        # 加载数据
        df = load_citibike_data(FILE_PATH)
        
        # 数据预处理
        processed_df = preprocess_data(df)
        
        # 显示数据信息
        print("\n数据框信息:")
        print(processed_df.info())
        
        print("\n前5行数据:")
        print(processed_df.head())
        
        # 基本统计分析
        basic_statistics(processed_df)
        
        # 数据可视化
        visualize_data(processed_df, OUTPUT_DIR)
        
        # 高级分析
        advanced_analysis(processed_df)
        
        print("\n" + "=" * 50)
        print("数据文件分析完成！")
        print(f"图表已保存至: {os.path.abspath(OUTPUT_DIR)}")
        print("=" * 50)
        
    except Exception as e:
        print(f"操作失败: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    print("Citibike数据文件分析工具")
    print("分析2014年1月纽约市共享单车数据")
    main()