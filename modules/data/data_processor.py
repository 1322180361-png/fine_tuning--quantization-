"""
数据处理器模块
负责数据集的加载、清洗、格式转换和划分
支持 JSON、JSONL 和 CSV 格式

统一的数据契约（下游微调、量化等模块都依赖该结构）：
    {
        "system": "系统提示词",
        "conversation": [
            {"human": "用户提问", "assistant": "模型回答"},
            ...
        ]
    }
"""
import ast
import json
import logging
import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

# 支持的文件后缀
SUPPORTED_EXTS = {".json", ".jsonl", ".csv"}


class DataProcessor:
    def __init__(self, data_dir="data"):
        # 统一用 Path 处理路径，避免 os.path 与字符串拼接混用
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 内部工具方法 ----------

    @staticmethod
    def _to_text(value) -> str:
        """把任意单元格值安全转换为去空白的字符串（兼容 CSV 中的 NaN）"""
        if value is None:
            return ""
        # CSV 缺失值会被 pandas 读成 float('nan')，它本身是"真值"，必须单独判断
        if isinstance(value, float) and pd.isna(value):
            return ""
        return str(value).strip()

    def _parse_conversation(self, value) -> list:
        """
        把 conversation 字段解析成列表。
        兼容三种来源：已经是 list（JSON）、JSON 字符串（本模块新版 CSV）、
        Python 字面量字符串（旧版 CSV 里用 ast 序列化出来的 repr）。
        """
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return []
            # 先按 JSON 解析（标准格式），失败再退回 ast 字面量（兼容历史数据）
            for parser in (json.loads, ast.literal_eval):
                try:
                    parsed = parser(text)
                except (ValueError, SyntaxError, TypeError):
                    # json.JSONDecodeError 是 ValueError 的子类，一并被捕获
                    continue
                if isinstance(parsed, list):
                    return parsed
                break
        return []

    def _clean_conversation(self, turns) -> list:
        """
        清洗单条样本的多轮对话：
        1. 丢弃非 dict 的脏数据
        2. 统一 human / assistant 两个键，转成去空白的字符串
        3. 丢弃两边都为空的轮次
        """
        cleaned_turns = []
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            human = self._to_text(turn.get("human"))
            assistant = self._to_text(turn.get("assistant"))
            if human or assistant:
                cleaned_turns.append({"human": human, "assistant": assistant})
        return cleaned_turns

    # ---------- 加载 ----------

    def load_data(self, file_path):
        """
        加载数据集文件
        :param file_path: 数据文件路径（.json / .jsonl / .csv）
        :return: 记录列表，每条记录都包含 system 与 conversation 两个键
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"数据文件不存在: {path}")

        ext = path.suffix.lower()
        if ext == ".json":
            return self._load_json(path)
        if ext == ".jsonl":
            return self._load_jsonl(path)
        if ext == ".csv":
            return self._load_csv(path)
        raise ValueError(f"不支持的文件格式: {ext}")

    def _load_json(self, path: Path) -> list:
        """加载 JSON：支持顶层是数组，也兼容只有一个对象的写法"""
        # utf-8-sig：兼容 Windows 编辑器保存的 BOM 头；无 BOM 的文件同样能正常读取
        with open(path, "r", encoding="utf-8-sig") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            payload = [payload]
        if not isinstance(payload, list):
            raise ValueError(f"JSON 顶层结构必须是数组或对象，实际是 {type(payload).__name__}")
        # 过滤掉非 dict 元素，避免下游遍历时出现意外类型
        return [item for item in payload if isinstance(item, dict)]

    def _load_jsonl(self, path: Path) -> list:
        """加载 JSONL：逐行解析，坏行跳过并统计数量，避免静默丢数据"""
        records = []
        bad_lines = 0
        # utf-8-sig：否则带 BOM 的文件首行会被当成坏行丢弃
        with open(path, "r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    bad_lines += 1
                    continue
                if isinstance(record, dict):
                    records.append(record)
                else:
                    bad_lines += 1
        if bad_lines:
            logger.warning(f"JSONL 中有 {bad_lines} 行无法解析或不是对象，已跳过: {path}")
        return records

    def _load_csv(self, path: Path) -> list:
        """
        加载 CSV。
        用 utf-8-sig 读取：save_data 写出的文件带 BOM，
        若按 utf-8 读，首列名会变成 '\ufeffsystem'，导致 system 字段静默丢失。
        """
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
        except pd.errors.EmptyDataError:
            # 兼容历史版本写出的 0 字节空文件，按"空数据集"处理
            logger.warning(f"CSV 文件为空，返回空数据集: {path}")
            return []
        records = []
        # to_dict("records") 比 iterrows() 快一个量级
        for row in df.to_dict("records"):
            records.append({
                "system": self._to_text(row.get("system")),
                "conversation": self._parse_conversation(row.get("conversation")),
            })
        return records

    # ---------- 清洗 ----------

    def clean_data(self, data):
        """
        清洗数据：解析 conversation、剔除空样本、统一字段类型
        :param data: load_data 返回的记录列表
        :return: 清洗后的记录列表（保证 conversation 非空、元素结构合法）
        """
        cleaned = []
        dropped = 0
        for item in data:
            if not isinstance(item, dict):
                dropped += 1
                continue

            # 去掉 None 与空字符串字段（system 为空时下游会自行兜底）
            clean_item = {k: v for k, v in item.items() if v is not None and v != ""}
            turns = self._clean_conversation(
                self._parse_conversation(clean_item.get("conversation"))
            )
            # 没有任何有效对话的样本对微调没有意义，直接丢弃，
            # 否则会生成只有 system 提示词的空样本
            if not turns:
                dropped += 1
                continue
            clean_item["conversation"] = turns
            cleaned.append(clean_item)

        logger.info(f"数据清洗完成：保留 {len(cleaned)} 条，丢弃 {dropped} 条")
        return cleaned

    # ---------- 划分 ----------

    def split_data(self, data, train_ratio=0.8):
        """
        按比例划分训练集 / 验证集
        :param data: 记录列表
        :param train_ratio: 训练集占比，取值 (0, 1)
        :return: (train, val)
        """
        if not 0 < train_ratio < 1:
            raise ValueError(f"train_ratio 必须在 (0, 1) 之间，当前为 {train_ratio}")
        if not data:
            return [], []
        # 样本不足 2 条时 sklearn 会直接抛错，这里退化为"全部作为训练集"
        if len(data) < 2:
            logger.warning("样本数量少于 2 条，无法划分验证集，全部作为训练集返回")
            return list(data), []

        train, val = train_test_split(
            data,
            test_size=1 - train_ratio,
            random_state=42,
            shuffle=True,
        )
        return train, val

    # ---------- 保存 ----------

    def save_data(self, data, file_path):
        """
        保存数据集
        :param data: 记录列表
        :param file_path: 目标文件路径（.json / .jsonl / .csv）
        """
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        ext = path.suffix.lower()
        if ext == ".json":
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        elif ext == ".jsonl":
            with open(path, "w", encoding="utf-8") as f:
                for item in data:
                    json.dump(item, f, ensure_ascii=False)
                    f.write("\n")
        elif ext == ".csv":
            records = []
            for item in data:
                record = dict(item)
                # 嵌套的 conversation 必须显式序列化为 JSON 字符串，
                # 否则 pandas 会写成 Python repr，Excel 二次编辑后就无法还原
                if isinstance(record.get("conversation"), (list, dict)):
                    record["conversation"] = json.dumps(record["conversation"], ensure_ascii=False)
                records.append(record)
            if not records:
                # 空数据集也必须写出表头，否则落盘后再次读取会触发 EmptyDataError
                pd.DataFrame(columns=["system", "conversation"]).to_csv(
                    path, index=False, encoding="utf-8-sig"
                )
            else:
                pd.DataFrame(records).to_csv(path, index=False, encoding="utf-8-sig")
        else:
            raise ValueError(f"不支持的文件格式: {ext}")


# ---------- 模块独立演示 ----------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    # 创建一些示例数据
    demo_data = [
        {"system": "你是个助手", "conversation": [{"human": "你好", "assistant": "你好！有什么可以帮你的吗？"}]},
        {"system": "", "conversation": [{"human": "天气如何", "assistant": "今天天气晴，适合出行。"}]},
        {"system": None, "conversation": ""},  # 空对话，会被清洗掉
    ]
    # 保存为 JSON 文件
    os.makedirs("data", exist_ok=True)
    with open("data/demo.json", "w", encoding="utf-8") as f:
        json.dump(demo_data, f, ensure_ascii=False, indent=2)

    processor = DataProcessor()
    data = processor.load_data("data/demo.json")
    print("加载数据:", data)

    cleaned = processor.clean_data(data)
    print("清洗后:", cleaned)

    train, val = processor.split_data(cleaned, train_ratio=0.5)
    print("训练集:", train)
    print("验证集:", val)

    processor.save_data(train, "data/demo_train.json")
    processor.save_data(val, "data/demo_val.json")
    # 顺带验证 CSV 往返：保存后再读回，conversation 必须仍是 list
    processor.save_data(cleaned, "data/demo_roundtrip.csv")
    print("CSV 往返结果:", processor.load_data("data/demo_roundtrip.csv"))
    print("数据模块演示完成，文件已保存至 data 目录")
