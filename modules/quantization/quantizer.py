"""
模型权重导出模块（合并 LoRA 适配器 → 保存完整权重）

关于 int4 / int8 的说明：
bitsandbytes 的 4bit / 8bit 是「加载期量化」，权重由内核在运行时按需反量化，
无法通过 save_pretrained 导出成可独立分发的 checkpoint（即使对完整模型也是如此）。
因此本模块统一：
    1. 若输入是 LoRA 适配器，先加载基础模型并 merge_and_unload 合并权重；
    2. 以 fp16 保存完整权重（产物可被 deployer 直接部署）；
    3. precision 为 int4 / int8 时，额外写 quantization_config.json，
       供部署阶段按需启用 bitsandbytes 运行时量化。

真正的低比特权重导出（GPTQ / AWQ / GGUF）需要单独的导出工具链，不在本模块范围内。
"""
import json
import logging
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

# 支持的精度（int4 / int8 为部署期量化配置，fp16 为纯权重转换）
SUPPORTED_PRECISIONS = ("int4", "int8", "fp16")

# 写入 quantization_config.json 的 bitsandbytes 运行时参数
BNB_CONFIGS = {
    "int4": {
        "load_in_4bit": True,
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": "float16",
    },
    "int8": {"load_in_8bit": True},
}

# 产物权重的最小体积保护：防止再次出现「只保存了适配器」却被当作完整模型
MIN_WEIGHT_BYTES = 5 * 1024 * 1024


class Quantizer:
    def quantize_model(self, model_path, output_path, precision="int4", overwrite=False):
        """
        导出模型权重
        :param model_path: 完整模型目录或 LoRA 适配器目录
        :param output_path: 输出目录
        :param precision: int4 / int8 / fp16
        :param overwrite: 输出目录非空时是否清空重建
        :return: 输出目录的绝对路径
        """
        if precision not in SUPPORTED_PRECISIONS:
            raise ValueError(f"不支持的量化精度: {precision}")

        model_dir = Path(model_path).expanduser().resolve()
        out_dir = Path(output_path).expanduser().resolve()
        self._validate_paths(model_dir, out_dir, overwrite)

        adapter_config = self._read_adapter_config(model_dir)
        model, tokenizer = self._load_model(model_dir, adapter_config)
        self._save_outputs(model, tokenizer, out_dir, precision, adapter_config, model_dir)
        return str(out_dir)

    # ---------- 校验 ----------

    @staticmethod
    def _validate_paths(model_dir: Path, out_dir: Path, overwrite: bool):
        if not model_dir.exists() or not model_dir.is_dir():
            raise FileNotFoundError(f"模型目录不存在: {model_dir}")
        if out_dir == model_dir:
            raise ValueError("输出目录不能与模型目录相同，避免覆盖原始权重")
        if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
            raise ValueError(
                f"输出目录已存在且非空: {out_dir}；请删除该目录或传入 overwrite=True"
            )

    @staticmethod
    def _read_adapter_config(model_dir: Path):
        """读取 LoRA 适配器配置；不是适配器目录时返回 None"""
        cfg_path = model_dir / "adapter_config.json"
        if not cfg_path.is_file():
            return None
        try:
            return json.loads(cfg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"adapter_config.json 解析失败: {e}") from e

    @staticmethod
    def _resolve_local_base(base_ref: str, model_dir: Path):
        """把 base_model_name_or_path 解析为本地目录；不是本地目录时返回 None（视作 HF 仓库名）"""
        candidate = Path(base_ref).expanduser()
        candidates = [candidate] if candidate.is_absolute() else [
            model_dir.parent / candidate,   # 相对路径优先按模型目录的上级解析
            Path.cwd() / candidate,
        ]
        for path in candidates:
            if path.is_dir():
                return path.resolve()
        return None

    # ---------- 加载 ----------

    def _load_model(self, model_dir: Path, adapter_config):
        """加载模型：适配器先合并到基础模型，避免把适配器当完整模型保存"""
        if not adapter_config:
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
            model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype="auto")
            logger.info("已加载完整模型: %s", model_dir)
        else:
            base_ref = adapter_config.get("base_model_name_or_path")
            if not base_ref:
                raise ValueError(
                    "adapter_config.json 缺少 base_model_name_or_path，无法定位基础模型"
                )
            local_base = self._resolve_local_base(base_ref, model_dir)
            base_source = str(local_base) if local_base else base_ref
            if not local_base:
                logger.info("基础模型不在本地，将从 HuggingFace 加载: %s", base_ref)

            tokenizer_source = self._pick_tokenizer_source(model_dir, base_source)
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)

            logger.info("加载基础模型: %s", base_source)
            model = AutoModelForCausalLM.from_pretrained(base_source, torch_dtype="auto")

            from peft import PeftModel

            logger.info("加载 LoRA 适配器: %s", model_dir)
            model = PeftModel.from_pretrained(model, str(model_dir))
            # 关键步骤：把适配器权重合并回主权重，之后才是可独立保存的完整模型
            model = model.merge_and_unload()
            logger.info("适配器已合并到基础模型")

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.eval()
        return model, tokenizer

    @staticmethod
    def _pick_tokenizer_source(model_dir: Path, base_source: str) -> str:
        """适配器目录自带 tokenizer 时优先用它，否则回退到基础模型"""
        if (model_dir / "tokenizer_config.json").is_file():
            return str(model_dir)
        return base_source

    # ---------- 保存与校验 ----------

    def _save_outputs(self, model, tokenizer, out_dir: Path, precision: str,
                      adapter_config, model_dir: Path):
        if out_dir.exists():
            # overwrite=True 时清空旧产物，避免新旧文件混杂
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 统一以 fp16 落盘：体积可控，且可被部署镜像直接加载
        model.half()
        model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))

        if precision in BNB_CONFIGS:
            # 单独成文件而不是写进 config.json：避免加载时被 transformers 强制走 bnb
            (out_dir / "quantization_config.json").write_text(
                json.dumps(
                    {
                        "precision": precision,
                        "bitsandbytes": BNB_CONFIGS[precision],
                        "note": "权重为 fp16 完整模型；部署时按此配置启用运行时量化",
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            logger.warning(
                "已按 %s 导出 fp16 完整权重 + quantization_config.json；"
                "真正的低比特权重需要 GPTQ/AWQ 导出", precision
            )

        self._verify_output(out_dir, model_dir, adapter_config)

    @staticmethod
    def _verify_output(out_dir: Path, model_dir: Path, adapter_config):
        """校验产物：必须有 config.json 与足量权重，防止再次只保存适配器"""
        config_file = out_dir / "config.json"
        weight_files = list(out_dir.glob("*.safetensors")) + list(out_dir.glob("*.bin"))
        total_bytes = sum(p.stat().st_size for p in weight_files)
        if not config_file.is_file() or not weight_files:
            raise RuntimeError(f"导出产物不完整（缺少 config.json 或权重文件）: {out_dir}")
        if total_bytes < MIN_WEIGHT_BYTES:
            raise RuntimeError(
                f"导出权重总量异常（{total_bytes / 1024 / 1024:.1f} MB），"
                f"可能只保存了适配器: {out_dir}"
            )
        if adapter_config:
            # 与输入的基础模型权重对比，合并后的权重体积应基本一致
            base_ref = adapter_config.get("base_model_name_or_path", "")
            local_base = Quantizer._resolve_local_base(base_ref, model_dir)
            if local_base:
                base_bytes = sum(
                    p.stat().st_size
                    for p in list(local_base.glob("*.safetensors")) + list(local_base.glob("*.bin"))
                )
                if base_bytes and total_bytes < base_bytes * 0.5:
                    raise RuntimeError(
                        f"导出权重体积仅为基础模型的 {total_bytes / base_bytes:.0%}，"
                        f"疑似适配器未合并: {out_dir}"
                    )
        logger.info(
            "权重导出完成: %s（%d 个权重文件，共 %.1f MB）",
            out_dir, len(weight_files), total_bytes / 1024 / 1024,
        )


# ---------- 模块独立演示 ----------
if __name__ == "__main__":
    print("模型权重导出模块（合并 LoRA 适配器 → fp16 完整权重）")
    print("支持精度:", ", ".join(SUPPORTED_PRECISIONS))
    print("用法: Quantizer().quantize_model(model_path, output_path, precision)")
    print("说明: int4 / int8 会额外生成 quantization_config.json，供部署阶段启用 bitsandbytes 量化；")
    print("     真正的低比特权重导出请使用 GPTQ / AWQ 工具链。")
