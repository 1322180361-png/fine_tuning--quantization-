"""
模型部署模块
在临时目录中组装 Docker 构建上下文（Dockerfile + 最小依赖 + 推理服务模板 + 模型），
再交给 Docker 构建镜像，避免污染项目目录，也不会覆盖平台自身的 api/main.py。

支持的模型目录：
1. 完整模型：包含 config.json（AutoModelForCausalLM 直接加载）
2. LoRA 适配器：包含 adapter_config.json，自动根据 base_model_name_or_path
   判断基础模型是本地目录（一并打进镜像）还是 HuggingFace 仓库名（容器运行时下载）
"""
import json
import logging
import re
import shutil
import string
import tempfile
from pathlib import Path

import docker

logger = logging.getLogger(__name__)

# Docker 镜像名：仓库部分只允许小写字母、数字以及 . _ - /；tag 部分允许大写
IMAGE_NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:[._/-][a-z0-9]+)*$")
IMAGE_TAG_PATTERN = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$")

# 判断目录里是否自带 tokenizer（缺省时回退到基础模型）
TOKENIZER_FILES = (
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "spiece.model",
    "sentencepiece.bpe.model",
)

# 推理镜像的最小依赖：不再复用项目全量 requirements（gradio/pandas 等与推理无关）
MINIMAL_REQUIREMENTS = """# 推理服务最小依赖（由 deployer 自动生成）
fastapi>=0.115
uvicorn[standard]>=0.30
transformers>=5.0
torch>=2.6
accelerate>=1.0
safetensors>=0.4
"""

# 推理服务模板：$tokenizer_source 与 $load_model 由代码填充
API_TEMPLATE = string.Template('''"""
模型推理服务（由部署模块自动生成，请勿手工修改路径）
启动方式: uvicorn main:app --host 0.0.0.0 --port 8000
"""
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "/app/model"

model = None
tokenizer = None
device = "cpu"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """服务启动时加载模型，关闭时释放"""
    global model, tokenizer, device
    tokenizer = AutoTokenizer.from_pretrained("$tokenizer_source")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    $load_model
    # 优先使用 GPU，其次 Apple Silicon 的 MPS，最后回退 CPU
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    model.to(device).eval()
    yield


app = FastAPI(title="Model Inference API", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 128
    temperature: float = 0.7


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "device": device}


@app.post("/generate")
def generate(req: GenerateRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="模型尚未加载完成")
    try:
        inputs = tokenizer(req.prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=req.max_new_tokens,
                do_sample=req.temperature > 0,
                temperature=max(req.temperature, 1e-5),
                pad_token_id=tokenizer.pad_token_id,
            )
        # 只截取新生成的部分，避免把输入 prompt 一起返回
        new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
        return {"generated": tokenizer.decode(new_tokens, skip_special_tokens=True)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"推理失败: {e}")
''')


class Deployer:
    def __init__(self):
        try:
            self.client = docker.from_env()
        except docker.errors.DockerException as e:
            # 统一转成可读的 RuntimeError，交给 API 层映射成 502
            raise RuntimeError("无法连接 Docker，请确认 Docker Desktop 已启动") from e

    # ---------- 对外接口 ----------

    def create_docker_image(self, model_path, image_name):
        """
        构建推理镜像
        :param model_path: 模型目录（完整模型或 LoRA 适配器目录）
        :param image_name: 镜像名（必须小写）
        :return: 构建出的镜像 ID
        """
        model_dir = Path(model_path).expanduser().resolve()
        self._validate_inputs(model_dir, image_name)

        is_adapter = (model_dir / "adapter_config.json").is_file()
        base_ref, local_base = (None, None)
        if is_adapter:
            base_ref, local_base = self._resolve_base_model(model_dir)

        # tokenizer 可能只在基础模型里（微调只保存了 adapter），需要回退
        if any((model_dir / name).is_file() for name in TOKENIZER_FILES):
            tokenizer_source = "/app/model"
        elif is_adapter:
            tokenizer_source = "/app/base_model" if local_base else base_ref
        else:
            raise ValueError("模型目录缺少 tokenizer 文件（如 tokenizer_config.json），无法部署")

        # 基础模型在镜像内的引用：本地目录已拷入镜像，否则是 HuggingFace 仓库名
        base_display = "/app/base_model" if local_base is not None else base_ref

        # 临时构建上下文：构建结束后自动清理，不污染项目目录
        with tempfile.TemporaryDirectory(prefix="deploy_ctx_") as tmp:
            ctx = Path(tmp)
            # COPY 的源必须是 build context 内的相对路径，所以先把模型拷进上下文
            shutil.copytree(model_dir, ctx / "model")
            if local_base is not None:
                shutil.copytree(local_base, ctx / "base_model")

            requirements = MINIMAL_REQUIREMENTS
            if is_adapter:
                requirements += "peft>=0.13\n"
            (ctx / "requirements.txt").write_text(requirements, encoding="utf-8")
            (ctx / "main.py").write_text(
                self._render_api_template(is_adapter, base_display, tokenizer_source),
                encoding="utf-8",
            )
            (ctx / "Dockerfile").write_text(
                self._render_dockerfile(local_base is not None), encoding="utf-8"
            )

            logger.info("开始构建镜像: %s（上下文: %s）", image_name, ctx)
            try:
                image, build_logs = self.client.images.build(
                    path=str(ctx), tag=image_name, rm=True
                )
                for chunk in build_logs:
                    text = chunk.get("stream")
                    if text:
                        logger.debug(text.strip())
            except docker.errors.BuildError as e:
                raise RuntimeError(self._format_build_error(e)) from e
            except docker.errors.DockerException as e:
                raise RuntimeError(f"Docker 构建失败: {e}") from e

            logger.info("镜像构建完成: %s", ", ".join(image.tags) or image.short_id)
            return image.id

    @staticmethod
    def generate_api_template(output_path):
        """
        生成一份推理服务模板（按完整模型目录编写），供人工查看或二次修改
        :param output_path: 输出目录
        :return: 生成的文件路径
        """
        out_dir = Path(output_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / "main.py"
        if target.exists():
            logger.warning("模板文件已存在，将被覆盖: %s", target)
        target.write_text(
            Deployer._render_api_template(False, None, "/app/model"), encoding="utf-8"
        )
        return str(target)

    # ---------- 内部实现 ----------

    @staticmethod
    def _validate_inputs(model_dir: Path, image_name: str):
        """校验模型目录与镜像名，尽早给出可读错误"""
        if not model_dir.exists() or not model_dir.is_dir():
            raise FileNotFoundError(f"模型目录不存在: {model_dir}")
        if not (
            (model_dir / "config.json").is_file()
            or (model_dir / "adapter_config.json").is_file()
        ):
            raise ValueError(
                "模型目录需包含 config.json（完整模型）或 adapter_config.json（LoRA 适配器）"
            )
        name_part, sep, tag_part = image_name.rpartition(":")
        # 只有冒号出现在最后一段（不是 registry 端口）时才当作 tag
        if sep and "/" in tag_part:
            name_part, tag_part = image_name, ""
        if (
            not IMAGE_NAME_PATTERN.fullmatch(name_part)
            or (tag_part and not IMAGE_TAG_PATTERN.fullmatch(tag_part))
        ):
            raise ValueError(
                "镜像名需为小写字母、数字及 . _ - /，可附加 :tag（如 qwen-lora:v1）"
            )

    @staticmethod
    def _resolve_base_model(model_dir: Path):
        """
        解析 LoRA 适配器依赖的基础模型
        :return: (原始配置值, 本地目录或 None)
        """
        cfg_path = model_dir / "adapter_config.json"
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"adapter_config.json 解析失败: {e}") from e

        base_ref = cfg.get("base_model_name_or_path")
        if not base_ref:
            raise ValueError(
                "adapter_config.json 缺少 base_model_name_or_path，无法确定基础模型"
            )

        candidate = Path(base_ref).expanduser()
        if not candidate.is_absolute():
            # 相对路径按项目根目录（当前工作目录）解析
            candidate = Path.cwd() / candidate
        local_base = candidate.resolve() if candidate.is_dir() else None
        return base_ref, local_base

    @staticmethod
    def _render_api_template(is_adapter: bool, base_display, tokenizer_source: str) -> str:
        """生成推理服务代码：完整模型直接加载，适配器走 PeftModel 并合并权重"""
        if not is_adapter:
            load_model = 'model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype="auto")'
        else:
            # base_display 可能是镜像内的本地目录（/app/base_model），也可能是 HuggingFace 仓库名
            load_model = (
                "from peft import PeftModel\n"
                f'    model = AutoModelForCausalLM.from_pretrained("{base_display}", torch_dtype="auto")\n'
                "    # 合并 LoRA 权重，推理时无需额外适配器开销\n"
                "    model = PeftModel.from_pretrained(model, MODEL_DIR).merge_and_unload()"
            )
        return API_TEMPLATE.substitute(load_model=load_model, tokenizer_source=tokenizer_source)

    @staticmethod
    def _render_dockerfile(with_base_model: bool) -> str:
        """生成 Dockerfile：COPY 全部使用 build context 内的相对路径"""
        base_line = "COPY base_model /app/base_model\n" if with_base_model else ""
        return (
            "FROM python:3.12-slim\n"
            "WORKDIR /app\n"
            "# libgomp1 是 torch 运行所需的 OpenMP 运行时\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \\\n"
            "    && rm -rf /var/lib/apt/lists/*\n"
            "COPY requirements.txt .\n"
            "RUN pip install --no-cache-dir -r requirements.txt\n"
            "COPY model /app/model\n"
            f"{base_line}"
            "COPY main.py .\n"
            "EXPOSE 8000\n"
            'CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]\n'
        )

    @staticmethod
    def _format_build_error(error) -> str:
        """从 BuildError 里提取末尾几行日志，避免把完整构建日志塞进 HTTP 响应"""
        lines = []
        for chunk in getattr(error, "build_log", [])[-30:]:
            text = chunk.get("stream") or chunk.get("error") or ""
            if text and text.strip():
                lines.append(text.strip())
        tail = " | ".join(lines[-5:])
        return f"Docker 镜像构建失败: {tail[:800]}" if tail else "Docker 镜像构建失败"


# ---------- 模块独立演示 ----------
if __name__ == "__main__":
    print("部署模块演示：镜像构建需要 Docker 已启动。")
    # 模板生成不依赖 Docker，可以直接演示
    path = Deployer.generate_api_template("api_template")
    print(f"已生成 API 模板文件: {path}")
    try:
        Deployer()
        print("Docker 连接正常，可用 create_docker_image(model_path, image_name) 构建镜像")
    except RuntimeError as e:
        print(f"跳过镜像构建演示: {e}")
