"""
大模型LoRA微调与量化部署平台 - API服务
整合所有模块，对外提供 RESTful 接口
"""
import logging
import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from config import Config
from modules.data.data_processor import DataProcessor
from modules.finetune.finetuner import Finetuner
from modules.quantization.quantizer import Quantizer
from modules.deployment.deployer import Deployer
from modules.management.manager import Manager

logger = logging.getLogger(__name__)

app = FastAPI(title="大模型LoRA微调与量化部署平台", version="1.0.0")

processor = DataProcessor(Config.DATA_DIR)
manager = Manager()


@app.post("/upload-data")
async def upload_data(file: UploadFile = File(...)):
    os.makedirs(Config.DATA_DIR, exist_ok=True)
    file_path = os.path.join(Config.DATA_DIR, file.filename)
    with open(file_path, "wb") as f:
        f.write(await file.read())
    return JSONResponse({"message": "文件上传成功", "file_path": file_path})


@app.post("/process-data")
async def process_data(file_path: str = Form(...)):
    """加载 → 清洗 → 划分 → 落盘；把数据处理阶段的异常转成可读的 HTTP 错误"""
    try:
        data = processor.load_data(file_path)
        cleaned = processor.clean_data(data)
        if not cleaned:
            raise HTTPException(status_code=400, detail="清洗后没有有效样本，请检查数据格式（需包含非空 conversation）")
        train, val = processor.split_data(cleaned)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("数据处理失败")
        raise HTTPException(status_code=500, detail=f"数据处理失败: {e}")

    base, ext = os.path.splitext(file_path)
    train_path = f"{base}_train{ext}"
    val_path = f"{base}_val{ext}"
    processor.save_data(train, train_path)
    processor.save_data(val, val_path)

    return JSONResponse({
        "message": "数据处理成功",
        "total": len(cleaned),
        "train_size": len(train),
        "val_size": len(val),
        "train_path": train_path,
        "val_path": val_path
    })


@app.post("/finetune")
async def finetune(
    model_name: str = Form(Config.DEFAULT_MODEL),
    train_path: str = Form(...),
    lora_rank: int = Form(Config.DEFAULT_LORA_RANK),
    epochs: int = Form(Config.DEFAULT_EPOCHS),
    learning_rate: float = Form(Config.DEFAULT_LEARNING_RATE)
):
    """先校验训练数据，再加载模型并微调；数据/训练异常分别返回可读错误"""
    try:
        train_data = processor.load_data(train_path)
        train_data = processor.clean_data(train_data)
        if not train_data:
            raise HTTPException(status_code=400, detail="训练数据为空，请检查数据文件内容")
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise

    try:
        finetuner = Finetuner(model_name)
        model, tokenizer = finetuner.load_model()
        model = finetuner.setup_lora(model, lora_rank)

        finetuner.train(
            model, tokenizer, train_data,
            val_data=[],
            epochs=epochs,
            learning_rate=learning_rate
        )

        save_path = f"models/{os.path.basename(model_name)}_finetuned"
        os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
        finetuner.save_model(model, save_path)
    except Exception as e:
        logger.exception("模型微调失败")
        raise HTTPException(status_code=500, detail=f"模型微调失败: {e}")

    manager.log_experiment({
        "model": model_name,
        "lora_rank": lora_rank,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "status": "completed"
    })

    return JSONResponse({"message": "模型微调成功", "model_path": save_path})


@app.post("/quantize")
async def quantize(
    model_path: str = Form(...),
    precision: str = Form(Config.DEFAULT_PRECISION)
):
    quantizer = Quantizer()
    output_path = f"{model_path}_{precision}"
    quantizer.quantize_model(model_path, output_path, precision)
    return JSONResponse({"message": "模型量化成功", "quantized_path": output_path})


@app.post("/deploy")
async def deploy(
    model_path: str = Form(...),
    image_name: str = Form(Config.DEFAULT_IMAGE_NAME)
):
    """构建推理镜像；不再向 api/ 目录写模板，避免覆盖平台自身代码"""
    try:
        deployer = Deployer()
        image_id = deployer.create_docker_image(model_path, image_name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        # Docker 未启动、构建失败等环境问题
        logger.exception("镜像构建失败")
        raise HTTPException(status_code=502, detail=str(e))
    return JSONResponse({
        "message": "镜像构建成功",
        "image_name": image_name,
        "image_id": image_id
    })


@app.get("/experiments")
async def get_experiments():
    return JSONResponse(manager.get_experiments())


@app.get("/")
async def root():
    return {
        "message": "大模型LoRA微调与量化部署平台API",
        "version": "1.0.0",
        "endpoints": [
            "/upload-data",
            "/process-data",
            "/finetune",
            "/quantize",
            "/deploy",
            "/experiments"
        ]
    }