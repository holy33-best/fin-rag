# fin-rag 操作步骤

从零开始，在自己电脑上问一份银行年报问题。需要 Python 3.11 或更新版本、Git，以及约 10 GB 硬盘空间。

## 1. 安装 Ollama 并下载模型

从 <https://ollama.com> 下载安装，打开后保持运行，然后在终端执行：

```bash
ollama pull llama3.2
```

检查是否成功，能看到回复即可：

```bash
ollama run llama3.2 "hello"
```

## 2. 下载代码

```bash
git clone https://github.com/holy33-best/fin-rag.git
cd fin-rag
```

## 3. 安装依赖

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows（PowerShell）：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

以后每次新开终端，都要先进入 `fin-rag` 文件夹并重新激活（上面的第二行）。

## 4. 放入年报

打开 [JPMORGAN_2022_10K.pdf](https://github.com/patronus-ai/financebench/blob/main/pdfs/JPMORGAN_2022_10K.pdf)，点下载按钮，保存到 `data/raw/`（没有就新建）。最终位置：

```
fin-rag/data/raw/JPMORGAN_2022_10K.pdf
```

## 5. 启动并提问

```bash
uvicorn api.main:app
```

浏览器打开 <http://localhost:8000/docs>，点 **POST /ask** → **Try it out**，填入问题后点 **Execute**：

```json
{"question": "Why did JPMorgan Chase temporarily suspend share repurchases in July 2022?"}
```

想用更大的模型（回答更准，但慢一倍多，需约 8 GB 空闲内存），先运行 `ollama pull llama3.1`，再这样启动（macOS / Linux）：

```bash
LLM_MODEL=llama3.1 uvicorn api.main:app
```

Windows（PowerShell）：

```powershell
$env:LLM_MODEL = "llama3.1"
uvicorn api.main:app
```

第一次提问要下载向量模型并建索引，会慢一些。按 `Ctrl+C` 停止服务。

返回内容：

| 字段 | 含义 |
|---|---|
| `answer` | 大模型的回答 |
| `numbers.unsupported` | 在原文里找不到依据的数字，不为空就不要直接相信 |
| `sources` | 参考的 PDF 页，用来自己核对 |

`unsupported` 为空**不代表**答案正确：数字可能是真的，但用错了年份或指标。

## 6. 复现评估

```bash
pytest                              # 单元测试，几秒
python -m eval.evaluate             # 比较四种检索方法，几分钟
python -m eval.evaluate --answers   # 让大模型回答 20 题并打分，没有显卡约需十几分钟
python -m eval.evaluate --answers --test   # 换成第一批 17 道测试题
python -m eval.evaluate --answers --test2  # 换成第二批 20 道测试题
```

后三条会把回答分别写入 `eval/` 下的 `dev_set_answers.jsonl`、`test_set_answers.jsonl` 和 `test_set_2_answers.jsonl`。

## 常见问题

| 现象 | 办法 |
|---|---|
| `Cannot reach Ollama; is it running?` | 打开 Ollama 应用，或另开终端运行 `ollama serve` |
| 提示找不到模型 | 运行 `ollama pull llama3.2` |
| `No PDFs with text found in data/raw/` | 检查第 4 步的文件位置；扫描版 PDF 不支持 |
| 端口被占用 | 改用 `uvicorn api.main:app --port 8001`，网址也换成 8001 |
