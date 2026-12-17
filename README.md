# ad-footage-indexer — 600GB 抖音 3C 广告原素材全栈视觉分辨与索引管线

专为 **数码相机 & 电脑类抖音 AD 信息流广告混剪** 打造的 600GB 级一次性/可复用视觉理解与资产建库工具：
**本地纯 CPU 零成本硬指标预处理 → 压缩上传 GCS（600GB 缩至约 3~8GB）→ Google Cloud Vertex AI Batch 5 折四层全栈解析 → 产出下游混剪 Agent 直接可读的完整数据包**。

---

## 核心 4 层全栈架构

| 层级 | 技术/模型 | 覆盖率 | 解决什么问题 |
| :--- | :--- | :--- | :--- |
| **L1 本地 CV + 物理取证** | `FFprobe` / EXIF + `OpenCV` + 64-bit `pHash` + `FFmpeg` 轻量代理 | 100%（零云端费用） | 提取分辨率、9:16/16:9 画幅、时长、EXIF 机位、清晰度、过/欠曝、光流运镜与抖动分、主色调 Hex、切镜数、感知哈希，并把 600GB 原片无损信息压缩成 480p@2fps 代理与 2×2 关键帧拼图 |
| **L2 云端主力原生解析** | **Vertex AI Batch · `gemini-3.8-flash`**（`thinking_level=LOW`，5折） | 100% | 原生观看每条 5–10 秒视频与图片，结合本地硬指标 + 目录线索 + 可选 SKU 词表，输出严格 JSON Schema（品类/品牌/型号、抖音广告角色、钩子分、可用分、废片原因、最佳入出点秒数、9:16 竖裁安全区、画面中文描述、卖点与 OCR） |
| **L3 云端旗舰疑难二审** | **Vertex AI Batch · `gemini-4-neon`**（`thinking_level=MEDIUM`，5折） | 智能筛选 Top ≤15% | 自动筛出低型号置信度、目录与画面冲突、CV 与 VLM 废片判定冲突、以及高潜前 3 秒爆款钩子素材，单独生成 720p@4fps / 1600px 高清代理提交旗舰二审并融合仲裁 |
| **L4 统一多模态向量 + 聚类** | **Vertex AI Batch · `gemini-embedding-2`**（1536维 MRL，5折）+ Union-Find | 100% | 生成统一跨模态检索向量；结合 pHash + 余弦相似度把连拍/重复镜头聚为 `cluster_id` 并选出每簇最优 `is_cluster_best=1`，彻底防止混剪相邻撞画面 |

---

## 最终输出给下游混剪 Agent 的完整数据包（`./adindex_output/`）

1. **`assets.jsonl`**：全量结构化档案（含原片本机绝对路径 `local_abs_path`、完整抖音 AD 标签与 L2/L3 溯源）。
2. **`assets.sqlite`**：高性能 SQLite 索引库（含 `assets` 主表、`asset_roles` 角色关联表、`assets_fts` 全文检索、`usable_assets` 与 `top_hooks` 视图）。
3. **`embeddings.npz` + `embeddings_index.json`**：L2 归一化 `float32` 1536 维多模态向量矩阵，支持语义搜画面与防撞镜头校验。
4. **`summary.json`**：机器可读库存分布统计。
5. **`agent_guide.md`**：给下游混剪 Agent 直接读取的字段手册 + SQL 选片模板 + Python 向量防重示例。

---

## 5 分钟环境准备（Windows / macOS / Linux 通用）

### 1. 安装 FFmpeg 与 Python 依赖
```bash
# macOS
brew install ffmpeg

# Windows (PowerShell)
winget install Gyan.FFmpeg

# 创建虚拟环境并安装本项目
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

### 2. 配置 Google Cloud（一次性消耗 GCP 赠送额度）
1. 在 Google Cloud Console 启用 **Vertex AI API** 与 **Cloud Storage API**。
2. 创建一个 GCS 存储桶（推荐 `us` 多区域或 `us-central1`，例如 `my-ad-footage-temp`）。
3. 本机登录凭证：
   ```bash
   gcloud auth application-default login
   gcloud config set project YOUR_GCP_PROJECT_ID
   ```
4. 复制配置文件并填入你的项目与桶名：
   ```bash
   cp .env.example .env
   cp config.example.yaml config.yaml
   # 可选：如有一份固定的在投相机/电脑型号清单，复制并填写
   cp skus.example.yaml skus.yaml
   ```

---

## 安全三步走运行指南

### Step 1：零花费扫盘 + 预估压缩体积与 GCP 账单
```bash
adindex scan "/你的/600GB/素材根目录" --config config.yaml --skus skus.yaml
```

### Step 2：分层抽样 20 条在线直连验货（约 30 秒出结果）
```bash
adindex sample "/你的/600GB/素材根目录" --count 20 --config config.yaml --skus skus.yaml
```
打开生成的 `.adindex_work/sample_preview/sample_report.md` 核对 20 条真实素材的型号、广告角色、钩子分、最佳裁切秒数是否符合预期；如需调整提示词或补充 `skus.yaml`，此时改完最省钱。
*(提示：若想用赠送的 AI Studio `GEMINI_API_KEY` 跑这 20 条抽检，只需在 `.env` 填入 `GEMINI_API_KEY` 并加上 `--provider gemini-api`。)*

### Step 3：提交 600GB 全量 Vertex AI Batch（支持任意断点续传 + 跑完自动删 GCS 临时文件）
```bash
adindex run "/你的/600GB/素材根目录" --config config.yaml --skus skus.yaml --output-dir ./adindex_output
```
* **断电/休眠/断网随时恢复**：所有素材进度与 Vertex AI Batch 作业 ID 均持久化在 `.adindex_work/state.db`，重新执行同一条 `adindex run` 会自动接续轮询云端未完成的 Batch 作业，不会重复扣费。
* **查看进度**：`adindex status`
* **调整聚类阈值后零费用重导出**：`adindex export --config config.yaml`
* **手动清理 GCS 临时文件**（若此前加了 `--keep-gcs`）：`adindex cleanup`
