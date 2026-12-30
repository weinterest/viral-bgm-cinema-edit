# viral-bgm-cinema-edit

端到端跨平台（Windows / macOS / Linux；默认 **9:16 竖屏抖音格式 `1080×1920`**，亦支持 `16:9` 横屏 `1920×1080` 及横竖双版）全自动爆款 BGM 影视/动漫卡点混剪 Agent Skill。

内置 V3/V4 全明星导演工作流：
- **跨平台零硬编码**：自动探测 `ffmpeg` 与系统 CJK/拉丁字体，`fontTools` 逐字校验杜绝缺字豆腐块，单线程 `OpenBLAS/OpenCV` 内存防护。
- **母带级卡点**：`-14 LUFS` 48kHz 立体声标准化、`librosa` HPSS 鼓点捕捉与 30–160Hz 底鼓冲击包络、四幕乐句级剪辑网格。
- **杜绝盲剪**：并行高清去黑边寻镜，按片源轮询生成高分辨率分镜总览图；硬校验 0 片内重复、0 跨片串用、支持锁定已验收基线（`"locked": true`）。
- **电影级引擎**：8 套电影调色/动效预设、速度曲线变速、克制转场、`2` 帧流式解码、电影余韵尾卡、SHA-256 内容哈希 5 镜头断点续渲（局部精修仅重渲受影响分段，其余 0 秒命中缓存）。
- **双核验闭环**：自动导出适配横/竖屏的 12 宫格高清核验图与轻量音画抽检代理。

---

## 快速安装

### 1. 安装 Python 依赖（Windows / macOS / Linux 通用）

```bash
pip install -r requirements.txt
python ./scripts/env_utils.py
```

### 2. 在各 AI Agent / 软件中安装使用

#### 方式 A：通用 Agent Skills 目录（Antigravity / Codex / Claude Code / Cursor）
```bash
# macOS / Linux
git clone https://github.com/weinterest/viral-bgm-cinema-edit.git ~/.agents/skills/viral-bgm-cinema-edit

# Windows (PowerShell)
git clone https://github.com/weinterest/viral-bgm-cinema-edit.git "$HOME\.agents\skills\viral-bgm-cinema-edit"
```

#### 方式 B：Antigravity 全局目录
```bash
git clone https://github.com/weinterest/viral-bgm-cinema-edit.git ~/.gemini/config/skills/viral-bgm-cinema-edit
```

#### 方式 C：CLI 一键安装（支持 `npx skills` 的 Agent 工具）
```bash
npx skills add weinterest/viral-bgm-cinema-edit
```

#### 方式 D：豆包电脑端（工作任务模式）
1. 在豆包电脑端切换至 **「工作任务」** 模式，直接发送：`帮我安装 https://github.com/weinterest/viral-bgm-cinema-edit`；
2. 或本地 `git clone` 后，在左侧 **「技能 / 我的技能 → 新建 / 上传技能」** 拖入文件夹保存即可调用。

---

## 命令行独立运行示例

```bash
# 0. 检查环境（FFmpeg / 依赖库 / 字体）
python ./scripts/env_utils.py

# 1. 下载 BGM 与高清影视素材（自动优先 H.264/HEVC，跳过慢速 AV1）
python ./scripts/fetch_media.py --project project.json --workers 4

# 2. 扫描 BGM 高潮段试听 & 生成 -14 LUFS 母带与四幕卡点网格
python ./scripts/analyze_beats.py --project project.json --mode audition
python ./scripts/analyze_beats.py --project project.json --mode grid

# 3. 并行高清寻镜并生成分镜总览图（qc/board_<ep>.jpg）
python ./scripts/scout_clips.py --project project.json --workers 4

# 4. 审核分镜表并分段断点渲染（默认 9:16 竖屏抖音版；可加 --aspect 16:9 或 --aspect both）
python ./scripts/run_pipeline.py --project project.json --audit-only
python ./scripts/run_pipeline.py --project project.json
```

完整 SOP 见 [SKILL.md](./SKILL.md)，风格预设见 [references/style-presets.md](./references/style-presets.md)，导演质检标准见 [references/quality-rubric.md](./references/quality-rubric.md)。
