# 魔搭部署版 GPT-SoVITS CPU 参考音频克隆

基于 https://github.com/baicai-1145/GPT-SoVITS-CPUFast ，保留上游许可证和完整推理代码。
新增 app.py、modelscope_prepare.py 和魔搭入口元数据；默认使用 v2 预训练权重。

## 魔搭配置

- SDK：Gradio；版本：4.44.0。
- Python：3.10 / 3.11 / 3.12（推荐 3.10 或 3.11）；入口：app.py。
- 资源：CPU；建议至少 8GB 内存。免费 2 核实例需要排队并等待初始化。
- 将仓库全部文件推送到你自己的魔搭创空间 Git 地址；不是只上传 app.py。
- 通过 Git 推送所需的魔搭凭据和 GitHub 登录凭据不同。
- requirements.txt 由平台在构建时安装；启动命令 python app.py。

首次启动自动下载预训练 GPT、SoVITS、HuBERT、中文 BERT、语言识别和 G2PW 资源。
总量为数 GB，冷启动耗时受网络与平台启动时限影响。默认缓存在项目数据目录，
是否跨实例重建保留取决于魔搭存储；可设置 GPT_SOVITS_DATA_DIR 指向已挂载的持久目录。
不需要自己训练或上传微调权重。

## 使用

1. 等待部署日志显示模型加载完成、Gradio 开始监听。
2. 在推理页上传约 3–10 秒干净的参考音频，填写其准确原文，选择中文。
3. 填写要朗读的新文案，先用短句试音，再合成长文。
4. 下载结果。参考音频决定音色；本项目不预置专属人物音色。

API 使用上游 Gradio 页面提供的「通过 API 使用」说明；以部署后 /config、/info 公布的
真实端点和参数为准，不假设接口名。工作室登录要求由魔搭控制，HTTP 调用可能需要登录态。

## 验证状态

已完成：源码来源核验、魔搭模型下载地址检查、Python 语法检查、准备逻辑的无网络测试。
未完成：魔搭云端构建、完整模型加载和真实音频生成。因此当前是待云端验证的部署候选，
不是已实测成功的在线服务。遇到构建错误需查看实际日志定位；CPU 推理不保证实时。

## 开源来源

- CPU 推理上游：https://github.com/baicai-1145/GPT-SoVITS-CPUFast
- GPT-SoVITS：https://github.com/RVC-Boss/GPT-SoVITS
- 模型下载来源沿用上游安装脚本的公开 ModelScope 仓库；模型许可与代码许可分别遵循各自来源。
