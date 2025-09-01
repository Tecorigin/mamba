# Mamba

基于此开源模型（状态空间模型）做cuda到sdaa的自定义算子迁移，并支持此模型在sdaa上运行
## 1. 模型概述
- 仓库链接：[GitHub - state-spaces/mamba: Mamba SSM architecture](https://github.com/state-spaces/mamba)
- 论文链接：[Mamba: Linear-Time Sequence Modeling with Selective State Spaces | OpenReview](https://openreview.net/forum?id=AL1fq05o7H)
- 详细信息参考readme_en.md

## 2. 快速开始
使用本模型执行训练的主要流程如下：
1. 基础环境安装：介绍训练前需要完成的基础环境检查和安装。
2. 构建环境：介绍如何构建模型运行所需要的环境。

### 2.1 基础环境安装

请参考readme_en.md，完成训练前的基础环境检查和安装。


### 2.2 构建环境

所使用的环境下已经包含PyTorch框架虚拟环境。
1. 执行以下命令，启动虚拟环境。
    ```
    conda activate torch_env
    ```
    
3. 安装mamba_ssm。
    ```
    cd mamba/mamba-1.2.0.post1
    source /opt/tecoai/setvars.sh
    export LD_LIBRARY_PATH=./selective_lib/lib:$LD_LIBRARY_PATH
    python setup.py develop
    ```

### 2.3 mamba使用

见readme_en.md

### 2.4 后续更新与支持

目前mamba-ssm包更新至1.2.0 post1版本，使用mamba的场景中均可以支持使用，后续会持续迭代更新版本mamba2以及triton融合算子支持。

### 2.5 备注

#### Installing problem
- Ninja is required to load C++ extensions
```
pip install Ninja
```





