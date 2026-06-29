#!/bin/bash
#SBATCH --job-name=flash_test
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --partition=normal
#SBATCH --account=mscitsuperpod
#SBATCH --output=test_%j.out
#SBATCH --error=test_%j.err

# 加载必要模块（确保有 CUDA 驱动）
module purge
module load slurm
module load cuda11.8/toolkit/11.8.0   # 匹配 PyTorch cu118

# 激活你已有的虚拟环境
source /home/xyangdx/flash_attention_test/flash_env/bin/activate

# 运行你的测试脚本（比如 test_triton_flash.py）
cd /home/xyangdx/flash_attention_test/
#python flash_attention_standard.py
#pytest flash_attention_standard.py
python benchmark_detailed.py