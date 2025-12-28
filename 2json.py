from datasets import load_dataset
import json

# 加载数据集
ds = load_dataset("/ai/zf/zjb/.cache/huggingface/hub/datasets--pminervini--NQ-Swap")
data_list = ds['validation'].to_list()

# 写入 JSONL 文件：每行一个 JSON 对象（无缩进！）
with open("./data/nq_swap.jsonl", "w", encoding="utf-8") as f:
    for item in data_list:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")