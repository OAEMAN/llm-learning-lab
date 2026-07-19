import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen3-0.6B"


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查 PyTorch 与显卡环境。")

    print(f"正在加载模型：{MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    messages = [
        {
            "role": "system",
            "content": "你是一名严谨、清晰的中文人工智能助手。",
        },
        {
            "role": "user",
            "content": "请用三句话解释什么是大语言模型。",
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    ).to(model.device)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
        )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time

    generated_ids = outputs[0, inputs["input_ids"].shape[1] :]
    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )

    token_count = generated_ids.shape[0]
    speed = token_count / elapsed if elapsed > 0 else 0
    peak_memory_gb = torch.cuda.max_memory_allocated() / 1024**3

    print("\n模型回答：")
    print(answer)

    print("\n运行信息：")
    print(f"模型设备：{model.device}")
    print(f"生成 Token 数：{token_count}")
    print(f"生成耗时：{elapsed:.2f} 秒")
    print(f"生成速度：{speed:.2f} tokens/s")
    print(f"峰值显存：{peak_memory_gb:.2f} GB")
    print(f"显卡：{torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    main()