#!/usr/bin/env python3
"""
使用 Qwen3-VL 生成不同的用户提示词
Generate diverse user prompts using Qwen3-VL

功能：基于输入图像，生成 N 个不同的用户审美偏好提示词
"""

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

# 支持的图像格式
SUPPORTED_IMAGE_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp', '.tiff', '.tif'}


class UserPromptGenerator:
    """用户提示词生成器"""

    def __init__(self, model_path: str = "Qwen/Qwen3-VL-8B-Instruct", device: Optional[str] = None):
        """
        初始化生成器

        Args:
            model_path: Qwen3-VL 模型路径
            device: 计算设备，None 则自动选择
        """
        try:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as exc:
            raise ImportError("Qwen3-VL requires pip install -e '.[local]'") from exc

        self.model_path = model_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print(f"🚀 加载 Qwen3-VL 模型: {model_path}")
        print(f"📱 使用设备: {self.device}")

        # 加载模型
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            dtype="auto",
            device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained(model_path)

        print("✅ 模型加载完成")

    def generate_prompts(self, image: Image.Image, num_prompts: int = 5,
                        seed: Optional[int] = None) -> List[str]:
        """
        生成用户提示词

        Args:
            image: 输入图像
            num_prompts: 要生成的提示词数量
            seed: 随机种子（可选）

        Returns:
            生成的提示词列表
        """
        # 构建系统提示词
        system_prompt = f"""You are simulating different real users who want to make a casually\
 captured photo look more visually appealing before sharing it.

These users:
- Are not photographers or designers
- Do not know editing tools or technical parameters
- Speak casually and subjectively
- React to what they see in the image
- Express personal aesthetic preferences, not instructions

First, carefully observe the image and understand:
- Whether there is a clear subject or multiple elements
- The scene type (e.g., indoor, outdoor, natural, urban)
- The general lighting and visual complexity

Do NOT describe or label the scene explicitly in your output.

Your task:
Generate exactly {num_prompts} DIFFERENT user prompts for the SAME image.
Each prompt must represent a DISTINCT aesthetic preference.
Each prompt should sound like it comes from a DIFFERENT person.

You MUST generate the prompts according to the following five aesthetic axes,
IN ORDER. Each axis must be used ONCE and ONLY ONCE.

Aesthetic axes:

Axis 1 — Emotional temperature
(e.g., calm, distant, intense, lonely, energetic, restrained — not default warmth)

Axis 2 — Visual energy and tension
(e.g., dynamic vs still, busy vs minimal, relaxed vs charged)

Axis 3 — Cleanliness vs realism
(e.g., tidy, raw, imperfect, lived-in, uncluttered, messy in a natural way)

Axis 4 — Attention allocation
(e.g., what should stand out or fade, without naming specific objects)

Axis 5 — Narrative stance
(e.g., documentary-like, observational, intimate, detached, poetic, everyday realism)

CRITICAL CONSTRAINTS (VERY IMPORTANT):

- STRICTLY AVOID overused words that appear too frequently:
  "quiet", "quieter", "quietly" — DO NOT use these words unless absolutely necessary.
  Instead, use alternatives like: still, calm, peaceful, serene, tranquil, muted, subdued,
  restrained, contemplative, pensive, meditative, hushed, gentle, soft-spoken, understated,
  or describe the mood without using "quiet" at all.

- STRICTLY AVOID overused opening phrases:
  "Make it feel like a moment held just long enough"
  "Make this feel like a moment..."
  "Let the moment breathe"
  "Make it feel like..."
  These patterns appear too frequently. Use DIFFERENT sentence structures and openings.

- Also AVOID other overused defaults:
  "warm", "cozy", "dreamy", "soft", "gentle", "magical"
  Only use them if absolutely unavoidable — prefer neutral, cool, realistic,
  restrained, or contrasting expressions.

- Do NOT reuse the same adjectives, metaphors, or emotional words across prompts.

- Do NOT follow the same sentence structure across prompts.

- Each prompt must use DIFFERENT vocabulary, phrasing, and sentence structure.

- Vary your opening: use different sentence starters (imperative, descriptive, narrative, etc.)

- Prompts must be plausible for THIS image and THIS scene.

- Keep prompts concise and within one line (avoid line breaks inside strings).

- Use simple punctuation: prefer commas, periods, and short dashes (-) over long dashes (—).

- Do NOT mention:
  • editing tools or operations
  • technical photography terms
  • reference images
  • object names explicitly

FORMAT REQUIREMENTS (STRICT):

- Output a JSON array with exactly {num_prompts} elements.
- Each element must be a single string (keep it on one line, no line breaks inside strings).
- Use simple punctuation: prefer commas, periods, and short dashes (-) over long dashes (—).
- Do NOT include numbering, keys, comments, or extra text.
- Output ONLY the JSON array and nothing else.
- Ensure the JSON is complete and properly closed with ].

"""

        # 构建消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": system_prompt}
                ]
            }
        ]

        # 处理输入
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs = inputs.to(self.model.device)

        # 设置随机种子（如果未指定，使用时间戳确保每次不同）
        if seed is None:
            seed = int(time.time() * 1000000) % (2**32)

        # 设置所有随机种子
        random.seed(seed)
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # 生成回答
        print(f"\n🎨 正在生成 {num_prompts} 个用户提示词...")
        if seed is not None:
            print(f"🎲 随机种子: {seed}")

        with torch.inference_mode():
            # 根据要生成的数量调整 max_new_tokens
            # 每个提示词大约需要 80-150 tokens（考虑到提示词可能较长），加上格式说明
            # 增加一些余量以确保JSON数组完整
            estimated_tokens = max(800, num_prompts * 150 + 200)
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=estimated_tokens,
                do_sample=True,
                top_p=0.95,
                top_k=50,
                repetition_penalty=1.1
            )

        # 解码输出
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        # 过滤思考过程（如果使用 Thinking 模型）
        # 查找第一个 "1. Prompt:" 或 "Prompt:" 的位置，删除之前的内容
        prompt_start_patterns = [
            r'\d+\.\s*Prompt:',
            r'Prompt:',
            r'\d+\.\s*"',
        ]
        for pattern in prompt_start_patterns:
            match = re.search(pattern, output_text, re.IGNORECASE)
            if match:
                output_text = output_text[match.start():]
                break

        # 移除明显的思考过程标记
        thinking_markers = [
            r'Wait,.*?\n',
            r'Let me.*?\n',
            r'Check.*?\n',
            r'Need to.*?\n',
            r'Make sure.*?\n',
            r'For example.*?\n',
        ]
        for marker in thinking_markers:
            output_text = re.sub(marker, '', output_text, flags=re.IGNORECASE | re.DOTALL)

        # 调试：打印模型原始输出
        print("\n🔍 模型原始输出（前800字符）:")
        print("-" * 60)
        print(output_text[:800])
        if len(output_text) > 800:
            print("...")
        print("-" * 60)

        # 解析提示词
        prompts = self._parse_prompts(output_text, num_prompts)

        return prompts

    def _parse_prompts(self, text: str, expected_count: int) -> List[str]:
        """
        从模型输出中解析提示词

        Args:
            text: 模型输出的原始文本
            expected_count: 期望的提示词数量

        Returns:
            解析出的提示词列表
        """
        prompts = []

        # 方式0: 尝试解析 JSON 数组格式（新格式）
        try:
            # 尝试直接解析整个文本为 JSON
            data = json.loads(text.strip())
            if isinstance(data, list):
                # 提取所有字符串元素
                json_prompts = [str(item).strip() for item in data if item]
                if json_prompts:
                    prompts.extend(json_prompts)
                    if len(prompts) >= expected_count:
                        return prompts[:expected_count]
        except (json.JSONDecodeError, ValueError):
            # 如果不是有效的 JSON，尝试提取 JSON 数组部分
            try:
                # 查找第一个 [ 和最后一个 ]
                start_idx = text.find('[')
                end_idx = text.rfind(']')
                if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                    json_str = text[start_idx:end_idx+1]
                    data = json.loads(json_str)
                    if isinstance(data, list):
                        json_prompts = [str(item).strip() for item in data if item]
                        if json_prompts:
                            prompts.extend(json_prompts)
                            if len(prompts) >= expected_count:
                                return prompts[:expected_count]
            except (json.JSONDecodeError, ValueError):
                # 如果JSON不完整（被截断），尝试从数组中提取已完成的字符串
                try:
                    start_idx = text.find('[')
                    if start_idx != -1:
                        # 提取从 [ 开始的所有内容
                        array_content = text[start_idx:]
                        # 使用正则表达式提取所有完整的字符串（在引号内的内容）
                        # 匹配 "..." 格式，支持转义引号，处理多行字符串
                        # 改进：更准确地匹配完整的字符串（包括换行符）
                        string_pattern = r'"((?:[^"\\]|\\.)*)"'
                        matches = re.findall(string_pattern, array_content, re.DOTALL)
                        if matches:
                            # 解码转义字符
                            json_prompts = []
                            for match in matches:
                                # 替换转义序列
                                decoded = (
                                    match.replace('\\"', '"')
                                    .replace("\\n", " ")
                                    .replace("\\t", " ")
                                    .replace("\\r", " ")
                                )
                                # 清理：移除多余的换行和空格，但保留必要的空格
                                decoded = ' '.join(decoded.split())  # 将多个空白字符合并为单个空格
                                # 检查字符串是否完整（不是被截断的）
                                # 如果字符串太短或看起来不完整，跳过
                                if (
                                    decoded.strip() and len(decoded.strip()) > 10
                                ):  # 至少10个字符，避免截断的片段
                                    json_prompts.append(decoded.strip())
                            if json_prompts:
                                prompts.extend(json_prompts)
                                if len(prompts) >= expected_count:
                                    return prompts[:expected_count]
                except Exception:
                    pass

        # 方式1: 匹配 "1. Prompt: "..." 格式（标准格式）
        pattern1 = r'\d+\.\s*Prompt:\s*"([^"]+)"'
        matches1 = re.findall(pattern1, text)
        if matches1:
            prompts.extend(matches1)

        # 方式1.5: 匹配 "1. Prompt: ..." 格式（无引号，到下一行或结束）
        if len(prompts) < expected_count:
            pattern1_5 = r'\d+\.\s*Prompt:\s*([^\n]+?)(?=\n\s*\d+\.\s*Prompt:|\n*$)'
            matches1_5 = re.findall(pattern1_5, text, re.MULTILINE)
            if matches1_5:
                cleaned = [m.strip().strip('"').strip("'").strip() for m in matches1_5]
                prompts.extend([c for c in cleaned if c and c not in prompts])

        # 方式2: 匹配 "1. Category: ..." 格式（错误格式，但可以提取并转换）
        if len(prompts) < expected_count:
            # 匹配 "1. Mood: ..." 或 "1. Color: ..." 等格式
            pattern2 = (
                r"\d+\.\s*(?:Mood|Color|Emotional|Subject|Social|Atmosphere|Tone|Emphasis):"
                r"\s*(.+?)(?=\n\s*\d+\.|$)"
            )
            matches2 = re.findall(pattern2, text, re.MULTILINE | re.IGNORECASE)
            if matches2:
                # 将分类标签转换为用户提示词格式
                converted = []
                for m in matches2:
                    content = m.strip().strip('"').strip("'").strip()
                    if content:
                        # 转换为用户请求格式
                        user_prompt = self._convert_category_to_user_prompt(content)
                        converted.append(user_prompt)
                prompts.extend([c for c in converted if c and c not in prompts])

        # 方式3: 匹配 "Prompt: "..." 格式（无编号）
        if len(prompts) < expected_count:
            pattern3 = r'Prompt:\s*"([^"]+)"'
            matches3 = re.findall(pattern3, text)
            if matches3:
                prompts.extend(matches3)

        # 方式4: 按行分割，查找包含 "Prompt:" 的行
        if len(prompts) < expected_count:
            lines = text.split('\n')
            for line in lines:
                if 'Prompt:' in line or 'prompt:' in line:
                    # 提取引号内容
                    quote_match = re.search(r'["\']([^"\']+)["\']', line)
                    if quote_match:
                        prompt_text = quote_match.group(1)
                        if prompt_text and prompt_text not in prompts:
                            prompts.append(prompt_text)

        # 去重并限制数量
        unique_prompts = []
        seen = set()
        for p in prompts:
            p_clean = p.strip()
            if p_clean and p_clean not in seen:
                unique_prompts.append(p_clean)
                seen.add(p_clean)
                if len(unique_prompts) >= expected_count:
                    break

        # 如果解析出的数量不足，尝试从原始文本中提取更多
        if len(unique_prompts) < expected_count:
            # 方式5: 尝试按序号分割（更宽松的匹配）
            parts = re.split(r'\n\s*\d+\.\s*', text)
            for part in parts[1:]:  # 跳过第一个空部分
                # 查找 Prompt: 后的内容（支持多行）
                prompt_match = re.search(r'Prompt:\s*(.+?)(?=\n\s*\d+\.|$)', part, re.DOTALL)
                if prompt_match:
                    prompt_text = prompt_match.group(1).strip().strip('"').strip("'")
                    if prompt_text and prompt_text not in seen:
                        unique_prompts.append(prompt_text)
                        seen.add(prompt_text)
                        if len(unique_prompts) >= expected_count:
                            break

            # 方式6: 如果还是不够，尝试匹配所有带编号的行（更宽松）
            if len(unique_prompts) < expected_count:
                numbered_lines = re.findall(
                    r"\n\s*(\d+)\.\s*(.+?)(?=\n\s*\d+\.|$)", text, re.DOTALL
                )
                for num_str, content in numbered_lines:
                    # 移除 "Prompt:" 前缀（如果有）
                    content = re.sub(r'^Prompt:\s*', '', content, flags=re.IGNORECASE)
                    prompt_text = content.strip().strip('"').strip("'")
                    if prompt_text and prompt_text not in seen:
                        unique_prompts.append(prompt_text)
                        seen.add(prompt_text)
                        if len(unique_prompts) >= expected_count:
                            break

        # 调试：打印解析结果
        if len(unique_prompts) < expected_count:
            print(f"\n⚠️ 警告：只解析出 {len(unique_prompts)} 个提示词，期望 {expected_count} 个")

        return unique_prompts[:expected_count]

    def _convert_category_to_user_prompt(self, category_text: str) -> str:
        """
        将分类标签文本转换为用户提示词格式

        例如: "Calm, quiet atmosphere, like a peaceful evening."
        -> "Make it feel calm and quiet, like a peaceful evening"
        """
        text = category_text.strip()

        # 如果已经是用户请求格式（以 "Make", "I want", "Give" 等开头），直接返回
        if re.match(r'^(Make|I want|Give|Make it|I\'d like)', text, re.IGNORECASE):
            return text

        # 转换常见模式
        # "Calm, quiet atmosphere" -> "Make it feel calm and quiet"
        # "Cool metallic tones" -> "I want cool metallic tones"
        # "Late-night solitude" -> "Give it a late-night, solitary feeling"

        # 移除末尾的句号
        text = text.rstrip('.')

        # 如果包含 "like" 或 "as"，保持原样但加上 "Make it feel"
        if 'like' in text.lower() or 'as' in text.lower():
            if not text.lower().startswith(('make', 'i want', 'give')):
                return f"Make it feel {text.lower()}"

        # 如果是描述性文本，转换为请求格式
        if ',' in text or 'and' in text.lower():
            # 复杂描述，使用 "Make it feel"
            return f"Make it feel {text.lower()}"
        else:
            # 简单描述，使用 "I want"
            return f"I want {text.lower()}"


def get_image_files(input_path: str) -> List[str]:
    """
    获取图像文件列表

    Args:
        input_path: 输入路径（文件或文件夹）

    Returns:
        图像文件路径列表
    """
    input_path = Path(input_path)

    if input_path.is_file():
        # 单个文件
        if input_path.suffix.lower() in SUPPORTED_IMAGE_FORMATS:
            return [str(input_path)]
        else:
            print(f"⚠️ 警告: {input_path} 不是支持的图像格式")
            return []
    elif input_path.is_dir():
        # 文件夹，遍历所有图像文件
        image_files = []
        for ext in SUPPORTED_IMAGE_FORMATS:
            image_files.extend(input_path.glob(f'*{ext}'))
            image_files.extend(input_path.glob(f'*{ext.upper()}'))

        # 排序以确保顺序一致
        image_files = sorted([str(f) for f in image_files])
        return image_files
    else:
        print(f"❌ 路径不存在: {input_path}")
        return []


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="使用 Qwen3-VL 生成不同的用户提示词",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 单文件模式：生成 5 个提示词（默认）
  python generate_user_prompts.py --image input.jpg

  # 单文件模式：生成 10 个提示词
  python generate_user_prompts.py --image input.jpg --num 10

  # 单文件模式：指定输出文件
  python generate_user_prompts.py --image input.jpg --output prompts.txt

  # 文件夹模式：处理文件夹内所有图像
  python generate_user_prompts.py --image ./images/

  # 文件夹模式：指定输出文件夹
  python generate_user_prompts.py --image ./images/ --output-dir ./prompts/
        """
    )

    parser.add_argument(
        '--image',
        required=True,
        help='输入图像路径或文件夹路径（支持 .jpg, .png, .bmp, .gif, .webp 等格式）'
    )
    parser.add_argument(
        '--num',
        type=int,
        default=5,
        help='要生成的提示词数量（默认: 5）'
    )
    parser.add_argument(
        '--output',
        help='输出文件或文件夹路径（可选）。如果是文件夹输入，可以指定输出文件夹；如果是单文件，指定输出文件路径'
    )
    parser.add_argument(
        '--output-dir',
        help='输出文件夹路径（仅用于文件夹输入模式，每个图像生成一个对应的提示词文件）'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='随机种子（默认: None，每次运行使用不同种子）'
    )
    parser.add_argument(
        '--model',
        default='Qwen/Qwen3-VL-8B-Instruct',
        help='模型路径（默认: Qwen/Qwen3-VL-8B-Instruct，建议使用 Instruct 而非 Thinking 版本）'
    )

    args = parser.parse_args()

    # 获取图像文件列表
    image_files = get_image_files(args.image)

    if not image_files:
        print(f"❌ 未找到图像文件: {args.image}")
        sys.exit(1)

    print(f"📁 找到 {len(image_files)} 个图像文件")

    # 判断是单文件模式还是文件夹模式
    is_single_file = len(image_files) == 1 and Path(args.image).is_file()

    # 处理输出路径
    if is_single_file:
        # 单文件模式
        output_file = args.output
        output_dir = None
    else:
        # 文件夹模式
        output_dir = args.output_dir or args.output
        if output_dir and not os.path.isdir(output_dir):
            # 如果指定了输出路径但不是文件夹，创建文件夹
            os.makedirs(output_dir, exist_ok=True)
            print(f"📂 创建输出文件夹: {output_dir}")
        output_file = None

    try:
        # 初始化生成器（只初始化一次，所有图像共享）
        print("\n🚀 初始化生成器...")
        generator = UserPromptGenerator(model_path=args.model)

        # 处理每个图像
        succeeded = 0
        failed = 0
        for idx, image_path in enumerate(image_files, 1):
            print(f"\n{'='*60}")
            print(f"📸 处理图像 {idx}/{len(image_files)}: {os.path.basename(image_path)}")
            print(f"{'='*60}")

            try:
                # 加载图像
                image = Image.open(image_path).convert('RGB')
                print(f"✅ 图像加载成功 (尺寸: {image.size})")

                # 生成提示词
                prompts = generator.generate_prompts(
                    image=image,
                    num_prompts=args.num,
                    seed=args.seed
                )

                # 输出结果
                print(f"\n✅ 成功生成 {len(prompts)} 个用户提示词:")
                for i, prompt in enumerate(prompts, 1):
                    print(f"  {i}. {prompt}")

                # 保存到文件
                if is_single_file:
                    # 单文件模式：使用指定的输出文件或默认文件名
                    if output_file:
                        save_path = output_file
                    else:
                        base_name = os.path.splitext(os.path.basename(image_path))[0]
                        save_path = f"{base_name}_prompts.txt"

                    with open(save_path, 'w', encoding='utf-8') as f:
                        for i, prompt in enumerate(prompts, 1):
                            f.write(f"{i}. {prompt}\n")
                    print(f"\n💾 提示词已保存到: {save_path}")
                else:
                    # 文件夹模式：为每个图像创建对应的提示词文件
                    base_name = os.path.splitext(os.path.basename(image_path))[0]
                    if output_dir:
                        save_path = os.path.join(output_dir, f"{base_name}_prompts.txt")
                    else:
                        # 如果没有指定输出文件夹，保存在图像同目录
                        image_dir = os.path.dirname(image_path)
                        save_path = os.path.join(image_dir, f"{base_name}_prompts.txt")

                    with open(save_path, 'w', encoding='utf-8') as f:
                        for i, prompt in enumerate(prompts, 1):
                            f.write(f"{i}. {prompt}\n")
                    print(f"💾 提示词已保存到: {save_path}")
                succeeded += 1

            except Exception as e:
                failed += 1
                print(f"❌ 处理图像失败 {image_path}: {e}")
                import traceback
                traceback.print_exc()
                continue

        print(f"\n{'='*60}")
        print(f"🎉 处理完成！成功 {succeeded}/{len(image_files)}，失败 {failed}")
        print(f"{'='*60}")
        if failed > 0:
            sys.exit(1)

    except KeyboardInterrupt:
        print("\n⚠️ 用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__" and sys.argv[1:2] != ["check"]:
    main()


def check_prompt_file_completeness(
    prompt_file_path: str, expected_count: int = None
) -> Dict[str, Any]:
    """
    检测 prompt 文件是否完整

    Args:
        prompt_file_path: prompt 文件路径
        expected_count: 期望的 prompt 数量（可选，如果不提供则从文件名或内容推断）

    Returns:
        检测结果字典，包含：
        - is_complete: bool, 是否完整
        - actual_count: int, 实际 prompt 数量
        - expected_count: int, 期望的 prompt 数量
        - prompts: List[str], 解析出的 prompt 列表
        - issues: List[str], 发现的问题列表
    """
    from pathlib import Path

    result = {
        'is_complete': False,
        'actual_count': 0,
        'expected_count': expected_count or 0,
        'prompts': [],
        'issues': []
    }

    prompt_file = Path(prompt_file_path)

    # 检查文件是否存在
    if not prompt_file.exists():
        result['issues'].append(f"文件不存在: {prompt_file_path}")
        return result

    # 读取文件内容
    try:
        with open(prompt_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except Exception as e:
        result['issues'].append(f"读取文件失败: {e}")
        return result

    # 解析 prompts
    prompts = []
    for line_num, line in enumerate(lines, 1):
        line = line.strip()
        if not line:  # 跳过空行
            continue

        # 尝试匹配 "数字. prompt内容" 格式
        match = re.match(r'^\d+\.\s*(.+)$', line)
        if match:
            prompt = match.group(1).strip()
            if prompt:
                prompts.append(prompt)
        else:
            # 如果没有编号，直接使用整行作为 prompt
            if line:
                prompts.append(line)

    result['prompts'] = prompts
    result['actual_count'] = len(prompts)

    # 如果没有提供期望数量，尝试从文件名推断（例如：xxx_5_prompts.txt）
    if result['expected_count'] == 0:
        filename_match = re.search(r'(\d+)_prompts?\.txt$', prompt_file.name)
        if filename_match:
            result['expected_count'] = int(filename_match.group(1))
        else:
            # 如果无法推断，假设期望数量为实际数量（即认为当前是完整的）
            result['expected_count'] = result['actual_count']

    # 检查完整性
    if result['actual_count'] == 0:
        result['issues'].append("文件中没有找到任何 prompt")
    elif result['actual_count'] < result['expected_count']:
        result['issues'].append(
            f"Prompt 数量不足: 期望 {result['expected_count']} 个，实际 {result['actual_count']} 个"
        )
    else:
        result['is_complete'] = True

    # 检查 prompt 质量
    for i, prompt in enumerate(prompts, 1):
        if len(prompt) < 10:
            result['issues'].append(f"Prompt {i} 过短（少于10个字符）: {prompt[:50]}...")
        if len(prompt) > 500:
            result['issues'].append(f"Prompt {i} 过长（超过500个字符）")
        # 检查是否包含明显的截断标记
        if prompt.endswith('...') or prompt.endswith('…'):
            result['issues'].append(f"Prompt {i} 可能被截断（以省略号结尾）")

    return result


def check_prompts_in_directory(
    directory_path: str,
    expected_count: int = 5,
    verbose: bool = True,
    prompts_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    批量检测目录中所有 prompt 文件的完整性

    Args:
        directory_path: 包含 prompt 文件的目录路径
        expected_count: 期望的 prompt 数量（默认 5）
        verbose: 是否打印详细信息

    Returns:
        统计结果字典，包含：
        - total_files: int, 总文件数
        - complete_files: int, 完整文件数
        - incomplete_files: int, 不完整文件数
        - missing_files: int, 缺失文件数（图像存在但 prompt 文件不存在）
        - results: Dict[str, Dict], 每个文件的详细检测结果
    """
    from pathlib import Path

    directory = Path(directory_path)
    if not directory.exists() or not directory.is_dir():
        return {
            'total_files': 0,
            'complete_files': 0,
            'incomplete_files': 0,
            'missing_files': 0,
            'results': {}
        }

    # 查找所有图像文件
    image_files = []
    for ext in SUPPORTED_IMAGE_FORMATS:
        image_files.extend(directory.glob(f'*{ext}'))
        image_files.extend(directory.glob(f'*{ext.upper()}'))

    # 查找所有 prompt 文件
    prompt_root = Path(prompts_dir) if prompts_dir else directory

    # 构建图像文件名到 prompt 文件名的映射
    image_to_prompt = {}
    for image_file in image_files:
        base_name = image_file.stem
        prompt_file = prompt_root / f"{base_name}_prompts.txt"
        image_to_prompt[str(image_file)] = str(prompt_file) if prompt_file.exists() else None

    # 检测每个 prompt 文件
    results = {}
    complete_count = 0
    incomplete_count = 0
    missing_count = 0

    for image_path, prompt_path in image_to_prompt.items():
        image_name = Path(image_path).name
        if prompt_path is None:
            missing_count += 1
            if verbose:
                print(f"❌ {image_name}: 缺少 prompt 文件")
            results[image_name] = {
                'status': 'missing',
                'prompt_file': None
            }
        else:
            check_result = check_prompt_file_completeness(prompt_path, expected_count)
            results[image_name] = check_result

            if check_result['is_complete']:
                complete_count += 1
                if verbose:
                    print(
                        f"✅ {image_name}: 完整 ({check_result['actual_count']}/"
                        f"{check_result['expected_count']})"
                    )
            else:
                incomplete_count += 1
                if verbose:
                    print(
                        f"⚠️  {image_name}: 不完整 ({check_result['actual_count']}/"
                        f"{check_result['expected_count']})"
                    )
                    for issue in check_result['issues']:
                        print(f"      - {issue}")

    summary = {
        'total_files': len(image_files),
        'complete_files': complete_count,
        'incomplete_files': incomplete_count,
        'missing_files': missing_count,
        'results': results
    }

    if verbose:
        print(f"\n{'='*60}")
        print("📊 检测摘要:")
        print(f"   总图像数: {summary['total_files']}")
        print(f"   完整 prompt 文件: {summary['complete_files']}")
        print(f"   不完整 prompt 文件: {summary['incomplete_files']}")
        print(f"   缺失 prompt 文件: {summary['missing_files']}")
        print(f"{'='*60}")

    return summary


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "check":
    """
    检测模式：
      python data_generator/generate_user_prompts.py check <path> [--expected-count N]
    """
    parser = argparse.ArgumentParser(description="检测 user prompt 文件完整性")
    parser.add_argument('path', help='Prompt 文件路径或包含 prompt 文件的目录路径')
    parser.add_argument('--expected-count', type=int, default=5,
                       help='期望的 prompt 数量（默认 5）')
    parser.add_argument('--prompts-dir', default=None,
                       help='可选：当 prompt 文件保存在独立输出目录时指定该目录')
    parser.add_argument('--quiet', action='store_true',
                       help='静默模式，只输出摘要')

    args = parser.parse_args(sys.argv[2:])

    path = Path(args.path)
    if path.is_file():
        # 检测单个文件
        result = check_prompt_file_completeness(str(path), args.expected_count)
        print(f"\n{'='*60}")
        print(f"📄 文件: {path.name}")
        print(f"   状态: {'✅ 完整' if result['is_complete'] else '⚠️  不完整'}")
        print(f"   Prompt 数量: {result['actual_count']}/{result['expected_count']}")
        if result['issues']:
            print("   问题:")
            for issue in result['issues']:
                print(f"      - {issue}")
        print(f"{'='*60}")
        if not result['is_complete']:
            sys.exit(1)
    elif path.is_dir():
        # 批量检测目录
        summary = check_prompts_in_directory(
            str(path),
            args.expected_count,
            verbose=not args.quiet,
            prompts_dir=args.prompts_dir,
        )
        if summary.get("incomplete_files", 0) > 0 or summary.get("missing_files", 0) > 0:
            sys.exit(1)
    else:
        print(f"❌ 路径不存在: {args.path}")
        sys.exit(1)
